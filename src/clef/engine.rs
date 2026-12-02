//! Phase 6: the layer engine behind the NPU / emulated Clef placements.
//!
//! A [`LayerEngine`] computes the heavy parts of one thinker layer: the attention
//! projections (`qkv`, `o`) and the MoE. The backbone keeps the small host work (norms,
//! RoPE, the router, causal attention scores/softmax/AV, residuals).
//!
//! The MoE streams its experts from the pack ([`ExpertReader`]):
//!
//! * a **reader thread** takes `(layer, experts)` commands and reads the experts one by
//!   one into a small pool of aligned buffers (`depth` ahead, O_DIRECT in the pack
//!   reader), handing `(layer, expert, buffer)` items to the consumers through a bounded
//!   queue;
//! * one **consumer thread per [`ExpertWorker`]** (three NPU contexts with one worker
//!   each, or N host threads for the emulation) takes the next arrived expert of the
//!   current layer, gathers that expert's token rows, runs gate|up, SiLU*mul and down,
//!   scales the rows by the router weights and files the result under the expert id;
//! * the layer ends with a barrier (the scope join); the per-expert results are then
//!   combined **per token in expert-id order**, which makes the layer output independent
//!   of the order in which the consumers finished (bit-identical for any schedule).
//!
//! When `S * top_k >= SPEC_MIN_SLOTS` essentially every expert is hit, so the reader is
//! also told to read the *whole next layer* as soon as the current layer's commands are
//! drained (and the layer itself at its start, before attention): reads overlap attention
//! and the combine. Correctness never depends on it: consumers discard items that are not
//! in the layer's hit set and items of earlier layers.

use super::attn::causal_gqa_at;
use super::int8::{emu_matmul_gw, f16_scales_to_f32, quantize_rows};
use super::math::matmul_nt;
use super::model::{
    LayerOut, LayerSmall, Rope, RopeSource, TextConfig, rms_norm, rms_norm_rows, route, silu,
};
use super::pack::format::{Dims, ExpertRecord};
use super::pack::reader::{AlignedBuf, PackDir};
use crate::util::mem::Rss;
use anyhow::{Result, anyhow, bail};
use rocket_npu::plan::{AttnCall, Backend, BlockPlan, PlanInputs, PlanRecord, Prefix, WeightSlot};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

/// `S * top_k` at or above which the reader is told to read a whole layer speculatively.
pub const SPEC_MIN_SLOTS: usize = 512;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------------------
// phases

/// Which host phase a timing belongs to (for [`LayerEngine::note`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Attn,
    Router,
}

/// Aggregated phase times of one request. The `*_thread` fields sum over all consumer
/// threads (so they can exceed the wall time of the MoE); the others are wall seconds.
#[derive(Debug, Clone, Default)]
pub struct Phases {
    pub read_wait_thread: f64,
    pub rewrite_thread: f64,
    pub quant_thread: f64,
    pub npu_thread: f64,
    pub glue_thread: f64,
    pub read_io_thread: f64,
    /// The driver's resident int8 matmul phase counters, summed over every context of
    /// the request (worker-summed except `i8_fanout`, which is per call). They split
    /// [`Self::npu_thread`] into pack/emit/submit/wait/de-tile, which is what decides
    /// whether a group-width change or a host kernel is the next lever.
    pub i8_pack: f64,
    pub i8_emit: f64,
    pub i8_submit: f64,
    pub i8_wait: f64,
    pub i8_detile: f64,
    pub i8_fanout: f64,
    pub i8_calls: u64,
    pub i8_jobs: u64,
    pub combine: f64,
    pub moe: f64,
    pub qkv: f64,
    pub oproj: f64,
    pub attn: f64,
    pub router: f64,
    pub experts: usize,
    pub rows: usize,
    pub layers: usize,
    /// High-water marks of the process's resident set over the request
    /// (`/proc/self/status`; see [`Phases::observe`]).
    pub peak_anon_mib: f64,
    pub peak_file_mib: f64,
    pub peak_shmem_mib: f64,
    /// Resident device bytes when the engine was built (the attention and expert slots;
    /// DRM buffer objects are not counted in any `/proc` resident field on this kernel,
    /// so this is the BO measure).
    pub bo_mib: f64,
    pub layer_moe: Vec<f64>,
}

impl Phases {
    /// Fold one `/proc/self/status` sample into the three resident peaks. `peak_anon_mib`
    /// keeps its historical meaning (the anonymous high-water mark).
    pub fn observe(&mut self, rss: Rss) {
        self.peak_anon_mib = self.peak_anon_mib.max(rss.anon_mib);
        self.peak_file_mib = self.peak_file_mib.max(rss.file_mib);
        self.peak_shmem_mib = self.peak_shmem_mib.max(rss.shmem_mib);
    }
}

/// Sum of the resident device bytes: a [`Dense`] backend's slots plus every expert
/// worker's slot (the arithmetic behind [`LayerEngine::bo_bytes`], as a free function so
/// it can be checked without a device).
pub fn bo_total(dense: usize, workers: &[usize]) -> usize {
    workers.iter().fold(dense, |acc, &b| acc.saturating_add(b))
}

/// Per-expert times a worker reports (seconds).
#[derive(Debug, Clone, Copy, Default)]
pub struct ExpertTimes {
    pub rewrite: f64,
    pub quant: f64,
    pub npu: f64,
    pub glue: f64,
}

impl ExpertTimes {
    fn add(&mut self, o: &ExpertTimes) {
        self.rewrite += o.rewrite;
        self.quant += o.quant;
        self.npu += o.npu;
        self.glue += o.glue;
    }
}

pub fn phase_log_level() -> u8 {
    match std::env::var("ROCKET_PHASE_LOG").ok().as_deref() {
        None | Some("") | Some("0") => 0,
        Some("2") => 2,
        Some(_) => 1,
    }
}

// ---------------------------------------------------------------------------------------
// traits

/// The heavy parts of a thinker layer. `Sync` because the backbone shares it with its
/// rayon pool; every method is called from the request thread in layer order.
pub trait LayerEngine: Send + Sync {
    fn label(&self) -> String;
    /// A layer is about to start (the engine may start reading its experts).
    fn hint_layer(&self, _layer: usize, _s: usize) {}
    /// `q [s, heads*d]`, `k`/`v [s, kv*d]` for the normalized input `n [s, hidden]`.
    fn qkv(&self, layer: usize, n: &[f32], s: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)>;
    /// `[s, hidden]` output projection of the attention context `[s, heads*d]`.
    fn o_proj(&self, layer: usize, ctx: &[f32], s: usize) -> Result<Vec<f32>>;
    /// `y += MoE(n2)` for the router output `ids`/`wts` (`[s * top_k]`).
    fn moe_add(
        &self,
        layer: usize,
        n2: &[f32],
        s: usize,
        ids: &[u32],
        wts: &[f32],
        y: &mut [f32],
    ) -> Result<()>;
    fn note(&self, _phase: Phase, _secs: f64) {}
    /// The forward finished: log, trim scratch, drop the reader.
    fn finish_request(&self, _tokens: usize) {}
    /// The forward failed: tear everything per-request down.
    fn abort_request(&self) {}
    /// The phase totals of the last finished request (for telemetry).
    fn last_phases(&self) -> Option<Phases> {
        None
    }
    /// The attention-projection backend, when it serves the block plan's slots (see
    /// [`Dense::supports_plan`]).
    fn dense(&self) -> Option<&dyn Dense> {
        None
    }
    /// Live resident device bytes of the whole engine (the dense backend's slots plus
    /// every expert worker's slot). 0 for the host placements.
    fn bo_bytes(&self) -> usize {
        0
    }
    /// Fold one memory sample into the last request's peaks. The engine samples per MoE
    /// layer; the pipeline calls this once more after the head, so the peaks cover the
    /// whole request (the head's mmapped weights are the file-backed part).
    fn observe_memory(&self) {}
}

/// Where experts come from: aligned reads of one record per expert.
pub trait ExpertReader: Send + Sync {
    fn dims(&self) -> Dims;
    fn layers(&self) -> usize;
    fn experts(&self) -> usize;
    fn new_buffer(&self) -> AlignedBuf;
    fn read(&self, layer: usize, expert: usize, buf: &mut AlignedBuf) -> Result<()>;
    /// Whether [`Self::read`] leaves raw extents that [`Self::finish`] still has to unpack.
    fn needs_finish(&self) -> bool {
        false
    }
    /// CPU half of a read (the reader thread only does I/O): the shard store unpacks its
    /// raw extents into the record here, on a converter thread between reader and consumers.
    fn finish(&self, _layer: usize, _expert: usize, _buf: &mut AlignedBuf) -> Result<()> {
        Ok(())
    }
    /// `layer`'s experts were consumed: drop what the page cache holds of them.
    fn release_layer(&self, _layer: usize) {}
    /// Drop mapped resident pages.
    fn release_resident(&self) {}
}

impl ExpertReader for PackDir {
    fn dims(&self) -> Dims {
        self.dims
    }
    fn layers(&self) -> usize {
        PackDir::layers(self)
    }
    fn experts(&self) -> usize {
        PackDir::experts(self)
    }
    fn new_buffer(&self) -> AlignedBuf {
        PackDir::new_buffer(self)
    }
    fn read(&self, layer: usize, expert: usize, buf: &mut AlignedBuf) -> Result<()> {
        if let Err(e) = self.read_expert(layer, expert, buf) {
            fatal_read(layer, expert, &e);
        }
        Ok(())
    }
    fn release_layer(&self, layer: usize) {
        self.drop_layer_cache(layer);
    }
    fn release_resident(&self) {
        PackDir::release(self);
    }
}

/// A weight read failed at run time (disk error, truncated or corrupted file): the
/// process cannot serve any request correctly any more, so it exits non-zero for the
/// supervisor to restart (the server maps no 503 for this).
pub fn fatal_read(layer: usize, expert: usize, e: &anyhow::Error) -> ! {
    eprintln!("clef: FATAL: reading layer {layer} expert {expert} failed: {e:#}");
    std::process::exit(1)
}

/// Everything an engine needs from the model files: the streamed experts plus the
/// resident int8 attention projections. Implemented by a [`PackDir`] and by the
/// AutoRound shards ([`super::autoround_store::ShardStore`]).
pub trait ClefStore: ExpertReader {
    /// `[n, k]` int8 codes and `[n, k/group]` f32 scales of `<module>` (borrowed from a
    /// mapped file when stored that way, else unpacked into an owned buffer).
    fn resident_linear(
        &self,
        module: &str,
        n: usize,
        k: usize,
    ) -> Result<(std::borrow::Cow<'_, [i8]>, Vec<f32>)>;
    /// `<module>` dequantized to f32 `[n, k]`.
    fn dequant_linear(&self, module: &str, n: usize, k: usize) -> Result<Vec<f32>>;
    /// The K-group of the resident attention projections (they are packed separately
    /// from the experts, so a pack may use a wider group for them). Defaults to the
    /// gate|up group of a v1 pack.
    fn resident_group(&self) -> usize {
        self.dims().gu_group
    }
}

impl ClefStore for PackDir {
    fn resident_linear(
        &self,
        module: &str,
        n: usize,
        k: usize,
    ) -> Result<(std::borrow::Cow<'_, [i8]>, Vec<f32>)> {
        use super::st::Dtype;
        let g = self.resident_group;
        let ct = self.tensor(&format!("{module}.codes"))?;
        let st = self.tensor(&format!("{module}.scales"))?;
        if ct.dtype != Dtype::I8
            || ct.shape != [n, k]
            || st.dtype != Dtype::F16
            || st.shape != [n, k / g]
        {
            bail!(
                "{module}: unexpected codes/scales shapes {:?} / {:?}",
                ct.shape,
                st.shape
            );
        }
        let bytes = self.resident().bytes(ct);
        // SAFETY: i8 and u8 share a layout; the slice is the tensor's exact byte range.
        let codes = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<i8>(), bytes.len()) };
        let sb = self.resident().bytes(st);
        let scales: Vec<f32> = sb
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| super::st::f16_to_f32(u16::from_le_bytes(*c)))
            .collect();
        Ok((std::borrow::Cow::Borrowed(codes), scales))
    }

    fn dequant_linear(&self, module: &str, n: usize, k: usize) -> Result<Vec<f32>> {
        PackDir::dequant_linear(self, module, n, k)
    }
}

/// One expert's computation on a consumer: `out[m, hidden] = down(silu(gate x) * (up x))`
/// for the gathered rows `x [m, hidden]` (no router weighting).
pub trait ExpertWorker: Send {
    fn run(
        &mut self,
        rec: &ExpertRecord<'_>,
        x: &[f32],
        m: usize,
        out: &mut [f32],
        t: &mut ExpertTimes,
    ) -> Result<()>;
    /// Release cached scratch down to `keep_bytes` (the NPU workers' shape cache).
    fn trim(&mut self, _keep_bytes: usize) {}
    /// Live resident device bytes of this worker's slot (weight + cached scratch),
    /// 0 for the host placements.
    fn bo_bytes(&self) -> usize {
        0
    }
}

/// The attention projections.
pub trait Dense: Send + Sync {
    fn label(&self) -> String;
    fn qkv(&self, layer: usize, n: &[f32], s: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)>;
    fn o_proj(&self, layer: usize, ctx: &[f32], s: usize) -> Result<Vec<f32>>;
    fn trim(&self, _keep_bytes: usize) {}
    /// One resident projection of the block plan (R2b): slot 0 is the fused q|k|v
    /// weight (`N = heads*d + 2*kv*d`), slot 1 the `o` weight. Only a backend that
    /// answers [`Self::supports_plan`] serves slots.
    fn matmul_slot(
        &self,
        _layer: usize,
        _slot: usize,
        _x: &[f32],
        _m: usize,
        _k: usize,
    ) -> Result<Vec<f32>> {
        bail!("this dense backend has no plan slots")
    }
    /// Whether this backend serves the block plan's weight slots and can run the
    /// attention sub-block through [`rocket_npu::plan::BlockPlan`].
    fn supports_plan(&self) -> bool {
        false
    }
    /// Live resident device bytes of the packed projections (weights plus cached
    /// scratch); 0 for the host backends.
    fn bo_bytes(&self) -> usize {
        0
    }
}

// ---------------------------------------------------------------------------------------
// token bucketing

/// Tokens grouped by the expert that serves them.
pub struct Buckets {
    /// Per expert: `(token, router weight)` in ascending token order.
    pub rows: Vec<Vec<(u32, f32)>>,
    /// `[s * top_k]`: for token `t`, slot `j`: `(expert, row within the expert's bucket)`.
    pub slots: Vec<(u32, u32)>,
}

impl Buckets {
    pub fn build(ids: &[u32], wts: &[f32], s: usize, top_k: usize, experts: usize) -> Self {
        assert_eq!(ids.len(), s * top_k);
        assert_eq!(wts.len(), s * top_k);
        let mut rows: Vec<Vec<(u32, f32)>> = vec![Vec::new(); experts];
        let mut slots = Vec::with_capacity(s * top_k);
        for t in 0..s {
            for j in 0..top_k {
                let e = ids[t * top_k + j] as usize;
                slots.push((e as u32, rows[e].len() as u32));
                rows[e].push((t as u32, wts[t * top_k + j]));
            }
        }
        Self { rows, slots }
    }

    /// Experts with at least one token, ascending.
    pub fn hit(&self) -> Vec<usize> {
        (0..self.rows.len())
            .filter(|&e| !self.rows[e].is_empty())
            .collect()
    }
}

/// Bounded, ordered expert-output accumulator.
///
/// Workers deposit their routed, weighted expert output as soon as it is ready; the
/// outputs are added into `y` in ascending expert-id order — the same order the old
/// all-at-once `combine` used — so the sum stays bit-identical. At most `depth`
/// outputs are buffered instead of every expert's `m x hidden` block
/// (`s * top_k * hidden` floats: 52 MiB at 800 rows, 262 MiB at the 4096-row batch
/// cap). The in-order owner never blocks, so work cannot deadlock.
struct OrderedAcc<'a> {
    y: &'a mut [f32],
    h: usize,
    /// Experts with at least one token, ascending (the merge order).
    hit: &'a [usize],
    /// Index in `hit` of the next output to add.
    pos: usize,
    pending: std::collections::BTreeMap<usize, Vec<f32>>,
    pending_bytes: usize,
    /// Cap on the buffered out-of-order outputs: a straggler may hold its peers back
    /// only until this much output waits for it.
    budget: usize,
    combine_s: f64,
}

impl<'a> OrderedAcc<'a> {
    fn new(y: &'a mut [f32], h: usize, hit: &'a [usize], budget: usize) -> Self {
        Self {
            y,
            h,
            hit,
            pos: 0,
            pending: std::collections::BTreeMap::new(),
            pending_bytes: 0,
            budget,
            combine_s: 0.0,
        }
    }

    /// Whether expert `e`'s output can be deposited now (its turn, or buffer room).
    fn accepts(&self, e: usize, bytes: usize) -> bool {
        self.pos >= self.hit.len()
            || self.hit[self.pos] == e
            || self.pending_bytes + bytes <= self.budget
    }

    /// Add expert `e`'s rows, then every contiguously pending successor.
    fn deposit(&mut self, b: &Buckets, e: usize, out: &[f32]) {
        debug_assert_eq!(self.hit[self.pos], e, "out-of-order deposit");
        self.add(b, e, out);
        self.pos += 1;
        while self.pos < self.hit.len() {
            let next = self.hit[self.pos];
            let Some(v) = self.pending.remove(&next) else {
                break;
            };
            self.pending_bytes -= v.len() * 4;
            self.add(b, next, &v);
            self.pos += 1;
        }
    }

    /// Buffer an out-of-order output (the buffer has room, checked by `accepts`).
    fn buffer(&mut self, e: usize, out: &[f32]) {
        self.pending_bytes += out.len() * 4;
        self.pending.insert(e, out.to_vec());
    }

    fn add(&mut self, b: &Buckets, e: usize, out: &[f32]) {
        let t = Instant::now();
        let h = self.h;
        for (&(t, _), row) in b.rows[e].iter().zip(out.chunks(h)) {
            let dst = &mut self.y[t as usize * h..(t as usize + 1) * h];
            for (a, v) in dst.iter_mut().zip(row) {
                *a += v;
            }
        }
        self.combine_s += t.elapsed().as_secs_f64();
    }

    /// The number of outputs still buffered (the final check).
    fn buffered(&self) -> usize {
        self.pending.len()
    }
}

// ---------------------------------------------------------------------------------------
// the reader stream

struct Item {
    /// Position in the stream (the converters deliver in this order).
    seq: u64,
    layer: usize,
    expert: usize,
    buf: std::result::Result<AlignedBuf, String>,
}

/// One expert read for the reader pool.
struct Task {
    seq: u64,
    layer: usize,
    expert: usize,
}

/// A request's reader threads plus its queues.
struct Stream {
    /// One task channel per reader (the queue hands experts out round-robin).
    cmd_tx: Option<Vec<Sender<Task>>>,
    full_rx: Option<Mutex<Receiver<Item>>>,
    free_tx: Option<Sender<AlignedBuf>>,
    readers: Vec<std::thread::JoinHandle<()>>,
    converters: Vec<std::thread::JoinHandle<()>>,
    /// The next layer that has not been queued yet (layers are queued in order).
    next_queue: usize,
    /// The next stream position; assigned by the queue, consumed by the converters'
    /// in-order ticket.
    next_seq: u64,
    read_ns: Arc<AtomicU64>,
}

impl Stream {
    fn start(
        reader: Arc<dyn ExpertReader>,
        depth: usize,
        consumers: usize,
        readers: usize,
    ) -> Self {
        let depth = depth.max(1);
        let readers = readers.max(1);
        let (full_tx, full_rx): (SyncSender<Item>, Receiver<Item>) = mpsc::sync_channel(depth);
        let (free_tx, free_rx) = mpsc::channel::<AlignedBuf>();
        let free_rx = Arc::new(Mutex::new(free_rx));
        // Converters unpack when the reader has CPU work to finish (shard store); with a
        // pool of pack readers they are also the stage that restores the stream order.
        let unpack = if reader.needs_finish() {
            std::env::var("ROCKET_CLEF_CONVERTERS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(2)
                .min(4)
        } else {
            0
        };
        let conv = unpack.max(if readers > 1 { 1 } else { 0 });
        // One request's buffers: they are large (an AutoRound record is ~9.4 MB), so
        // they are allocated per request and dropped with the stream rather than kept
        // resident between requests (a pool of `depth + consumers + converters` of
        // them cost ~100 MB idle for no measurable wall win).
        for _ in 0..depth + consumers + conv + readers {
            free_tx.send(reader.new_buffer()).ok();
        }
        let read_ns = Arc::new(AtomicU64::new(0));
        // Raw items go to the converters when there is a CPU half or a pool to reorder.
        let (raw_tx, raw_rx) = mpsc::sync_channel::<Item>(depth);
        let reader_out = if conv > 0 { raw_tx } else { full_tx.clone() };
        let mut cmd_txs = Vec::with_capacity(readers);
        let mut handles = Vec::with_capacity(readers);
        for i in 0..readers {
            let (cmd_tx, cmd_rx) = mpsc::channel::<Task>();
            cmd_txs.push(cmd_tx);
            let rd = reader.clone();
            let ns = read_ns.clone();
            let free_rx = free_rx.clone();
            let out = reader_out.clone();
            handles.push(
                std::thread::Builder::new()
                    .name(format!("clef-reader-{i}"))
                    .spawn(move || {
                        for t in cmd_rx {
                            let Ok(mut buf) =
                                free_rx.lock().unwrap_or_else(|p| p.into_inner()).recv()
                            else {
                                return;
                            };
                            let t0 = Instant::now();
                            let r = rd.read(t.layer, t.expert, &mut buf);
                            ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            let item = Item {
                                seq: t.seq,
                                layer: t.layer,
                                expert: t.expert,
                                buf: r.map(|()| buf).map_err(|e| format!("{e:#}")),
                            };
                            if out.send(item).is_err() {
                                return;
                            }
                        }
                    })
                    .expect("spawn the expert reader"),
            );
        }
        // Converters: unpack in parallel, deliver in stream order (a layer's items never
        // overtake the previous layer's last expert). With a pool of readers the items
        // arrive out of order, so a reorder buffer holds the gaps instead of waiting on
        // the head (a head-of-line wait would deadlock the single converter).
        let raw_rx = Arc::new(Mutex::new(raw_rx));
        let reorder = Arc::new(Mutex::new((0u64, std::collections::BTreeMap::new())));
        let mut converters = Vec::new();
        for i in 0..conv {
            let (raw_rx, reorder, full_tx, reader, ns) = (
                raw_rx.clone(),
                reorder.clone(),
                full_tx.clone(),
                reader.clone(),
                read_ns.clone(),
            );
            converters.push(
                std::thread::Builder::new()
                    .name(format!("clef-convert-{i}"))
                    .spawn(move || {
                        loop {
                            let got = lock(&raw_rx).recv();
                            let Ok(mut it) = got else { return };
                            if let Ok(buf) = &mut it.buf {
                                let t = Instant::now();
                                if let Err(e) = reader.finish(it.layer, it.expert, buf) {
                                    it.buf = Err(format!("{e:#}"));
                                }
                                ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            }
                            let sent = {
                                let mut g = lock(&reorder);
                                let (next, map) = &mut *g;
                                map.insert(it.seq, it);
                                let mut sent = true;
                                while let Some(it) = map.remove(next) {
                                    if full_tx.send(it).is_err() {
                                        sent = false;
                                        break;
                                    }
                                    *next += 1;
                                }
                                sent
                            };
                            if !sent {
                                return;
                            }
                        }
                    })
                    .expect("spawn an expert converter"),
            );
        }
        Self {
            cmd_tx: Some(cmd_txs),
            full_rx: Some(Mutex::new(full_rx)),
            free_tx: Some(free_tx),
            readers: handles,
            converters,
            next_queue: 0,
            next_seq: 0,
            read_ns,
        }
    }

    fn queue(&mut self, layer: usize, experts: Vec<usize>) {
        debug_assert_eq!(layer, self.next_queue);
        if let Some(txs) = &self.cmd_tx {
            let n = txs.len();
            for (i, expert) in experts.into_iter().enumerate() {
                let t = Task {
                    seq: self.next_seq,
                    layer,
                    expert,
                };
                self.next_seq += 1;
                txs[i % n].send(t).ok();
            }
        }
        self.next_queue = layer + 1;
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // Unblock the readers wherever they wait (queue full / no free buffer / no command).
        drop(self.full_rx.take());
        drop(self.free_tx.take());
        drop(self.cmd_tx.take());
        for h in self.readers.drain(..) {
            let _ = h.join();
        }
        for h in self.converters.drain(..) {
            let _ = h.join();
        }
    }
}

// ---------------------------------------------------------------------------------------
// the MoE engine

/// Summed worker times, summed read-wait seconds, experts run, the in-order combine's
/// summed seconds.
type LayerRun = (ExpertTimes, f64, usize, f64);

pub struct PackEngine {
    label: String,
    cfg: TextConfig,
    reader: Arc<dyn ExpertReader>,
    dense: Box<dyn Dense>,
    workers: Mutex<Vec<Box<dyn ExpertWorker>>>,
    stream: Mutex<Option<Stream>>,
    depth: usize,
    /// Expert-reader threads (one read at a time each; the command queue hands experts
    /// out round-robin and the converters restore the stream order).
    readers: usize,
    speculate: bool,
    keep_bytes: usize,
    /// Resident device bytes at build: the packed attention projections plus every
    /// expert slot, exactly as the pack calls left them. Packing and rewriting a weight
    /// need only its geometry, so no request-sized scratch is created at load: the
    /// build figure is the resident weights alone (the SCRATCH-FREE pack and rewrite,
    /// 2026-11-30). The first requests add their working set, which the
    /// `ROCKET_CLEF_KEEP_MB` budget keeps reusable across requests; the reported
    /// `npu_bo` stays the load-time figure so the `clef phases` line and the
    /// `clef model opened` line agree.
    resident_bo_bytes: usize,
    phases: Mutex<Phases>,
    last: Mutex<Option<Phases>>,
}

impl PackEngine {
    pub fn new(
        label: String,
        cfg: TextConfig,
        reader: Arc<dyn ExpertReader>,
        dense: Box<dyn Dense>,
        workers: Vec<Box<dyn ExpertWorker>>,
        depth: usize,
        speculate: bool,
    ) -> Self {
        assert!(!workers.is_empty());
        let worker_bo: Vec<usize> = workers.iter().map(|w| w.bo_bytes()).collect();
        let resident_bo_bytes = bo_total(dense.bo_bytes(), &worker_bo);
        // The load-time pack (the attention projections and the expert slots) is not a
        // request phase: start the counters clean for the first request.
        rocket_npu::matmul::phase_reset();
        Self {
            label,
            cfg,
            reader,
            dense,
            workers: Mutex::new(workers),
            stream: Mutex::new(None),
            depth,
            readers: readers_from_env(),
            speculate,
            keep_bytes: crate::util::mem::clef_keep_scratch_mib() * 1024 * 1024,
            resident_bo_bytes,
            phases: Mutex::new(Phases::default()),
            last: Mutex::new(None),
        }
    }

    fn speculating(&self, s: usize) -> bool {
        self.speculate && s * self.cfg.top_k >= SPEC_MIN_SLOTS
    }

    fn ensure_stream<'a>(&self, g: &'a mut Option<Stream>) -> &'a mut Stream {
        g.get_or_insert_with(|| {
            let consumers = lock(&self.workers).len();
            Stream::start(self.reader.clone(), self.depth, consumers, self.readers)
        })
    }

    /// Run the layer's experts on the consumers, adding each weighted output into
    /// `y` in ascending expert order (see [`OrderedAcc`]).
    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        st: &Stream,
        workers: &mut [Box<dyn ExpertWorker>],
        layer: usize,
        b: &Buckets,
        n2: &[f32],
        y: &mut [f32],
    ) -> Result<LayerRun> {
        let h = self.cfg.hidden;
        let dims = self.reader.dims();
        let hit = b.hit();
        let need = hit.len();
        let taken = AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        let panic_payload: Mutex<Option<Box<dyn Any + Send>>> = Mutex::new(None);
        // Enough room for several stragglers' successors (an expert's bucket is at
        // most `s` rows, ~0.4 MiB at 800 rows) without approaching the old
        // all-at-once buffer (262 MiB at the 4096-row batch cap).
        let acc = Mutex::new(OrderedAcc::new(y, h, &hit, 32 << 20));
        let acc_cv = std::sync::Condvar::new();
        let totals: Mutex<(ExpertTimes, f64)> = Mutex::new((ExpertTimes::default(), 0.0));
        let rx = st.full_rx.as_ref().expect("stream receiver");
        let free_tx = st.free_tx.as_ref().expect("stream free list");
        let fail = |e: anyhow::Error| {
            let mut g = lock(&first_err);
            if g.is_none() {
                *g = Some(e);
            }
            abort.store(true, Ordering::SeqCst);
        };
        std::thread::scope(|sc| {
            for w in workers.iter_mut() {
                let (taken, abort, acc, acc_cv, totals, fail, panic_payload) = (
                    &taken,
                    &abort,
                    &acc,
                    &acc_cv,
                    &totals,
                    &fail,
                    &panic_payload,
                );
                sc.spawn(move || {
                    let body = || {
                        let mut times = ExpertTimes::default();
                        let mut wait = 0f64;
                        // Reused across this worker's experts: the k-th expert's `m`
                        // changes but the buffers keep their capacity.
                        let mut xe: Vec<f32> = Vec::new();
                        let mut out: Vec<f32> = Vec::new();
                        loop {
                            if abort.load(Ordering::SeqCst) {
                                break;
                            }
                            let t0 = Instant::now();
                            let item = {
                                let g = lock(rx);
                                loop {
                                    if taken.load(Ordering::SeqCst) >= need {
                                        break None;
                                    }
                                    match g.recv() {
                                        Err(_) => {
                                            fail(anyhow!("the expert reader stopped"));
                                            break None;
                                        }
                                        Ok(it) => {
                                            if it.layer < layer || b.rows[it.expert].is_empty() {
                                                if let Ok(buf) = it.buf {
                                                    free_tx.send(buf).ok();
                                                }
                                                continue;
                                            }
                                            if it.layer > layer {
                                                fail(anyhow!(
                                                    "expert stream out of order: got layer {} \
                                                     while running {layer}",
                                                    it.layer
                                                ));
                                                break None;
                                            }
                                            taken.fetch_add(1, Ordering::SeqCst);
                                            break Some(it);
                                        }
                                    }
                                }
                            };
                            wait += t0.elapsed().as_secs_f64();
                            let Some(it) = item else { break };
                            let buf = match it.buf {
                                Ok(b) => b,
                                Err(msg) => {
                                    fail(anyhow!("read layer {layer} expert {}: {msg}", it.expert));
                                    break;
                                }
                            };
                            let r = (|| -> Result<()> {
                                let tg = Instant::now();
                                let rec = ExpertRecord::parse(dims, buf.as_slice())?;
                                let rows = &b.rows[it.expert];
                                let m = rows.len();
                                xe.clear();
                                xe.reserve(m * h);
                                for &(t, _) in rows {
                                    xe.extend_from_slice(&n2[t as usize * h..(t as usize + 1) * h]);
                                }
                                out.clear();
                                out.resize(m * h, 0f32);
                                times.glue += tg.elapsed().as_secs_f64();
                                w.run(&rec, &xe, m, &mut out, &mut times)?;
                                let tg = Instant::now();
                                for (row, &(_, wt)) in out.chunks_mut(h).zip(rows) {
                                    row.iter_mut().for_each(|v| *v *= wt);
                                }
                                times.glue += tg.elapsed().as_secs_f64();
                                // Deposit in expert order; wait for buffer room only
                                // when this output cannot be buffered yet.
                                let bytes = out.len() * 4;
                                let mut g = lock(acc);
                                while !g.accepts(it.expert, bytes) {
                                    g = acc_cv.wait(g).unwrap_or_else(|p| p.into_inner());
                                }
                                if g.hit[g.pos] == it.expert {
                                    g.deposit(b, it.expert, &out);
                                } else {
                                    g.buffer(it.expert, &out);
                                }
                                drop(g);
                                acc_cv.notify_all();
                                Ok(())
                            })();
                            free_tx.send(buf).ok();
                            if let Err(e) = r {
                                fail(e);
                                break;
                            }
                        }
                        let mut g = lock(totals);
                        g.0.add(&times);
                        g.1 += wait;
                    };
                    if let Err(p) = catch_unwind(AssertUnwindSafe(body)) {
                        *lock(panic_payload) = Some(p);
                        abort.store(true, Ordering::SeqCst);
                    }
                });
            }
        });
        if let Some(p) = lock(&panic_payload).take() {
            resume_unwind(p);
        }
        if let Some(e) = lock(&first_err).take() {
            return Err(e);
        }
        let g = acc.into_inner().unwrap_or_else(|p| p.into_inner());
        if g.buffered() != 0 || g.pos != hit.len() {
            bail!(
                "layer {layer}: {} of {need} experts were combined ({} buffered)",
                g.pos,
                g.buffered()
            );
        }
        let (times, wait) = *lock(&totals);
        Ok((times, wait, need, g.combine_s))
    }
}

/// Device failures must reach the server as a typed panic payload (it maps NOMEM to 503
/// and exits on a dead device); everything else stays an ordinary error.
pub fn raise_if_device_failure(e: &anyhow::Error) {
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    if let Some(f) = e.downcast_ref::<super::engine_npu::NpuFailure>() {
        f.raise();
    }
    let _ = e;
}

impl LayerEngine for PackEngine {
    fn label(&self) -> String {
        format!(
            "{}; attention projections {}",
            self.label,
            self.dense.label()
        )
    }

    fn hint_layer(&self, layer: usize, s: usize) {
        if !self.speculating(s) || layer >= self.reader.layers() {
            return;
        }
        let mut g = lock(&self.stream);
        let st = self.ensure_stream(&mut g);
        if st.next_queue == layer {
            st.queue(layer, (0..self.cfg.experts).collect());
        }
    }

    fn qkv(&self, layer: usize, n: &[f32], s: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let t = Instant::now();
        let r = self.dense.qkv(layer, n, s);
        lock(&self.phases).qkv += t.elapsed().as_secs_f64();
        if let Err(e) = &r {
            raise_if_device_failure(e);
        }
        r
    }

    fn o_proj(&self, layer: usize, ctx: &[f32], s: usize) -> Result<Vec<f32>> {
        let t = Instant::now();
        let r = self.dense.o_proj(layer, ctx, s);
        lock(&self.phases).oproj += t.elapsed().as_secs_f64();
        if let Err(e) = &r {
            raise_if_device_failure(e);
        }
        r
    }

    fn moe_add(
        &self,
        layer: usize,
        n2: &[f32],
        s: usize,
        ids: &[u32],
        wts: &[f32],
        y: &mut [f32],
    ) -> Result<()> {
        let t_all = Instant::now();
        let k = self.cfg.top_k;
        let b = Buckets::build(ids, wts, s, k, self.cfg.experts);
        let hit = b.hit();
        let res = {
            let mut g = lock(&self.stream);
            let st = self.ensure_stream(&mut g);
            if st.next_queue <= layer {
                debug_assert_eq!(st.next_queue, layer);
                st.queue(layer, hit.clone());
            }
            let mut workers = lock(&self.workers);
            let r = self.run_layer(st, &mut workers, layer, &b, n2, y);
            if r.is_err() {
                *g = None; // tear the reader down; the next request starts afresh
            }
            r
        };
        let (times, wait, nexp, combine_s) = match res {
            Ok(r) => r,
            Err(e) => {
                raise_if_device_failure(&e);
                return Err(e);
            }
        };
        self.reader.release_layer(layer);
        // The attention projections are streamed from `resident.safetensors` at the top
        // of every layer, so their pages stay hot: only the whole-request release below
        // drops them.
        // the next layer's reads overlap the combine's tail, the tap and the attention
        self.hint_layer(layer + 1, s);
        let moe = t_all.elapsed().as_secs_f64();
        let mut p = lock(&self.phases);
        p.read_wait_thread += wait;
        p.rewrite_thread += times.rewrite;
        p.quant_thread += times.quant;
        p.npu_thread += times.npu;
        p.glue_thread += times.glue;
        p.combine += combine_s;
        p.moe += moe;
        p.experts += nexp;
        p.rows += s * k;
        p.layers += 1;
        p.layer_moe.push(moe);
        p.observe(crate::util::mem::rss());
        Ok(())
    }

    fn note(&self, phase: Phase, secs: f64) {
        let mut p = lock(&self.phases);
        match phase {
            Phase::Attn => p.attn += secs,
            Phase::Router => p.router += secs,
        }
    }

    fn finish_request(&self, tokens: usize) {
        let read_io = {
            let mut g = lock(&self.stream);
            let ns = g.as_ref().map_or(0, |s| s.read_ns.load(Ordering::Relaxed));
            *g = None;
            ns as f64 * 1e-9
        };
        let mut p = std::mem::take(&mut *lock(&self.phases));
        p.read_io_thread = read_io;
        let i8 = rocket_npu::matmul::phase_stats();
        p.i8_pack = i8.pack_s;
        p.i8_emit = i8.emit_s;
        p.i8_submit = i8.submit_s;
        p.i8_wait = i8.wait_s;
        p.i8_detile = i8.detile_s;
        p.i8_fanout = i8.fanout_s;
        p.i8_calls = i8.calls;
        p.i8_jobs = i8.jobs;
        rocket_npu::matmul::phase_reset();
        p.bo_mib = crate::util::mem::bytes_to_mib(self.resident_bo_bytes);
        *lock(&self.last) = Some(p.clone());
        {
            let mut ws = lock(&self.workers);
            let each = self.keep_bytes / ws.len().max(1);
            for w in ws.iter_mut() {
                w.trim(each);
            }
        }
        self.dense.trim(self.keep_bytes);
        // The resident file holds the streamed attention projections (and, in CPU
        // modes, the dequantized weights): keep its pages, they are read every layer
        // and every request. Only the expert files (27 GiB) are dropped per layer.
        if crate::util::mem::mem_log_enabled() {
            eprintln!(
                "clef: npu BOs {:.0} MiB resident after the trim ({:.0} MiB at build, {} MiB scope)",
                crate::util::mem::bytes_to_mib(self.bo_bytes()),
                crate::util::mem::bytes_to_mib(self.resident_bo_bytes),
                self.keep_bytes / (1024 * 1024)
            );
        }
        if phase_log_level() > 0 {
            eprintln!(
                "clef phases [{}] tokens={tokens} layers={} experts={} rows={} | wall: moe={:.2}s \
                 qkv={:.2}s oproj={:.2}s attn={:.2}s router={:.2}s combine={:.2}s | thread-s: \
                 read_wait={:.2} rewrite={:.2} quant={:.2} npu={:.2} glue={:.2} read_io={:.2} | \
                 i8: pack={:.2} emit={:.2} submit={:.2} wait={:.2} detile={:.2} fanout={:.2} \
                 calls={} jobs={} | \
                 peak_anon={:.0} MiB peak_file={:.0} MiB peak_shmem={:.0} MiB npu_bo={:.0} MiB",
                self.label,
                p.layers,
                p.experts,
                p.rows,
                p.moe,
                p.qkv,
                p.oproj,
                p.attn,
                p.router,
                p.combine,
                p.read_wait_thread,
                p.rewrite_thread,
                p.quant_thread,
                p.npu_thread,
                p.glue_thread,
                p.read_io_thread,
                p.i8_pack,
                p.i8_emit,
                p.i8_submit,
                p.i8_wait,
                p.i8_detile,
                p.i8_fanout,
                p.i8_calls,
                p.i8_jobs,
                p.peak_anon_mib,
                p.peak_file_mib,
                p.peak_shmem_mib,
                p.bo_mib,
            );
            if phase_log_level() > 1 {
                for (l, m) in p.layer_moe.iter().enumerate() {
                    eprintln!("clef layer {l}: moe={m:.3}s");
                }
            }
            crate::util::mem::log_npu_mem();
        }
    }

    fn last_phases(&self) -> Option<Phases> {
        lock(&self.last).clone()
    }

    fn dense(&self) -> Option<&dyn Dense> {
        Some(&*self.dense)
    }

    fn bo_bytes(&self) -> usize {
        let workers: Vec<usize> = lock(&self.workers).iter().map(|w| w.bo_bytes()).collect();
        bo_total(self.dense.bo_bytes(), &workers)
    }

    fn observe_memory(&self) {
        let rss = crate::util::mem::rss();
        if let Some(p) = lock(&self.last).as_mut() {
            p.observe(rss);
        }
    }

    fn abort_request(&self) {
        *lock(&self.stream) = None;
        *lock(&self.phases) = Phases::default();
        rocket_npu::matmul::phase_reset();
    }
}

// ---------------------------------------------------------------------------------------
// one engine layer

/// One decoder layer with the engine doing the projections and the MoE.
#[allow(clippy::too_many_arguments)]
pub fn engine_layer_forward(
    cfg: &TextConfig,
    w: &LayerSmall,
    eng: &dyn LayerEngine,
    layer: usize,
    x: &[f32],
    s: usize,
    rope: &Rope,
    threads: usize,
    plan: Option<&BlockPlan>,
) -> Result<LayerOut> {
    engine_layer_forward_multi(
        cfg,
        w,
        eng,
        layer,
        x,
        &[s],
        rope,
        threads,
        None,
        0,
        None,
        plan,
    )
}

/// [`engine_layer_forward`] over several records whose rows are concatenated in `x`
/// (`lens[i]` rows each). The row-independent steps (norms, the q|k|v and o
/// projections, the residual) run over all rows at once; RoPE (positions restart per
/// record), the causal scores and the router run per record, so no record attends to
/// another; ONE `moe_add` buckets the rows of every record per expert, so each expert
/// of the layer is read and run once. `rope` must cover the longest record.
///
/// With `prefix` set (a disk cache hit), `x` holds only each record's SUFFIX rows and
/// `pos0` is their absolute start position; the attention reads the cached post-RoPE
/// K/V first and combines them with the suffix's K/V before calling the blocked GQA
/// kernel. The projections/router/MoE still run on the suffix rows only (the int8
/// matmuls are row-exact). `capture`, when present, stores record 0's post-RoPE prefix
/// K/V after this layer; it is only used on a cold pass (`pos0 = 0`). With `prefix =
/// None`, `pos0 = 0` and `capture = None` this is bit-identical to the old engine path.
///
/// `plan`, when the engine's dense backend serves the block plan's slots (see
/// [`Dense::supports_plan`]), replays the attention sub-block through the driver's
/// [`BlockPlan`] (R2b) instead of the per-op sequence below; the two are bit-identical
/// and the router/MoE stay exactly where they are.
#[allow(clippy::too_many_arguments)]
pub fn engine_layer_forward_multi(
    cfg: &TextConfig,
    w: &LayerSmall,
    eng: &dyn LayerEngine,
    layer: usize,
    x: &[f32],
    lens: &[usize],
    rope: &dyn RopeSource,
    threads: usize,
    prefix: Option<super::model::PrefixKv<'_>>,
    pos0: usize,
    capture: Option<&mut super::cache::Capture>,
    plan: Option<&BlockPlan>,
) -> Result<LayerOut> {
    let h = cfg.hidden;
    let s: usize = lens.iter().sum();
    assert_eq!(x.len(), s * h);
    // reads of this layer's experts start before the attention (suffix rows only)
    eng.hint_layer(layer, s);
    let hid = match (plan, eng.dense()) {
        (Some(plan), Some(dense)) if dense.supports_plan() => plan_attention_hid(
            cfg, eng, dense, plan, layer, x, lens, rope, prefix, pos0, capture,
        )?,
        _ => legacy_attention_hid(cfg, w, eng, layer, x, lens, rope, prefix, pos0, capture)?,
    };

    let n2 = rms_norm(&hid, h, &w.post_norm, cfg.eps);
    let t = Instant::now();
    let (mut ids, mut wts, mut margins) = (Vec::new(), Vec::new(), Vec::new());
    let mut off = 0;
    for &sr in lens {
        let logits = matmul_nt(
            &n2[off * h..(off + sr) * h],
            sr,
            h,
            &w.router,
            cfg.experts,
            threads,
        );
        let (i, wt, mg) = route(cfg, &logits, sr);
        ids.extend(i);
        wts.extend(wt);
        margins.extend(mg);
        off += sr;
    }
    eng.note(Phase::Router, t.elapsed().as_secs_f64());
    let mut y = hid;
    eng.moe_add(layer, &n2, s, &ids, &wts, &mut y)?;
    Ok(LayerOut {
        hidden: y,
        router_ids: ids,
        router_weights: wts,
        router_margins: margins,
    })
}

/// The legacy per-op attention sub-block: pre-norm, engine q|k|v, qk-norms, RoPE,
/// blocked causal attention, engine o and the residual. Returns the block output.
#[allow(clippy::too_many_arguments)]
fn legacy_attention_hid(
    cfg: &TextConfig,
    w: &LayerSmall,
    eng: &dyn LayerEngine,
    layer: usize,
    x: &[f32],
    lens: &[usize],
    rope: &dyn RopeSource,
    prefix: Option<super::model::PrefixKv<'_>>,
    pos0: usize,
    capture: Option<&mut super::cache::Capture>,
) -> Result<Vec<f32>> {
    let (h, nh, nkv, d) = (cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim);
    let kvw = nkv * d;
    let s: usize = lens.iter().sum();
    let n = rms_norm(x, h, &w.input_norm, cfg.eps);
    let (mut q, mut k, v) = eng.qkv(layer, &n, s)?;
    drop(n);
    let t = Instant::now();
    rms_norm_rows(&mut q, d, &w.q_norm, cfg.eps);
    rms_norm_rows(&mut k, d, &w.k_norm, cfg.eps);
    let mut ctx = Vec::with_capacity(s * nh * d);
    // Combined (cached prefix + suffix) K/V, resized lazily and reused across records.
    let (mut ck, mut cv) = (Vec::new(), Vec::new());
    let mut off = 0;
    for (ri, &sr) in lens.iter().enumerate() {
        let rope = rope.rope(ri);
        let (qr, kr) = (
            &mut q[off * nh * d..(off + sr) * nh * d],
            &mut k[off * kvw..(off + sr) * kvw],
        );
        rope.apply_at(qr, sr, nh, pos0);
        rope.apply_at(kr, sr, nkv, pos0);
        let vr = &v[off * kvw..(off + sr) * kvw];
        let (keys, vals, abs0) = match &prefix {
            Some(p) => {
                let need = (p.rows + sr) * kvw;
                if ck.len() < need {
                    ck.resize(need, 0.0);
                    cv.resize(need, 0.0);
                }
                ck[..p.rows * kvw].copy_from_slice(&p.k[..p.rows * kvw]);
                cv[..p.rows * kvw].copy_from_slice(&p.v[..p.rows * kvw]);
                ck[p.rows * kvw..need].copy_from_slice(&kr[..sr * kvw]);
                cv[p.rows * kvw..need].copy_from_slice(&vr[..sr * kvw]);
                (&ck[..need], &cv[..need], p.rows)
            }
            None => (&kr[..sr * kvw], &vr[..sr * kvw], 0),
        };
        ctx.extend(causal_gqa_at(cfg, qr, keys, vals, sr, abs0));
        off += sr;
    }
    eng.note(Phase::Attn, t.elapsed().as_secs_f64());
    // Capture record 0's post-RoPE prefix K/V (the first `rows` rows of k/v belong to
    // record 0). Cold passes only: a warm pass's k/v are suffix rows at pos0 > 0.
    if let Some(cap) = capture {
        let rows = cap.rows();
        if rows > 0 {
            let first = lens.first().copied().unwrap_or(0);
            anyhow::ensure!(
                pos0 == 0 && rows <= first,
                "engine cache capture of {rows} prefix rows needs pos0=0 and a first \
                 record with at least {rows} rows (pos0={pos0}, first={first})"
            );
            anyhow::ensure!(
                k.len() >= rows * kvw && v.len() >= rows * kvw,
                "engine cache capture of {rows} rows needs at least {} K/V values",
                rows * kvw
            );
            cap.layer(layer, &k[..rows * kvw], &v[..rows * kvw])?;
        }
    }
    drop((q, k, v));
    let proj = eng.o_proj(layer, &ctx, s)?;
    drop(ctx);
    Ok(x.iter().zip(&proj).map(|(a, b)| a + b).collect())
}

/// The R2b attention sub-block: the same sequence replayed by the driver's
/// [`BlockPlan`] over the engine's dense slots, with the family's f64-accumulated
/// norm. `chunk: 0` keeps each record one whole attention call, so the blocked GQA
/// kernel sees exactly the same GEMM operands as the legacy path.
#[allow(clippy::too_many_arguments)]
fn plan_attention_hid(
    cfg: &TextConfig,
    eng: &dyn LayerEngine,
    dense: &dyn Dense,
    plan: &BlockPlan,
    layer: usize,
    x: &[f32],
    lens: &[usize],
    rope: &dyn RopeSource,
    prefix: Option<super::model::PrefixKv<'_>>,
    pos0: usize,
    capture: Option<&mut super::cache::Capture>,
) -> Result<Vec<f32>> {
    let (h, kvw) = (cfg.hidden, cfg.kv_heads * cfg.head_dim);
    let s: usize = lens.iter().sum();
    let mut records = Vec::with_capacity(lens.len());
    for (ri, &rows) in lens.iter().enumerate() {
        let (cos, sin) = rope.rope(ri).rows(pos0, rows);
        records.push(PlanRecord { rows, cos, sin });
    }
    let capture_rows = capture.as_ref().map_or(0, |c| c.rows());
    let mut ops = ClefOps {
        cfg,
        dense,
        layer,
        err: None,
    };
    let t = Instant::now();
    let out = plan.run(
        &mut ops,
        PlanInputs {
            x,
            adapter_input: None,
            axial: None,
            records: &records,
            pos0,
            prefix: prefix.map(|p| Prefix {
                k: p.k,
                v: p.v,
                rows: p.rows,
            }),
            chunk: 0,
            capture_rows,
        },
    );
    eng.note(Phase::Attn, t.elapsed().as_secs_f64());
    let out = match out {
        Ok(o) => o,
        Err(e) => {
            // A dense failure carries the engine's own payload (a device failure has
            // already been raised as a panic); the plan's error type cannot.
            if let Some(e) = ops.err.take() {
                return Err(e);
            }
            return Err(anyhow!("clef: the block plan of layer {layer} failed: {e}"));
        }
    };
    if let Some(cap) = capture {
        let rows = cap.rows();
        if rows > 0 {
            let (k, v) = out
                .kv
                .as_ref()
                .ok_or_else(|| anyhow!("the block plan of layer {layer} captured no K/V rows"))?;
            anyhow::ensure!(
                k.len() >= rows * kvw && v.len() >= rows * kvw,
                "engine cache capture of {rows} rows needs at least {} K/V values",
                rows * kvw
            );
            cap.layer(layer, k, v)?;
        }
    }
    anyhow::ensure!(
        out.values.len() == s * h,
        "the block plan of layer {layer} returned {} values, expected {}",
        out.values.len(),
        s * h
    );
    Ok(out.values)
}

/// [`rocket_npu::plan::Backend`] over a Clef engine's dense projections.
///
/// The matmul slots are the engine's resident q|k|v (slot 0) and o (slot 1) weights,
/// the norm is the family's own f64-accumulated RMSNorm (so the replay stays
/// byte-identical) and attention is the same blocked causal GQA kernel the legacy
/// path calls. The plan's key axis is `[cached prefix, record]`, so `kv_start` is 0.
struct ClefOps<'a> {
    cfg: &'a TextConfig,
    dense: &'a dyn Dense,
    layer: usize,
    /// The first dense failure: `rocket_npu::Error` cannot carry an `anyhow` payload,
    /// so [`plan_attention_hid`] returns this one when the replay fails.
    err: Option<anyhow::Error>,
}

impl Backend for ClefOps<'_> {
    fn matmul(
        &mut self,
        w: WeightSlot,
        a: &[f32],
        m: usize,
        k: usize,
    ) -> rocket_npu::Result<Vec<f32>> {
        match self.dense.matmul_slot(self.layer, w.0 as usize, a, m, k) {
            Ok(v) => Ok(v),
            Err(e) => {
                raise_if_device_failure(&e);
                let msg = format!("{e:#}");
                if self.err.is_none() {
                    self.err = Some(e);
                }
                Err(rocket_npu::Error::io("clef plan", 0).with_detail(msg))
            }
        }
    }

    fn rms_norm(&mut self, x: &[f32], gamma: &[f32], d: usize, eps: f32) -> Vec<f32> {
        let mut y = x.to_vec();
        rms_norm_rows(&mut y, d, gamma, eps);
        y
    }

    fn attention(&mut self, call: AttnCall<'_>) -> rocket_npu::Result<Vec<f32>> {
        assert_eq!(
            call.kv_start, 0,
            "the Clef block plan attends from the start of its key axis"
        );
        let n_q = call.q.len() / (call.heads * call.head_dim);
        Ok(causal_gqa_at(
            self.cfg,
            call.q,
            call.k,
            call.v,
            n_q,
            call.q_start,
        ))
    }
}

// ---------------------------------------------------------------------------------------
// workers and dense projections for the host emulation (`Int8Emu`) and the CPU fallback

/// Host emulation of exactly what the NPU worker computes: W8A8 group-wise matmuls with
/// int32-exact group partials (see `int8.rs`), SiLU*mul and the quantization of the
/// intermediate on the host.
pub struct EmuWorker {
    pub dims: Dims,
}

impl EmuWorker {
    pub fn new(dims: Dims) -> Self {
        Self { dims }
    }
}

impl ExpertWorker for EmuWorker {
    fn run(
        &mut self,
        rec: &ExpertRecord<'_>,
        x: &[f32],
        m: usize,
        out: &mut [f32],
        t: &mut ExpertTimes,
    ) -> Result<()> {
        let Dims {
            hidden: h,
            inter: i,
            gu_group: gg,
            down_group: dg,
        } = self.dims;
        let t0 = Instant::now();
        let (mut aq, mut a_s) = (vec![0i8; m * h], vec![0f32; m * h / gg]);
        quantize_rows(x, h, gg, &mut aq, &mut a_s, false);
        let mut gu_s = vec![0f32; rec.gu_scales.len()];
        f16_scales_to_f32(rec.gu_scales, &mut gu_s);
        t.quant += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let mut gu = vec![0f32; m * 2 * i];
        emu_matmul_gw(
            &aq,
            &a_s,
            m,
            h,
            rec.gu_codes,
            &gu_s,
            2 * i,
            gg,
            &mut gu,
            false,
        );
        t.npu += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let mut act = vec![0f32; m * i];
        for (a, row) in act.chunks_mut(i).zip(gu.chunks(2 * i)) {
            for j in 0..i {
                a[j] = silu(row[j]) * row[i + j];
            }
        }
        t.glue += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let (mut aq2, mut a_s2) = (vec![0i8; m * i], vec![0f32; m * i / dg]);
        quantize_rows(&act, i, dg, &mut aq2, &mut a_s2, false);
        let mut dn_s = vec![0f32; rec.down_scales.len()];
        f16_scales_to_f32(rec.down_scales, &mut dn_s);
        t.quant += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        emu_matmul_gw(&aq2, &a_s2, m, i, rec.down_codes, &dn_s, h, dg, out, false);
        t.npu += t0.elapsed().as_secs_f64();
        Ok(())
    }
}

/// Attention projections computed by the host emulation of the W8A8 path.
pub struct EmuDense {
    pack: Arc<dyn ClefStore>,
    cfg: TextConfig,
}

impl EmuDense {
    pub fn new(pack: Arc<dyn ClefStore>, cfg: TextConfig) -> Self {
        Self { pack, cfg }
    }
}

impl Dense for EmuDense {
    fn label(&self) -> String {
        format!(
            "int8 {} W8A8 (host emulation)",
            self.pack.dims().group_label()
        )
    }

    fn qkv(&self, layer: usize, n: &[f32], s: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let (h, d) = (self.cfg.hidden, self.cfg.head_dim);
        let g = self.pack.resident_group();
        let (mut aq, mut a_s) = (vec![0i8; s * h], vec![0f32; s * h / g]);
        quantize_rows(n, h, g, &mut aq, &mut a_s, true);
        let pre = format!("thinker.model.layers.{layer}.self_attn.");
        let one = |name: &str, rows: usize| -> Result<Vec<f32>> {
            let (codes, scales) = self
                .pack
                .resident_linear(&format!("{pre}{name}"), rows, h)?;
            let mut out = vec![0f32; s * rows];
            emu_matmul_gw(&aq, &a_s, s, h, &codes, &scales, rows, g, &mut out, true);
            Ok(out)
        };
        let q = one("q_proj", self.cfg.heads * d)?;
        let k = one("k_proj", self.cfg.kv_heads * d)?;
        let v = one("v_proj", self.cfg.kv_heads * d)?;
        Ok((q, k, v))
    }

    fn o_proj(&self, layer: usize, ctx: &[f32], s: usize) -> Result<Vec<f32>> {
        let (h, kk) = (self.cfg.hidden, self.cfg.heads * self.cfg.head_dim);
        let g = self.pack.resident_group();
        let (mut aq, mut a_s) = (vec![0i8; s * kk], vec![0f32; s * kk / g]);
        quantize_rows(ctx, kk, g, &mut aq, &mut a_s, true);
        let name = format!("thinker.model.layers.{layer}.self_attn.o_proj");
        let (codes, scales) = self.pack.resident_linear(&name, h, kk)?;
        let mut out = vec![0f32; s * h];
        emu_matmul_gw(&aq, &a_s, s, kk, &codes, &scales, h, g, &mut out, true);
        Ok(out)
    }
}

/// Attention projections on the CPU in f32 from the dequantized int8 weights
/// (`ROCKET_CLEF_ATTN_DEVICE=cpu`).
pub struct CpuDense {
    pack: Arc<dyn ClefStore>,
    cfg: TextConfig,
    threads: usize,
}

impl CpuDense {
    pub fn new(pack: Arc<dyn ClefStore>, cfg: TextConfig, threads: usize) -> Self {
        Self { pack, cfg, threads }
    }
}

impl Dense for CpuDense {
    fn label(&self) -> String {
        "f32 on the CPU (dequantized int8)".into()
    }

    fn qkv(&self, layer: usize, n: &[f32], s: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let (h, d) = (self.cfg.hidden, self.cfg.head_dim);
        let pre = format!("thinker.model.layers.{layer}.self_attn.");
        let one = |name: &str, rows: usize| -> Result<Vec<f32>> {
            let w = self.pack.dequant_linear(&format!("{pre}{name}"), rows, h)?;
            Ok(matmul_nt(n, s, h, &w, rows, self.threads))
        };
        let q = one("q_proj", self.cfg.heads * d)?;
        let k = one("k_proj", self.cfg.kv_heads * d)?;
        let v = one("v_proj", self.cfg.kv_heads * d)?;
        Ok((q, k, v))
    }

    fn o_proj(&self, layer: usize, ctx: &[f32], s: usize) -> Result<Vec<f32>> {
        let (h, kk) = (self.cfg.hidden, self.cfg.heads * self.cfg.head_dim);
        let name = format!("thinker.model.layers.{layer}.self_attn.o_proj");
        let w = self.pack.dequant_linear(&name, h, kk)?;
        Ok(matmul_nt(ctx, s, kk, &w, h, self.threads))
    }
}

/// What the placement env vars select.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnDevice {
    Cpu,
    /// The NPU on an NPU build, the host emulation of it otherwise.
    Npu,
}

/// `ROCKET_CLEF_ATTN_DEVICE=cpu|npu` (default npu).
pub fn attn_device_from_env() -> Result<AttnDevice> {
    match std::env::var("ROCKET_CLEF_ATTN_DEVICE").ok().as_deref() {
        None | Some("") | Some("npu") => Ok(AttnDevice::Npu),
        Some("cpu") => Ok(AttnDevice::Cpu),
        Some(o) => bail!("ROCKET_CLEF_ATTN_DEVICE={o}: expected cpu or npu"),
    }
}

/// `ROCKET_CLEF_EMU=1`: the host emulation of the NPU path on any host.
pub fn emu_from_env() -> bool {
    std::env::var("ROCKET_CLEF_EMU").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// `ROCKET_CLEF_DEPTH` read-ahead buffers (default 8, 4.57 MiB each).
pub fn depth_from_env() -> usize {
    std::env::var("ROCKET_CLEF_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&d: &usize| d >= 1)
        .unwrap_or(8)
}

/// Expert-reader threads (`ROCKET_CLEF_READERS`, default 2). One thread issues one
/// O_DIRECT read at a time; two keep the NVMe queue busy without thrashing it (four was
/// measured 2.5x worse on the shared board). The converters restore the stream order.
pub fn readers_from_env() -> usize {
    std::env::var("ROCKET_CLEF_READERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&d: &usize| (1..=4).contains(&d))
        .unwrap_or(2)
}

/// Build the host-emulation engine over an opened pack.
pub fn emu_engine(
    pack: Arc<dyn ClefStore>,
    cfg: TextConfig,
    threads: usize,
    attn: AttnDevice,
) -> PackEngine {
    let dims = pack.dims();
    let dense: Box<dyn Dense> = match attn {
        AttnDevice::Npu => Box::new(EmuDense::new(pack.clone(), cfg.clone())),
        AttnDevice::Cpu => Box::new(CpuDense::new(pack.clone(), cfg.clone(), threads)),
    };
    let workers: Vec<Box<dyn ExpertWorker>> = (0..threads.saturating_sub(1).max(1))
        .map(|_| Box::new(EmuWorker::new(dims)) as Box<dyn ExpertWorker>)
        .collect();
    PackEngine::new(
        format!(
            "int8 {} W8A8 host emulation, streamed experts",
            dims.group_label()
        ),
        cfg,
        pack,
        dense,
        workers,
        depth_from_env(),
        true,
    )
}

#[cfg(test)]
mod tests;
