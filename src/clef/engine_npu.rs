//! The NPU side of the Clef engine (aarch64 `npu` builds): `I8Context` based expert
//! workers (three contexts, one worker each, one expert per core) and the resident
//! attention projections.
//!
//! The matmuls are the group-wise W8A8 path of the driver (`I8Context::matmul_gw`): the
//! activation is quantized per row per group on the host (`int8::quantize_rows`), the NPU
//! computes exact int32 group partials, the host applies `a_scale * w_scale` and sums in
//! f32. `Int8Emu` (engine.rs) is the host twin of exactly this.

use super::engine::{
    AttnDevice, ClefStore, CpuDense, Dense, ExpertTimes, ExpertWorker, PackEngine, depth_from_env,
};
use super::int8::{f16_scales_to_f32, m_chunks, quantize_rows};
use super::model::{TextConfig, silu};
use super::pack::format::{Dims, ExpertRecord};
use anyhow::Result;
use rocket_npu::matmul::{I8Context, I8Weight};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The pack's resident weights are packed with this nominal M (the canonical tiling makes
/// them valid for every M).
const PACK_M: usize = 128;

/// A device failure with the shape that triggered it; [`NpuFailure::raise`] turns it into
/// the typed panic payload the server maps (NOMEM -> 503, dead device -> exit).
#[derive(Debug)]
pub struct NpuFailure {
    pub op: &'static str,
    pub rc: i32,
    pub m: usize,
    pub k: usize,
    pub n: usize,
}

impl std::fmt::Display for NpuFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} failed (rc={}, m={} k={} n={})",
            self.op, self.rc, self.m, self.k, self.n
        )
    }
}

impl std::error::Error for NpuFailure {}

impl NpuFailure {
    pub fn raise(&self) -> ! {
        eprintln!("clef: NPU op {self}");
        std::panic::panic_any(crate::rocket::OpFailure {
            error: crate::rocket::Error {
                op: self.op,
                rc: self.rc,
            },
            m: self.m,
            k: self.k,
            n: self.n,
        })
    }
}

fn fail(e: rocket_npu::Error, m: usize, k: usize, n: usize) -> anyhow::Error {
    anyhow::Error::new(NpuFailure {
        op: e.op(),
        rc: e.status().code(),
        m,
        k,
        n,
    })
}

/// `out[m, n] = x[m, k] . W^T` through `matmul_gw`, chunked and padded to shape classes.
#[allow(clippy::too_many_arguments)]
fn gw_matmul(
    ctx: &mut I8Context,
    w: &I8Weight,
    w_scales: &[f32],
    x: &[f32],
    m: usize,
    k: usize,
    n: usize,
    group: usize,
    parallel: bool,
    out: &mut [f32],
    t: &mut ExpertTimes,
) -> Result<()> {
    let ng = k / group;
    for (start, rows, mp) in m_chunks(m) {
        let t0 = Instant::now();
        let mut q = vec![0i8; mp * k];
        let mut sc = vec![1f32; mp * ng];
        quantize_rows(
            &x[start * k..(start + rows) * k],
            k,
            group,
            &mut q[..rows * k],
            &mut sc[..rows * ng],
            parallel,
        );
        t.quant += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let mut c = vec![0f32; mp * n];
        ctx.matmul_gw(mp, k, n, &q, &sc, w_scales, &mut c, w)
            .map_err(|e| fail(e, rows, k, n))?;
        t.npu += t0.elapsed().as_secs_f64();
        out[start * n..(start + rows) * n].copy_from_slice(&c[..rows * n]);
    }
    Ok(())
}

/// One NPU core's expert slot: a one-worker context with a resident gate|up weight
/// (`K=hidden, N=2*inter`) and a resident down weight, rewritten per expert.
pub struct NpuWorker {
    ctx: I8Context,
    gu: I8Weight,
    dn: I8Weight,
    dims: Dims,
    gu_s: Vec<f32>,
    dn_s: Vec<f32>,
}

impl NpuWorker {
    pub fn new(core: usize, dims: Dims) -> Result<Self> {
        let Dims {
            hidden: h,
            inter: i,
            gu_group: gg,
            down_group: dg,
        } = dims;
        let mut ctx = I8Context::new_at(1, core).map_err(|e| fail(e, 0, h, 2 * i))?;
        let gu = ctx
            .pack_weight_gw(PACK_M, h, 2 * i, &vec![0i8; 2 * i * h], gg)
            .map_err(|e| fail(e, PACK_M, h, 2 * i))?;
        let dn = ctx
            .pack_weight_gw(PACK_M, i, h, &vec![0i8; h * i], dg)
            .map_err(|e| fail(e, PACK_M, i, h))?;
        Ok(Self {
            ctx,
            gu,
            dn,
            dims,
            gu_s: vec![0.0; 2 * i * (h / gg)],
            dn_s: vec![0.0; h * (i / dg)],
        })
    }
}

impl ExpertWorker for NpuWorker {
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
        self.ctx
            .rewrite_weight_gw(&mut self.gu, rec.gu_codes)
            .map_err(|e| fail(e, 0, h, 2 * i))?;
        self.ctx
            .rewrite_weight_gw(&mut self.dn, rec.down_codes)
            .map_err(|e| fail(e, 0, i, h))?;
        f16_scales_to_f32(rec.gu_scales, &mut self.gu_s);
        f16_scales_to_f32(rec.down_scales, &mut self.dn_s);
        t.rewrite += t0.elapsed().as_secs_f64();
        let mut gu = vec![0f32; m * 2 * i];
        gw_matmul(
            &mut self.ctx,
            &self.gu,
            &self.gu_s,
            x,
            m,
            h,
            2 * i,
            gg,
            false,
            &mut gu,
            t,
        )?;
        let t0 = Instant::now();
        let mut act = vec![0f32; m * i];
        for (a, row) in act.chunks_mut(i).zip(gu.chunks(2 * i)) {
            for j in 0..i {
                a[j] = silu(row[j]) * row[i + j];
            }
        }
        t.glue += t0.elapsed().as_secs_f64();
        gw_matmul(
            &mut self.ctx,
            &self.dn,
            &self.dn_s,
            &act,
            m,
            i,
            h,
            dg,
            false,
            out,
            t,
        )
    }

    fn trim(&mut self, keep_bytes: usize) {
        self.ctx.trim_to_budget(keep_bytes);
    }

    fn bo_bytes(&self) -> usize {
        self.gu.bytes() + self.dn.bytes() + self.ctx.scratch_bytes()
    }
}

/// The streamed attention slots: one fused q|k|v weight and one `o` weight, rewritten
/// from the pack's resident tensors at the start of each layer. The layer is tracked so
/// the two projections (and the two plan slots) of one layer share one rewrite.
struct Inner {
    ctx: I8Context,
    qkv: I8Weight,
    o: I8Weight,
    qkv_s: Vec<f32>,
    o_s: Vec<f32>,
    loaded: Option<usize>,
}

/// Attention projections on the NPU, streamed per layer.
///
/// The 48 layers' q|k|v and `o` weights used to be resident (927 MiB of BOs). A pack has
/// them already; one rewrite slot per projection costs ~15-20 ms per layer (~0.6 s per
/// pass) and leaves the device with the two slots and the scratch only.
pub struct NpuDense {
    pack: Arc<dyn ClefStore>,
    inner: Mutex<Inner>,
    cfg: TextConfig,
    group: usize,
    /// Resident BO bytes of the two slots (computed at build).
    bytes: usize,
}

impl NpuDense {
    pub fn new(pack: Arc<dyn ClefStore>, cfg: &TextConfig) -> Result<Self> {
        let t0 = Instant::now();
        let (h, d) = (cfg.hidden, cfg.head_dim);
        let g = pack.resident_group();
        let (qn, kn) = (cfg.heads * d, cfg.kv_heads * d);
        let mut ctx = I8Context::new_at(3, 0).map_err(|e| fail(e, 0, h, qn))?;
        let qkv = ctx
            .pack_weight_gw(PACK_M, h, qn + 2 * kn, &vec![0i8; (qn + 2 * kn) * h], g)
            .map_err(|e| fail(e, PACK_M, h, qn + 2 * kn))?;
        let o = ctx
            .pack_weight_gw(PACK_M, qn, h, &vec![0i8; h * qn], g)
            .map_err(|e| fail(e, PACK_M, qn, h))?;
        let bytes = qkv.bytes() + o.bytes();
        eprintln!(
            "clef: attention projections streamed through two slots ({:.1} MiB of BOs) in {:.1}s",
            bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );
        Ok(Self {
            pack,
            inner: Mutex::new(Inner {
                ctx,
                qkv,
                o,
                qkv_s: vec![0.0; (qn + 2 * kn) * (h / g)],
                o_s: vec![0.0; h * (qn / g)],
                loaded: None,
            }),
            cfg: cfg.clone(),
            group: g,
            bytes,
        })
    }

    /// Rewrite both slots from layer `layer`'s resident tensors when they hold another
    /// layer's weights.
    fn ensure(&self, inner: &mut Inner, layer: usize) -> Result<()> {
        if inner.loaded == Some(layer) {
            return Ok(());
        }
        let (h, d) = (self.cfg.hidden, self.cfg.head_dim);
        let (qn, kn) = (self.cfg.heads * d, self.cfg.kv_heads * d);
        let g = self.group;
        let pre = format!("thinker.model.layers.{layer}.self_attn.");
        let mut codes: Vec<i8> = Vec::with_capacity((qn + 2 * kn) * h);
        let mut scales: Vec<f32> = Vec::with_capacity((qn + 2 * kn) * (h / g));
        for (name, rows) in [("q_proj", qn), ("k_proj", kn), ("v_proj", kn)] {
            let (c, s) = self
                .pack
                .resident_linear(&format!("{pre}{name}"), rows, h)?;
            codes.extend_from_slice(&c);
            scales.extend_from_slice(&s);
        }
        let Inner {
            ctx,
            qkv,
            o,
            qkv_s,
            o_s,
            ..
        } = inner;
        ctx.rewrite_weight_gw(qkv, &codes)
            .map_err(|e| fail(e, 0, h, qn + 2 * kn))?;
        qkv_s.clear();
        qkv_s.extend_from_slice(&scales);
        let (oc, os) = self.pack.resident_linear(&format!("{pre}o_proj"), h, qn)?;
        ctx.rewrite_weight_gw(o, &oc)
            .map_err(|e| fail(e, 0, qn, h))?;
        o_s.clear();
        o_s.extend_from_slice(&os);
        inner.loaded = Some(layer);
        Ok(())
    }
}

impl Dense for NpuDense {
    fn label(&self) -> String {
        format!("int8 g{} W8A8 on the NPU (streamed)", self.group)
    }

    fn qkv(&self, layer: usize, n: &[f32], s: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let (h, d) = (self.cfg.hidden, self.cfg.head_dim);
        let (qn, kn) = (self.cfg.heads * d, self.cfg.kv_heads * d);
        let total = qn + 2 * kn;
        let mut out = vec![0f32; s * total];
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure(&mut inner, layer)?;
        let Inner {
            ctx, qkv, qkv_s, ..
        } = &mut *inner;
        gw_matmul(
            ctx,
            qkv,
            qkv_s,
            n,
            s,
            h,
            total,
            self.group,
            true,
            &mut out,
            &mut ExpertTimes::default(),
        )?;
        let (mut q, mut k, mut v) = (
            Vec::with_capacity(s * qn),
            Vec::with_capacity(s * kn),
            Vec::with_capacity(s * kn),
        );
        for row in out.chunks(total) {
            q.extend_from_slice(&row[..qn]);
            k.extend_from_slice(&row[qn..qn + kn]);
            v.extend_from_slice(&row[qn + kn..]);
        }
        Ok((q, k, v))
    }

    fn o_proj(&self, layer: usize, ctx_in: &[f32], s: usize) -> Result<Vec<f32>> {
        let (h, kk) = (self.cfg.hidden, self.cfg.heads * self.cfg.head_dim);
        let mut out = vec![0f32; s * h];
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure(&mut inner, layer)?;
        let Inner { ctx, o, o_s, .. } = &mut *inner;
        gw_matmul(
            ctx,
            o,
            o_s,
            ctx_in,
            s,
            kk,
            h,
            self.group,
            true,
            &mut out,
            &mut ExpertTimes::default(),
        )?;
        Ok(out)
    }

    fn trim(&self, keep_bytes: usize) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.ctx.trim_to_budget(keep_bytes);
    }

    fn matmul_slot(
        &self,
        layer: usize,
        slot: usize,
        x: &[f32],
        m: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let (h, d) = (self.cfg.hidden, self.cfg.head_dim);
        let qn = self.cfg.heads * d;
        let kn = self.cfg.kv_heads * d;
        let n = match slot {
            0 => qn + 2 * kn,
            1 => h,
            other => anyhow::bail!("clef: no dense projection slot {other}"),
        };
        debug_assert_eq!(k, if slot == 0 { h } else { qn }, "slot {slot} input width");
        let mut out = vec![0f32; m * n];
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure(&mut inner, layer)?;
        let Inner {
            ctx,
            qkv,
            qkv_s,
            o,
            o_s,
            ..
        } = &mut *inner;
        let (w, ws) = if slot == 0 {
            (&mut *qkv, &qkv_s[..])
        } else {
            (&mut *o, &o_s[..])
        };
        gw_matmul(
            ctx,
            w,
            ws,
            x,
            m,
            k,
            n,
            self.group,
            true,
            &mut out,
            &mut ExpertTimes::default(),
        )?;
        Ok(out)
    }

    fn supports_plan(&self) -> bool {
        true
    }

    fn bo_bytes(&self) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.bytes + inner.ctx.scratch_bytes()
    }
}

/// `ROCKET_CLEF_CONSUMERS` expert consumers (default 3 = one per NPU core).
fn consumers_from_env() -> usize {
    std::env::var("ROCKET_CLEF_CONSUMERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| (1..=6).contains(&n))
        .unwrap_or(3)
}

/// The NPU engine: three one-worker expert contexts + resident attention projections.
pub fn npu_engine(
    pack: Arc<dyn ClefStore>,
    cfg: TextConfig,
    threads: usize,
    attn: AttnDevice,
) -> Result<PackEngine> {
    let dims = pack.dims();
    let dense: Box<dyn Dense> = match attn {
        AttnDevice::Npu => Box::new(NpuDense::new(pack.clone(), &cfg)?),
        AttnDevice::Cpu => Box::new(CpuDense::new(pack.clone(), cfg.clone(), threads)),
    };
    let n = consumers_from_env();
    let mut workers: Vec<Box<dyn ExpertWorker>> = Vec::with_capacity(n);
    for core in 0..n {
        workers.push(Box::new(NpuWorker::new(core, dims)?));
    }
    if crate::util::mem::mem_log_enabled() {
        let slots: Vec<usize> = workers.iter().map(|w| w.bo_bytes()).collect();
        let total: usize = slots.iter().sum();
        eprintln!(
            "clef:   expert slots {:.1} MiB total ({:.1} MiB per worker, {} workers)",
            crate::util::mem::bytes_to_mib(total),
            crate::util::mem::bytes_to_mib(total) / slots.len().max(1) as f64,
            slots.len()
        );
    }
    Ok(PackEngine::new(
        format!(
            "int8 {} on the NPU, streamed experts ({n} contexts x 1 worker)",
            dims.group_label()
        ),
        cfg,
        pack,
        dense,
        workers,
        depth_from_env(),
        true,
    ))
}
