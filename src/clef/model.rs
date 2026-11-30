//! Clef-Omni thinker text decoder (Qwen3-Omni-30B-A3B MoE) in plain f32 on the CPU,
//! streaming ONE decoder layer at a time from the BF16 safetensors shards.
//!
//! Reference math: `tools/clef_reference.py::manual_layer` (documented there; it equals
//! the transformers layer to ~2e-7 relative). Per layer, pre-norm residual blocks:
//! `h = x + Attn(RMSNorm_in(x))`, `y = h + MoE(RMSNorm_post(h))`.
//!
//! * Attention: 32 q heads / 4 kv heads / head_dim 128, per-head QK RMSNorm before RoPE,
//!   causal softmax, GQA (`q head h` reads `kv head h / 8`).
//! * RoPE: theta 1e6, rotate-half layout. Qwen3-Omni's *interleaved* mRoPE section
//!   `[24, 20, 20]` only chooses, per frequency slot, which of the (time, height, width)
//!   position streams drives the angle (`apply_interleaved_mrope`: slot `j` takes the
//!   height stream if `j % 3 == 1 && j < 60`, the width stream if `j % 3 == 2 && j < 60`,
//!   else the time stream). For text-only input the three streams are the same arange,
//!   so every slot's angle is `t * theta^(-2j/128)`: plain RoPE (verified against the
//!   oracle, which runs the real HF rotary module).
//! * MoE: router softmax over 128 -> top-8 -> renormalize; SwiGLU experts with
//!   intermediate 768; no shared expert.
//!
//! The expert weights come through [`ExpertSource`] (phase 6 swaps the source); this
//! module's implementation widens them from the BF16 shards one expert at a time inside
//! the expert-parallel loop, so the peak is the attention weights plus
//! `threads x 18 MiB`, not a layer's 2.4 GB.

use super::cache;
use super::math::{dot, matmul_nt};
use super::media::{MediaFeatures, Positions};
use super::st::{SafeFile, TensorInfo};
use crate::util::plan::PlanSwitch;
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use rocket_npu::plan::{AttnMask, BlockPlan, DenseSpec, Mlp, Qkv, RopeSpec, WeightSlot};
use std::collections::BTreeMap;
use std::path::Path;

/// Text decoder hyper-parameters (`thinker_config.text_config` of `config.json`).
#[derive(Debug, Clone)]
pub struct TextConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub eps: f32,
    pub theta: f64,
    pub norm_topk: bool,
}

impl TextConfig {
    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let v: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&p).with_context(|| format!("read {}", p.display()))?,
        )?;
        let t = &v["thinker_config"]["text_config"];
        let u = |k: &str| -> Result<usize> {
            t[k].as_u64()
                .map(|x| x as usize)
                .with_context(|| format!("text_config.{k} missing"))
        };
        let c = Self {
            hidden: u("hidden_size")?,
            layers: u("num_hidden_layers")?,
            heads: u("num_attention_heads")?,
            kv_heads: u("num_key_value_heads")?,
            head_dim: u("head_dim")?,
            experts: u("num_experts")?,
            top_k: u("num_experts_per_tok")?,
            inter: u("moe_intermediate_size")?,
            eps: t["rms_norm_eps"].as_f64().context("rms_norm_eps")? as f32,
            // transformers 5 moves it under `rope_parameters` (the AutoRound export).
            theta: t["rope_theta"]
                .as_f64()
                .or_else(|| t["rope_parameters"]["rope_theta"].as_f64())
                .context("rope_theta (or rope_parameters.rope_theta)")?,
            norm_topk: t["norm_topk_prob"].as_bool().unwrap_or(true),
        };
        if t["shared_expert_intermediate_size"].as_u64().unwrap_or(0) != 0 {
            bail!("a shared expert is not supported");
        }
        if !t["mlp_only_layers"].as_array().is_none_or(|a| a.is_empty()) {
            bail!("dense (mlp_only) layers are not supported");
        }
        Ok(c)
    }
}

/// One expert's SwiGLU weights, f32.
pub struct ExpertWeights {
    /// `[inter, hidden]`
    pub gate: Vec<f32>,
    /// `[inter, hidden]`
    pub up: Vec<f32>,
    /// `[hidden, inter]`
    pub down: Vec<f32>,
}

/// Supplies a layer's expert weights, one expert at a time (called from the expert
/// parallel loop, hence `Sync`).
pub trait ExpertSource: Sync {
    fn expert(&self, layer: usize, expert: usize) -> Result<ExpertWeights>;
}

/// Index + mmaps of all shards.
pub struct Shards {
    files: Vec<SafeFile>,
    map: BTreeMap<String, usize>,
}

impl Shards {
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_with(dir, |k| {
            k.starts_with("thinker.model.") || k == "thinker.lm_head.weight"
        })
    }

    /// Open only the shards that hold a tensor `keep` accepts (the vision tower reads
    /// `thinker.visual.*`, which sits in other shards than the text decoder).
    pub fn open_with(dir: &Path, keep: impl Fn(&str) -> bool) -> Result<Self> {
        let p = dir.join("model.safetensors.index.json");
        let idx: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&p).with_context(|| format!("read {}", p.display()))?,
        )?;
        let wm = idx["weight_map"]
            .as_object()
            .context("index has no weight_map")?;
        let mut names: Vec<String> = Vec::new();
        let mut map = BTreeMap::new();
        for (k, v) in wm {
            if !keep(k) {
                continue;
            }
            let f = v.as_str().context("shard name")?.to_string();
            let i = match names.iter().position(|n| *n == f) {
                Some(i) => i,
                None => {
                    names.push(f);
                    names.len() - 1
                }
            };
            map.insert(k.clone(), i);
        }
        let files = names
            .iter()
            .map(|n| SafeFile::open(&dir.join(n)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { files, map })
    }

    pub fn get(&self, name: &str) -> Result<(&SafeFile, &TensorInfo)> {
        let i = *self
            .map
            .get(name)
            .with_context(|| format!("{name}: not in the shard index"))?;
        let f = &self.files[i];
        let t = f
            .tensors
            .get(name)
            .with_context(|| format!("{name}: missing from its shard"))?;
        Ok((f, t))
    }

    pub fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let (f, t) = self.get(name)?;
        if t.shape != shape {
            bail!("{name}: shape {:?}, expected {shape:?}", t.shape);
        }
        Ok(f.to_f32(t))
    }

    /// Drop every shard's resident mapped pages from this process (page cache stays).
    pub fn release(&self) {
        self.files.iter().for_each(SafeFile::release);
    }
}

/// [`ExpertSource`] over the BF16 shards (`...mlp.experts.E.{gate,up,down}_proj.weight`).
pub struct ShardExperts<'a> {
    pub shards: &'a Shards,
    pub cfg: &'a TextConfig,
}

impl ExpertSource for ShardExperts<'_> {
    fn expert(&self, layer: usize, e: usize) -> Result<ExpertWeights> {
        let (h, i) = (self.cfg.hidden, self.cfg.inter);
        let p = format!("thinker.model.layers.{layer}.mlp.experts.{e}.");
        Ok(ExpertWeights {
            gate: self.shards.f32(&format!("{p}gate_proj.weight"), &[i, h])?,
            up: self.shards.f32(&format!("{p}up_proj.weight"), &[i, h])?,
            down: self.shards.f32(&format!("{p}down_proj.weight"), &[h, i])?,
        })
    }
}

/// Everything of a decoder layer except the experts.
#[derive(Clone)]
pub struct LayerWeights {
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub o: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// Router `[experts, hidden]`.
    pub router: Vec<f32>,
}

impl LayerWeights {
    pub fn load(shards: &Shards, cfg: &TextConfig, l: usize) -> Result<Self> {
        let (h, d) = (cfg.hidden, cfg.head_dim);
        let p = format!("thinker.model.layers.{l}.");
        let g = |n: &str, shape: &[usize]| shards.f32(&format!("{p}{n}"), shape);
        Ok(Self {
            input_norm: g("input_layernorm.weight", &[h])?,
            post_norm: g("post_attention_layernorm.weight", &[h])?,
            q: g("self_attn.q_proj.weight", &[cfg.heads * d, h])?,
            k: g("self_attn.k_proj.weight", &[cfg.kv_heads * d, h])?,
            v: g("self_attn.v_proj.weight", &[cfg.kv_heads * d, h])?,
            o: g("self_attn.o_proj.weight", &[h, cfg.heads * d])?,
            q_norm: g("self_attn.q_norm.weight", &[d])?,
            k_norm: g("self_attn.k_norm.weight", &[d])?,
            router: g("mlp.gate.weight", &[cfg.experts, h])?,
        })
    }
}

/// The small per-layer tensors an engine-driven layer still needs on the host (the big
/// projections and the experts are the engine's).
#[derive(Clone)]
pub struct LayerSmall {
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// Router `[experts, hidden]`.
    pub router: Vec<f32>,
}

impl From<LayerWeights> for LayerSmall {
    fn from(w: LayerWeights) -> Self {
        Self {
            input_norm: w.input_norm,
            post_norm: w.post_norm,
            q_norm: w.q_norm,
            k_norm: w.k_norm,
            router: w.router,
        }
    }
}

/// Where the backbone gets everything but the activations: per-layer dense weights, the
/// experts, the embedding rows and the final norm. Two implementations: the BF16 shards
/// ([`ShardWeights`]) and a Clef pack (`pack::PackedWeights`, int8 + scales dequantized
/// to f32 on the CPU).
pub trait WeightSource: Sync {
    /// Everything of layer `l` except the experts, widened to f32.
    fn layer_weights(&self, l: usize) -> Result<LayerWeights>;
    /// Only the small tensors of layer `l` (norms, router); sources override it to skip
    /// widening the attention projections an engine computes itself.
    fn layer_small(&self, l: usize) -> Result<LayerSmall> {
        Ok(self.layer_weights(l)?.into())
    }
    fn experts(&self) -> &dyn ExpertSource;
    /// Embedding row of token `id` into `out` (`hidden` long).
    fn embed_row(&self, id: u32, out: &mut [f32]) -> Result<()>;
    fn final_norm(&self) -> Result<Vec<f32>>;
    /// Drop this source's resident mapped pages (called after every layer).
    fn release(&self);
}

/// [`WeightSource`] over the BF16 checkpoint shards.
pub struct ShardWeights {
    shards: Shards,
    cfg: TextConfig,
}

impl ShardWeights {
    pub fn open(dir: &Path, cfg: TextConfig) -> Result<Self> {
        Ok(Self {
            shards: Shards::open(dir)?,
            cfg,
        })
    }
}

impl ExpertSource for ShardWeights {
    fn expert(&self, layer: usize, e: usize) -> Result<ExpertWeights> {
        ShardExperts {
            shards: &self.shards,
            cfg: &self.cfg,
        }
        .expert(layer, e)
    }
}

impl WeightSource for ShardWeights {
    fn layer_weights(&self, l: usize) -> Result<LayerWeights> {
        LayerWeights::load(&self.shards, &self.cfg, l)
    }

    fn experts(&self) -> &dyn ExpertSource {
        self
    }

    fn embed_row(&self, id: u32, out: &mut [f32]) -> Result<()> {
        let (f, t) = self.shards.get("thinker.model.embed_tokens.weight")?;
        f.row_f32(t, id as usize, out)
    }

    fn final_norm(&self) -> Result<Vec<f32>> {
        self.shards
            .f32("thinker.model.norm.weight", &[self.cfg.hidden])
    }

    fn release(&self) {
        self.shards.release();
    }
}

/// `cos`/`sin` tables `[positions, head_dim / 2]` (the second half of the head repeats
/// them: rotate-half layout).
pub struct Rope {
    half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rope {
    pub fn new(cfg: &TextConfig, positions: usize) -> Self {
        let half = cfg.head_dim / 2;
        // torch: inv_freq = 1 / theta ** (arange(0, D, 2) / D) in f32, angle in f32.
        let inv: Vec<f32> = (0..half)
            .map(|j| (1.0 / cfg.theta.powf((2 * j) as f64 / cfg.head_dim as f64)) as f32)
            .collect();
        let mut cos = Vec::with_capacity(positions * half);
        let mut sin = Vec::with_capacity(positions * half);
        for t in 0..positions {
            for &f in &inv {
                let a = t as f32 * f;
                cos.push((a as f64).cos() as f32);
                sin.push((a as f64).sin() as f32);
            }
        }
        Self { half, cos, sin }
    }

    /// Tables for explicit 3-D mRoPE positions (one row per token): frequency slot `j`
    /// reads the stream [`Positions::stream_of_slot`] picks. With three equal streams
    /// (text) this is bit-identical to [`Rope::new`].
    pub fn from_positions(cfg: &TextConfig, pos: &Positions) -> Self {
        let half = cfg.head_dim / 2;
        let inv: Vec<f32> = (0..half)
            .map(|j| (1.0 / cfg.theta.powf((2 * j) as f64 / cfg.head_dim as f64)) as f32)
            .collect();
        let s = pos.len();
        let mut cos = Vec::with_capacity(s * half);
        let mut sin = Vec::with_capacity(s * half);
        for t in 0..s {
            for (j, &f) in inv.iter().enumerate() {
                let a = pos.stream(Positions::stream_of_slot(j))[t] * f;
                cos.push((a as f64).cos() as f32);
                sin.push((a as f64).sin() as f32);
            }
        }
        Self { half, cos, sin }
    }

    /// The `cos`/`sin` table rows of positions `pos0 .. pos0 + rows`
    /// (`[rows, head_dim / 2]` each). The block plan takes the tables per record.
    pub(crate) fn rows(&self, pos0: usize, rows: usize) -> (&[f32], &[f32]) {
        let (start, end) = (pos0 * self.half, (pos0 + rows) * self.half);
        assert!(
            end <= self.cos.len(),
            "rope tables cover {} positions, need {}",
            self.cos.len() / self.half,
            pos0 + rows
        );
        (&self.cos[start..end], &self.sin[start..end])
    }

    /// Rotate `x` (`[s, heads, head_dim]`) in place, starting at position 0.
    pub(super) fn apply(&self, x: &mut [f32], s: usize, heads: usize) {
        self.apply_at(x, s, heads, 0);
    }

    /// [`Rope::apply`] with an absolute position offset: row `t` uses the tables of
    /// position `pos0 + t`. Used for the suffix of a cached pass, whose first token is
    /// at `pos0` in the original (uncached) record.
    pub(super) fn apply_at(&self, x: &mut [f32], s: usize, heads: usize, pos0: usize) {
        let (h, d) = (self.half, self.half * 2);
        let need = pos0
            .checked_add(s)
            .and_then(|n| n.checked_mul(h))
            .expect("rope position overflow");
        assert!(
            self.cos.len() >= need && self.sin.len() >= need,
            "rope tables cover {} positions, need {} (pos0={pos0} + {s} rows)",
            self.cos.len() / h,
            pos0 + s
        );
        x.par_chunks_mut(heads * d)
            .take(s)
            .enumerate()
            .for_each(|(t, row)| {
                let p = (pos0 + t) * h;
                let (c, sn) = (&self.cos[p..p + h], &self.sin[p..p + h]);
                for head in row.chunks_mut(d) {
                    for j in 0..h {
                        let (a, b) = (head[j], head[j + h]);
                        head[j] = a * c[j] - b * sn[j];
                        head[j + h] = b * c[j] + a * sn[j];
                    }
                }
            });
    }
}

/// The rotary tables of the records of a (batched) pass: one table shared by all records
/// (plain text positions, covering the longest record) or one per record (mRoPE).
pub trait RopeSource {
    fn rope(&self, record: usize) -> &Rope;
}

impl RopeSource for Rope {
    fn rope(&self, _record: usize) -> &Rope {
        self
    }
}

impl RopeSource for Vec<Rope> {
    fn rope(&self, record: usize) -> &Rope {
        &self[record]
    }
}

/// `w * x * rsqrt(mean(x^2) + eps)` over each `n`-wide row, in place.
pub(super) fn rms_norm_rows(x: &mut [f32], n: usize, w: &[f32], eps: f32) {
    x.par_chunks_mut(n).for_each(|r| {
        let ms = r.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / n as f64;
        let inv = 1.0 / (ms as f32 + eps).sqrt();
        for (v, w) in r.iter_mut().zip(w) {
            *v = w * (*v * inv);
        }
    });
}

pub(super) fn rms_norm(x: &[f32], n: usize, w: &[f32], eps: f32) -> Vec<f32> {
    let mut y = x.to_vec();
    rms_norm_rows(&mut y, n, w, eps);
    y
}

/// Causal GQA attention. `q [s, heads*d]`, `k`/`v [s, kv*d]` -> context `[s, heads*d]`.
pub(super) fn attention(cfg: &TextConfig, q: &[f32], k: &[f32], v: &[f32], s: usize) -> Vec<f32> {
    let (nh, nkv, d) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
    let rep = nh / nkv;
    let scale = 1.0 / (d as f32).sqrt();
    let mut ctx = vec![0f32; s * nh * d];
    ctx.par_chunks_mut(nh * d).enumerate().for_each(|(i, row)| {
        let mut sc = vec![0f32; i + 1];
        for h in 0..nh {
            let g = h / rep;
            let qi = &q[(i * nh + h) * d..(i * nh + h + 1) * d];
            let mut max = f32::NEG_INFINITY;
            for (j, sj) in sc.iter_mut().enumerate() {
                *sj = dot(qi, &k[(j * nkv + g) * d..(j * nkv + g + 1) * d]) * scale;
                max = max.max(*sj);
            }
            let mut sum = 0f32;
            for sj in sc.iter_mut() {
                *sj = (*sj - max).exp();
                sum += *sj;
            }
            let out = &mut row[h * d..(h + 1) * d];
            for (j, &p) in sc.iter().enumerate() {
                let p = p / sum;
                let vj = &v[(j * nkv + g) * d..(j * nkv + g + 1) * d];
                for (o, x) in out.iter_mut().zip(vj) {
                    *o += p * x;
                }
            }
        }
    });
    ctx
}

/// The same causal GQA attention as [`attention`], but the first `p` keys/values are
/// supplied by the prefix K/V cache instead of being recomputed in this pass. `q`,
/// `k_suffix` and `v_suffix` hold the `s` *new* rows; `prefix_k`/`prefix_v` hold `p`
/// already-computed rows. Key `j < p` is `prefix_*[j]`, key `j >= p` is
/// `*_suffix[j - p]`, so the keys are visited in exactly the same order as in a full
/// pass and a suffix row sees the same `[0, p + i]` causal window. The score/max/sum,
/// probability and accumulation order are unchanged — for identical inputs this is
/// bit-for-bit equal to the tail of [`attention`] over the full sequence.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention_prefixed(
    cfg: &TextConfig,
    q: &[f32],
    k_suffix: &[f32],
    v_suffix: &[f32],
    prefix_k: &[f32],
    prefix_v: &[f32],
    p: usize,
    s: usize,
) -> Vec<f32> {
    let (nh, nkv, d) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
    let rep = nh / nkv;
    let scale = 1.0 / (d as f32).sqrt();
    let kv = nkv * d;
    let (pk, pv) = (&prefix_k[..p * kv], &prefix_v[..p * kv]);
    let mut ctx = vec![0f32; s * nh * d];
    ctx.par_chunks_mut(nh * d).enumerate().for_each(|(i, row)| {
        let mut sc = vec![0f32; p + i + 1];
        for h in 0..nh {
            let g = h / rep;
            let qi = &q[(i * nh + h) * d..(i * nh + h + 1) * d];
            let mut max = f32::NEG_INFINITY;
            for j in 0..p {
                let sj = dot(qi, &pk[(j * nkv + g) * d..(j * nkv + g + 1) * d]) * scale;
                sc[j] = sj;
                max = max.max(sj);
            }
            for (j, sj) in sc[p..].iter_mut().enumerate() {
                *sj = dot(qi, &k_suffix[(j * nkv + g) * d..(j * nkv + g + 1) * d]) * scale;
                max = max.max(*sj);
            }
            let mut sum = 0f32;
            for sj in sc.iter_mut() {
                *sj = (*sj - max).exp();
                sum += *sj;
            }
            let out = &mut row[h * d..(h + 1) * d];
            for (j, &prob) in sc.iter().enumerate() {
                let vj = if j < p {
                    &pv[(j * nkv + g) * d..(j * nkv + g + 1) * d]
                } else {
                    let j = j - p;
                    &v_suffix[(j * nkv + g) * d..(j * nkv + g + 1) * d]
                };
                let p = prob / sum;
                for (o, x) in out.iter_mut().zip(vj) {
                    *o += p * x;
                }
            }
        }
    });
    ctx
}

/// Router: softmax over the experts, top-k (descending, ties to the lower id as
/// `torch.topk`), optional renormalization. Returns ids `[s*k]` and weights `[s*k]`.
/// The third value is, per token, `p[k-th] - p[(k+1)-th]` of the raw softmax (the
/// near-tie margin that decides whether the selected set is stable).
pub(super) fn route(cfg: &TextConfig, logits: &[f32], s: usize) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let (e, k) = (cfg.experts, cfg.top_k);
    let mut ids = vec![0u32; s * k];
    let mut wts = vec![0f32; s * k];
    let mut margins = vec![0f32; s];
    ids.par_chunks_mut(k)
        .zip(wts.par_chunks_mut(k))
        .zip(margins.par_iter_mut())
        .zip(logits.par_chunks(e))
        .for_each(|(((id, w), mg), l)| {
            let mut p = l.to_vec();
            super::math::softmax_row(&mut p);
            let mut order: Vec<usize> = (0..e).collect();
            order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
            let sel = &order[..k];
            *mg = if k < e {
                p[order[k - 1]] - p[order[k]]
            } else {
                1.0
            };
            let sum: f32 = sel.iter().map(|&i| p[i]).sum();
            for (slot, &i) in sel.iter().enumerate() {
                id[slot] = i as u32;
                w[slot] = if cfg.norm_topk { p[i] / sum } else { p[i] };
            }
        });
    (ids, wts, margins)
}

pub(super) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Post-RoPE K/V of a cached prefix, shared by every record of a warm pass. Both slices
/// are `[rows, kv_heads * head_dim]`; only the first `rows` tokens of a record are cached.
pub(crate) struct PrefixKv<'a> {
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub rows: usize,
}

/// One layer's output and routing.
pub struct LayerOut {
    pub hidden: Vec<f32>,
    pub router_ids: Vec<u32>,
    pub router_weights: Vec<f32>,
    /// `[s]` raw-probability gap between the last selected and the first rejected expert.
    pub router_margins: Vec<f32>,
}

/// One decoder layer on `x [s, hidden]` (f32, causal, positions `0..s`).
#[allow(clippy::too_many_arguments)]
pub fn layer_forward(
    cfg: &TextConfig,
    w: &LayerWeights,
    src: &dyn ExpertSource,
    layer: usize,
    x: &[f32],
    s: usize,
    rope: &Rope,
    threads: usize,
) -> Result<LayerOut> {
    layer_forward_multi(cfg, w, src, layer, x, &[s], rope, threads, None, 0, None)
}

/// One decoder layer over several records at once: `x` holds the records' rows
/// back to back (`lens[i]` rows each). Attention (projections, RoPE with positions
/// restarting per record, the causal scores) and the router run per record, so no
/// record sees another; the MoE buckets the rows of ALL records per expert, so each
/// expert's weights are widened once per layer. `rope` must cover the longest record.
/// With `lens == [s]` this is exactly [`layer_forward`].
///
/// `prefix` supplies already-computed post-RoPE K/V for the first `prefix.rows` tokens
/// (a cache hit): the rows of `x` are then only the suffix of each record, and `pos0`
/// is the suffix's absolute start position. `capture`, when present, takes record 0's
/// post-RoPE prefix K/V after this layer; it is only used on a cold pass (`pos0 = 0`).
/// With `prefix == None`, `pos0 == 0` and `capture == None` this is bit-identical to
/// the uncached path.
#[allow(clippy::too_many_arguments)]
pub fn layer_forward_multi(
    cfg: &TextConfig,
    w: &LayerWeights,
    src: &dyn ExpertSource,
    layer: usize,
    x: &[f32],
    lens: &[usize],
    rope: &dyn RopeSource,
    threads: usize,
    prefix: Option<PrefixKv<'_>>,
    pos0: usize,
    mut capture: Option<&mut cache::Capture>,
) -> Result<LayerOut> {
    let (h, nh, nkv, d) = (cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim);
    let s: usize = lens.iter().sum();
    assert_eq!(x.len(), s * h);
    let mut hid = vec![0f32; s * h];
    let mut n2 = vec![0f32; s * h];
    let (mut ids, mut wts, mut margins) = (Vec::new(), Vec::new(), Vec::new());
    let mut off = 0;
    for (ri, &sr) in lens.iter().enumerate() {
        let rope = rope.rope(ri);
        let xr = &x[off * h..(off + sr) * h];
        // ---- attention
        let n = rms_norm(xr, h, &w.input_norm, cfg.eps);
        let mut q = matmul_nt(&n, sr, h, &w.q, nh * d, threads);
        let mut k = matmul_nt(&n, sr, h, &w.k, nkv * d, threads);
        let v = matmul_nt(&n, sr, h, &w.v, nkv * d, threads);
        rms_norm_rows(&mut q, d, &w.q_norm, cfg.eps);
        rms_norm_rows(&mut k, d, &w.k_norm, cfg.eps);
        rope.apply_at(&mut q, sr, nh, pos0);
        rope.apply_at(&mut k, sr, nkv, pos0);
        // The prefix rows are record 0's own keys/values: because the records share the
        // captured ids (and, for text, positions 0..p), they are the same K/V in every
        // record of a cold chunk. Capture them once, right after RoPE.
        if ri == 0
            && let Some(cap) = capture.as_deref_mut()
        {
            let rows = cap.rows();
            let kvw = nkv * d;
            anyhow::ensure!(
                rows <= sr && k.len() >= rows * kvw && v.len() >= rows * kvw,
                "cache capture of {rows} prefix rows needs a first record with at least \
                 {rows} rows (got {sr})"
            );
            cap.layer(layer, &k[..rows * kvw], &v[..rows * kvw])?;
        }
        let ctx = match &prefix {
            Some(p) => attention_prefixed(cfg, &q, &k, &v, p.k, p.v, p.rows, sr),
            None => attention(cfg, &q, &k, &v, sr),
        };
        let proj = matmul_nt(&ctx, sr, nh * d, &w.o, h, threads);
        for ((o, a), b) in hid[off * h..(off + sr) * h].iter_mut().zip(xr).zip(&proj) {
            *o = a + b;
        }
        // ---- router (per record)
        let n2r = rms_norm(&hid[off * h..(off + sr) * h], h, &w.post_norm, cfg.eps);
        let logits = matmul_nt(&n2r, sr, h, &w.router, cfg.experts, threads);
        let (i, wt, mg) = route(cfg, &logits, sr);
        ids.extend(i);
        wts.extend(wt);
        margins.extend(mg);
        n2[off * h..(off + sr) * h].copy_from_slice(&n2r);
        off += sr;
    }

    // ---- MoE over every row
    let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.experts];
    for t in 0..s {
        for slot in 0..cfg.top_k {
            buckets[ids[t * cfg.top_k + slot] as usize].push((t, wts[t * cfg.top_k + slot]));
        }
    }
    let active: Vec<usize> = (0..cfg.experts)
        .filter(|&e| !buckets[e].is_empty())
        .collect();
    let i = cfg.inter;
    // Expert-parallel: each task widens its expert, runs the three single-threaded
    // GEMMs on its own token bucket, and returns the router-scaled outputs.
    let outs: Vec<Vec<f32>> = active
        .par_iter()
        .map(|&e| -> Result<Vec<f32>> {
            let ew = src.expert(layer, e)?;
            let b = &buckets[e];
            let m = b.len();
            let mut xe = Vec::with_capacity(m * h);
            for &(t, _) in b {
                xe.extend_from_slice(&n2[t * h..(t + 1) * h]);
            }
            let mut g = matmul_nt(&xe, m, h, &ew.gate, i, 1);
            let u = matmul_nt(&xe, m, h, &ew.up, i, 1);
            for (a, b) in g.iter_mut().zip(&u) {
                *a = silu(*a) * b;
            }
            let mut y = matmul_nt(&g, m, i, &ew.down, h, 1);
            for (row, &(_, wt)) in y.chunks_mut(h).zip(b) {
                row.iter_mut().for_each(|v| *v *= wt);
            }
            Ok(y)
        })
        .collect::<Result<_>>()?;
    let mut y = hid;
    // Expert-id order (as torch's index_add_ loop) for a deterministic sum.
    for (&e, out) in active.iter().zip(&outs) {
        for (&(t, _), row) in buckets[e].iter().zip(out.chunks(h)) {
            for (a, b) in y[t * h..(t + 1) * h].iter_mut().zip(row) {
                *a += b;
            }
        }
    }
    Ok(LayerOut {
        hidden: y,
        router_ids: ids,
        router_weights: wts,
        router_margins: margins,
    })
}

#[derive(Debug, Clone)]
pub struct ForwardOpts {
    /// Worker threads of the private rayon pool (the caller's pool is not touched).
    pub threads: usize,
    /// Drop the shards' mapped pages after every layer (keeps RSS low).
    pub release_pages: bool,
    /// Keep each record's pre-norm hidden state in [`BackboneOut::final_hidden`].
    /// Only parity/debug callers need it; serving reads `final_normed` alone, and a
    /// batch would otherwise copy up to `rows * hidden * 4` bytes (33 MiB at 4,096).
    pub keep_final_hidden: bool,
}

impl Default for ForwardOpts {
    fn default() -> Self {
        Self {
            threads: 8,
            release_pages: true,
            keep_final_hidden: true,
        }
    }
}

pub struct BackboneOut {
    /// `[s, hidden]`: the final RMSNorm output (the head input).
    pub final_normed: Vec<f32>,
    /// `[s, hidden]`: the last layer's output (before the final norm); empty when
    /// [`ForwardOpts::keep_final_hidden`] is false.
    pub final_hidden: Vec<f32>,
}

/// What a per-layer tap sees after layer `layer` ran.
pub struct Tap<'a> {
    pub layer: usize,
    /// `[s*H]` layer output.
    pub hidden: &'a [f32],
    /// `[s*k]` top-k expert ids per token (descending router probability).
    pub router_ids: &'a [u32],
    /// `[s*k]` renormalized top-k weights.
    pub router_weights: &'a [f32],
    /// `[s]` gap between the k-th and (k+1)-th raw router probability.
    pub router_margins: &'a [f32],
}

pub type LayerTap<'a> = dyn FnMut(&Tap<'_>) + Send + 'a;

pub struct Backbone {
    pub cfg: TextConfig,
    weights: Box<dyn WeightSource + Send>,
    /// When set, attention projections and the MoE run through it (the NPU / emulated
    /// placements); `None` is the f32 CPU path.
    engine: Option<Box<dyn super::engine::LayerEngine>>,
    /// Optional disk-backed prefix K/V cache. Used by both the plain f32 CPU path and
    /// the engine placements (the engine computes only the suffix rows on a hit).
    cache: Option<cache::KvCache>,
    /// The per-layer block plans (R2b): one per layer when the installed engine serves
    /// the plan's weight slots; empty keeps the legacy per-op layer path.
    plans: Vec<Option<BlockPlan>>,
    /// The batch forward's rayon pool, kept across requests: building a pool spawns one
    /// thread per worker, and a fresh pool per batch paid that (and its arenas) every
    /// time. Keyed by the requested thread count, so a caller that changes `--threads`
    /// rebuilds it once.
    batch_pool: std::sync::Mutex<Option<(usize, std::sync::Arc<rayon::ThreadPool>)>>,
}

impl Backbone {
    /// Open the BF16 checkpoint directory.
    pub fn open(dir: &Path) -> Result<Self> {
        let cfg = TextConfig::from_model_dir(dir)?;
        let weights = Box::new(ShardWeights::open(dir, cfg.clone())?);
        Ok(Self {
            cfg,
            weights,
            engine: None,
            cache: None,
            plans: Vec::new(),
            batch_pool: std::sync::Mutex::new(None),
        })
    }

    /// Open a Clef pack directory (`clef-pack` output); `config.json` is read from it.
    pub fn open_pack(dir: &Path) -> Result<Self> {
        let cfg = TextConfig::from_model_dir(dir)?;
        let weights = Box::new(super::pack::PackedWeights::open(dir, cfg.clone())?);
        Ok(Self {
            cfg,
            weights,
            engine: None,
            cache: None,
            plans: Vec::new(),
            batch_pool: std::sync::Mutex::new(None),
        })
    }

    /// Open the AutoRound checkpoint (`moeshawky/clef-omni-int8-autoround`) as stored: no
    /// repack, experts read from the shards on demand.
    pub fn open_autoround(dir: &Path) -> Result<Self> {
        let cfg = TextConfig::from_model_dir(dir)?;
        let weights = Box::new(super::autoround_store::AutoRoundWeights::open(
            dir,
            cfg.clone(),
        )?);
        Ok(Self {
            cfg,
            weights,
            engine: None,
            cache: None,
            plans: Vec::new(),
            batch_pool: std::sync::Mutex::new(None),
        })
    }

    /// Any weight source (tests, future placements).
    pub fn with_source(cfg: TextConfig, weights: Box<dyn WeightSource + Send>) -> Self {
        Self {
            cfg,
            weights,
            engine: None,
            cache: None,
            plans: Vec::new(),
            batch_pool: std::sync::Mutex::new(None),
        }
    }

    /// Route the attention projections and the MoE through `engine` (see
    /// [`super::engine`]). An engine whose dense backend serves the block plan's
    /// weight slots also gets one [`BlockPlan`] per layer when `plan` is on
    /// (R2b); returns how many layers got one, so the caller prints the
    /// `plan seam on/skipped` line.
    pub fn set_engine(
        &mut self,
        engine: Box<dyn super::engine::LayerEngine>,
        plan: PlanSwitch,
    ) -> usize {
        self.plans = self.build_plans(engine.dense(), plan);
        self.engine = Some(engine);
        self.plan_count()
    }

    /// The number of layers whose attention sub-block runs through a [`BlockPlan`]
    /// (0 keeps every layer on the legacy per-op path).
    pub fn plan_count(&self) -> usize {
        self.plans.iter().filter(|p| p.is_some()).count()
    }

    /// One block plan per layer, or an empty vector when the dense backend does not
    /// serve slots or the plan is switched off.
    fn build_plans(
        &self,
        dense: Option<&dyn super::engine::Dense>,
        plan: PlanSwitch,
    ) -> Vec<Option<BlockPlan>> {
        let Some(dense) = dense else {
            return Vec::new();
        };
        if !dense.supports_plan() || !plan.on {
            return Vec::new();
        }
        let layers = self.cfg.layers;
        let cfg = &self.cfg;
        let attn_scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let mut plans = Vec::with_capacity(layers);
        for l in 0..layers {
            let spec = match self.weights.layer_small(l) {
                Ok(w) => DenseSpec {
                    hidden: cfg.hidden,
                    heads: cfg.heads,
                    kv_heads: cfg.kv_heads,
                    head_dim: cfg.head_dim,
                    attn_scale,
                    attn_mask: AttnMask::Causal,
                    eps: cfg.eps,
                    input_norm: w.input_norm,
                    q_norm: w.q_norm,
                    k_norm: w.k_norm,
                    v_norm: None,
                    qkv: Qkv::Fused(WeightSlot(0)),
                    o: WeightSlot(1),
                    pre_ffn_norm: None,
                    mlp: Mlp::None,
                    post_attn_norm: None,
                    post_ffn_norm: None,
                    adapter: None,
                    output_scale: 1.0,
                    rope: RopeSpec::Slice,
                },
                Err(e) => {
                    eprintln!("clef: plan seam: layer {l} keeps the legacy path ({e:#})");
                    plans.push(None);
                    continue;
                }
            };
            match BlockPlan::new(spec) {
                Ok(plan) => plans.push(Some(plan)),
                Err(e) => {
                    eprintln!("clef: plan seam: layer {l} keeps the legacy path ({e})");
                    plans.push(None);
                }
            }
        }
        plans
    }

    /// The block plan of layer `l`, when the engine serves the plan's slots.
    fn plan_at(&self, l: usize) -> Option<&BlockPlan> {
        self.plans.get(l).and_then(Option::as_ref)
    }

    /// Install a disk-backed prefix K/V cache. It is used by the plain f32 CPU path
    /// and by the engine placements alike; a media record never hits or captures.
    pub fn set_kv_cache(&mut self, cache: cache::KvCache) {
        self.cache = Some(cache);
    }

    /// The installed cache, if any (for tests and diagnostics).
    pub fn kv_cache(&self) -> Option<&cache::KvCache> {
        self.cache.as_ref()
    }

    pub fn last_phases(&self) -> Option<super::engine::Phases> {
        self.engine.as_ref().and_then(|e| e.last_phases())
    }

    pub fn engine_label(&self) -> Option<String> {
        self.engine.as_ref().map(|e| e.label())
    }

    /// Resident device bytes of the thinker engine (the packed attention and expert
    /// slots); 0 on the CPU and emulated placements.
    pub fn engine_bo_bytes(&self) -> usize {
        self.engine.as_ref().map_or(0, |e| e.bo_bytes())
    }

    /// Let the engine fold one more resident-memory sample into the last request's peaks
    /// (the pipeline calls it after the head, which the per-layer sampler misses).
    pub fn observe_memory(&self) {
        if let Some(e) = &self.engine {
            e.observe_memory();
        }
    }

    pub fn forward(&self, ids: &[u32], opts: &ForwardOpts) -> Result<BackboneOut> {
        self.forward_tapped(ids, opts, &mut |_| {})
    }

    pub fn forward_tapped(
        &self,
        ids: &[u32],
        opts: &ForwardOpts,
        on_layer: &mut LayerTap<'_>,
    ) -> Result<BackboneOut> {
        self.forward_media_tapped(ids, None, opts, on_layer)
    }

    /// [`Backbone::forward`] for a record with media: `media` supplies the mRoPE
    /// positions, the rows spliced over the placeholder embeddings and the DeepStack rows.
    pub fn forward_media(
        &self,
        ids: &[u32],
        media: Option<&MediaFeatures>,
        opts: &ForwardOpts,
    ) -> Result<BackboneOut> {
        self.forward_record(
            RecordRef {
                ids,
                media,
                state_end: ids.len(),
            },
            opts,
        )
    }

    pub fn forward_media_tapped(
        &self,
        ids: &[u32],
        media: Option<&MediaFeatures>,
        opts: &ForwardOpts,
        on_layer: &mut LayerTap<'_>,
    ) -> Result<BackboneOut> {
        if ids.is_empty() {
            bail!("empty input");
        }
        if let Some(m) = media {
            m.validate(ids.len(), self.cfg.hidden)?;
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(opts.threads.max(1))
            .build()?;
        pool.install(|| self.run(ids, media, opts, on_layer))
    }

    /// One record through the thinker, using the prefix K/V cache when one is installed
    /// (on either placement: plain CPU or engine). Cached records are text-only (media
    /// is never cached); a cache failure is logged and the uncached path runs instead.
    /// The tapped entry points stay uncached so per-layer diagnostics see every layer.
    pub fn forward_record(&self, record: RecordRef<'_>, opts: &ForwardOpts) -> Result<BackboneOut> {
        let usable = self.cache.is_some() && record.media.is_none() && !record.ids.is_empty();
        if !usable {
            return self.forward_media_tapped(record.ids, record.media, opts, &mut |_| {});
        }
        let cache = self.cache.as_ref().expect("checked above");
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(opts.threads.max(1))
            .build()?;
        pool.install(|| {
            let mut plan = plan_next(std::slice::from_ref(&record), cache, 0);
            let cached_rows = plan.prefix;
            let computed_rows = record.ids.len().saturating_sub(cached_rows);
            let t0 = std::time::Instant::now();
            let mut outs = self.run_chunk(std::slice::from_ref(&record), &mut plan, opts)?;
            if cache::log_enabled() {
                let seconds = t0.elapsed().as_secs_f64();
                tracing::info!(
                    cached_rows,
                    computed_rows,
                    captured_rows = plan.captured_rows,
                    seconds = (seconds * 1000.0).round() / 1000.0,
                    "clef kv cache pass"
                );
            }
            Ok(outs.pop().expect("one record, one output"))
        })
    }

    /// The input of layer 0 for one record: the token rows with `media`'s features
    /// spliced over the placeholder positions.
    pub fn embed_input(&self, ids: &[u32], media: Option<&MediaFeatures>) -> Result<Vec<f32>> {
        let mut x = Vec::new();
        self.embed_input_into(ids, media, &mut x)?;
        Ok(x)
    }

    /// [`Self::embed_input`], appended to `out` (the batched path fills one buffer
    /// for the whole chunk instead of copying each record's rows in).
    pub fn embed_input_into(
        &self,
        ids: &[u32],
        media: Option<&MediaFeatures>,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let h = self.cfg.hidden;
        let start = out.len();
        out.resize(start + ids.len() * h, 0f32);
        for (r, &id) in out[start..].chunks_mut(h).zip(ids) {
            self.weights.embed_row(id, r)?;
        }
        if let Some(m) = media {
            // Consume the rows: one record's features are applied once, and a batch
            // holds several records' worth (a 2,520-patch image is ~20 MB).
            m.splice_once(&mut out[start..], h);
        }
        Ok(())
    }

    fn run(
        &self,
        ids: &[u32],
        media: Option<&MediaFeatures>,
        opts: &ForwardOpts,
        on_layer: &mut LayerTap<'_>,
    ) -> Result<BackboneOut> {
        let (cfg, s, h) = (&self.cfg, ids.len(), self.cfg.hidden);
        let mut x = self.embed_input(ids, media)?;
        let rope = match media.and_then(|m| m.positions.as_ref()) {
            Some(p) => Rope::from_positions(cfg, p),
            None => Rope::new(cfg, s),
        };
        for l in 0..cfg.layers {
            let out = if let Some(eng) = &self.engine {
                let w = self.weights.layer_small(l)?;
                let r = super::engine::engine_layer_forward(
                    cfg,
                    &w,
                    eng.as_ref(),
                    l,
                    &x,
                    s,
                    &rope,
                    opts.threads,
                    self.plan_at(l),
                );
                match r {
                    Ok(o) => o,
                    Err(e) => {
                        eng.abort_request();
                        return Err(e);
                    }
                }
            } else {
                let w = self.weights.layer_weights(l)?;
                layer_forward(
                    cfg,
                    &w,
                    self.weights.experts(),
                    l,
                    &x,
                    s,
                    &rope,
                    opts.threads,
                )?
            };
            x = out.hidden;
            if let Some(m) = media {
                m.inject_deepstack_once(l, &mut x, h);
            }
            on_layer(&Tap {
                layer: l,
                hidden: &x,
                router_ids: &out.router_ids,
                router_weights: &out.router_weights,
                router_margins: &out.router_margins,
            });
            if opts.release_pages {
                self.weights.release();
            }
        }
        if let Some(eng) = &self.engine {
            eng.finish_request(s);
        }
        let nw = self.weights.final_norm()?;
        let normed = rms_norm(&x, h, &nw, cfg.eps);
        Ok(BackboneOut {
            final_normed: normed,
            final_hidden: x,
        })
    }

    /// Run several records through the thinker as ONE pass per chunk: per-record
    /// attention, one MoE (one expert stream) over the rows of every record of the
    /// chunk. Records are chunked in order so a chunk holds at most `max_batch_tokens`
    /// rows (a record over the cap runs alone; `0` = no cap). Every record's output is
    /// bit-identical to [`Backbone::forward`] on it alone for the engines whose row math
    /// is independent of the other rows (see `docs/experiments/clef-omni.md`, "Batching").
    ///
    /// An empty record fails alone; an error in a chunk's shared pass fails that chunk's
    /// members with the same message. A panic (an NPU failure) unwinds out of the call.
    pub fn forward_batch(
        &self,
        records: &[&[u32]],
        opts: &ForwardOpts,
        max_batch_tokens: usize,
    ) -> Result<BatchForward> {
        let recs: Vec<RecordRef<'_>> = records
            .iter()
            .map(|&ids| RecordRef {
                ids,
                media: None,
                state_end: ids.len(),
            })
            .collect();
        self.forward_batch_media(&recs, opts, max_batch_tokens)
    }

    /// The batch forward's pool, kept across requests and rebuilt only when the
    /// requested thread count changes (a fresh pool per batch spawned/reaped one thread
    /// per worker every request).
    fn batch_pool(&self, threads: usize) -> Result<std::sync::Arc<rayon::ThreadPool>> {
        let threads = threads.max(1);
        let mut slot = self.batch_pool.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((n, pool)) = slot.as_ref()
            && *n == threads
        {
            return Ok(std::sync::Arc::clone(pool));
        }
        let pool = std::sync::Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()?,
        );
        *slot = Some((threads, std::sync::Arc::clone(&pool)));
        Ok(pool)
    }

    /// [`Backbone::forward_batch`] with per-record media features (each record keeps its
    /// own position stream, splice and DeepStack rows; a text-only record next to media
    /// records keeps plain positions).
    pub fn forward_batch_media(
        &self,
        records: &[RecordRef<'_>],
        opts: &ForwardOpts,
        max_batch_tokens: usize,
    ) -> Result<BatchForward> {
        let pool = self.batch_pool(opts.threads)?;
        let mut outs: Vec<Option<Result<BackboneOut>>> = (0..records.len()).map(|_| None).collect();
        let live: Vec<usize> = (0..records.len())
            .filter(|&i| {
                let bad = if records[i].ids.is_empty() {
                    Some(anyhow::anyhow!("empty input"))
                } else {
                    records[i]
                        .media
                        .and_then(|m| m.validate(records[i].ids.len(), self.cfg.hidden).err())
                };
                if let Some(e) = bad {
                    outs[i] = Some(Err(e));
                }
                outs[i].is_none()
            })
            .collect();
        if self.cache.is_some() {
            return self.forward_batch_cached(
                records,
                &live,
                opts,
                max_batch_tokens,
                &pool,
                &mut outs,
            );
        }
        let lens: Vec<usize> = live.iter().map(|&i| records[i].ids.len()).collect();
        let mut chunks = Vec::new();
        for range in plan_batches(&lens, max_batch_tokens, usize::MAX) {
            let members: Vec<RecordRef<'_>> =
                live[range.clone()].iter().map(|&i| records[i]).collect();
            let tokens: usize = members.iter().map(|m| m.ids.len()).sum();
            let t0 = std::time::Instant::now();
            let res = pool.install(|| self.run_batch(&members, opts));
            let seconds = t0.elapsed().as_secs_f64();
            let phases = if res.is_ok() {
                self.last_phases()
            } else {
                None
            };
            chunks.push(BatchChunk {
                records: members.len(),
                tokens,
                seconds,
                phases,
                cached_rows: 0,
                computed_rows: tokens,
                captured_rows: 0,
            });
            match res {
                Ok(v) => {
                    for (&i, o) in live[range].iter().zip(v) {
                        outs[i] = Some(Ok(o));
                    }
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    for &i in &live[range] {
                        outs[i] = Some(Err(anyhow::anyhow!("{msg}")));
                    }
                }
            }
        }
        Ok(BatchForward {
            outs: outs
                .into_iter()
                .map(|o| o.expect("every record ran"))
                .collect(),
            chunks,
        })
    }

    /// One shared pass over `records` (all non-empty, features validated).
    fn run_batch(&self, records: &[RecordRef<'_>], opts: &ForwardOpts) -> Result<Vec<BackboneOut>> {
        let (cfg, h) = (&self.cfg, self.cfg.hidden);
        let lens: Vec<usize> = records.iter().map(|r| r.ids.len()).collect();
        let total: usize = lens.iter().sum();
        let mut x = Vec::with_capacity(total * h);
        for r in records {
            self.embed_input_into(r.ids, r.media, &mut x)?;
        }
        // Plain text everywhere: one shared table (unchanged); else one table per record.
        let any_positions = records
            .iter()
            .any(|r| r.media.is_some_and(|m| m.positions.is_some()));
        let ropes: Box<dyn RopeSource> = if any_positions {
            Box::new(
                records
                    .iter()
                    .map(|r| match r.media.and_then(|m| m.positions.as_ref()) {
                        Some(p) => Rope::from_positions(cfg, p),
                        None => Rope::new(cfg, r.ids.len()),
                    })
                    .collect::<Vec<Rope>>(),
            )
        } else {
            Box::new(Rope::new(cfg, lens.iter().copied().max().unwrap_or(0)))
        };
        let any_media = records.iter().any(|r| r.media.is_some());
        for l in 0..cfg.layers {
            let out = if let Some(eng) = &self.engine {
                let w = self.weights.layer_small(l)?;
                let r = super::engine::engine_layer_forward_multi(
                    cfg,
                    &w,
                    eng.as_ref(),
                    l,
                    &x,
                    &lens,
                    ropes.as_ref(),
                    opts.threads,
                    None,
                    0,
                    None,
                    self.plan_at(l),
                );
                match r {
                    Ok(o) => o,
                    Err(e) => {
                        eng.abort_request();
                        return Err(e);
                    }
                }
            } else {
                let w = self.weights.layer_weights(l)?;
                layer_forward_multi(
                    cfg,
                    &w,
                    self.weights.experts(),
                    l,
                    &x,
                    &lens,
                    ropes.as_ref(),
                    opts.threads,
                    None,
                    0,
                    None,
                )?
            };
            x = out.hidden;
            if any_media && l < super::media::DEEPSTACK_LAYERS {
                let mut off = 0;
                for r in records {
                    let s = r.ids.len();
                    if let Some(m) = r.media {
                        m.inject_deepstack_once(l, &mut x[off * h..(off + s) * h], h);
                    }
                    off += s;
                }
            }
            if opts.release_pages {
                self.weights.release();
            }
        }
        if let Some(eng) = &self.engine {
            eng.finish_request(total);
        }
        let nw = self.weights.final_norm()?;
        let mut outs = Vec::with_capacity(records.len());
        let mut off = 0;
        for &s in &lens {
            // Norm per record instead of a chunk-wide buffer that is then copied again.
            let hidden = &x[off * h..(off + s) * h];
            outs.push(BackboneOut {
                final_normed: rms_norm(hidden, h, &nw, cfg.eps),
                final_hidden: if opts.keep_final_hidden {
                    hidden.to_vec()
                } else {
                    Vec::new()
                },
            });
            off += s;
        }
        Ok(outs)
    }

    /// One cache-aware pass over `records`. `plan` owns the chunk's reader and capture;
    /// a warm pass (`prefix > 0`) computes only the suffix rows and reads the prefix's
    /// K/V and final hidden state from disk, a cold pass runs everything and writes the
    /// shared prefix. Works on the plain f32 CPU path and on the engine placements
    /// (where the engine computes only the suffix rows). An engine that started a pass
    /// is torn down on any error, including a cache I/O error after the first layer.
    fn run_chunk(
        &self,
        records: &[RecordRef<'_>],
        plan: &mut ChunkPlan,
        opts: &ForwardOpts,
    ) -> Result<Vec<BackboneOut>> {
        let res = self.run_chunk_inner(records, plan, opts);
        if res.is_err() {
            // A failed pass drops its capture (Drop removes the .part files), so no
            // rows were committed even if the plan had a capture.
            plan.captured_rows = 0;
            if let Some(eng) = &self.engine {
                eng.abort_request();
            }
        }
        res
    }

    fn run_chunk_inner(
        &self,
        records: &[RecordRef<'_>],
        plan: &mut ChunkPlan,
        opts: &ForwardOpts,
    ) -> Result<Vec<BackboneOut>> {
        let (cfg, h) = (&self.cfg, self.cfg.hidden);
        let p = plan.prefix;
        let any_media = records.iter().any(|r| r.media.is_some());
        debug_assert!(!(p > 0 && any_media), "media is never cached");
        let lens: Vec<usize> = records.iter().map(|r| r.ids.len() - p).collect();
        let mut x = Vec::with_capacity(lens.iter().sum::<usize>() * h);
        for (r, &ln) in records.iter().zip(&lens) {
            if p > 0 {
                // The suffix of a cached record is text-only (media records never hit).
                debug_assert_eq!(ln + p, r.ids.len());
                x.extend(self.embed_input(&r.ids[p..], None)?);
            } else {
                x.extend(self.embed_input(r.ids, r.media)?);
            }
        }
        let any_positions = records
            .iter()
            .any(|r| r.media.is_some_and(|m| m.positions.is_some()));
        let ropes: Box<dyn RopeSource> = if p > 0 || !any_positions {
            // Shared plain positions; for a warm pass the tables must cover the suffix's
            // absolute positions `p .. p + max_len`.
            Box::new(Rope::new(cfg, p + lens.iter().copied().max().unwrap_or(0)))
        } else {
            Box::new(
                records
                    .iter()
                    .map(|r| match r.media.and_then(|m| m.positions.as_ref()) {
                        Some(pos) => Rope::from_positions(cfg, pos),
                        None => Rope::new(cfg, r.ids.len()),
                    })
                    .collect::<Vec<Rope>>(),
            )
        };
        let kvw = cfg.kv_heads * cfg.head_dim;
        let rows = plan.reader.as_ref().map_or(0, |r| r.rows());
        if p > 0 {
            anyhow::ensure!(
                rows >= p,
                "cache reader has {rows} prefix rows, the chunk needs {p}"
            );
        }
        let (mut pk, mut pv) = (vec![0f32; rows * kvw], vec![0f32; rows * kvw]);
        for l in 0..cfg.layers {
            if let Some(rdr) = plan.reader.as_mut() {
                rdr.read_layer(l, &mut pk, &mut pv)?;
            }
            let prefix = (p > 0).then(|| PrefixKv {
                k: &pk,
                v: &pv,
                rows: p,
            });
            let out = if let Some(eng) = &self.engine {
                let w = self.weights.layer_small(l)?;
                let r = super::engine::engine_layer_forward_multi(
                    cfg,
                    &w,
                    eng.as_ref(),
                    l,
                    &x,
                    &lens,
                    ropes.as_ref(),
                    opts.threads,
                    prefix,
                    p,
                    plan.capture.as_mut().map(|c| &mut *c),
                    self.plan_at(l),
                );
                match r {
                    Ok(o) => o,
                    Err(e) => {
                        eng.abort_request();
                        return Err(e);
                    }
                }
            } else {
                let w = self.weights.layer_weights(l)?;
                layer_forward_multi(
                    cfg,
                    &w,
                    self.weights.experts(),
                    l,
                    &x,
                    &lens,
                    ropes.as_ref(),
                    opts.threads,
                    prefix,
                    p,
                    plan.capture.as_mut().map(|c| &mut *c),
                )?
            };
            x = out.hidden;
            if any_media && l < super::media::DEEPSTACK_LAYERS {
                let mut off = 0;
                for r in records {
                    let s = r.ids.len() - p;
                    if let Some(m) = r.media {
                        m.inject_deepstack_once(l, &mut x[off * h..(off + s) * h], h);
                    }
                    off += s;
                }
            }
            if opts.release_pages {
                self.weights.release();
            }
        }
        if let Some(eng) = &self.engine {
            eng.finish_request(lens.iter().sum());
        }
        // Write the captured prefix's final hidden rows (record 0's first `rows` rows).
        // The cache stores the last layer's output; the final RMSNorm is per row.
        if let Some(cap) = plan.capture.as_mut() {
            let captured = cap.rows();
            anyhow::ensure!(
                x.len() >= captured * h,
                "capture of {captured} rows needs {} hidden values, got {}",
                captured * h,
                x.len()
            );
            cap.final_hidden(&x[..captured * h])?;
        }
        let nw = self.weights.final_norm()?;
        let mut outs = Vec::with_capacity(records.len());
        let mut off = 0;
        if p > 0 {
            // The prefix rows' final hidden state is cached too: the final RMSNorm is
            // per-row, so normalizing the assembled full sequence reproduces the cold
            // run's rows exactly.
            let rdr = plan.reader.as_mut().expect("a warm pass has a reader");
            let mut ph = vec![0f32; rows * h];
            rdr.read_final_hidden(&mut ph)?;
            for &ln in &lens {
                let mut full = Vec::with_capacity((p + ln) * h);
                full.extend_from_slice(&ph[..p * h]);
                full.extend_from_slice(&x[off * h..(off + ln) * h]);
                let normed = rms_norm(&full, h, &nw, cfg.eps);
                outs.push(BackboneOut {
                    final_normed: normed,
                    final_hidden: if opts.keep_final_hidden {
                        full
                    } else {
                        Vec::new()
                    },
                });
                off += ln;
            }
        } else {
            let normed = rms_norm(&x, h, &nw, cfg.eps);
            for &ln in &lens {
                let hidden = &x[off * h..(off + ln) * h];
                outs.push(BackboneOut {
                    final_normed: normed[off * h..(off + ln) * h].to_vec(),
                    final_hidden: if opts.keep_final_hidden {
                        hidden.to_vec()
                    } else {
                        Vec::new()
                    },
                });
                off += ln;
            }
        }
        // A capture is only committed after every layer and the final hidden rows were
        // written. Any earlier error drops it and removes the `.part` files.
        if let Some(cap) = plan.capture.take() {
            let captured = cap.rows();
            match cap.commit() {
                Ok(true) => tracing::debug!(rows = captured, "clef K/V cache captured a prefix"),
                Ok(false) => {
                    plan.captured_rows = 0;
                    tracing::debug!("clef K/V cache declined a capture (budget too small)")
                }
                Err(e) => {
                    plan.captured_rows = 0;
                    tracing::warn!("clef K/V cache capture failed: {e:#}");
                }
            }
        }
        Ok(outs)
    }

    /// The cache-aware counterpart of the `plan_batches` loop in
    /// [`Backbone::forward_batch_media`]. Re-plans after every pass so a cold wave's
    /// second chunk can hit what the first chunk just wrote.
    fn forward_batch_cached(
        &self,
        records: &[RecordRef<'_>],
        live: &[usize],
        opts: &ForwardOpts,
        max_rows: usize,
        pool: &rayon::ThreadPool,
        outs: &mut Vec<Option<Result<BackboneOut>>>,
    ) -> Result<BatchForward> {
        let cache = self
            .cache
            .as_ref()
            .expect("cache-aware batch needs a cache");
        let mut chunks = Vec::new();
        let mut at = 0;
        while at < live.len() {
            let remaining: Vec<RecordRef<'_>> = live[at..].iter().map(|&i| records[i]).collect();
            let mut plan = plan_next(&remaining, cache, max_rows);
            let n = plan.len.min(remaining.len()).max(1);
            let plan_len = n;
            let cached_rows = plan.prefix;
            let computed_rows = remaining[..n]
                .iter()
                .map(|r| r.ids.len().saturating_sub(cached_rows))
                .sum();
            let tokens: usize = remaining[..n].iter().map(|r| r.ids.len()).sum();
            let members = &remaining[..n];
            let t0 = std::time::Instant::now();
            let res = pool.install(|| self.run_chunk(members, &mut plan, opts));
            let seconds = t0.elapsed().as_secs_f64();
            let captured_rows = plan.captured_rows;
            if super::cache::log_enabled() {
                tracing::info!(
                    cached_rows,
                    computed_rows,
                    captured_rows,
                    seconds = (seconds * 1000.0).round() / 1000.0,
                    "clef kv cache pass"
                );
            }
            let phases = if res.is_ok() {
                self.last_phases()
            } else {
                None
            };
            chunks.push(BatchChunk {
                records: plan_len,
                tokens,
                seconds,
                phases,
                cached_rows,
                computed_rows,
                captured_rows,
            });
            match res {
                Ok(v) => {
                    for (&i, o) in live[at..at + n].iter().zip(v) {
                        outs[i] = Some(Ok(o));
                    }
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    for &i in &live[at..at + n] {
                        outs[i] = Some(Err(anyhow::anyhow!("{msg}")));
                    }
                }
            }
            at += n;
        }
        Ok(BatchForward {
            outs: std::mem::take(outs)
                .into_iter()
                .map(|o| o.expect("every live record ran"))
                .collect(),
            chunks,
        })
    }
}

/// Number of leading tokens two records share.
fn token_lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// What one cache-aware pass will compute: a contiguous run of `len` records, the
/// number of cached prefix rows `prefix` (0 on a cold pass), and the disk handles.
pub(crate) struct ChunkPlan {
    pub len: usize,
    pub prefix: usize,
    pub reader: Option<cache::Reader>,
    pub capture: Option<cache::Capture>,
    /// Rows of the planned capture that were actually committed. `run_chunk` zeroes
    /// this when the commit is declined (budget) or fails, so logs/telemetry count
    /// committed bytes rather than the capture that was planned.
    pub captured_rows: usize,
}

/// Plan the next chunk from the *remaining* live records.
///
/// * A media record never hits and is never captured; it starts a cold (`p = 0`) chunk,
///   which may include following records up to the row cap.
/// * A text record with a whole-block hit starts a warm (`p > 0`) chunk. Following text
///   records join while they share at least `p` ids, have a hit of at least `p` rows,
///   and the suffix rows fit the cap. The share can shorten — never lengthen — `p`,
///   floored to one block. A reader that fails validation invalidates the chain and
///   degrades the chunk to the seed alone, uncached.
/// * A text record without a hit starts a cold chunk. If every member is text-only,
///   their shared token/state prefix is captured; a media member disables the capture.
pub(crate) fn plan_next(
    records: &[RecordRef<'_>],
    cache: &cache::KvCache,
    max_rows: usize,
) -> ChunkPlan {
    let seed = &records[0];
    let fits = |rows: usize| max_rows == 0 || rows <= max_rows;
    // ---- cold chunk: media seed, or a text seed with no hit
    let seed_hit = if seed.media.is_none() {
        Some(cache.match_len(seed.ids))
    } else {
        None
    };
    if seed_hit.as_ref().is_none_or(|h| h.blocks == 0) {
        let mut len = 1;
        let mut rows = seed.ids.len();
        for r in &records[1..] {
            // A following text record that already hits the cache starts a warm chunk
            // instead of being swallowed by this cold pass (which would recompute its
            // prefix and miss the free rows).
            if r.media.is_none() && cache.match_len(r.ids).blocks > 0 {
                break;
            }
            if !fits(rows + r.ids.len()) {
                break;
            }
            rows += r.ids.len();
            len += 1;
        }
        let members = &records[..len];
        let any_media = members.iter().any(|r| r.media.is_some());
        let blocks = if any_media {
            0
        } else {
            let mut shared = seed.state_end.min(seed.ids.len()).min(
                members[1..]
                    .iter()
                    .map(|r| r.state_end.min(r.ids.len()))
                    .min()
                    .unwrap_or(usize::MAX),
            );
            for r in &members[1..] {
                shared = shared.min(token_lcp(seed.ids, r.ids));
            }
            shared / cache::BLOCK_TOKENS
        };
        let capture = if blocks == 0 {
            None
        } else {
            match cache.capture(seed.ids, blocks) {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!("clef K/V cache could not capture {blocks} blocks: {e:#}");
                    None
                }
            }
        };
        let captured_rows = capture.as_ref().map_or(0, |c| c.rows());
        return ChunkPlan {
            len,
            prefix: 0,
            reader: None,
            capture,
            captured_rows,
        };
    }
    // ---- warm chunk
    let hit = seed_hit.expect("a warm seed has a hit");
    let mut p = hit.rows;
    let mut len = 1usize;
    for r in &records[1..] {
        if r.media.is_some() || r.ids.len() < p {
            break;
        }
        let shared = token_lcp(seed.ids, r.ids)
            .min(cache.match_len(r.ids).rows)
            .min(p);
        let new_p = shared / cache::BLOCK_TOKENS * cache::BLOCK_TOKENS;
        if new_p < cache::BLOCK_TOKENS {
            break;
        }
        let rows: usize = records[..len + 1].iter().map(|m| m.ids.len() - new_p).sum();
        if !fits(rows) {
            break;
        }
        p = new_p;
        len += 1;
    }
    let h = cache.match_len(&seed.ids[..p]);
    match cache.reader(&h) {
        Ok(reader) => ChunkPlan {
            len,
            prefix: p,
            reader: Some(reader),
            capture: None,
            captured_rows: 0,
        },
        Err(e) => {
            cache.invalidate(&hit);
            tracing::warn!("clef K/V cache block failed validation; chain invalidated: {e:#}");
            ChunkPlan {
                len: 1,
                prefix: 0,
                reader: None,
                capture: None,
                captured_rows: 0,
            }
        }
    }
}

/// One record of a batched pass: its token ids, optional media features, and the
/// absolute token index just after the state (the cache's capture boundary).
#[derive(Clone, Copy)]
pub struct RecordRef<'a> {
    pub ids: &'a [u32],
    pub media: Option<&'a MediaFeatures>,
    pub state_end: usize,
}

/// One shared pass of [`Backbone::forward_batch`].
#[derive(Debug, Clone)]
pub struct BatchChunk {
    pub records: usize,
    /// Rows (tokens) of the pass, cached prefix included (kept for compatibility).
    pub tokens: usize,
    /// Rows read from the prefix K/V cache (0 without a cache or on a cold pass).
    pub cached_rows: usize,
    /// Rows actually computed by the thinker in this pass.
    pub computed_rows: usize,
    /// Rows actually committed to the cache on a cold pass (0 on a warm or uncached
    /// pass, and 0 when the capture was declined by the budget or failed).
    pub captured_rows: usize,
    pub seconds: f64,
    /// The engine's phase totals of the pass (`None` on the plain CPU path); `experts`
    /// counts the expert records read and run over all layers.
    pub phases: Option<super::engine::Phases>,
}

/// The per-record results (input order) and the shared passes of a batch.
pub struct BatchForward {
    pub outs: Vec<Result<BackboneOut>>,
    pub chunks: Vec<BatchChunk>,
}

/// Greedy, order-preserving grouping of records (by their `lens`) into batches of at
/// most `max_records` records and `max_tokens` total rows (`0` = no row cap). A record
/// that alone exceeds the row cap forms a batch of its own. Returns index ranges.
pub fn plan_batches(
    lens: &[usize],
    max_tokens: usize,
    max_records: usize,
) -> Vec<std::ops::Range<usize>> {
    let cap = if max_tokens == 0 {
        usize::MAX
    } else {
        max_tokens
    };
    let max_records = max_records.max(1);
    let mut out = Vec::new();
    let (mut start, mut rows) = (0usize, 0usize);
    for (i, &l) in lens.iter().enumerate() {
        if i > start && (rows + l > cap || i - start >= max_records) {
            out.push(start..i);
            start = i;
            rows = 0;
        }
        rows += l;
    }
    if start < lens.len() {
        out.push(start..lens.len());
    }
    out
}

#[cfg(test)]
mod tests;
