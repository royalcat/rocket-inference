//! Qwen3-Embedding-0.6B implemented in Burn (inference only, embedding output).
//!
//! Architecture (from HF `Qwen/Qwen3-Embedding-0.6B/config.json`):
//! decoder-only transformer, pre-norm, GQA (16 q heads / 8 kv heads), head_dim 128,
//! QK-RMSNorm, RoPE theta 1e6, SwiGLU MLP, final RMSNorm, last-token pooling.

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::silu;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{DType, Int, s};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::server::telemetry;
use crate::util::kv_cache::{self as kv_cache, BLOCK_TOKENS};
use crate::util::proj::Proj;
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
use crate::util::proj::{FusedGroup, ProjKind};
use crate::util::rope::RopeCache;

// Stage wall-time instrumentation (microseconds): attention (projections + attention
// kernel), MLP (projections + activations) and the norms. Three atomic adds per layer.
static T_ATTN_US: AtomicU64 = AtomicU64::new(0);
static T_MLP_US: AtomicU64 = AtomicU64::new(0);
static T_NORM_US: AtomicU64 = AtomicU64::new(0);

/// `(attention_s, mlp_s, norms_s)` accumulated since the last reset.
pub fn stage_stats() -> (f64, f64, f64) {
    (
        T_ATTN_US.load(Ordering::Relaxed) as f64 / 1e6,
        T_MLP_US.load(Ordering::Relaxed) as f64 / 1e6,
        T_NORM_US.load(Ordering::Relaxed) as f64 / 1e6,
    )
}

/// Reset the stage timers.
pub fn stage_stats_reset() {
    T_ATTN_US.store(0, Ordering::Relaxed);
    T_MLP_US.store(0, Ordering::Relaxed);
    T_NORM_US.store(0, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Fused CPU glue (`--npu` builds with the NPU glue on): single-pass host kernels
// replacing flex's serial scalar chains. `ROCKET_GLUE=0/1` is the A/B switch.
// ---------------------------------------------------------------------------

/// `RmsNorm::forward` through the fused kernel when the NPU glue is on.
fn fused_rms_norm<const D: usize>(norm: &RmsNorm, x: Tensor<D>) -> Tensor<D> {
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    if crate::util::glue::glue() {
        return crate::rocket::rms_norm(x, norm.gamma.val(), norm.epsilon);
    }
    norm.forward(x)
}

/// `silu(gate) * up` through the fused kernel when the NPU glue is on.
fn fused_silu_mul<const D: usize>(gate: Tensor<D>, up: Tensor<D>) -> Tensor<D> {
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    if crate::util::glue::glue() {
        return crate::rocket::silu_mul(gate, up);
    }
    silu(gate) * up
}

/// Model hyper-parameters, deserialized from the HF `config.json`.
#[allow(dead_code)] // full config.json schema; not every field is consumed
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Qwen3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
}

impl Qwen3Config {
    /// Parse the config from an in-memory HF-style JSON value (the `config.json`
    /// contents, or the shape the GGUF backend synthesizes).
    pub fn from_value(value: serde_json::Value) -> anyhow::Result<Self> {
        Ok(serde_json::from_value(value)?)
    }
}

#[derive(Module, Debug)]
pub struct Qwen3Embedding {
    embed_tokens: Embedding,
    layers: Vec<Qwen3Layer>,
    norm: RmsNorm,
    /// True when projection weights are stored Q8-quantized (low-RAM mode,
    /// `--quant q8`) or packed off the CPU entirely (NPU mode); those forwards
    /// then dequantize per call rather than using a resident copy.
    quantized: bool,
    /// The body dtype quantized/offloaded modes gather into (a 16-bit table is
    /// cast to this after the embedding lookup). Meaningless when `quantized`
    /// is false, where the body follows the loaded tensor dtype.
    #[module(skip)]
    body_dtype: DType,
}

impl Qwen3Embedding {
    pub fn new(cfg: &Qwen3Config, device: &Device) -> Self {
        let embed_tokens = EmbeddingConfig::new(cfg.vocab_size, cfg.hidden_size).init(device);
        let layers = (0..cfg.num_hidden_layers)
            .map(|_| Qwen3Layer::new(cfg, device))
            .collect();
        let norm = RmsNormConfig::new(cfg.hidden_size)
            .with_epsilon(cfg.rms_norm_eps)
            .init(device);
        Self {
            embed_tokens,
            layers,
            norm,
            quantized: false,
            body_dtype: DType::F32,
        }
    }

    /// Mark projection weights as Q8-resident or NPU-resident; their forward path
    /// then dequantizes each weight on the fly instead of keeping an f32 copy.
    pub fn set_quantized(&mut self, quantized: bool) {
        self.quantized = quantized;
    }

    /// The dtype the model body computes in when `quantized` is set (the table is
    /// cast to it after the embedding lookup).
    pub fn set_body_dtype(&mut self, dtype: DType) {
        self.body_dtype = dtype;
    }

    /// Keep only an f16 copy of the token-embedding table (f32 NPU mode; the
    /// gathered rows are cast back per forward). Native bf16 models keep their
    /// table dtype. Releases the freed pages to the OS.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub fn embed_table_to_f16(&mut self) {
        self.embed_tokens.weight = self
            .embed_tokens
            .weight
            .clone()
            .map(|tensor| tensor.cast(DType::F16));
        self.set_quantized(true);
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        unsafe {
            libc::malloc_trim(0);
        }
    }

    /// Enable/disable NPU attention on every layer (`--npu` mode).
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub fn set_npu_attn(&mut self, on: bool) {
        for layer in &mut self.layers {
            layer.self_attn.npu_attn = on;
        }
    }

    /// Install a fused projection-group weight on one layer (`--npu` mode).
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub fn set_fused_handle(
        &mut self,
        layer: usize,
        group: FusedGroup,
        id: crate::rocket::WeightId,
    ) {
        let l = &mut self.layers[layer];
        match group {
            FusedGroup::Qkv => l.self_attn.qkv_fused = Some(id),
            FusedGroup::GateUp => l.mlp.gateup_fused = Some(id),
        }
    }

    /// Mutable access to one projection (used by the loader).
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub fn projection_mut(&mut self, layer: usize, kind: ProjKind) -> &mut Proj {
        let l = &mut self.layers[layer];
        match kind {
            ProjKind::Q => &mut l.self_attn.q_proj,
            ProjKind::K => &mut l.self_attn.k_proj,
            ProjKind::V => &mut l.self_attn.v_proj,
            ProjKind::O => &mut l.self_attn.o_proj,
            ProjKind::Gate => &mut l.mlp.gate_proj,
            ProjKind::Up => &mut l.mlp.up_proj,
            ProjKind::Down => &mut l.mlp.down_proj,
        }
    }

    /// Register one layer's decoder-block plan (the plan seam, `--plan`).
    /// Returns `false` when the layer cannot be described as a plan (its weights
    /// are not fully offloaded), so the caller leaves it on the per-op path.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub fn register_layer_plan(&mut self, layer: usize, causal_chunk: usize) -> bool {
        let hidden = self.hidden_size();
        let l = &mut self.layers[layer];
        let (Some(qkv), Some(gate_up)) = (l.self_attn.qkv_fused, l.mlp.gateup_fused) else {
            return false;
        };
        let (Proj::Npu(o), Proj::Npu(down)) = (&l.self_attn.o_proj, &l.mlp.down_proj) else {
            return false;
        };
        let (o, down) = (*o, *down);
        let id = crate::rocket::plan_register(
            l.input_layernorm.gamma.val(),
            l.post_attention_layernorm.gamma.val(),
            l.self_attn.q_norm.gamma.val(),
            l.self_attn.k_norm.gamma.val(),
            qkv,
            o,
            gate_up,
            down,
            hidden,
            l.self_attn.n_heads,
            l.self_attn.n_kv_heads,
            l.self_attn.head_dim,
            l.mlp.intermediate_size,
            causal_chunk,
            l.input_layernorm.epsilon,
        );
        l.plan = Some(id);
        true
    }

    pub fn hidden_size(&self) -> usize {
        let [_, d] = self.embed_tokens.weight.shape().dims();
        d
    }

    pub fn device(&self) -> Device {
        self.embed_tokens.weight.device()
    }

    /// Width of one layer's post-RoPE K (or V) row in the cache layout.
    fn kv_width(&self) -> usize {
        self.layers
            .first()
            .map(|l| l.self_attn.n_kv_heads * l.self_attn.head_dim)
            .unwrap_or(0)
    }

    /// `ids` are raw token ids (the tensor is built here on the model's device).
    /// Returns last-token pooled embeddings `[1, hidden]` (not L2-normalized) plus
    /// the K/V cache accounting for this pass. With `fused` the backend attention
    /// kernel is used; otherwise queries/keys are processed in `attn_chunk`/
    /// `key_block`-sized blocks with a tensor-op online softmax.
    ///
    /// A cache hit leaves one suffix row for last-token pooling: a 256-row hit on a
    /// 256-token prompt computes rows `[128, 256)`, reading layers' cached K/V for
    /// keys `[0, 128)`. A cold pass captures all whole blocks of the prompt.
    #[telemetry::instrument(
        name = "forward",
        skip_all,
        fields(
            tokens = ids.len(),
            cache_hit_rows = tracing::field::Empty,
            cache_computed_rows = tracing::field::Empty,
            cache_captured_rows = tracing::field::Empty,
            attn_s = tracing::field::Empty,
            mlp_s = tracing::field::Empty,
            norms_s = tracing::field::Empty,
        )
    )]
    pub fn forward(
        &self,
        ids: &[u32],
        rope: &RopeCache,
        attn_chunk: usize,
        key_block: usize,
        fused: bool,
        cache: Option<&kv_cache::KvCache>,
    ) -> (Tensor<2>, super::cache::CacheStats) {
        let n = ids.len();
        assert!(n > 0, "qwen3 forward needs at least one token");
        let d = self.hidden_size();
        let device = self.device();
        let stages_before = stage_stats();

        let hit = cache.map(|c| c.match_len(ids));
        let (mut prefix_rows, mut capture_blocks) =
            plan_prefix(n, hit.as_ref().map_or(0, |h| h.rows), cache.is_some());
        let mut reader = None;
        let mut capture = None;
        if let Some(c) = cache {
            if prefix_rows > 0 {
                match c.reader(hit.as_ref().expect("a hit is planned only with a cache")) {
                    Ok(r) => reader = Some(r),
                    Err(e) => {
                        tracing::warn!(
                            "K/V cache block failed validation; chain invalidated: {e:#}"
                        );
                        c.invalidate(hit.as_ref().expect("a hit is planned only with a cache"));
                        prefix_rows = 0;
                        capture_blocks = n.saturating_sub(1) / BLOCK_TOKENS;
                    }
                }
            }
            if prefix_rows == 0 && capture_blocks > 0 {
                match c.capture(ids, capture_blocks) {
                    Ok(cap) => capture = Some(cap),
                    Err(e) => {
                        tracing::warn!("K/V cache capture skipped: {e:#}");
                        capture_blocks = 0;
                    }
                }
            }
        }

        // Only the suffix runs through the backbone on a cache hit; the prefix's
        // post-RoPE K/V come from the store and its hidden states are not needed.
        let suffix_ids = &ids[prefix_rows..];
        let input_ids = Tensor::<2, Int>::from_data(
            TensorData::new(
                suffix_ids.iter().map(|&t| t as i64).collect::<Vec<_>>(),
                [1, suffix_ids.len()],
            ),
            &device,
        );
        // The embedding table may be kept in a 16-bit dtype while the model body
        // computes in another; the cast is exact (the source safetensors are bf16)
        // and costs one [B, S, D] pass.
        let mut x = self.embed_tokens.forward(input_ids);
        if self.quantized {
            x = x.cast(self.body_dtype);
        }

        let suffix = n - prefix_rows;
        let capture_rows = capture_blocks * BLOCK_TOKENS;
        let kvw = self.kv_width();
        for (i, layer) in self.layers.iter().enumerate() {
            let prefix = match reader.as_mut() {
                Some(r) => {
                    let mut pk = vec![0f32; prefix_rows * kvw];
                    let mut pv = vec![0f32; prefix_rows * kvw];
                    // A mid-pass read failure would leave zeros in the K/V prefix
                    // and silently corrupt the embedding. Invalidate the chain and
                    // recompute the whole prompt uncached instead; the retry passes
                    // None, so the recursion is only ever one level deep.
                    if let Err(e) = r
                        .read_f32(2 * i, &mut pk)
                        .and_then(|_| r.read_f32(2 * i + 1, &mut pv))
                    {
                        tracing::warn!(
                            "K/V cache read of layer {i} failed: {e:#}; \
                             invalidating chain and recomputing uncached"
                        );
                        if let (Some(c), Some(hit)) = (cache, hit.as_ref()) {
                            c.invalidate(hit);
                        }
                        return self.forward(ids, rope, attn_chunk, key_block, fused, None);
                    }
                    Some((
                        Tensor::<3>::from_data(TensorData::new(pk, [1, prefix_rows, kvw]), &device),
                        Tensor::<3>::from_data(TensorData::new(pv, [1, prefix_rows, kvw]), &device),
                    ))
                }
                None => None,
            };
            let cap = capture.as_mut().map(|c| (c, i, capture_rows));
            x = layer.forward(
                x,
                rope,
                attn_chunk,
                key_block,
                fused,
                self.quantized,
                prefix_rows,
                prefix.as_ref(),
                cap,
            );
        }
        let x = fused_rms_norm(&self.norm, x);

        let mut captured_rows = 0usize;
        if let Some(cap) = capture {
            match cap.commit() {
                Ok(true) => captured_rows = capture_rows,
                Ok(false) => tracing::debug!("K/V cache declined a capture (budget too small)"),
                Err(e) => tracing::warn!("K/V cache capture failed: {e:#}"),
            }
        }

        let mut stats = super::cache::CacheStats::default();
        if let Some(c) = cache {
            let per_row = c.layout().payload_bytes() / BLOCK_TOKENS;
            stats.hit_rows = prefix_rows;
            stats.computed_rows = suffix;
            stats.captured_rows = captured_rows;
            stats.read_bytes = (prefix_rows * per_row) as u64;
            stats.write_bytes = (captured_rows * per_row) as u64;
        } else {
            stats.computed_rows = n;
        }

        let (attn_s, mlp_s, norms_s) = stage_stats();
        let span = tracing::Span::current();
        span.record("tokens", n as u64);
        span.record("cache_hit_rows", stats.hit_rows as u64);
        span.record("cache_computed_rows", stats.computed_rows as u64);
        span.record("cache_captured_rows", stats.captured_rows as u64);
        span.record("attn_s", attn_s - stages_before.0);
        span.record("mlp_s", mlp_s - stages_before.1);
        span.record("norms_s", norms_s - stages_before.2);
        (
            x.slice(s![.., suffix - 1..suffix, ..]).reshape([1, d]),
            stats,
        )
    }
}

/// Whole-block prefix plan shared by the forward path and its unit tests.
/// `p` never consumes the last row (last-token pooling needs it); a cold pass
/// captures all whole blocks strictly before that row.
fn plan_prefix(n: usize, hit_rows: usize, use_cache: bool) -> (usize, usize) {
    if !use_cache {
        return (0, 0);
    }
    let mut p = hit_rows.min(n.saturating_sub(1));
    p -= p % BLOCK_TOKENS;
    let blocks = if p == 0 {
        n.saturating_sub(1) / BLOCK_TOKENS
    } else {
        0
    };
    (p, blocks)
}

/// Write one layer's post-RoPE K/V prefix into an open capture. A failure is a
/// warning: the capture will be dropped at `commit` (an incomplete layout cannot
/// be committed) and the request still succeeds.
#[allow(clippy::too_many_arguments)]
fn capture_kv(
    cap: &mut kv_cache::Capture,
    layer: usize,
    rows: usize,
    k: &Tensor<4>,
    v: &Tensor<4>,
    s: usize,
    kv: usize,
    d: usize,
) {
    if rows == 0 {
        return;
    }
    for (section, t) in [(2 * layer, k), (2 * layer + 1, v)] {
        let data = t
            .clone()
            .cast(DType::F32)
            .reshape([1, s, kv * d])
            .slice(s![.., 0..rows, ..])
            .into_data();
        match data.try_to_vec::<f32>() {
            Ok(buf) => {
                if let Err(e) = cap.write_f32(section, &buf) {
                    tracing::warn!("K/V cache write of layer {layer} failed: {e:#}");
                }
            }
            Err(e) => tracing::warn!("K/V cache readback of layer {layer} failed: {e:#}"),
        }
    }
}

#[derive(Module, Debug)]
struct Qwen3Layer {
    self_attn: Qwen3Attention,
    mlp: Qwen3Mlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    /// Set when the plan seam is active (`--plan`): one NPU call runs
    /// this block instead of the per-op sequence.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    #[module(skip)]
    plan: Option<u64>,
}

impl Qwen3Layer {
    fn new(cfg: &Qwen3Config, device: &Device) -> Self {
        Self {
            self_attn: Qwen3Attention::new(cfg, device),
            mlp: Qwen3Mlp::new(cfg, device),
            input_layernorm: RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            post_attention_layernorm: RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            #[cfg(all(feature = "npu", target_arch = "aarch64"))]
            plan: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: Tensor<3>,
        rope: &RopeCache,
        attn_chunk: usize,
        key_block: usize,
        fused: bool,
        quantized: bool,
        pos0: usize,
        prefix: Option<&(Tensor<3>, Tensor<3>)>,
        capture: Option<(&mut kv_cache::Capture, usize, usize)>,
    ) -> Tensor<3> {
        #[cfg(all(feature = "npu", target_arch = "aarch64"))]
        if let Some(plan) = self.plan
            && pos0 == 0
            && prefix.is_none()
            && capture.is_none()
        {
            // A pass from position 0 with no cached prefix: the plan replays this
            // exact block (same kernels, same order), one extension op per layer.
            let [_, s, _] = x.dims();
            let cos = rope.cos_rows(pos0, s);
            let sin = rope.sin_rows(pos0, s);
            return crate::rocket::plan_run(x, cos, sin, plan);
        }
        let t = Instant::now();
        let residual = x.clone();
        let h = fused_rms_norm(&self.input_layernorm, x);
        T_NORM_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);

        let t = Instant::now();
        let h = self.self_attn.forward(
            h, rope, attn_chunk, key_block, fused, quantized, pos0, prefix, capture,
        ) + residual;
        T_ATTN_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);

        let t = Instant::now();
        let residual = h.clone();
        let h = fused_rms_norm(&self.post_attention_layernorm, h);
        T_NORM_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);

        let t = Instant::now();
        let out = self.mlp.forward(h, quantized) + residual;
        T_MLP_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        out
    }
}

#[derive(Module, Debug)]
struct Qwen3Attention {
    #[cfg_attr(all(feature = "npu", target_arch = "aarch64"), module(skip))]
    q_proj: Proj,
    #[cfg_attr(all(feature = "npu", target_arch = "aarch64"), module(skip))]
    k_proj: Proj,
    #[cfg_attr(all(feature = "npu", target_arch = "aarch64"), module(skip))]
    v_proj: Proj,
    #[cfg_attr(all(feature = "npu", target_arch = "aarch64"), module(skip))]
    o_proj: Proj,
    /// Set in `--npu` mode: attention runs on the RK3588 NPU.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    #[module(skip)]
    npu_attn: bool,
    /// Set in `--npu` mode: q|k|v packed as one resident weight (one matmul).
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    #[module(skip)]
    qkv_fused: Option<crate::rocket::WeightId>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

impl Qwen3Attention {
    fn new(cfg: &Qwen3Config, device: &Device) -> Self {
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        Self {
            q_proj: Proj::stub(cfg.hidden_size, q_dim, device),
            k_proj: Proj::stub(cfg.hidden_size, kv_dim, device),
            v_proj: Proj::stub(cfg.hidden_size, kv_dim, device),
            o_proj: Proj::stub(q_dim, cfg.hidden_size, device),
            #[cfg(all(feature = "npu", target_arch = "aarch64"))]
            npu_attn: false,
            #[cfg(all(feature = "npu", target_arch = "aarch64"))]
            qkv_fused: None,
            q_norm: RmsNormConfig::new(cfg.head_dim)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            k_norm: RmsNormConfig::new(cfg.head_dim)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
        }
    }

    /// Projections + QK-norm + RoPE. Returns q `[B, S, H, D]`, k/v `[B, S, KV, D]`.
    /// `pos0` is the absolute position of this chunk's first row (the cached prefix
    /// length on a warm pass); the frozen K/V prefix is captured after RoPE.
    #[allow(clippy::too_many_arguments)]
    fn project(
        &self,
        x: Tensor<3>,
        rope: &RopeCache,
        quantized: bool,
        pos0: usize,
        capture: Option<(&mut kv_cache::Capture, usize, usize)>,
    ) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        let [b, s, _] = x.dims();
        let (h, kv, d) = (self.n_heads, self.n_kv_heads, self.head_dim);

        #[cfg(all(feature = "npu", target_arch = "aarch64"))]
        let fused_group: Option<(Tensor<4>, Tensor<4>, Tensor<4>)> =
            self.qkv_fused.as_ref().map(|id| {
                // One NPU matmul for q|k|v; the output is split along N (Q, K, V order).
                let qw = h * d;
                let kw = kv * d;
                let vw = kv * d;
                let qkv = crate::rocket::matmul(x.clone(), id);
                let q = qkv.clone().slice(s![.., .., 0..qw]).reshape([b, s, h, d]);
                let k = qkv
                    .clone()
                    .slice(s![.., .., qw..qw + kw])
                    .reshape([b, s, kv, d]);
                let v = qkv
                    .slice(s![.., .., qw + kw..qw + kw + vw])
                    .reshape([b, s, kv, d]);
                // The fused glue kernel, as in the per-projection branch below:
                // the plan seam replays the block with it, and the two branches
                // of this function must not use different qk-norm kernels.
                (
                    fused_rms_norm(&self.q_norm, q),
                    fused_rms_norm(&self.k_norm, k),
                    v,
                )
            });

        #[cfg(not(all(feature = "npu", target_arch = "aarch64")))]
        let fused_group: Option<(Tensor<4>, Tensor<4>, Tensor<4>)> = None;
        let (q, k, v) = match fused_group {
            Some(group) => group,
            None => {
                let q = self
                    .q_proj
                    .forward(x.clone(), quantized)
                    .reshape([b, s, h, d]);
                let k = self
                    .k_proj
                    .forward(x.clone(), quantized)
                    .reshape([b, s, kv, d]);
                let v = self.v_proj.forward(x, quantized).reshape([b, s, kv, d]);
                (
                    fused_rms_norm(&self.q_norm, q),
                    fused_rms_norm(&self.k_norm, k),
                    v,
                )
            }
        };

        #[cfg(all(feature = "npu", target_arch = "aarch64"))]
        if crate::util::glue::glue() {
            // Fused one-pass RoPE; the tables are the [S, D/2] slices starting at pos0.
            let q = crate::rocket::rope_apply(q, rope.cos_rows(pos0, s), rope.sin_rows(pos0, s));
            let k = crate::rocket::rope_apply(k, rope.cos_rows(pos0, s), rope.sin_rows(pos0, s));
            if let Some((cap, layer, rows)) = capture {
                capture_kv(cap, layer, rows, &k, &v, s, kv, d);
            }
            return (q, k, v);
        }
        let q = rope.apply(q, pos0);
        let k = rope.apply(k, pos0);
        if let Some((cap, layer, rows)) = capture {
            capture_kv(cap, layer, rows, &k, &v, s, kv, d);
        }

        (q, k, v)
    }

    /// Attention: `npu_attn` (RK3588 NPU, `--npu`) when set; otherwise `fused` selects
    /// the backend's fused kernel (`burn::tensor::module::attention`; flex uses a tiled
    /// flash-attention path for long sequences) and `blocked` the tensor-op online-softmax
    /// fallback.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: Tensor<3>,
        rope: &RopeCache,
        chunk: usize,
        key_block: usize,
        fused: bool,
        quantized: bool,
        pos0: usize,
        prefix: Option<&(Tensor<3>, Tensor<3>)>,
        capture: Option<(&mut kv_cache::Capture, usize, usize)>,
    ) -> Tensor<3> {
        let [b, s, _] = x.dims();
        let (h, kv, d) = (self.n_heads, self.n_kv_heads, self.head_dim);
        let (q, k, v) = self.project(x, rope, quantized, pos0, capture);

        #[cfg(all(feature = "npu", target_arch = "aarch64"))]
        if self.npu_attn {
            // NPU attention takes the [1, S, heads*D] layout directly (the
            // head-major f16 buffers and the mask are prepared inside). Long
            // prompts run in query chunks with a per-chunk causal mask; short ones
            // take the dense op (identical to the pre-chunking binary).
            let ks = k.reshape([b, s, kv * d]);
            let vs = v.reshape([b, s, kv * d]);
            let (k_all, v_all) = match prefix {
                Some((pk, pv)) => (
                    Tensor::cat(vec![pk.clone().cast(ks.dtype()), ks], 1),
                    Tensor::cat(vec![pv.clone().cast(vs.dtype()), vs], 1),
                ),
                None => (ks, vs),
            };
            let o = crate::util::causal::causal_attention(
                q.reshape([b, s, h * d]),
                k_all,
                v_all,
                h,
                kv,
                d,
                1.0 / (d as f64).sqrt(),
                None,
                None,
                pos0,
                crate::util::causal::causal_chunk(),
            );
            return self.o_proj.forward(o, quantized);
        }

        let (q, k, v) = (q.swap_dims(1, 2), k.swap_dims(1, 2), v.swap_dims(1, 2));
        let (k_all, v_all) = match prefix {
            Some((pk, pv)) => {
                // The cache stores `[1, p, kv*d]` block rows; the CPU kernels take
                // `[B, KV, keys, D]`. `pos0` is the prefix length p.
                let pkv = pk
                    .clone()
                    .cast(k.dtype())
                    .reshape([1, pos0, kv, d])
                    .swap_dims(1, 2);
                let pvv = pv
                    .clone()
                    .cast(v.dtype())
                    .reshape([1, pos0, kv, d])
                    .swap_dims(1, 2);
                (Tensor::cat(vec![pkv, k], 2), Tensor::cat(vec![pvv, v], 2))
            }
            None => (k, v),
        };
        let o = if fused {
            // GQA is handled natively (16 query heads, 8 kv heads); causal masking is
            // applied inside the kernel. flex applies `seq_kv - seq_q` as the causal
            // offset, so a `[p+s]` key axis with `s` queries starts at absolute p.
            attention(
                q,
                k_all,
                v_all,
                None,
                None,
                AttentionModuleOptions {
                    scale: Some(1.0 / (d as f64).sqrt()),
                    softcap: None,
                    is_causal: true,
                },
            )
        } else {
            self.forward_blocked(q, k_all, v_all, chunk, key_block, pos0)
        };

        let o = o.swap_dims(1, 2).reshape([b, s, h * d]);
        self.o_proj.forward(o, quantized)
    }

    /// Blocked causal attention with an online softmax, expressed with plain tensor ops.
    fn forward_blocked(
        &self,
        q: Tensor<4>,
        k: Tensor<4>,
        v: Tensor<4>,
        chunk: usize,
        key_block: usize,
        pos0: usize,
    ) -> Tensor<4> {
        let [b, h, s, d] = q.dims();
        let kv = k.dims()[1];
        let kn = k.dims()[2];
        // GQA: repeat each kv head `n_heads / n_kv_heads` times.
        let k = k
            .unsqueeze_dim::<5>(2)
            .repeat_dim(2, h / kv)
            .reshape([b, h, kn, d]);
        let v = v
            .unsqueeze_dim::<5>(2)
            .repeat_dim(2, h / kv)
            .reshape([b, h, kn, d]);

        let device = q.device();
        let scale = 1.0 / (d as f64).sqrt();
        let dt = q.dtype();
        let kb = key_block.max(1);

        // Pre-slice keys/values into fixed-size blocks once per layer, so later query
        // blocks reuse them without re-copying growing key prefixes.
        let mut k_blocks: Vec<Tensor<4>> = Vec::new();
        let mut v_blocks: Vec<Tensor<4>> = Vec::new();
        let mut b0 = 0;
        while b0 < kn {
            let b1 = (b0 + kb).min(kn);
            k_blocks.push(k.clone().slice(s![.., .., b0..b1, ..]));
            v_blocks.push(v.clone().slice(s![.., .., b0..b1, ..]));
            b0 = b1;
        }
        drop(k);
        drop(v);

        // Blocked causal attention with an online softmax (flash-attention style): each
        // query block iterates key blocks up to the diagonal (the only block that needs a
        // causal mask), maintaining running max `m`, normalizer `l` and output `acc`.
        // The result is identical to a full-row softmax; the score matrix never exceeds
        // [B, H, chunk, key_block], which keeps it inside cache for long inputs.
        let mut outs = Vec::new();
        let mut q0 = 0;
        while q0 < s {
            let q1 = (q0 + chunk).min(s);
            let c = q1 - q0;
            let qc = q.clone().slice(s![.., .., q0..q1, ..]); // [B, H, C, D]

            let mut m = Tensor::<4>::full([b, h, c, 1], f32::NEG_INFINITY, (&device, DType::F32));
            let mut l = Tensor::<4>::zeros([b, h, c, 1], (&device, DType::F32));
            let mut acc = Tensor::<4>::zeros([b, h, c, d], (&device, DType::F32));

            // Keys are absolute `[0, kn)` while query rows are relative `[q0, q1)`
            // starting at `pos0`. With no prefix (`pos0 = 0`, `kn = s`) this is the
            // original `q1.div_ceil(kb)` / `k1 = min(k0+kb, q1)` / `col <= q0+row`.
            let n_blocks = (pos0 + q1).div_ceil(kb);
            for i in 0..n_blocks {
                let k0 = i * kb;
                let k1 = (k0 + kb).min(pos0 + q1);
                let kc = k_blocks[i].clone().slice(s![.., .., 0..k1 - k0, ..]); // [B, H, K, D]
                let vc = v_blocks[i].clone().slice(s![.., .., 0..k1 - k0, ..]);

                let mut sc = qc.clone().matmul(kc.swap_dims(2, 3)) * scale; // [B, H, C, K]
                if sc.dtype() != DType::F32 {
                    sc = sc.cast(DType::F32);
                }
                if k1 > pos0 + q0 {
                    // keep where absolute col <= pos0 + q0 + row
                    let rows = Tensor::arange(0..c as i64, &device).reshape([1, 1, c, 1]);
                    let cols =
                        Tensor::arange(k0 as i64..k1 as i64, &device).reshape([1, 1, 1, k1 - k0]);
                    let keep = cols.lower_equal(rows + (pos0 + q0) as i64);
                    let fill = keep.bool_not().expand([b, h, c, k1 - k0]);
                    sc = sc.mask_fill(fill, f32::NEG_INFINITY);
                }

                let m_new = m.clone().max_pair(sc.clone().max_dim(3)); // [B, H, C, 1]
                let alpha = (m - m_new.clone()).exp(); // accumulator rescale factor
                let p = (sc - m_new.clone()).exp(); // masked entries are exp(-inf) = 0
                l = l * alpha.clone() + p.clone().sum_dim(3);
                let p_dt = if dt == DType::F32 { p } else { p.cast(dt) };
                acc = acc * alpha + p_dt.matmul(vc);
                m = m_new;
            }

            outs.push((acc / l).cast(dt)); // [B, H, C, D]
            q0 = q1;
        }

        Tensor::cat(outs, 2) // [B, H, S, D]
    }
}

#[derive(Module, Debug)]
struct Qwen3Mlp {
    #[cfg_attr(all(feature = "npu", target_arch = "aarch64"), module(skip))]
    gate_proj: Proj,
    #[cfg_attr(all(feature = "npu", target_arch = "aarch64"), module(skip))]
    up_proj: Proj,
    #[cfg_attr(all(feature = "npu", target_arch = "aarch64"), module(skip))]
    down_proj: Proj,
    /// Set in `--npu` mode: gate|up packed as one resident weight.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    #[module(skip)]
    gateup_fused: Option<crate::rocket::WeightId>,
    intermediate_size: usize,
}

impl Qwen3Mlp {
    fn new(cfg: &Qwen3Config, device: &Device) -> Self {
        Self {
            gate_proj: Proj::stub(cfg.hidden_size, cfg.intermediate_size, device),
            up_proj: Proj::stub(cfg.hidden_size, cfg.intermediate_size, device),
            down_proj: Proj::stub(cfg.intermediate_size, cfg.hidden_size, device),
            #[cfg(all(feature = "npu", target_arch = "aarch64"))]
            gateup_fused: None,
            intermediate_size: cfg.intermediate_size,
        }
    }

    fn forward(&self, x: Tensor<3>, quantized: bool) -> Tensor<3> {
        #[cfg(all(feature = "npu", target_arch = "aarch64"))]
        if let Some(id) = &self.gateup_fused {
            // One NPU matmul for gate|up; the output is split in half along N.
            let n = self.intermediate_size;
            let gu = crate::rocket::matmul(x, id);
            let gate = gu.clone().slice(s![.., .., 0..n]);
            let up = gu.slice(s![.., .., n..2 * n]);
            return self.down_proj.forward(fused_silu_mul(gate, up), quantized);
        }
        let gate = self.gate_proj.forward(x.clone(), quantized);
        let up = self.up_proj.forward(x, quantized);
        self.down_proj.forward(fused_silu_mul(gate, up), quantized)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::kv_cache::{self as store, Config as CacheConfig, Open as CacheOpen};
    use crate::util::proj::Proj;
    use burn::module::Param;
    use burn::tensor::Distribution;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
        let na: f64 = a.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
        dot / (na * nb).max(1e-30)
    }

    fn vecd<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    fn cfg() -> Qwen3Config {
        Qwen3Config {
            vocab_size: 200,
            hidden_size: 64,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 1e4,
            max_position_embeddings: 1024,
        }
    }

    /// Give the synthetic model non-zero projections: `Proj::stub` leaves them
    /// uninitialized (and would lazily fill them with zeros).
    fn randomize(model: &mut Qwen3Embedding, device: &Device) {
        for layer in &mut model.layers {
            let linears = [
                &mut layer.self_attn.q_proj,
                &mut layer.self_attn.k_proj,
                &mut layer.self_attn.v_proj,
                &mut layer.self_attn.o_proj,
                &mut layer.mlp.gate_proj,
                &mut layer.mlp.up_proj,
                &mut layer.mlp.down_proj,
            ];
            for p in linears {
                match p {
                    Proj::Cpu(lin) => {
                        let [i, o] = lin.weight.shape().dims();
                        let w = Tensor::<2>::random([i, o], Distribution::Default, device)
                            .sub_scalar(0.5)
                            .mul_scalar(0.2);
                        lin.weight = Param::from_tensor(w);
                    }
                    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
                    Proj::Npu(_) => {}
                }
            }
        }
    }

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_root(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let d = std::env::temp_dir().join(format!("qwen3-kv-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn open_cache(root: &PathBuf, layout: store::Layout) -> store::KvCache {
        match store::open(CacheConfig {
            root: root.clone(),
            model_fingerprint: "qwen3-test-model".to_string(),
            variant: "qwen3-test-variant".to_string(),
            layout,
            budget_bytes: 0,
        })
        .unwrap()
        {
            CacheOpen::Enabled(c) => c,
            CacheOpen::Disabled(why) => panic!("unexpected lock conflict: {why}"),
        }
    }

    /// burn-flex applies `causal_offset = seq_kv - seq_q`, so a query tensor sliced
    /// from rows `[p, total)` of a `[total]` sequence must see the same keys as the
    /// last `total - p` rows of the full causal pass.
    #[test]
    fn the_fused_attention_causal_offset_is_the_prefix_length() {
        let device = Device::default();
        let (h, kv, d) = (4usize, 2usize, 32usize);
        let (p, s) = (128usize, 128usize);
        let total = p + s;
        let q = Tensor::<4>::random([1, h, total, d], Distribution::Default, &device);
        let k = Tensor::<4>::random([1, kv, total, d], Distribution::Default, &device);
        let v = Tensor::<4>::random([1, kv, total, d], Distribution::Default, &device);
        let opts = AttentionModuleOptions {
            scale: Some(1.0 / (d as f64).sqrt()),
            softcap: None,
            is_causal: true,
        };
        let full = attention(q.clone(), k.clone(), v.clone(), None, None, opts);
        let tail = attention(q.slice(s![.., .., p.., ..]), k, v, None, None, opts);
        // Compare the tail rows of the full pass with the offset pass.
        let a = vecd(full.slice(s![.., .., p.., ..]));
        let b = vecd(tail);
        let c = cosine(&a, &b);
        eprintln!(
            "fused causal-offset tail cosine: {c:.12}, exact_equal={}",
            a == b
        );
        assert!(
            c >= 0.99999,
            "causal offset must reproduce the full pass tail: {c}"
        );

        // p == 0 is the unchanged call.
        let q = Tensor::<4>::random([1, h, s, d], Distribution::Default, &device);
        let k = Tensor::<4>::random([1, kv, s, d], Distribution::Default, &device);
        let v = Tensor::<4>::random([1, kv, s, d], Distribution::Default, &device);
        let a = attention(q.clone(), k.clone(), v.clone(), None, None, opts);
        let b = attention(q.slice(s![.., .., 0.., ..]), k, v, None, None, opts);
        assert_eq!(vecd(a), vecd(b));
    }

    #[test]
    fn the_planner_rounds_hits_to_whole_blocks() {
        assert_eq!(plan_prefix(127, 0, true), (0, 0));
        assert_eq!(plan_prefix(128, 0, true), (0, 0));
        assert_eq!(plan_prefix(129, 0, true), (0, 1));
        assert_eq!(plan_prefix(256, 256, true), (128, 0));
        assert_eq!(plan_prefix(300, 256, true), (256, 0));
        assert_eq!(plan_prefix(64, 0, false), (0, 0));
    }

    #[test]
    fn a_synthetic_model_captures_and_reuses_a_prefix() {
        let device = Device::default();
        let c = cfg();
        let mut model = Qwen3Embedding::new(&c, &device);
        randomize(&mut model, &device);
        let ids: Vec<u32> = (0..300u32).map(|i| (i * 7 + 3) % 200).collect();
        let rope = RopeCache::new(ids.len(), c.head_dim, c.rope_theta, DType::F32, &device);
        let root = temp_root("synthetic");
        let layout = crate::qwen3_embedding::cache::layout(&c);
        let cache = open_cache(&root, layout.clone());

        let (full, no_cache) = model.forward(&ids, &rope, 64, 64, true, None);
        assert_eq!(no_cache.computed_rows, ids.len());
        assert_eq!((no_cache.hit_rows, no_cache.captured_rows), (0, 0));

        let (cold, cold_stats) = model.forward(&ids, &rope, 64, 64, true, Some(&cache));
        assert_eq!(
            vecd(full.clone()),
            vecd(cold.clone()),
            "cold pass must be bit-identical"
        );
        assert_eq!(cold_stats.hit_rows, 0);
        assert_eq!(cold_stats.computed_rows, 300);
        assert_eq!(cold_stats.captured_rows, 256);
        let per_row = layout.payload_bytes() / BLOCK_TOKENS;
        assert_eq!(cold_stats.write_bytes as usize, 256 * per_row);

        let (warm, warm_stats) = model.forward(&ids, &rope, 64, 64, true, Some(&cache));
        assert_eq!(warm_stats.hit_rows, 256);
        assert_eq!(warm_stats.computed_rows, 44);
        assert_eq!(warm_stats.captured_rows, 0);
        assert_eq!(warm_stats.read_bytes as usize, 256 * per_row);
        let a = vecd(full.clone());
        let b = vecd(warm.clone());
        let c = cosine(&a, &b);
        eprintln!(
            "synthetic fused warm cosine: {c:.12}, exact_equal={}",
            a == b
        );
        assert!(c >= 0.99999, "fused warm pass drifted: {c}");

        // The blocked kernel takes the same cached K/V with an absolute pos0.
        let (full_blocked, _) = model.forward(&ids, &rope, 64, 64, false, None);
        let (warm_blocked, blocked_stats) = model.forward(&ids, &rope, 64, 64, false, Some(&cache));
        assert_eq!(blocked_stats.hit_rows, 256);
        let a = vecd(full_blocked);
        let b = vecd(warm_blocked);
        let c = cosine(&a, &b);
        eprintln!(
            "synthetic blocked warm cosine: {c:.12}, exact_equal={}",
            a == b
        );
        assert!(c >= 0.99999, "blocked warm pass drifted: {c}");

        drop(cache);
        let cache = open_cache(&root, layout);
        assert_eq!(cache.match_len(&ids).rows, 256);
        let (_, reopened) = model.forward(&ids, &rope, 64, 64, true, Some(&cache));
        assert_eq!(
            reopened.hit_rows, 256,
            "a fresh opener must hit the same chain"
        );
        drop(cache);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Real-checkpoint gate (loads the 1.2 GB qwen3-embedding checkpoint):
    /// `cargo test --release -p rocket-inference --no-default-features
    /// a_real_checkpoint -- --ignored --nocapture`. Returns early when absent.
    #[test]
    #[ignore = "loads the qwen3-embedding-0.6b checkpoint"]
    fn a_real_checkpoint_captures_and_reuses_a_prefix() {
        use crate::util::checkpoint::Checkpoint;
        let dir = PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join("models/qwen3-embedding-0.6b");
        if !dir.join("config.json").exists() {
            eprintln!(
                "qwen3 K/V cache: no checkpoint at {}, skipping",
                dir.display()
            );
            return;
        }
        let device = Device::default();
        let mut ckpt = crate::util::checkpoint::open_in_dir(&dir).unwrap();
        let (model, cfg) =
            crate::qwen3_embedding::load::load_model(&mut ckpt, DType::F32, false, None, &device)
                .unwrap();
        let text = "The quick brown fox jumps over the lazy dog. ".repeat(64);
        let mut ids = ckpt
            .tokenizer()
            .unwrap()
            .encode(text.as_str(), true)
            .unwrap()
            .get_ids()
            .to_vec();
        if ids.len() < 128 {
            return;
        }
        ids.truncate(512);
        let ids: Vec<u32> = ids.into_iter().map(|t| t as u32).collect();
        let rope = RopeCache::new(ids.len(), cfg.head_dim, cfg.rope_theta, DType::F32, &device);
        let root = temp_root("real");
        let layout = crate::qwen3_embedding::cache::layout(&cfg);
        let cache = open_cache(&root, layout);

        let (full, _) = model.forward(&ids, &rope, 64, 64, true, None);
        let (cold, cold_stats) = model.forward(&ids, &rope, 64, 64, true, Some(&cache));
        let (warm, warm_stats) = model.forward(&ids, &rope, 64, 64, true, Some(&cache));
        assert!(cold_stats.captured_rows > 0);
        assert_eq!(warm_stats.hit_rows, cold_stats.captured_rows);
        let a = vecd(full);
        let b = vecd(warm);
        let c = cosine(&a, &b);
        eprintln!("real checkpoint warm cosine: {c:.9}");
        assert!(c >= 0.99999, "real checkpoint warm pass drifted: {c}");
        let c = vecd(cold);
        assert_eq!(a, c, "real checkpoint cold pass must be bit-identical");
        drop(cache);
        let _ = std::fs::remove_dir_all(&root);
    }
}
