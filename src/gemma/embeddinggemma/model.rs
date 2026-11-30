//! EmbeddingGemma 2 text backbone: an adapted, bidirectional Gemma 4 decoder
//! (Burn, inference only), plus the model assembly that pairs it with the
//! Gemma 4 vision and audio towers (see `crate::gemma::{vision, audio}`).
//!
//! Reference: HF `transformers/models/embedding_gemma2/modeling_embedding_gemma2.py`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, Linear, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::{DType, Int, s};

use crate::gemma::audio::AudioTower;
use crate::gemma::audio_frontend::{AudioFeatures, subsample_mask};
use crate::gemma::config::{AudioConfig, TextConfig, VisionConfig};
use crate::gemma::layers::{ClipBounds, lin};
use crate::gemma::media::PreparedImage;
use crate::gemma::vision::{MultimodalEmbedder, VisionAttn, VisionTower};
use crate::gemma::{chunked_attention, linear_cfg, repeat_kv};
use crate::server::telemetry;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Stage timers (attention / mlp / norms / per-layer embeddings), microseconds.
// ---------------------------------------------------------------------------

static T_ATTN_US: AtomicU64 = AtomicU64::new(0);
static T_MLP_US: AtomicU64 = AtomicU64::new(0);
static T_NORM_US: AtomicU64 = AtomicU64::new(0);
static T_PLE_US: AtomicU64 = AtomicU64::new(0);

/// `(attention_s, mlp_s, norms_s, ple_s)` accumulated since the last reset.
pub fn stage_stats() -> (f64, f64, f64, f64) {
    (
        T_ATTN_US.load(Ordering::Relaxed) as f64 / 1e6,
        T_MLP_US.load(Ordering::Relaxed) as f64 / 1e6,
        T_NORM_US.load(Ordering::Relaxed) as f64 / 1e6,
        T_PLE_US.load(Ordering::Relaxed) as f64 / 1e6,
    )
}

pub fn stage_stats_reset() {
    T_ATTN_US.store(0, Ordering::Relaxed);
    T_MLP_US.store(0, Ordering::Relaxed);
    T_NORM_US.store(0, Ordering::Relaxed);
    T_PLE_US.store(0, Ordering::Relaxed);
}

/// Per-layer attention geometry, resolved from `layer_types` + `per_layer_config`.
#[derive(Debug, Clone)]
pub struct LayerSpec {
    pub head_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub sliding: bool,
}

/// Plain-data model spec (kept out of the module tree).
#[derive(Debug, Clone)]
pub struct TextSpec {
    pub hidden_size: usize,
    pub embedding_dim: usize,
    pub ple_dim: usize,
    /// MLP width; read by the plan registration (NPU builds only).
    #[cfg_attr(not(all(feature = "npu", target_arch = "aarch64")), allow(dead_code))]
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub eps: f64,
    pub sliding_window: usize,
    pub sliding_theta: f64,
    pub full_theta: f64,
    pub layers: Vec<LayerSpec>,
}

impl TextSpec {
    pub fn from_config(cfg: &TextConfig) -> Self {
        let types = cfg.layer_types();
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let ov = cfg.layer_override(i);
                LayerSpec {
                    head_dim: ov.head_dim.unwrap_or_else(|| cfg.head_dim()),
                    n_heads: cfg.num_attention_heads,
                    n_kv_heads: ov.num_key_value_heads.unwrap_or(cfg.num_key_value_heads),
                    sliding: types[i] == "sliding_attention",
                }
            })
            .collect();
        let sliding_theta = cfg
            .rope_parameters
            .sliding_attention
            .as_ref()
            .and_then(|r| r.rope_theta)
            .unwrap_or(10_000.0);
        let full_theta = cfg
            .rope_parameters
            .full_attention
            .as_ref()
            .and_then(|r| r.rope_theta)
            .unwrap_or(1_000_000.0);
        Self {
            hidden_size: cfg.hidden_size,
            embedding_dim: cfg.embedding_dim,
            ple_dim: cfg.hidden_size_per_layer_input,
            intermediate_size: cfg.intermediate_size,
            num_layers: cfg.num_hidden_layers,
            eps: cfg.rms_norm_eps,
            sliding_window: cfg.sliding_window,
            sliding_theta,
            full_theta,
            layers,
        }
    }
}

/// Precomputed RoPE cos/sin table `[max_seq, head_dim / 2]` (GPT-NeoX rotate-half
/// layout: `cos = cat([f, f])`, pairs are the two halves of the head).
#[derive(Debug)]
pub struct RopeTable {
    cos: Tensor<2>,
    sin: Tensor<2>,
}

impl RopeTable {
    pub fn new(max_seq: usize, head_dim: usize, theta: f64, dtype: DType, device: &Device) -> Self {
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| (1.0 / theta.powf(2.0 * i as f64 / head_dim as f64)) as f32)
            .collect();
        let mut cos = Vec::with_capacity(max_seq * half);
        let mut sin = Vec::with_capacity(max_seq * half);
        for pos in 0..max_seq {
            for f in &inv_freq {
                let angle = pos as f32 * *f;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        let cos = Tensor::<2>::from_data(TensorData::new(cos, [max_seq, half]), device).cast(dtype);
        let sin = Tensor::<2>::from_data(TensorData::new(sin, [max_seq, half]), device).cast(dtype);
        Self { cos, sin }
    }

    /// Applies RoPE to `x` of shape `[batch, seq, heads, head_dim]`.
    pub fn apply(&self, x: Tensor<4>) -> Tensor<4> {
        let [_, s, _, _] = x.dims();
        let cos = self.cos.clone().slice(s![0..s, ..]);
        let sin = self.sin.clone().slice(s![0..s, ..]);
        crate::gemma::layers::rope_apply(x, cos, sin)
    }

    /// The cos/sin rows `[0, s)` as `[s, head_dim / 2]` — the slice [`apply`]
    /// uses, for a caller that needs the tables themselves (the plan seam hands
    /// them to one block-level op instead of the tensor-level [`apply`]).
    ///
    /// [`apply`]: Self::apply
    #[cfg_attr(not(all(feature = "npu", target_arch = "aarch64")), allow(dead_code))]
    pub fn rows(&self, s: usize) -> (Tensor<2>, Tensor<2>) {
        (
            self.cos.clone().slice(s![0..s, ..]),
            self.sin.clone().slice(s![0..s, ..]),
        )
    }
}

#[derive(Module, Debug)]
pub struct TextAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    /// Set when the text attention is placed on the NPU: runs on the RK3588 NPU.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    #[module(skip)]
    npu_attn: bool,
}

impl TextAttention {
    fn forward(
        &self,
        x: Tensor<3>,
        rope: &RopeTable,
        spec: &LayerSpec,
        sliding_window: usize,
        eps: f64,
        chunk: usize,
    ) -> Tensor<3> {
        let [b, s, _] = x.dims();
        let (h, kv, d) = (spec.n_heads, spec.n_kv_heads, spec.head_dim);
        let q = lin(&self.q_proj, x.clone()).reshape([b, s, h, d]);
        let k = lin(&self.k_proj, x.clone()).reshape([b, s, kv, d]);
        let v = lin(&self.v_proj, x).reshape([b, s, kv, d]);

        let q = rope.apply(crate::gemma::layers::rms_norm(&self.q_norm, q));
        let k = rope.apply(crate::gemma::layers::rms_norm(&self.k_norm, k));
        let v = crate::gemma::layers::rms_norm_noscale(v, eps);

        #[cfg(all(feature = "npu", target_arch = "aarch64"))]
        if self.npu_attn {
            // NPU attention takes the [1, S, H*D] layout; sliding layers get the
            // symmetric band mask, full layers no mask.
            let qf = q.reshape([b, s, h * d]);
            let kf = k.reshape([b, s, kv * d]);
            let vf = v.reshape([b, s, kv * d]);
            if s > chunk {
                // Chunked attention: a query chunk only attends to the keys it can
                // see, so the score matrix, host softmax and mask stay
                // O(chunk * (chunk + 2*window)) instead of O(s^2), which OOMs the
                // board around 30k. Sliding layers use their band; full layers see
                // every key (no mask) but still process the queries in chunks.
                let chunk = chunk.max(1);
                let mut outs: Vec<Tensor<3>> = Vec::new();
                let mut q0 = 0;
                while q0 < s {
                    let q1 = (q0 + chunk).min(s);
                    let (k0, k1, window) = if spec.sliding {
                        (
                            q0.saturating_sub(sliding_window),
                            (q1 + sliding_window).min(s),
                            sliding_window as i64,
                        )
                    } else {
                        (0, s, -1)
                    };
                    let qc = qf.clone().slice(s![.., q0..q1, ..]);
                    let kc = kf.clone().slice(s![.., k0..k1, ..]);
                    let vc = vf.clone().slice(s![.., k0..k1, ..]);
                    outs.push(crate::rocket::attention_window_block(
                        qc, kc, vc, h, kv, d, 1.0, None, window, q0 as i64, k0 as i64,
                    ));
                    q0 = q1;
                }
                return lin(&self.o_proj, Tensor::cat(outs, 1));
            }
            let window = if spec.sliding {
                sliding_window as i64
            } else {
                -1
            };
            let o = crate::rocket::attention_window(qf, kf, vf, h, kv, d, 1.0, None, window);
            return lin(&self.o_proj, o);
        }

        let q = q.swap_dims(1, 2);
        let k = repeat_kv(k.swap_dims(1, 2), h / kv);
        let v = repeat_kv(v.swap_dims(1, 2), h / kv);
        let window = spec.sliding.then_some(sliding_window);
        let o = chunked_attention(q, k, v, window, chunk);
        let o = o.swap_dims(1, 2).reshape([b, s, h * d]);
        lin(&self.o_proj, o)
    }
}

#[derive(Module, Debug)]
pub struct TextMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl TextMlp {
    fn new(cfg: &TextConfig, device: &Device) -> Self {
        Self {
            gate_proj: linear_cfg(cfg.hidden_size, cfg.intermediate_size).init(device),
            up_proj: linear_cfg(cfg.hidden_size, cfg.intermediate_size).init(device),
            down_proj: linear_cfg(cfg.intermediate_size, cfg.hidden_size).init(device),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let gate = lin(&self.gate_proj, x.clone());
        let up = lin(&self.up_proj, x);
        lin(&self.down_proj, crate::gemma::layers::gelu_mul(gate, up))
    }
}

/// The third residual sub-block of a decoder layer: gate the per-layer embedding
/// slice into the residual stream.
#[derive(Module, Debug)]
pub struct TextPleBlock {
    per_layer_input_gate: Linear,
    per_layer_projection: Linear,
    post_per_layer_input_norm: RmsNorm,
}

impl TextPleBlock {
    fn new(cfg: &TextConfig, device: &Device) -> Self {
        Self {
            per_layer_input_gate: linear_cfg(cfg.hidden_size, cfg.hidden_size_per_layer_input)
                .init(device),
            per_layer_projection: linear_cfg(cfg.hidden_size_per_layer_input, cfg.hidden_size)
                .init(device),
            post_per_layer_input_norm: RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
        }
    }

    /// Returns the PLE contribution (residual add and `layer_scalar` are applied
    /// by the caller, matching the reference).
    fn forward(&self, x: Tensor<3>, per_layer_input: Tensor<3>) -> Tensor<3> {
        let gate = lin(&self.per_layer_input_gate, x);
        let h = crate::gemma::layers::gelu_mul(gate, per_layer_input);
        let h = lin(&self.per_layer_projection, h);
        crate::gemma::layers::rms_norm(&self.post_per_layer_input_norm, h)
    }
}

/// Projection-only per-layer embeddings (no token-identity table in
/// EmbeddingGemma 2).
#[derive(Module, Debug)]
pub struct TextPle {
    per_layer_model_projection: Linear,
    per_layer_projection_norm: RmsNorm,
    /// Per-layer resident weights (`--npu`): the projection is packed as one
    /// `[ple_dim, hidden]` weight per decoder layer, so a forward computes only
    /// the layer it is about to use. Empty on the CPU path (and on an NPU build
    /// whose text stage stays on the CPU), which reads the dense weight instead.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    #[module(skip)]
    ple_chunks: Vec<crate::rocket::WeightId>,
}

/// Where the per-layer PLE projection comes from for one forward. The dense
/// weight is hosted once per call, and dequantized once in `--quant q8` (the
/// low-RAM path otherwise re-dequantizes per layer).
#[allow(clippy::large_enum_variant)] // one value per forward; the tensor is a descriptor
enum PleSource {
    Dense(Tensor<2>),
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    Npu(Vec<crate::rocket::WeightId>),
}

impl TextPle {
    fn new(cfg: &TextConfig, device: &Device) -> Self {
        Self {
            per_layer_model_projection: linear_cfg(
                cfg.hidden_size,
                cfg.num_hidden_layers * cfg.hidden_size_per_layer_input,
            )
            .init(device),
            per_layer_projection_norm: RmsNormConfig::new(cfg.hidden_size_per_layer_input)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            #[cfg(all(feature = "npu", target_arch = "aarch64"))]
            ple_chunks: Vec::new(),
        }
    }

    /// The projection weight for one forward (resident per-layer weights, or
    /// the dense host weight).
    fn source(&self, spec: &TextSpec) -> PleSource {
        #[cfg(all(feature = "npu", target_arch = "aarch64"))]
        if !self.ple_chunks.is_empty() {
            return PleSource::Npu(self.ple_chunks.clone());
        }
        let w = self.per_layer_model_projection.weight.val();
        debug_assert_eq!(
            w.dims()[1],
            spec.num_layers * spec.ple_dim,
            "PLE projection width"
        );
        if crate::gemma::layers::is_quantized() {
            let dt = crate::gemma::layers::weight_dtype(&self.per_layer_model_projection.weight);
            PleSource::Dense(w.dequantize().cast(dt))
        } else {
            PleSource::Dense(w)
        }
    }

    /// `[B, S, hidden] -> [B, S, ple_dim]` for decoder layer `i`.
    ///
    /// Computed one layer at a time instead of projecting the whole
    /// `[B, S, num_layers, ple_dim]` table up front: that table is 48 KiB per
    /// token (384 MiB at 8k in f32) and it stayed alive across every layer.
    /// Projecting a `[B, S, hidden] x [hidden, ple_dim]` slice per layer keeps
    /// only the token embedding plus the running hidden state.
    fn projection(&self, src: &PleSource, x: &Tensor<3>, spec: &TextSpec, i: usize) -> Tensor<3> {
        let d = spec.ple_dim;
        let p = match src {
            PleSource::Dense(w) => {
                let ws = w.clone().slice(s![.., i * d..(i + 1) * d]);
                burn::tensor::module::linear(x.clone(), ws, None)
            }
            #[cfg(all(feature = "npu", target_arch = "aarch64"))]
            PleSource::Npu(ids) => crate::rocket::matmul(x.clone(), &ids[i]),
        };
        let scale = (spec.hidden_size as f64).powf(-0.5);
        let p = p.mul_scalar(scale);
        crate::gemma::layers::rms_norm(&self.per_layer_projection_norm, p)
    }

    /// The projection weight, for the loader's per-layer NPU pack.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub(crate) fn projection_mut(&mut self) -> &mut Linear {
        &mut self.per_layer_model_projection
    }

    /// Install the per-layer resident weights (`--npu`).
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub(crate) fn set_chunks(&mut self, ids: Vec<crate::rocket::WeightId>) {
        self.ple_chunks = ids;
    }

    /// How many per-layer resident weights are installed (the load report).
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub(crate) fn chunks_len(&self) -> usize {
        self.ple_chunks.len()
    }
}

#[derive(Module, Debug)]
pub struct TextLayer {
    input_layernorm: RmsNorm,
    self_attn: TextAttention,
    post_attention_layernorm: RmsNorm,
    pre_feedforward_layernorm: RmsNorm,
    mlp: TextMlp,
    post_feedforward_layernorm: RmsNorm,
    ple_block: TextPleBlock,
    layer_scalar: Param<Tensor<1>>,
    /// Set when the plan seam is active (`--plan` on, f32 body with NPU
    /// attention and the fused glue): one extension op runs this whole block.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    #[module(skip)]
    plan: Option<u64>,
}

impl TextLayer {
    /// `cfg` must be the *per-layer resolved* geometry (head_dim / kv heads of
    /// this layer), as reported by `TextSpec::layers[i]`.
    fn new(cfg: &TextConfig, spec: &LayerSpec, device: &Device) -> Self {
        let h = spec.n_heads;
        let kv = spec.n_kv_heads;
        let d = spec.head_dim;
        let eps = cfg.rms_norm_eps;
        Self {
            input_layernorm: RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(eps)
                .init(device),
            self_attn: TextAttention {
                q_proj: linear_cfg(cfg.hidden_size, h * d).init(device),
                k_proj: linear_cfg(cfg.hidden_size, kv * d).init(device),
                v_proj: linear_cfg(cfg.hidden_size, kv * d).init(device),
                o_proj: linear_cfg(h * d, cfg.hidden_size).init(device),
                q_norm: RmsNormConfig::new(d).with_epsilon(eps).init(device),
                k_norm: RmsNormConfig::new(d).with_epsilon(eps).init(device),
                #[cfg(all(feature = "npu", target_arch = "aarch64"))]
                npu_attn: false,
            },
            post_attention_layernorm: RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(eps)
                .init(device),
            pre_feedforward_layernorm: RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(eps)
                .init(device),
            mlp: TextMlp::new(cfg, device),
            post_feedforward_layernorm: RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(eps)
                .init(device),
            ple_block: TextPleBlock::new(cfg, device),
            layer_scalar: Param::from_tensor(Tensor::ones([1], device)),
            #[cfg(all(feature = "npu", target_arch = "aarch64"))]
            plan: None,
        }
    }

    /// Register this layer's plan (the plan seam, `--plan`).
    ///
    /// Returns `false` when any of the nine projections is not a resident NPU
    /// weight, so the caller leaves that layer on the per-op path. The seven
    /// norm gammas and `layer_scalar` travel in one `params` tensor and the nine
    /// weight handles in one `ids` tensor: Burn has no tensor-of-handles and the
    /// op arity is at the extension limit.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    fn register_plan(&mut self, spec: &TextSpec, ls: &LayerSpec) -> bool {
        use crate::gemma::layers::npu_weight_id;

        let (Some(q), Some(k), Some(v), Some(o)) = (
            npu_weight_id(&self.self_attn.q_proj.weight),
            npu_weight_id(&self.self_attn.k_proj.weight),
            npu_weight_id(&self.self_attn.v_proj.weight),
            npu_weight_id(&self.self_attn.o_proj.weight),
        ) else {
            return false;
        };
        let (Some(gate), Some(up), Some(down)) = (
            npu_weight_id(&self.mlp.gate_proj.weight),
            npu_weight_id(&self.mlp.up_proj.weight),
            npu_weight_id(&self.mlp.down_proj.weight),
        ) else {
            return false;
        };
        let (Some(ple_gate), Some(ple_proj)) = (
            npu_weight_id(&self.ple_block.per_layer_input_gate.weight),
            npu_weight_id(&self.ple_block.per_layer_projection.weight),
        ) else {
            return false;
        };

        let device = self.layer_scalar.val().device();
        let mut params: Vec<f32> = Vec::with_capacity(5 * spec.hidden_size + 2 * ls.head_dim + 1);
        for gamma in [
            self.input_layernorm.gamma.val(),
            self.post_attention_layernorm.gamma.val(),
            self.self_attn.q_norm.gamma.val(),
            self.self_attn.k_norm.gamma.val(),
            self.pre_feedforward_layernorm.gamma.val(),
            self.post_feedforward_layernorm.gamma.val(),
            self.ple_block.post_per_layer_input_norm.gamma.val(),
            self.layer_scalar.val(),
        ] {
            params.extend(
                gamma
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("plan norm gamma / layer scalar f32"),
            );
        }
        let ids: Vec<f32> = [q, k, v, o, gate, up, down, ple_gate, ple_proj]
            .iter()
            .map(|w| w.id() as f32)
            .collect();

        let id = crate::rocket::gemma_plan_register(
            Tensor::<1>::from_data(TensorData::new(ids, [9]), &device),
            Tensor::<1>::from_data(
                TensorData::new(params, [5 * spec.hidden_size + 2 * ls.head_dim + 1]),
                &device,
            ),
            spec.hidden_size,
            ls.n_heads,
            ls.n_kv_heads,
            ls.head_dim,
            spec.intermediate_size,
            spec.ple_dim,
            spec.sliding_window,
            ls.sliding,
            spec.eps,
        );
        self.plan = Some(id);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: Tensor<3>,
        ple_i: Tensor<3>,
        rope: &RopeTable,
        spec: &LayerSpec,
        sliding_window: usize,
        eps: f64,
        chunk: usize,
    ) -> Tensor<3> {
        #[cfg(all(feature = "npu", target_arch = "aarch64"))]
        if let Some(plan) = self.plan {
            // A one-record pass: the plan replays this exact block (same kernels,
            // same order). A batched pass (never used by the embedding paths)
            // stays on the per-op code below.
            let [b, s, _] = x.dims();
            if b == 1 {
                let (cos, sin) = rope.rows(s);
                return crate::rocket::gemma_plan_run(x, ple_i, cos, sin, chunk, plan);
            }
        }
        let residual = x.clone();
        let t = Instant::now();
        let h = crate::gemma::layers::rms_norm(&self.input_layernorm, x);
        T_NORM_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);

        let t = Instant::now();
        let h = self
            .self_attn
            .forward(h, rope, spec, sliding_window, eps, chunk);
        T_ATTN_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);

        let t = Instant::now();
        let h = crate::gemma::layers::rms_norm(&self.post_attention_layernorm, h);
        T_NORM_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        let x = residual + h;

        let residual = x.clone();
        let t = Instant::now();
        let h = crate::gemma::layers::rms_norm(&self.pre_feedforward_layernorm, x);
        T_NORM_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);

        let t = Instant::now();
        let h = self.mlp.forward(h);
        T_MLP_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);

        let t = Instant::now();
        let h = crate::gemma::layers::rms_norm(&self.post_feedforward_layernorm, h);
        T_NORM_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        let x = residual + h;

        let t = Instant::now();
        let residual = x.clone();
        let h = self.ple_block.forward(x, ple_i);
        T_PLE_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        let x = residual + h;
        x * self.layer_scalar.val().reshape([1, 1, 1])
    }
}

#[derive(Module, Debug)]
pub struct TextModel {
    embed_tokens: Embedding,
    ple: TextPle,
    layers: Vec<TextLayer>,
    norm: RmsNorm,
    embedding_projection: Linear,
    #[module(skip)]
    spec: TextSpec,
}

/// Root of the checkpoint module tree: the text backbone plus an optional
/// multimodal set (keys are `language_model.*`, `vision_tower.*`, ...).
#[derive(Module, Debug)]
pub struct Emb2Model {
    language_model: TextModel,
    /// Vision tower plus its embedder. `None` until loaded: text-only runs
    /// never allocate it, and `--defer-towers` loads it on the first image or
    /// video request (an audio-only request does not).
    #[module(skip)]
    vision_towers: Option<VisionTowers>,
    /// Audio tower plus its embedder (same deferred policy as the vision half).
    #[module(skip)]
    audio_towers: Option<AudioTowers>,
}

/// The vision half of the multimodal set (`vision_tower.*`, `embed_vision.*`).
///
/// A separate module behind the text model's `#[module(skip)]` field, with its
/// fields keeping their checkpoint names so a focused store pass matches the
/// file keys without remapping. Splitting it from [`AudioTowers`] lets a
/// deferred load install only the half a request uses: the audio tower is the
/// larger one (~1.16 GiB f32, ~0.30 GiB in Q8), so image and video requests no
/// longer pay for it.
#[derive(Module, Debug)]
pub struct VisionTowers {
    vision_tower: VisionTower,
    embed_vision: MultimodalEmbedder,
}

impl VisionTowers {
    pub fn new(vision_cfg: &VisionConfig, text_hidden: usize, device: &Device) -> Self {
        Self {
            vision_tower: VisionTower::new(vision_cfg, device),
            embed_vision: MultimodalEmbedder::new(vision_cfg.hidden_size, text_hidden, device),
        }
    }

    pub fn spec(&self) -> &crate::gemma::vision::VisionSpec {
        self.vision_tower.spec()
    }

    /// Image (or video frame) soft tokens: the tower forward followed by the
    /// embedding projection.
    pub fn forward(
        &self,
        img: &PreparedImage,
        chunk: usize,
        attn: VisionAttn,
        layers: Option<&std::path::Path>,
    ) -> Tensor<2> {
        let pooled = self.vision_tower.forward(img, chunk, attn, layers);
        self.embed_vision
            .forward(pooled, self.vision_tower.spec().eps)
    }

    /// Pack the vision tower's projections (q/k/v/o + gate/up/down per layer)
    /// and `embed_vision` into resident NPU memory, dropping the CPU copies:
    /// 65 weights with the fused groups (q|k|v and gate|up), 113 without
    /// (`ROCKET_NPU_FUSED=0`). Returns `(weights, resident bytes)`.
    ///
    /// EmbeddingGemma 2's tower has no clip bounds; a tower with clipped linears
    /// (Gemma 4 E2B) would pack only the unclipped ones, so the loader calls
    /// this for EmbeddingGemma 2 only.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub fn pack_npu(&mut self, device: &Device) -> (usize, usize) {
        let (mut weights, mut bytes) = self.vision_tower.pack_npu(device);
        let (w, b) = self.embed_vision.pack_npu(device);
        weights += w;
        bytes += b;
        (weights, bytes)
    }

    /// Register the vision tower's block plans (the plan seam, `--plan`).
    /// Returns `(planned, total)`; see [`VisionTower::register_plans`].
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub fn register_plans(&mut self) -> (usize, usize) {
        self.vision_tower.register_plans()
    }

    /// Release the resident NPU weights a `--npu` pack installed for this half
    /// (the module is about to be dropped by an idle unload). A no-op when the
    /// half was not packed.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub fn release_npu_weights(&mut self) {
        let mut fused = Vec::new();
        self.vision_tower.take_npu_weights(&mut fused);
        for id in fused {
            crate::rocket::release_weight(id);
        }
        crate::gemma::layers::release_module_npu_weights(&self.vision_tower);
        crate::gemma::layers::release_module_npu_weights(&self.embed_vision);
    }

    /// CPU builds pack no weights: dropping the module is the whole unload.
    #[cfg(not(all(feature = "npu", target_arch = "aarch64")))]
    pub fn release_npu_weights(&mut self) {}
}

/// The audio half of the multimodal set (`audio_tower.*`, `embed_audio.*`): the
/// CPU-only tower and its embedding projection.
#[derive(Module, Debug)]
pub struct AudioTowers {
    audio_tower: AudioTower,
    embed_audio: MultimodalEmbedder,
}

impl AudioTowers {
    pub fn new(
        audio_cfg: &AudioConfig,
        audio_bounds: &HashMap<String, ClipBounds>,
        text_hidden: usize,
        device: &Device,
    ) -> Self {
        Self {
            audio_tower: AudioTower::new(audio_cfg, audio_bounds, device),
            embed_audio: MultimodalEmbedder::new(audio_cfg.output_proj_dims, text_hidden, device),
        }
    }

    /// Audio soft tokens (valid frames only).
    pub fn forward(&self, feats: &AudioFeatures, debug_dir: Option<&std::path::Path>) -> Tensor<2> {
        let h = self.audio_tower.forward_debug(feats, debug_dir);
        let device = h.device();
        let (m1, _) = subsample_mask(&feats.mask);
        let (m2, _) = subsample_mask(&m1);
        let keep: Vec<i64> = m2
            .iter()
            .enumerate()
            .filter(|(_, v)| **v)
            .map(|(i, _)| i as i64)
            .collect();
        let n = keep.len();
        let idx = Tensor::<1, Int>::from_data(TensorData::new(keep, [n]), &device);
        let h = h.select(0, idx);
        self.embed_audio.forward(h, self.audio_tower.spec().eps)
    }
}

impl Emb2Model {
    pub fn new(text_cfg: &TextConfig, device: &Device) -> Self {
        Self {
            language_model: TextModel::new(text_cfg, device),
            vision_towers: None,
            audio_towers: None,
        }
    }

    /// Which tower halves are loaded (`--defer-towers` starts with none and the
    /// loader installs each half on the first request that needs it).
    pub fn towers_loaded(&self) -> crate::gemma::TowerSet {
        crate::gemma::TowerSet {
            vision: self.vision_towers.is_some(),
            audio: self.audio_towers.is_some(),
        }
    }

    pub fn set_vision_towers(&mut self, towers: VisionTowers) {
        self.vision_towers = Some(towers);
    }

    pub fn set_audio_towers(&mut self, towers: AudioTowers) {
        self.audio_towers = Some(towers);
    }

    /// Drop the loaded tower halves `which` names and return what was dropped.
    ///
    /// The server's idle unload (`--unload-idle`) uses this: a deferred half
    /// that has not been used for the timeout is dropped (its resident NPU
    /// weights are released first), and the next media request loads it again
    /// through `load_towers`. Halves that are not loaded are skipped.
    pub fn unload_towers(&mut self, which: crate::gemma::TowerSet) -> crate::gemma::TowerSet {
        let mut dropped = crate::gemma::TowerSet::NONE;
        if which.vision
            && let Some(mut part) = self.vision_towers.take()
        {
            part.release_npu_weights();
            dropped.vision = true;
        }
        if which.audio && self.audio_towers.take().is_some() {
            dropped.audio = true;
        }
        dropped
    }

    pub fn vision_towers(&self) -> &VisionTowers {
        self.vision_towers
            .as_ref()
            .expect("vision tower not loaded (see --defer-towers)")
    }

    pub fn audio_towers(&self) -> &AudioTowers {
        self.audio_towers
            .as_ref()
            .expect("audio tower not loaded (see --defer-towers)")
    }

    pub fn text(&self) -> &TextModel {
        &self.language_model
    }

    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub fn text_mut(&mut self) -> &mut TextModel {
        &mut self.language_model
    }

    /// Soft tokens for one prepared image: `[num_soft_tokens, text_hidden]`.
    pub fn image_soft_tokens(
        &self,
        img: &PreparedImage,
        chunk: usize,
        attn: VisionAttn,
    ) -> Tensor<2> {
        self.vision_towers().forward(img, chunk, attn, None)
    }

    pub fn audio_soft_tokens_debug(
        &self,
        feats: &AudioFeatures,
        debug_dir: Option<&std::path::Path>,
    ) -> Tensor<2> {
        self.audio_towers().forward(feats, debug_dir)
    }

    /// Mean-pooled embedding of `input_ids`, with optional image soft tokens
    /// scattered into the positions listed in `soft`.
    #[telemetry::instrument(
        name = "forward",
        skip_all,
        fields(
            tokens = input_ids.dims()[1],
            attn_s = tracing::field::Empty,
            mlp_s = tracing::field::Empty,
            norms_s = tracing::field::Empty,
            ple_s = tracing::field::Empty,
        )
    )]
    pub fn embed_ids(
        &self,
        input_ids: Tensor<2, Int>,
        rope: &TextRope,
        chunk: usize,
        soft: Option<(Vec<usize>, Tensor<2>)>,
    ) -> Tensor<2> {
        let [b, s] = input_ids.dims();
        let d = self.language_model.spec().hidden_size;
        let dim = self.language_model.embedding_dim();
        let device = input_ids.device();
        let stages_before = stage_stats();
        let mut x = self.language_model.embed_tokens_scaled(input_ids);
        if let Some((positions, tokens)) = soft {
            let dtype = x.dtype();
            let mut data: Vec<f32> = x
                .cast(DType::F32)
                .into_data()
                .try_to_vec()
                .expect("embeddings f32");
            let values: Vec<f32> = tokens
                .cast(DType::F32)
                .into_data()
                .try_to_vec()
                .expect("soft tokens f32");
            let dd = values.len() / positions.len().max(1);
            for (i, &pos) in positions.iter().enumerate() {
                data[pos * d..pos * d + dd].copy_from_slice(&values[i * dd..(i + 1) * dd]);
            }
            x = Tensor::<3>::from_data(TensorData::new(data, [b, s, d]), &device).cast(dtype);
        }
        let h = self.language_model.forward_embeds(x, rope, chunk);
        let (attn_s, mlp_s, norms_s, ple_s) = stage_stats();
        let span = tracing::Span::current();
        span.record("attn_s", attn_s - stages_before.0);
        span.record("mlp_s", mlp_s - stages_before.1);
        span.record("norms_s", norms_s - stages_before.2);
        span.record("ple_s", ple_s - stages_before.3);
        h.mean_dim(1).reshape([b, dim])
    }
}

impl crate::gemma::inputs::MediaModel for Emb2Model {
    fn vision_spec(&self) -> &crate::gemma::vision::VisionSpec {
        self.vision_towers().spec()
    }

    fn encode_image(
        &self,
        img: &PreparedImage,
        chunk: usize,
        attn: VisionAttn,
        debug_dir: Option<&std::path::Path>,
        layers: Option<&std::path::Path>,
    ) -> Tensor<2> {
        if debug_dir.is_some() {
            let _ = self.vision_towers().forward(img, chunk, attn, layers);
        }
        self.image_soft_tokens(img, chunk, attn)
    }

    fn encode_audio(
        &self,
        feats: &AudioFeatures,
        debug_dir: Option<&std::path::Path>,
    ) -> Tensor<2> {
        self.audio_soft_tokens_debug(feats, debug_dir)
    }
}

impl TextModel {
    pub fn new(cfg: &TextConfig, device: &Device) -> Self {
        let spec = TextSpec::from_config(cfg);
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| TextLayer::new(cfg, &spec.layers[i], device))
            .collect();
        Self {
            embed_tokens: EmbeddingConfig::new(cfg.vocab_size, cfg.hidden_size).init(device),
            ple: TextPle::new(cfg, device),
            layers,
            norm: RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            embedding_projection: linear_cfg(cfg.hidden_size, cfg.embedding_dim).init(device),
            spec,
        }
    }

    pub fn spec(&self) -> &TextSpec {
        &self.spec
    }

    /// Visit every text projection weight (q/k/v/o, MLP, the output projection).
    ///
    /// The PLE projection is handled separately by the NPU loader: it is packed
    /// one layer at a time (see [`TextPle::projection`]).
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub fn for_each_projection_mut(&mut self, mut f: impl FnMut(&mut Linear)) {
        for layer in &mut self.layers {
            f(&mut layer.self_attn.q_proj);
            f(&mut layer.self_attn.k_proj);
            f(&mut layer.self_attn.v_proj);
            f(&mut layer.self_attn.o_proj);
            f(&mut layer.mlp.gate_proj);
            f(&mut layer.mlp.up_proj);
            f(&mut layer.mlp.down_proj);
            f(&mut layer.ple_block.per_layer_input_gate);
            f(&mut layer.ple_block.per_layer_projection);
        }
        f(&mut self.embedding_projection);
    }

    /// The PLE projection block (the loader packs its weight per layer).
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub(crate) fn ple_mut(&mut self) -> &mut TextPle {
        &mut self.ple
    }

    /// Installed per-layer PLE weights (the load report).
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub(crate) fn ple_chunks_len(&self) -> usize {
        self.ple.chunks_len()
    }

    /// Enable/disable NPU attention on every layer (`--text-attn-device npu`).
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub fn set_npu_attn(&mut self, on: bool) {
        for layer in &mut self.layers {
            layer.self_attn.npu_attn = on;
        }
    }

    /// Register every text layer's block plan (the plan seam, `--plan`).
    ///
    /// Returns `(planned, total)`; a layer whose nine projections are not all
    /// resident NPU weights stays on the per-op path (and the caller reports the
    /// count). Only the loader may call this: it requires the packed weights,
    /// the NPU attention flag and the fused glue to be in place already.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    pub(crate) fn register_plans(&mut self) -> (usize, usize) {
        let spec = &self.spec;
        let mut planned = 0;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            if layer.register_plan(spec, &spec.layers[i]) {
                planned += 1;
            }
        }
        (planned, self.layers.len())
    }

    /// RoPE tables for the sequence length `max_seq`: sliding and full layers
    /// use different head dims and thetas.
    pub fn rope_tables(&self, max_seq: usize, dtype: DType, device: &Device) -> TextRope {
        let mut sliding = None;
        let mut full = None;
        for ls in &self.spec.layers {
            if ls.sliding {
                if sliding.is_none() {
                    sliding = Some(RopeTable::new(
                        max_seq,
                        ls.head_dim,
                        self.spec.sliding_theta,
                        dtype,
                        device,
                    ));
                }
            } else if full.is_none() {
                full = Some(RopeTable::new(
                    max_seq,
                    ls.head_dim,
                    self.spec.full_theta,
                    dtype,
                    device,
                ));
            }
        }
        TextRope { sliding, full }
    }

    /// The scaled token embedding (`x * sqrt(hidden)`).
    pub fn embed_tokens_scaled(&self, input_ids: Tensor<2, Int>) -> Tensor<3> {
        let scale = (self.spec.hidden_size as f64).sqrt();
        let x = self.embed_tokens.forward(input_ids);
        // The table is kept f16 while the body computes f32 (the loader converts
        // it at load time); the cast costs one `[B, S, D]` pass.
        let dt = crate::gemma::layers::model_dtype();
        let x = if x.dtype() == dt { x } else { x.cast(dt) };
        x.mul_scalar(scale)
    }

    pub fn embedding_dim(&self) -> usize {
        self.spec.embedding_dim
    }

    /// The decoder stack over already-embedded inputs `[B, S, hidden]`.
    pub fn forward_embeds(&self, x: Tensor<3>, rope: &TextRope, chunk: usize) -> Tensor<3> {
        let spec = &self.spec;
        // The PLE projection is evaluated one layer at a time from the scaled
        // token embedding, so `x0` stays alive through the loop (one
        // `[B, S, hidden]` buffer instead of the whole per-layer table).
        let x0 = x;
        let ple = self.ple.source(spec);
        let mut h = x0.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            let ls = &spec.layers[i];
            let t = Instant::now();
            let ple_i = self.ple.projection(&ple, &x0, spec, i);
            T_PLE_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            let rope = if ls.sliding {
                rope.sliding.as_ref().expect("sliding rope table")
            } else {
                rope.full.as_ref().expect("full rope table")
            };
            h = layer.forward(h, ple_i, rope, ls, spec.sliding_window, spec.eps, chunk);
        }
        lin(
            &self.embedding_projection,
            crate::gemma::layers::rms_norm(&self.norm, h),
        )
    }
}

/// The two RoPE tables used by a text backbone (only the layer types present).
pub struct TextRope {
    sliding: Option<RopeTable>,
    full: Option<RopeTable>,
}
