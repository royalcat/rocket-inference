//! A driver-owned transformer block plan.
//!
//! One [`BlockPlan`] describes a pre-norm dense decoder block — the shape Qwen3's
//! `Qwen3Layer`, EmbeddingGemma 2's `TextLayer` and Clef's thinker block share — and
//! [`BlockPlan::run`] replays it against a [`Backend`] that supplies the two device
//! primitives: a resident-weight matmul and one masked grouped-query attention call.
//!
//! The replay stays inside the driver crate on purpose. The host math is
//! [`super::exec`]'s (the same kernels the per-op Burn path runs), and the
//! **attention schedule** — whole sequence vs query chunks, the key range of each
//! chunk and the mask kind — lives here as well ([`chunk_plan`]), so a backend only
//! has to map an [`AttnCall`] to its own mask mode. A non-Burn engine (Clef's int8
//! expert streaming) therefore gets the block structure and the schedule from here
//! instead of re-deriving them around its own weights.

use super::exec::{gelu_mul_values, rms_norm_values, rope_values, silu_mul_values};
use crate::error::{Error, Result};

/// A caller-owned resident weight.
///
/// The driver never dereferences the id: [`Backend::matmul`] maps it to its own
/// weight registry (`burn-rocket`'s `WeightId`, a Clef engine slot, ...).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WeightSlot(pub u64);

/// The attention input projections: one fused `[q|k|v]` weight packed along N
/// (Qwen3, so one matmul produces all three) or three separate weights
/// (EmbeddingGemma 2, Clef).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qkv {
    /// A `[hidden -> heads*head_dim + 2*kv_heads*head_dim]` weight whose N axis is
    /// `q | k | v` per row.
    Fused(WeightSlot),
    Separate {
        q: WeightSlot,
        k: WeightSlot,
        v: WeightSlot,
    },
}

/// The dense feed-forward half of the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mlp {
    /// One fused `[gate | up]` weight per row (Qwen3), SiLU-gated.
    Silu {
        gate_up: WeightSlot,
        down: WeightSlot,
    },
    /// Separate gate/up weights (EmbeddingGemma 2), GELU(tanh)-gated.
    Gelu {
        gate: WeightSlot,
        up: WeightSlot,
        down: WeightSlot,
    },
    /// No dense MLP: the block ends at the attention residual, and the caller runs
    /// its own mix (Clef's router and experts). `pre_ffn_norm` is then unused.
    None,
}

/// The per-layer-embedding residual sub-block (EmbeddingGemma 2 / Gemma 4).
///
/// `act += rms_norm(matmul(gelu(matmul(act, gate)) * ple_i, proj), post_norm)`.
#[derive(Clone, Debug)]
pub struct Ple {
    /// `[hidden -> ple_dim]`.
    pub gate: WeightSlot,
    /// `[ple_dim -> hidden]`.
    pub proj: WeightSlot,
    /// The per-layer input width (the registered `ple_dim`).
    pub dim: usize,
    /// Post-norm gamma (`[hidden]`).
    pub post_norm: Vec<f32>,
}

/// The dense block description (see [`BlockPlan`]).
///
/// Qwen3 fills `input_norm`/`pre_ffn_norm`, a [`Qkv::Fused`] projection and an
/// [`Mlp::Silu`]; EmbeddingGemma 2 adds the qk- and v-norms, both post-norms, an
/// [`Mlp::Gelu`] and the PLE sub-block; Clef keeps [`Mlp::None`] because its router
/// and expert mix run in the caller.
#[derive(Clone, Debug)]
pub struct DenseSpec {
    /// Activations are `[s, hidden]` rows.
    pub hidden: usize,
    /// Query heads.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// The attention softmax scale: `1/sqrt(head_dim)` for Qwen3, `1.0` for
    /// EmbeddingGemma 2 (whose qk-norms already set the score scale).
    pub attn_scale: f32,
    /// The mask, and with it the whole-sequence vs query-chunk schedule.
    pub attn_mask: AttnMask,
    /// RMSNorm epsilon of every norm in the block.
    pub eps: f32,
    /// Pre-attention norm gamma (`[hidden]`).
    pub input_norm: Vec<f32>,
    /// Per-head q norm gamma (`[head_dim]`).
    pub q_norm: Vec<f32>,
    /// Per-head k norm gamma (`[head_dim]`).
    pub k_norm: Vec<f32>,
    /// Value norm: `None` = not normalized (Qwen3, Clef), `Some([])` = the
    /// scale-free form (EmbeddingGemma 2), `Some(gamma)` = weighted.
    pub v_norm: Option<Vec<f32>>,
    pub qkv: Qkv,
    /// Output projection (`[heads*head_dim -> hidden]`).
    pub o: WeightSlot,
    /// Pre-MLP norm gamma (`[hidden]`): Qwen3's `post_attention_layernorm`,
    /// EmbeddingGemma 2's `pre_feedforward_layernorm`. Required with a dense MLP.
    pub pre_ffn_norm: Option<Vec<f32>>,
    pub mlp: Mlp,
    /// Normalize the attention output before the residual add (EmbeddingGemma 2's
    /// `post_attention_layernorm`); `None` adds the raw projection (Qwen3).
    pub post_attn_norm: Option<Vec<f32>>,
    /// Normalize the MLP output before the residual add (EmbeddingGemma 2's
    /// `post_feedforward_layernorm`); `None` adds the raw projection (Qwen3).
    pub post_ffn_norm: Option<Vec<f32>>,
    pub ple: Option<Ple>,
    /// `x * layer_scalar` at the end of the block; `1.0` for Qwen3 and Clef, and
    /// then skipped so the block stays bit-identical to the unscaled one.
    pub layer_scalar: f32,
}

/// The attention mask kind of a block.
///
/// The offsets of one call are [`AttnCall::q_start`]/[`AttnCall::kv_start`]; the
/// key range of every query chunk follows from the kind (see [`chunk_plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnMask {
    /// Causal: key `j` is visible to query `t` iff `j <= t`.
    Causal,
    /// Causal sliding window: `t - (w - 1) <= j <= t` (the `w - 1` form the app's
    /// `causal_chunk_plan` uses).
    CausalWindow(usize),
    /// Symmetric bidirectional band: `|t - j| <= w` (EmbeddingGemma 2's sliding
    /// layers).
    Window(usize),
    /// No mask (EmbeddingGemma 2's full layers).
    None,
}

/// One attention call handed to [`Backend::attention`].
///
/// `q` is `[n_q, heads*head_dim]` and `k`/`v` are `[n_kv, kv_heads*head_dim]`
/// row-major, already RoPE-rotated and (for the qk-/v-norm families) normalized.
#[derive(Debug)]
pub struct AttnCall<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    /// The mask kind of the whole block.
    pub mask: AttnMask,
    /// Absolute position of `q[0]`.
    pub q_start: usize,
    /// Absolute position of `k[0]`/`v[0]`.
    pub kv_start: usize,
    /// `true` when this call covers the whole sequence: `q` and `k` are the full
    /// axis and both offsets are 0, so a backend may use its dense mask variant
    /// (`MaskMode::Causal`/`Window`/`None` instead of the `*Block` forms).
    pub whole: bool,
}

/// The two device primitives a block replay needs.
pub trait Backend {
    /// `a [m, k] @ w[.., k]^T -> [m, n]`, `n` the weight slot's output width.
    fn matmul(&mut self, w: WeightSlot, a: &[f32], m: usize, k: usize) -> Result<Vec<f32>>;
    /// Masked grouped-query attention over one query chunk.
    fn attention(&mut self, call: AttnCall<'_>) -> Result<Vec<f32>>;
}

/// One block's per-run inputs.
#[derive(Clone, Copy, Debug)]
pub struct PlanInputs<'a> {
    /// The block input `[s, hidden]`.
    pub x: &'a [f32],
    /// The per-layer embedding input `[s, ple_dim]` (EmbeddingGemma 2); ignored by
    /// a block without a PLE sub-block.
    pub ple_i: Option<&'a [f32]>,
    /// Per-position RoPE rows `[s, head_dim/2]`.
    pub cos: &'a [f32],
    pub sin: &'a [f32],
    /// Query-chunk width: `0` (or `s <= chunk`) runs one whole-sequence attention
    /// call, otherwise query blocks of `chunk` rows with a ragged tail.
    pub chunk: usize,
}

/// What one replay produced.
#[derive(Clone, Debug)]
pub struct PlanOutput {
    /// The block output `[s, hidden]`.
    pub values: Vec<f32>,
    /// The f32 elements that crossed the replay's step boundaries: every value a
    /// norm, activation, matmul or attention call wrote, plus the input rows and
    /// each attention call's `q`/`k`/`v` slices. In-place transforms (RoPE, the
    /// residual adds, the layer scalar) allocate nothing and add nothing.
    pub moved: u64,
}

/// One attention call's row ranges `(q0, q1, k0, k1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnChunk {
    pub q0: usize,
    pub q1: usize,
    pub k0: usize,
    pub k1: usize,
}

/// The block's query-chunk schedule over `s` rows.
///
/// `chunk == 0` or `s <= chunk` is one whole-sequence call. Otherwise queries are
/// walked in `chunk`-row blocks with a ragged tail and each block only sees the
/// keys it can reach:
///
/// * [`AttnMask::Causal`]: `[0, q1)`;
/// * [`AttnMask::CausalWindow`]`(w)`: `[q0 - (w - 1), q1)`, the band the chunk's
///   first query can still reach (the app's `causal_chunk_plan` convention);
/// * [`AttnMask::Window`]`(w)`: `[q0 - w, q1 + w)` clamped to `s`;
/// * [`AttnMask::None`]: the whole key axis.
pub fn chunk_plan(s: usize, chunk: usize, mask: AttnMask) -> Vec<AttnChunk> {
    let whole = AttnChunk {
        q0: 0,
        q1: s,
        k0: 0,
        k1: s,
    };
    if chunk == 0 || s <= chunk {
        return vec![whole];
    }
    let chunk = chunk.max(1);
    let mut out = Vec::with_capacity(s.div_ceil(chunk));
    let mut q0 = 0;
    while q0 < s {
        let q1 = (q0 + chunk).min(s);
        let (k0, k1) = match mask {
            AttnMask::Causal => (0, q1),
            AttnMask::CausalWindow(w) => (q0.saturating_sub(w.saturating_sub(1)), q1),
            AttnMask::Window(w) => (q0.saturating_sub(w), (q1 + w).min(s)),
            AttnMask::None => (0, s),
        };
        out.push(AttnChunk { q0, q1, k0, k1 });
        q0 = q1;
    }
    out
}

/// A registered block: the spec plus its validated geometry.
#[derive(Clone, Debug)]
pub struct BlockPlan {
    spec: DenseSpec,
}

impl BlockPlan {
    /// Validate a block description.
    ///
    /// The weight slots are opaque here, so only the spec's own geometry is
    /// checked (norm widths, the head split, a dense MLP's pre-norm); a backend
    /// that owns the weight table validates the projections it dereferences.
    pub fn new(spec: DenseSpec) -> Result<Self> {
        let bad = |what: &str| Error::shape("plan").with_detail(what);

        if spec.hidden == 0 || spec.heads == 0 || spec.kv_heads == 0 || spec.head_dim == 0 {
            return Err(bad("hidden, heads, kv_heads and head_dim must be non-zero"));
        }
        if !spec.head_dim.is_multiple_of(2) {
            return Err(bad("the head dim must be even (rotate-half RoPE)"));
        }
        if !spec.heads.is_multiple_of(spec.kv_heads) {
            return Err(bad(
                "the query head count must be a multiple of the KV head count",
            ));
        }
        if !spec.attn_scale.is_finite() || !spec.layer_scalar.is_finite() {
            return Err(bad(
                "the attention scale and the layer scalar must be finite",
            ));
        }
        if spec.input_norm.len() != spec.hidden {
            return Err(bad("input_norm must be [hidden]"));
        }
        if spec.q_norm.len() != spec.head_dim {
            return Err(bad("q_norm must be [head_dim]"));
        }
        if spec.k_norm.len() != spec.head_dim {
            return Err(bad("k_norm must be [head_dim]"));
        }
        if let Some(w) = &spec.v_norm
            && !w.is_empty()
            && w.len() != spec.head_dim
        {
            return Err(bad(
                "v_norm must be [head_dim] (or empty for the plain form)",
            ));
        }
        for (what, norm) in [
            ("post_attn_norm", &spec.post_attn_norm),
            ("pre_ffn_norm", &spec.pre_ffn_norm),
            ("post_ffn_norm", &spec.post_ffn_norm),
        ] {
            if let Some(gamma) = norm
                && gamma.len() != spec.hidden
            {
                return Err(Error::shape("plan").with_detail(format!("{what} must be [hidden]")));
            }
        }
        if matches!(spec.mlp, Mlp::Silu { .. } | Mlp::Gelu { .. }) && spec.pre_ffn_norm.is_none() {
            return Err(bad("a dense MLP needs a pre-MLP norm"));
        }
        if let Some(ple) = &spec.ple
            && (ple.dim == 0 || ple.post_norm.len() != spec.hidden)
        {
            return Err(bad(
                "the PLE width must be non-zero and its post-norm [hidden]",
            ));
        }
        Ok(Self { spec })
    }

    pub fn spec(&self) -> &DenseSpec {
        &self.spec
    }

    /// Replay the block over `inp`, returning the `[s, hidden]` output rows.
    ///
    /// The op order is the model's: pre-norm, q|k|v, qk-(v-)norm, RoPE, attention,
    /// o, residual, [pre-norm, MLP, residual], [PLE, residual], layer scalar.
    pub fn run<B: Backend + ?Sized>(
        &self,
        backend: &mut B,
        inp: PlanInputs<'_>,
    ) -> Result<PlanOutput> {
        let spec = &self.spec;
        let (hidden, eps) = (spec.hidden, spec.eps);
        let (h, kv, dh) = (spec.heads, spec.kv_heads, spec.head_dim);
        let qw = h * dh;
        let half = dh / 2;

        if !inp.x.len().is_multiple_of(hidden) {
            return Err(Error::shape("plan").with_detail("x must be [s, hidden] rows"));
        }
        let s = inp.x.len() / hidden;
        if inp.cos.len() != s * half || inp.sin.len() != s * half {
            return Err(Error::shape("plan").with_detail("cos/sin must be [s, head_dim/2] rows"));
        }
        if s == 0 {
            return Ok(PlanOutput {
                values: Vec::new(),
                moved: 0,
            });
        }

        let mut moved = inp.x.len() as u64;
        let mut act = inp.x.to_vec();

        // 1. Attention sub-block: pre-norm -> q|k|v -> qk-(v-)norm -> RoPE ->
        //    attention -> o -> [post-norm] -> residual.
        let normed = rms(&act, &spec.input_norm, hidden, eps, &mut moved);
        let (q, k, v) = self.project_qkv(backend, &normed, s, &mut moved)?;
        drop(normed);
        let mut q = rms(&q, &spec.q_norm, dh, eps, &mut moved);
        let mut k = rms(&k, &spec.k_norm, dh, eps, &mut moved);
        let v = match &spec.v_norm {
            Some(gamma) => rms(&v, gamma, dh, eps, &mut moved),
            None => v,
        };
        rope_values(&mut q, inp.cos, inp.sin, s, h, dh);
        rope_values(&mut k, inp.cos, inp.sin, s, kv, dh);
        let attn = self.attention(backend, &q, &k, &v, s, inp.chunk, &mut moved)?;
        drop((q, k, v));
        let o = self.mm(backend, spec.o, &attn, s, qw, &mut moved)?;
        drop(attn);
        add_residual(
            &mut act,
            o,
            spec.post_attn_norm.as_deref(),
            hidden,
            eps,
            &mut moved,
        )?;

        // 2. Dense MLP sub-block (Clef stops here and runs its own expert mix).
        if !matches!(spec.mlp, Mlp::None) {
            let out = self.mlp_out(backend, &spec.mlp, &act, s, &mut moved)?;
            add_residual(
                &mut act,
                out,
                spec.post_ffn_norm.as_deref(),
                hidden,
                eps,
                &mut moved,
            )?;
        }

        // 3. PLE sub-block: gate -> gelu(gate)*ple_i -> projection -> norm ->
        //    residual.
        if let Some(ple) = &spec.ple {
            let ple_i = inp.ple_i.ok_or_else(|| {
                Error::shape("plan").with_detail("the block has a PLE sub-block but no ple_i input")
            })?;
            if ple_i.len() != s * ple.dim {
                return Err(Error::shape("plan").with_detail("ple_i must be [s, ple.dim] rows"));
            }
            let ple_dim = ple.dim;
            moved += ple_i.len() as u64;

            let g = self.mm(backend, ple.gate, &act, s, hidden, &mut moved)?;
            if g.len() != ple_i.len() {
                return Err(
                    Error::shape("plan").with_detail("the PLE gate must produce [s, ple_dim]")
                );
            }
            let gated = gelu_mul_values(&g, ple_i);
            moved += gated.len() as u64;
            drop(g);
            let p = self.mm(backend, ple.proj, &gated, s, ple_dim, &mut moved)?;
            drop(gated);
            if p.len() != s * hidden {
                return Err(
                    Error::shape("plan").with_detail("the PLE projection must produce [s, hidden]")
                );
            }
            let p = rms(&p, &ple.post_norm, hidden, eps, &mut moved);
            for (a, &v) in act.iter_mut().zip(&p) {
                *a += v;
            }
        }

        if spec.layer_scalar != 1.0 {
            for a in act.iter_mut() {
                *a *= spec.layer_scalar;
            }
        }

        Ok(PlanOutput { values: act, moved })
    }

    /// One matmul through the backend (`moved` counts its output).
    fn mm<B: Backend + ?Sized>(
        &self,
        backend: &mut B,
        w: WeightSlot,
        a: &[f32],
        m: usize,
        k: usize,
        moved: &mut u64,
    ) -> Result<Vec<f32>> {
        let out = backend.matmul(w, a, m, k)?;
        *moved += out.len() as u64;
        Ok(out)
    }

    /// The attention input projections, split into `[s, heads*head_dim]` q and
    /// `[s, kv_heads*head_dim]` k/v rows.
    fn project_qkv<B: Backend + ?Sized>(
        &self,
        backend: &mut B,
        normed: &[f32],
        s: usize,
        moved: &mut u64,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let spec = &self.spec;
        let hidden = spec.hidden;
        let (qw, kw) = (spec.heads * spec.head_dim, spec.kv_heads * spec.head_dim);
        match spec.qkv {
            Qkv::Fused(w) => {
                let fused = self.mm(backend, w, normed, s, hidden, moved)?;
                if fused.len() != s * (qw + 2 * kw) {
                    return Err(Error::shape("plan")
                        .with_detail("the fused q|k|v projection must produce [s, q | k | v]"));
                }
                let roww = qw + 2 * kw;
                let mut q = Vec::with_capacity(s * qw);
                let mut k = Vec::with_capacity(s * kw);
                let mut v = Vec::with_capacity(s * kw);
                for row in 0..s {
                    let base = row * roww;
                    q.extend_from_slice(&fused[base..base + qw]);
                    k.extend_from_slice(&fused[base + qw..base + qw + kw]);
                    v.extend_from_slice(&fused[base + qw + kw..base + roww]);
                }
                *moved += (q.len() + k.len() + v.len()) as u64;
                Ok((q, k, v))
            }
            Qkv::Separate { q, k, v } => {
                let qv = self.mm(backend, q, normed, s, hidden, moved)?;
                let kvv = self.mm(backend, k, normed, s, hidden, moved)?;
                let vv = self.mm(backend, v, normed, s, hidden, moved)?;
                if qv.len() != s * qw || kvv.len() != s * kw || vv.len() != s * kw {
                    return Err(Error::shape("plan").with_detail(
                        "the separate q|k|v projections must produce [s, heads*head_dim] / \
                         [s, kv_heads*head_dim]",
                    ));
                }
                Ok((qv, kvv, vv))
            }
        }
    }

    /// The attention schedule: each chunk goes to the backend with its absolute
    /// offsets and the block's mask kind.
    #[allow(clippy::too_many_arguments)]
    fn attention<B: Backend + ?Sized>(
        &self,
        backend: &mut B,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        s: usize,
        chunk: usize,
        moved: &mut u64,
    ) -> Result<Vec<f32>> {
        let spec = &self.spec;
        let (h, kv, dh) = (spec.heads, spec.kv_heads, spec.head_dim);
        let (qw, kw) = (h * dh, kv * dh);
        let chunks = chunk_plan(s, chunk, spec.attn_mask);
        let whole = chunks.len() == 1;
        let mut flat = Vec::with_capacity(s * qw);
        for c in chunks {
            let qc = &q[c.q0 * qw..c.q1 * qw];
            let kc = &k[c.k0 * kw..c.k1 * kw];
            let vc = &v[c.k0 * kw..c.k1 * kw];
            *moved += (qc.len() + kc.len() + vc.len()) as u64;
            let out = backend.attention(AttnCall {
                q: qc,
                k: kc,
                v: vc,
                heads: h,
                kv_heads: kv,
                head_dim: dh,
                scale: spec.attn_scale,
                mask: spec.attn_mask,
                q_start: c.q0,
                kv_start: c.k0,
                whole,
            })?;
            if out.len() != (c.q1 - c.q0) * qw {
                return Err(Error::shape("plan")
                    .with_detail("an attention call must return [n_q, heads*head_dim]"));
            }
            *moved += out.len() as u64;
            flat.extend_from_slice(&out);
        }
        Ok(flat)
    }

    /// The dense MLP: pre-norm, gate/up (fused or separate), the gated product,
    /// down.
    fn mlp_out<B: Backend + ?Sized>(
        &self,
        backend: &mut B,
        mlp: &Mlp,
        act: &[f32],
        s: usize,
        moved: &mut u64,
    ) -> Result<Vec<f32>> {
        let spec = &self.spec;
        let hidden = spec.hidden;
        let pre = spec
            .pre_ffn_norm
            .as_deref()
            .ok_or_else(|| Error::shape("plan").with_detail("a dense MLP needs a pre-MLP norm"))?;
        let normed = rms(act, pre, hidden, spec.eps, moved);
        let out = match *mlp {
            Mlp::Silu { gate_up, down } => {
                let gu = self.mm(backend, gate_up, &normed, s, hidden, moved)?;
                if !gu.len().is_multiple_of(2 * s) {
                    return Err(Error::shape("plan")
                        .with_detail("the fused gate|up projection must produce [s, 2*inter]"));
                }
                let inter = gu.len() / (2 * s);
                let mut gate = Vec::with_capacity(s * inter);
                let mut up = Vec::with_capacity(s * inter);
                for row in 0..s {
                    let base = row * 2 * inter;
                    gate.extend_from_slice(&gu[base..base + inter]);
                    up.extend_from_slice(&gu[base + inter..base + 2 * inter]);
                }
                drop(gu);
                let actv = silu_mul_values(&gate, &up);
                *moved += actv.len() as u64;
                drop((gate, up));
                self.mm(backend, down, &actv, s, inter, moved)?
            }
            Mlp::Gelu { gate, up, down } => {
                let g = self.mm(backend, gate, &normed, s, hidden, moved)?;
                let u = self.mm(backend, up, &normed, s, hidden, moved)?;
                if g.len() != u.len() || !g.len().is_multiple_of(s) {
                    return Err(Error::shape("plan")
                        .with_detail("the gate/up projections must both produce [s, inter]"));
                }
                let inter = g.len() / s;
                let actv = gelu_mul_values(&g, &u);
                *moved += actv.len() as u64;
                drop((g, u));
                self.mm(backend, down, &actv, s, inter, moved)?
            }
            Mlp::None => unreachable!("an `Mlp::None` block never reaches the dense MLP"),
        };
        Ok(out)
    }
}

/// Weighted RMSNorm through [`rms_norm_values`] (`moved` counts its output).
fn rms(x: &[f32], weight: &[f32], d: usize, eps: f32, moved: &mut u64) -> Vec<f32> {
    let out = rms_norm_values(x, weight, d, eps);
    *moved += out.len() as u64;
    out
}

/// Add a sub-block's output to `act`, through the post-norm when the family has
/// one (EmbeddingGemma 2 normalizes the projection before the residual).
fn add_residual(
    act: &mut [f32],
    out: Vec<f32>,
    post: Option<&[f32]>,
    hidden: usize,
    eps: f32,
    moved: &mut u64,
) -> Result<()> {
    if out.len() != act.len() {
        return Err(Error::shape("plan").with_detail("a sub-block output must be [s, hidden]"));
    }
    let out = match post {
        Some(gamma) => rms(&out, gamma, hidden, eps, moved),
        None => out,
    };
    for (a, &v) in act.iter_mut().zip(&out) {
        *a += v;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One recorded backend call.
    #[derive(Debug, PartialEq)]
    enum Step {
        Matmul {
            slot: u64,
            m: usize,
            k: usize,
        },
        Attn {
            n_q: usize,
            n_kv: usize,
            q_start: usize,
            kv_start: usize,
            mask: AttnMask,
            whole: bool,
        },
    }

    /// A deterministic backend that records the op order and returns values whose
    /// shape depends on the slot's declared output width.
    struct Mock {
        widths: Vec<(u64, usize)>,
        steps: Vec<Step>,
        /// The attention output width (`heads*head_dim`).
        qw: usize,
    }

    impl Mock {
        fn new(widths: Vec<(u64, usize)>, qw: usize) -> Self {
            Self {
                widths,
                steps: Vec::new(),
                qw,
            }
        }

        fn width(&self, slot: u64) -> usize {
            self.widths
                .iter()
                .find(|(s, _)| *s == slot)
                .unwrap_or_else(|| panic!("mock: no width for slot {slot}"))
                .1
        }
    }

    impl Backend for Mock {
        fn matmul(&mut self, w: WeightSlot, a: &[f32], m: usize, k: usize) -> Result<Vec<f32>> {
            assert_eq!(a.len(), m * k, "mock matmul activation shape");
            let n = self.width(w.0);
            self.steps.push(Step::Matmul { slot: w.0, m, k });
            // A value that depends on the slot and the row, not on `m`, so a
            // chunked and a dense block see the same per-row inputs.
            Ok((0..m * n)
                .map(|i| (i % n) as f32 * 0.25 + w.0 as f32)
                .collect())
        }

        fn attention(&mut self, call: AttnCall<'_>) -> Result<Vec<f32>> {
            let (dh, h) = (call.head_dim, call.heads);
            let n_q = call.q.len() / (h * dh);
            let n_kv = call.k.len() / (call.kv_heads * dh);
            assert_eq!(call.v.len(), call.k.len(), "mock attention k/v shape");
            self.steps.push(Step::Attn {
                n_q,
                n_kv,
                q_start: call.q_start,
                kv_start: call.kv_start,
                mask: call.mask,
                whole: call.whole,
            });
            Ok((0..n_q * self.qw)
                .map(|i| (i % self.qw) as f32 * 0.5)
                .collect())
        }
    }

    /// A small qwen3-shaped block spec: fused q|k|v, SiLU MLP, no PLE.
    fn qwen_spec(chunk_mask: AttnMask) -> DenseSpec {
        DenseSpec {
            hidden: 8,
            heads: 2,
            kv_heads: 1,
            head_dim: 4,
            attn_scale: 0.5,
            attn_mask: chunk_mask,
            eps: 1e-6,
            input_norm: vec![1.0; 8],
            q_norm: vec![1.0; 4],
            k_norm: vec![1.0; 4],
            v_norm: None,
            qkv: Qkv::Fused(WeightSlot(1)),
            o: WeightSlot(2),
            pre_ffn_norm: Some(vec![1.0; 8]),
            mlp: Mlp::Silu {
                gate_up: WeightSlot(3),
                down: WeightSlot(4),
            },
            post_attn_norm: None,
            post_ffn_norm: None,
            ple: None,
            layer_scalar: 1.0,
        }
    }

    /// The qwen3 slot widths: q|k|v = 2*4 + 2*1*4 = 16, o = 8, gate|up = 2*12,
    /// down = 8.
    fn qwen_mock() -> Mock {
        Mock::new(vec![(1, 16), (2, 8), (3, 24), (4, 8)], 8)
    }

    /// A small EmbeddingGemma 2-shaped spec: separate q/k/v, qk/v norms, a GELU
    /// MLP, both post-norms, the PLE residual and a layer scalar.
    fn gemma_spec() -> DenseSpec {
        DenseSpec {
            hidden: 8,
            heads: 2,
            kv_heads: 1,
            head_dim: 4,
            attn_scale: 1.0,
            attn_mask: AttnMask::Window(2),
            eps: 1e-6,
            input_norm: vec![1.0; 8],
            q_norm: vec![1.0; 4],
            k_norm: vec![1.0; 4],
            v_norm: Some(Vec::new()),
            qkv: Qkv::Separate {
                q: WeightSlot(1),
                k: WeightSlot(2),
                v: WeightSlot(3),
            },
            o: WeightSlot(4),
            pre_ffn_norm: Some(vec![1.0; 8]),
            mlp: Mlp::Gelu {
                gate: WeightSlot(5),
                up: WeightSlot(6),
                down: WeightSlot(7),
            },
            post_attn_norm: Some(vec![1.0; 8]),
            post_ffn_norm: Some(vec![1.0; 8]),
            ple: Some(Ple {
                gate: WeightSlot(8),
                proj: WeightSlot(9),
                dim: 4,
                post_norm: vec![1.0; 8],
            }),
            layer_scalar: 1.5,
        }
    }

    fn gemma_mock() -> Mock {
        Mock::new(
            vec![
                (1, 8),  // q  [hidden -> heads*head_dim]
                (2, 4),  // k  [hidden -> kv_heads*head_dim]
                (3, 4),  // v
                (4, 8),  // o
                (5, 12), // gate
                (6, 12), // up
                (7, 8),  // down
                (8, 4),  // ple gate
                (9, 8),  // ple projection
            ],
            8,
        )
    }

    fn inputs<'a>(x: &'a [f32], cos: &'a [f32], sin: &'a [f32], chunk: usize) -> PlanInputs<'a> {
        PlanInputs {
            x,
            ple_i: None,
            cos,
            sin,
            chunk,
        }
    }

    #[test]
    fn the_causal_schedule_matches_the_app_chunk_plan() {
        // Whole run below the chunk width (and `chunk == 0` = dense).
        assert_eq!(
            chunk_plan(64, 1024, AttnMask::Causal),
            vec![AttnChunk {
                q0: 0,
                q1: 64,
                k0: 0,
                k1: 64
            }]
        );
        assert_eq!(chunk_plan(64, 0, AttnMask::Causal).len(), 1);
        // Pure causal: keys `[0, q1)`, ragged tail.
        assert_eq!(
            chunk_plan(2500, 1000, AttnMask::Causal),
            vec![
                AttnChunk {
                    q0: 0,
                    q1: 1000,
                    k0: 0,
                    k1: 1000
                },
                AttnChunk {
                    q0: 1000,
                    q1: 2000,
                    k0: 0,
                    k1: 2000
                },
                AttnChunk {
                    q0: 2000,
                    q1: 2500,
                    k0: 0,
                    k1: 2500
                },
            ]
        );
        // The same shape the app's `causal_chunk_plan` produces for a 1025-token
        // prompt at the default chunk width.
        assert_eq!(
            chunk_plan(1025, 1024, AttnMask::Causal),
            vec![
                AttnChunk {
                    q0: 0,
                    q1: 1024,
                    k0: 0,
                    k1: 1024
                },
                AttnChunk {
                    q0: 1024,
                    q1: 1025,
                    k0: 0,
                    k1: 1025
                },
            ]
        );
        // A causal sliding layer opens the band `w - 1` below the chunk's first
        // query (`causal_chunk_plan`'s convention) and never asks for a later key.
        let w = 4;
        for c in chunk_plan(50, 8, AttnMask::CausalWindow(w)) {
            assert_eq!(c.k1, c.q1);
            assert_eq!(c.k0, c.q0.saturating_sub(w - 1));
            assert!(c.k1 - c.k0 < 8 + w);
        }
    }

    #[test]
    fn the_band_schedule_matches_the_text_attention_schedule() {
        // One whole-sequence call at or below the chunk width.
        assert_eq!(
            chunk_plan(13, 512, AttnMask::Window(512)),
            vec![AttnChunk {
                q0: 0,
                q1: 13,
                k0: 0,
                k1: 13
            }]
        );
        // 545 rows at chunk 512: a ragged tail, the band reaching both ways and
        // clamped to the sequence.
        assert_eq!(
            chunk_plan(545, 512, AttnMask::Window(512)),
            vec![
                AttnChunk {
                    q0: 0,
                    q1: 512,
                    k0: 0,
                    k1: 545
                },
                AttnChunk {
                    q0: 512,
                    q1: 545,
                    k0: 0,
                    k1: 545
                },
            ]
        );
        assert_eq!(
            chunk_plan(1500, 512, AttnMask::Window(512)),
            vec![
                AttnChunk {
                    q0: 0,
                    q1: 512,
                    k0: 0,
                    k1: 1024
                },
                AttnChunk {
                    q0: 512,
                    q1: 1024,
                    k0: 0,
                    k1: 1500
                },
                AttnChunk {
                    q0: 1024,
                    q1: 1500,
                    k0: 512,
                    k1: 1500
                },
            ]
        );
        // A full layer chunks the queries but never the keys.
        assert_eq!(
            chunk_plan(1500, 512, AttnMask::None),
            vec![
                AttnChunk {
                    q0: 0,
                    q1: 512,
                    k0: 0,
                    k1: 1500
                },
                AttnChunk {
                    q0: 512,
                    q1: 1024,
                    k0: 0,
                    k1: 1500
                },
                AttnChunk {
                    q0: 1024,
                    q1: 1500,
                    k0: 0,
                    k1: 1500
                },
            ]
        );
        // Every query is covered exactly once, in order.
        for s in [1usize, 7, 512, 513, 3001] {
            for chunk in [0usize, 1, 3, 64, 512, 4096] {
                let plan = chunk_plan(s, chunk, AttnMask::Window(512));
                assert_eq!(plan.first().map(|c| c.q0), Some(0));
                assert_eq!(plan.last().map(|c| c.q1), Some(s));
                let mut next = 0;
                for c in &plan {
                    assert_eq!(c.q0, next, "s={s} chunk={chunk}");
                    assert!(c.q1 > c.q0);
                    next = c.q1;
                }
            }
        }
    }

    #[test]
    fn a_qwen_block_replays_the_decoder_op_order() {
        let spec = qwen_spec(AttnMask::Causal);
        let plan = BlockPlan::new(spec).expect("the qwen3 spec is valid");
        let mut mock = qwen_mock();
        let s = 3;
        let x = vec![0.1f32; s * 8];
        let (cos, sin) = (vec![1.0f32; s * 2], vec![0.0f32; s * 2]);
        let out = plan
            .run(&mut mock, inputs(&x, &cos, &sin, 1024))
            .expect("the block runs");
        assert_eq!(out.values.len(), s * 8);
        assert_eq!(
            mock.steps,
            vec![
                Step::Matmul {
                    slot: 1,
                    m: s,
                    k: 8
                }, // q|k|v
                Step::Attn {
                    n_q: s,
                    n_kv: s,
                    q_start: 0,
                    kv_start: 0,
                    mask: AttnMask::Causal,
                    whole: true,
                },
                Step::Matmul {
                    slot: 2,
                    m: s,
                    k: 8
                }, // o
                Step::Matmul {
                    slot: 3,
                    m: s,
                    k: 8
                }, // gate|up
                Step::Matmul {
                    slot: 4,
                    m: s,
                    k: 12
                }, // down
            ]
        );
        assert!(out.moved > 0, "the replay accounts for its crossings");
    }

    /// `moved` is the documented accounting: every value a norm, activation,
    /// matmul or attention call wrote, plus the input rows and each attention
    /// call's q/k/v slices (in-place transforms add nothing).
    #[test]
    fn the_replay_accounts_for_every_value_it_produces() {
        let plan = BlockPlan::new(qwen_spec(AttnMask::Causal)).expect("valid spec");
        let mut mock = qwen_mock();
        let s = 2; // hidden 8, q 8, k/v 4, inter 12
        let x = vec![0.1f32; s * 8];
        let (cos, sin) = (vec![1.0f32; s * 2], vec![0.0f32; s * 2]);
        let out = plan
            .run(&mut mock, inputs(&x, &cos, &sin, 1024))
            .expect("the block runs");
        let want = (s * 8)              // input rows
            + (s * 8)                   // input norm
            + (s * 16)                  // q|k|v (8 + 4 + 4 per row)
            + (s * 16)                  // the row split
            + (s * 8)                   // q norm
            + (s * 4)                   // k norm
            + (s * 8 + s * 4 + s * 4 + s * 8) // attention q/k/v + output
            + (s * 8)                   // o
            + (s * 8)                   // pre-MLP norm
            + (s * 24)                  // gate|up
            + (s * 12)                  // silu*up
            + (s * 8); // down
        assert_eq!(out.moved, want as u64);
    }

    #[test]
    fn a_qwen_block_chunks_the_queries_and_prefixes_the_keys() {
        let plan = BlockPlan::new(qwen_spec(AttnMask::Causal)).expect("valid spec");
        let mut mock = qwen_mock();
        let s = 5;
        let x = vec![0.1f32; s * 8];
        let (cos, sin) = (vec![1.0f32; s * 2], vec![0.0f32; s * 2]);
        let _ = plan
            .run(&mut mock, inputs(&x, &cos, &sin, 2))
            .expect("the block runs");
        // Query chunks [0,2), [2,4), [4,5) against their causal prefixes.
        let attn: Vec<_> = mock
            .steps
            .iter()
            .filter_map(|s| match s {
                Step::Attn {
                    n_q,
                    n_kv,
                    q_start,
                    kv_start,
                    whole,
                    ..
                } => Some((*n_q, *n_kv, *q_start, *kv_start, *whole)),
                _ => None,
            })
            .collect();
        assert_eq!(
            attn,
            vec![
                (2, 2, 0, 0, false),
                (2, 4, 2, 0, false),
                (1, 5, 4, 0, false)
            ]
        );
    }

    #[test]
    fn a_gemma_block_replays_its_norms_post_norms_and_ple() {
        let plan = BlockPlan::new(gemma_spec()).expect("the gemma spec is valid");
        let mut mock = gemma_mock();
        let s = 2;
        let x = vec![0.25f32; s * 8];
        let ple = vec![0.5f32; s * 4];
        let (cos, sin) = (vec![1.0f32; s * 2], vec![0.0f32; s * 2]);
        let out = plan
            .run(
                &mut mock,
                PlanInputs {
                    x: &x,
                    ple_i: Some(&ple),
                    cos: &cos,
                    sin: &sin,
                    chunk: 512,
                },
            )
            .expect("the block runs");
        assert_eq!(out.values.len(), s * 8);
        let slots: Vec<Option<u64>> = mock
            .steps
            .iter()
            .map(|s| match s {
                Step::Matmul { slot, .. } => Some(*slot),
                Step::Attn { .. } => None,
            })
            .collect();
        // q, k, v, attention, o, gate, up, down, PLE gate, PLE projection.
        assert_eq!(
            slots,
            vec![
                Some(1),
                Some(2),
                Some(3),
                None,
                Some(4),
                Some(5),
                Some(6),
                Some(7),
                Some(8),
                Some(9)
            ]
        );
        assert_eq!(
            mock.steps[3],
            Step::Attn {
                n_q: s,
                n_kv: s,
                q_start: 0,
                kv_start: 0,
                mask: AttnMask::Window(2),
                whole: true,
            }
        );
    }

    #[test]
    fn a_mlp_none_block_stops_after_the_attention_residual() {
        let mut spec = qwen_spec(AttnMask::Causal);
        spec.mlp = Mlp::None;
        spec.pre_ffn_norm = None;
        spec.layer_scalar = 1.0;
        let plan = BlockPlan::new(spec).expect("an attention-only block is valid");
        let mut mock = qwen_mock();
        let s = 2;
        let x = vec![0.1f32; s * 8];
        let (cos, sin) = (vec![1.0f32; s * 2], vec![0.0f32; s * 2]);
        let out = plan
            .run(&mut mock, inputs(&x, &cos, &sin, 1024))
            .expect("the block runs");
        assert_eq!(out.values.len(), s * 8);
        let slots: Vec<u64> = mock
            .steps
            .iter()
            .filter_map(|s| match s {
                Step::Matmul { slot, .. } => Some(*slot),
                _ => None,
            })
            .collect();
        // q|k|v, o — and no MLP after it (the caller runs its own mix).
        assert_eq!(slots, vec![1, 2]);
    }

    #[test]
    fn the_layer_scalar_scales_the_block_output() {
        let mut unit = gemma_spec();
        unit.layer_scalar = 1.0;
        let plan_unit = BlockPlan::new(unit.clone()).expect("valid");
        unit.layer_scalar = 2.0;
        let plan_scaled = BlockPlan::new(unit).expect("valid");
        let s = 2;
        let x = vec![0.25f32; s * 8];
        let ple = vec![0.5f32; s * 4];
        let (cos, sin) = (vec![1.0f32; s * 2], vec![0.0f32; s * 2]);
        let inp = PlanInputs {
            x: &x,
            ple_i: Some(&ple),
            cos: &cos,
            sin: &sin,
            chunk: 512,
        };
        let a = plan_unit
            .run(&mut gemma_mock(), inp)
            .expect("unit block runs");
        let b = plan_scaled
            .run(&mut gemma_mock(), inp)
            .expect("scaled block runs");
        for (a, b) in a.values.iter().zip(&b.values) {
            assert!((b - 2.0 * a).abs() <= 1e-5 * b.abs().max(1.0));
        }
    }

    #[test]
    fn a_padded_norm_or_an_odd_head_dim_is_refused() {
        let mut spec = qwen_spec(AttnMask::Causal);
        spec.input_norm.pop();
        let err = BlockPlan::new(spec).expect_err("a short input norm is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);

        let mut spec = qwen_spec(AttnMask::Causal);
        spec.head_dim = 5;
        spec.q_norm = vec![1.0; 5];
        spec.k_norm = vec![1.0; 5];
        let err = BlockPlan::new(spec).expect_err("an odd head dim is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);

        let mut spec = qwen_spec(AttnMask::Causal);
        spec.kv_heads = 3;
        let err = BlockPlan::new(spec).expect_err("an uneven head split is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);

        let mut spec = qwen_spec(AttnMask::Causal);
        spec.pre_ffn_norm = None;
        let err = BlockPlan::new(spec).expect_err("a dense MLP without its pre-norm is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);
    }

    #[test]
    fn a_mismatched_run_input_is_refused() {
        let plan = BlockPlan::new(qwen_spec(AttnMask::Causal)).expect("valid spec");
        let mut mock = qwen_mock();
        let x = vec![0.1f32; 3 * 8];
        // RoPE rows must cover every position.
        let err = plan
            .run(&mut mock, inputs(&x, &[1.0; 4], &[0.0; 4], 1024))
            .expect_err("a short cos table is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);
        assert!(err.to_string().contains("cos/sin"), "{err}");

        // A PLE block needs its per-layer input.
        let plan = BlockPlan::new(gemma_spec()).expect("valid spec");
        let err = plan
            .run(&mut gemma_mock(), inputs(&x, &[1.0; 6], &[0.0; 6], 512))
            .expect_err("a missing ple_i is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);
    }
}
