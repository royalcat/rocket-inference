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

use super::exec::{
    axial_rope_values, gelu_mul_values, rms_norm_values, rope_values, silu_mul_values,
};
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
    /// Query only: a KV-shared layer (Gemma 4 E4B) computes q here and reads the
    /// source layer's K/V through [`PlanInputs::prefix`]. The prefix must cover
    /// the query positions as well, so `pos0` may be smaller than its row count.
    QueryOnly(WeightSlot),
}

/// The dense feed-forward half of the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mlp {
    /// One fused `[gate | up]` weight per row (Qwen3), SiLU-gated.
    Silu {
        gate_up: WeightSlot,
        down: WeightSlot,
    },
    /// Separate gate/up weights (EmbeddingGemma 2 text), GELU(tanh)-gated.
    Gelu {
        gate: WeightSlot,
        up: WeightSlot,
        down: WeightSlot,
    },
    /// One fused `[gate | up]` weight per row (EmbeddingGemma 2's vision
    /// tower packs `gate_proj`/`up_proj` with `pack2`), GELU(tanh)-gated: one
    /// matmul, a split along N, `gelu(gate) * up`, then the down projection.
    GeluFused {
        gate_up: WeightSlot,
        down: WeightSlot,
    },
    /// No dense MLP: the block ends at the attention residual, and the caller runs
    /// its own mix (Clef's router and experts). `pre_ffn_norm` is then unused.
    None,
}

/// How the block rotates q and k.
///
/// The two families the plan serves read their tables differently: the decoders
/// use rotate-half RoPE with one `[rows, head_dim/2]` cos/sin pair per position,
/// while EmbeddingGemma 2's vision tower uses the **axial 2-D** form (the head
/// is an `[x | y]` split, each half rotated in quarter pairs against per-patch
/// `[rows, head_dim/4]` tables).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RopeSpec {
    /// Rotate-half over the head's two halves with each record's
    /// `[rows, head_dim/2]` cos/sin rows (Qwen3, EmbeddingGemma 2 text, Clef).
    #[default]
    Slice,
    /// Axial 2-D rotation ([`super::host::axial_rope_row`]): requires
    /// [`PlanInputs::axial`] and a `head_dim` that is a multiple of 4.
    Axial,
}

/// An optional gated residual adapter sub-block.
///
/// A generic extra residual the caller can attach to a block: a gate matmul into a
/// narrow width, an activation-times-input product, a projection back to `hidden`
/// and a post-norm, added to the block output:
///
/// `act += rms_norm(proj(gelu(act · gate) * input), post_norm)`.
///
/// It was introduced for Gemma's per-layer embedding (PLE) residual, which is one
/// instance of it; the plan itself only knows the gate/projection pair and the
/// input the caller passes per run ([`PlanInputs::adapter_input`]).
#[derive(Clone, Debug)]
pub struct Adapter {
    /// `[hidden -> dim]`.
    pub gate: WeightSlot,
    /// `[dim -> hidden]`.
    pub proj: WeightSlot,
    /// The adapter's width (GELU for the Gemma PLE; the registered `ple_dim`).
    pub dim: usize,
    /// Post-norm gamma (`[hidden]`).
    pub post_norm: Vec<f32>,
}

/// The dense block description (see [`BlockPlan`]).
///
/// Qwen3 fills `input_norm`/`pre_ffn_norm`, a [`Qkv::Fused`] projection and an
/// [`Mlp::Silu`]; EmbeddingGemma 2 adds the qk- and v-norms, both post-norms, an
/// [`Mlp::Gelu`] and the gated residual adapter; Clef keeps [`Mlp::None`] because
/// its router and expert mix run in the caller. The vision tower of Gemma 4 /
/// EmbeddingGemma 2 is the same block with [`AttnMask::None`], scale `1.0`,
/// [`RopeSpec::Axial`], a fused [`Mlp::GeluFused`] and no adapter/output scale.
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
    pub adapter: Option<Adapter>,
    /// `x * output_scale` at the end of the block; `1.0` for Qwen3 and Clef, and
    /// then skipped so the block stays bit-identical to the unscaled one.
    pub output_scale: f32,
    /// The rotary embedding of the attention sub-block.
    pub rope: RopeSpec,
    /// Return every record's new post-RoPE K/V rows in [`PlanOutput::new_kv`]
    /// (the decode/prefill append form). Off for the existing Burn wrappers,
    /// whose callers keep K/V in their own tensors.
    pub kv_out: bool,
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

/// The two device primitives a block replay needs, plus the two host kernels a
/// family may need to replace to stay bit-identical.
pub trait Backend {
    /// `a [m, k] @ w[.., k]^T -> [m, n]`, `n` the weight slot's output width.
    fn matmul(&mut self, w: WeightSlot, a: &[f32], m: usize, k: usize) -> Result<Vec<f32>>;
    /// Masked grouped-query attention over one query chunk.
    fn attention(&mut self, call: AttnCall<'_>) -> Result<Vec<f32>>;
    /// Weighted RMSNorm over the `d`-wide rows of `x` (the block's norm kernel).
    /// The default is the driver's f32 kernel ([`rms_norm_values`]); a backend whose
    /// family accumulates the mean square differently overrides it.
    fn rms_norm(&mut self, x: &[f32], gamma: &[f32], d: usize, eps: f32) -> Vec<f32> {
        rms_norm_values(x, gamma, d, eps)
    }
    /// Rotate-half RoPE over `x` `[rows, heads, head_dim]` in place with the
    /// per-position `[rows, head_dim/2]` tables (the block's RoPE kernel). The
    /// default is [`rope_values`].
    fn rope(
        &mut self,
        x: &mut [f32],
        cos: &[f32],
        sin: &[f32],
        rows: usize,
        heads: usize,
        head_dim: usize,
    ) {
        rope_values(x, cos, sin, rows, heads, head_dim);
    }
    /// Axial 2-D RoPE over `x` `[rows, heads, head_dim]` in place with the
    /// per-patch `[rows, head_dim/4]` quarter tables ([`RopeSpec::Axial`]). The
    /// default is [`axial_rope_values`].
    #[allow(clippy::too_many_arguments)]
    fn axial_rope(
        &mut self,
        x: &mut [f32],
        cos_x: &[f32],
        sin_x: &[f32],
        cos_y: &[f32],
        sin_y: &[f32],
        rows: usize,
        heads: usize,
        head_dim: usize,
    ) {
        axial_rope_values(x, cos_x, sin_x, cos_y, sin_y, rows, heads, head_dim);
    }
}

/// One record's rows in a multi-record call.
///
/// A record is one independent sequence: its positions restart at the call's
/// [`PlanInputs::pos0`] and attention never crosses a record boundary. The
/// projections, norms and MLP still run over all records' rows at once.
#[derive(Clone, Copy, Debug)]
pub struct PlanRecord<'a> {
    /// The record's row count.
    pub rows: usize,
    /// Per-position RoPE rows `[rows, head_dim/2]`.
    pub cos: &'a [f32],
    pub sin: &'a [f32],
}

/// Cached post-RoPE K/V rows that precede every record's suffix (a warm pass).
///
/// The rows are the sequence's first positions, so a prefixed call also passes
/// `pos0 == rows`: the per-record key axis is `[prefix, record]` with
/// `kv_start = 0` and `q_start = pos0`.
#[derive(Clone, Copy, Debug)]
pub struct Prefix<'a> {
    /// `[rows, kv_heads*head_dim]` post-RoPE keys.
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub rows: usize,
}

/// One block's per-run inputs.
#[derive(Clone, Copy, Debug)]
pub struct PlanInputs<'a> {
    /// The block input `[s, hidden]`: the records' rows, concatenated in order.
    pub x: &'a [f32],
    /// The adapter's per-row input `[s, adapter.dim]` (Gemma's per-layer embedding
    /// is the original user); ignored by a block without an adapter sub-block.
    pub adapter_input: Option<&'a [f32]>,
    /// The axial RoPE tables when the block's [`DenseSpec::rope`] is
    /// [`RopeSpec::Axial`]: `4 * s * (head_dim/4)` values laid out as
    /// `[cos_x | sin_x | cos_y | sin_y]`, each `[s, head_dim/4]` over all rows in
    /// record order. Unused by a [`RopeSpec::Slice`] block.
    pub axial: Option<&'a [f32]>,
    /// The records, in row order. Their `rows` must sum to `x`'s row count.
    pub records: &'a [PlanRecord<'a>],
    /// The absolute position of every record's first suffix row: `0` without a
    /// cached prefix, the prefix's row count with one (records restart here).
    pub pos0: usize,
    /// A cached K/V prefix shared by every record (a warm pass).
    pub prefix: Option<Prefix<'a>>,
    /// Query-chunk width: `0` (or a record's `rows <= chunk`) runs one whole-record
    /// attention call, otherwise query blocks of `chunk` rows with a ragged tail.
    pub chunk: usize,
    /// Capture record 0's first `capture_rows` post-RoPE K/V rows (a cold pass);
    /// `0` disables it. Requires `pos0 == 0`, no prefix and at most record 0's
    /// row count.
    pub capture_rows: usize,
}

/// What one replay produced.
#[derive(Clone, Debug)]
pub struct PlanOutput {
    /// The block output `[s, hidden]`.
    pub values: Vec<f32>,
    /// The f32 elements that crossed the replay's step boundaries: every value a
    /// norm, activation, matmul or attention call wrote, plus the input rows and
    /// each attention call's `q`/`k`/`v` slices. In-place transforms (RoPE, the
    /// residual adds, the output scale) allocate nothing and add nothing; a
    /// capture adds the K/V rows it copies.
    pub moved: u64,
    /// `Some((k, v))` when [`PlanInputs::capture_rows`] is non-zero: record 0's
    /// first `capture_rows` post-RoPE K/V rows, `[rows, kv_heads*head_dim]`.
    pub kv: Option<(Vec<f32>, Vec<f32>)>,
    /// One `(k, v)` per record when the block was built with
    /// [`DenseSpec::kv_out`]: the record's post-RoPE K/V rows, `[rows,
    /// kv_heads*head_dim]`. A [`Qkv::QueryOnly`] record returns empty rows.
    pub new_kv: Vec<(Vec<f32>, Vec<f32>)>,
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
///
/// This is [`chunk_plan_at`] over a standalone sequence (first query at position 0,
/// `s` keys).
pub fn chunk_plan(s: usize, chunk: usize, mask: AttnMask) -> Vec<AttnChunk> {
    chunk_plan_at(s, chunk, mask, 0, s)
}

/// The block's query-chunk schedule over `s` rows whose first query sits at
/// absolute position `q_base`, with `n_kv` keys on the axis.
///
/// `n_kv` may exceed `q_base + s`: a cached prefix precedes the rows, so a causal
/// chunk's keys start at 0 and a band can reach back into the prefix. A key index
/// is relative to the same axis the caller slices, and `q_base + i` is the absolute
/// position of the chunk's query `i`.
pub fn chunk_plan_at(
    s: usize,
    chunk: usize,
    mask: AttnMask,
    q_base: usize,
    n_kv: usize,
) -> Vec<AttnChunk> {
    let whole = AttnChunk {
        q0: 0,
        q1: s,
        k0: 0,
        k1: n_kv,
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
            AttnMask::Causal => (0, q_base + q1),
            AttnMask::CausalWindow(w) => (
                (q_base + q0).saturating_sub(w.saturating_sub(1)),
                q_base + q1,
            ),
            AttnMask::Window(w) => ((q_base + q0).saturating_sub(w), (q_base + q1 + w).min(n_kv)),
            AttnMask::None => (0, n_kv),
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
        if spec.rope == RopeSpec::Axial && !spec.head_dim.is_multiple_of(4) {
            return Err(bad(
                "an axial RoPE block needs a head dim that is a multiple of 4",
            ));
        }
        if !spec.heads.is_multiple_of(spec.kv_heads) {
            return Err(bad(
                "the query head count must be a multiple of the KV head count",
            ));
        }
        if !spec.attn_scale.is_finite() || !spec.output_scale.is_finite() {
            return Err(bad(
                "the attention scale and the output scale must be finite",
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
        if matches!(
            spec.mlp,
            Mlp::Silu { .. } | Mlp::Gelu { .. } | Mlp::GeluFused { .. }
        ) && spec.pre_ffn_norm.is_none()
        {
            return Err(bad("a dense MLP needs a pre-MLP norm"));
        }
        if let Some(adapter) = &spec.adapter
            && (adapter.dim == 0 || adapter.post_norm.len() != spec.hidden)
        {
            return Err(bad(
                "the adapter width must be non-zero and its post-norm [hidden]",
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
    /// o, residual, [pre-norm, MLP, residual], [adapter, residual], output scale.
    /// RoPE and attention are per record: every record rotates with its own tables
    /// (its `cos`/`sin` rows, or its slice of the call's axial tables) and sees
    /// only its own rows (preceded by the cached prefix, if any).
    pub fn run<B: Backend + ?Sized>(
        &self,
        backend: &mut B,
        inp: PlanInputs<'_>,
    ) -> Result<PlanOutput> {
        let spec = &self.spec;
        let (hidden, eps) = (spec.hidden, spec.eps);
        let (h, kv, dh) = (spec.heads, spec.kv_heads, spec.head_dim);
        let qw = h * dh;
        let kw = kv * dh;
        let half = dh / 2;

        if !inp.x.len().is_multiple_of(hidden) {
            return Err(Error::shape("plan").with_detail("x must be [s, hidden] rows"));
        }
        let s = inp.x.len() / hidden;
        let total: usize = inp.records.iter().map(|r| r.rows).sum();
        if total != s {
            return Err(
                Error::shape("plan").with_detail("the records must cover exactly [s, hidden] rows")
            );
        }
        for (i, rec) in inp.records.iter().enumerate() {
            if rec.rows == 0 {
                return Err(Error::shape("plan").with_detail(format!("record {i} has no rows")));
            }
            if spec.rope == RopeSpec::Slice
                && (rec.cos.len() != rec.rows * half || rec.sin.len() != rec.rows * half)
            {
                return Err(Error::shape("plan").with_detail(format!(
                    "record {i}: cos/sin must be [rows, head_dim/2] rows"
                )));
            }
        }
        // The axial tables cover every row of the call in record order, one
        // `[s, head_dim/4]` block per direction (`cos_x | sin_x | cos_y | sin_y`).
        let quarter = dh / 4;
        let axial = match spec.rope {
            RopeSpec::Slice => None,
            RopeSpec::Axial => {
                let want = 4 * s * quarter;
                let t = inp.axial.ok_or_else(|| {
                    Error::shape("plan").with_detail("an axial RoPE block needs the axial tables")
                })?;
                if t.len() != want {
                    return Err(Error::shape("plan").with_detail(format!(
                        "the axial tables must be [4, s, head_dim/4] = {want} values"
                    )));
                }
                Some(t)
            }
        };
        if let Some(p) = inp.prefix {
            if p.k.len() < p.rows * kw || p.v.len() < p.rows * kw {
                return Err(Error::shape("plan")
                    .with_detail("the prefix must hold [rows, kv_heads*head_dim] K/V rows"));
            }
            let query_only = matches!(spec.qkv, Qkv::QueryOnly(_));
            if query_only {
                // A KV-shared layer's prefix includes the rows it queries
                // (the source layer appended them earlier in this pass).
                if inp.pos0 > p.rows {
                    return Err(Error::shape("plan").with_detail(
                        "a query-only call starts inside its source K/V (pos0 <= prefix.rows)",
                    ));
                }
            } else if inp.pos0 != p.rows {
                return Err(Error::shape("plan").with_detail(
                    "a prefixed call starts at the prefix's row count (pos0 == prefix.rows)",
                ));
            }
        }
        if inp.capture_rows > 0 {
            let first = inp.records.first().map_or(0, |r| r.rows);
            if inp.pos0 != 0 || inp.prefix.is_some() || inp.capture_rows > first {
                return Err(Error::shape("plan").with_detail(
                    "a capture needs pos0 = 0, no prefix and at most the first record's rows",
                ));
            }
        }
        if s == 0 {
            return Ok(PlanOutput {
                values: Vec::new(),
                moved: 0,
                kv: None,
                new_kv: Vec::new(),
            });
        }

        let mut moved = inp.x.len() as u64;
        let mut act = inp.x.to_vec();

        // 1. Attention sub-block: pre-norm -> q|k|v -> qk-(v-)norm -> RoPE ->
        //    attention -> o -> [post-norm] -> residual.
        let normed = rms(backend, &act, &spec.input_norm, hidden, eps, &mut moved);
        let (q, k, v) = self.project_qkv(backend, &normed, s, &mut moved)?;
        drop(normed);
        let query_only = matches!(spec.qkv, Qkv::QueryOnly(_));
        let mut q = rms(backend, &q, &spec.q_norm, dh, eps, &mut moved);
        let mut k = if query_only {
            Vec::new()
        } else {
            rms(backend, &k, &spec.k_norm, dh, eps, &mut moved)
        };
        let v = if query_only {
            Vec::new()
        } else {
            match &spec.v_norm {
                Some(gamma) => rms(backend, &v, gamma, dh, eps, &mut moved),
                None => v,
            }
        };
        let mut off = 0;
        for rec in inp.records {
            if let Some(t) = axial {
                // The tables are `[s, quarter]` per direction over all rows; a
                // record takes its own row slice.
                let per = s * quarter;
                let base = off * quarter;
                let n = rec.rows * quarter;
                let (cx, sx) = (&t[base..base + n], &t[per + base..per + base + n]);
                let (cy, sy) = (
                    &t[2 * per + base..2 * per + base + n],
                    &t[3 * per + base..3 * per + base + n],
                );
                backend.axial_rope(
                    &mut q[off * qw..(off + rec.rows) * qw],
                    cx,
                    sx,
                    cy,
                    sy,
                    rec.rows,
                    h,
                    dh,
                );
                backend.axial_rope(
                    &mut k[off * kw..(off + rec.rows) * kw],
                    cx,
                    sx,
                    cy,
                    sy,
                    rec.rows,
                    kv,
                    dh,
                );
            } else {
                backend.rope(
                    &mut q[off * qw..(off + rec.rows) * qw],
                    rec.cos,
                    rec.sin,
                    rec.rows,
                    h,
                    dh,
                );
                if !query_only {
                    backend.rope(
                        &mut k[off * kw..(off + rec.rows) * kw],
                        rec.cos,
                        rec.sin,
                        rec.rows,
                        kv,
                        dh,
                    );
                }
            }
            off += rec.rows;
        }
        // A cold pass captures record 0's post-RoPE prefix rows before attention.
        let mut kv_out = None;
        if inp.capture_rows > 0 {
            let n = inp.capture_rows * kw;
            kv_out = Some((k[..n].to_vec(), v[..n].to_vec()));
            moved += (2 * n) as u64;
        }
        let mut new_kv = Vec::new();
        if spec.kv_out {
            let mut off = 0;
            for rec in inp.records {
                if query_only {
                    new_kv.push((Vec::new(), Vec::new()));
                } else {
                    let n = rec.rows * kw;
                    new_kv.push((
                        k[off * kw..off * kw + n].to_vec(),
                        v[off * kw..off * kw + n].to_vec(),
                    ));
                    moved += (2 * n) as u64;
                }
                off += rec.rows;
            }
        }
        let attn = self.attention(backend, &q, &k, &v, inp, &mut moved)?;
        drop((q, k, v));
        let o = self.mm(backend, spec.o, &attn, s, qw, &mut moved)?;
        drop(attn);
        add_residual(
            backend,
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
                backend,
                &mut act,
                out,
                spec.post_ffn_norm.as_deref(),
                hidden,
                eps,
                &mut moved,
            )?;
        }

        // 3. Adapter sub-block (Gemma's per-layer embedding residual):
        //    gate -> gelu(gate)*input -> projection -> norm -> residual.
        if let Some(adapter) = &spec.adapter {
            let adapter_input = inp.adapter_input.ok_or_else(|| {
                Error::shape("plan")
                    .with_detail("the block has an adapter sub-block but no adapter input")
            })?;
            if adapter_input.len() != s * adapter.dim {
                return Err(
                    Error::shape("plan").with_detail("the adapter input must be [s, adapter.dim]")
                );
            }
            let adapter_dim = adapter.dim;
            moved += adapter_input.len() as u64;

            let g = self.mm(backend, adapter.gate, &act, s, hidden, &mut moved)?;
            if g.len() != adapter_input.len() {
                return Err(Error::shape("plan")
                    .with_detail("the adapter gate must produce [s, adapter.dim]"));
            }
            let gated = gelu_mul_values(&g, adapter_input);
            moved += gated.len() as u64;
            drop(g);
            let p = self.mm(backend, adapter.proj, &gated, s, adapter_dim, &mut moved)?;
            drop(gated);
            if p.len() != s * hidden {
                return Err(Error::shape("plan")
                    .with_detail("the adapter projection must produce [s, hidden]"));
            }
            let p = rms(backend, &p, &adapter.post_norm, hidden, eps, &mut moved);
            for (a, &v) in act.iter_mut().zip(&p) {
                *a += v;
            }
        }

        if spec.output_scale != 1.0 {
            for a in act.iter_mut() {
                *a *= spec.output_scale;
            }
        }

        Ok(PlanOutput {
            values: act,
            moved,
            kv: kv_out,
            new_kv,
        })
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
            Qkv::QueryOnly(q) => {
                let qv = self.mm(backend, q, normed, s, hidden, moved)?;
                if qv.len() != s * qw {
                    return Err(Error::shape("plan").with_detail(
                        "the query-only projection must produce [s, heads*head_dim]",
                    ));
                }
                Ok((qv, Vec::new(), Vec::new()))
            }
        }
    }

    /// The attention schedule: each record's chunks go to the backend with their
    /// absolute offsets, the block's mask kind and — with a cached prefix — the
    /// `[prefix, record]` key axis.
    fn attention<B: Backend + ?Sized>(
        &self,
        backend: &mut B,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        inp: PlanInputs<'_>,
        moved: &mut u64,
    ) -> Result<Vec<f32>> {
        let spec = &self.spec;
        let (h, kv, dh) = (spec.heads, spec.kv_heads, spec.head_dim);
        let (qw, kw) = (h * dh, kv * dh);
        let prefix = inp.prefix;
        let shift = prefix.map_or(0, |p| p.rows);
        let query_only = matches!(spec.qkv, Qkv::QueryOnly(_));
        if query_only && prefix.is_none() {
            return Err(Error::shape("plan")
                .with_detail("a query-only block needs the source layer's K/V prefix"));
        }
        // Without a prefix every record restarts at position 0; with one, the
        // prefix occupies positions `0..shift` and every record starts at `pos0`.
        let q_base = if prefix.is_some() { inp.pos0 } else { 0 };
        let rows: usize = inp.records.iter().map(|r| r.rows).sum();
        let mut flat = Vec::with_capacity(rows * qw);
        // The cached prefix + one record's rows, reused across records (the same
        // buffer shape Clef's engine keeps).
        let mut ck = Vec::new();
        let mut cv = Vec::new();
        let mut off = 0;
        for rec in inp.records {
            let own = if query_only { 0 } else { rec.rows };
            let (keys, vals) = match prefix {
                Some(p) => {
                    let need = (p.rows + own) * kw;
                    if ck.len() < need {
                        ck.resize(need, 0.0);
                        cv.resize(need, 0.0);
                    }
                    ck[..p.rows * kw].copy_from_slice(&p.k[..p.rows * kw]);
                    cv[..p.rows * kw].copy_from_slice(&p.v[..p.rows * kw]);
                    if own > 0 {
                        ck[p.rows * kw..need].copy_from_slice(&k[off * kw..(off + own) * kw]);
                        cv[p.rows * kw..need].copy_from_slice(&v[off * kw..(off + own) * kw]);
                    }
                    (&ck[..need], &cv[..need])
                }
                None => (
                    &k[off * kw..(off + own) * kw],
                    &v[off * kw..(off + own) * kw],
                ),
            };
            let chunks = chunk_plan_at(rec.rows, inp.chunk, spec.attn_mask, q_base, shift + own);
            // Only the whole of a single, unprefixed record may use a backend's
            // dense mask form.
            let whole = inp.records.len() == 1 && prefix.is_none() && chunks.len() == 1;
            for c in chunks {
                let qc = &q[(off + c.q0) * qw..(off + c.q1) * qw];
                let kc = &keys[c.k0 * kw..c.k1 * kw];
                let vc = &vals[c.k0 * kw..c.k1 * kw];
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
                    q_start: q_base + c.q0,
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
            off += rec.rows;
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
        let normed = rms(backend, act, pre, hidden, spec.eps, moved);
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
            Mlp::GeluFused { gate_up, down } => {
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
                let actv = gelu_mul_values(&gate, &up);
                *moved += actv.len() as u64;
                drop((gate, up));
                self.mm(backend, down, &actv, s, inter, moved)?
            }
            Mlp::None => unreachable!("an `Mlp::None` block never reaches the dense MLP"),
        };
        Ok(out)
    }
}

/// Weighted RMSNorm through the backend's norm kernel (`moved` counts its output).
fn rms<B: Backend + ?Sized>(
    backend: &mut B,
    x: &[f32],
    weight: &[f32],
    d: usize,
    eps: f32,
    moved: &mut u64,
) -> Vec<f32> {
    let out = backend.rms_norm(x, weight, d, eps);
    *moved += out.len() as u64;
    out
}

/// Add a sub-block's output to `act`, through the post-norm when the family has
/// one (EmbeddingGemma 2 normalizes the projection before the residual).
fn add_residual<B: Backend + ?Sized>(
    backend: &mut B,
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
        Some(gamma) => rms(backend, &out, gamma, hidden, eps, moved),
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
        /// The `q`/`k`/`v` slices each attention call received, for the record,
        /// prefix and RoPE wiring checks.
        qs: Vec<Vec<f32>>,
        ks: Vec<Vec<f32>>,
        vs: Vec<Vec<f32>>,
        /// The attention output width (`heads*head_dim`).
        qw: usize,
    }

    impl Mock {
        fn new(widths: Vec<(u64, usize)>, qw: usize) -> Self {
            Self {
                widths,
                steps: Vec::new(),
                qs: Vec::new(),
                ks: Vec::new(),
                vs: Vec::new(),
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
            // A value that depends on the activation row and the slot, not on the
            // row's position in the call, so a record produces the same rows alone
            // and inside a multi-record batch.
            Ok((0..m * n)
                .map(|i| {
                    let (row, col) = (i / n, i % n);
                    a[row * k + col % k] * 0.5 + w.0 as f32
                })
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
            self.ks.push(call.k.to_vec());
            self.qs.push(call.q.to_vec());
            self.vs.push(call.v.to_vec());
            Ok((0..n_q * self.qw)
                .map(|i| (i % self.qw) as f32 * 0.5)
                .collect())
        }
    }

    /// A small qwen3-shaped block spec: fused q|k|v, SiLU MLP, no adapter.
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
            adapter: None,
            output_scale: 1.0,
            rope: RopeSpec::Slice,
            kv_out: false,
        }
    }

    /// The qwen3 slot widths: q|k|v = 2*4 + 2*1*4 = 16, o = 8, gate|up = 2*12,
    /// down = 8.
    fn qwen_mock() -> Mock {
        Mock::new(vec![(1, 16), (2, 8), (3, 24), (4, 8)], 8)
    }

    /// A small EmbeddingGemma 2-shaped spec: separate q/k/v, qk/v norms, a GELU
    /// MLP, both post-norms, the adapter residual and an output scale.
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
            adapter: Some(Adapter {
                gate: WeightSlot(8),
                proj: WeightSlot(9),
                dim: 4,
                post_norm: vec![1.0; 8],
            }),
            output_scale: 1.5,
            rope: RopeSpec::Slice,
            kv_out: false,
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
                (8, 4),  // adapter gate
                (9, 8),  // adapter projection
            ],
            8,
        )
    }

    /// Identity RoPE tables for `rows` positions (`head_dim/2 == 2` in both
    /// fixtures).
    fn identity_rope(rows: usize) -> (Vec<f32>, Vec<f32>) {
        (vec![1.0; rows * 2], vec![0.0; rows * 2])
    }

    /// A vision-tower-shaped spec (Gemma 4 / EmbeddingGemma 2): fused q|k|v,
    /// scale 1.0, no mask, axial RoPE, both post-norms, a fused gate|up GELU MLP,
    /// no adapter and no output scale.
    fn vision_spec() -> DenseSpec {
        DenseSpec {
            hidden: 8,
            heads: 2,
            kv_heads: 2,
            head_dim: 4,
            attn_scale: 1.0,
            attn_mask: AttnMask::None,
            eps: 1e-6,
            input_norm: vec![1.0; 8],
            q_norm: vec![1.0; 4],
            k_norm: vec![1.0; 4],
            v_norm: Some(Vec::new()),
            qkv: Qkv::Fused(WeightSlot(1)),
            o: WeightSlot(2),
            pre_ffn_norm: Some(vec![1.0; 8]),
            mlp: Mlp::GeluFused {
                gate_up: WeightSlot(3),
                down: WeightSlot(4),
            },
            post_attn_norm: Some(vec![1.0; 8]),
            post_ffn_norm: Some(vec![1.0; 8]),
            adapter: None,
            output_scale: 1.0,
            rope: RopeSpec::Axial,
            kv_out: false,
        }
    }

    /// q|k|v = 8 + 8 + 8 = 24, o = 8, gate|up = 2*12, down = 8.
    fn vision_mock() -> Mock {
        Mock::new(vec![(1, 24), (2, 8), (3, 24), (4, 8)], 8)
    }

    /// Identity axial tables for `rows` patches: `[4, rows, 1]` (quarter = 1).
    fn identity_axial(rows: usize) -> Vec<f32> {
        let mut t = vec![0f32; 4 * rows];
        t[..rows].fill(1.0); // cos_x
        t[2 * rows..3 * rows].fill(1.0); // cos_y
        t
    }

    /// One record over `x`'s rows, no prefix: the Burn wrappers' shape.
    fn plan_inputs<'a>(
        x: &'a [f32],
        records: &'a [PlanRecord<'a>],
        chunk: usize,
    ) -> PlanInputs<'a> {
        PlanInputs {
            x,
            adapter_input: None,
            axial: None,
            records,
            pos0: 0,
            prefix: None,
            chunk,
            capture_rows: 0,
        }
    }

    /// The recorded attention calls as `(n_q, n_kv, q_start, kv_start, whole)`.
    fn attn_calls(mock: &Mock) -> Vec<(usize, usize, usize, usize, bool)> {
        mock.steps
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
            .collect()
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
        let (cos, sin) = identity_rope(s);
        let recs = [PlanRecord {
            rows: s,
            cos: &cos,
            sin: &sin,
        }];
        let out = plan
            .run(&mut mock, plan_inputs(&x, &recs, 1024))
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
        let (cos, sin) = identity_rope(s);
        let recs = [PlanRecord {
            rows: s,
            cos: &cos,
            sin: &sin,
        }];
        let out = plan
            .run(&mut mock, plan_inputs(&x, &recs, 1024))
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
        let (cos, sin) = identity_rope(s);
        let recs = [PlanRecord {
            rows: s,
            cos: &cos,
            sin: &sin,
        }];
        let _ = plan
            .run(&mut mock, plan_inputs(&x, &recs, 2))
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

    /// Two records are two independent causal sequences: one attention call each,
    /// over its own post-RoPE K/V — never the other record's rows.
    #[test]
    fn a_multi_record_call_attends_within_each_record_only() {
        let plan = BlockPlan::new(qwen_spec(AttnMask::Causal)).expect("valid spec");
        let (s0, s1) = (3usize, 4usize);
        // Different content per row, so a leaked row would change the K/V.
        let x: Vec<f32> = (0..(s0 + s1) * 8)
            .map(|i| ((i % 8) as f32 - 3.5) * 0.1 + (i / 8) as f32 * 0.01)
            .collect();
        let (cos0, sin0) = identity_rope(s0);
        let (cos1, sin1) = identity_rope(s1);
        let recs = [
            PlanRecord {
                rows: s0,
                cos: &cos0,
                sin: &sin0,
            },
            PlanRecord {
                rows: s1,
                cos: &cos1,
                sin: &sin1,
            },
        ];
        let mut mock = qwen_mock();
        let out = plan
            .run(&mut mock, plan_inputs(&x, &recs, 1024))
            .expect("the block runs");
        assert_eq!(out.values.len(), (s0 + s1) * 8);
        assert_eq!(
            attn_calls(&mock),
            vec![(s0, s0, 0, 0, false), (s1, s1, 0, 0, false)]
        );

        // Record 0's keys are the rows it produces alone (the projections, norms
        // and RoPE are per row and the mock's matmul is position independent
        // within a call), so no other record's rows leak in.
        let mut alone = qwen_mock();
        let rec0 = [PlanRecord {
            rows: s0,
            cos: &cos0,
            sin: &sin0,
        }];
        plan.run(&mut alone, plan_inputs(&x[..s0 * 8], &rec0, 1024))
            .expect("record 0 alone runs");
        assert_eq!(mock.ks[0], alone.ks[0]);
        assert_eq!(mock.vs[0], alone.vs[0]);
        assert_eq!(mock.ks[1].len(), s1 * 4);
        assert_eq!(mock.vs[1].len(), s1 * 4);
    }

    /// A cached prefix extends every record's key axis — `[prefix, record]` with
    /// `kv_start = 0` and `q_start = pos0` — and never changes the record's own
    /// rows.
    #[test]
    fn a_cached_prefix_precedes_every_records_keys() {
        let plan = BlockPlan::new(qwen_spec(AttnMask::Causal)).expect("valid spec");
        let (s0, s1, p) = (3usize, 4usize, 5usize);
        let x: Vec<f32> = (0..(s0 + s1) * 8)
            .map(|i| (i % 8) as f32 * 0.05 - 0.2 + (i / 8) as f32 * 0.01)
            .collect();
        let (cos0, sin0) = identity_rope(s0);
        let (cos1, sin1) = identity_rope(s1);
        let recs = [
            PlanRecord {
                rows: s0,
                cos: &cos0,
                sin: &sin0,
            },
            PlanRecord {
                rows: s1,
                cos: &cos1,
                sin: &sin1,
            },
        ];
        // The fixture's KV width is `kv_heads*head_dim = 4`.
        let (pk, pv) = (vec![0.25f32; p * 4], vec![-0.5f32; p * 4]);
        let prefix = Prefix {
            k: &pk,
            v: &pv,
            rows: p,
        };
        let mut mock = qwen_mock();
        let out = plan
            .run(
                &mut mock,
                PlanInputs {
                    x: &x,
                    adapter_input: None,
                    axial: None,
                    records: &recs,
                    pos0: p,
                    prefix: Some(prefix),
                    chunk: 1024,
                    capture_rows: 0,
                },
            )
            .expect("the block runs");
        assert_eq!(out.values.len(), (s0 + s1) * 8);
        assert_eq!(
            attn_calls(&mock),
            vec![(s0, p + s0, p, 0, false), (s1, p + s1, p, 0, false)]
        );
        for (i, keys) in mock.ks.iter().enumerate() {
            assert_eq!(
                keys[..p * 4],
                pk[..],
                "call {i} starts with the cached keys"
            );
            assert_eq!(mock.vs[i][..p * 4], pv[..]);
        }

        // The record rows after the prefix are exactly the unprefixed run's.
        let mut alone = qwen_mock();
        let rec0 = [PlanRecord {
            rows: s0,
            cos: &cos0,
            sin: &sin0,
        }];
        plan.run(&mut alone, plan_inputs(&x[..s0 * 8], &rec0, 1024))
            .expect("record 0 alone runs");
        assert_eq!(mock.ks[0][p * 4..], alone.ks[0][..]);
        assert_eq!(mock.vs[0][p * 4..], alone.vs[0][..]);

        // Chunking inside a prefixed record keeps the prefix and slices the
        // record's own causal key range after it.
        let mut chunked = qwen_mock();
        plan.run(
            &mut chunked,
            PlanInputs {
                x: &x,
                adapter_input: None,
                axial: None,
                records: &recs,
                pos0: p,
                prefix: Some(prefix),
                chunk: 2,
                capture_rows: 0,
            },
        )
        .expect("the chunked block runs");
        assert_eq!(
            attn_calls(&chunked),
            vec![
                (2, p + 2, p, 0, false),
                (1, p + 3, p + 2, 0, false),
                (2, p + 2, p, 0, false),
                (2, p + 4, p + 2, 0, false)
            ]
        );

        // A prefix must hold its rows and start at `pos0`.
        let short = vec![0.0f32; (p - 1) * 4];
        let inp = PlanInputs {
            x: &x,
            adapter_input: None,
            axial: None,
            records: &recs,
            pos0: p,
            prefix: Some(Prefix {
                k: &short,
                v: &pv,
                rows: p,
            }),
            chunk: 1024,
            capture_rows: 0,
        };
        let err = plan
            .run(&mut qwen_mock(), inp)
            .expect_err("a short prefix is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);
        let inp = PlanInputs { pos0: p - 1, ..inp };
        let err = plan
            .run(&mut qwen_mock(), inp)
            .expect_err("a prefix that does not end at pos0 is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);
    }

    /// A cold pass captures record 0's first N post-RoPE K/V rows (and only those).
    #[test]
    fn a_cold_pass_captures_record_zeros_prefix_rows() {
        let plan = BlockPlan::new(qwen_spec(AttnMask::Causal)).expect("valid spec");
        let (s0, s1) = (3usize, 4usize);
        let x: Vec<f32> = (0..(s0 + s1) * 8)
            .map(|i| (i % 8) as f32 * 0.05 - 0.2 + (i / 8) as f32 * 0.01)
            .collect();
        let (cos0, sin0) = identity_rope(s0);
        let (cos1, sin1) = identity_rope(s1);
        let recs = [
            PlanRecord {
                rows: s0,
                cos: &cos0,
                sin: &sin0,
            },
            PlanRecord {
                rows: s1,
                cos: &cos1,
                sin: &sin1,
            },
        ];
        let inp = |capture_rows: usize| PlanInputs {
            x: &x,
            adapter_input: None,
            axial: None,
            records: &recs,
            pos0: 0,
            prefix: None,
            chunk: 1024,
            capture_rows,
        };

        let none = plan
            .run(&mut qwen_mock(), inp(0))
            .expect("an uncaptured run works");
        assert!(none.kv.is_none(), "no capture without capture_rows");

        let two = plan
            .run(&mut qwen_mock(), inp(2))
            .expect("a 2-row capture works");
        let (k2, v2) = two.kv.expect("a capture is returned");
        assert_eq!(k2.len(), 2 * 4);
        assert_eq!(v2.len(), 2 * 4);

        let three = plan
            .run(&mut qwen_mock(), inp(3))
            .expect("a 3-row capture works");
        let (k3, v3) = three.kv.clone().expect("a capture is returned");
        assert_eq!(k2[..], k3[..2 * 4]);
        assert_eq!(v2[..], v3[..2 * 4]);

        // The captured rows are record 0's, at its own positions: a record-0-only
        // run captures the same K/V.
        let mut alone = qwen_mock();
        let rec0 = [PlanRecord {
            rows: s0,
            cos: &cos0,
            sin: &sin0,
        }];
        let out = plan
            .run(
                &mut alone,
                PlanInputs {
                    x: &x[..s0 * 8],
                    adapter_input: None,
                    axial: None,
                    records: &rec0,
                    pos0: 0,
                    prefix: None,
                    chunk: 1024,
                    capture_rows: 3,
                },
            )
            .expect("record 0 alone runs");
        let (k0, v0) = out.kv.expect("a capture is returned");
        assert_eq!(k3, k0);
        assert_eq!(v3, v0);

        // `moved` counts the captured rows (2 buffers x rows x kv width).
        assert_eq!(three.moved - two.moved, 2 * 4);
        assert_eq!(three.moved - none.moved, 3 * 2 * 4);

        // A capture needs pos0 = 0, no prefix and at most record 0's rows.
        let (pk, pv) = (vec![0.0f32; 5 * 4], vec![0.0f32; 5 * 4]);
        let bad = [
            PlanInputs {
                pos0: 1,
                capture_rows: 1,
                ..inp(0)
            },
            PlanInputs {
                pos0: 5,
                prefix: Some(Prefix {
                    k: &pk,
                    v: &pv,
                    rows: 5,
                }),
                capture_rows: 1,
                ..inp(0)
            },
            PlanInputs {
                capture_rows: s0 + 1,
                ..inp(0)
            },
        ];
        for (i, inp) in bad.into_iter().enumerate() {
            let err = plan
                .run(&mut qwen_mock(), inp)
                .expect_err("an invalid capture is refused");
            assert_eq!(err.status(), crate::error::Status::Shape, "case {i}");
        }
    }

    /// The dense mask form (`whole`) is only for one unprefixed record in one call.
    #[test]
    fn the_dense_mask_form_is_only_for_a_whole_single_record() {
        let plan = BlockPlan::new(qwen_spec(AttnMask::Causal)).expect("valid spec");
        let s = 4;
        let x = vec![0.1f32; s * 8];
        let (cos, sin) = identity_rope(s);
        let rec = [PlanRecord {
            rows: s,
            cos: &cos,
            sin: &sin,
        }];

        let mut mock = qwen_mock();
        plan.run(&mut mock, plan_inputs(&x, &rec, 1024))
            .expect("the block runs");
        assert_eq!(attn_calls(&mock), vec![(s, s, 0, 0, true)]);

        // A chunk below the record width is a block call.
        let mut mock = qwen_mock();
        plan.run(&mut mock, plan_inputs(&x, &rec, 2))
            .expect("the chunked block runs");
        assert!(attn_calls(&mock).iter().all(|c| !c.4));

        // Two records are two block calls.
        let (cos1, sin1) = identity_rope(2);
        let two = [
            PlanRecord {
                rows: s,
                cos: &cos,
                sin: &sin,
            },
            PlanRecord {
                rows: 2,
                cos: &cos1,
                sin: &sin1,
            },
        ];
        let x2 = vec![0.1f32; (s + 2) * 8];
        let mut mock = qwen_mock();
        plan.run(&mut mock, plan_inputs(&x2, &two, 1024))
            .expect("the two-record block runs");
        assert_eq!(
            attn_calls(&mock),
            vec![(s, s, 0, 0, false), (2, 2, 0, 0, false)]
        );

        // One record with a cached prefix is a block call too.
        let (pk, pv) = (vec![0.0f32; 3 * 4], vec![0.0f32; 3 * 4]);
        let mut mock = qwen_mock();
        plan.run(
            &mut mock,
            PlanInputs {
                x: &x,
                adapter_input: None,
                axial: None,
                records: &rec,
                pos0: 3,
                prefix: Some(Prefix {
                    k: &pk,
                    v: &pv,
                    rows: 3,
                }),
                chunk: 1024,
                capture_rows: 0,
            },
        )
        .expect("the prefixed block runs");
        assert_eq!(attn_calls(&mock), vec![(s, 3 + s, 3, 0, false)]);
    }

    #[test]
    fn a_gemma_block_replays_its_norms_post_norms_and_ple() {
        let plan = BlockPlan::new(gemma_spec()).expect("the gemma spec is valid");
        let mut mock = gemma_mock();
        let s = 2;
        let x = vec![0.25f32; s * 8];
        let adapter_in = vec![0.5f32; s * 4];
        let (cos, sin) = identity_rope(s);
        let recs = [PlanRecord {
            rows: s,
            cos: &cos,
            sin: &sin,
        }];
        let out = plan
            .run(
                &mut mock,
                PlanInputs {
                    x: &x,
                    adapter_input: Some(&adapter_in),
                    axial: None,
                    records: &recs,
                    pos0: 0,
                    prefix: None,
                    chunk: 512,
                    capture_rows: 0,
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
        // q, k, v, attention, o, gate, up, down, adapter gate, adapter projection.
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

    /// The vision tower's block: pre-norm, fused q|k|v (one matmul), qk/v norms,
    /// axial RoPE, unmasked attention, o, post-norm, residual, pre-FFN norm, one
    /// fused gate|up matmul, `gelu(gate)*up`, down, post-norm, residual.
    #[test]
    fn a_vision_block_replays_its_op_order_and_fused_mlp() {
        let plan = BlockPlan::new(vision_spec()).expect("the vision spec is valid");
        let mut mock = vision_mock();
        let s = 2;
        let x: Vec<f32> = (0..s * 8).map(|i| 0.1 * i as f32 - 0.3).collect();
        let none: [f32; 0] = [];
        let tables = identity_axial(s);
        let recs = [PlanRecord {
            rows: s,
            cos: &none,
            sin: &none,
        }];
        let out = plan
            .run(
                &mut mock,
                PlanInputs {
                    x: &x,
                    adapter_input: None,
                    axial: Some(&tables),
                    records: &recs,
                    pos0: 0,
                    prefix: None,
                    chunk: 0,
                    capture_rows: 0,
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
        assert_eq!(
            slots,
            vec![Some(1), None, Some(2), Some(3), Some(4)],
            "one q|k|v matmul, the attention, o, one gate|up matmul, down"
        );
        assert_eq!(
            mock.steps[1],
            Step::Attn {
                n_q: s,
                n_kv: s,
                q_start: 0,
                kv_start: 0,
                mask: AttnMask::None,
                whole: true,
            },
            "the tower's whole-sequence, unmasked call"
        );
        // Identity tables leave q/k alone.
        assert_eq!(mock.qs[0].len(), s * 8);
        // `moved`: input + input norm + q|k|v + the row split + q/k/v norms + the
        // attention q/k/v slices + its output + o + post-attn norm + pre-FFN norm
        // + gate|up + gelu*up + down + post-FFN norm.
        let want = (s * 8)          // input rows
            + (s * 8)               // input norm
            + (s * 24)              // q|k|v
            + (s * 24)              // the row split
            + (s * 8) + (s * 8) + (s * 8) // q, k, v norms
            + (s * 8 + s * 8 + s * 8 + s * 8) // attention q/k/v + output
            + (s * 8)               // o
            + (s * 8)               // post-attention norm
            + (s * 8)               // pre-FFN norm
            + (s * 24)              // fused gate|up
            + (s * 12)              // gelu*up
            + (s * 8)               // down
            + (s * 8); // post-FFN norm
        assert_eq!(out.moved, want as u64);
    }

    /// The axial arm rotates q and k with the tower's quarter-pair formula: an
    /// identity-table run yields the pre-RoPE rows bit for bit, and the axial run
    /// is `host::axial_rope_row` of those rows.
    #[test]
    fn an_axial_block_rotates_q_and_k_with_the_quarter_pair_formula() {
        let s = 3;
        let x: Vec<f32> = (0..s * 8).map(|i| ((i % 5) as f32 - 2.0) * 0.15).collect();
        let (cos, sin) = identity_rope(s);

        // Pre-RoPE rows: the same block with slice RoPE and identity tables
        // passes them through.
        let mut slice = vision_spec();
        slice.rope = RopeSpec::Slice;
        let slice_plan = BlockPlan::new(slice).expect("valid spec");
        let mut base = vision_mock();
        let recs = [PlanRecord {
            rows: s,
            cos: &cos,
            sin: &sin,
        }];
        slice_plan
            .run(&mut base, plan_inputs(&x, &recs, 1024))
            .expect("the identity-rope block runs");
        let (q_pre, k_pre) = (base.qs[0].clone(), base.ks[0].clone());
        assert_eq!((q_pre.len(), k_pre.len()), (s * 8, s * 8));

        // The same rows through the axial arm (quarter = head_dim/4 = 1).
        let plan = BlockPlan::new(vision_spec()).expect("valid spec");
        let (cx, sx, cy, sy): (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) = (
            (0..s).map(|p| (0.4 + p as f32).cos()).collect(),
            (0..s).map(|p| (0.4 + p as f32).sin()).collect(),
            (0..s).map(|p| (1.1 + p as f32).cos()).collect(),
            (0..s).map(|p| (1.1 + p as f32).sin()).collect(),
        );
        let tables: Vec<f32> = [cx.clone(), sx.clone(), cy.clone(), sy.clone()].concat();
        let none: [f32; 0] = [];
        let recs = [PlanRecord {
            rows: s,
            cos: &none,
            sin: &none,
        }];
        let mut axial = vision_mock();
        plan.run(
            &mut axial,
            PlanInputs {
                x: &x,
                adapter_input: None,
                axial: Some(&tables),
                records: &recs,
                pos0: 0,
                prefix: None,
                chunk: 0,
                capture_rows: 0,
            },
        )
        .expect("the axial block runs");

        let rotate = |pre: &[f32], heads: usize| -> Vec<f32> {
            let mut want = vec![0f32; pre.len()];
            for row in 0..s {
                for h in 0..heads {
                    let o = (row * heads + h) * 4..(row * heads + h + 1) * 4;
                    super::super::host::axial_rope_row(
                        &pre[o.clone()],
                        &[cx[row]],
                        &[sx[row]],
                        &[cy[row]],
                        &[sy[row]],
                        4,
                        &mut want[o],
                    );
                }
            }
            want
        };
        assert_eq!(axial.qs[0], rotate(&q_pre, 2));
        assert_eq!(axial.ks[0], rotate(&k_pre, 2));
        assert_ne!(axial.ks[0], k_pre, "the axial tables must rotate k");
    }

    /// An axial block refuses a missing or mis-sized table, and an axial spec
    /// needs a head dim that is a multiple of 4.
    #[test]
    fn an_axial_block_validates_its_tables() {
        let plan = BlockPlan::new(vision_spec()).expect("valid spec");
        let s = 2;
        let x = vec![0.1f32; s * 8];
        let none: [f32; 0] = [];
        let recs = [PlanRecord {
            rows: s,
            cos: &none,
            sin: &none,
        }];
        let inp = |axial: Option<&'static [f32]>| PlanInputs {
            x: &x,
            adapter_input: None,
            axial,
            records: &recs,
            pos0: 0,
            prefix: None,
            chunk: 0,
            capture_rows: 0,
        };
        let err = plan
            .run(&mut vision_mock(), inp(None))
            .expect_err("a missing table is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);

        static SHORT: [f32; 3] = [1.0; 3];
        let err = plan
            .run(&mut vision_mock(), inp(Some(&SHORT)))
            .expect_err("a short table is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);

        let mut spec = vision_spec();
        spec.head_dim = 6; // even, but not a multiple of 4
        let err = BlockPlan::new(spec).expect_err("an axial head dim of 6 is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);
    }

    #[test]
    fn a_mlp_none_block_stops_after_the_attention_residual() {
        let mut spec = qwen_spec(AttnMask::Causal);
        spec.mlp = Mlp::None;
        spec.pre_ffn_norm = None;
        spec.output_scale = 1.0;
        let plan = BlockPlan::new(spec).expect("an attention-only block is valid");
        let mut mock = qwen_mock();
        let s = 2;
        let x = vec![0.1f32; s * 8];
        let (cos, sin) = identity_rope(s);
        let recs = [PlanRecord {
            rows: s,
            cos: &cos,
            sin: &sin,
        }];
        let out = plan
            .run(&mut mock, plan_inputs(&x, &recs, 1024))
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
    fn the_output_scale_scales_the_block_output() {
        let mut unit = gemma_spec();
        unit.output_scale = 1.0;
        let plan_unit = BlockPlan::new(unit.clone()).expect("valid");
        unit.output_scale = 2.0;
        let plan_scaled = BlockPlan::new(unit).expect("valid");
        let s = 2;
        let x = vec![0.25f32; s * 8];
        let adapter_in = vec![0.5f32; s * 4];
        let (cos, sin) = identity_rope(s);
        let recs = [PlanRecord {
            rows: s,
            cos: &cos,
            sin: &sin,
        }];
        let inp = PlanInputs {
            x: &x,
            adapter_input: Some(&adapter_in),
            axial: None,
            records: &recs,
            pos0: 0,
            prefix: None,
            chunk: 512,
            capture_rows: 0,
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
        let (cos, sin) = (vec![1.0f32; 4], vec![0.0f32; 4]);
        let recs = [PlanRecord {
            rows: 3,
            cos: &cos,
            sin: &sin,
        }];
        let err = plan
            .run(&mut mock, plan_inputs(&x, &recs, 1024))
            .expect_err("a short cos table is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);
        assert!(err.to_string().contains("cos/sin"), "{err}");

        // The records must cover the input rows, and a record needs rows.
        let (cos, sin) = identity_rope(3);
        let recs = [PlanRecord {
            rows: 2,
            cos: &cos,
            sin: &sin,
        }];
        let err = plan
            .run(&mut mock, plan_inputs(&x, &recs, 1024))
            .expect_err("records that do not cover x are refused");
        assert_eq!(err.status(), crate::error::Status::Shape);
        assert!(err.to_string().contains("cover"), "{err}");
        let empty = [PlanRecord {
            rows: 0,
            cos: &[],
            sin: &[],
        }];
        let err = plan
            .run(&mut mock, plan_inputs(&[], &empty, 1024))
            .expect_err("a record without rows is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);

        // An adapter block needs its per-layer input.
        let plan = BlockPlan::new(gemma_spec()).expect("valid spec");
        let (cos, sin) = identity_rope(3);
        let recs = [PlanRecord {
            rows: 3,
            cos: &cos,
            sin: &sin,
        }];
        let err = plan
            .run(&mut gemma_mock(), plan_inputs(&x, &recs, 512))
            .expect_err("a missing adapter_input is refused");
        assert_eq!(err.status(), crate::error::Status::Shape);
    }

    #[test]
    fn a_query_only_block_reads_its_source_kv_and_returns_no_new_rows() {
        let mut spec = qwen_spec(AttnMask::Causal);
        spec.qkv = Qkv::QueryOnly(WeightSlot(1));
        spec.mlp = Mlp::None;
        spec.pre_ffn_norm = None;
        spec.kv_out = true;
        let plan = BlockPlan::new(spec).expect("the query-only spec is valid");
        let (s, prefix_rows) = (2usize, 4usize);
        let x = vec![0.2f32; s * 8];
        let (cos, sin) = identity_rope(s);
        let recs = [PlanRecord {
            rows: s,
            cos: &cos,
            sin: &sin,
        }];
        let (pk, pv) = (vec![0.3f32; prefix_rows * 4], vec![0.4f32; prefix_rows * 4]);
        let prefix = Prefix {
            k: &pk,
            v: &pv,
            rows: prefix_rows,
        };
        let mut mock = Mock::new(vec![(1, 8), (2, 8)], 8);
        let out = plan
            .run(
                &mut mock,
                PlanInputs {
                    x: &x,
                    adapter_input: None,
                    axial: None,
                    records: &recs,
                    // The source K/V already contains the queried rows.
                    pos0: 2,
                    prefix: Some(prefix),
                    chunk: 1024,
                    capture_rows: 0,
                },
            )
            .expect("the query-only block runs");
        assert_eq!(out.values.len(), s * 8);
        assert_eq!(attn_calls(&mock), vec![(s, prefix_rows, 2, 0, false)]);
        assert_eq!(out.new_kv.len(), 1);
        assert!(out.new_kv[0].0.is_empty());
        // Only q and o ran; no k/v projection.
        let slots: Vec<u64> = mock
            .steps
            .iter()
            .filter_map(|s| match s {
                Step::Matmul { slot, .. } => Some(*slot),
                Step::Attn { .. } => None,
            })
            .collect();
        assert_eq!(slots, vec![1, 2]);
    }

    #[test]
    fn kv_out_returns_the_record_rows_and_matches_the_capture() {
        let mut spec = qwen_spec(AttnMask::Causal);
        spec.kv_out = true;
        let plan = BlockPlan::new(spec).expect("valid spec");
        let s = 3usize;
        let x = vec![0.15f32; s * 8];
        let (cos, sin) = identity_rope(s);
        let recs = [PlanRecord {
            rows: s,
            cos: &cos,
            sin: &sin,
        }];
        let mut mock = qwen_mock();
        let out = plan
            .run(&mut mock, plan_inputs(&x, &recs, 1024))
            .expect("the block runs");
        let (k, v) = &out.new_kv[0];
        assert_eq!(k.len(), s * 4);
        assert_eq!(v.len(), s * 4);

        // The same rows as the cold-capture form.
        let mut capture = qwen_mock();
        let cap = plan
            .run(
                &mut capture,
                PlanInputs {
                    capture_rows: s,
                    ..plan_inputs(&x, &recs, 1024)
                },
            )
            .expect("the capture runs");
        let (ck, cv) = cap.kv.expect("a capture is returned");
        assert_eq!(k, &ck);
        assert_eq!(v, &cv);
    }
}
