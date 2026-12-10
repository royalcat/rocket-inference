//! NPU offload as a Burn backend extension (`#[backend_extension(Flex)]`).
//!
//! Burn tensors reach these operations through the macro-generated `Dispatch`
//! routing; the `Flex` implementation below runs the resident-weight matmul and
//! masked grouped-query attention on the RK3588 NPU through the pure-Rust `rocket-npu` driver.
//!
//! Use the high-level helpers ([`pack`], [`pack2`], [`pack3`], [`matmul`],
//! [`attention`]) so model code only sees ordinary `Tensor`s:
//!
//! ```ignore
//! rocket::init(5)?;
//! let w = rocket::pack(weight); // pack-and-drop
//! let y = rocket::matmul(x, &w);
//! ```
//!
//! Weights stay resident for the process lifetime. The ops are inference-only:
//! the extension macro generates no autodiff support, and calling them with an
//! autodiff context panics inside Burn.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use burn::backend::tensor::FloatTensor;
use burn::backend::{Backend, Dispatch, Flex, TensorMetadata, backend_extension};
use burn::tensor::{DType, Tensor, TensorData};
use half::{bf16, f16};
use rocket_npu::plan::exec::{gelu_mul_values, rms_norm_values, rope_values, silu_mul_values};
use rocket_npu::plan::{
    Adapter, AttnCall, AttnMask, BlockPlan, DenseSpec, Mlp, PlanInputs, PlanRecord, Qkv, RopeSpec,
    WeightSlot,
};

use super::masks::{build_causal_mask, build_causal_window_mask, build_window_mask};
use super::{
    AttnMem, Error, MemStats, OpFailure, RocketBf16Stream, RocketCtx, RocketFaCtx, RocketI8Ctx,
    RocketI8Weight, RocketWeight, SlotMem, pad_rows,
};

/// The Flex backend's float primitive, the concrete type the ops execute on.
type FlexTensor = FloatTensor<Flex>;

/// Handle to a weight resident in NPU memory, returned by [`pack`], [`pack2`]
/// or [`pack3`]. An id is valid until [`release_weight`] drops it; the process
/// lifetime is the default because bench/serve load one model, but a lazy part
/// (a deferred tower) can be unloaded and loaded again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightId(u64);

impl WeightId {
    /// The raw registry id.
    pub fn id(self) -> u64 {
        self.0
    }
}

/// Burn backend extension: RK3588 NPU operations on the `Flex` backend.
///
/// Tensor arguments are owned float primitives; the plain-`u64` return of the
/// pack ops is passed back through the dispatch boundary unchanged (Burn treats
/// it as an ordinary value, not a tensor).
#[backend_extension(Flex)]
pub trait RocketOps: Backend {
    /// Pack a `[N, K]` f32 weight into resident NPU memory (the host copy is
    /// dropped) and return its handle.
    fn rocket_pack(t: FloatTensor<Self>) -> u64;
    /// Pack two weights sharing one input, concatenated along N.
    fn rocket_pack2(a: FloatTensor<Self>, b: FloatTensor<Self>) -> u64;
    /// Pack three weights sharing one input, concatenated along N.
    fn rocket_pack3(a: FloatTensor<Self>, b: FloatTensor<Self>, c: FloatTensor<Self>) -> u64;
    /// Pack an int8 group-wise weight (`[N, K]` f32 quantized host-side at pack
    /// time) into resident NPU memory; `group` is the K-group width (`% 32 == 0`).
    fn rocket_pack_i8(t: FloatTensor<Self>, group: usize) -> u64;
    /// Fused `gelu_approximate(a) * b` over equal-shaped f32 tensors, in one pass.
    fn rocket_gelu_mul(a: FloatTensor<Self>, b: FloatTensor<Self>) -> FloatTensor<Self>;
    /// Fused `silu(a) * b` (`a * sigmoid(a) * b`) over equal-shaped tensors, in one pass.
    fn rocket_silu_mul(a: FloatTensor<Self>, b: FloatTensor<Self>) -> FloatTensor<Self>;
    /// Fused weighted RMSNorm over the last dim, in one pass:
    /// `x * (mean(x^2) + eps)^-0.5 * w` (`w` has the last dim's size).
    fn rocket_rms_norm(x: FloatTensor<Self>, w: FloatTensor<Self>, eps: f64) -> FloatTensor<Self>;
    /// Fused scale-free RMSNorm over the last dim: `x * (mean(x^2) + eps)^-0.5`.
    fn rocket_rms_norm_noscale(x: FloatTensor<Self>, eps: f64) -> FloatTensor<Self>;
    /// Fused rotate-half RoPE: `x` is `[B, S, H, D]`, `cos`/`sin` are `[S, D/2]`.
    fn rocket_rope(
        x: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
    /// `[.., M, K] * [N, K]^T -> [.., M, N]` with a resident weight.
    fn rocket_matmul(x: FloatTensor<Self>, id: u64) -> FloatTensor<Self>;
    /// Masked grouped-query attention for `[1, S, H*D]` / `[1, S, KV*D]` inputs.
    #[allow(clippy::too_many_arguments)]
    fn rocket_attention(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f64,
        softcap: Option<f32>,
        is_causal: bool,
    ) -> FloatTensor<Self>;
    /// Bidirectional windowed attention: position `t` attends to `j` iff
    /// `|t - j| <= window`. `window < 0` disables the mask (full bidirectional).
    #[allow(clippy::too_many_arguments)]
    fn rocket_attention_window(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f64,
        softcap: Option<f32>,
        window: i64,
    ) -> FloatTensor<Self>;
    /// Causal sliding-window attention (generation prefill): position `t`
    /// attends to `j` iff `t - window < j <= t`. `window < 0` = plain causal.
    #[allow(clippy::too_many_arguments)]
    fn rocket_attention_causal_window(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f64,
        softcap: Option<f32>,
        window: i64,
    ) -> FloatTensor<Self>;
    /// Chunked bidirectional band attention: query `q_start + i` attends to key
    /// `kv_start + j` iff `|(q_start + i) - (kv_start + j)| <= window` (`< 0` =
    /// no mask). `q` is `[1, n_q, H*D]`, `k`/`v` are `[1, n_kv_len, KV*D]`; the
    /// key window typically spans only the band around the query chunk.
    #[allow(clippy::too_many_arguments)]
    fn rocket_attention_window_block(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f64,
        softcap: Option<f32>,
        window: i64,
        q_start: i64,
        kv_start: i64,
    ) -> FloatTensor<Self>;
    /// Chunked causal attention: query `q_start + i` attends to key `kv_start + j`
    /// iff `kv_start + j <= q_start + i` and, when `window >= 0`,
    /// `q_start + i - window < kv_start + j`. `q` is `[1, n_q, H*D]`, `k`/`v` are
    /// `[1, n_kv_len, KV*D]`; `n_kv_len` is typically the visible key prefix, so
    /// the mask/score matrix stays `[n_q, n_kv_len]` instead of `[n, n]`.
    #[allow(clippy::too_many_arguments)]
    fn rocket_attention_causal_block(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f64,
        softcap: Option<f32>,
        window: i64,
        q_start: i64,
        kv_start: i64,
    ) -> FloatTensor<Self>;
    /// Register a decoder-block **plan**: the four resident projection weights of
    /// one pre-norm transformer block plus its four RMSNorm weights (`gamma`) and
    /// the block geometry, so one call runs the whole block
    /// (`rms_norm -> q|k|v -> qk-norm -> rope -> causal attention -> o ->
    ///  residual -> rms_norm -> gate|up -> silu*up -> down -> residual`).
    ///
    /// The plan is inference-only and lives for the process lifetime, like the
    /// weights it references (there is no drop op: an extension op must take a
    /// tensor argument to select a backend). The activations are f32: the plan
    /// replays the f32 body's per-op sequence with the same kernels, so a plan run
    /// is bit-identical to the equivalent series of individual ops.
    #[allow(clippy::too_many_arguments)]
    fn rocket_plan_register(
        input_norm: FloatTensor<Self>,
        post_norm: FloatTensor<Self>,
        q_norm: FloatTensor<Self>,
        k_norm: FloatTensor<Self>,
        qkv: u64,
        o: u64,
        gate_up: u64,
        down: u64,
        hidden: usize,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
        causal_chunk: usize,
        eps: f64,
    ) -> u64;
    /// Run one registered decoder block over `x` `[1, S, hidden]` (f32).
    /// `cos`/`sin` are the `[S, D/2]` RoPE rows for the block's positions; the
    /// plan covers a pass starting at position 0 (no cached K/V prefix).
    fn rocket_plan_run(
        x: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        plan: u64,
    ) -> FloatTensor<Self>;
    /// Register an **EmbeddingGemma 2 text-block** plan: the nine resident
    /// projection weights (q, k, v, o, gate, up, down, PLE gate, PLE projection),
    /// the seven RMSNorm gammas and the block's output scale, plus the block geometry.
    ///
    /// `ids` is `[9]` f32 carrying raw [`WeightId`] values (Burn has no
    /// tensor-of-handles, and the op arity is already at the extension limit);
    /// `params` is `[5*hidden + 2*head_dim + 1]` f32 in the order
    /// `input_norm | post_attn_norm | q_norm | k_norm | pre_ffn_norm |
    /// post_ffn_norm | post_ple_norm | output_scale` (the checkpoint's
    /// `layer_scalar` weight). `window`/`sliding` describe
    /// the layer's bidirectional band. `rocket_gemma_plan_run` replays
    /// `TextLayer::forward` with the same kernels (GELU, not SiLU; the PLE adapter
    /// included), so a plan run is bit-identical to the per-op sequence.
    #[allow(clippy::too_many_arguments)]
    fn rocket_gemma_plan_register(
        ids: FloatTensor<Self>,
        params: FloatTensor<Self>,
        hidden: usize,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
        ple_dim: usize,
        window: usize,
        sliding: usize,
        eps: f64,
    ) -> u64;
    /// Run one registered EmbeddingGemma 2 text block over `x` `[1, S, hidden]`
    /// (f32) with its per-layer input `ple_i` `[1, S, ple_dim]`; `cos`/`sin` are
    /// the `[S, D/2]` RoPE rows. `chunk` is the query-chunk width of the
    /// bidirectional attention (the model's `--attn-chunk`, per run: `s > chunk`
    /// attends per query chunk exactly as `TextAttention::forward` does).
    fn rocket_gemma_plan_run(
        x: FloatTensor<Self>,
        ple_i: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        chunk: usize,
        plan: u64,
    ) -> FloatTensor<Self>;
    /// Register an **EmbeddingGemma 2 vision-tower block** plan: the seven
    /// resident projection weights, the six RMSNorm gammas, plus the block
    /// geometry.
    ///
    /// `ids` is `[7]` f32 carrying raw [`WeightId`] values in the order
    /// `qkv_fused, q, k, v, o, gate_up, down`; `0` marks an absent slot, so the
    /// tower's fused q|k|v pack and its per-projection form both register.
    /// `params` is `[4*hidden + 2*head_dim]` f32 in the order
    /// `input_norm | post_attn_norm | pre_ffn_norm | post_ffn_norm | q_norm |
    /// k_norm`. `rocket_vision_plan_run` replays `VisionLayer::forward` with the
    /// same kernels (axial 2-D RoPE, unmasked attention at scale 1.0, a fused
    /// gate|up GELU MLP), so a plan run is bit-identical to the per-op sequence.
    #[allow(clippy::too_many_arguments)]
    fn rocket_vision_plan_register(
        ids: FloatTensor<Self>,
        params: FloatTensor<Self>,
        hidden: usize,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
        eps: f64,
    ) -> u64;
    /// Run one registered vision block over `x` `[1, P, hidden]` (f32) with its
    /// axial RoPE tables `rope` `[4, P, head_dim/4]` (cos_x | sin_x | cos_y |
    /// sin_y). The tower runs the whole patch sequence in one call (no chunks, no
    /// mask, no prefix).
    fn rocket_vision_plan_run(
        x: FloatTensor<Self>,
        rope: FloatTensor<Self>,
        plan: u64,
    ) -> FloatTensor<Self>;

    /// Register a **Gemma 4 E4B decoder-block** plan. `ids` is `[10]` f32 raw
    /// weight ids: `qkv_fused, q, k, v, o, gate, up, down, ple_gate,
    /// ple_projection` (`0` = absent). A KV-shared layer passes `q` and zeros for
    /// `qkv_fused`/`k`/`v`; it reads the source layer's K/V through the run's
    /// prefix. `params` is the same `[5*hidden + 2*head_dim + 1]` layout as the
    /// EmbeddingGemma text plan. `sliding` selects a causal window of `window`
    /// rows; otherwise attention is dense causal.
    #[allow(clippy::too_many_arguments)]
    fn rocket_gemma4_plan_register(
        ids: FloatTensor<Self>,
        params: FloatTensor<Self>,
        hidden: usize,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
        ple_dim: usize,
        window: usize,
        sliding: usize,
        eps: f64,
    ) -> u64;

    /// Run one Gemma 4 block over `x` `[1, S, hidden]` with its PLE input. `cos`
    /// and `sin` are `[S, D/2]`. `prefix` is `[2, rows, kv_heads*head_dim]`
    /// (`k` then `v`; `rows = 0` for a cold pass); `pos0` is the absolute
    /// position of the first query row. The returned tensor is
    /// `[1, S, hidden + 2*kv_heads*head_dim]`: the block output followed by the
    /// new K/V rows per token (zero for a query-only shared layer).
    #[allow(clippy::too_many_arguments)]
    fn rocket_gemma4_plan_run(
        x: FloatTensor<Self>,
        ple_i: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        prefix: FloatTensor<Self>,
        chunk: usize,
        pos0: usize,
        plan: u64,
    ) -> FloatTensor<Self>;
}

// ---------------------------------------------------------------------------
// Wall-time instrumentation (microseconds): our f32<->f16 conversion work vs the
// library call (host pack + NPU wait). Shared with the app's bench summary.
// ---------------------------------------------------------------------------

static T_CONVERT_US: AtomicU64 = AtomicU64::new(0);
static T_NPU_US: AtomicU64 = AtomicU64::new(0);
static NPU_CALLS: AtomicU64 = AtomicU64::new(0);
static PLAN_CALLS: AtomicU64 = AtomicU64::new(0);
static PLAN_VALUES: AtomicU64 = AtomicU64::new(0);
static GEMMA_PLAN_CALLS: AtomicU64 = AtomicU64::new(0);
static GEMMA_PLAN_VALUES: AtomicU64 = AtomicU64::new(0);
static VISION_PLAN_CALLS: AtomicU64 = AtomicU64::new(0);
static VISION_PLAN_VALUES: AtomicU64 = AtomicU64::new(0);
static GEMMA4_PLAN_CALLS: AtomicU64 = AtomicU64::new(0);
static GEMMA4_PLAN_VALUES: AtomicU64 = AtomicU64::new(0);

/// Accumulated NPU wall times.
#[derive(Debug, Clone, Copy)]
pub struct Stats {
    /// f32<->f16 conversion and layout work on the CPU side.
    pub convert_s: f64,
    /// Time inside driver calls.
    pub npu_s: f64,
    /// Number of NPU calls (matmuls + attention).
    pub calls: u64,
    /// Number of `rocket_plan_run` block calls (P1 plan seam, qwen3).
    pub plan_calls: u64,
    /// f32 activator elements the plan executor moved between its steps
    /// (a proxy for the host traffic the seam still pays).
    pub plan_values: u64,
    /// Number of `rocket_gemma_plan_run` block calls (P2 plan seam,
    /// EmbeddingGemma 2 text backbone).
    pub gemma_plan_calls: u64,
    /// f32 activator elements the Gemma plan executor moved between its steps.
    pub gemma_plan_values: u64,
    /// Number of `rocket_vision_plan_run` block calls (V1 plan seam,
    /// EmbeddingGemma 2 / Gemma 4 vision tower).
    pub vision_plan_calls: u64,
    /// f32 activator elements the vision plan executor moved between its steps.
    pub vision_plan_values: u64,
    /// Number of `rocket_gemma4_plan_run` block calls (Gemma 4 E4B NPU path).
    pub gemma4_plan_calls: u64,
    /// f32 activator elements the Gemma 4 plan executor moved between steps.
    pub gemma4_plan_values: u64,
}

/// `(convert_s, npu_s, calls)` accumulated since the last reset.
pub fn stats() -> Stats {
    Stats {
        convert_s: T_CONVERT_US.load(Ordering::Relaxed) as f64 / 1e6,
        npu_s: T_NPU_US.load(Ordering::Relaxed) as f64 / 1e6,
        calls: NPU_CALLS.load(Ordering::Relaxed),
        plan_calls: PLAN_CALLS.load(Ordering::Relaxed),
        plan_values: PLAN_VALUES.load(Ordering::Relaxed),
        gemma_plan_calls: GEMMA_PLAN_CALLS.load(Ordering::Relaxed),
        gemma_plan_values: GEMMA_PLAN_VALUES.load(Ordering::Relaxed),
        vision_plan_calls: VISION_PLAN_CALLS.load(Ordering::Relaxed),
        vision_plan_values: VISION_PLAN_VALUES.load(Ordering::Relaxed),
        gemma4_plan_calls: GEMMA4_PLAN_CALLS.load(Ordering::Relaxed),
        gemma4_plan_values: GEMMA4_PLAN_VALUES.load(Ordering::Relaxed),
    }
}

/// Reset the NPU wall-time counters.
pub fn stats_reset() {
    T_CONVERT_US.store(0, Ordering::Relaxed);
    T_NPU_US.store(0, Ordering::Relaxed);
    NPU_CALLS.store(0, Ordering::Relaxed);
    PLAN_CALLS.store(0, Ordering::Relaxed);
    PLAN_VALUES.store(0, Ordering::Relaxed);
    GEMMA_PLAN_CALLS.store(0, Ordering::Relaxed);
    GEMMA_PLAN_VALUES.store(0, Ordering::Relaxed);
    VISION_PLAN_CALLS.store(0, Ordering::Relaxed);
    VISION_PLAN_VALUES.store(0, Ordering::Relaxed);
    GEMMA4_PLAN_CALLS.store(0, Ordering::Relaxed);
    GEMMA4_PLAN_VALUES.store(0, Ordering::Relaxed);
}

/// Live scratch held by the global engine, or `None` before [`init`].
///
/// The per-shape matmul cache and attention scratch are the two length-scoped
/// allocations; this readout is what `ROCKET_MEM_LOG=1` prints per request.
pub fn mem_stats() -> Option<MemStats> {
    let mut guard = engine();
    let e = guard.as_mut()?;
    let mut stats = MemStats {
        weights_bytes: e.weights.values().map(|r| r.weight.bytes()).sum::<usize>()
            + e.qat_weights
                .values()
                .map(|r| r.weight.bytes())
                .sum::<usize>()
            + e.i8_weights
                .values()
                .map(|r| r.weight.bytes())
                .sum::<usize>()
            + e.qat4_weights
                .values()
                .map(|r| r.weight.bytes())
                .sum::<usize>(),
        ..MemStats::default()
    };
    let mm = e.ctx.mem_stats();
    stats.matmul_bo_bytes = mm.bo_bytes;
    stats.matmul_host_bytes = mm.host_bytes;
    stats.slots = mm
        .slots
        .into_iter()
        .map(|s| SlotMem {
            m: s.m,
            k: s.k,
            n: s.n,
            bo_bytes: s.bo_bytes,
            host_bytes: s.host_bytes,
        })
        .collect();
    if !e.fa.is_empty() {
        stats.attention_bo_bytes = e.fa.iter().map(|f| f.fa.mem_stats().bo_bytes).sum();
        stats.attention_host_bytes = e.fa.iter().map(|f| f.fa.mem_stats().host_bytes).sum();
        stats.attn_workers =
            e.fa.iter()
                .flat_map(|f| f.fa.mem_stats().workers)
                .map(|w| AttnMem {
                    tp: w.shape.0,
                    kn: w.shape.1,
                    tile: w.tile,
                    bo_bytes: w.bo_bytes,
                    host_bytes: w.host_bytes,
                })
                .collect();
    }
    Some(stats)
}

/// Drop matmul scratch sets from earlier requests, keeping the just-used set.
/// Called after a served request when `ROCKET_TRIM` is on.
pub fn trim_scratch() {
    let mut guard = engine();
    if let Some(e) = guard.as_mut() {
        e.ctx.trim_scratch();
        for fa in &mut e.fa {
            fa.fa.trim_scratch();
            fa.trim_host();
        }
    }
}

/// Drop every cached matmul scratch set (startup / low-memory reset).
pub fn clear_scratch() {
    let mut guard = engine();
    if let Some(e) = guard.as_mut() {
        e.ctx.clear_scratch();
        for fa in &mut e.fa {
            fa.fa.clear_scratch();
            fa.clear_host();
        }
    }
}

/// Drop cached scratch until the engine holds at most `budget` bytes across the
/// matmul and attention caches (BO and host combined; resident weights are not
/// part of it).
///
/// Runs the steady-state trim first (keep the just-finished request's set), then
/// evicts the oldest matmul shapes and, when they still do not fit, clears the
/// attention geometries. A finished request that alone exceeds the budget is
/// therefore evicted too — the next request reallocates and re-zeroes its scratch.
/// Integer overflow is not a concern: `budget` comes from MiB and the totals are
/// far below `usize::MAX`.
pub fn trim_scratch_to(budget: usize) {
    let mut guard = engine();
    if let Some(e) = guard.as_mut() {
        e.ctx.trim_scratch();
        for fa in &mut e.fa {
            fa.fa.trim_scratch();
            fa.trim_host();
        }
        e.ctx.trim_to_budget(budget);
        let mut left = budget.saturating_sub(e.ctx.scratch_bytes());
        for fa in &mut e.fa {
            let used = fa.bytes();
            if used > left {
                fa.fa.clear_scratch();
                fa.clear_host();
            } else {
                left -= used;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Global engine: one NPU context, the resident weights and the attention
// scratch/fa context. The driver contexts are not thread-safe, so every op
// goes through this mutex.
// ---------------------------------------------------------------------------

/// M warm-up row count at pack time; with canonical tiling the resident weights
/// are reused for any M (>= 4).
const PACK_M: usize = 512;

/// Padding floor for the M dimension in *legacy* tiling mode (canonical tiling
/// off): resident weights are packed for the M >= 256 tiling and cannot serve
/// smaller matmuls directly. Canonical mode pads only to the M % 4 alignment.
const MIN_M: usize = 256;

/// Row chunks above this size are split into separate NPU matmuls: the per-call
/// scratch grows with M and a ~30k-row activation needs ~200 MB of input BOs,
/// enough to fail with `ROCKET_E_NOMEM` under memory pressure. Rows are
/// independent, so chunking changes no result. `ROCKET_MATMUL_CHUNK_M` overrides
/// the default (0 disables chunking).
const MATMUL_CHUNK_M: usize = 8192;

fn matmul_chunk_m() -> usize {
    static OVERRIDE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("ROCKET_MATMUL_CHUNK_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(MATMUL_CHUNK_M)
    })
}

/// Abort the current op with a structured payload: the default panic hook would
/// print a bare `Box<dyn Any>`, so log the detail first.
fn op_failure(op: &'static str, rc: i32, m: usize, k: usize, n: usize) -> ! {
    eprintln!("burn-rocket: {op} failed: rc={rc} m={m} k={k} n={n}");
    std::panic::panic_any(OpFailure {
        error: Error { op, rc },
        m,
        k,
        n,
    })
}

struct Resident {
    weight: RocketWeight,
    k: usize,
    n: usize,
}

/// One qwen3 decoder block registered by [`RocketOps::rocket_plan_register`].
///
/// The block itself (activations, norms, weights, the attention schedule) is the
/// driver's [`rocket_npu::plan::BlockPlan`], replayed through this crate's
/// [`EngineOps`] with the same kernels the individual ops use, so a plan run is
/// bit-identical to the equivalent per-op sequence. The plan keeps the causal
/// chunk width it was registered for, because `rocket_plan_run` carries none.
#[derive(Clone, Debug)]
struct Plan {
    block: BlockPlan,
    causal_chunk: usize,
}

/// A native bf16 weight held on the host. The library's bf16 matmul has no
/// resident-weight variant and takes f32 operands, so the weight stays in its
/// model-native bf16 bytes and is converted into an f32 scratch per call.
struct Bf16Resident {
    data: Vec<bf16>, // [N, K] row-major
    k: usize,
    n: usize,
}

/// A resident group-wise int8 weight plus the host-side weight scales the
/// per-call API needs (`[N, K/group]`).
struct I8Resident {
    weight: RocketI8Weight,
    k: usize,
    n: usize,
    group: usize,
    b_scale: Vec<f32>,
}

/// A resident per-channel int8 weight from a QAT checkpoint: the codes live in
/// NPU BOs; the per-channel weight scales and the calibrated static activation
/// scales (`input_activation_scale` / `output_activation_scale`, 0 = none) stay
/// host-side for the epilogue.
struct QatResident {
    weight: RocketI8Weight,
    k: usize,
    n: usize,
    w_scale: Vec<f32>,
    in_scale: f32,
    out_scale: f32,
    /// Host copy of the codes, kept only under `ROCKET_QAT_CHECK=1` (debug).
    check: Option<(Vec<i8>, std::sync::atomic::AtomicUsize)>,
}

/// A resident per-channel int4 weight of a 2/4-bit QAT linear. The weight
/// codes are exact int4 values; the activation is split into two exact int4
/// digits at call time (w4a8).
struct Qat4Resident {
    weight: rocket_npu::matmul::I4Weight,
    k: usize,
    n: usize,
    w_scale: Vec<f32>,
    in_scale: f32,
    out_scale: f32,
    /// `sum_k code[n, k]`, the bias term of the two-digit activation split.
    col_sum: Vec<i32>,
}

struct FaState {
    fa: RocketFaCtx,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    /// Query length the buffers/masks are currently sized for.
    n: usize,
    /// KV length the buffers are currently sized for (`== n` for the
    /// full-sequence mask modes).
    n_k: usize,
    mask: Vec<f16>, // [n][n] additive: 0 for j<=t, -inf otherwise
    /// Cached bidirectional band mask for the current `n` (`usize::MAX` = none).
    win: usize,
    win_mask: Vec<f16>, // [n][n] additive: 0 for |t-j|<=win, -inf otherwise
    /// Cached causal sliding-window mask for the current `n`.
    cw: usize,
    cw_mask: Vec<f16>, // [n][n] additive: 0 for t-w<j<=t, -inf otherwise
    /// Cached query-chunk band mask key: `(n_q, n_kv_len, window, q0 - k0)`.
    wb: Option<(usize, usize, usize, usize)>,
    wb_mask: Vec<f16>, // [n_q][n_kv_len] block band mask
    /// Cached query-chunk causal mask key:
    /// `(n_q, n_kv_len, window, q0 - k0)`; the predicate is translation
    /// invariant, so a chunk run rebuilds it only when the key length or the
    /// offset changes (first / interior / last chunk).
    cb: Option<(usize, usize, Option<usize>, isize)>,
    cb_mask: Vec<f16>, // [n_q][n_kv_len] block causal (window) mask
    q: Vec<f16>,       // [n_head][n][head_dim]
    k: Vec<f16>,       // [n_kv_heads][n_k][head_dim]
    v: Vec<f16>,       // [n_kv_heads][head_dim][n_k]  (per-head transposed)
    out: Vec<f16>,     // [n_head][n][head_dim]
}

/// A model can alternate two attention geometries (EmbeddingGemma 2's sliding
/// and full layers differ in head_dim and KV heads). Keeping one context per
/// geometry avoids reopening the worker fds and discarding the scratch every
/// layer.
const MAX_FA_GEOMETRIES: usize = 4;

impl FaState {
    fn new(fa: RocketFaCtx, n_head: usize, n_kv: usize, head_dim: usize) -> Self {
        FaState {
            fa,
            n_head,
            n_kv,
            head_dim,
            n: 0,
            n_k: 0,
            mask: Vec::new(),
            win: usize::MAX,
            win_mask: Vec::new(),
            cw: usize::MAX,
            cw_mask: Vec::new(),
            wb: None,
            wb_mask: Vec::new(),
            cb: None,
            cb_mask: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            out: Vec::new(),
        }
    }

    /// Release the host q/k/v/out capacity a much larger request left behind (the
    /// same 4x rule the driver's scratch uses: a steady request stream never
    /// reallocates, one long request followed by short ones returns the memory).
    /// The buffers grow/shrink to the live shape per call, so trimming them to the
    /// last request's size is safe.
    fn trim_host(&mut self) {
        let need_q = self.n_head * self.n * self.head_dim;
        let need_k = self.n_kv * self.n_k * self.head_dim;
        for (buf, need) in [
            (&mut self.q, need_q),
            (&mut self.k, need_k),
            (&mut self.v, need_k),
            (&mut self.out, need_q),
        ] {
            if buf.len() > need {
                buf.truncate(need);
            }
            if buf.capacity() > need.saturating_mul(4).max(1024) {
                buf.shrink_to(need);
            }
        }
    }

    /// Drop the host matrices and every cached mask, and force the next call to
    /// rebuild them (`n = 0` takes the resize branch). The driver-side BOs are
    /// released separately through [`RocketFaCtx::clear_scratch`].
    fn clear_host(&mut self) {
        self.n = 0;
        self.n_k = 0;
        self.mask = Vec::new();
        self.win = usize::MAX;
        self.win_mask = Vec::new();
        self.cw = usize::MAX;
        self.cw_mask = Vec::new();
        self.wb = None;
        self.wb_mask = Vec::new();
        self.cb = None;
        self.cb_mask = Vec::new();
        self.q = Vec::new();
        self.k = Vec::new();
        self.v = Vec::new();
        self.out = Vec::new();
    }

    /// Live bytes of this geometry: the driver's BOs and worker host scratch (from
    /// its own mem stats) plus the host q/k/v/out and the cached masks.
    fn bytes(&self) -> usize {
        let m = self.fa.mem_stats();
        let host = self.q.capacity()
            + self.k.capacity()
            + self.v.capacity()
            + self.out.capacity()
            + self.mask.capacity()
            + self.win_mask.capacity()
            + self.cw_mask.capacity()
            + self.wb_mask.capacity()
            + self.cb_mask.capacity();
        m.bo_bytes + m.host_bytes + host * std::mem::size_of::<f16>()
    }
}

struct Engine {
    threads: usize,
    ctx: RocketCtx,
    /// One attention context per geometry (see [`MAX_FA_GEOMETRIES`]).
    fa: Vec<FaState>,
    weights: HashMap<u64, Resident>,
    /// Native bf16 weights (host-side; the bf16 stream re-packs per call).
    bf16_weights: HashMap<u64, Bf16Resident>,
    /// Streaming bf16 context, created lazily at the first bf16 matmul.
    bf16: Option<RocketBf16Stream>,
    /// Resident int8 weights (the context is created lazily at the first int8
    /// pack; it owns its own worker fds).
    i8_ctx: Option<RocketI8Ctx>,
    i8_weights: HashMap<u64, I8Resident>,
    /// Resident per-channel int8 weights of QAT checkpoints (share `i8_ctx`).
    qat_weights: HashMap<u64, QatResident>,
    /// Resident per-channel int4 weights of QAT checkpoints (2/4-bit source).
    qat4_ctx: Option<rocket_npu::matmul::I4Context>,
    qat4_weights: HashMap<u64, Qat4Resident>,
    /// Registered decoder-block plans (see [`RocketOps::rocket_plan_register`]).
    plans: HashMap<u64, Plan>,
    /// Registered EmbeddingGemma 2 text-block plans (see
    /// [`RocketOps::rocket_gemma_plan_register`]); a separate id space from
    /// `plans`, so a qwen3 plan id can never be mistaken for a Gemma one.
    gemma_plans: HashMap<u64, BlockPlan>,
    /// Registered EmbeddingGemma 2 vision-tower block plans (see
    /// [`RocketOps::rocket_vision_plan_register`]); a third id space, so neither
    /// a qwen3 nor a Gemma text plan id can be mistaken for a tower one.
    vision_plans: HashMap<u64, BlockPlan>,
    /// Registered Gemma 4 decoder-block plans (QAT E4B): causal or sliding,
    /// query-only for KV-shared layers, and returning their new K/V rows.
    gemma4_plans: HashMap<u64, BlockPlan>,
    next_id: u64,
    next_plan: u64,
    next_gemma_plan: u64,
    next_vision_plan: u64,
    next_gemma4_plan: u64,
}

// SAFETY: the legacy C contexts were not thread-safe and were deliberately not
// `Send`; the engine is only ever touched while holding `ENGINE`'s mutex, which
// serializes every access. This mirrors the previous per-model `unsafe impl
// Send + Sync` justification.
unsafe impl Send for Engine {}

static ENGINE: Mutex<Option<Engine>> = Mutex::new(None);

fn engine() -> MutexGuard<'static, Option<Engine>> {
    // A panic inside an op poisons the mutex; the engine itself stays usable.
    ENGINE.lock().unwrap_or_else(PoisonError::into_inner)
}

fn with_engine<R>(f: impl FnOnce(&mut Engine) -> R) -> R {
    let mut guard = engine();
    let e = guard.as_mut().expect("rocket::init() has not been called");
    f(e)
}

/// Create the global NPU context with `threads` worker threads. Must be called
/// once before any of the [`pack`]/[`matmul`]/[`attention`] helpers; later
/// calls are no-ops.
pub fn init(threads: usize) -> Result<(), Error> {
    let mut guard = engine();
    if guard.is_some() {
        return Ok(());
    }
    let ctx = RocketCtx::new(threads)?;
    *guard = Some(Engine {
        threads,
        ctx,
        fa: Vec::new(),
        weights: HashMap::new(),
        bf16_weights: HashMap::new(),
        bf16: None,
        i8_ctx: None,
        i8_weights: HashMap::new(),
        qat_weights: HashMap::new(),
        qat4_ctx: None,
        qat4_weights: HashMap::new(),
        plans: HashMap::new(),
        gemma_plans: HashMap::new(),
        vision_plans: HashMap::new(),
        gemma4_plans: HashMap::new(),
        next_id: 1,
        next_plan: 1,
        next_gemma_plan: 1,
        next_vision_plan: 1,
        next_gemma4_plan: 1,
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// Op implementations (concrete `Flex` backend)
// ---------------------------------------------------------------------------

impl RocketOps for Flex {
    fn rocket_pack(t: FloatTensor<Self>) -> u64 {
        pack_one(t, "weight")
    }

    fn rocket_pack2(a: FloatTensor<Self>, b: FloatTensor<Self>) -> u64 {
        pack_many(vec![a, b], "fused weight")
    }

    fn rocket_pack3(a: FloatTensor<Self>, b: FloatTensor<Self>, c: FloatTensor<Self>) -> u64 {
        pack_many(vec![a, b, c], "fused weight")
    }

    fn rocket_pack_i8(t: FloatTensor<Self>, group: usize) -> u64 {
        pack_i8_one(t, group)
    }

    fn rocket_gelu_mul(a: FloatTensor<Self>, b: FloatTensor<Self>) -> FloatTensor<Self> {
        gelu_mul_impl(a, b)
    }

    fn rocket_silu_mul(a: FloatTensor<Self>, b: FloatTensor<Self>) -> FloatTensor<Self> {
        silu_mul_impl(a, b)
    }

    fn rocket_rms_norm(x: FloatTensor<Self>, w: FloatTensor<Self>, eps: f64) -> FloatTensor<Self> {
        rms_norm_impl(x, w, eps)
    }

    fn rocket_rms_norm_noscale(x: FloatTensor<Self>, eps: f64) -> FloatTensor<Self> {
        rms_norm_noscale_impl(x, eps)
    }

    fn rocket_rope(
        x: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        rope_impl(x, cos, sin)
    }

    fn rocket_matmul(x: FloatTensor<Self>, id: u64) -> FloatTensor<Self> {
        matmul_impl(x, id)
    }

    #[allow(clippy::too_many_arguments)]
    fn rocket_attention(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f64,
        softcap: Option<f32>,
        is_causal: bool,
    ) -> FloatTensor<Self> {
        attention_impl(
            q,
            k,
            v,
            n_head,
            n_kv_heads,
            head_dim,
            scale,
            softcap,
            if is_causal {
                MaskMode::Causal
            } else {
                MaskMode::None
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn rocket_attention_window(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f64,
        softcap: Option<f32>,
        window: i64,
    ) -> FloatTensor<Self> {
        let mode = if window < 0 {
            MaskMode::None
        } else {
            MaskMode::Window(window as usize)
        };
        attention_impl(q, k, v, n_head, n_kv_heads, head_dim, scale, softcap, mode)
    }

    #[allow(clippy::too_many_arguments)]
    fn rocket_attention_causal_window(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f64,
        softcap: Option<f32>,
        window: i64,
    ) -> FloatTensor<Self> {
        let mode = if window < 0 {
            MaskMode::Causal
        } else {
            MaskMode::CausalWindow(window as usize)
        };
        attention_impl(q, k, v, n_head, n_kv_heads, head_dim, scale, softcap, mode)
    }

    #[allow(clippy::too_many_arguments)]
    fn rocket_attention_window_block(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f64,
        softcap: Option<f32>,
        window: i64,
        q_start: i64,
        kv_start: i64,
    ) -> FloatTensor<Self> {
        let mode = if window < 0 {
            MaskMode::NoneBlock
        } else {
            MaskMode::WindowBlock {
                window: window as usize,
                q0: q_start.max(0) as usize,
                k0: kv_start.max(0) as usize,
            }
        };
        attention_impl(q, k, v, n_head, n_kv_heads, head_dim, scale, softcap, mode)
    }

    #[allow(clippy::too_many_arguments)]
    fn rocket_attention_causal_block(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f64,
        softcap: Option<f32>,
        window: i64,
        q_start: i64,
        kv_start: i64,
    ) -> FloatTensor<Self> {
        attention_impl(
            q,
            k,
            v,
            n_head,
            n_kv_heads,
            head_dim,
            scale,
            softcap,
            MaskMode::CausalBlock {
                window: (window >= 0).then_some(window as usize),
                q0: q_start.max(0) as usize,
                k0: kv_start.max(0) as usize,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn rocket_plan_register(
        input_norm: FloatTensor<Self>,
        post_norm: FloatTensor<Self>,
        q_norm: FloatTensor<Self>,
        k_norm: FloatTensor<Self>,
        qkv: u64,
        o: u64,
        gate_up: u64,
        down: u64,
        hidden: usize,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
        causal_chunk: usize,
        eps: f64,
    ) -> u64 {
        plan_register_impl(
            input_norm,
            post_norm,
            q_norm,
            k_norm,
            qkv,
            o,
            gate_up,
            down,
            hidden,
            n_head,
            n_kv_heads,
            head_dim,
            intermediate,
            causal_chunk,
            eps,
        )
    }

    fn rocket_plan_run(
        x: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        plan: u64,
    ) -> FloatTensor<Self> {
        plan_run_impl(x, cos, sin, plan)
    }

    #[allow(clippy::too_many_arguments)]
    fn rocket_gemma_plan_register(
        ids: FloatTensor<Self>,
        params: FloatTensor<Self>,
        hidden: usize,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
        ple_dim: usize,
        window: usize,
        sliding: usize,
        eps: f64,
    ) -> u64 {
        gemma_plan_register_impl(
            ids,
            params,
            hidden,
            n_head,
            n_kv_heads,
            head_dim,
            intermediate,
            ple_dim,
            window,
            sliding,
            eps,
        )
    }

    fn rocket_gemma_plan_run(
        x: FloatTensor<Self>,
        ple_i: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        chunk: usize,
        plan: u64,
    ) -> FloatTensor<Self> {
        gemma_plan_run_impl(x, ple_i, cos, sin, chunk, plan)
    }

    #[allow(clippy::too_many_arguments)]
    fn rocket_vision_plan_register(
        ids: FloatTensor<Self>,
        params: FloatTensor<Self>,
        hidden: usize,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
        eps: f64,
    ) -> u64 {
        vision_plan_register_impl(
            ids,
            params,
            hidden,
            n_head,
            n_kv_heads,
            head_dim,
            intermediate,
            eps,
        )
    }

    fn rocket_vision_plan_run(
        x: FloatTensor<Self>,
        rope: FloatTensor<Self>,
        plan: u64,
    ) -> FloatTensor<Self> {
        vision_plan_run_impl(x, rope, plan)
    }

    #[allow(clippy::too_many_arguments)]
    fn rocket_gemma4_plan_register(
        ids: FloatTensor<Self>,
        params: FloatTensor<Self>,
        hidden: usize,
        n_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
        ple_dim: usize,
        window: usize,
        sliding: usize,
        eps: f64,
    ) -> u64 {
        gemma4_plan_register_impl(
            ids,
            params,
            hidden,
            n_head,
            n_kv_heads,
            head_dim,
            intermediate,
            ple_dim,
            window,
            sliding,
            eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn rocket_gemma4_plan_run(
        x: FloatTensor<Self>,
        ple_i: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        prefix: FloatTensor<Self>,
        chunk: usize,
        pos0: usize,
        plan: u64,
    ) -> FloatTensor<Self> {
        gemma4_plan_run_impl(x, ple_i, cos, sin, prefix, chunk, pos0, plan)
    }
}

/// `t` is a `[N, K]` f32 or f16 tensor; returns `(k, n, row-major [N, K] fp16)`.
fn to_host(t: FlexTensor, what: &str) -> (usize, usize, Vec<f16>) {
    let dtype = t.dtype();
    let [n, k] = t.shape().dims::<2>();
    match dtype {
        DType::F32 => {
            let values: Vec<f32> = t
                .into_data()
                .try_to_vec()
                .unwrap_or_else(|e| panic!("{what}: expected f32 data ({e})"));
            (k, n, f32_to_f16_par(&values))
        }
        DType::F16 => {
            let values: Vec<f16> = t
                .into_data()
                .try_to_vec()
                .unwrap_or_else(|e| panic!("{what}: expected f16 data ({e})"));
            (k, n, values)
        }
        other => panic!("{what}: unsupported weight dtype {other:?} (f32/f16/bf16)"),
    }
}

/// `t` is a `[N, K]` bf16 tensor; returns `(k, n, row-major [N, K] bf16)`.
fn to_host_bf16(t: FlexTensor, what: &str) -> (usize, usize, Vec<bf16>) {
    assert_eq!(t.dtype(), DType::BF16, "{what}: expected bf16 weights");
    let [n, k] = t.shape().dims::<2>();
    let values: Vec<bf16> = t
        .into_data()
        .try_to_vec()
        .unwrap_or_else(|e| panic!("{what}: expected bf16 data ({e})"));
    (k, n, values)
}

/// Whether bf16 weights use the library's bf16 streaming path (`ROCKET_BF16_STREAM=1`)
/// instead of packing into the resident fp16 path.
///
/// The C library has no resident bf16 weight (the driver's `Bf16Context` extension is
/// not wired into this Burn extension yet), and its bf16 stream re-packs A and B
/// on every call (measured 26-30% slower end-to-end on the board), while bf16's
/// device math ties fp16. Packing bf16 -> f16 is exact for in-range values and
/// keeps the resident weights, so it is the default; the env var selects the
/// library-truth bf16 path for A/B.
fn bf16_stream_enabled() -> bool {
    static STREAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STREAM.get_or_init(|| std::env::var("ROCKET_BF16_STREAM").is_ok_and(|v| v != "0"))
}

/// Whether bf16 weights are routed to the library's bf16 streaming path
/// (`ROCKET_BF16_STREAM=1`) rather than packed into resident fp16 weights. The
/// loaders print the active mode; the env var is read once per process.
pub fn bf16_stream_mode() -> bool {
    bf16_stream_enabled()
}

/// bf16 -> f16 (exact for bf16 values inside f16's range), rayon-chunked.
fn bf16_to_f16_par(src: &[bf16]) -> Vec<f16> {
    use rayon::prelude::*;
    const CHUNK: usize = 8192;
    let mut out = vec![f16::ZERO; src.len()];
    out.par_chunks_mut(CHUNK)
        .zip(src.par_chunks(CHUNK))
        .for_each(|(o, s)| {
            for (d, &x) in o.iter_mut().zip(s) {
                *d = f16::from_f32(x.to_f32());
            }
        });
    out
}

/// Pack one `[N, K]` f16 weight into resident NPU memory.
fn pack_resident(k: usize, n: usize, b: Vec<f16>) -> u64 {
    with_engine(|e| {
        let weight = e
            .ctx
            .pack_weight(PACK_M, k, n, &b)
            .unwrap_or_else(|err| op_failure("rocket_weights_pack", err.rc, PACK_M, k, n));
        let id = e.next_id;
        e.next_id += 1;
        e.weights.insert(id, Resident { weight, k, n });
        id
    })
}

/// Keep one bf16 weight on the host (the `ROCKET_BF16_STREAM=1` route).
fn pack_bf16_host(k: usize, n: usize, data: Vec<bf16>) -> u64 {
    with_engine(|e| {
        let id = e.next_id;
        e.next_id += 1;
        e.bf16_weights.insert(id, Bf16Resident { data, k, n });
        id
    })
}

/// Pack a group of `[N_i, K]` f16 weights as one segmented resident weight
/// (concatenated along N; the caller does not materialize the concatenation).
fn pack_seg(hosts: Vec<(usize, usize, Vec<f16>)>, what: &str) -> u64 {
    let k = hosts[0].0;
    assert!(
        hosts.iter().all(|(kk, _, _)| *kk == k),
        "{what}: all parts must share K"
    );
    let bufs: Vec<&[f16]> = hosts.iter().map(|(_, _, b)| b.as_slice()).collect();
    let n: usize = hosts.iter().map(|(_, n, _)| *n).sum();
    with_engine(|e| {
        let weight = e
            .ctx
            .pack_weight_seg(PACK_M, k, &bufs)
            .unwrap_or_else(|err| op_failure("rocket_weights_pack_seg", err.rc, PACK_M, k, n));
        let id = e.next_id;
        e.next_id += 1;
        e.weights.insert(id, Resident { weight, k, n });
        id
    })
}

fn pack_one(t: FlexTensor, what: &str) -> u64 {
    match t.dtype() {
        DType::F32 | DType::F16 => {
            let (k, n, b) = to_host(t, what);
            pack_resident(k, n, b)
        }
        DType::BF16 => {
            let (k, n, data) = to_host_bf16(t, what);
            if bf16_stream_enabled() {
                pack_bf16_host(k, n, data)
            } else {
                pack_resident(k, n, bf16_to_f16_par(&data))
            }
        }
        other => panic!("{what}: unsupported weight dtype {other:?} (f32/f16/bf16)"),
    }
}

/// Fused groups: every part is `[N_i, K]` with a shared `K`; the weight is the
/// concatenation along N, so one matmul produces all outputs. f32/f16 parts pack
/// a segmented resident fp16 weight (no concat materialized); bf16 parts convert
/// to f16 and pack the same way, or stay host-native under `ROCKET_BF16_STREAM=1`
/// (the bf16 API takes one B buffer, so the concat is materialized host-side).
fn pack_many(parts: Vec<FlexTensor>, what: &str) -> u64 {
    let dtype = parts[0].dtype();
    assert!(
        parts.iter().all(|p| p.dtype() == dtype),
        "{what}: all parts must share a dtype"
    );
    match dtype {
        DType::F32 | DType::F16 => {
            let hosts: Vec<(usize, usize, Vec<f16>)> =
                parts.into_iter().map(|p| to_host(p, what)).collect();
            pack_seg(hosts, what)
        }
        DType::BF16 => {
            let hosts: Vec<(usize, usize, Vec<bf16>)> =
                parts.into_iter().map(|p| to_host_bf16(p, what)).collect();
            let k = hosts[0].0;
            assert!(
                hosts.iter().all(|(kk, _, _)| *kk == k),
                "{what}: all parts must share K"
            );
            let n: usize = hosts.iter().map(|(_, n, _)| *n).sum();
            if bf16_stream_enabled() {
                let mut data: Vec<bf16> = Vec::with_capacity(n * k);
                for (_, _, b) in hosts {
                    data.extend_from_slice(&b);
                }
                pack_bf16_host(k, n, data)
            } else {
                let parts: Vec<(usize, usize, Vec<f16>)> = hosts
                    .into_iter()
                    .map(|(kk, nn, b)| (kk, nn, bf16_to_f16_par(&b)))
                    .collect();
                pack_seg(parts, what)
            }
        }
        other => panic!("{what}: unsupported weight dtype {other:?} (f32/f16/bf16)"),
    }
}

/// Pack one `[N, K]` f32/bf16 weight as a resident group-wise int8 weight: the
/// codes are quantized host-side (symmetric `max/127` per K-group) and scattered
/// into NPU BOs once; the weight scales stay host-side for the per-call dequant.
fn pack_i8_one(t: FlexTensor, group: usize) -> u64 {
    let dtype = t.dtype();
    assert!(
        matches!(dtype, DType::F32 | DType::F16 | DType::BF16),
        "the int8 path needs f32, f16 or bf16 weights (got {dtype:?})"
    );
    let [n, k] = t.shape().dims::<2>();
    assert!(
        group > 0 && group.is_multiple_of(32) && k.is_multiple_of(group),
        "int8 group {group} must be a positive multiple of 32 dividing K={k}"
    );
    assert_eq!(k % 32, 0, "the int8 path needs K % 32 == 0 (K={k})");
    assert_eq!(n % 32, 0, "the int8 path needs N % 32 == 0 (N={n})");
    let values: Vec<f32> = match dtype {
        DType::F32 => t
            .into_data()
            .try_to_vec()
            .expect("the NPU path needs f32 weights"),
        DType::F16 => {
            let v: Vec<f16> = t
                .into_data()
                .try_to_vec()
                .expect("the NPU path needs f16 weights");
            v.into_iter().map(f16::to_f32).collect()
        }
        DType::BF16 => {
            let v: Vec<bf16> = t
                .into_data()
                .try_to_vec()
                .expect("the NPU path needs bf16 weights");
            v.into_iter().map(bf16::to_f32).collect()
        }
        _ => unreachable!(),
    };
    let (q, b_scale) = quantize_i8_weight(&values, n, k, group);
    with_engine(|e| {
        let threads = e.threads;
        let ctx = e.i8_ctx.get_or_insert_with(|| {
            RocketI8Ctx::new(threads)
                .unwrap_or_else(|err| op_failure("rocket_i8_ctx_create", err.rc, 0, k, n))
        });
        let weight = ctx
            .pack_weight_gw(PACK_M, k, n, &q, group)
            .unwrap_or_else(|err| op_failure("rocket_i8_weights_pack_gw", err.rc, PACK_M, k, n));
        let id = e.next_id;
        e.next_id += 1;
        e.i8_weights.insert(
            id,
            I8Resident {
                weight,
                k,
                n,
                group,
                b_scale,
            },
        );
        id
    })
}

/// Quantize a `[N, K]` f32 weight into symmetric per-K-group int8 codes; returns
/// `(codes, scales [N, K/group])`, rayon-parallel over output channels.
fn quantize_i8_weight(values: &[f32], n: usize, k: usize, group: usize) -> (Vec<i8>, Vec<f32>) {
    use rayon::prelude::*;

    let n_groups = k / group;
    let mut q = vec![0i8; n * k];
    let mut scales = vec![0f32; n * n_groups];
    q.par_chunks_mut(k)
        .zip(scales.par_chunks_mut(n_groups))
        .zip(values.par_chunks(k))
        .for_each(|((qrow, srow), xrow)| super::host::quantize_row_groups(xrow, qrow, srow, group));
    (q, scales)
}

/// Quantize `m` rows of `k` f32 values into int8 with per-row per-group scales;
/// the tail is padded to `M % 4 == 0` (zero codes, scales 1), because the int8
/// resident path has no `M == 1` pad and requires `M % 4 == 0`.
fn quantize_i8_rows(values: &[f32], m: usize, k: usize, group: usize) -> (Vec<i8>, Vec<f32>) {
    use rayon::prelude::*;

    let n_groups = k / group;
    let m4 = m.div_ceil(4) * 4;
    let mut q = vec![0i8; m4 * k];
    let mut scales = vec![1.0f32; m4 * n_groups];
    q.par_chunks_mut(k)
        .zip(scales.par_chunks_mut(n_groups))
        .zip(values.par_chunks(k))
        .for_each(|((qrow, srow), xrow)| super::host::quantize_row_groups(xrow, qrow, srow, group));
    (q, scales)
}

/// `t` must be f32 or bf16; returns its shape and f32 values.
fn to_host_f32(t: FlexTensor, what: &str) -> (Vec<usize>, Vec<f32>) {
    let dims: Vec<usize> = t.shape().into();
    let values = read_floats_f32(t, what);
    (dims, values)
}

/// Build a float tensor from f32 values in the requested output dtype.
fn floats_tensor(values: Vec<f32>, dims: Vec<usize>, dtype: DType) -> FlexTensor {
    match dtype {
        DType::F32 => FlexTensor::from_data(TensorData::new(values, dims)),
        DType::F16 => {
            let v: Vec<f16> = values.into_iter().map(f16::from_f32).collect();
            FlexTensor::from_data(TensorData::new(v, dims))
        }
        DType::BF16 => {
            let v: Vec<bf16> = values.into_iter().map(bf16::from_f32).collect();
            FlexTensor::from_data(TensorData::new(v, dims))
        }
        other => panic!("unsupported glue dtype {other:?} (f32/f16/bf16)"),
    }
}

/// Fused `gelu_approximate(a) * b`: one rayon pass instead of the composite's
/// ~9 single-threaded flex ops (with a `tanh` and a `powf` per element). Runs in
/// f32 internally and writes back the input dtype (f32 or bf16).
fn gelu_mul_impl(a: FlexTensor, b: FlexTensor) -> FlexTensor {
    let out_dtype = a.dtype();
    assert_eq!(b.dtype(), out_dtype, "gelu_mul inputs must share a dtype");
    let (dims, av) = to_host_f32(a, "gelu_mul input a");
    let (bdims, bv) = to_host_f32(b, "gelu_mul input b");
    assert_eq!(dims, bdims, "gelu_mul inputs must share a shape");
    let out = gelu_mul_values(&av, &bv);
    floats_tensor(out, dims, out_dtype)
}

/// Fused `silu(a) * b` (`a * sigmoid(a) * b`): one rayon pass, same dtype rules
/// as [`gelu_mul_impl`].
fn silu_mul_impl(a: FlexTensor, b: FlexTensor) -> FlexTensor {
    let out_dtype = a.dtype();
    assert_eq!(b.dtype(), out_dtype, "silu_mul inputs must share a dtype");
    let (dims, av) = to_host_f32(a, "silu_mul input a");
    let (bdims, bv) = to_host_f32(b, "silu_mul input b");
    assert_eq!(dims, bdims, "silu_mul inputs must share a shape");
    let out = silu_mul_values(&av, &bv);
    floats_tensor(out, dims, out_dtype)
}

/// Fused weighted RMSNorm over the last dim: one pass per row instead of the
/// composite `square / mean / add / sqrt / div / mul` chain.
fn rms_norm_impl(x: FlexTensor, w: FlexTensor, eps: f64) -> FlexTensor {
    let out_dtype = x.dtype();
    let (dims, xv) = to_host_f32(x, "rms_norm input");
    let d = *dims.last().expect("rms_norm needs at least one dim");
    let (_, wv) = to_host_f32(w, "rms_norm weight");
    assert_eq!(wv.len(), d, "rms_norm: the weight has the last dim's size");
    let out = rms_norm_values(&xv, &wv, d, eps as f32);
    floats_tensor(out, dims, out_dtype)
}

/// Fused scale-free RMSNorm over the last dim (`x * (mean(x^2) + eps)^-0.5`).
fn rms_norm_noscale_impl(x: FlexTensor, eps: f64) -> FlexTensor {
    let out_dtype = x.dtype();
    let (dims, xv) = to_host_f32(x, "rms_norm_noscale input");
    let d = *dims
        .last()
        .expect("rms_norm_noscale needs at least one dim");
    let out = rms_norm_values(&xv, &[], d, eps as f32);
    floats_tensor(out, dims, out_dtype)
}

/// Fused rotate-half RoPE: one pass instead of slice/mul/sub/add/cat chains.
fn rope_impl(x: FlexTensor, cos: FlexTensor, sin: FlexTensor) -> FlexTensor {
    let out_dtype = x.dtype();
    let (dims, mut xv) = to_host_f32(x, "rope input");
    assert_eq!(dims.len(), 4, "rope: x must be [B, S, H, D]");
    let (s, h, d) = (dims[1], dims[2], dims[3]);
    assert_eq!(d % 2, 0, "rope: the head dim must be even");
    let half = d / 2;
    let (_, cv) = to_host_f32(cos, "rope cos");
    let (_, sv) = to_host_f32(sin, "rope sin");
    assert_eq!(cv.len(), s * half, "rope: cos must be [S, D/2]");
    assert_eq!(sv.len(), s * half, "rope: sin must be [S, D/2]");
    rope_values(&mut xv, &cv, &sv, s, h, d);
    floats_tensor(xv, dims, out_dtype)
}

/// How a registry id is executed; resolved before the host-side conversion so
/// the (parallel) conversion runs outside the engine lock.
enum WeightKind {
    F16,
    Bf16,
    I8 { group: usize },
    Qat,
    Qat4,
}

fn weight_kind(id: u64, k: usize) -> WeightKind {
    with_engine(|e| {
        if let Some(r) = e.weights.get(&id) {
            assert_eq!(k, r.k, "activation K mismatch for NPU weight id {id}");
            WeightKind::F16
        } else if let Some(r) = e.bf16_weights.get(&id) {
            assert_eq!(k, r.k, "activation K mismatch for NPU bf16 weight id {id}");
            WeightKind::Bf16
        } else if let Some(r) = e.i8_weights.get(&id) {
            assert_eq!(k, r.k, "activation K mismatch for NPU weight id {id}");
            WeightKind::I8 { group: r.group }
        } else if let Some(r) = e.qat_weights.get(&id) {
            assert_eq!(k, r.k, "activation K mismatch for NPU QAT weight id {id}");
            WeightKind::Qat
        } else if let Some(r) = e.qat4_weights.get(&id) {
            assert_eq!(
                k, r.k,
                "activation K mismatch for NPU QAT int4 weight id {id}"
            );
            WeightKind::Qat4
        } else {
            panic!("NPU weight id {id} is not packed");
        }
    })
}

/// Read a float tensor (f32, f16 or bf16) as f32 values.
fn read_floats_f32(t: FlexTensor, what: &str) -> Vec<f32> {
    match t.dtype() {
        DType::F32 => t
            .into_data()
            .try_to_vec()
            .unwrap_or_else(|e| panic!("{what}: expected f32 data ({e})")),
        DType::F16 => {
            let v: Vec<f16> = t
                .into_data()
                .try_to_vec()
                .unwrap_or_else(|e| panic!("{what}: expected f16 data ({e})"));
            v.into_iter().map(f16::to_f32).collect()
        }
        DType::BF16 => {
            let v: Vec<bf16> = t
                .into_data()
                .try_to_vec()
                .unwrap_or_else(|e| panic!("{what}: expected bf16 data ({e})"));
            v.into_iter().map(bf16::to_f32).collect()
        }
        other => panic!("{what}: unsupported float dtype {other:?} (f32/f16/bf16)"),
    }
}

/// Values-level matmul: `a` is `[M, K]` row-major f32 and the weight is the
/// resident id; returns the `[M, N]` output values and `N`. The tensor op wraps
/// this with [`floats_tensor`]; the plan executor keeps the values.
fn matmul_values(a: &[f32], m: usize, k: usize, id: u64) -> (Vec<f32>, usize) {
    match weight_kind(id, k) {
        WeightKind::F16 => {
            let t_conv = Instant::now();
            let a16 = f32_to_f16_par(a);
            T_CONVERT_US.fetch_add(t_conv.elapsed().as_micros() as u64, Ordering::Relaxed);
            matmul_f16_values(m, k, id, &a16)
        }
        WeightKind::Bf16 => matmul_bf16_values(m, k, id, a),
        WeightKind::I8 { group } => {
            let t_conv = Instant::now();
            let (q, a_scale) = quantize_i8_rows(a, m, k, group);
            T_CONVERT_US.fetch_add(t_conv.elapsed().as_micros() as u64, Ordering::Relaxed);
            matmul_i8_values(m, k, id, group, &q, &a_scale)
        }
        WeightKind::Qat => matmul_qat_values(m, k, id, a),
        WeightKind::Qat4 => matmul_qat4_values(m, k, id, a),
    }
}

fn matmul_impl(x: FlexTensor, id: u64) -> FlexTensor {
    let dims: Vec<usize> = x.shape().into();
    assert!(dims.len() >= 2, "NPU matmul needs at least [M, K]");
    let k = dims[dims.len() - 1];
    let m: usize = dims[..dims.len() - 1].iter().product();
    let out_dtype = x.dtype();
    let values = read_floats_f32(x, "matmul activations");

    let (out, n) = matmul_values(&values, m, k, id);
    let mut out_dims = dims;
    *out_dims.last_mut().unwrap() = n;
    floats_tensor(out, out_dims, out_dtype)
}

/// `clamp(round_ties_even(v / scale), -128, 127)` as an int8 code.
#[inline]
fn static_code(v: f32, inv: f32) -> i8 {
    (v * inv).round_ties_even().clamp(-128.0, 127.0) as i8
}

/// Per-channel int8 matmul of a QAT checkpoint linear. The activation is
/// quantized with the calibrated static scale (ties-to-even, like the SRQ grid
/// the model was trained on), the NPU produces exact int32 sums (host int64
/// K-accumulation), and the epilogue applies `in_scale * w_scale[n]` and, when
/// the checkpoint calibrated one, rounds the result to the output int8 grid.
fn matmul_qat_values(m: usize, k: usize, id: u64, values: &[f32]) -> (Vec<f32>, usize) {
    use rayon::prelude::*;

    let in_scale = with_engine(|e| {
        e.qat_weights
            .get(&id)
            .unwrap_or_else(|| panic!("NPU QAT weight id {id} is not packed"))
            .in_scale
    });
    // Static scale: the model's SRQ grid. A zero scale means the checkpoint left
    // this linear uncalibrated: each row then gets its own max|x|/127.
    let m4 = m.div_ceil(4) * 4;
    let t_conv = Instant::now();
    let mut q = vec![0i8; m4 * k];
    let mut row_scale = vec![in_scale; m4];
    q.par_chunks_mut(k)
        .zip(row_scale.par_iter_mut())
        .zip(values.par_chunks(k))
        .for_each(|((qrow, rs), xrow)| {
            if in_scale == 0.0 {
                let amax = xrow.iter().fold(0f32, |a, &v| a.max(v.abs()));
                *rs = (amax / 127.0).max(1e-12);
            }
            let inv = 1.0 / *rs;
            for (d, &v) in qrow.iter_mut().zip(xrow) {
                *d = static_code(v, inv);
            }
        });
    T_CONVERT_US.fetch_add(t_conv.elapsed().as_micros() as u64, Ordering::Relaxed);

    with_engine(|e| {
        let r = e
            .qat_weights
            .get(&id)
            .unwrap_or_else(|| panic!("NPU QAT weight id {id} is not packed"));
        let n = r.n;
        let chunk_m = matmul_chunk_m();
        let chunk = if chunk_m == 0 { m } else { chunk_m.max(4) & !3 };
        let mut c32: Vec<f32> = vec![0f32; m4 * n];
        let mut ci: Vec<i32> = Vec::new();
        let mut off = 0;
        while off < m {
            let rows = (m - off).min(chunk);
            let padded_m = (rows + 3) & !3;
            let a = &q[off * k..(off + padded_m) * k];
            ci.clear();
            ci.resize(padded_m * n, 0);

            let t_npu = Instant::now();
            e.i8_ctx
                .as_mut()
                .expect("the int8 context exists once an int8 weight is packed")
                .matmul(padded_m, k, n, a, &mut ci, &r.weight)
                .unwrap_or_else(|err| {
                    op_failure("rocket_matmul_int8_prepacked", err.rc, rows, k, n)
                });
            T_NPU_US.fetch_add(t_npu.elapsed().as_micros() as u64, Ordering::Relaxed);
            NPU_CALLS.fetch_add(1, Ordering::Relaxed);

            if let Some((codes, seen)) = &r.check
                && seen.fetch_add(1, Ordering::Relaxed) < 2
            {
                // Exact host recomputation of the first two rows.
                let mut bad = 0usize;
                let mut first = None;
                for row in 0..rows.min(2) {
                    for col in 0..n {
                        let mut acc = 0i64;
                        for p in 0..k {
                            acc += a[row * k + p] as i64 * codes[col * k + p] as i64;
                        }
                        if acc != ci[row * n + col] as i64 {
                            bad += 1;
                            first.get_or_insert((row, col, acc, ci[row * n + col]));
                        }
                    }
                }
                eprintln!(
                    "qat-check id {id} m={rows} k={k} n={n}: {bad} mismatches in {} values, first (row,col,want,got) {:?}, a_amax {}",
                    rows.min(2) * n,
                    first,
                    a[..rows.min(2) * k]
                        .iter()
                        .map(|v| (*v as i32).abs())
                        .max()
                        .unwrap_or(0)
                );
            }

            let t_conv = Instant::now();
            let ws = &r.w_scale;
            let out_scale = r.out_scale;
            let out_inv = if out_scale != 0.0 {
                1.0 / out_scale
            } else {
                0.0
            };
            let rs = &row_scale[off..off + rows];
            c32[off * n..(off + rows) * n]
                .par_chunks_mut(n)
                .zip(ci[..rows * n].par_chunks(n))
                .zip(rs.par_iter())
                .for_each(|((orow, crow), &row_in)| {
                    for ((o, &acc), &s) in orow.iter_mut().zip(crow).zip(ws) {
                        let y = acc as f32 * (row_in * s);
                        *o = if out_scale != 0.0 {
                            static_code(y, out_inv) as f32 * out_scale
                        } else {
                            y
                        };
                    }
                });
            T_CONVERT_US.fetch_add(t_conv.elapsed().as_micros() as u64, Ordering::Relaxed);
            off += rows;
        }
        c32.truncate(m * n);
        (c32, n)
    })
}

fn matmul_qat4_values(m: usize, k: usize, id: u64, values: &[f32]) -> (Vec<f32>, usize) {
    use rayon::prelude::*;

    let (in_scale, n) = with_engine(|e| {
        let r = e
            .qat4_weights
            .get(&id)
            .unwrap_or_else(|| panic!("NPU QAT int4 weight id {id} is not packed"));
        (r.in_scale, r.n)
    });
    let m4 = m.div_ceil(4) * 4;
    let t_conv = Instant::now();
    let mut q = vec![0i8; m4 * k];
    let mut row_scale = vec![in_scale; m4];
    q.par_chunks_mut(k)
        .zip(row_scale.par_iter_mut())
        .zip(values.par_chunks(k))
        .for_each(|((qrow, rs), xrow)| {
            if in_scale == 0.0 {
                let amax = xrow.iter().fold(0f32, |a, &v| a.max(v.abs()));
                *rs = (amax / 127.0).max(1e-12);
            }
            let inv = 1.0 / *rs;
            for (d, &v) in qrow.iter_mut().zip(xrow) {
                *d = static_code(v, inv);
            }
        });
    T_CONVERT_US.fetch_add(t_conv.elapsed().as_micros() as u64, Ordering::Relaxed);

    // Exact two-digit split of the int8 activation: a = 16*h + l + 8 with
    // h = floor(a/16) and l in [-8, 7]. Both digits are valid int4 operands.
    let mut hi = vec![0i8; m4 * k];
    let mut lo = vec![0i8; m4 * k];
    for ((h, l), &a) in hi.iter_mut().zip(lo.iter_mut()).zip(q.iter()) {
        let a = a as i32;
        let uh = a.div_euclid(16);
        *h = uh as i8;
        *l = (a - 16 * uh - 8) as i8;
    }

    with_engine(|e| {
        let r = e
            .qat4_weights
            .get(&id)
            .unwrap_or_else(|| panic!("NPU QAT int4 weight id {id} is not packed"));
        let weight = &r.weight;
        let chunk_m = matmul_chunk_m();
        let chunk = if chunk_m == 0 { m } else { chunk_m.max(4) & !3 };
        let mut c32: Vec<f32> = vec![0f32; m4 * n];
        let mut ch: Vec<i32> = Vec::new();
        let mut cl: Vec<i32> = Vec::new();
        let mut off = 0;
        while off < m {
            let rows = (m - off).min(chunk);
            let padded = (rows + 3) & !3;
            ch.clear();
            ch.resize(padded * n, 0);
            cl.clear();
            cl.resize(padded * n, 0);
            let t_npu = Instant::now();
            let ctx = e
                .qat4_ctx
                .as_mut()
                .expect("the int4 context exists once an int4 weight is packed");
            ctx.matmul(
                padded,
                k,
                n,
                &hi[off * k..(off + padded) * k],
                &mut ch,
                weight,
            )
            .unwrap_or_else(|err| {
                op_failure("rocket_matmul_int4_prepacked", err.c_code(), padded, k, n)
            });
            ctx.matmul(
                padded,
                k,
                n,
                &lo[off * k..(off + padded) * k],
                &mut cl,
                weight,
            )
            .unwrap_or_else(|err| {
                op_failure("rocket_matmul_int4_prepacked", err.c_code(), padded, k, n)
            });
            T_NPU_US.fetch_add(t_npu.elapsed().as_micros() as u64, Ordering::Relaxed);
            NPU_CALLS.fetch_add(2, Ordering::Relaxed);

            let t_conv = Instant::now();
            let ws = &r.w_scale;
            let cs = &r.col_sum;
            let out_scale = r.out_scale;
            let out_inv = if out_scale != 0.0 {
                1.0 / out_scale
            } else {
                0.0
            };
            let rs = &row_scale[off..off + rows];
            c32[off * n..(off + rows) * n]
                .par_chunks_mut(n)
                .zip(ch[..rows * n].par_chunks(n))
                .zip(cl[..rows * n].par_chunks(n))
                .zip(rs.par_iter())
                .for_each(|(((orow, hrow), lrow), &row_in)| {
                    for (col, o) in orow.iter_mut().enumerate() {
                        let acc =
                            16i64 * hrow[col] as i64 + lrow[col] as i64 + 8i64 * cs[col] as i64;
                        let y = acc as f32 * (row_in * ws[col]);
                        *o = if out_scale != 0.0 {
                            static_code(y, out_inv) as f32 * out_scale
                        } else {
                            y
                        };
                    }
                });
            T_CONVERT_US.fetch_add(t_conv.elapsed().as_micros() as u64, Ordering::Relaxed);
            off += rows;
        }
        c32.truncate(m * n);
        (c32, n)
    })
}

/// Pack a 2/4-bit QAT linear as a resident per-channel int4 weight. The codes
/// are the exact source values in `[-8, 7]`; the caller keeps no copy.
pub fn pack_qat4(
    codes: &[i8],
    w_scale: Vec<f32>,
    n: usize,
    k: usize,
    in_scale: f32,
    out_scale: f32,
) -> WeightId {
    assert_eq!(codes.len(), n * k, "QAT codes must be [N, K]");
    assert_eq!(w_scale.len(), n, "one weight scale per output channel");
    assert!(
        codes.iter().all(|&c| (-8..=7).contains(&c)),
        "int4 codes must be in [-8, 7]"
    );
    assert!(in_scale >= 0.0, "QAT input scale must not be negative");
    assert_eq!(k % 32, 0, "the int4 path needs K % 32 == 0 (K={k})");
    assert_eq!(n % 64, 0, "the int4 path needs N % 64 == 0 (N={n})");
    let col_sum: Vec<i32> = (0..n)
        .map(|col| (0..k).map(|p| codes[col * k + p] as i32).sum())
        .collect();
    with_engine(|e| {
        let threads = e.threads;
        let ctx = e.qat4_ctx.get_or_insert_with(|| {
            rocket_npu::matmul::I4Context::new(threads)
                .unwrap_or_else(|err| op_failure("rocket_i4_ctx_create", err.c_code(), 0, k, n))
        });
        let weight = ctx
            .pack_weight(PACK_M, k, n, codes)
            .unwrap_or_else(|err| op_failure("rocket_i4_weights_pack", err.c_code(), PACK_M, k, n));
        let id = e.next_id;
        e.next_id += 1;
        e.qat4_weights.insert(
            id,
            Qat4Resident {
                weight,
                k,
                n,
                w_scale,
                in_scale,
                out_scale,
                col_sum,
            },
        );
        WeightId(id)
    })
}

/// Pack one pre-quantized `[N, K]` per-channel int8 weight of a QAT checkpoint
/// (int4/int8 codes widened to `i8`, symmetric, no zero point). `w_scale` is the
/// per-output-channel dequant scale `[N]`; `in_scale` is the calibrated static
/// activation scale (0 = dynamic: each row is scaled by its own `max|x|/127`,
/// for linears the checkpoint left uncalibrated, like `lm_head`), `out_scale` the calibrated output scale
/// (0 = leave the output unrounded). The codes are scattered into NPU BOs once;
/// the caller keeps no copy.
pub fn pack_qat(
    codes: &[i8],
    w_scale: Vec<f32>,
    n: usize,
    k: usize,
    in_scale: f32,
    out_scale: f32,
) -> WeightId {
    assert_eq!(codes.len(), n * k, "QAT codes must be [N, K]");
    assert_eq!(w_scale.len(), n, "one weight scale per output channel");
    assert!(in_scale >= 0.0, "QAT input scale must not be negative");
    assert_eq!(k % 32, 0, "the int8 path needs K % 32 == 0 (K={k})");
    assert_eq!(n % 32, 0, "the int8 path needs N % 32 == 0 (N={n})");
    with_engine(|e| {
        let threads = e.threads;
        let ctx = e.i8_ctx.get_or_insert_with(|| {
            let ctx = RocketI8Ctx::new(threads)
                .unwrap_or_else(|err| op_failure("rocket_i8_ctx_create", err.rc, 0, k, n));
            // `ROCKET_I8_MT` (read by the context) picks a decode-shaped layout:
            // 32 gives 1280-deep K-tiles, 25-30% faster in the microbenchmark but
            // ~1% end to end on E4B and 10-20% slower prefill, so it is opt-in.
            ctx
        });
        let weight = ctx
            .pack_weight(PACK_M, k, n, codes)
            .unwrap_or_else(|err| op_failure("rocket_i8_weights_pack", err.rc, PACK_M, k, n));
        let id = e.next_id;
        e.next_id += 1;
        e.qat_weights.insert(
            id,
            QatResident {
                weight,
                k,
                n,
                w_scale,
                in_scale,
                out_scale,
                check: std::env::var_os("ROCKET_QAT_CHECK")
                    .map(|_| (codes.to_vec(), std::sync::atomic::AtomicUsize::new(0))),
            },
        );
        WeightId(id)
    })
}

impl WeightId {
    /// Whether this handle is a QAT per-channel int8 weight. Such a matmul
    /// quantizes its input with the calibrated static scale and rounds its
    /// output to the calibrated grid itself, so the caller must not apply the
    /// checkpoint's SRQ rounding around it.
    pub fn is_qat(self) -> bool {
        with_engine(|e| e.qat_weights.contains_key(&self.0) || e.qat4_weights.contains_key(&self.0))
    }
}

/// Release a resident weight and its NPU BOs (or host copy).
///
/// The handle becomes invalid: the caller must have dropped the module that
/// owned it and must not pass the id to [`matmul`] afterwards. The server's
/// idle unload of a deferred tower is the one caller (weights packed after
/// startup), so an id is otherwise valid for the process lifetime.
pub fn release_weight(id: WeightId) {
    let mut guard = engine();
    if let Some(e) = guard.as_mut() {
        let _ = e.weights.remove(&id.0);
        let _ = e.bf16_weights.remove(&id.0);
        let _ = e.i8_weights.remove(&id.0);
        let _ = e.qat_weights.remove(&id.0);
        let _ = e.qat4_weights.remove(&id.0);
    }
}

/// Release a registered vision block plan (its gammas and weight slots).
///
/// The handle becomes invalid afterwards. The idle unload of a deferred vision
/// tower is the caller: a reload registers a fresh plan per layer, so without
/// this the engine's plan map would grow by 16 blocks (~205 KiB) per reload. The
/// weights the plan named are released separately with [`release_weight`].
pub fn release_vision_plan(plan: u64) {
    let mut guard = engine();
    if let Some(e) = guard.as_mut() {
        let _ = e.vision_plans.remove(&plan);
    }
}

fn matmul_f16_values(m: usize, k: usize, id: u64, a16: &[f16]) -> (Vec<f32>, usize) {
    with_engine(|e| {
        let r = e
            .weights
            .get(&id)
            .unwrap_or_else(|| panic!("NPU weight id {id} is not packed"));
        let n = r.n;
        let chunk_m = matmul_chunk_m();

        // Rows are independent, so M is safe to split into bounded chunks
        // (extra pad rows are ignored on readback).
        let mut c32: Vec<f32> = Vec::with_capacity(m * n);
        let mut off = 0;
        while off < m {
            let rows = if chunk_m == 0 {
                m - off
            } else {
                (m - off).min(chunk_m)
            };
            // Rows are independent, so M is safe to split: full chunks are
            // matmul'd at their exact size (bounded NPU scratch). With the
            // canonical tiling the resident weight serves any M, so only the
            // M % 4 alignment pad remains; the legacy tiling needs the floor.
            let padded_m = if super::canonical_tiling() {
                (rows.div_ceil(4) * 4).max(4)
            } else {
                (rows.div_ceil(4) * 4).max(MIN_M)
            };
            let src = &a16[off * k..(off + rows) * k];

            let t_conv = Instant::now();
            let padded = (padded_m != rows).then(|| pad_rows(src, rows, k, padded_m));
            let a: &[f16] = padded.as_deref().unwrap_or(src);
            let mut c16 = vec![f16::ZERO; padded_m * n];
            T_CONVERT_US.fetch_add(t_conv.elapsed().as_micros() as u64, Ordering::Relaxed);

            let t_npu = Instant::now();
            e.ctx
                .matmul_prepacked(padded_m, k, n, a, &mut c16, &r.weight)
                .unwrap_or_else(|err| {
                    op_failure("rocket_matmul_fp16_prepacked", err.rc, rows, k, n)
                });
            T_NPU_US.fetch_add(t_npu.elapsed().as_micros() as u64, Ordering::Relaxed);
            NPU_CALLS.fetch_add(1, Ordering::Relaxed);

            let t_conv = Instant::now();
            c32.extend(f16_to_f32_par(&c16[..rows * n]));
            T_CONVERT_US.fetch_add(t_conv.elapsed().as_micros() as u64, Ordering::Relaxed);
            off += rows;
        }

        (c32, n)
    })
}

/// Group-wise int8 matmul with a resident weight. The output buffer is sized to
/// the `M % 4` pad (`ceil4(m)`) so chunks write straight into it; the pad rows
/// are truncated before the tensor is built.
#[allow(clippy::too_many_arguments)]
fn matmul_i8_values(
    m: usize,
    k: usize,
    id: u64,
    group: usize,
    q: &[i8],
    a_scale: &[f32],
) -> (Vec<f32>, usize) {
    debug_assert_eq!(q.len(), m.div_ceil(4) * 4 * k);
    let n_groups = k / group;
    with_engine(|e| {
        let r = e
            .i8_weights
            .get(&id)
            .unwrap_or_else(|| panic!("NPU weight id {id} is not packed"));
        let n = r.n;
        // Chunk starts stay % 4 (the int8 path has no M == 1 pad and needs
        // M % 4 == 0); the `m % 4` tail is covered by `q`'s zero pad rows.
        let chunk_m = matmul_chunk_m();
        let chunk = if chunk_m == 0 { m } else { chunk_m.max(4) & !3 };
        let mut c32: Vec<f32> = vec![0f32; m.div_ceil(4) * 4 * n];
        let mut off = 0;
        while off < m {
            let rows = (m - off).min(chunk);
            let padded_m = (rows + 3) & !3;
            let a = &q[off * k..(off + padded_m) * k];
            let sa = &a_scale[off * n_groups..(off + padded_m) * n_groups];
            let cf = &mut c32[off * n..(off + padded_m) * n];

            let t_npu = Instant::now();
            e.i8_ctx
                .as_mut()
                .expect("the int8 context exists once an int8 weight is packed")
                .matmul_gw(padded_m, k, n, a, sa, &r.b_scale, cf, &r.weight)
                .unwrap_or_else(|err| {
                    op_failure("rocket_matmul_int8_prepacked_gw", err.rc, rows, k, n)
                });
            T_NPU_US.fetch_add(t_npu.elapsed().as_micros() as u64, Ordering::Relaxed);
            NPU_CALLS.fetch_add(1, Ordering::Relaxed);
            off += rows;
        }
        c32.truncate(m * n);
        (c32, n)
    })
}

/// Pad `rows` f32 rows of width `k` to `padded_rows` by repeating the last row
/// (rows are independent; the pad is ignored on readback).
fn pad_rows_f32(src: &[f32], rows: usize, k: usize, padded_rows: usize) -> Vec<f32> {
    debug_assert!(padded_rows >= rows);
    let mut out = Vec::with_capacity(padded_rows * k);
    out.extend_from_slice(src);
    if padded_rows > rows {
        let last = &src[(rows - 1) * k..rows * k];
        for _ in rows..padded_rows {
            out.extend_from_slice(last);
        }
    }
    out
}

/// Native-bf16 matmul: the library's bf16 path takes f32 operands (truncated to
/// bf16 on the NPU scatter) and has no resident-weight variant, so the weight is
/// converted into an f32 buffer once per call and the stream re-packs it into
/// its per-shape scratch BOs. Rows are chunked and padded to `M % 4` like the
/// fp16 path; the stream's `_mt` sibling takes shapes it declines.
fn matmul_bf16_values(m: usize, k: usize, id: u64, a32: &[f32]) -> (Vec<f32>, usize) {
    with_engine(|e| {
        let r = e
            .bf16_weights
            .get(&id)
            .unwrap_or_else(|| panic!("NPU bf16 weight id {id} is not packed"));
        let n = r.n;
        let threads = e.threads;

        // One f32 conversion of the weight per call (the bf16 API needs f32 B).
        let t_conv = Instant::now();
        let b32: Vec<f32> = r.data.iter().map(|v| bf16::to_f32(*v)).collect();
        T_CONVERT_US.fetch_add(t_conv.elapsed().as_micros() as u64, Ordering::Relaxed);

        if e.bf16.is_none() {
            e.bf16 =
                Some(RocketBf16Stream::new(threads).unwrap_or_else(|err| {
                    op_failure("rocket_bf16_stream_create", err.rc, 0, k, n)
                }));
        }
        let stream = e.bf16.as_mut().expect("created above");

        let chunk_m = matmul_chunk_m();
        let mut c32: Vec<f32> = Vec::with_capacity(m * n);
        let mut off = 0;
        while off < m {
            let rows = if chunk_m == 0 {
                m - off
            } else {
                (m - off).min(chunk_m)
            };
            let padded_m = (rows.div_ceil(4) * 4).max(4);
            let src = &a32[off * k..(off + rows) * k];

            let t_conv = Instant::now();
            let padded = (padded_m != rows).then(|| pad_rows_f32(src, rows, k, padded_m));
            let a: &[f32] = padded.as_deref().unwrap_or(src);
            let mut c = vec![0f32; padded_m * n];
            T_CONVERT_US.fetch_add(t_conv.elapsed().as_micros() as u64, Ordering::Relaxed);

            let t_npu = Instant::now();
            let rc = stream.matmul(padded_m, k, n, a, &b32, &mut c);
            if rc != 0 {
                RocketBf16Stream::matmul_mt(padded_m, k, n, a, &b32, &mut c, threads)
                    .unwrap_or_else(|err| op_failure("rocket_matmul_bf16_mt", err.rc, rows, k, n));
            }
            T_NPU_US.fetch_add(t_npu.elapsed().as_micros() as u64, Ordering::Relaxed);
            NPU_CALLS.fetch_add(1, Ordering::Relaxed);

            c32.extend_from_slice(&c[..rows * n]);
            off += rows;
        }

        (c32, n)
    })
}

/// Additive-mask selection for the NPU attention op.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MaskMode {
    /// Full bidirectional attention (no mask).
    None,
    /// Full bidirectional attention over a query chunk; `n_k != n` is allowed.
    NoneBlock,
    /// Causal: `j <= t`.
    Causal,
    /// Symmetric band: `|t - j| <= window`.
    Window(usize),
    /// Causal sliding window: `t - window < j <= t`.
    CausalWindow(usize),
    /// Band over a query chunk at absolute offset `q0`, against keys starting at
    /// `k0`: keep key `j` iff `|(q0 + i) - (k0 + j)| <= window`.
    WindowBlock { window: usize, q0: usize, k0: usize },
    /// Causal over a query chunk at absolute offset `q0`, against keys starting at
    /// `k0`: keep key `j` iff `k0 + j <= q0 + i` (and `q0 + i - window < k0 + j`
    /// with a window). `n_k != n` is allowed.
    CausalBlock {
        window: Option<usize>,
        q0: usize,
        k0: usize,
    },
}

#[allow(clippy::too_many_arguments)]
fn attention_impl(
    q: FlexTensor,
    k: FlexTensor,
    v: FlexTensor,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
    softcap: Option<f32>,
    mode: MaskMode,
) -> FlexTensor {
    let q_dims: Vec<usize> = q.shape().into();
    let out_dtype = q.dtype();
    assert_eq!(q_dims.len(), 3, "NPU attention input must be [1, S, H*D]");
    let (b, n) = (q_dims[0], q_dims[1]);
    assert_eq!(b, 1, "the NPU attention path supports batch size 1");
    assert_eq!(
        q_dims[2],
        n_head * head_dim,
        "q width must be n_head * head_dim"
    );
    let (k_dims, v_dims): (Vec<usize>, Vec<usize>) = (k.shape().into(), v.shape().into());
    let n_k = k_dims[1];
    assert_eq!(
        k_dims,
        vec![1, n_k, n_kv * head_dim],
        "NPU attention: k must be [1, S, KV*D]"
    );
    assert_eq!(
        v_dims,
        vec![1, n_k, n_kv * head_dim],
        "NPU attention: v must be [1, S, KV*D]"
    );
    if !matches!(
        mode,
        MaskMode::WindowBlock { .. } | MaskMode::NoneBlock | MaskMode::CausalBlock { .. }
    ) {
        assert_eq!(
            n_k, n,
            "the full-sequence mask modes need equal query/key lengths"
        );
    }

    let qf = read_floats_f32(q, "attention q");
    let kf = read_floats_f32(k, "attention k");
    let vf = read_floats_f32(v, "attention v");

    let out = attention_values(
        &qf, &kf, &vf, n, n_k, n_head, n_kv, head_dim, scale, softcap, mode,
    );
    floats_tensor(out, q_dims, out_dtype)
}

/// The host-side attention body over f32 values (`[n, H*D]` / `[n_k, KV*D]`
/// row-major): engine lookup, masks, the head-major fill, the flash op and the
/// readback. The tensor op wraps this; the plan executor calls it directly.
#[allow(clippy::too_many_arguments)]
fn attention_values(
    qf: &[f32],
    kf: &[f32],
    vf: &[f32],
    n: usize,
    n_k: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
    softcap: Option<f32>,
    mode: MaskMode,
) -> Vec<f32> {
    with_engine(|e| {
        let threads = e.threads;
        let idx = match e
            .fa
            .iter()
            .position(|s| s.n_head == n_head && s.n_kv == n_kv && s.head_dim == head_dim)
        {
            Some(i) => i,
            None => {
                let fa = RocketFaCtx::new(threads).unwrap_or_else(|err| {
                    op_failure("rocket_fa_ctx_create", err.rc, n, n_k, head_dim)
                });
                if e.fa.len() >= MAX_FA_GEOMETRIES {
                    e.fa.remove(0);
                }
                e.fa.push(FaState::new(fa, n_head, n_kv, head_dim));
                e.fa.len() - 1
            }
        };
        let st = &mut e.fa[idx];
        if st.n != n || st.n_k != n_k {
            st.n = n;
            st.n_k = n_k;
            // Built lazily: EmbeddingGemma 2's full layers use no mask at all.
            st.mask.clear();
            st.win = usize::MAX;
            st.win_mask.clear();
            st.cw = usize::MAX;
            st.cw_mask.clear();
            st.wb = None;
            st.wb_mask.clear();
            st.cb = None;
            st.cb_mask.clear();
        }
        // Grow/shrink in place: a causal chunk run walks the key axis upward (each
        // chunk's prefix is longer than the previous one), so re-allocating and
        // re-zeroing the whole prefix per chunk and per layer would cost more than
        // the op itself. `resize` keeps the allocation and zeroes only the delta;
        // the exact lengths are what the fill/flash calls require.
        let need_q = n_head * n * head_dim;
        let need_k = n_kv * n_k * head_dim;
        for (buf, need) in [
            (&mut st.q, need_q),
            (&mut st.k, need_k),
            (&mut st.v, need_k),
            (&mut st.out, need_q),
        ] {
            if buf.len() != need {
                buf.resize(need, f16::ZERO);
            }
        }

        let t_conv = Instant::now();
        if matches!(mode, MaskMode::Causal) && st.mask.is_empty() {
            st.mask = build_causal_mask(n);
        }
        if let MaskMode::Window(w) = mode
            && st.win != w
        {
            st.win_mask = build_window_mask(n, w);
            st.win = w;
        }
        if let MaskMode::CausalWindow(w) = mode
            && st.cw != w
        {
            st.cw_mask = build_causal_window_mask(n, w);
            st.cw = w;
        }
        if let MaskMode::WindowBlock { window, q0, k0 } = mode {
            // The block mask depends only on the relative offset (translation
            // invariant), so a chunk run rebuilds it only when the key length or
            // offset changes (first / interior / last chunk).
            let key = (n, n_k, window, q0 - k0);
            if st.wb != Some(key) {
                st.wb_mask = super::masks::build_window_mask_block(n, n_k, q0, k0, window);
                st.wb = Some(key);
            }
        }
        if let MaskMode::CausalBlock { window, q0, k0 } = mode {
            // Same translation invariance as the band block: a causal chunk run
            // walks `n_k` up while `q0 - k0` stays fixed, so the mask is rebuilt
            // per chunk; a steady (windowed) run reuses it across the interior
            // chunks of a layer anyway.
            let key = (n, n_k, window, q0 as isize - k0 as isize);
            if st.cb != Some(key) {
                st.cb_mask = super::masks::build_causal_window_mask_block(n, n_k, q0, k0, window);
                st.cb = Some(key);
            }
        }
        let FaState {
            fa,
            mask,
            win_mask,
            cw_mask,
            wb_mask,
            cb_mask,
            q,
            k,
            v,
            out,
            ..
        } = st;
        fill_heads(qf, n, n_head, head_dim, &mut q[..need_q]);
        fill_heads(kf, n_k, n_kv, head_dim, &mut k[..need_k]);
        fill_heads_transposed(vf, n_k, n_kv, head_dim, &mut v[..need_k]);
        T_CONVERT_US.fetch_add(t_conv.elapsed().as_micros() as u64, Ordering::Relaxed);

        let t_npu = Instant::now();
        let mask = match mode {
            MaskMode::None | MaskMode::NoneBlock => None,
            MaskMode::Causal => Some(&mask[..]),
            MaskMode::Window(_) => Some(&win_mask[..]),
            MaskMode::CausalWindow(_) => Some(&cw_mask[..]),
            MaskMode::WindowBlock { .. } => Some(&wb_mask[..]),
            MaskMode::CausalBlock { .. } => Some(&cb_mask[..]),
        };
        fa.flash_attn(
            n,
            n_k,
            head_dim,
            head_dim,
            n_head,
            n_kv,
            scale as f32,
            softcap.unwrap_or(0.0),
            &q[..need_q],
            &k[..need_k],
            &v[..need_k],
            mask,
            &mut out[..need_q],
        )
        .unwrap_or_else(|err| op_failure("rocket_flash_attn_fp16_ctx", err.rc, n, n_k, head_dim));
        T_NPU_US.fetch_add(t_npu.elapsed().as_micros() as u64, Ordering::Relaxed);
        NPU_CALLS.fetch_add(1, Ordering::Relaxed);

        let t_conv = Instant::now();
        let o = unpack_heads(&out[..need_q], n, n_head, head_dim);
        T_CONVERT_US.fetch_add(t_conv.elapsed().as_micros() as u64, Ordering::Relaxed);
        o
    })
}

// ---------------------------------------------------------------------------
// High-level helpers: ordinary `Tensor`s in and out.
// ---------------------------------------------------------------------------

/// Pack a `[N, K]` f32 weight into resident NPU memory; the host tensor is
/// consumed and its memory dropped (`pack-and-drop`).
pub fn pack<const D: usize>(w: Tensor<D>) -> WeightId {
    WeightId(<Dispatch as RocketOps>::rocket_pack(w.into_dispatch()))
}

/// Pack two weights sharing one input activation, concatenated along N.
pub fn pack2(a: Tensor<2>, b: Tensor<2>) -> WeightId {
    WeightId(<Dispatch as RocketOps>::rocket_pack2(
        a.into_dispatch(),
        b.into_dispatch(),
    ))
}

/// Pack three weights sharing one input activation, concatenated along N.
pub fn pack3(a: Tensor<2>, b: Tensor<2>, c: Tensor<2>) -> WeightId {
    WeightId(<Dispatch as RocketOps>::rocket_pack3(
        a.into_dispatch(),
        b.into_dispatch(),
        c.into_dispatch(),
    ))
}

/// Pack a `[N, K]` f32 weight into resident int8 NPU memory (W8A8): the weight
/// is quantized host-side (symmetric int8, one scale per `group`-wide K block,
/// `group % 32 == 0`) and the codes are scattered into NPU BOs once; `matmul`
/// routes to the int8 path for weights packed this way. The host tensor is
/// consumed and its memory dropped.
pub fn pack_i8(w: Tensor<2>, group: usize) -> WeightId {
    WeightId(<Dispatch as RocketOps>::rocket_pack_i8(
        w.into_dispatch(),
        group,
    ))
}

/// `x[.., M, K] @ w[N, K]^T -> [.., M, N]` on the NPU.
pub fn matmul<const D: usize>(x: Tensor<D>, w: &WeightId) -> Tensor<D> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_matmul(
        x.into_dispatch(),
        w.0,
    ))
}

/// Masked grouped-query attention on the NPU, for `[1, S, H*D]` queries and
/// `[1, S, KV*D]` keys/values.
#[allow(clippy::too_many_arguments)]
pub fn attention<const D: usize>(
    q: Tensor<D>,
    k: Tensor<D>,
    v: Tensor<D>,
    n_head: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f64,
    softcap: Option<f32>,
    is_causal: bool,
) -> Tensor<D> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_attention(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        n_head,
        n_kv_heads,
        head_dim,
        scale,
        softcap,
        is_causal,
    ))
}

/// Bidirectional windowed grouped-query attention on the NPU: position `t`
/// attends to `j` iff `|t - j| <= window` (`window < 0` = no mask). Same input
/// layout as [`attention`].
#[allow(clippy::too_many_arguments)]
pub fn attention_window<const D: usize>(
    q: Tensor<D>,
    k: Tensor<D>,
    v: Tensor<D>,
    n_head: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f64,
    softcap: Option<f32>,
    window: i64,
) -> Tensor<D> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_attention_window(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        n_head,
        n_kv_heads,
        head_dim,
        scale,
        softcap,
        window,
    ))
}

/// Causal sliding-window grouped-query attention on the NPU (generation
/// prefill): position `t` attends to `j` iff `t - window < j <= t`
/// (`window < 0` = plain causal). Same input layout as [`attention`].
#[allow(clippy::too_many_arguments)]
pub fn attention_causal_window<const D: usize>(
    q: Tensor<D>,
    k: Tensor<D>,
    v: Tensor<D>,
    n_head: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f64,
    softcap: Option<f32>,
    window: i64,
) -> Tensor<D> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_attention_causal_window(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        n_head,
        n_kv_heads,
        head_dim,
        scale,
        softcap,
        window,
    ))
}

/// Chunked bidirectional band grouped-query attention on the NPU: `q` is
/// `[1, n_q, H*D]`, `k`/`v` are `[1, n_kv_len, KV*D]`, and query `q_start + i`
/// attends to key `kv_start + j` iff `|(q_start + i) - (kv_start + j)| <= window`
/// (`window < 0` = no mask). Lets a sliding layer attend a query chunk against
/// only the keys near it; same input layout as [`attention`].
#[allow(clippy::too_many_arguments)]
pub fn attention_window_block<const D: usize>(
    q: Tensor<D>,
    k: Tensor<D>,
    v: Tensor<D>,
    n_head: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f64,
    softcap: Option<f32>,
    window: i64,
    q_start: i64,
    kv_start: i64,
) -> Tensor<D> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_attention_window_block(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        n_head,
        n_kv_heads,
        head_dim,
        scale,
        softcap,
        window,
        q_start,
        kv_start,
    ))
}

/// Chunked causal grouped-query attention on the NPU: `q` is `[1, n_q, H*D]`,
/// `k`/`v` are `[1, n_kv_len, KV*D]`, and query `q_start + i` attends to key
/// `kv_start + j` iff `kv_start + j <= q_start + i`.
///
/// Lets a causal layer run a query chunk against the key prefix it can see, so
/// neither the additive mask nor the score matrix has to be the model's full
/// `[n, n]` (the dense [`attention`] causal path materializes that mask host-side
/// and OOMs the board at long context). `q_start`/`kv_start` are the chunk's
/// absolute positions; `n_kv_len != n_q` is the normal case.
#[allow(clippy::too_many_arguments)]
pub fn attention_causal_block<const D: usize>(
    q: Tensor<D>,
    k: Tensor<D>,
    v: Tensor<D>,
    n_head: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f64,
    softcap: Option<f32>,
    q_start: i64,
    kv_start: i64,
) -> Tensor<D> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_attention_causal_block(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        n_head,
        n_kv_heads,
        head_dim,
        scale,
        softcap,
        -1,
        q_start,
        kv_start,
    ))
}

/// Chunked causal sliding-window grouped-query attention on the NPU: query
/// `q_start + i` attends to key `kv_start + j` iff
/// `q_start + i - window < kv_start + j <= q_start + i` (`window < 0` = plain
/// causal, the same as [`attention_causal_block`]). Same layout as
/// [`attention_causal_block`]; the key slice typically starts at
/// `q_start - window`.
#[allow(clippy::too_many_arguments)]
pub fn attention_causal_block_window<const D: usize>(
    q: Tensor<D>,
    k: Tensor<D>,
    v: Tensor<D>,
    n_head: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f64,
    softcap: Option<f32>,
    window: i64,
    q_start: i64,
    kv_start: i64,
) -> Tensor<D> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_attention_causal_block(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        n_head,
        n_kv_heads,
        head_dim,
        scale,
        softcap,
        window,
        q_start,
        kv_start,
    ))
}

/// Fused `gelu_approximate(a) * b` (one pass; the NPU build's CPU glue).
pub fn gelu_mul<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_gelu_mul(
        a.into_dispatch(),
        b.into_dispatch(),
    ))
}

/// Fused `silu(a) * b` (one pass; the NPU build's CPU glue for Qwen MLPs).
pub fn silu_mul<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_silu_mul(
        a.into_dispatch(),
        b.into_dispatch(),
    ))
}

/// Fused weighted RMSNorm over the last dim
/// (`x * (mean(x^2) + eps)^-0.5 * w`; `w` has the last dim's size).
pub fn rms_norm<const D: usize>(x: Tensor<D>, w: Tensor<1>, eps: f64) -> Tensor<D> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_rms_norm(
        x.into_dispatch(),
        w.into_dispatch(),
        eps,
    ))
}

/// Fused scale-free RMSNorm over the last dim (`x * (mean(x^2) + eps)^-0.5`).
pub fn rms_norm_noscale<const D: usize>(x: Tensor<D>, eps: f64) -> Tensor<D> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_rms_norm_noscale(
        x.into_dispatch(),
        eps,
    ))
}

/// Fused rotate-half RoPE: `x` is `[B, S, H, D]`, `cos`/`sin` are `[S, D/2]`.
pub fn rope_apply(x: Tensor<4>, cos: Tensor<2>, sin: Tensor<2>) -> Tensor<4> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_rope(
        x.into_dispatch(),
        cos.into_dispatch(),
        sin.into_dispatch(),
    ))
}

/// Register a decoder-block plan (see [`RocketOps::rocket_plan_register`]) and
/// return its handle. The plan references resident [`WeightId`]s and lives for
/// the process lifetime.
#[allow(clippy::too_many_arguments)]
pub fn plan_register(
    input_norm: Tensor<1>,
    post_norm: Tensor<1>,
    q_norm: Tensor<1>,
    k_norm: Tensor<1>,
    qkv: WeightId,
    o: WeightId,
    gate_up: WeightId,
    down: WeightId,
    hidden: usize,
    n_head: usize,
    n_kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    causal_chunk: usize,
    eps: f64,
) -> u64 {
    <Dispatch as RocketOps>::rocket_plan_register(
        input_norm.into_dispatch(),
        post_norm.into_dispatch(),
        q_norm.into_dispatch(),
        k_norm.into_dispatch(),
        qkv.id(),
        o.id(),
        gate_up.id(),
        down.id(),
        hidden,
        n_head,
        n_kv_heads,
        head_dim,
        intermediate,
        causal_chunk,
        eps,
    )
}

/// Run one registered decoder block over `x` `[1, S, hidden]` (f32), with the
/// block's `[S, D/2]` RoPE rows. Bit-identical to the per-op sequence.
pub fn plan_run(x: Tensor<3>, cos: Tensor<2>, sin: Tensor<2>, plan: u64) -> Tensor<3> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_plan_run(
        x.into_dispatch(),
        cos.into_dispatch(),
        sin.into_dispatch(),
        plan,
    ))
}

/// Register an EmbeddingGemma 2 text-block plan (see
/// [`RocketOps::rocket_gemma_plan_register`]) and return its handle.
///
/// `ids` is `[9]` f32 carrying raw [`WeightId`] values in the order
/// q, k, v, o, gate, up, down, PLE gate, PLE projection; `params` packs the
/// seven norm gammas and the layer scalar (see the op docs). `sliding` selects
/// the layer's bidirectional band of width `window`. The plan references
/// resident [`WeightId`]s and lives for the process lifetime.
#[allow(clippy::too_many_arguments)]
pub fn gemma_plan_register(
    ids: Tensor<1>,
    params: Tensor<1>,
    hidden: usize,
    n_head: usize,
    n_kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    ple_dim: usize,
    window: usize,
    sliding: bool,
    eps: f64,
) -> u64 {
    <Dispatch as RocketOps>::rocket_gemma_plan_register(
        ids.into_dispatch(),
        params.into_dispatch(),
        hidden,
        n_head,
        n_kv_heads,
        head_dim,
        intermediate,
        ple_dim,
        window,
        sliding as usize,
        eps,
    )
}

/// Run one registered EmbeddingGemma 2 text block over `x` `[1, S, hidden]`
/// (f32) with its per-layer input `ple_i` `[1, S, ple_dim]` and the block's
/// `[S, D/2]` RoPE rows. `chunk` is the bidirectional attention's query-chunk
/// width for this run (`s > chunk` attends per chunk, as the model does).
/// Bit-identical to the per-op sequence.
pub fn gemma_plan_run(
    x: Tensor<3>,
    ple_i: Tensor<3>,
    cos: Tensor<2>,
    sin: Tensor<2>,
    chunk: usize,
    plan: u64,
) -> Tensor<3> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_gemma_plan_run(
        x.into_dispatch(),
        ple_i.into_dispatch(),
        cos.into_dispatch(),
        sin.into_dispatch(),
        chunk,
        plan,
    ))
}

/// Register a Gemma 4 E4B decoder-block plan.
///
/// `ids` is `[10]` raw [`WeightId`] values: `qkv_fused, q, k, v, o, gate, up,
/// down, ple_gate, ple_projection` (`0` = absent). A KV-shared layer passes `q`
/// and zeros for the fused/k/v slots. `params` is the same norm/scale layout as
/// [`gemma_plan_register`]. The plan is causal, or causal-windowed when
/// `sliding` is set, and always returns its new K/V rows from the run.
#[allow(clippy::too_many_arguments)]
pub fn gemma4_plan_register(
    ids: Tensor<1>,
    params: Tensor<1>,
    hidden: usize,
    n_head: usize,
    n_kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    ple_dim: usize,
    window: usize,
    sliding: bool,
    eps: f64,
) -> u64 {
    <Dispatch as RocketOps>::rocket_gemma4_plan_register(
        ids.into_dispatch(),
        params.into_dispatch(),
        hidden,
        n_head,
        n_kv_heads,
        head_dim,
        intermediate,
        ple_dim,
        window,
        sliding as usize,
        eps,
    )
}

/// Run one Gemma 4 E4B block. `prefix` is `[2, rows, kv]` (`k` then `v`; rows 0
/// for a cold pass), `pos0` the absolute position of the first query row, and the
/// result is `[1, S, hidden + 2*kv]`: output followed by the new K/V rows.
#[allow(clippy::too_many_arguments)]
pub fn gemma4_plan_run(
    x: Tensor<3>,
    ple_i: Tensor<3>,
    cos: Tensor<2>,
    sin: Tensor<2>,
    prefix: Tensor<3>,
    chunk: usize,
    pos0: usize,
    plan: u64,
) -> Tensor<3> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_gemma4_plan_run(
        x.into_dispatch(),
        ple_i.into_dispatch(),
        cos.into_dispatch(),
        sin.into_dispatch(),
        prefix.into_dispatch(),
        chunk,
        pos0,
        plan,
    ))
}

/// Register an **EmbeddingGemma 2 vision-tower block** plan and return its handle.
///
/// `ids` is `[7]` f32 carrying raw [`WeightId`] values in the order
/// `qkv_fused, q, k, v, o, gate_up, down`; `0` marks an absent slot, so the
/// tower's fused q|k|v pack and its per-projection form both register (exactly
/// one of the two, with `o`, `gate_up` and `down` always present). `params` is
/// `[4*hidden + 2*head_dim]` f32 in the order `input_norm | post_attn_norm |
/// pre_ffn_norm | post_ffn_norm | q_norm | k_norm`. The plan replays
/// `VisionLayer::forward` — no attention mask at scale 1.0, axial 2-D RoPE, a
/// fused gate|up GELU MLP — so it is bit-identical to the per-op sequence. The
/// tower plans live in their own id space (neither the qwen3 nor the Gemma text
/// ids).
#[allow(clippy::too_many_arguments)]
pub fn vision_plan_register(
    ids: Tensor<1>,
    params: Tensor<1>,
    hidden: usize,
    n_head: usize,
    n_kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    eps: f64,
) -> u64 {
    <Dispatch as RocketOps>::rocket_vision_plan_register(
        ids.into_dispatch(),
        params.into_dispatch(),
        hidden,
        n_head,
        n_kv_heads,
        head_dim,
        intermediate,
        eps,
    )
}

/// Run one registered vision block over `x` `[1, P, hidden]` (f32) with its
/// `[4, P, head_dim/4]` axial RoPE tables (cos_x | sin_x | cos_y | sin_y, the
/// tower's `AxialRope` stack). The whole patch sequence is one attention call.
/// Bit-identical to the per-op sequence.
pub fn vision_plan_run(x: Tensor<3>, rope: Tensor<3>, plan: u64) -> Tensor<3> {
    Tensor::from_dispatch(<Dispatch as RocketOps>::rocket_vision_plan_run(
        x.into_dispatch(),
        rope.into_dispatch(),
        plan,
    ))
}

// ---------------------------------------------------------------------------
// Conversions and layouts (rayon-parallel)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Decoder-block plans (the plan seam): one entry per block, replayed by the
// driver's `rocket_npu::plan::BlockPlan` with the same kernels the per-op path
// uses, so the output is bit-identical. This crate supplies the block's two
// device primitives (the resident-weight matmul and the attention op).
// ---------------------------------------------------------------------------

/// The engine as a plan backend.
///
/// Each call takes the global engine lock exactly like the per-op path does.
/// (`Engine` itself cannot implement the trait: the values-level helpers take the
/// engine lock themselves and `std::sync::Mutex` is not reentrant, so a block run
/// is a sequence of short engine critical sections, one per op.)
struct EngineOps;

/// Gemma 4's plan backend. The prefill attention is the NPU op; single-token
/// decode uses a small f32 GQA kernel, because copying the whole KV prefix to
/// the NPU for one query row is slower than the CPU dot products at this
/// geometry. The matmul, norms and RoPE are the plan's normal kernels.
struct Gemma4Ops;

impl rocket_npu::plan::Backend for Gemma4Ops {
    fn matmul(
        &mut self,
        w: WeightSlot,
        a: &[f32],
        m: usize,
        k: usize,
    ) -> rocket_npu::Result<Vec<f32>> {
        Ok(matmul_values(a, m, k, w.0).0)
    }

    fn attention(&mut self, call: AttnCall<'_>) -> rocket_npu::Result<Vec<f32>> {
        let n_q = call.q.len() / (call.heads * call.head_dim);
        if n_q == 1 && !call.whole {
            return Ok(decode_attention_values(&call));
        }
        EngineOps.attention(call)
    }
}

/// One query row against the cached K/V, GQA, f32. `kv_start` is normally 0.
fn decode_attention_values(call: &AttnCall<'_>) -> Vec<f32> {
    let (h, kv, dh) = (call.heads, call.kv_heads, call.head_dim);
    let n_kv = call.k.len() / (kv * dh);
    let group = h / kv;
    let mut out = vec![0f32; h * dh];
    let mut score = vec![0f32; n_kv];
    for hi in 0..h {
        let khi = hi / group;
        let qrow = &call.q[hi * dh..(hi + 1) * dh];
        for j in 0..n_kv {
            let kabs = call.kv_start + j;
            let qabs = call.q_start;
            let keep = match call.mask {
                AttnMask::Causal => kabs <= qabs,
                AttnMask::CausalWindow(w) => kabs <= qabs && kabs + w > qabs,
                _ => true,
            };
            if !keep {
                score[j] = f32::NEG_INFINITY;
                continue;
            }
            let krow = &call.k[j * kv * dh + khi * dh..j * kv * dh + (khi + 1) * dh];
            let mut s = 0f32;
            for d in 0..dh {
                s += qrow[d] * krow[d];
            }
            score[j] = s * call.scale;
        }
        let mut max = f32::NEG_INFINITY;
        for &s in &score {
            max = max.max(s);
        }
        let mut sum = 0f32;
        for s in &mut score {
            *s = (*s - max).exp();
            sum += *s;
        }
        let inv = 1.0 / sum;
        let orow = &mut out[hi * dh..(hi + 1) * dh];
        for j in 0..n_kv {
            let w = score[j] * inv;
            if w == 0.0 {
                continue;
            }
            let vrow = &call.v[j * kv * dh + khi * dh..j * kv * dh + (khi + 1) * dh];
            for d in 0..dh {
                orow[d] += w * vrow[d];
            }
        }
    }
    out
}

impl rocket_npu::plan::Backend for EngineOps {
    fn matmul(
        &mut self,
        w: WeightSlot,
        a: &[f32],
        m: usize,
        k: usize,
    ) -> rocket_npu::Result<Vec<f32>> {
        Ok(matmul_values(a, m, k, w.0).0)
    }

    fn attention(&mut self, call: AttnCall<'_>) -> rocket_npu::Result<Vec<f32>> {
        let (h, kv, dh) = (call.heads, call.kv_heads, call.head_dim);
        let n = call.q.len() / (h * dh);
        let n_k = call.k.len() / (kv * dh);
        // The driver reduces the block's mask to its kind and the call's absolute
        // offsets; the dense variants apply when the call covers the whole
        // sequence (which is also what keeps a short prompt bit-identical to the
        // pre-plan per-op path).
        let mode = match (call.mask, call.whole) {
            (AttnMask::Causal, true) => MaskMode::Causal,
            (AttnMask::Causal, false) => MaskMode::CausalBlock {
                window: None,
                q0: call.q_start,
                k0: call.kv_start,
            },
            (AttnMask::CausalWindow(w), true) => MaskMode::CausalWindow(w),
            (AttnMask::CausalWindow(w), false) => MaskMode::CausalBlock {
                window: Some(w),
                q0: call.q_start,
                k0: call.kv_start,
            },
            (AttnMask::Window(w), true) => MaskMode::Window(w),
            (AttnMask::Window(w), false) => MaskMode::WindowBlock {
                window: w,
                q0: call.q_start,
                k0: call.kv_start,
            },
            (AttnMask::None, true) => MaskMode::None,
            (AttnMask::None, false) => MaskMode::NoneBlock,
        };
        Ok(attention_values(
            call.q,
            call.k,
            call.v,
            n,
            n_k,
            h,
            kv,
            dh,
            call.scale as f64,
            None,
            mode,
        ))
    }
}

/// Read an RMSNorm weight `[D]` into a host vector.
fn plan_norm_weights(t: FlexTensor, what: &'static str) -> Vec<f32> {
    let dims: Vec<usize> = t.shape().into();
    assert_eq!(dims.len(), 1, "{what}: the RMSNorm weight must be [D]");
    read_floats_f32(t, what)
}

/// Well-formedness of a plan, reported as a load-time panic.
fn plan_build(spec: DenseSpec, what: &str) -> BlockPlan {
    BlockPlan::new(spec).unwrap_or_else(|err| panic!("{what} registration: {err}"))
}

/// The `(K, N)` of a resident fp16 weight, with the id's plan role in the panic.
fn plan_weight_shape(e: &Engine, id: u64, what: &str) -> (usize, usize) {
    if let Some(r) = e.weights.get(&id) {
        return (r.k, r.n);
    }
    if let Some(r) = e.bf16_weights.get(&id) {
        return (r.k, r.n);
    }
    if let Some(r) = e.i8_weights.get(&id) {
        return (r.k, r.n);
    }
    if let Some(r) = e.qat_weights.get(&id) {
        return (r.k, r.n);
    }
    if let Some(r) = e.qat4_weights.get(&id) {
        return (r.k, r.n);
    }
    panic!("plan weight id {id} ({what}) is not packed as a resident weight")
}

#[allow(clippy::too_many_arguments)]
fn plan_register_impl(
    input_norm: FlexTensor,
    post_norm: FlexTensor,
    q_norm: FlexTensor,
    k_norm: FlexTensor,
    qkv: u64,
    o: u64,
    gate_up: u64,
    down: u64,
    hidden: usize,
    n_head: usize,
    n_kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    causal_chunk: usize,
    eps: f64,
) -> u64 {
    let input_norm = plan_norm_weights(input_norm, "plan input_norm");
    let post_norm = plan_norm_weights(post_norm, "plan post_norm");
    let q_norm = plan_norm_weights(q_norm, "plan q_norm");
    let k_norm = plan_norm_weights(k_norm, "plan k_norm");
    assert_eq!(input_norm.len(), hidden, "plan input_norm width");
    assert_eq!(post_norm.len(), hidden, "plan post_norm width");
    assert_eq!(q_norm.len(), head_dim, "plan q_norm width");
    assert_eq!(k_norm.len(), head_dim, "plan k_norm width");

    // Validate the four projection packs once, at load. The Qwen3 block packs
    // q|k|v (N = heads*head_dim + 2*kv_heads*head_dim) and gate|up (N = 2*inter).
    let (qw, kw) = (n_head * head_dim, n_kv_heads * head_dim);
    with_engine(|e| {
        for (id, what, k, n) in [
            (qkv, "q|k|v", hidden, qw + 2 * kw),
            (o, "o", qw, hidden),
            (gate_up, "gate|up", hidden, 2 * intermediate),
            (down, "down", intermediate, hidden),
        ] {
            assert_eq!(
                plan_weight_shape(e, id, what),
                (k, n),
                "plan {what} weight shape (want K={k} N={n})"
            );
        }
    });

    let block = plan_build(
        DenseSpec {
            hidden,
            heads: n_head,
            kv_heads: n_kv_heads,
            head_dim,
            attn_scale: (1.0 / (head_dim as f64).sqrt()) as f32,
            attn_mask: AttnMask::Causal,
            eps: eps as f32,
            input_norm,
            q_norm,
            k_norm,
            v_norm: None,
            qkv: Qkv::Fused(WeightSlot(qkv)),
            o: WeightSlot(o),
            pre_ffn_norm: Some(post_norm),
            mlp: Mlp::Silu {
                gate_up: WeightSlot(gate_up),
                down: WeightSlot(down),
            },
            post_attn_norm: None,
            post_ffn_norm: None,
            adapter: None,
            output_scale: 1.0,
            rope: RopeSpec::Slice,
            kv_out: false,
        },
        "plan",
    );
    with_engine(|e| {
        let id = e.next_plan;
        e.next_plan += 1;
        e.plans.insert(
            id,
            Plan {
                block,
                causal_chunk,
            },
        );
        id
    })
}

fn plan_run_impl(x: FlexTensor, cos: FlexTensor, sin: FlexTensor, id: u64) -> FlexTensor {
    let plan = with_engine(|e| {
        e.plans
            .get(&id)
            .cloned()
            .unwrap_or_else(|| panic!("NPU plan id {id} is not registered"))
    });
    let dims: Vec<usize> = x.shape().into();
    assert_eq!(dims.len(), 3, "plan input must be [1, S, hidden]");
    let (b, s, d) = (dims[0], dims[1], dims[2]);
    assert_eq!(b, 1, "the plan supports batch size 1");
    assert_eq!(
        d,
        plan.block.spec().hidden,
        "plan input width must be the registered hidden"
    );
    assert_eq!(
        x.dtype(),
        DType::F32,
        "plan activations are f32 (the f32 body's NPU path)"
    );

    let (_, act) = to_host_f32(x, "plan input");
    let (_, cosv) = to_host_f32(cos, "plan cos");
    let (_, sinv) = to_host_f32(sin, "plan sin");

    // The Burn plan ops replay one record; the driver's multi-record / cached
    // prefix API is for direct consumers (Clef).
    let records = [PlanRecord {
        rows: s,
        cos: &cosv,
        sin: &sinv,
    }];
    let out = plan
        .block
        .run(
            &mut EngineOps,
            PlanInputs {
                x: &act,
                adapter_input: None,
                axial: None,
                records: &records,
                pos0: 0,
                prefix: None,
                chunk: plan.causal_chunk,
                capture_rows: 0,
            },
        )
        .unwrap_or_else(|err| panic!("NPU plan id {id} run failed: {err}"));

    PLAN_CALLS.fetch_add(1, Ordering::Relaxed);
    PLAN_VALUES.fetch_add(out.moved, Ordering::Relaxed);
    if std::env::var_os("ROCKET_PLAN_LOG").is_some() {
        eprintln!(
            "burn-rocket: plan {id} run: s={s} chunk={} moved={} values",
            plan.causal_chunk, out.moved
        );
    }
    floats_tensor(out.values, vec![1, s, d], DType::F32)
}

// ---------------------------------------------------------------------------
// EmbeddingGemma 2 text-block plans (the P2 plan seam): one bidirectional
// block with qk-norms, GELU MLP and the gated PLE adapter residual, replayed by
// the driver's `BlockPlan` with the same kernels the per-op path uses, so the
// output is bit-identical.
// ---------------------------------------------------------------------------

/// Read the `[9]` raw weight ids carried by the registration tensor. Burn has no
/// tensor-of-handles and the extension op arity is at its limit, so the ids
/// travel as f32 values (exact below 2^24).
fn gemma_plan_ids(ids: FlexTensor) -> [u64; 9] {
    let dims: Vec<usize> = ids.shape().into();
    assert_eq!(dims, vec![9], "gemma plan ids must be [9]");
    let values = read_floats_f32(ids, "gemma plan ids");
    let mut out = [0u64; 9];
    for (i, &v) in values.iter().enumerate() {
        assert!(
            v.is_finite() && v >= 0.0 && v < (1u64 << 24) as f32 && v == v.round(),
            "gemma plan id {i} must be an exact non-negative integer below 2^24 (got {v})"
        );
        out[i] = v as u64;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn gemma_plan_register_impl(
    ids: FlexTensor,
    params: FlexTensor,
    hidden: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    intermediate: usize,
    ple_dim: usize,
    window: usize,
    sliding: usize,
    eps: f64,
) -> u64 {
    assert!(hidden > 0 && head_dim > 0, "gemma plan geometry");
    assert!(
        head_dim.is_multiple_of(2),
        "gemma plan: the head dim must be even (RoPE)"
    );
    let ids = gemma_plan_ids(ids);

    let pdims: Vec<usize> = params.shape().into();
    let want = 5 * hidden + 2 * head_dim + 1;
    assert_eq!(
        pdims,
        vec![want],
        "gemma plan params must be [5*hidden + 2*head_dim + 1] = [{want}]"
    );
    let p = read_floats_f32(params, "gemma plan params");
    let mut off = 0;
    let mut take = |n: usize| {
        let s = p[off..off + n].to_vec();
        off += n;
        s
    };
    let input_norm = take(hidden);
    let post_attn_norm = take(hidden);
    let q_norm = take(head_dim);
    let k_norm = take(head_dim);
    let pre_ffn_norm = take(hidden);
    let post_ffn_norm = take(hidden);
    let post_ple_norm = take(hidden);
    let output_scale = take(1)[0];
    drop(take);
    debug_assert_eq!(off, p.len());

    let (q, k, v, o, gate, up, down, ple_gate, ple_proj) = (
        ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6], ids[7], ids[8],
    );
    // The plan references resident fp16 weights: validate the ids and their
    // shapes once, so a mismatched registration fails at load, not mid-run.
    let (qw, kw) = (n_head * head_dim, n_kv * head_dim);
    with_engine(|e| {
        for (id, what, kk, nn) in [
            (q, "gemma plan q", hidden, qw),
            (k, "gemma plan k", hidden, kw),
            (v, "gemma plan v", hidden, kw),
            (o, "gemma plan o", qw, hidden),
            (gate, "gemma plan gate", hidden, intermediate),
            (up, "gemma plan up", hidden, intermediate),
            (down, "gemma plan down", intermediate, hidden),
            (ple_gate, "gemma plan ple gate", hidden, ple_dim),
            (ple_proj, "gemma plan ple projection", ple_dim, hidden),
        ] {
            assert_eq!(
                plan_weight_shape(e, id, what),
                (kk, nn),
                "gemma plan {what} weight shape (want K={kk} N={nn})"
            );
        }
    });

    let block = plan_build(
        DenseSpec {
            hidden,
            heads: n_head,
            kv_heads: n_kv,
            head_dim,
            attn_scale: 1.0,
            attn_mask: if sliding != 0 {
                AttnMask::Window(window)
            } else {
                AttnMask::None
            },
            eps: eps as f32,
            input_norm,
            q_norm,
            k_norm,
            v_norm: Some(Vec::new()),
            qkv: Qkv::Separate {
                q: WeightSlot(q),
                k: WeightSlot(k),
                v: WeightSlot(v),
            },
            o: WeightSlot(o),
            pre_ffn_norm: Some(pre_ffn_norm),
            mlp: Mlp::Gelu {
                gate: WeightSlot(gate),
                up: WeightSlot(up),
                down: WeightSlot(down),
            },
            post_attn_norm: Some(post_attn_norm),
            post_ffn_norm: Some(post_ffn_norm),
            adapter: Some(Adapter {
                gate: WeightSlot(ple_gate),
                proj: WeightSlot(ple_proj),
                dim: ple_dim,
                post_norm: post_ple_norm,
            }),
            output_scale,
            rope: RopeSpec::Slice,
            kv_out: false,
        },
        "gemma plan",
    );
    with_engine(|e| {
        let id = e.next_gemma_plan;
        e.next_gemma_plan += 1;
        e.gemma_plans.insert(id, block);
        id
    })
}

#[allow(clippy::too_many_arguments)]
fn gemma_plan_run_impl(
    x: FlexTensor,
    ple_i: FlexTensor,
    cos: FlexTensor,
    sin: FlexTensor,
    chunk: usize,
    id: u64,
) -> FlexTensor {
    let plan = with_engine(|e| {
        e.gemma_plans
            .get(&id)
            .cloned()
            .unwrap_or_else(|| panic!("NPU gemma plan id {id} is not registered"))
    });
    let spec = plan.spec();
    let dims: Vec<usize> = x.shape().into();
    assert_eq!(dims.len(), 3, "gemma plan input must be [1, S, hidden]");
    let (b, s, d) = (dims[0], dims[1], dims[2]);
    assert_eq!(b, 1, "the gemma plan supports batch size 1");
    assert_eq!(d, spec.hidden, "gemma plan input width");
    assert_eq!(
        x.dtype(),
        DType::F32,
        "gemma plan activations are f32 (the f32 body's NPU path)"
    );
    let ple_dim = spec.adapter.as_ref().map_or(0, |adapter| adapter.dim);
    let pdims: Vec<usize> = ple_i.shape().into();
    assert_eq!(
        pdims,
        vec![1, s, ple_dim],
        "gemma plan per-layer input must be [1, S, ple_dim]"
    );
    assert_eq!(ple_i.dtype(), DType::F32, "gemma plan ple input is f32");

    let (_, act) = to_host_f32(x, "gemma plan input");
    let (_, ple) = to_host_f32(ple_i, "gemma plan ple input");
    let (_, cosv) = to_host_f32(cos, "gemma plan cos");
    let (_, sinv) = to_host_f32(sin, "gemma plan sin");

    // `TextAttention::forward` chunks at `chunk.max(1)`; the driver's schedule
    // treats `chunk == 0` as one whole-sequence call.
    let records = [PlanRecord {
        rows: s,
        cos: &cosv,
        sin: &sinv,
    }];
    let out = plan
        .run(
            &mut EngineOps,
            PlanInputs {
                x: &act,
                adapter_input: Some(&ple),
                axial: None,
                records: &records,
                pos0: 0,
                prefix: None,
                chunk: chunk.max(1),
                capture_rows: 0,
            },
        )
        .unwrap_or_else(|err| panic!("NPU gemma plan id {id} run failed: {err}"));

    GEMMA_PLAN_CALLS.fetch_add(1, Ordering::Relaxed);
    GEMMA_PLAN_VALUES.fetch_add(out.moved, Ordering::Relaxed);
    if std::env::var_os("ROCKET_PLAN_LOG").is_some() {
        eprintln!(
            "burn-rocket: gemma plan {id} run: s={s} chunk={chunk} moved={} values",
            out.moved
        );
    }
    floats_tensor(out.values, vec![1, s, d], DType::F32)
}

// ---------------------------------------------------------------------------
// Gemma 4 E4B decoder-block plans: causal (or sliding) pre-norm blocks with the
// PLE adapter, query-only KV-shared layers and the new K/V rows returned for the
// caller's cache.
// ---------------------------------------------------------------------------

fn gemma4_plan_ids(ids: FlexTensor) -> [u64; 10] {
    let dims: Vec<usize> = ids.shape().into();
    assert_eq!(dims, vec![10], "gemma4 plan ids must be [10]");
    let values = read_floats_f32(ids, "gemma4 plan ids");
    let mut out = [0u64; 10];
    for (i, &v) in values.iter().enumerate() {
        assert!(
            v.is_finite() && v >= 0.0 && v < (1u64 << 24) as f32 && v == v.round(),
            "gemma4 plan id {i} must be an exact non-negative integer below 2^24 (got {v})"
        );
        out[i] = v as u64;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn gemma4_plan_register_impl(
    ids: FlexTensor,
    params: FlexTensor,
    hidden: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    intermediate: usize,
    ple_dim: usize,
    window: usize,
    sliding: usize,
    eps: f64,
) -> u64 {
    assert!(hidden > 0 && head_dim > 0, "gemma4 plan geometry");
    assert!(
        head_dim.is_multiple_of(2),
        "gemma4 plan: the head dim must be even (RoPE)"
    );
    let ids = gemma4_plan_ids(ids);

    let pdims: Vec<usize> = params.shape().into();
    let want = 5 * hidden + 2 * head_dim + 1;
    assert_eq!(
        pdims,
        vec![want],
        "gemma4 plan params must be [5*hidden + 2*head_dim + 1] = [{want}]"
    );
    let p = read_floats_f32(params, "gemma4 plan params");
    let mut off = 0;
    let mut take = |n: usize| {
        let s = p[off..off + n].to_vec();
        off += n;
        s
    };
    let input_norm = take(hidden);
    let post_attn_norm = take(hidden);
    let q_norm = take(head_dim);
    let k_norm = take(head_dim);
    let pre_ffn_norm = take(hidden);
    let post_ffn_norm = take(hidden);
    let post_ple_norm = take(hidden);
    let output_scale = take(1)[0];
    drop(take);
    debug_assert_eq!(off, p.len());

    let (qkv_fused, q, k, v, o, gate, up, down, ple_gate, ple_proj) = (
        ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6], ids[7], ids[8], ids[9],
    );
    let (qw, kw) = (n_head * head_dim, n_kv * head_dim);
    let projection = if qkv_fused != 0 {
        Qkv::Fused(WeightSlot(qkv_fused))
    } else if q != 0 && k == 0 && v == 0 {
        Qkv::QueryOnly(WeightSlot(q))
    } else {
        Qkv::Separate {
            q: WeightSlot(q),
            k: WeightSlot(k),
            v: WeightSlot(v),
        }
    };
    with_engine(|e| {
        let checks: Vec<(u64, &str, usize, usize)> = match projection {
            Qkv::Fused(id) => vec![(id.0, "gemma4 plan q|k|v", hidden, qw + 2 * kw)],
            Qkv::Separate { q, k, v } => vec![
                (q.0, "gemma4 plan q", hidden, qw),
                (k.0, "gemma4 plan k", hidden, kw),
                (v.0, "gemma4 plan v", hidden, kw),
            ],
            Qkv::QueryOnly(q) => vec![(q.0, "gemma4 plan q", hidden, qw)],
        };
        for (id, what, kk, nn) in checks.into_iter().chain([
            (o, "gemma4 plan o", qw, hidden),
            (gate, "gemma4 plan gate", hidden, intermediate),
            (up, "gemma4 plan up", hidden, intermediate),
            (down, "gemma4 plan down", intermediate, hidden),
            (ple_gate, "gemma4 plan ple gate", hidden, ple_dim),
            (ple_proj, "gemma4 plan ple projection", ple_dim, hidden),
        ]) {
            assert_eq!(
                plan_weight_shape(e, id, what),
                (kk, nn),
                "gemma4 plan {what} weight shape (want K={kk} N={nn})"
            );
        }
    });

    let block = plan_build(
        DenseSpec {
            hidden,
            heads: n_head,
            kv_heads: n_kv,
            head_dim,
            attn_scale: 1.0,
            attn_mask: if sliding != 0 {
                AttnMask::CausalWindow(window)
            } else {
                AttnMask::Causal
            },
            eps: eps as f32,
            input_norm,
            q_norm,
            k_norm,
            v_norm: Some(Vec::new()),
            qkv: projection,
            o: WeightSlot(o),
            pre_ffn_norm: Some(pre_ffn_norm),
            mlp: Mlp::Gelu {
                gate: WeightSlot(gate),
                up: WeightSlot(up),
                down: WeightSlot(down),
            },
            post_attn_norm: Some(post_attn_norm),
            post_ffn_norm: Some(post_ffn_norm),
            adapter: Some(Adapter {
                gate: WeightSlot(ple_gate),
                proj: WeightSlot(ple_proj),
                dim: ple_dim,
                post_norm: post_ple_norm,
            }),
            output_scale,
            rope: RopeSpec::Slice,
            kv_out: true,
        },
        "gemma4 plan",
    );
    with_engine(|e| {
        let id = e.next_gemma4_plan;
        e.next_gemma4_plan += 1;
        e.gemma4_plans.insert(id, block);
        id
    })
}

#[allow(clippy::too_many_arguments)]
fn gemma4_plan_run_impl(
    x: FlexTensor,
    ple_i: FlexTensor,
    cos: FlexTensor,
    sin: FlexTensor,
    prefix: FlexTensor,
    chunk: usize,
    pos0: usize,
    id: u64,
) -> FlexTensor {
    let plan = with_engine(|e| {
        e.gemma4_plans
            .get(&id)
            .cloned()
            .unwrap_or_else(|| panic!("NPU gemma4 plan id {id} is not registered"))
    });
    let spec = plan.spec();
    let dims: Vec<usize> = x.shape().into();
    assert_eq!(dims.len(), 3, "gemma4 plan input must be [1, S, hidden]");
    let (b, s, d) = (dims[0], dims[1], dims[2]);
    assert_eq!(b, 1, "the gemma4 plan supports batch size 1");
    assert_eq!(d, spec.hidden, "gemma4 plan input width");
    assert_eq!(x.dtype(), DType::F32, "gemma4 plan activations are f32");
    let ple_dim = spec.adapter.as_ref().map_or(0, |adapter| adapter.dim);
    let pdims: Vec<usize> = ple_i.shape().into();
    assert_eq!(
        pdims,
        vec![1, s, ple_dim],
        "gemma4 plan per-layer input must be [1, S, ple_dim]"
    );
    assert_eq!(ple_i.dtype(), DType::F32, "gemma4 plan ple input is f32");
    assert_eq!(cos.dtype(), DType::F32, "gemma4 plan cos is f32");
    assert_eq!(sin.dtype(), DType::F32, "gemma4 plan sin is f32");

    let kv = spec.kv_heads * spec.head_dim;
    let prefix_dims: Vec<usize> = prefix.shape().into();
    assert_eq!(
        prefix_dims.first().copied(),
        Some(2),
        "gemma4 plan prefix must be [2, rows, kv]"
    );
    let prefix_rows = prefix_dims.get(1).copied().unwrap_or(0);
    assert_eq!(
        prefix_dims.get(2).copied(),
        Some(kv),
        "gemma4 plan prefix KV width"
    );
    let (_, act) = to_host_f32(x, "gemma4 plan input");
    let (_, ple) = to_host_f32(ple_i, "gemma4 plan ple input");
    let (_, cosv) = to_host_f32(cos, "gemma4 plan cos");
    let (_, sinv) = to_host_f32(sin, "gemma4 plan sin");
    let (_, pv) = to_host_f32(prefix, "gemma4 plan prefix");
    let (pk, pv) = if prefix_rows > 0 {
        (&pv[..prefix_rows * kv], &pv[prefix_rows * kv..])
    } else {
        (&pv[..0], &pv[..0])
    };
    let pref = (prefix_rows > 0).then_some(rocket_npu::plan::Prefix {
        k: pk,
        v: pv,
        rows: prefix_rows,
    });

    let records = [rocket_npu::plan::PlanRecord {
        rows: s,
        cos: &cosv,
        sin: &sinv,
    }];
    let out = plan
        .run(
            &mut Gemma4Ops,
            rocket_npu::plan::PlanInputs {
                x: &act,
                adapter_input: Some(&ple),
                axial: None,
                records: &records,
                pos0,
                prefix: pref,
                chunk: chunk.max(1),
                capture_rows: 0,
            },
        )
        .unwrap_or_else(|err| panic!("NPU gemma4 plan id {id} run failed: {err}"));

    let step = spec.hidden + 2 * kv;
    let mut packed = vec![0f32; s * step];
    for row in 0..s {
        packed[row * step..row * step + spec.hidden]
            .copy_from_slice(&out.values[row * spec.hidden..(row + 1) * spec.hidden]);
    }
    if let Some((k, v)) = out.new_kv.first()
        && !k.is_empty()
    {
        for row in 0..s {
            packed[row * step + spec.hidden..row * step + spec.hidden + kv]
                .copy_from_slice(&k[row * kv..(row + 1) * kv]);
            packed[row * step + spec.hidden + kv..row * step + step]
                .copy_from_slice(&v[row * kv..(row + 1) * kv]);
        }
    }

    GEMMA4_PLAN_CALLS.fetch_add(1, Ordering::Relaxed);
    GEMMA4_PLAN_VALUES.fetch_add(out.moved, Ordering::Relaxed);
    if std::env::var_os("ROCKET_PLAN_LOG").is_some() {
        eprintln!(
            "rocket: gemma4 plan {id} run: s={s} pos0={pos0} prefix={prefix_rows} moved={} values",
            out.moved
        );
    }
    floats_tensor(packed, vec![1, s, step], DType::F32)
}

// ---------------------------------------------------------------------------
// EmbeddingGemma 2 vision-tower plans (the V1 plan seam): one unmasked,
// axial-RoPE, fused-MLP vision block, replayed by the driver's `BlockPlan` with
// the same kernels the per-op path uses, so the output is bit-identical.
// ---------------------------------------------------------------------------

/// Read the `[7]` raw weight ids of a vision plan (`0` = absent slot).
fn vision_plan_ids(ids: FlexTensor) -> [u64; 7] {
    let dims: Vec<usize> = ids.shape().into();
    assert_eq!(dims, vec![7], "vision plan ids must be [7]");
    let values = read_floats_f32(ids, "vision plan ids");
    let mut out = [0u64; 7];
    for (i, &v) in values.iter().enumerate() {
        assert!(
            v.is_finite() && v >= 0.0 && v < (1u64 << 24) as f32 && v == v.round(),
            "vision plan id {i} must be an exact non-negative integer below 2^24 (got {v})"
        );
        out[i] = v as u64;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn vision_plan_register_impl(
    ids: FlexTensor,
    params: FlexTensor,
    hidden: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    intermediate: usize,
    eps: f64,
) -> u64 {
    assert!(hidden > 0 && head_dim > 0, "vision plan geometry");
    assert!(
        head_dim.is_multiple_of(4),
        "vision plan: the head dim must be a multiple of 4 (axial RoPE)"
    );
    let ids = vision_plan_ids(ids);

    let pdims: Vec<usize> = params.shape().into();
    let want = 4 * hidden + 2 * head_dim;
    assert_eq!(
        pdims,
        vec![want],
        "vision plan params must be [4*hidden + 2*head_dim] = [{want}]"
    );
    let p = read_floats_f32(params, "vision plan params");
    let mut off = 0;
    let mut take = |n: usize| {
        let s = p[off..off + n].to_vec();
        off += n;
        s
    };
    let input_norm = take(hidden);
    let post_attn_norm = take(hidden);
    let pre_ffn_norm = take(hidden);
    let post_ffn_norm = take(hidden);
    let q_norm = take(head_dim);
    let k_norm = take(head_dim);
    drop(take);
    debug_assert_eq!(off, p.len());

    let (qkv, q, k, v, o, gate_up, down) = (ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6]);
    let (qw, kw) = (n_head * head_dim, n_kv * head_dim);
    // Exactly one of the two attention forms: the tower's fused q|k|v pack, or
    // three per-projection weights (clipped linears, `ROCKET_NPU_FUSED=0`).
    let qkv = if qkv != 0 {
        assert!(
            q == 0 && k == 0 && v == 0,
            "vision plan: a fused q|k|v weight excludes separate q/k/v ids"
        );
        with_engine(|e| {
            assert_eq!(
                plan_weight_shape(e, qkv, "vision plan q|k|v"),
                (hidden, qw + 2 * kw),
                "vision plan q|k|v weight shape (want K={hidden} N={})",
                qw + 2 * kw
            );
        });
        Qkv::Fused(WeightSlot(qkv))
    } else {
        assert!(
            q != 0 && k != 0 && v != 0,
            "vision plan: the attention needs one fused q|k|v weight or all three \
             separate q/k/v ids"
        );
        with_engine(|e| {
            for (id, what, kk, nn) in [
                (q, "vision plan q", hidden, qw),
                (k, "vision plan k", hidden, kw),
                (v, "vision plan v", hidden, kw),
            ] {
                assert_eq!(
                    plan_weight_shape(e, id, what),
                    (kk, nn),
                    "vision plan {what} weight shape (want K={kk} N={nn})"
                );
            }
        });
        Qkv::Separate {
            q: WeightSlot(q),
            k: WeightSlot(k),
            v: WeightSlot(v),
        }
    };
    assert!(
        o != 0 && gate_up != 0 && down != 0,
        "vision plan: o, gate|up and down weights are required"
    );
    with_engine(|e| {
        for (id, what, kk, nn) in [
            (o, "vision plan o", qw, hidden),
            (gate_up, "vision plan gate|up", hidden, 2 * intermediate),
            (down, "vision plan down", intermediate, hidden),
        ] {
            assert_eq!(
                plan_weight_shape(e, id, what),
                (kk, nn),
                "vision plan {what} weight shape (want K={kk} N={nn})"
            );
        }
    });

    let block = plan_build(
        DenseSpec {
            hidden,
            heads: n_head,
            kv_heads: n_kv,
            head_dim,
            // The qk-norms set the score scale; the tower passes 1.0.
            attn_scale: 1.0,
            attn_mask: AttnMask::None,
            eps: eps as f32,
            input_norm,
            q_norm,
            k_norm,
            v_norm: Some(Vec::new()),
            qkv,
            o: WeightSlot(o),
            pre_ffn_norm: Some(pre_ffn_norm),
            mlp: Mlp::GeluFused {
                gate_up: WeightSlot(gate_up),
                down: WeightSlot(down),
            },
            post_attn_norm: Some(post_attn_norm),
            post_ffn_norm: Some(post_ffn_norm),
            adapter: None,
            output_scale: 1.0,
            rope: RopeSpec::Axial,
            kv_out: false,
        },
        "vision plan",
    );
    with_engine(|e| {
        let id = e.next_vision_plan;
        e.next_vision_plan += 1;
        e.vision_plans.insert(id, block);
        id
    })
}

fn vision_plan_run_impl(x: FlexTensor, rope: FlexTensor, id: u64) -> FlexTensor {
    let plan = with_engine(|e| {
        e.vision_plans
            .get(&id)
            .cloned()
            .unwrap_or_else(|| panic!("NPU vision plan id {id} is not registered"))
    });
    let spec = plan.spec();
    let dims: Vec<usize> = x.shape().into();
    assert_eq!(dims.len(), 3, "vision plan input must be [1, P, hidden]");
    let (b, s, d) = (dims[0], dims[1], dims[2]);
    assert_eq!(b, 1, "the vision plan supports batch size 1");
    assert_eq!(d, spec.hidden, "vision plan input width");
    assert_eq!(
        x.dtype(),
        DType::F32,
        "vision plan activations are f32 (the f32 tower's NPU path)"
    );
    let quarter = spec.head_dim / 4;
    let rdims: Vec<usize> = rope.shape().into();
    assert_eq!(
        rdims,
        vec![4, s, quarter],
        "vision plan rope must be [4, P, head_dim/4] = [4, {s}, {quarter}] \
         (cos_x | sin_x | cos_y | sin_y)"
    );
    assert_eq!(rope.dtype(), DType::F32, "vision plan rope is f32");

    let (_, act) = to_host_f32(x, "vision plan input");
    let (_, axial) = to_host_f32(rope, "vision plan rope");

    // One record over all patches, no prefix/capture, one whole-sequence
    // attention call: exactly `VisionLayer::forward`.
    let none: [f32; 0] = [];
    let records = [PlanRecord {
        rows: s,
        cos: &none,
        sin: &none,
    }];
    let out = plan
        .run(
            &mut EngineOps,
            PlanInputs {
                x: &act,
                adapter_input: None,
                axial: Some(&axial),
                records: &records,
                pos0: 0,
                prefix: None,
                chunk: 0,
                capture_rows: 0,
            },
        )
        .unwrap_or_else(|err| panic!("NPU vision plan id {id} run failed: {err}"));

    VISION_PLAN_CALLS.fetch_add(1, Ordering::Relaxed);
    VISION_PLAN_VALUES.fetch_add(out.moved, Ordering::Relaxed);
    if std::env::var_os("ROCKET_PLAN_LOG").is_some() {
        eprintln!(
            "burn-rocket: vision plan {id} run: p={s} moved={} values",
            out.moved
        );
    }
    floats_tensor(out.values, vec![1, s, d], DType::F32)
}

/// Parallel f32 -> f16 conversion (chunked to keep it SIMD-friendly).
fn f32_to_f16_par(src: &[f32]) -> Vec<f16> {
    use rayon::prelude::*;
    const CHUNK: usize = 8192;
    let mut out = vec![f16::ZERO; src.len()];
    out.par_chunks_mut(CHUNK)
        .zip(src.par_chunks(CHUNK))
        .for_each(|(o, s)| {
            for (d, &x) in o.iter_mut().zip(s) {
                *d = f16::from_f32(x);
            }
        });
    out
}

/// Parallel f16 -> f32 conversion.
fn f16_to_f32_par(src: &[f16]) -> Vec<f32> {
    use rayon::prelude::*;
    const CHUNK: usize = 8192;
    let mut out = vec![0f32; src.len()];
    out.par_chunks_mut(CHUNK)
        .zip(src.par_chunks(CHUNK))
        .for_each(|(o, s)| {
            for (d, &x) in o.iter_mut().zip(s) {
                *d = x.to_f32();
            }
        });
    out
}

/// `src` is `[n, heads*d]` row-major; writes `dst[head][n][d]`.
fn fill_heads(src: &[f32], n: usize, heads: usize, d: usize, dst: &mut [f16]) {
    use rayon::prelude::*;
    let hd = heads * d;
    dst.par_chunks_mut(n * d)
        .enumerate()
        .for_each(|(hi, dst_h)| {
            for (s, dst_row) in dst_h.chunks_mut(d).enumerate() {
                let src_row = &src[s * hd + hi * d..s * hd + hi * d + d];
                for (o, &x) in dst_row.iter_mut().zip(src_row) {
                    *o = f16::from_f32(x);
                }
            }
        });
}

/// `src` is `[n, heads*d]` row-major; writes the per-head transpose
/// `dst[head][d][n]` (the AV B-operand layout).
fn fill_heads_transposed(src: &[f32], n: usize, heads: usize, d: usize, dst: &mut [f16]) {
    use rayon::prelude::*;
    let hd = heads * d;
    dst.par_chunks_mut(d * n)
        .enumerate()
        .for_each(|(hi, dst_h)| {
            for s in 0..n {
                let src_row = &src[s * hd + hi * d..s * hd + hi * d + d];
                for (di, &x) in src_row.iter().enumerate() {
                    dst_h[di * n + s] = f16::from_f32(x);
                }
            }
        });
}

/// `src` is `[heads][n][d]`; returns `[n, heads*d]` row-major f32.
fn unpack_heads(src: &[f16], n: usize, heads: usize, d: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let hd = heads * d;
    let mut dst = vec![0f32; n * hd];
    dst.par_chunks_mut(hd).enumerate().for_each(|(s, row)| {
        for hi in 0..heads {
            let src_row = &src[hi * n * d + s * d..hi * n * d + s * d + d];
            for (o, &x) in row[hi * d..hi * d + d].iter_mut().zip(src_row) {
                *o = x.to_f32();
            }
        }
    });
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_values_read_and_write_round_trip() {
        let values = vec![1.5f32, -2.25, 0.0, 3.0];
        let t = floats_tensor(values.clone(), vec![2, 2], DType::BF16);
        assert_eq!(t.dtype(), DType::BF16);
        let (dims, back) = to_host_f32(t, "test");
        assert_eq!(dims, vec![2, 2]);
        assert_eq!(back, values); // bf16 represents these exactly

        let t32 = floats_tensor(values.clone(), vec![2, 2], DType::F32);
        let (_, back32) = to_host_f32(t32, "test");
        assert_eq!(back32, values);
    }

    #[test]
    fn f32_row_pad_repeats_the_last_row() {
        let src = vec![1., 2., 3., 4., 5., 6.];
        assert_eq!(
            pad_rows_f32(&src, 2, 3, 4),
            vec![1., 2., 3., 4., 5., 6., 4., 5., 6., 4., 5., 6.]
        );
        assert_eq!(pad_rows_f32(&src, 2, 3, 2), src);
    }
}

#[cfg(test)]
mod qat_tests {
    use super::static_code;

    /// The int8 activation grid is the model's SRQ grid: ties-to-even (like
    /// `torch.round`), clamped to [-128, 127].
    #[test]
    fn static_codes_round_half_to_even_and_saturate() {
        let inv = 1.0;
        assert_eq!(static_code(0.5, inv), 0);
        assert_eq!(static_code(1.5, inv), 2);
        assert_eq!(static_code(2.5, inv), 2);
        assert_eq!(static_code(-0.5, inv), 0);
        assert_eq!(static_code(-1.5, inv), -2);
        assert_eq!(static_code(1000.0, inv), 127);
        assert_eq!(static_code(-1000.0, inv), -128);
        // A value already on the grid (`code * scale`) maps back to its code.
        let scale = 0.0173f32;
        for c in [-128i32, -77, -1, 0, 3, 64, 127] {
            assert_eq!(static_code(c as f32 * scale, 1.0 / scale) as i32, c);
        }
    }
}

#[cfg(test)]
mod gemma_plan_tests {
    use super::{floats_tensor, gemma_plan_ids};
    use burn::tensor::DType;

    /// The weight handles travel as f32 values (no tensor-of-handles): exact
    /// integers below 2^24 round-trip, a fractional value is refused.
    #[test]
    fn gemma_plan_ids_are_exact_integers() {
        let ids = floats_tensor(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            vec![9],
            DType::F32,
        );
        assert_eq!(gemma_plan_ids(ids), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    #[should_panic(expected = "exact non-negative integer")]
    fn gemma_plan_ids_refuse_a_fractional_handle() {
        let ids = floats_tensor(
            vec![1.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            vec![9],
            DType::F32,
        );
        let _ = gemma_plan_ids(ids);
    }
}

#[cfg(test)]
mod vision_plan_tests {
    use super::{floats_tensor, vision_plan_ids};
    use burn::tensor::DType;

    /// The vision ids travel the same way, with `0` marking an absent slot (the
    /// fused q|k|v form leaves q/k/v at 0).
    #[test]
    fn vision_plan_ids_are_exact_integers() {
        let ids = floats_tensor(
            vec![11.0, 0.0, 0.0, 0.0, 12.0, 13.0, 14.0],
            vec![7],
            DType::F32,
        );
        assert_eq!(vision_plan_ids(ids), [11, 0, 0, 0, 12, 13, 14]);
    }

    #[test]
    #[should_panic(expected = "vision plan ids must be [7]")]
    fn vision_plan_ids_refuse_the_wrong_arity() {
        let ids = floats_tensor(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            vec![9],
            DType::F32,
        );
        let _ = vision_plan_ids(ids);
    }
}
