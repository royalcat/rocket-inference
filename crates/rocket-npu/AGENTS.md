# AGENTS.md — rocket-npu (crates/rocket-npu)

Developer/agent notes for the pure-Rust RK3588 NPU driver. The human summary is
[`README.md`](README.md). The long-form port history (milestones M0-M12, board
measurements, the upstream re-pin round) lives in the root [`AGENTS.md`](../../AGENTS.md)
under "C-library parity port", "Upstream re-pin round" and "Port status"; the Burn-facing
API is the app's in-crate extension, documented in the root `AGENTS.md` section
"In-crate NPU extension (`src/rocket`)" (the extension lives in the app, not in this
driver).

## What this crate is

An interface-compatible Rust port of `librocketnpu` (reference commit `88cae6d`). Planners
and register programs are **byte-identical** to the C library for the RK3588 surface; board
numerics are cosine >= 0.99999 against f64 references. The surface that is deliberately not
ported (RK3576 entries, the C ABI, `rocket_stream_*` aliases, `_planes`/transposed variants,
the graph runner) is listed at the top of `src/lib.rs` ("Surface covered and deliberately
missing"). Start there rather than re-deriving it.

## Layout

| path | contents |
|---|---|
| `src/device/` | uAPI, buffer objects, submit, fences, sysfs, core affinity |
| `src/regcmd/` | register-program emitters: fp16/int8/int4/bf16/tf32 matmul, activation LUT, PPU pool, conv (fp16 + int8) |
| `src/matmul/` | planner (`plan`), cube layout, BO scratch, `run`, resident `Context`, int8/int4/tf32 one-shots, bf16 stream and resident bf16 |
| `src/attn/` | flash attention (per-head, chained, tiled long-context, row-major handoff) and the fast host softmax |
| `src/ops/` | activation/elementwise, reduce/softmax, norms, FFN, encoder, conv, conv-transpose, pool, resize (primitives only: the C library's SAM/SigLIP model encoders were removed 2026-11-30) |
| `src/plan/` | the driver's block plan and its host glue: `block` (`BlockPlan`/`DenseSpec` — one pre-norm decoder block: attention sub-block, `Mlp::{Silu,Gelu,GeluFused,None}`, `RopeSpec::{Slice,Axial}`, gated residual adapter (`Adapter`), `output_scale` — its attention schedule `chunk_plan` and the two-primitive `Backend` trait a family implements), `host` (fused gelu/silu·up, RMSNorm row, RoPE row, axial 2-D RoPE row, group-wise int8 row quantizer — moved from the app's extension crate (`src/rocket`), unit tested here) and `exec` (the chunked values-level forms over plain slices) |
| `src/hw.rs`, `src/knobs.rs`, `src/error.rs` | hardware constants, `ROCKET_*` environment knobs, typed errors |
| `src/bin/` | board self-tests and probes: `regcmd_dump`, `selftest`, `attn_selftest`, `int8/int4/int16/bf16/tf32_selftest`, `activation_selftest`, `reduce_selftest`, `ops_selftest`, `conv_selftest`, `q8_bench`, `expert_bench` |
| `tools/c-oracle/` | host C oracle + `parity.py` (plan/program byte-parity) and the board A/B scripts (`ab_board.c`, `ab_compare.py`); see its README |

## Commands

```sh
cargo test -p rocket-npu                         # 277 host tests: planner, emitters, layout, refs, plan glue
cargo build -p rocket-npu --bin regcmd_dump
python3 crates/rocket-npu/tools/c-oracle/parity.py                          # must print RESULT: PASS
python3 crates/rocket-npu/tools/c-oracle/parity.py --env ROCKET_MM_STREAM=0 # legacy matrix
cargo clippy -p rocket-npu --all-targets --target aarch64-unknown-linux-gnu -- -D warnings
```

The parity oracle needs a host build of the C library pinned at `88cae6d`; see
`tools/c-oracle/README.md`. Board self-tests are cross-built
(`--target aarch64-unknown-linux-gnu --bin <name>`), copied to the board and run with
`taskset -c 0-3`; the exact invocations are in the root AGENTS.md "Verification commands".

## The block plan (`src/plan/block.rs`)

One `BlockPlan` is a pre-norm dense decoder block replayed in the driver: pre-attention
RMSNorm, `Qkv::{Fused,Separate}`, the qk-(v-)norms, RoPE, the **attention schedule**
(`chunk_plan`/`chunk_plan_at`: whole sequence at/below the chunk width, else query
chunks with the causal / causal-window / band / full key range), the o projection with an
optional post-norm before the residual (EmbeddingGemma 2), a dense `Mlp::{Silu,Gelu,GeluFused}` or
`Mlp::None` (Clef stops after the attention residual and runs its own router + experts),
the gated residual adapter (`Adapter`: gate matmul, GELU, the caller's per-row input,
projection, post-norm; introduced for Gemma's per-layer embedding, hence the `ple` names
on the app side), and `x * output_scale`. The two device primitives come from the
caller's `Backend` (`matmul(WeightSlot, …)` + `attention(AttnCall)`, where an `AttnCall`
is one query chunk with its absolute `q_start`/`kv_start`, the mask kind and a `whole`
flag for the dense mask variants) — `WeightSlot` is an opaque caller-owned id, so the
driver never touches a registry. The trait also carries the two host kernels with
defaults, `rms_norm` (`plan::exec::rms_norm_values`) and `rope`
(`plan::exec::rope_values`), which `BlockPlan::run` calls instead of the free functions:
a family whose norm or RoPE differs overrides them (the Burn wrapper uses the defaults;
Clef overrides the norm with its f64-accumulated pass and keeps the RoPE default, proven
bit-identical to its `Rope::apply_at`). `PlanOutput.moved` is the documented crossing count
(every value a norm/activation/matmul/attention call wrote, plus the input rows and each
attention call's q/k/v slices; in-place transforms add nothing; a capture adds the rows
it copies).

`PlanInputs` is multi-record (R2a): `records: &[PlanRecord { rows, cos, sin }]` covering
`x`'s rows, RoPE per record with that record's tables, and attention per record — one
`AttnCall` sequence per record, never across a record boundary — with `pos0` the first
row's absolute position. `prefix: Option<Prefix { k, v, rows }>` is a cached post-RoPE
K/V block that precedes every record's keys (a warm pass; `pos0` must equal `prefix.rows`,
`kv_start = 0`, `q_start = pos0 + chunk offset`), and `capture_rows` copies record 0's
first N post-RoPE K/V rows into `PlanOutput.kv` (a cold pass; needs `pos0 = 0`, no prefix,
and `capture_rows <= records[0].rows`). The record keys are loop-local: a record's keys
are its own post-RoPE rows (preceded by the prefix) and chunk key ranges come from
`chunk_plan_at` over the combined axis. `whole` is true only for one unprefixed record in
one call.

`DenseSpec::rope` selects the rotation (V1a): `RopeSpec::Slice` (the default; the record's
`[rows, head_dim/2]` cos/sin rows through `Backend::rope`) or `RopeSpec::Axial` (the
vision tower's 2-D form: `PlanInputs::axial` carries `4 * s * (head_dim/4)` values as
`[cos_x | sin_x | cos_y | sin_y]`, each `[s, head_dim/4]`, and `Backend::axial_rope`'s
default `plan::exec::axial_rope_values` — `plan::host::axial_rope_row` is the quarter-pair
kernel; `head_dim % 4 == 0` is required and the records carry empty `cos`/`sin`).
`Mlp::GeluFused` is the tower's fused `[gate | up]` GELU MLP (`pack2`); `Mlp::Gelu`,
`Mlp::Silu` and `Mlp::None` are unchanged.

The app's plan ops (`src/rocket/ext.rs`, `rocket_inference::rocket`) register a
`DenseSpec` and replay it through `EngineOps`, which locks the global engine per op —
the engine mutex is not reentrant, so a block run is a sequence of short critical
sections, one per op, exactly like the per-op path. Their wrappers build a single
unprefixed record with `capture_rows = 0`, so their behaviour and counters are unchanged. The unit tests here pin the schedule (`chunk_plan`
vs the app's `causal_chunk_plan` and `TextAttention::forward`), the op order/offsets with
a counting mock backend, and the multi-record/prefix/capture wiring (per-record
attention and K/V, prefix row counts and offsets, capture validation and `moved`).

## Known issues

None open. (The six `needless_range_loop` clippy lints that predated the 2026-11-17 restructure were fixed the same day; clippy is clean on host and aarch64 with `-D warnings`.)

## Conventions

- Failures are typed (`Error`, with a C-compatible code via `Error::c_code`); the Burn layer
  turns them into an `OpFailure` panic payload.
- Contexts are not thread-safe. Callers (the app's `src/rocket` engine) serialize access.
- Knobs keep the C library's names (`ROCKET_MM_STREAM`, `ROCKET_FA_CHAIN`, `ROCKET_FA_TILE_KV`,
  `ROCKET_ATTN_HOST_SOFTMAX`, `ROCKET_CONV_BATCH`, …) and are read per call.
- DRM buffer objects are not charged to a process memory cgroup: `systemd-run -p MemoryMax=…`
  does not contain NPU work, and a large attention allocation can push the board into a global
  OOM. Run long-context gates only with >= 5 GB free.
