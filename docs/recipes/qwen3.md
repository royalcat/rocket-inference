# Qwen3-Embedding-0.6B

Text embeddings, served at `/v1/embeddings`. Best-effort model: the numbers come from the
dated logs in [`../experiments/experiment-log.md`](../experiments/experiment-log.md) (§9, §17).

## Run it

```sh
rocket-inference serve --model-dir /root/models/qwen3-embedding-0.6b --port 8383
```

That is the whole recipe: `--device auto` picks the preset below.

## What the preset does

| Stage | Where | Why |
|---|---|---|
| projections (q|k|v, o, gate|up, down) | NPU | the bulk of the arithmetic |
| attention | NPU | about the same wall time as the CPU kernel but roughly 40 % fewer CPU-seconds |
| weights | the checkpoint's native bf16, packed to fp16 on the NPU | no extra conversion step to set up |

Reference run, 3,633 tokens on a Rock 5B+ (cores 4–7): about 54 tok/s, with about a half
of the CPU time of the CPU-only path.

## What it trades away

- bf16 is about 6 % slower than f32 (54.4 vs 57.8 tok/s) in exchange for a checkpoint that is
  half the size to read and to hold while loading.
- The CPU stays only lightly loaded, but the NPU is a single shared device: other NPU
  services queue behind a long request.

## Tune it

| You want | Flags | Cost |
|---|---|---|
| Fastest and most accurate | `--dtype f32` | 57.8 tok/s; about 0.8 GiB of NPU weights plus a larger load peak |
| Projections on the NPU, attention on the CPU | `--text-attn-device cpu` | 41.8 vs 45.0 tok/s, about 40 % more CPU time |
| CPU only, little RAM | `--device cpu --quant q8` | 34.2 tok/s, 771 MiB resident |
| CPU only, f32 | `--device cpu --dtype f32` | 36.3 tok/s, 622 CPU-seconds per 3,633 tokens |
| Very long inputs | `ROCKET_CAUSAL_CHUNK=512` | lower attention memory; the default 1024 is bit-identical to the dense op |
| Shrink the largest request | `ROCKET_MATMUL_CHUNK_M=1024` | smaller peak, wall time unchanged |

`--quant q8` only applies to CPU-resident weights; with NPU projections the packed weights
come from the model dtype. One-shot runs use the same flags:
`rocket-inference bench --model-dir $M --text-file data/bench_text.txt --reps 2`.

## Plan seam (`--plan`)

The decoder block runs as one extension call instead of the per-op sequence.
`--plan auto` is the default and turns the seam **on** for qwen3;
`--plan off` selects the per-op path. `ROCKET_PLAN=1`/`=0` overrides `auto`
for A/Bs, and an explicit `--plan on|off` wins over the environment. The seam is
bit-identical; a run whose body dtype or attention placement cannot register
prints `NPU: plan seam skipped (...)` and keeps the per-op path. The startup
output shows the resolved switch as a `plan:` line.

Board, 2,777 tokens, `--device npu --dtype f32`, three samples per arm:
per-op 65.3 / 64.8 / 66.1 s (42.0–42.9 tok/s) vs plan 46.5 / 47.5 / 47.0 s
(58.5–59.7 tok/s) — **1.39× wall** — and all six output vectors byte-identical.
Details: [`../experiments/experiment-log.md`](../experiments/experiment-log.md) §24.

## Prefix K/V cache (long documents)

`--kv-cache-dir /mnt/nvme/qwen3-kv [--kv-cache-mb 4096]` (env `ROCKET_KV_CACHE_DIR` /
`ROCKET_KV_CACHE_MB`) caches 128-token blocks of post-RoPE K/V on disk (28 MiB per
block at this model; f32, content-addressed by token ids, no prompt text on disk).
It works on the CPU (fused and blocked) and NPU paths. Put the **shared text first**
so it is a prefix of every request; one warm pass then recomputes only the suffix
(a hit is clamped to `n-1` rows for last-token pooling). A full hit on a 300-token
prompt computes 44 rows and reads 256 cached rows. `serve` and one-shot `embed`
install it; `bench` deliberately ignores it (it measures cold prefill). The
`embedding request` log line gains `cache_hit_rows`/`cache_read_mib`/
`cache_write_mib` when non-zero. Media inputs are not cached.

Measured on the board (8k-token f32 NPU one-shot, cores 4-7): cold 199.5 s -> warm
17.0 s wall (model forward 190.6 -> 8.85 s), 7936 cached rows / 62 blocks =
1736 MiB on disk; the cold vector is bit-identical to an uncached run. The 28 MiB
per block is f32 K/V for all 28 layers (no hidden section). Details:
`docs/experiments/experiment-log.md` "Board gate (P3)".
