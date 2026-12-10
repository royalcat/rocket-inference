# Gemma 4 E2B-it / E4B-it

Chat with text, image and audio input (OpenAI chat and Ollama endpoints). Best-effort model:
see [`../experiments/experiment-log-gemma.md`](../experiments/experiment-log-gemma.md) and the
root `AGENTS.md` sections "Gemma 4 QAT on the NPU" and "Gemma 4 QAT on the CPU" for the
measurements.

## Run it

```sh
rocket-inference serve --model-dir /root/models/gemma-4-E2B-it-qat-mobile --port 8391
```

The preset depends on the checkpoint.

### QAT checkpoint (`...-qat-mobile-transformers`, recommended on the board)

| Stage | Where | Why |
|---|---|---|
| all text projections, prefill **and** decode | NPU, per-channel int8 | the checkpoint is already int8 with one scale per channel, so the NPU math is exact |
| towers | CPU, loaded on first use | not NPU-packed |

E2B on the board: the model loads in 76 s with about 170 MiB of RAM and 2.5 GiB of NPU
buffers (the f16 path took 119 s plus a 81 s pack and a 6.8 GiB peak). NPU decode is
about 1.45 tok/s (the old CPU number predates the mmap path below), a 1,073-token
prompt prefills in 41.5 s (49.5 s with f16). Greedy output matched the f16 CPU run for
32 of 32 tokens.

### E4B on the NPU (plan + resident int4)

The QAT NPU path is the coexistence profile on the board: `--device auto`
selects the QAT preset (per-channel NPU weights, prefill and decode), and the
plan seam is mandatory (`--plan off` is refused). 2/4-bit QAT linears use
**resident int4** by default; `ROCKET_QAT_INT4=0` is the int8 reference. The
E4B pack is **2.71 GiB of NPU buffers** (was 4.80 GiB) and the prefill runs in
512-row chunks (`ROCKET_GEMMA4_PREFILL_CHUNK`), so a 631-token prompt completes
beside the live gateway services.

```sh
rocket-inference gen --model-dir /mnt/nvme/models/gemma-4-E4B-it-qat-mobile \
    --device auto --text-file data/gen_long.txt --max-new-tokens 8
# int8 reference (4.80 GiB): ROCKET_QAT_INT4=0 ...
# print the plan/weight lines: ROCKET_PHASE_LOG=1 ...
```

Board (E4B QAT, cores 4-7): load 50-56 s, 2.71 GiB BO, 631-token prefill
32-35 s (old per-op binary 44 s), decode 0.65-0.7 tok/s; ids match the old
per-op and int8 paths (`[8291, 563]` on the 631-token prompt). The two live
gateway containers were stopped for timing and left running for the memory
check, where the loaded model still completed the 631-token request.

### E4B on the CPU (fully mmapped)

E4B's per-channel int8 checkpoint has no fp16/bf16 weight copy on the CPU path:
the text linears are read straight out of the memory-mapped checkpoint and run
on an int8 SDOT (or scalar) kernel. A 414-token request held ~195 MB of dirty
memory at a ~472 MB peak on the dev host, and the 1.9 GiB of weights stayed
clean page cache; decode was ~15 tok/s (16-token prompt) and prefill ~9 s.
Load is ~1.2 s.

```sh
rocket-inference serve --model-dir /root/models/gemma-4-E4B-it-qat-mobile \
    --device cpu --defer-towers --port 8391
```

`--device cpu` selects this path on a QAT checkpoint (`ROCKET_QAT_CPU=0`
restores the old dequantizing load). The NPU path still runs with
`--device auto`/`--device npu`. The same path applies to E2B QAT on the CPU, but
only E4B was measured. Not yet measured on the board.

### Other checkpoints (bf16 / f32 / GGUF)

| Stage | Where |
|---|---|
| prefill projections and causal attention | NPU, packed to fp16 |
| decode | CPU, with CPU copies of the weights |
| towers | CPU, loaded on first use |

The program prints a `hint:` line explaining why decode stays on the CPU: NPU decode of fp16
weights has not been shown to be faster. This path needs about 9 GiB for the f16 weights and
has not been run end to end on the board.

## What it trades away

- QAT int8 changes the rounding slightly: long prompts can flip a near-tie token against the
  f16 reference (SRQ activation rounding is sensitive).
- Decode is slow on the NPU path (about 0.5–1.5 tok/s on the board); the preset favours low RAM.
  On E4B the CPU mmap path is the faster decode (see above).
- The first image or audio request pays the tower load (1.6–2.5 s).

## Tune it

| You want | Flags | Cost |
|---|---|---|
| The f16 path on a QAT checkpoint | `--dtype f16` | 4.7 GiB peak RAM text-only, 5.2 tok/s decode on the dev host (E2B); E4B loads ~9.4 GB |
| Everything on the CPU | `--device cpu` | no NPU; for E4B this is the mmap-packed int8 path (fast decode, tiny dirty memory) |
| Towers loaded at startup | `--no-defer-towers` | about 1.9 GiB more RAM, no first-request delay |
| Release the towers when idle | `--unload-idle 300` (default; `0` keeps them) | a later media request pays the tower load again |
| Lowest RAM on the CPU | `--device cpu --quant q8` | on a QAT checkpoint q8 is ignored for the packed text linears (they are already int8) |
| Fewer NPU workers | `--npu-threads 3` (already the QAT default) | more workers only contend for the 3 cores |
| Bit-exact f32 parity | `ROCKET_QAT_CPU=0 --device cpu --dtype f32` | 12.5 GiB; dev host only (the mmap path is int8 and is the default even with `--dtype f32`) |

## Prefix K/V cache (text only)

`--kv-cache-dir <dir>` (with optional `--kv-cache-mb`, default 4096 MiB) caches a
reusable prefix of the **text** prompt on disk, so a long system prompt or an
append-only multi-turn conversation is computed once and later requests only run
the suffix. Put the identical shared text **first** and append new turns at the
end — only a common *prefix* hits, and the last prompt row is always recomputed
to produce the first logit. Media requests (image/audio soft tokens) are never
cached. The cache is installed by both `serve` and `gen`; `gen` prints one
`cache: hit N rows, computed M, captured K, read X MiB, wrote Y MiB` line, and
`serve` adds the cache fields to the `chat request` log line and span when
non-zero. `ROCKET_KV_CACHE_LOG=1` prints one pass line per generation **in `serve`** (the
one-shot CLI has no tracing subscriber, so that line is absent there; the `cache:`
summary line prints in both). A 300-token prompt with a 256-row cached prefix
computes 44 rows instead of 300; the f16 CPU gate (QAT E2B) returned identical ids
and was ~4x faster on the prefill.

Measured on the board (QAT E2B, 312-token prompt, `--device npu --defer-towers`,
cores 4-7): prefill 17.15 s cold -> 4.12 s warm with a 256-row hit (9 MiB / 2
blocks on disk), identical generated ids. One-shot wall is dominated by ~198 s of
model load and NPU pack per process, so the saving shows up in a resident `serve`.
The E2B payload is 4.5 MiB/block (15 non-shared layers); E4B is 14 MiB/block.
Details: `docs/experiments/experiment-log-gemma.md` "Board gate (P3)".

One-shot: `rocket-inference gen --model-dir $M --text "What is the capital of France?" --max-new-tokens 16`.
Stop other NPU services before benchmarking (they share the NPU and cores 4–7).
