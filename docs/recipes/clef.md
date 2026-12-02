# Clef-Omni recipes

[Clef-Omni](https://huggingface.co/Cloudflare/clef-omni) (Qwen3-Omni-30B-A3B, a 48-layer
mixture-of-experts model) answers the same typed questions as d3 (`choice`, `noul`,
`score`) over text, images, audio and video, through `POST /v1/systemone`. One pass over a
record answers all of its questions; nothing is generated.

It is large (66 GiB in BF16), so the weights are **streamed layer by layer** instead of
being held in memory, and a single request takes tens of seconds.

## Which checkpoint

| You pass | What runs | Where |
|---|---|---|
| the int8 AutoRound checkpoint (`-hf moeshawky/clef-omni-int8-autoround`) | int8 experts streamed to the NPU | the board (aarch64 NPU build) |
| the original BF16 checkpoint (`Cloudflare/clef-omni`) | f32 on the CPU | any host, slow |

An optional repacked copy (`--pack-dir`) reads faster; it is never created automatically.

## Serve

```sh
# board, NPU, int8 AutoRound checkpoint streamed directly
rocket-inference serve -hf moeshawky/clef-omni-int8-autoround --device npu \
    --max-tokens 4096 --port 8385

# board, NPU, repacked (faster; see "Packs")
rocket-inference serve --pack-dir /mnt/nvme/models/clef-pack-g256 --device npu \
    --max-tokens 4096 --port 8385

# any host, CPU
rocket-inference serve --model-dir /path/to/clef-omni --port 8385
```

Stop other NPU services first on the board; Clef uses all three cores and about 3 GiB of
NPU buffers once the towers are open.

## One-shot

```sh
rocket-inference decide --model-dir /path/to/clef-omni \
    --requests tools/clef_fixtures.json --out answers.json
```

## What the preset does

| Stage | Where | Why |
|---|---|---|
| thinker (48 MoE layers) | NPU with the int8 checkpoint, otherwise CPU (f32) | the 66 GiB model does not fit in memory, so experts are streamed from disk one layer at a time |
| attention projections | NPU, int8, streamed through two rewrite slots (19 MiB of BOs) | row-independent matmuls |
| attention scores, router, norms, head | CPU | no NPU kernel yet |
| vision / audio towers | opened on the first request that needs them | about 1 GiB and 1.2 GiB of NPU buffers |

With a BF16 checkpoint the program runs on the CPU and prints a `hint:` line that says so.

## What it trades away

- Latency: every pass reads all 128 experts of every layer (~27 GiB), so short records have
  a disk floor of about 25-45 s on the board (two reader threads by default). A 300-token
  record was ~35-40 s and an 800-token one ~53 s of MoE on a loaded board with the g256 pack;
  the live embedding/decision services share the NPU and the disks.
- Exact weights: the int8 checkpoint is within about 0.01–0.03 of the BF16 probabilities, with
  the same top choice on every checked question.
- Memory is held low (under 1 GiB of anonymous RAM) by reading from the disk, so a slow
  disk slows every request.

## Packs

`rocket-inference clef-pack` (hidden command) turns an AutoRound export into the streaming
format; `docs/experiments/clef-pack.md` has the format and the AutoRound commands.

| pack | experts | accuracy | when |
|---|---|---|---|
| AutoRound g128 (the checkpoint's own) | 4.57 MiB/expert | the reference; top-1 all fixtures, max |dp| 0.0136 vs the f32 oracle | the shipped default |
| g256 RTN from BF16 | 4.71 MiB/expert | top-1 unchanged vs g128, max |dp| 0.0127-0.0129, scores within 0.009 | ~26 % less MoE, ~17 % less attention in the same window |
| g512/256 (single-pass AutoRound) | same bytes | top-1 unchanged, max |dp| 0.0026-0.0042 on the choice questions, scores within 0.05, noul within 0.003 | the fastest measured; use `--group_size 512` with a model-spelled `down=256` layer override (see `clef-pack.md`) |

`ROCKET_CLEF_READERS=2` (default) parallelizes the expert reads; 4 was measured worse on
the shared board. `CLEF_PACK_CACHE=1` keeps the buffered pages instead of dropping them
(only useful when the pack fits the page cache). `ROCKET_CLEF_DEPTH` and
`ROCKET_CLEF_CONSUMERS` are unchanged.

## Tune it

| You want | Flags | Cost |
|---|---|---|
| Better throughput | `--batch-window-ms 5000 --batch-max 8` | each request waits up to 5 s; 4 records took 107 s instead of 179 s |
| Reuse a common prompt prefix | `--kv-cache-dir /path/to/kv --kv-cache-mb 4096` | first pass writes 25 MiB per 128-token block; five same-prefix requests took 210 s cold / 66 s warm on the dev host and 281 s cold / 114 s warm on the board, with byte-identical answers |
| Shorter prompts | `--max-tokens 4096` | longer states are cut to fit |
| Free tower memory when idle | `--unload-idle 300` (default; `0` keeps them). `ROCKET_CLEF_TOWER_RELEASE=1` frees them after every request | the next media request reopens/repacks the tower (5–6 s) |
| Attention projections on the CPU | `ROCKET_CLEF_ATTN_DEVICE=cpu` | −0.9 GiB of NPU buffers; one record measured 63.5 s with the same top choice |
| Reuse NPU scratch between requests | `ROCKET_CLEF_KEEP_MB=128` (default; `0` frees it after each request) | keeps the common working set instead of re-allocating ~180 MiB of buffers every request |
| Exact BF16 answers | `--device cpu` with the BF16 checkpoint | about 21 s per 300 tokens on an 8-thread dev host; not measured on the board |

## Timing and memory

| | CPU (dev host, 8 threads) | NPU (Rock 5B+) |
|---|---|---|
| 300-token text record | about 21 s | about 52 s |
| 800-token text record | not measured | about 103 s |
| RAM | under 1 GiB | about 0.1 GiB of anon once warm (the head is read from its BF16 file on demand), plus about 0.9 GiB of NPU weights and up to ~0.25 GiB of reused scratch |

Each pass costs a fixed ~30 s floor on the board, because every expert in a layer gets
used. Batching helps: several records share one pass.

## Batching

```sh
rocket-inference serve ... --batch-window-ms 5000 --batch-max 8
```

Requests that arrive within the window are answered together. Four records took 107 s
batched versus 179 s one by one, with identical answers. `--batch-max` counts records;
`--batch-max-tokens` caps the rows a pass **computes** (suffix rows on a cache hit, all
rows on a cold pass). A cache hit needs a shared *prefix*: put shared text first and use a
string `state` (object keys sort). Media is never cached, and a second process cannot open
the same cache dir. Details: [`../experiments/clef-omni.md`](../experiments/clef-omni.md)
"Prefix K/V cache (phase 9)".

## Media

Images, audio, video and audio-in-video all work. The vision tower (~1 GiB) and audio tower
(~1.2 GiB) open on the first request that needs them; set `ROCKET_CLEF_TOWER_RELEASE=1` to
free them after each request. Limits: audio up to `ROCKET_CLEF_AUDIO_MAX_SECONDS` (300 s),
videos up to `ROCKET_CLEF_VIDEO_MAX_FRAMES` (64 sampled frames).

## More

Request and response format, every environment knob, per-phase design notes, parity gates
and all board measurements are in [`../experiments/clef-omni.md`](../experiments/clef-omni.md).
The pack format is in [`../experiments/clef-pack.md`](../experiments/clef-pack.md) and the
Python oracle in [`../experiments/clef-oracle.md`](../experiments/clef-oracle.md).
