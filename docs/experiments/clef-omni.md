# Clef-Omni (Cloudflare) — typed decisions, text-only, CPU

> **STATUS 2026-11-14 (phase 6): text-only. CPU path dev-host verified; the NPU expert
> streaming path is code complete and verified on the dev host through its host
> emulation (`ROCKET_CLEF_EMU=1`), an aarch64 cross build and unit tests. NOT yet run on the
> board.** **Images are served since phase 8c** (see "Vision tower and image requests"),
> **videos since phase 8d** (see "Video requests") and **audio plus audio-in-video since phase 8e**
> (see "Audio requests"); the towers are dev-host verified, not run on the board.
> Phase 5 adds `--pack-dir` (the int8 pack, `clef-pack.md`): same flags, packed weights.
> Phase 6 makes `--device npu` work with a pack (see "NPU placement" below).

`Cloudflare/clef-omni` is the Qwen3-Omni-30B-A3B thinker (48 MoE layers, 128 experts,
top-8) with a `JointSchemaHead`. A request is a `state` plus typed `questions`; one
forward over the whole record answers every question jointly (no generation,
`usage.output_tokens` is always 0). It is the same Jev/SystemOne `/v1/systemone` contract
as the d3 family, but a separate implementation (`src/clef/`): the answer format differs.

Checkpoint (66 GiB, 15 BF16 shards + `joint_head.safetensors`): `$CLEF_MODEL_DIR`.
Detection: `config.json` `model_type == "qwen3_omni_moe"` **and** `joint_head.safetensors`
present (the plain Qwen3-Omni base does not match); `--family clef` forces it.

## Run

```sh
B=$CARGO_TARGET_DIR/release/rocket-inference
cargo build --release -p rocket-inference --no-default-features

# batch: JSON arrays of cases like d3 (`name`, else `id`, is only the label; `model`
# defaults to the model dir name)
$B decide --model-dir $CLEF_MODEL_DIR \
    --requests tools/clef_fixtures.json --out /tmp/clef-out.json
# one case
$B decide --model-dir $CLEF_MODEL_DIR --request '{"model":"clef-omni",
  "state":"Our checkout started returning errors.","questions":{"outage":{"type":"noul"}}}'

# server
$B serve --model-dir $CLEF_MODEL_DIR --port 8399 --max-tokens 8192
curl -s localhost:8399/v1/systemone -H 'Content-Type: application/json' -d @request.json
```

`decide --requests` writes `{"schema": "clef-decision-v1", "model", "cases": [{"name",
"response" | "error"}]}`; `--request` writes the bare response. A refused case (invalid
request, media, a schema over the cap) is reported as `error` and the run exits non-zero
after writing the output.

## Request / response

Request (the release's `systemone()`; extra top-level keys are ignored):
`model` (string, echoed) and `state` (any JSON; a string verbatim, anything else as
compact sorted-key JSON) are required, `questions` is a non-empty object of
`{"type": "noul"|"choice"|"score", "instructions"?, "criteria"?}`; criteria must be
non-empty for choice (an object `{option: description}`) and score (a list; a dict walks
its keys); a noul question may override the `true`/`false` descriptions. Empty/missing
`instructions` fall back to the question id.

Response `{"model", "answers", "usage": {"input_tokens", "output_tokens": 0}}`, answers
in request order, probabilities rounded to 4 digits like the Python `round(x, 4)`:

| type | answer |
|---|---|
| `choice` | `choice`, `confidence`, `probabilities` (criteria in request order; ties go to the first) |
| `score` | `score` (expected index), `confidence` (max prob), `legend` (index -> criterion), `probabilities` |
| `noul` | `noul` (probability of `true`) |

Errors (`/v1/systemone`): `422 {"detail": "<reason>"}` for a body that is not JSON, a failed
validation (`model and state are required`, `at least one question is required`,
`<id>: type must be noul, choice, or score`, `<id>: criteria must not be empty`), a
schema larger than the cap (`schema requires N tokens before state; maximum is M`, media
tokens included), an unreadable/undecodable image, audio clip or video (`images[i]: ...`,
`audio[i]: ...`, `videos[i]: ...`), audio over `ROCKET_CLEF_AUDIO_MAX_SECONDS`, and
`media_kwargs`. Compute failures are 500.

## Flags and limits

- `--max-tokens` (serve) / `--max-state-tokens` (decide): per-record token cap, default
  **8192** (the release's Python default is 64000). The state is cut to what the schema
  leaves; a schema that alone exceeds the cap is a 422. The record's cost grows with its
  length, so the board wants the small cap.
- Placement: `--device auto|cpu|npu` (and `--text-device`) as for the other families.
  `auto` is the NPU on an aarch64 `npu` build **when the model dir is the int8 AutoRound
  checkpoint or a clef pack** (a BF16 checkpoint falls back to the CPU), else the CPU. An explicit `npu` on a CPU build is the
  shared "requires an aarch64 build with the `npu` feature" error, and on an NPU build with
  a BF16 checkpoint "needs the int8 AutoRound checkpoint". Flags of other families (`--dtype`, `--quant`,
  `--defer-towers`, `--text-attn-device`, `--decode-device`, `--vision-*`, ...) are rejected.
  The `placement:` line reads `text=CPU(f32, layer-streamed) head=CPU(f32)`, or
  `text=NPU(int8 g128 streamed experts) head=CPU(f32)`, or (with `ROCKET_CLEF_EMU=1`)
  `text=EMU(int8 g128 W8A8 host emulation, streamed experts) head=CPU(f32)`.
- Memory: the thinker streams one layer at a time from the mmapped shards (the pages are
  released after each layer): 480 MiB resident after load (head 436 MB f32), 590-770 MiB
  after a 256-295 token request. The page cache holds what it can of the 66 GiB.
- One model lock per process: requests are serialized; the request log line is
  `decision request endpoint=/v1/systemone questions=.. tokens=.. compute_s=..`; with
  `OTEL_SDK_ENABLED=true` the request's `inference` span has a `clef` child
  (`questions`, `tokens`).
- Threads: a private rayon pool of `min(cores, 8)` workers for the backbone and head.

## Measured (dev host, 8 threads, warm page cache, release build, 2026-11-14)

| record | tokens | time | max abs dp vs f32 oracle | answers vs oracle |
|---|---|---|---|---|
| checkout-errors | 295 | 20.6-21.2 s | 3.1e-7 | identical (rounded) |
| invoice | 256 | 20.0-20.4 s | 1.3e-8 | identical (rounded) |

Model-card example (`checkout-errors`): department technical 0.8327, urgency score 1.8917
(0.0425/0.0234/0.9341), outage 0.9552. The Python oracle needs ~60-73 s per record on the
same host. The first run after a cold cache is bound by reading the 66 GiB of shards.

## Parity gates

- **NPU path, host emulation** (`ROCKET_CLEF_EMU=1`, release, 8 threads, pack
  `clef-pack-g128`; `cargo test --release -p rocket-inference --no-default-features
  clef_emu_answers -- --ignored --nocapture`, `CLEF_LAYER_LOG=1` prints every layer):

  | record | tokens | emu vs oracle max / mean |dp| | emu vs CPU-dequant pack max / mean | time emu / CPU pack |
  |---|---|---|---|---|
  | checkout-errors | 295 | 0.0156 / 0.0066 | 0.0092 / 0.0054 | 24.8 / 21.5 s |
  | invoice | 256 | 0.0006 / 0.0003 | 0.0007 / 0.0004 | 20.2 / 21.0 s |
  | long-incident | 800 | 0.0262 / 0.0088 | 0.0150 / 0.0046 | 62.4 / 28.3 s |

  Top-1 equals the oracle on every question. Per-layer hidden cosine vs the oracle (all 48
  layers of checkout-errors): emu and CPU-dequant agree to <= 7e-4 at every layer (typically
  1e-5), both sit at 0.9978-0.9995 through layer 45 and fall to 0.9937/0.9865 (emu) at layers
  46/47 — the weight quantization of the checkpoint dominates, W8A8 activations add almost
  nothing. The emulation is *not* a speed path (it is a diagnostic).

- Encoder: `cargo test -p rocket-inference --no-default-features clef::encode` compares the
  token ids and question/option spans with the release's Python `encode_record` on the 8
  fixtures and 14 edge cases (unicode, empty instructions, JSON state with floats,
  truncation by `max_state_tokens` and `max_length`, a too-small cap, special tokens in
  the state, nested criteria, noul overrides, unicode option sorting): **identical**.
  Regenerate `src/clef/testdata/encode_cases.json` with
  `tools/clef_encode_expected.py` (see `clef-oracle.md` for the venv).
- End to end: `cargo test --release -p rocket-inference --no-default-features
  clef_answers_match_the_oracle -- --ignored --nocapture` (`CLEF_IDS=a,b` selects records;
  needs `$CLEF_MODEL_DIR` and the oracle dumps in `/tmp/opencode/clef/dump`,
  regenerate per `clef-oracle.md`): probabilities within 1e-4 and the rounded answers equal.

## NPU placement (phase 6)

Needs a clef pack (`clef-pack.md`) and an aarch64 build with `--features npu`. Everything
heavy of the thinker runs as **int8 g128 W8A8** through the driver's group-wise int8 path
(`I8Context::matmul_gw`): activations are quantized per row per 128-group on the host
(`scale = max|x|/127`, round half away from zero), the NPU computes exact int32 group
partials, the host applies `a_scale * w_scale` and sums in f32.

- **MoE** (`src/clef/engine.rs`, `engine_npu.rs`): per layer, after the router, tokens are
  bucketed per expert; a reader thread streams the hit experts (one aligned O_DIRECT read of
  4.57 MiB each, `ROCKET_CLEF_DEPTH` read-ahead buffers, default 8) while **three consumer
  threads, each owning an `I8Context::new_at(1, core)`** with resident gate|up (`K=2048
  N=1536`, gate and up fused) and down (`K=768 N=2048`) slots, take the next arrived expert, `rewrite_weight_gw`
  their slots, quantize and run gate|up, do SiLU*mul on the host, quantize and run down, scale
  the rows by the router weights and file them under the expert id. The layer ends with a
  barrier; per-expert outputs are then combined **per token in expert-id order**, so the
  result is bit-identical for any consumer timing. Rows are chunked at 512 and padded to
  one of 14 shape classes (`M_CLASSES`) because the driver caches one scratch per exact
  `(M,K,N,group)`.
- **Prefetch**: when `S * 8 >= 512` the whole layer is read speculatively as soon as the
  layer starts (before attention) and the next layer right after the MoE, so reads overlap
  attention/combine; consumers discard non-hit and stale items, so correctness does not
  depend on it. Small requests read exactly the hit experts. `posix_fadvise(DONTNEED)` is
  applied to the layer file after each layer on filesystems that refuse O_DIRECT; the
  resident mmap is `madvise(DONTNEED)`ed after every layer.
- **Attention projections** (`ROCKET_CLEF_ATTN_DEVICE=npu|cpu`, default npu): per layer a
  fused q|k|v weight (`K=2048 N=5120`) and `o` (`K=4096 N=2048`) are packed **once at load**
  as resident `I8Weight`s of one 3-worker context (~0.9 GB of BOs, the load logs the size and
  time). `cpu` keeps them on the CPU, dequantized to f32 per layer (the phase 5 path).
  Scores/softmax/AV stay on the CPU in this phase: a blocked GQA implementation
  (`attn.rs`, one `gemm` call per head and 128-row query block, working set
  `threads x 128 x keys x 4 B`, no `[S,S]` matrix). Moving them to the NPU
  (`rocket_npu::attn` / `rocket_inference::rocket::attention_causal_block`) is a follow-up. The router,
  norms, RoPE, embeddings, final norm and the joint head are CPU in every placement.
- **Failures**: a read error or a worker error aborts the request (HTTP 500) and the next
  request starts afresh; an NPU device error becomes the typed `OpFailure` panic payload the
  server already maps (NOMEM -> 503, dead device -> log + exit for a restart).

### Env knobs

| variable | meaning |
|---|---|
| `ROCKET_CLEF_EMU=1` | Test/diagnostic: run the *host emulation* of the NPU path (same bucketing, schedule, quantization and int32-exact group partials; any host, needs the int8 checkpoint or a pack). Overrides `--device`. |
| `ROCKET_CLEF_ATTN_DEVICE=cpu|npu` | attention projections on the CPU (f32) or int8 on the NPU/emulation (default). |
| `ROCKET_CLEF_DEPTH=N` | read-ahead buffers (default 8 x 4.57 MiB). |
| `ROCKET_CLEF_CONSUMERS=N` | NPU expert consumers (1-6, default 3 = one per core). |
| `ROCKET_PHASE_LOG=1|2` | one `clef phases [...]` line per request (2 adds a line per layer). |
| `ROCKET_CLEF_KEEP_MB=N` | the thinker engine's NPU scratch budget kept after a request (default 128; an explicit `ROCKET_KEEP_MB` wins over the default, `0` clears). The per-shape sets are evicted least-recently-used until the budget fits. |
| `ROCKET_KEEP_MB` | global scratch budget for the other engines (default 64; also the fallback for `ROCKET_CLEF_KEEP_MB` when set explicitly). |
| `CLEF_PACK_NO_DIRECT=1` | read the pack buffered (+ fadvise) instead of O_DIRECT. |

### Board usage

```sh
# on the board (the live services share the NPU and cores 4-7: stop them first)
taskset -c 4-7 ./rocket-inference serve --pack-dir /root/models/clef-pack-g128 \
    --device npu --max-tokens 4096 --port 8385
# or one batch
ROCKET_PHASE_LOG=1 taskset -c 4-7 ./rocket-inference decide \
    --pack-dir /root/models/clef-pack-g128 --device npu \
    --requests tools/clef_fixtures.json --out /tmp/clef-npu.json
```

Expected log: `clef: thinker engine: int8 g128 on the NPU, streamed experts (3 contexts x 1
worker); attention projections int8 g128 W8A8 on the NPU (resident)`, the attention pack
line (48 layers, ~900 MiB), then per request
`clef phases [...] tokens=295 layers=48 experts=6144 ... | wall: moe=..s qkv=..s oproj=..s
attn=..s router=..s combine=..s | thread-s: read_wait=.. rewrite=.. quant=.. npu=.. glue=..
read_io=.. | peak_anon=.. MiB`. The phase-0 probe predicts ~1.4-1.9 s of expert matmul and
~0.5 s of disk per layer at M_e=64 (about 72 s of expert time per 1k-token pass).

## Batching (phase 7)

A pass costs a ~30 s floor on the board (all 128 experts of a layer are hit, so ~5.5k
expert loads/request, each a rewrite + two matmuls) plus ~0.1 s per extra token. The
expert reads and the per-expert fixed costs are shared by every row of a layer, so
several records can share ONE expert stream: **batching N records concatenates their
MoE rows per layer** (bucketed by expert over all rows, combined per token in expert-id
order); attention (q|k|v and o projections are row-independent and run over all rows
at once; RoPE with positions restarting per record, the causal scores and the router run
per record) never mixes records. The workload is background, so latency is traded for
throughput.

Flags (Clef only; any other family rejects them):

| flag | default | meaning |
|---|---|---|
| `serve --batch-window-ms <n>` | 0 | how long the first queued record waits for company, counted from its arrival (a record that queued behind a running batch is not delayed again). 0 = no waiting beyond what is already queued: an isolated request has today's latency |
| `serve --batch-max <n>` | 8 | most records per shared pass (a batch is dispatched as soon as it holds this many) |
| `serve --batch-max-tokens <n>` | 4096 | most rows (tokens) per shared pass; a record that would overshoot it opens the next batch, a single record over it runs alone |
| `decide --batch-max <n>` / `--batch-max-tokens <n>` | 8 / 4096 | the same limits for `--requests`: the cases are grouped in order, one `batch i/n: ... expert read(s) in ...s` line per batch, output order and per-case `error` entries unchanged |

> **P3 update (2026-11-22):** the table above is the phase-7 behaviour (the batcher
> counted raw rows and split batches on `--batch-max-tokens`). With the prefix K/V cache
> the batcher groups by records + window only and the model's planner caps the rows a
> pass **computes** (suffix rows on a hit); `decide` likewise groups by `--batch-max`
> records and lets the model chunk them. See "Prefix K/V cache (phase 9)" below.

Server semantics: a request is parsed, validated and **encoded in the handler** (media,
schema and over-cap records are `422` immediately and never queue), then queued; one
worker thread forms batches and runs each under the model lock (`/health` and
`/v1/models` never take it). Each request logs its own line with `queue_s`, `compute_s`
(the shared batch compute, the same for every member), `tokens`, `batch=N` and
`batch_tokens`, plus one `clef batch` line (`batch`, `batch_tokens`, `passes`,
`experts_read`). Traces: the `inference` span carries `batch`/`batch_tokens`, its `clef`
child `batch`, `tokens`, `passes`, `experts_read` and the phase totals. A client that
disconnects while queued is skipped (its reply channel is closed) or, once running,
simply not answered; SIGTERM stops accepting, runs everything already queued without
waiting out the window, then exits. A panic or NPU failure in a shared pass fails every
member of that pass with the usual mapping (503 NOMEM, 500, device failure exits).

**Memory bound.** Per-expert outputs are `rows * top_k * hidden * 4` B (rows * 8 * 2048 *
4 = 64 KiB per row, 268 MB at 4096 rows) plus the gathered inputs, so `--batch-max-tokens`
is the knob: the default 4096 bounds it at about that (dev host, emulation: a 881-row batch peaked at
718 MiB `RssAnon` vs ~480-615 MiB idle/after singles). The
per-expert NPU shapes are bucketed in M classes (<= 512 rows per call), so a larger
batch does not multiply the number of driver shapes.

**Bit-identity.** Quantization is per row per group, the int32 group partials are exact,
the router is per token and the combine order is per token in expert-id order, so on the
host emulation (`ROCKET_CLEF_EMU=1`, `Int8Emu`) each record's result is **bit-identical**
to running it alone, whatever its batch mates (tests: lengths 1/7/23/40, a duplicate,
chunking under a row cap; and the real-pack gate below). The plain f32 CPU path (no
engine) is **not** bit-identical: the expert GEMMs run on the bucket's row count and the
`gemm` crate's summation order depends on it (measured max|d|/peak 6e-7 on the mini
model: rounding noise). On the NPU engine bit-identity depends on the driver's int8
group-wise matmul being row-independent for any M class/chunk; that is the property the
board test checks (it was not measured on the board).

**When to use.** Throughput on a loaded queue: the floor is paid once per batch. On the
board (floor 30 s, 0.1 s/token) four 250-token records cost ~4 x 55 = 220 s alone and
should cost ~30 + 0.1 x 1000 = ~130 s as a batch (an estimate from the measured floor, not a
measurement). Recommended board deployment: `--batch-window-ms 5000 --batch-max 8`
(`--batch-max-tokens` left at 4096); with an isolated request the only cost is the 5 s
window. On the dev host the CPU emulation has no streaming floor, so the gain is small.

Dev-host measurements (release, `ROCKET_CLEF_EMU=1`, 8 threads, pack `clef-pack-g128`):

| run | wall | expert reads |
|---|---|---|
| 4 records alone (295 + 256 + 800 + 156 tokens) | 122.8 s | 5219 + 5179 + 5579 + 5071 = 21,048 |
| the same 4 as one batch (1507 rows) | 113.8 s | 5,700 |
| `serve`, 4 concurrent curls (881 rows), window 3 s | 70.2 s vs 76.7 s for the 4 singles | 5,533 vs 20,426 |

All answers byte-identical to the single runs (probabilities compared as exact f64 in the
gate, response bodies `cmp`-identical in the smoke). The reads per request collapse 3.7x;
the dev-host wall gain is only 7-8 % because the emulated expert math (not I/O) dominates
there. The gate: `cargo test --release -p rocket-inference --no-default-features
clef_batch_equals_single_records_on_the_emulated_engine -- --ignored --nocapture`.

Board check: see "Board test, phase 7" below.

## Media plumbing in the thinker (phase 8b, 2026-11-14)

`src/clef/media.rs` is everything between "the towers produced features" and "the decoder
ran"; the image tower exists since 8c (below), videos since 8d (see "Video requests") and the
audio tower, `audio` and soundtracks since 8e (see "Audio requests").

* **Placeholder block**: `MediaLayout { image_grids, video_grids, audio_frames (mel frames, explicit
  clips first then one soundtrack per video iff use_audio_in_video), explicit_audio,
  use_audio_in_video, second_per_grid }` -> `build_media_ids(&layout, newline_id)` (images, explicit
  audio, videos; audio-in-video interleave by `interleave_video_audio`) and
  `encode::encode_record_with_media(tok, req, max_length, max_state, &media_ids)` (the media block
  follows the 35-token `encode::prefix_tokens`, counts toward the fixed length; `encode_record` = empty
  block). Also `audio_out_len(frames)`, `grid_tokens`, `smart_resize` (factor 32, pixel budgets; for 8c).
  Test: ids of all 9 media fixtures equal the oracle's `input_ids`, question/option spans equal.
* **Positions**: `rope_index(ids, &layout) -> Positions {t,h,w}` is a literal port of HF
  `get_rope_index` (3-D branch only when an image or video grid exists; text/audio-only = plain `0..S`;
  `position_id_per_seconds` 13; audio-in-video merge by time; an error when pad counts disagree with the
  lengths, which HF would silently mis-position). Equal to the oracle's `position_ids` and `rope_delta`
  on all 9 fixtures. `Rope::from_positions` builds the interleaved `[24,20,20]` tables (slot `j` reads
  h if `j%3==1 && j<60`, w if `j%3==2 && j<60`, else t); with text positions it is bit-identical to
  `Rope::new`.
* **Splice + DeepStack**: `MediaFeatures { positions, splice_idx/rows, deepstack_idx, deepstack[3] }`
  (`MediaFeatures::assemble(ids, positions, &TowerOutputs, hidden)` locates the pads and checks counts;
  `splice`, `inject_deepstack(layer)` add after decoder layers 0-2 at visual rows only, before the tap).
* **Backbone API**: `forward_media[_tapped](ids, Option<&MediaFeatures>, opts)`,
  `forward_batch_media(&[RecordRef{ids, media}], opts, cap)` (per-record position streams, splice and
  DeepStack in a shared pass; one shared `Rope` is kept for all-text batches), `embed_input`. The text
  entry points delegate with `None`; layer functions take `&dyn RopeSource` (`Rope` = shared,
  `Vec<Rope>` = per record). CPU, Emu and NPU engines are unchanged for text-only (all existing tests,
  incl. bit-identity batching, pass).
* **Gates** (oracle dumps in `/tmp/opencode/clef/dump`, tower outputs fed from the dump):
  `cargo test --release -p rocket-inference --no-default-features media_backbone_matches_the_oracle_on_the_bf16_cpu_path -- --ignored --nocapture`
  and `..._on_the_emulated_int8_path` (AutoRound shards, = `ROCKET_CLEF_EMU=1`); `CLEF_IDS=a,b` selects.
  BF16 f32 CPU (dev host, 8 threads, ~26 s/record): layers 0-2 (DeepStack included) cosine 1.0, max|d|/peak
  1e-7..8e-7; image-small final_normed cosine 1.000000, max|dp| 2.5e-7; audio-5s 1.0, 3.7e-7; video-audio-small
  final cosine 0.99998 (25 near-tied router flips over 48 layers x 544 tokens), max|dp| 1.3e-5; all top-1 equal.
  Emulated int8 W8A8 (AutoRound shards): top-1 equal everywhere, max|dp| image 1.2e-2, audio 8.4e-3,
  video-audio 1.7e-2 (layer 0-2 cosine >= 0.99993; late layers drift as for text, cosine ~0.98, router sets differ).
  Non-ignored tests also cover the unit cases, the oracle layout/positions/ids, and a mini-model batch
  test (media batched == single, bit-identical on Emu; within 1e-4 on the CPU path).
* **Not done here**: the audio/video towers (8d, 8e), video/audio decoding (8f), board runs of media
  records. Images (8c) are wired: see "Vision tower and image requests".

## Vision tower and image requests (phase 8c, 2026-11-14)

`images` requests work end to end: `POST /v1/systemone` and `decide` accept
`"images": ["<path>" | "data:image/png;base64,..." | "https://..."]` (same fetch/decode helpers as the
EmbeddingGemma 2 server: 20 MiB, 10 s, 3 redirects, `ROCKET_MEDIA_FETCH=0` disables URLs; relative
`decide` paths resolve from the working directory). `audio` is still a 422 ("not implemented
yet"), `media_kwargs` is a 422, a source decoded above 16 MP is a 422 (this port's own memory guard).
A client error in an image is a 422 naming `images[i]`.

Files: `src/clef/vision.rs` (config, tensor index, forward, the lazy tower), `vision/preprocess.rs`,
`vision/compute.rs` (CPU / fp16 emulation / shared attention + padding helpers), `vision/npu.rs`
(aarch64 `npu` only), `vision/tests.rs`. Plumbing: `encode::encode_request` (the one entry the server,
`decide` and `ClefModel::encode` use: prepares the images, builds the placeholder block, counts it
against the cap, attaches `RecordMedia`), `ClefModel::media_features` (tower -> `rope_index` ->
`MediaFeatures::assemble` -> `forward_batch_media`), `ClefFront.images` (a `clef-pack` has no tower:
HTTP 422 for images).

* **Preprocessing** (`vision/preprocess.rs`): decode (PIL `convert("RGB")` semantics, mozjpeg for JPEG),
  `smart_resize` (factor 32, **65,536..1,048,576 pixels**), the ATen uint8 antialiased bicubic port of
  `gemma::media::resize_bicubic_aa`, `(v - 127.5) / 127.5` (bit-exact to the processor's fused
  rescale+normalize; `(v/255 - 0.5)/0.5` is not), patchify into merge-block order with `[channel,
  temporal, py, px]` rows, a still duplicated into both temporal slots (`patchify_pairs` also takes real
  frame pairs for video). **Gate**: decoded RGB bytes equal PIL's and the pixel values equal the oracle's
  `media_pixel_values` with **0 differing values** (bit for bit) for `media-image-small` (430,080 values),
  `media-image-cat` (3,870,720) and `media-images-two` (4,300,800), grids `14x20`, `42x60`, `14x20+42x60`.
* **Tower** (`vision.rs`): the `manual_vision` spec, host f32. Weights are **BF16 in both checkpoints**
  (all 351 `thinker.visual.*` tensors: shard 1 of the BF16 repo, shards 6/7 of the AutoRound repo: the
  AutoRound recipe quantizes only `thinker.model.layers`), mmapped from the shards named by
  `model.safetensors.index.json` and widened per use (no host copy, ~1 GiB in the page cache). The
  tower opens on the **first image request** (`vision tower opened in ...` log line); a request without
  images never touches it. Position table: the d3 `position_taps` (bilinear, `align_corners=True`) in
  block order; rotary and per-frame attention exactly as in the spec (a `[2,h,w]` grid equals two
  `[1,h,w]` runs). Output = `TowerOutputs` (`image`, `image_deepstack[0..3]`), rows concatenated in
  record order, consumed by `MediaFeatures::assemble`. The CPU attention is the blocked gemm kernel of
  `attn.rs` made non-causal.
* **Placements** (`TowerDevice`, `ROCKET_CLEF_TOWER_DEVICE=cpu|emu16|npu`; default = `npu` when the
  thinker runs on the NPU, else `cpu`):
  * `cpu`: f32 gemm. 2,520 patches in **5.7 s**, 280 patches in 1.0 s (dev host, 8 threads, includes
    widening the weights).
  * `emu16`: the host emulation of the NPU numerics (fp16 weights, fp16 activations in and out of every
    linear and the attention, f32 accumulation); an fp16 overflow is a `Fp16Range` error.
  * `npu` (aarch64 + `npu` builds): all **117 linears** (patch embed, 27 x qkv/proj/fc1/fc2, 4 mergers x 2) are
    packed once as **resident fp16** weights through `RocketCtx::pack_weight` (canonical tiling, any
    M >= 4; ~1.07 GiB of BOs that live as long as the tower), the path the EmbeddingGemma 2 and d3
    towers use: the BF16 -> fp16 conversion is exact for these weights (a non-finite result refuses the
    pack), and a native bf16 matmul (`Bf16Context`) has no speed advantage on this part and would need
    its own plumbing, so it was not used. `fc2` has `K = 4304` (not a multiple of 32): weight columns
    and activation are zero-padded to 4320. Bias, norms, rotary, GELUs and softmax stay on the host in
    f32. Attention goes per frame through `RocketFaCtx::flash_attn` (fp16 flash attention, no mask, the
    host fast softmax) with the **72-wide head zero-padded to 96 (q/k) and 80 (v/out)** (the driver wants
    `head_dim % 32`, `dv % 16`; padding with zeros changes neither the scores nor the softmax). The
    padding/layout contract is host-tested against a naive f64 model of the driver layout.
    `ROCKET_CLEF_TOWER_THREADS` (default 3) sizes the contexts; after every request the tower trims its
    scratch to `ROCKET_KEEP_MB` and releases the shard pages.
  * An activation that rounds to an fp16 infinity (or a driver `ROCKET_E_RANGE` score) is a `Fp16Range`:
    **that image reruns on the f32 CPU path** (`fallbacks()` counts them, one stderr line each). A device
    failure is the usual typed `NpuFailure` panic (503 / exit as for the thinker).
  * `ROCKET_CLEF_TOWER_CHECK=1` (non-CPU placements): after the tower ran, every image is rerun on the
    f32 CPU and a `tower check images[i] vs f32 CPU: merged cos ..., deepstack0..2 ...` line is logged: the
    on-board numerics check, no extra binary.
* **Tower gates** (dev host, oracle dumps `/tmp/opencode/clef/dump`; the AutoRound checkpoint's tower;
  `cargo test --release -p rocket-inference --no-default-features clef::vision`, the cat ones are
  `--ignored`):

  | image | arm | block 0 / 8 / 16 / 24 / 26 cosine | merged (cos, rel-to-peak) | DeepStack 0 / 1 / 2 rel-to-peak |
  |---|---|---|---|---|
  | small (280 patches) | f32 CPU | 1.000000000 everywhere; rel 7e-7 / 1.3e-5 / 2.9e-6 / 5.5e-6 / 1.9e-5 | 1.000000000, 1.05e-5 | 3.0e-6 / 9.6e-6 / 1.15e-5 |
  | cat (2,520 patches) | f32 CPU | 1.000000000 everywhere; rel 1.1e-6 / 1.3e-5 / 3.0e-6 / 1.3e-5 / 1.6e-4 | 1.000000000, 2.8e-5 | 4.3e-6 / 1.0e-5 / 2.8e-5 |
  | small | fp16 emulation | 0.9999999 / 0.9999973 / 0.9999925 / 0.9999901 / 0.9999596 | 0.99998985, 6.9e-3 | 1.5e-3 / 8.0e-3 / 1.2e-2 (cos 0.9999976 / 0.9999907 / 0.9999803) |
  | cat | fp16 emulation | 0.9999999 / 0.9999981 / 0.9999949 / 0.9999769 / 0.9999531 | 0.99998962, 1.2e-2 | 7.9e-4 / 9.7e-3 / 2.6e-2 (cos 0.9999991 / 0.9999906 / 0.9999605) |

  (rel = max |d| / peak of the oracle tensor; block 26's peak is ~1.8e3 on a few outlier channels, so its
  rel value is dominated by them: f32 max |d| 0.28, fp16-emulated 141 = fp16 spacing at 1.8e3.) The f32
  port is as close to the oracle as the oracle's own HF-vs-plain-torch selfcheck (1e-5..1e-4); the fp16
  emulation never overflowed (no CPU fallback) and is what the NPU numerics should reach: cosine
  >= 0.99995 on every tap, 0.99998 on the merged tokens. The same numbers come out of the BF16 repo's
  tower and the AutoRound repo's (`the_tower_opens_on_the_autoround_shards_too`: cosine 1.0, rel 1e-5).
* **Answers vs the oracle** (`image_answers_*` tests, `ClefModel::answer` = decode + tower + thinker +
  head on the AutoRound shards; the oracle is the f32 BF16 stream; **the BF16 checkpoint was not on the
  host for this round, so the tight BF16 gate was not run**: the test picks a 5e-3 bound when
  `CLEF_MODEL_DIR` is a BF16 directory):

  | path | `media-image-small` (319 tokens) | `media-image-cat` (980 tokens) |
  |---|---|---|
  | thinker f32 CPU on the int8 weights (weight-only quantization) | max \|dp\| 3.0e-3, top-1 equal, 25.8 s | 5.5e-3, top-1 equal, 41.1 s |
  | emulated int8 W8A8 thinker (`ROCKET_CLEF_EMU=1` semantics) | 2.5e-3, top-1 equal, 27.7 s | 1.8e-2, top-1 equal, 81.8 s |

  (text-only fixtures sit at 0.0136 / 0.026 max \|dp\| on the same paths, so the image records are inside
  the existing quantization band; with the oracle's own tower outputs the 8b gate gave 1.2e-2 on the
  small image.) `serve` smoke (emulated engine, tower on the CPU): a `data:` PNG 28.0 s (`tokens=319`,
  `colorful 0.9059, shape circle 0.9154`), two images by path 34.2 s (`tokens=392`); a missing file,
  an undecodable `data:` URL and an `audio` entry are 422s with the reason, nothing else is affected.
* **Memory/time on the board (expected, not measured)**: the tower adds ~1.07 GiB of BOs to the thinker's
  ~0.93 GiB (resident attention) and the expert streams; pack time ~10-30 s at the first image request (the
  d3 tower packed 0.28 GiB in 4.3 s); the NPU tower pass for the cat should be a few seconds (the emb2
  tower at 2,394 patches: 10.6 s, but that has 12 blocks of 1152 with 64-wide heads; this one has 27).
  The thinker pass is unchanged apart from the extra rows (`+0.1 s/token`, the cat adds 630).

### Board commands for 8c

```sh
# aarch64 build, copy as /root/rocket-inference/rocket-inference-p8c (+ data/ and tools/clef_fixtures_media.json)
cargo build --release -p rocket-inference --target aarch64-unknown-linux-gnu --no-default-features --features npu
# stop home-llm-gateway-embed-1 / -decision-1 as for phase 6; image cases only:
python3 -c "import json;a=json.load(open('tools/clef_fixtures_media.json'));json.dump([c for c in a if c['id'] in ('media-image-small','media-image-cat','media-images-two')],open('/tmp/img_cases.json','w'))"
cd /root/rocket-inference     # relative `data/...` paths resolve from here
ROCKET_CLEF_TOWER_CHECK=1 ROCKET_PHASE_LOG=1 taskset -c 4-7 ./rocket-inference-p8c decide \
    --model-dir /mnt/nvme/models/clef-omni-int8-autoround --device npu \
    --requests /tmp/img_cases.json --out /tmp/clef-img.json
```

Expect: `clef: vision tower opened in N s (fp16 resident on the NPU (117 weights, ~1100 MiB of BOs))`, one
`vision tower: ... patches -> ... tokens in X s` line per record, and per image a `tower check` line
with merged cosine >= 0.9999 and DeepStack cosines >= 0.9999 (the fp16 emulation above: 0.99996-0.999999; a
cosine below 0.999 means a real device/layout problem: try `ROCKET_CLEF_TOWER_DEVICE=cpu` for the answers
and report the check line). The answers should match the host emulation of the shard run (small:
colorful ~0.90, shape circle ~0.92; cat: animal cat ~0.95) within the usual |dp| <= 0.03. Check the
thinker's expert-stream wall is unchanged and the peak anon (the tower's mapped pages are dropped after
every request). To measure the tower alone, compare the `vision tower` seconds against
`ROCKET_CLEF_TOWER_DEVICE=cpu`.

## Concurrent uploads (2026-11-26)

A valid baseline JPEG (`512x910`, as a `data:image/jpeg;base64,...` URL) intermittently got
`422 {"detail":"images[0]: could not decode the image (The image format could not be determined)"}`
from the AutoRound `/v1/systemone` server, while the same JPEGs sent alone or as a three-image
request answered 200. The bytes the decoder saw were empty/partial, not a vision or checkpoint
failure: `image::load_from_memory` says exactly that for empty input.

**Cause.** `resolve_media` wrote every `data:` payload to
`<tmp>/rocket-inference/upload-{pid}-{nanos}.{ext}`, with the name from
`SystemTime::now().as_nanos()` only, through `std::fs::write` (which opens with `truncate`), and
`ResolvedMedia::drop` removed the path. The clock ticks in **20 ns** steps on the dev host, so two
encoders that read the same tick share a path. `/v1/systemone` encodes on the blocking pool
(`server::blocking`), and refinery sends **three concurrent decision requests with three previews
each**, i.e. nine concurrent uploads: one request's truncate (or its guard's `drop`) can empty or
delete the file another one is reading, giving `The image format could not be determined` (a
`read` of a deleted path is the other shape, `No such file or directory`). Legacy-naming probe,
same temp dir and payload sizes as `data/cat.jpeg`:

| writers | writes | duplicate names | empty reads | content mismatches | missing files |
|---|---|---|---|---|---|
| 3 | 9,000 | 1 | 1 | 0 | 1 |
| 4 | 12,000 | 8 | 7 | 1 | 7 |
| 8 | 8,000 | 9 | 8 | 2 | 5 |
| 16 | 6,400 | 22 | 3 | 20 | 0 |

**Fix** (`src/gemma/media.rs`, `src/clef/vision/preprocess.rs`):

* A `data:` image decodes **from its bytes** through the new `load_image_value` ->
  `decode_image`, with no temp file at all: nothing to collide on or delete. `load_rgb`
  (server and `decide`) uses it; paths and `http(s)` URLs keep the file/guard path.
* Every media value that still needs a file (audio, video, remote fetches, the `/embed`
  images) gets `upload-{pid}-{nanos}-{seq}.{ext}`: a per-process `AtomicU64`, the pid, and
  `create_new`, which also refuses a stale file from a killed run or a reused pid. The file is
  written through that handle (`write_all`), and a failed write removes the partial file.
* `load_image` reports an empty file with its path and size (and `decode_image`'s context now
  includes the byte count), so a truncated-share, if it ever happens again, names the cause
  instead of only "could not determine the format". No retry: complete bytes never failed, and
  a retry would have hidden the collision.

**Tests** (`src/gemma/media.rs`, all dev-host, no model): `concurrent_temp_files_never_share_a_path_or_content`
(16 threads x 128 temp writes, every caller's bytes intact and all paths unique),
`concurrent_data_url_images_decode_their_own_payload` (three concurrent requests x three
previews x 25 rounds over four fixtures, one of them a JPEG through mozjpeg: every decode
lands on its own dimensions/colour), `concurrent_resolved_uploads_survive_until_decoded`
(the guard path `/embed` images use, four x three x 15), `a_data_url_image_decodes_like_the_file`
(a JPEG declared `image/png` still decodes as a JPEG, pixel-identical to `decode_image`), and
`empty_uploads_report_the_path_and_size` (empty file, empty base64 payload, truncated JPEG),
plus `clef::vision::tests::a_data_url_image_decodes_like_its_file` (the `images[i]` boundary:
identical pixels to the file, `images[2]: ... carries no bytes` for an empty payload).
Restoring the legacy naming fails the temp-file test every run (empty read / duplicate path);
`cargo test -p rocket-inference --no-default-features` = 378 pass / 26 ignored,
`cargo fmt --check` is clean and clippy gains no new warnings.

**Residual risk.** Remote `http(s)` images and the EmbeddingGemma `/embed` image path still
decode from a fetched temp file, now uniquely named. A killed process leaves stale uploads in
`<tmp>/rocket-inference` (no sweep; `create_new` skips them). Nothing about the decode itself
changed: pixel gates on the same fixtures still pass bit for bit.

## Video requests (phase 8d, 2026-11-15)

`videos` requests work end to end (soundtracks since phase 8e, see "Audio requests"; the
paragraph "Soundtrack policy" below is the 8d state): `POST /v1/systemone` and `decide` accept
`"videos": ["<path>" | "data:video/mp4;base64,..." | "https://..."]` (same fetch helpers and limits as
images: 20 MiB, 10 s, 3 redirects, `ROCKET_MEDIA_FETCH=0`). Files go through ffprobe/ffmpeg (the same
binaries EmbeddingGemma 2 and d3 use; the image installs them). Several videos and images can share a
record; the block order is images, then videos whatever the JSON order.

**Soundtrack policy.** The release uses the tracks of the videos only when EVERY video of a record has
one (`use_audio_in_video = all(track is not None)`); one silent video makes it ignore all tracks. In 8d
the audio tower did not exist, so a record where the release WOULD use the tracks was a 422. **Since 8e
that 422 is gone**: those tracks are decoded and run through the audio tower, interleaved with the video
tokens (below); a record with at least one silent video is served with every track ignored, exactly as
the oracle treats it. The probe asks ffprobe for an audio stream and then decodes the first one (16 kHz
mono f32), the release's `_decode_audio is None` rule.

Files: `src/clef/vision/video.rs` (probe, time rule, ffmpeg decode, processor), `ProbedVideo` /
`PreparedVideo`, `VisionTower::encode_media` (images + videos, one tower run per item), `encode::
encode_request` (probe all -> soundtrack refusal -> decode/prepare each with the remaining token budget),
`ClefModel::media_features` (the tower, `rope_index`, `MediaFeatures::assemble`: video pad rows + DeepStack
for the video pad positions, per `media.rs` of 8b, which already had the video layout/positions),
`RecordMedia.videos`, `ClefRequest.videos`/`has_audio`.

* **Sampling** (`sample_frames`): the release's time rule, `frame.time is None or frame.time + 1e-6 <
  len(kept)/2.0` -> skip; `frame.time = pts * time_base` from ffprobe (`frame=pts` of the first video stream
  in decode/presentation order + the stream `time_base`, computed as `pts * num / den` like PyAV); an odd count
  repeats the last frame. **Frame cap** (this port's, the release has none): more than
  `ROCKET_CLEF_VIDEO_MAX_FRAMES` (default 64, i.e. 32 temporal groups) sampled frames is a 422 before any
  decode. A source above 16 MP, a file without a video stream and an ffmpeg decode failure are 422s naming
  `videos[i]`.
* **Per-frame cap** (`capped_size`): `scale = min(1, sqrt(262144 / (w*h)))`, `width = max(2,
  round(w*scale/2)*2)` (ties to even, applied even when no scaling happens: 481 -> 480). One ffmpeg run:
  `-noautorotate -map 0:v:0 -vf "select='eq(n\,i)+...',scale=W:H:flags=bilinear:in_h_chr_pos=0:in_v_chr_pos=128,
  format=rgb24" -fps_mode passthrough -f rawvideo`. **The chroma-position options matter**: PyAV's
  `to_ndarray(format="rgb24", width, height)` is swscale bilinear with swscale's default siting (4:2:0 =
  horizontal 0, vertical 128); the ffmpeg scale filter alone derives a different siting from the stream's
  chroma-location metadata and differs by up to 66/255 on a scaled clip (found by sweeping PyAV's
  `interpolation` and the filter flags; `-noautorotate` because PyAV ignores rotation side data).
* **Processor**: `smart_resize` with the VIDEO table (131,072..786,432 px, factor 32; small clips are
  upscaled), per-frame ATen antialiased bicubic uint8 resize (the same port as images), `(v - 127.5)/127.5`,
  frames paired into temporal groups, rows `[channel, temporal 2, py, px]` in merge-block order per group
  (`patchify_pairs`). The grid is `[frames/2, h/16, w/16]`; tokens = `t*h*w/4`, each video adds
  `tokens + 3` (`<|vision_start|>`, `<|vision_end|>`, `\n`) to the record's count and is refused up front
  (before any resize) when it does not fit `--max-tokens`.
* **Tower and thinker**: the 8c tower is reused unchanged (per temporal group attention segments, position
  table repeated per group, DeepStack taps of the video run feeding the video pad positions; video position
  ids `13 * group` on the time stream, `second_per_grid = 1.0`). The lazy tower and its NPU contexts are
  shared with images. NPU: attention already ran per segment (a frame group is at most 3,072 patches); the
  resident matmul now chunks above 4,096 rows (`MAX_ROWS`, bit-identical: rows are independent) so a video's
  `[P, 4320]` fp16 input BO stays bounded. `ROCKET_CLEF_TOWER_CHECK=1` also checks `videos[i]` against the f32
  CPU. aarch64 `npu` release build and clippy are clean; **not run on hardware**.

### Gates (dev host, 8 threads; oracle dumps `/tmp/opencode/clef/dump`, BF16 checkpoint for the towers)

| gate | result |
|---|---|
| decoded frames vs the oracle's `media_video_frames_0` (PyAV) | `media-video-silent` 8 frames 192x144: **0 of 663,552 bytes differ**; `media-video-test` 8 frames 480x360: **0 of 4,147,200** |
| pixel values vs `media_pixel_values_videos`, grids `[4,20,28]` / `[4,22,30]` | **0 of 3,440,640 / 0 of 4,055,040 values differ** (bit-identical) |
| scaled frames vs PyAV 19.0.2 `load_video` (clips above the frame cap: 1280x720 with AAC -> 682x384, 640x480 -> 592x444, NTSC 30000/1001 fps) | **0 differing bytes** in all three (6 frames each; frame count and sizes equal) |
| ids vs oracle `input_ids` (`media-video-silent`, 796 tokens, 560 video pads) and `rope_index` vs `position_ids` | equal |
| tower f32 CPU (`media-video-silent` 2,240 patches in 4.6 s; `media-video-test` 2,640 in 5.4 s) | cosine 1.000000000 on every tap; rel-to-peak: blocks 0/8/16/24 <= 8.1e-6, block 26 5.9e-5 / 1.3e-4, merged **1.9e-5 / 2.2e-5**, DeepStack 3.6e-6 / 2.3e-5 / 2.3e-5 and 2.1e-6 / 1.4e-5 / 2.7e-5 |
| tower fp16 emulation (what the NPU should reach) | silent: cosine 0.99998739 (block 26), merged 0.99999233, DeepStack 0.99999874 / 0.99999388 / 0.99999146; test: 0.99998322, 0.99999066, 0.99999939 / 0.99999724 / 0.99999285 |
| answers, BF16 f32 CPU thinker (`media-video-silent`) | max \|dp\| **1.2e-3**, top-1 equal, 796 tokens, 35 s (image-small on the same path: 1.9e-3) |
| answers, emulated int8 thinker on the AutoRound shards | max \|dp\| 8.0e-2, top-1 equal, 66.7 s. The 8b gate with the ORACLE's own tower outputs gives 9.7e-2 on the same `motion` question (p = 0.38, final-norm cosine 0.945, 17.5k router set mismatches), so this is the int8 thinker's band on a long record, not the video path |
| `serve` smoke (emulated engine, `--max-tokens 4096`) | silent video by path and as a `data:` URL: 200, 711 tokens, `motion` 0.298 (59 s each); `test.mp4` (has AAC), a `data:` clip with AAC, `audio` field, a non-video file, 8 copies over the token cap: all 422 with the reason; `/health` stays ok |

Unit tests (`cargo test -p rocket-inference --no-default-features`: 306 pass, 17 ignored): the time rule
(8/25/30 fps, the 1e-6 tolerance, missing pts), the frame-cap rounding, the VIDEO smart-resize table, the
temporal pairing layout, the budget refusal, the request parsing, soundtrack refusal vs "one silent video
makes it ignore every track", data-URL probing, the frame cap on a generated 40 s clip, the 20-frame
upscaled clip, `encode_media` slots + "a `[3,h,w]` run equals three `[1,h,w]` runs". The ignored gates run
with `cargo test --release -p rocket-inference --no-default-features -- --ignored --nocapture
clef::vision::tests::the_f32_tower clef::vision::tests::the_fp16 clef::vision::tests::video_answers`
(`HF_HOME=/mnt/BtrTrashCan/huggingface`). The PyAV scaled-frame dump is `tools/clef_pyav_video_dump.py`
(needs `av` + `numpy` in a scratch venv; the oracle venv no longer has `av`).

**Caveats.** (1) Decoder-version sensitivity: the bit-identity above is ffmpeg n9.0.2 CLI vs PyAV 19.0.2 (its
own bundled libswscale). An ffmpeg of another major (the board's Debian 7.1.5) can convert YUV->RGB 1-2/255
differently (d3 saw 2/255 on the board vs the dev host, AGENTS.md); not measured for Clef. (2) `ffprobe -show_frames`
decodes the whole video to list pts (cost ~ one decode; fine for the frame cap's clip lengths, slow for long 1080p
files, which the 20 MiB fetch limit and the 64-frame cap bound for URLs/uploads; local paths are unbounded).
(3) Frame times use ffprobe's `pts` of the first video stream; a stream with unset pts keeps no frames (PyAV:
`time is None`). (4) A still image file given as a video (one frame) is accepted, as PyAV would. (5) Mixing a video with
sound and a silent one works, but the release then ignores the track of the audible one too.

### Board commands for 8d

```sh
# aarch64 build as for 8c; copy as rocket-inference-p8d, plus data/ (the three mp4s) and tools/clef_fixtures_media.json
python3 -c "import json;a=json.load(open('tools/clef_fixtures_media.json'));json.dump([c for c in a if c['id']=='media-video-silent'],open('/tmp/vid_cases.json','w'))"
cd /root/rocket-inference
ROCKET_CLEF_TOWER_CHECK=1 ROCKET_PHASE_LOG=1 taskset -c 4-7 ./rocket-inference-p8d decide \
    --model-dir /mnt/nvme/models/clef-omni-int8-autoround --device npu \
    --requests /tmp/vid_cases.json --out /tmp/clef-vid.json
```

Expect `clef: videos[0]: 192x144 source, 8 sampled frames at 448x320 -> grid [4, 20, 28], 560 tokens`, the tower
line (`1 video(s), 2240 patches -> 560 tokens`; the CPU does it in ~4 s here, the NPU tower should be a few seconds), and
`tower check videos[0] vs f32 CPU: merged cos >= 0.9999, deepstack0..2 >= 0.9999` (fp16 emulation: 0.99998-0.999999;
below 0.999 is a device/layout problem: try `ROCKET_CLEF_TOWER_DEVICE=cpu`). The answer should be near the dev host's
`motion 0.298` (emulated int8) within the usual |dp| ~0.1 on this record. Check the ffmpeg frames on the board against
the dev host (`ffmpeg` 7.1.5 vs n9.0.2): the `video.frames` count and, if answers drift, dump both sides' frames. (Since
8e a request with `data/test.mp4` is served as audio-in-video: see "Board commands for 8e".)

## Audio requests (phase 8e, 2026-11-15)

`audio` requests and audio-in-video work end to end: `POST /v1/systemone` and `decide` accept
`"audio": ["<path>" | "data:audio/wav;base64,..." | "https://..."]` (same fetch helpers and limits as images and
videos: 20 MiB, 10 s, 3 redirects, `ROCKET_MEDIA_FETCH=0`). Any container ffmpeg opens works: the FIRST audio
stream is decoded (an mp4 with a soundtrack is a valid `audio` entry). Block order in the record: images,
explicit audio clips, videos, whatever the JSON order. A video whose soundtrack the release would use (EVERY video
of the record has an audio stream with at least one sample) is decoded alongside and interleaved as audio-in-video.

Files: `src/clef/audio.rs` (config, tensor index, the tower, lazy), `audio/mel.rs` (Whisper log-mel),
`audio/decode.rs` (ffmpeg decode, caps), `audio/tests.rs`; plumbing in `encode::encode_request`
(`RecordMedia.audio: Option<MelBatch>`), `ClefModel::{audio_tower, media_features}`, `ProbedVideo::soundtrack`,
`ClefRequest.audio`. The vision tower's `Exec` placements are shared: `compute::make_exec` now takes the linears
(`&[&Lin]`), so the NPU packing, fp16 emulation and fallback code is common.

* **Decode** (`audio/decode.rs`): `ffmpeg -map 0:a:0 -ac 1 -ar 16000 -t cap+1 -f f32le` = the release's PyAV
  `_decode_audio` (first stream, mono, 16 kHz, f32). **Bit-identical to the oracle's decoded samples** for every
  fixture (speech5s.wav 80,000 samples, the AAC 22.05 kHz / 44.1 kHz tracks of `clef-video-audio-small.mp4`
  32,000 / `test.mp4` 64,000: 0 differing samples). The same decoder gives a video's soundtrack
  (`None` = no audio stream or no samples = "silent", the release's rule). A clip under 400 samples (one STFT
  window) is a 422 (`audio[i]: the audio is too short`); a file without an audio stream, a missing file or an
  undecodable `data:` blob is a 422 naming `audio[i]`/`videos[i]`.
* **Length cap** (this port's, the release has none): `ROCKET_CLEF_AUDIO_MAX_SECONDS` (default **300**, 3,900
  tokens) per clip, a 422 over it; decoding stops one second past the cap so a huge file costs bounded memory.
  The audio block also counts against `--max-tokens` like every media block (`audio[i]` is named in the refusal).
* **Log-mel** (`audio/mel.rs`): `WhisperFeatureExtractor(feature_size 128, n_fft 400, hop 160, padding=longest)`
  = periodic Hann(400), `torch.stft(center=True)` (reflect padding 200), power over the first `N/160` frames (the
  last STFT frame is dropped), the 201x128 Slaney-scale Slaney-norm filter bank (f32-rounded like the extractor),
  `log10(clamp(1e-10))`, per-clip `max(x, max - 8)`, `(x + 4)/4`; valid frames = `min(ceil(n/160), N/160)` (the
  mask is `[::160]` trimmed by one when `N % 160 != 0`). **All clips of a record are ONE batch: each is zero-padded
  to the longest BEFORE the STFT** (a short clip's last frame sees zeros instead of reflect padding, clef-oracle.md
  §7.4); the explicit clips and the soundtracks share the batch. The FFT is f64 (rustfft) and the filter matmul f64
  over the f32 filters. Gate vs the oracle's `media_input_features`: `media-audio-5s` **max |d| 4.6e-6**
  (0 of 64,000 values over 1e-5); the AAC tracks 5.0e-5 / 6.3e-5 on 329 / 608 of 25,600 / 51,200 values over
  1e-5 **and that is torch's own f32 rounding, not this port**: the same samples through torch f64 differ from
  the oracle's f32 dump by 4.985e-5 and from this port by 1e-7 (low-energy mel bins 8 decades under the peak
  where f32 FFT noise shows). `media-mixed-av` (a 5 s explicit clip + a 2 s track, padded together) agrees to 5.0e-5
  as well, valid lengths `[500, 200]` equal.
* **Tower** (`audio.rs`): the `manual_audio` spec, host f32, in the order of the oracle doc: 100-frame chunks
  (the tail zero-padded), 3 x `Conv2d(k3 s2 p1)` + GELU(erf) (480 channels; `conv2d1` has `K = 9` and runs on the
  host in f32, `conv2d2/3` as im2col matmuls with `K = 4320`, batches of 8 chunks to bound the matrices),
  `(c, f)` flatten -> `conv_out` (7680 -> 1280, no bias) + the sinusoid table (positions 0..12, restarting per
  chunk), only the valid steps of each chunk (`audio_out_len`), attention windows of `max_valid * 8` = 104 tokens
  per clip (full attention inside, never across), 32 pre-LN layers (eps 1e-5, 20 x 64 heads, no rotary, GELU
  erf FFN 5120), `ln_post`, `proj1` + GELU, `proj2` (-> 2048). Weights are BF16 in both checkpoints (BF16 repo shard
  1, AutoRound repo shard 6), mmapped and widened per use (nothing copied on the host); the tower opens on the
  **first request with audio** (`clef: audio tower opened in ...`), independent of the vision tower (an audio-only
  record never touches it; a clef-pack has neither: 422).
* **Placements** (`ROCKET_CLEF_TOWER_DEVICE=cpu|emu16|npu`, the same switch and default as the vision tower):
  `cpu` f32; `emu16` the fp16 emulation (weights, activations in and out of every linear in fp16, f32 accumulation;
  an overflow reruns the batch on the CPU); `npu` (aarch64 + `npu` builds, **compiles and clippy-clean, never ran on
  hardware**): every linear resident fp16 (`conv2d2`, `conv2d3`, `conv_out`, 32 x q/k/v/out/fc1/fc2, `proj1/2` = 197
  weights, **~1.2 GiB of BOs**, packed when the tower opens: expect 15-40 s of pack time and budget the memory next to
  the vision tower's 1.07 GiB and the thinker; the tower stays resident once opened). **Window attention stays on
  the host in f32 in every placement** (`ROCKET_CLEF_AUDIO_ATTN=device` asks the placement to run it via
  `flash_attn` per window): a 104-token window is dispatch-bound on the NPU (about 1,200 dispatches for 300 s of
  audio, against ~2 GFLOP per layer for the CPU, ~2 s in all). `ROCKET_CLEF_TOWER_CHECK=1` also reruns the audio batch on
  the f32 CPU and logs `tower check audio vs f32 CPU: features cos ... rel-to-peak ...`.
* **Audio-in-video** (`encode_request`): when every video has a soundtrack with samples, the tracks are appended to
  the explicit clips (explicit first, then one per video in video order), the batch's mel is computed once, and
  `MediaLayout { audio_frames, explicit_audio, use_audio_in_video: true }` drives `build_media_ids` (the
  `interleave_video_audio` rule: video token k at time `group * 13`, audio token j at time j, video first on ties) and
  `rope_index` (the audio rule with the 3-D branch). Each video's `<|vision_start|><|audio_start|> ...
  <|audio_end|><|vision_end|>` block counts toward the token cap with its audio pads.
* **Positions**: an audio-only record gets plain `0..S` positions in all three streams (HF `get_rope_index`'s else
  branch: no image/video grid); audio next to an image/video takes the 3-D branch. Both were already in 8b; the gates
  below check them against `position_ids`.

### Gates (dev host, 8 threads; oracle dumps `/tmp/opencode/clef/dump`, BF16 checkpoint for the f32 arms)

| gate | result |
|---|---|
| decoded samples vs the dump (`media_audio_samples_*`), 5 clips over the 4 audio records | **0 differing samples** in all |
| log-mel vs `media_input_features` | 4.6e-6 (audio-5s), 5.0e-5 / 6.3e-5 / 5.0e-5 (the AAC tracks and the mixed batch): torch's f32 rounding, see above; valid lengths equal |
| ids / positions / audio-in-video flag vs the oracle (`audio_records_get_the_oracle_ids_positions_and_counts`) | equal for `media-audio-5s` (65 pads, text positions), `media-video-audio-small` (V\*140 A\*13 interleave, 280 + 26), `media-video-test` (660 + 52), `media-mixed-av` (explicit 65 + track 26, image, video) |
| f32 tower vs the dumped taps (`the_f32_tower_matches_the_oracle`, release, 0.6-1.8 s per record) | cosine **1.000000000 on every tap** of all four records; rel-to-peak: `conv_out` 3.9e-7, layer 0 1.0e-6, layer 15 1.4e-6, layer 31 4.0e-6..2.3e-5, `ln_post` 1.4e-6..2.7e-5, **features 3.3e-6 / 6.6e-6 / 2.6e-5 / 8.9e-6** (max abs 8.4e-7..4.9e-6) |
| same tower on the AutoRound repo's shard 6 (`media-audio-5s`) | identical numbers (the tower tensors are the same BF16) |
| fp16 emulation (`the_fp16_emulated_tower_follows_the_oracle`) | features cosine **0.9999997 / 0.9999996 / 0.9999993 / 0.9999963** (5s / small / test / mixed-av), rel-to-peak 8e-4 .. 1.0e-2 (the mixed-av's 91 tokens peak at layer 31 with rel 5.1e-3, cos 0.9999988) |
| answers, BF16 f32 CPU thinker (`audio_answers_match_the_oracle_on_the_bf16_cpu_path`) | max \|dp\| **3.6e-7** (`media-audio-5s`, 302 tokens, 23.8 s), **2.3e-5** (`media-video-audio-small`, 544 tokens), **2.1e-6** (`media-video-test`, 952), **2.1e-5** (`media-mixed-av`, 678); top-1 equal everywhere |
| answers, emulated int8 thinker on the AutoRound shards | max \|dp\| 9.3e-3 / 4.9e-3 / **5.3e-2** (`media-video-test`, the 952-token record, the int8 thinker's band as on the other long records) / 1.4e-3; top-1 equal everywhere |
| `serve` smoke (emulated engine, `--max-tokens 4096`, tower on the CPU) | `audio` speech5s.wav: **200**, 283 tokens, 25 s, `kind speech 0.8903`; `audio` = an mp4 with a soundtrack: 200, 244 tokens; audio-in-video `clef-video-audio-small.mp4`: 200, 526 tokens, 44 s; audio-in-video `test.mp4`: 200, 932 tokens, 77 s; image + explicit audio + audio-in-video record: 200, 667 tokens, 56 s (the audio tower logs `2 clip(s), 700 mel frames -> 91 tokens`). **422**: a text file (`the file has no audio stream`), a missing path, an undecodable `data:` blob (ffmpeg's reason), a PNG; with `ROCKET_CLEF_AUDIO_MAX_SECONDS=3`: speech5s (`the audio is longer than 3 s`) and a 4 s soundtrack (`videos[0] soundtrack: ...`). `/health` stays ok |

Unit tests (`cargo test -p rocket-inference --no-default-features`: 324 pass, 22 ignored): Slaney scale and filter
bank, the padding-before-STFT artefact, the trimmed-mask valid length, the log-mel floor, chunking and window
bounds, the sinusoid table, im2col + matmul == naive stride-2 conv, `conv2d1` == naive conv + GELU, a synthetic
2-layer tower checkpoint (open, run, deterministic, tokens of another clip and another window do not move a token,
a clip alone == inside a batch, the fp16 emulation follows f32), the request parsing, encode errors (undecodable,
missing, no stream, too short, over the cap, over the token cap, data: URL == path). The ignored gates:
`cargo test --release -p rocket-inference --no-default-features clef::audio -- --ignored --nocapture`
(`HF_HOME=/mnt/BtrTrashCan/huggingface`; `CLEF_IDS=a,b` selects the answer records). The 8d unit test that expected a
422 for a soundtrack now expects the audio-in-video layout (`soundtracks_are_used_only_when_every_video_has_one`).

**Caveats.** (1) The f32 tower is as close to the oracle as the oracle's own HF-vs-plain-torch selfcheck (1e-6..3e-5);
the log-mel differs from the oracle's f32 dump by torch's own rounding at the 1e-5..6e-5 level, which does not move the
tower output visibly (the tower gates above start from the dumped features, the answer gates from this port's own mel).
(2) A mel batch whose longest clip is shorter than 25 ms or any clip under 400 samples is a 422. (3) Mel frames beyond a
clip's valid length are computed but never read (padding, as in HF). (4) Not run on the board: the ~1.2 GiB resident
fp16 pack, ffmpeg 7.1.5's AAC decode (the CLI of the dev host's n9.0.2 is bit-identical to PyAV; the board's Debian
7.1.5 was not compared), the NPU numerics. (5) `ROCKET_CLEF_AUDIO_MAX_SECONDS` is read at request time, a clip is
fully decoded to RAM (300 s = 19 MB of f32 plus 15 MB of mel features).

### Board commands for 8e

```sh
# aarch64 build as for 8c; copy as rocket-inference-p8e, plus data/ and tools/clef_fixtures_media.json
python3 -c "import json;a=json.load(open('tools/clef_fixtures_media.json'));json.dump([c for c in a if c['id'] in ('media-audio-5s','media-video-audio-small','media-video-test','media-mixed-av')],open('/tmp/aud_cases.json','w'))"
cd /root/rocket-inference
ROCKET_CLEF_TOWER_CHECK=1 ROCKET_PHASE_LOG=1 taskset -c 4-7 ./rocket-inference-p8e decide \
    --model-dir /mnt/nvme/models/clef-omni-int8-autoround --device npu \
    --requests /tmp/aud_cases.json --out /tmp/clef-aud.json
# the tower on the CPU for comparison (answers + wall of the tower alone)
ROCKET_CLEF_TOWER_DEVICE=cpu taskset -c 4-7 ./rocket-inference-p8e decide ... (same arguments)
```

Expect `clef: packed a tower on the NPU: 197 weights, ~1240 MiB of BOs in N s` once, `clef: audio tower opened in N
s (fp16 resident on the NPU (197 weights, ~1240 MiB of BOs), window attention on the host (f32))`, per record
`clef: audio tower: 1 clip(s), 500 mel frames -> 65 tokens in X s` and `tower check audio vs f32 CPU: features cos
>= 0.9999 rel-to-peak < 0.02` (the host fp16 emulation above gives 0.9999963..0.9999997; below 0.999 is a
device/layout problem: rerun with `ROCKET_CLEF_TOWER_DEVICE=cpu` and report the check line). The answers should match
the dev host's emulated-int8 numbers (`media-audio-5s`: `speech` 0.8596 oracle / ~0.89 int8 emulated) within |dp| ~0.1.
`ROCKET_CLEF_AUDIO_ATTN=device` is an experiment: compare the tower seconds with the default. Check memory: `RssAnon`
and the BO total (`ROCKET_MEM_LOG=1`) with both towers opened (1.07 + 1.2 GiB) next to the thinker.

## Mixed batches: serve, decide and tower lifetime (phase 8f, 2026-11-16)

Audited and finished the media path through the existing batcher: the batch record already
carries decoded media (`EncodedRecord.media`), so `ClefModel::answer_encoded` runs each
record's vision/audio tower **before** the shared thinker pass and hands per-record
`MediaFeatures` (positions, placeholder splice, three DeepStack taps) to
`Backbone::forward_batch_media`. No batch-layer code was needed: the per-record plumbing
landed in 8b-8e and the generic batcher in phase 7. What was missing is below.

- **Failure isolation** (already in `answer_encoded`): a validation/decode failure happens in
  `encode` before queueing and fails that record alone; a tower failure in `media_features`
  leaves the shared pass with that record omitted; a failure of the shared pass fails its
  members. The server's `/v1/systemone` returns 422 for the failed record and 200 for the rest.
- **Row caps count media tokens**: `rows = enc.input_ids.len()` includes the image/video/audio
  placeholders (the 5-record gate below is 2,256 rows, of which 1,044 are media), both in the
  batcher's `cost` and in `decide`'s `plan_batches`. A job over `--batch-max-tokens` opens the
  next pass. (P3: `decide` no longer calls `plan_batches` and the batcher's cost cap is
  unlimited; the cache-aware model chunker enforces the row cap on computed rows — see phase 9.)
- **Lazy-load tracking in serve logs**: the first use of each tower prints a structured line
  `clef tower loaded (lazy, first use) modality="vision"|"audio" seconds=… placement=…`
  alongside the human `clef: … tower opened in …s` line. `/health` and `/v1/models` never take
  the model lock, so they stay responsive (measured 6 ms / 200 while the batch held the lock
  and loaded towers).
- **Peak anon**: the `clef batch` line and every `decision request` line now carry
  `peak_anon_mib`; the `clef` OTel span already records it. Media bytes/tensors live in the
  `EncodedRecord`s and are dropped when the batch returns; `tower.trim(ROCKET_KEEP_MB)` runs
  after each tower use, and `run_locked` calls `trim_after_request()` + `log_npu_mem()` once per
  batch. Five sequential media requests showed flat `RssAnon` (1,587 -> 1,587 MiB).
- **`ROCKET_CLEF_TOWER_RELEASE=1`** (default **off**): drop both towers' resident weights and
  mmapped shards after each `answer`/`answer_batch` call, so the next request of a modality
  reopens/repacks only that tower. Useful when vision (~1.07 GiB of BOs) and audio (~1.2 GiB)
  cannot stay resident next to the thinker; off by default because packing costs seconds.
  Verified with two image batches in one process: default opens the vision tower once and
  ends at 1,017 MiB anon; with the knob it opens twice, logs two
  `clef: released tower weights (vision=true, audio=false …)` lines and ends at 770 MiB.
  `ClefModel::media_supported()` (the union of vision/audio support) now guards the server's
  media refusal, so an audio-only checkpoint no longer refuses audio.

### Gates (dev host, release build, 8 threads, AutoRound shards in the HF cache)

| gate | result |
|---|---|
| `ROCKET_CLEF_EMU=1` mixed batch (`checkout-errors` + `media-image-small` + `media-audio-5s` + `media-video-silent` + `media-video-audio-small`), one pass | answers **byte-identical** to the five single runs; probabilities bit-exact; 6,048 vs 28,071 expert reads; 176 s vs 197-211 s over two runs |
| BF16 CPU path, same mixed batch | hidden-state difference < 1e-4 relative-to-peak (pinned by `batch_tests::the_cpu_f32_path_batches_to_within_float_rounding`); the head amplifies it to max \|dp\| 1.88e-3, so the gate tolerance is 5e-3 and rounded confidences may differ on a near-tie. 52.3 s vs 147.8 s |
| failure isolation (one `data:image/png;base64,AAAA` among valid records) | bad record fails alone (422 over HTTP); valid records' probabilities unchanged |
| `serve --batch-window-ms 3000 --batch-max 8`, 5 concurrent mixed requests | all 200 in 176 s (compute 173.0 s, 2,256 rows, peak anon 2,050 MiB); bodies **byte-identical** to the same five requests run sequentially (204 s) |
| `decide --requests` with the 5 mixed cases | one pass, 6,048 expert reads, 173.6 s, all five cases answered |
| `cargo test -p rocket-inference --no-default-features` | 324 pass, 24 ignored |
| fmt, host clippy, aarch64 `npu` release build + scoped clippy | clean |

The two new ignored tests are `clef_mixed_media_batch_equals_singles_on_the_emulated_engine`
(and its BF16 counterpart `clef_mixed_media_batch_within_the_cpu_rounding_envelope`); both
resolve the checkpoints through `clef::testutil` and `data/` fixtures relative to
`CARGO_MANIFEST_DIR`. Note the BF16 CPU `gemm` path is **not** bit-identical under batching —
the expert bucket's row count changes the f32 summation order; use `ROCKET_CLEF_EMU=1` (or the
NPU) when byte-identical batch answers matter.

### Board commands for a mixed batch (8f, not yet run)

```sh
# aarch64 npu release build, copy as /root/rocket-inference/rocket-inference-p8f, plus data/
# and tools/clef_fixtures_media.json. Stop home-llm-gateway-embed-1 / -decision-1 first.
cd /root/rocket-inference
python3 -c "import json;t=json.load(open('tools/clef_fixtures.json'));\
m=json.load(open('tools/clef_fixtures_media.json'));\
ids=['checkout-errors','media-image-small','media-audio-5s','media-video-silent','media-video-audio-small'];\
json.dump([next(x for x in (t+m) if x['id']==i) for i in ids],open('/tmp/mixed.json','w'))"
taskset -c 4-7 ./rocket-inference-p8f decide \
    --model-dir /mnt/nvme/models/clef-omni-int8-autoround --device npu \
    --requests /tmp/mixed.json --out /tmp/clef-mixed.json --max-state-tokens 8192
# Expect one `clef batch batch=5 …` line, `peak_anon_mib` ~2 GiB + the tower BOs
# (vision ~1.07 + audio ~1.2 GiB), and answers matching the EMU numbers above.
# For serve: ROCKET_CLEF_TOWER_RELEASE=1 as needed to drop both towers between requests;
# ROCKET_MEM_LOG=1 for the BO split, ROCKET_CLEF_TOWER_CHECK=1 for vision-vs-f32 cosines.
```

## Prefix K/V cache (phase 9, 2026-11-22)

A disk-backed prefix cache removes the repeated cost of the shared prompt in a wave of
similar `/v1/systemone` records. The store is now shared and family-agnostic
(`src/util/kv_cache.rs`, format `f2`, section-based payloads); `src/clef/cache.rs` is a thin
Clef adapter. The P0-P4 history below used the Clef-only `f1` store; the namespace/format
changed with the shared store and old `clef/f1` directories are ignored. P0 built the store
(`src/clef/cache.rs`, format `f1`),
P1 wired the f32 CPU path, P2 the int8 engine path (host emulation and the board NPU),
P3 wires the generic CLI flags, the install-on-load, the batching, telemetry and docs,
and P4 measured the cache on the board (below). P0-P4 are committed as five phase
commits; the board wave below was measured with the P3 binary at HEAD `0320129` and the
P4 telemetry fix only changes a declined capture's reported rows/bytes.

### Design and storage

- A **block** is 128 tokens. Its file holds, in f32, every one of the 48 layers' K and V
  (`[128, kv_heads*head_dim]` each) plus the block's last-layer hidden rows (`[128,
  hidden]`), behind a 128-byte CRC-protected header. At the shipped geometry (4 KV heads,
  head_dim 128, hidden 2048) that is **25 MiB per block**, 128-byte header included.
- Blocks are addressed by `h_i = SHA-256(h_{i-1} || ids[128i .. 128i+128])` with a
  model+variant seed, so `match_len` is a chain walk of `stat()` calls. **No prompt text or
  token ids are stored**, only the hashes; the chain file registers the block hashes for
  eviction/GC. Every payload and header is CRC32-checked on read; `.part` files are atomic
  via rename, and a failed pass drops its incomplete capture.
- Namespace (current, format `f2`): `<dir>/kv/f2/<fingerprint>/<variant>/{blocks/<aa>/<bb>/<hash>.bin,
  chains, lock}` (the P0-P4 measurements below used `<dir>/clef/f1/...`). `flock(LOCK_EX|LOCK_NB)`
  means **one process per dir**; a second opener is *disabled*, not an error. LRU eviction
  (chain-root mtime) keeps unique blocks under the byte budget; orphan and `.part` files are
  GC'd on open.
- **Fingerprint** = SHA-256 of `config.json`, plus `manifest.json` for a pack, or the
  `model.safetensors.index.json` bytes and the sorted `*.safetensors` file names and sizes
  (no 66 GiB hashing). **Variant** = engine kind (`Cpu`/`Emu`/`Npu`), attention device,
  worker threads, `layers/kv_heads/head_dim/hidden` and the engine label (which carries the
  int8 group/placement), so incompatible numerics never share blocks. The cache sanitizes
  both for path components but seeds on the raw strings.
- **Cold** pass: run all rows, capture the shared prefix of every text member (bounded by
  each record's `state_end`, i.e. the state/question boundary), commit all layers + final
  hidden at once. **Warm** pass: read the prefix K/V per layer and the final hidden rows,
  run only the suffix rows, then re-normalize the assembled sequence (the final RMSNorm is
  per row). A validation failure invalidates the chain and re-runs uncached.

### Flags and observability

`--kv-cache-dir <dir>` (env `ROCKET_KV_CACHE_DIR`) enables it; `--kv-cache-mb <MiB>` (env
`ROCKET_KV_CACHE_MB`) caps it (default 4096, `0` = unlimited; an env budget is ignored
without a dir, a flag budget without a dir is an error). The flags are accepted by every
command for a generic CLI but only `serve`/`decide` on Clef install a cache; the other
families print one warning and one-shot commands ignore them. `ROCKET_KV_CACHE_LOG=1`
prints one `clef kv cache pass` line with `cached_rows`/`computed_rows`/`captured_rows`/
seconds. The `clef batch` and `decision request` lines report `cache_hit_rows` and
`cache_read_mib`/`cache_write_mib` (bytes = rows × `(layers*2*kv_heads*head_dim + hidden) *
4`); the `inference`/`clef` spans carry the same fields. `decide` prints the per-batch
row sums on its `batch i/n` line.

### Planner and batching

`plan_next` plans from the *remaining* records after every pass: a warm chunk takes a
text seed with a whole-block hit and adds following records while they share at least that
prefix and have their own hit (the shared prefix can only shrink, floored to one block); a
cold chunk takes a seed without a hit and captures the members' common state prefix. P3
adds one refinement: the cold branch stops before a following text record that already
has a hit, so it starts a warm chunk instead of recomputing that prefix. Media records
never hit or capture and disable capture for their chunk.

The server batcher no longer counts raw rows: `BatchLimits.max_cost` is `usize::MAX`
(`0` now also means unlimited in the generic batcher), so the window and `--batch-max`
records decide who shares a batch. The model's cache-aware chunker enforces
`--batch-max-tokens` on the rows a pass actually **computes** (the suffix on a hit, all
rows on a cold pass). `decide --requests` likewise groups consecutive records into
`--batch-max` groups and lets the model chunk them; the order and per-case error entries
are unchanged.

### Gates (dev host, synthetic mini model)

`cargo test -p rocket-inference --no-default-features clef::cache` (11 store tests: chain
hashing, exact reader/capture round trips, shared-block prefixes, CRC corruption, geometry
and namespace isolation, LRU eviction, exclusivity, summary), plus in `clef::batch_tests`:
a cold capture makes the next pass free and survives a reopen, a cold chunk warms the next
chunk of the same batch (`captured_rows = 256`, `cached_rows = 256`, `computed_rows = 144`
on both the f32 CPU and emulated int8 paths), a stale following record starts a warm chunk,
corrupt blocks invalidate, and media never hits or captures. `cli.rs` pins the flag
semantics; `batcher.rs` pins that `max_cost = 0` batches unlimited records.

### Host smoke (2026-11-22, AutoRound shards, `ROCKET_CLEF_EMU=1`)

`serve --model-dir <autoround snapshot> --device cpu --kv-cache-dir /tmp/opencode/clef-kv
--kv-cache-mb 4096 --batch-window-ms 5000 --batch-max 8 --max-tokens 4096 --port 8399`,
five concurrent `/v1/systemone` requests with the same 345-word string `state` (533-535
tokens each, different `noul` questions), then the same five again:

| wave | `clef kv cache pass` | `clef batch` | wall per request |
|---|---|---|---|
| 1 (cold) | `cached_rows=0 computed_rows=2670 captured_rows=384 seconds=204.7` | `passes=1 experts_read=5498 cache_hit_rows=0 cache_write_mib=75.0` | 210.5 s |
| 2 (warm) | `cached_rows=384 computed_rows=750 captured_rows=0 seconds=60.0` | `passes=1 experts_read=5063 cache_hit_rows=384 cache_read_mib=75.0` | 65.8 s |

All five answers are **byte-identical** between waves (noul probabilities 0.1545 / 0.4578 /
0.4771 / 0.1871 / 0.0132). The disk namespace holds 76 MiB (three 25 MiB blocks, shared
by the five chains). `/health` answered in 0.3 ms during the batches. The 3.2x wall win
is the suffix-only pass (750 computed rows instead of 2670); the per-request wait includes
the 5 s batch window. The board wave below used the same five request bodies.

### Board results (P4, 2026-11-22, rock-5b-plus)

Aarch64 `npu` release build at HEAD `0320129e144c032fddbe4d99a88ce471cc46e08e`
(sha256 `aeaa5797e47a0b93860a44f89e8c444a1d010556c592947f7a0f4c4002f30d5d`), copied to
`/root/rocket-inference-kv/rocket-inference-kv`. Model = the pack at
`/mnt/nvme/models/clef-pack-g128` (O_DIRECT), cache at `/mnt/nvme/clef-kv` on the same NVMe
(250 GiB free of 954 GiB). `taskset -c 4-7`, patched `rocket` module loaded (600 MHz per
the board notes; the clock is not exposed via sysfs on this boot), `home-llm-gateway-embed-1` and
`-decision-1` stopped for the runs and restored healthy afterwards (embed `/health` 200).
Board load 13.3 at the start (only 2.5 GiB available before the containers were stopped,
5.9 GiB after; other services — deposit, stash, deepseek — kept running), so +-10-20 %
wall noise applies. Server:
`serve --pack-dir … --device npu --kv-cache-dir /mnt/nvme/clef-kv --kv-cache-mb 4096
--batch-window-ms 5000 --batch-max 8 --max-tokens 4096 --port 8399` with
`ROCKET_KV_CACHE_LOG=1 ROCKET_PHASE_LOG=1`. Install line: `budget=4096 MiB chains=0
used=0.0 MiB`; model load 5.5 s / 496 MiB anon, 927 MiB of BOs for the resident attention
projections. Fixture = the five 533-535-token records of the host smoke (same string
`state`, five different `noul` questions).

| wave | `clef kv cache pass` | `clef batch` | wall per request | `rss_mib` |
|---|---|---|---|---|
| 1 (cold) | `cached_rows=0 computed_rows=2670 captured_rows=384 seconds=269.576` | `batch=5 passes=1 experts_read=5498 peak_anon_mib=888.6 cache_hit_rows=0 cache_write_mib=75.0 compute_s=275.524` | 280.69 s | 582.0 |
| 2 (warm) | `cached_rows=384 computed_rows=750 captured_rows=0 seconds=102.54` | `batch=5 passes=1 experts_read=5063 peak_anon_mib=910.3 cache_hit_rows=384 cache_read_mib=75.0 cache_write_mib=0.0 compute_s=108.755` | 113.82 s | 756.3 |

- **2.47x** wall speedup (280.69 -> 113.82 s), 2.53x on batch compute; the cache pass
  itself went 269.6 -> 102.5 s. `RssAnon` 529 MiB after load, 774 MiB after the warm
  wave; `peak_anon` 889 / 910 MiB. All five answers are **byte-identical** between waves
  and equal to the host smoke (noul 0.1545 / 0.4578 / 0.4771 / 0.1871 / 0.0132). The
  disk namespace holds **76 MiB** (three 26,214,528-byte blocks, one 341-byte chain).
- Phase lines (`ROCKET_PHASE_LOG=1`): cold `tokens=2670 experts=5498 | moe=173.15s
  qkv=37.57s oproj=27.94s attn=24.92s | read_io=42.23 thread-s npu=424.97 thread-s`;
  warm `tokens=750 experts=5063 | moe=68.96s qkv=10.06s oproj=8.37s attn=12.71s |
  read_io=37.40 thread-s npu=150.93 thread-s`. Expert reads drop 5498 -> 5063 (the
  cached prefix rows need no expert stream); `read_wait` stays < 0.5 thread-s.
- **Restart**: after killing the PID and restarting with the same flags, the install line
  reads `chains=1 used=75.0 MiB`; a third identical wave hits 384 rows
  (`computed_rows=750 seconds=103.122`, `compute_s=109.29`), 114.35 s per request, and
  all five answers are byte-identical to wave 2.
- **Corrupted block**: with the server stopped, one payload byte (offset 200, header
  128 bytes left intact) was flipped in a `.bin`; the install line still reports
  `chains=1 used=75.0 MiB` (CRCs are checked on read, not at open). On the next wave the
  first request logs `WARN clef K/V cache block failed validation; chain invalidated:
  cached block 0 payload CRC mismatch (c4f1812b != c72b4cfb)`, re-runs its 535 rows,
  and the remaining four recompute 2135 rows and capture a fresh 384-row prefix (2
  passes, `experts_read=10934`, `compute_s=311.273`, 316.35 s per request — slower than a
  clean cold wave because one record ran alone before the invalidation). Answers are
  byte-identical to the cold wave and the server stays up; the cache is re-captured to
  3 blocks / 1 chain / 76 MiB.
- **Budget refusal**: fresh dir with `--kv-cache-mb 60` (< 75 MiB for a chain), one
  request: 84.1 s, correct answer (byte-identical to the cold run), and with
  `RUST_LOG=rocket_inference::clef=debug` the line `DEBUG clef K/V cache declined a
  capture (budget too small)` appears. The dir holds only the 0-byte `lock` file — no
  blocks or chains. Note the generic-log-prefix directive `RUST_LOG=info,clef=debug`
  does not match the `rocket_inference::clef::model` target.
  **Measurement note:** the row above was taken with the pre-fix binary, whose pass line
  reported the planned `captured_rows=384` and whose `clef batch`/`decision request`
  lines reported `cache_write_mib=75.0` even though nothing was committed. After the fix
  `ChunkPlan.captured_rows` counts **committed** rows only (zeroed when the commit is
  declined by the budget or fails), so a declined capture reports `captured_rows=0` and
  `cache_write_mib=0.0`; the mini test
  `a_declined_capture_reports_zero_committed_rows` pins it. The cold/warm and corruption
  rows above are unchanged — those captures committed.
- **Eviction**: fresh dir with `--kv-cache-mb 100`, `--batch-window-ms 0`, one request
  each for state A (533 tokens), a different state B (540 tokens), then A again: walls
  80.59 / 82.53 / 80.98 s, every pass `cached_rows=0 … captured_rows=384` (A's second
  pass is cold), and the cache ends with 1 chain / 3 blocks / 76 MiB — the older chain
  was evicted. A's answers are byte-identical across the two passes (0.1545); B reads
  0.0013. Eviction is silent in the log; it is verified by the hit rows and chain count.
- Board artifacts left in place: `/root/rocket-inference-kv/` (binary, HEAD file, the
  five request bodies, `kv_waves.py`, six server logs and all wave outputs) and the
  working cache dir `/mnt/nvme/clef-kv`. The 60 MiB / 100 MiB scratch cache dirs were
  removed; the test server is stopped and port 8399 is free.

### Limits

Prefix-only (a late change after the shared prefix cannot be reused), f32 blocks only
(quantizing them is a TODO), media uncached, one process per cache dir, and a cache hit
only reproduces the prefix rows bit-for-bit — the recomputed suffix keeps the placement's
own float band. To get a hit: **put the shared text first** and prefer a **string `state`**:
if `state` is an object, its keys are sorted before rendering, which moves shared words
apart.

## Not done

`media_kwargs`, attention scores/AV on the NPU of the thinker, a CPU `sdot` expert path, an
NPU `Conv2d` for `conv2d1`. Towers can now be dropped between requests with
`ROCKET_CLEF_TOWER_RELEASE=1`, but there is no idle timeout/automatic unload. The board run of
the towers and of the mixed batch is done below (2026-11-16).

## Board results, phase 6 (2026-11-14, rock-5b-plus)

`decide --pack-dir /mnt/nvme/models/clef-pack-g128 --device npu`, `taskset -c 4-7`, 600 MHz
module, `home-llm-gateway-embed-1`/`-decision-1` stopped for the runs and restored, board
load ~10 from the other services (+-20 %). Pack on the btrfs NVMe (30 GB, O_DIRECT works).
Model load 2-4 s, 496 MiB anon, 927 MiB of BOs for the resident attention projections.

| record | tokens | total | moe wall | qkv+oproj | attn (CPU) | peak anon |
|---|---|---|---|---|---|---|
| tiny (1 noul question) | 142 | 38.7 s | 29.7 s | 4.8 s | 0.5 s | 618 MiB |
| checkout-errors | 295 | 51.6 s | 38.2 s | 8.7 s | 1.4 s | 690 MiB |
| long-incident | 800 | 103.2 s | 66.7 s | 21.8 s | 7.2 s | 887 MiB |

- Floor ~30 s per pass at any short prompt (all 128 experts hit and streamed: 5-6k expert
  loads per request); roughly +0.1 s per extra token after that. Expert reads are fully hidden
  (`read_wait` 1-10 thread-s); `npu` thread-s dominate, `rewrite` is 35-38 thread-s.
- Answers vs the f32 BF16 oracle: checkout-errors technical 0.8171 (oracle 0.8327), urgency
  0.9272 (0.9341), outage 0.9547 (0.9552); long-incident owner payments 0.8444 (0.8202),
  severity 2.2406 (2.2751), double_charge 0.969 (0.9674), owners_assigned 0.0163 (0.0169).
  Top-1 equal everywhere; |dp| <= 0.025, in line with the host emulation.
- Not yet measured on the board: >= 2k tokens, `ROCKET_CLEF_ATTN_DEVICE=cpu`, `serve`, batching.

## Board test, phase 7 (not run yet)

```sh
# binary: aarch64 npu release build, scp to /root/rocket-inference/rocket-inference-p7
cd /root/rocket-inference
# stop home-llm-gateway-embed-1 / -decision-1 as for phase 6; run on cores 4-7
ROCKET_PHASE_LOG=1 taskset -c 4-7 ./rocket-inference-p7 serve --pack-dir /root/models/clef-pack-g128 \
  --device npu --port 8399 --max-tokens 4096 --batch-window-ms 5000 --batch-max 8 &
# four concurrent requests (tools/clef_fixtures.json cases with "model": "clef-omni"):
for f in checkout-errors invoice noul-only choice-routing; do
  curl -s localhost:8399/v1/systemone -H 'Content-Type: application/json' -d @$f.json > b_$f.out & done; wait
```

Expect: one `clef batch batch=4 ... passes=1 experts_read~5.5k` line and four
`decision request ... batch=4` lines; `ROCKET_PHASE_LOG` one `clef phases` line for the
batch; total wall about 30 s + 0.1 s x rows. Then send the same four with
`--batch-window-ms 0` one at a time and compare the `*.out` files with `cmp`: they must be
byte-identical (if not, the NPU int8 matmul is not row-independent across M classes: report
the differing probabilities; the emulation says they should match). Watch `peak_anon`
(<= ~1 GiB) and the `experts_read` counter against 4 x ~5.2k for the singles.

## Board results, phase 7 batching (2026-11-14, rock-5b-plus)

`serve --pack-dir /mnt/nvme/models/clef-pack-g128 --device npu --max-tokens 4096`, `taskset -c 4-7`,
same board conditions as phase 6 (services stopped for the run, load ~10). Four fixture
requests (295 + 256 + 174 + 192 tokens):

| mode | wall | expert loads | peak anon |
|---|---|---|---|
| 4 concurrent, `--batch-window-ms 5000 --batch-max 8` (one batch, 917 rows) | **107 s** (5 s of it is the window; compute 101.6 s) | 5,590 | 935 MiB |
| 4 sequential, `--batch-window-ms 0` | 179 s (51.4 + 44.5 + 41.8 + 40.8 s) | 20,497 | 630-705 MiB |

- **The 4 answers are byte-identical** between the batched and the single runs on the NPU, so
  the int8 `matmul_gw` is row-independent across M classes and chunks (what was only proven on
  the emulation before).
- Batching saves the 30 s streaming floor per extra record: 1.67x here; the gain grows with
  the batch (batch of 8 short records ~ 30 s + 0.1 s/row).
- The batch compute (101.6 s for 917 rows) is above the 30 s + 0.1 s/row estimate: at ~900 rows
  the per-row work (expert matmuls at M_e~56, qkv/o 23 s, attention) dominates. Budget
  ~35-40 s + ~0.08 s/row.

## Deployment (text-only, current)

Prerequisites on the board: the pack at `/mnt/nvme/models/clef-pack-g128` (30 GB, copy with
`rsync -a` from the dev host or rebuild with `rocket-inference clef-pack --src <autoround dir>
--out <dir>`), a `rocket` kernel module at 600 MHz (as for the other families), and an image
or binary built with `--features npu` (CI `ghcr.io/royalcat/rocket-inference:latest` after
merging this branch).

```sh
rocket-inference serve --pack-dir /models/clef-pack-g128 --device npu \
    --max-tokens 4096 --batch-window-ms 5000 --batch-max 8 --batch-max-tokens 4096 \
    --kv-cache-dir /mnt/nvme/clef-kv --kv-cache-mb 4096 \
    --port 8385 --model-name clef-omni
```

- `--max-tokens` is the per-record cap (CPU attention is O(S^2) and per-expert outputs are
  `rows*8*2048*4` bytes; 4096 keeps a batch under ~1.2 GiB anon + ~1 GiB of BOs).
- `--kv-cache-dir` turns on the prefix K/V cache (25 MiB per 128-token block, 4096 MiB
  budget here); `--batch-max-tokens 4096` caps the rows a pass computes, so a warm pass
  over cached prefixes is cheap. See "Prefix K/V cache (phase 9)" above.
- Request timeouts on the client side must exceed the batch window plus the batch compute
  (minutes). `/health` and `/v1/models` answer during a batch.
- Container: mount the pack read-only (O_DIRECT works on btrfs/ext4 bind mounts; set
  `CLEF_PACK_NO_DIRECT=1` if the filesystem refuses it), pin CPUs 4-7, expose `/dev/accel`,
  `mem_limit` 3g is enough (NPU buffers are not charged to the cgroup, ~1 GiB more on top).
- Image inputs work since phase 8c (needs the BF16 checkpoint or the AutoRound shards, a `clef-pack` has no
  tower: HTTP 422 for images; +~1.07 GiB of NPU BOs on top of the thinker once the first image request has
  packed the tower). `audio` and soundtrack-bearing videos are still a 422; silent videos work (phase 8d, "Video requests").
- The measured per-request times and the knobs are in the phase 6/7 sections above.

## Step 0: serving straight from the AutoRound shards (no repack)

> **STATUS 2026-11-14: code complete, dev-host verified, board-verified (see "Board results,
> step 0" below).** The `clef-pack` tool, `--pack-dir` and
> `PackDir` stay as an explicit opt-in; they are no longer on the default path.

```sh
rocket-inference serve -hf moeshawky/clef-omni-int8-autoround --device npu ...   # downloads
rocket-inference serve --model-dir /models/clef-omni-int8-autoround --device npu ...
rocket-inference decide --model-dir <that dir> --requests ... [--device cpu]
```

`-hf <owner>/<name>` **without** `:quant` is a safetensors snapshot download
(`util/hub.rs::resolve_snapshot`): `config.json`, `tokenizer.json`, `tokenizer_config.json`,
`joint_head.safetensors`, `joint_head_config.json`, `model.safetensors.index.json` and every
shard that holds a `thinker.*` tensor (shards 1-7 = ~37 GiB for this repo: shard 7 holds
`embed_tokens`/`lm_head` and the visual/audio towers; only shard 8, talker/code2wav, is skipped); a shard already on disk whose size matches its own header is not
fetched again. The repo (checked against the HF API 2026-11-14) ships `joint_head.safetensors`
and `joint_head_config.json`, so nothing else is needed. The dir is `$HF_HOME/models/
moeshawky--clef-omni-int8-autoround` (or `$HF_HUB_CACHE`, else `/tmp/rocket-hf`).

Detection: the config/joint-head rule above gives `Family::Clef`; the pipeline then picks the
weights by what is in the directory: `manifest.json` = pack, else a shard index that has
`...experts.0.gate_proj.qweight` = AutoRound shards (CPU f32 or emulated/NPU int8 engine),
else the BF16 checkpoint (CPU only). `--device npu`/`auto`(NPU build) accept the AutoRound dir.

### Tensor layout in the shards (measured, `model.safetensors.index.json` + shard headers)

8 shards of ~5.37 GB (index `total_size` 41,323,349,090; 65,258 tensors: I32 37,248 qweight/
qzeros, F16 18,624 scales, BF16 9,386). Layers 0-7 are in shard 1, 8-15 in 2, ... 42-47 in 6;
shards 7-8 are talker/code2wav only. Layer 0 expert 0 of shard 1 (offsets are absolute file
offsets, data starts at 1,264,488):

| tensor (`thinker.model.layers.0.mlp.experts.0.`) | dtype, shape | file range |
|---|---|---|
| `down_proj.qweight` / `.qzeros` | I32 `[192,2048]` / `[6,512]` | 1,264,488-2,837,352 / -2,849,640 |
| `gate_proj.qweight` / `.qzeros` | I32 `[512,768]` / `[16,192]` | 2,849,640-4,422,504 / -4,434,792 |
| `up_proj.qweight` / `.qzeros` | I32 `[512,768]` / `[16,192]` | 4,434,792-6,007,656 / -6,019,944 |
| expert 1 `down_proj.qweight` | | starts at **6,019,944** (the next expert follows directly) |
| `down_proj.scales`, `gate_proj.scales`, `up_proj.scales` | F16 `[6,2048]`, `[16,768]`, `[16,768]` | 5,287,779,688-5,287,853,416 (3 x 24,576 B) |
| expert 1 scales | | start at 5,287,853,416 |

So tensors are written in alphabetical order inside two regions: all `qweight`/`qzeros` of
the shard's experts (expert-major, down|gate|up, 4,755,456 B per expert) and then, at the end
of the shard, all `scales` (73,728 B per expert, same order). **An expert is two contiguous
runs: 2 aligned reads** (4.76 MB + 74 KB, each rounded out to 4 KiB, ~4.84 MB total vs
4.79 MB in a pack record). The extents are computed from the headers (`plan_extents`, runs
closer than 64 KiB merge), so another layout would only cost more reads. Attention
`qweight`/`qzeros`/`scales` sit in the same two regions; BF16 norms/router/`embed_tokens`/
`lm_head` elsewhere. All `qzeros` words are `0x7f7f7f7f` (checked at every unpack).

### Implementation

`src/clef/autoround_store.rs`: `ShardStore` (`ExpertReader` + `ClefStore`) opens the thinker
shards (mmap for the headers/resident tensors, one `DiskFile` per shard for aligned `O_DIRECT`
reads; `CLEF_PACK_NO_DIRECT=1` falls back to buffered + `fadvise(DONTNEED)` as for packs).
`read_expert` reads the extents into thread-local aligned scratch, then converts in RAM on the
reader thread with the packer's own `autoround::unpack` into the *pack record layout* (codes
`q ^ 0x80` as `[N,K]` i8, scales `[N,K/128]` f16, gate|up fused), so the engine, batching and
workers are untouched and a record is **bit-identical** to the pack's (test
`real_shards_equal_the_real_pack_bit_for_bit`, 10 experts across layers/shards vs
`/home/royalcat/models/clef-pack-g128`, skipped when absent; the synthetic-checkpoint tests
compare every expert and the whole backbone). `autoround::unpack` now writes 16-byte runs
(4 k-blocks per row): 5.5 -> 3.5 ms of single-core conversion per expert on the dev host
(2.1 ms wall with all cores). `engine::ClefStore` is the new seam: `PackDir` and `ShardStore`
implement it; the Emu/CPU/NPU dense paths take `Arc<dyn ClefStore>`. Resident weights are
used as stored: embeddings/norms/router/`lm_head` BF16 mapped and widened per use; the int8
attention is unpacked from `qweight` (`resident_linear`: per call on the emulated path, once
at load into the NPU weights). `AutoRoundWeights` is the backbone's `WeightSource` for the
f32 CPU path (experts widened from the same records).

Failure policy: `open` validates the index, every shard's presence and exact length (against
its own header), and the dtype/shape of all 55k+ tensors the text path reads, naming the
problem (exit code 1, e.g. `shard ... missing` / `inconsistent data offsets`); a read failure
at run time (`ExpertReader::read`, packs included) prints `clef: FATAL: reading layer L expert
E failed: ...` and `exit(1)` for the supervisor, no 503 mapping.

### Dev-host results (2026-11-14, page cache warm)

`ROCKET_CLEF_EMU=1 decide` on fixture `checkout-errors` (295 tokens, 5219 expert reads, 8
threads): shard dir 28.4 s (user 4m41s before the unpack tiling), pack dir 25.4 s (user
2m32s); the `cases` of both outputs are **identical** (department technical 0.8171, urgency
1.8781, outage 0.9547). Only the top-level `model` label differs (dir name). Conversion is the
cost of not repacking: ~3.5 ms of CPU per expert (vs 0 for a pack), ~18 CPU-s per 295-token
pass on this host, more on the A76s; measure it on the board (reader `read_io`/`read_wait` in
`ROCKET_PHASE_LOG=1`).

### Board command (for the caller)

```sh
# dir: the dev checkout, shards copied as is (shards 1-6 + joint head + tokenizer + configs + index)
ROCKET_PHASE_LOG=1 taskset -c 4-7 ./rocket-inference decide \
    --model-dir /mnt/nvme/models/clef-omni-int8-autoround --device npu \
    --requests tools/clef_fixtures.json --out /tmp/clef-shards.json
# compare with the pack run: same `cases`; check `read_wait`/`read_io` and the 5219-expert pass wall
```

## Board results, step 0 (2026-11-14, rock-5b-plus)

`decide --device npu`, `taskset -c 4-7`, 600 MHz module, `home-llm-gateway-embed-1`/`-decision-1`
stopped for the runs and restored healthy. Shards (shards 1-7, 37 GiB, rsynced to
`/mnt/nvme/models/clef-omni-int8-autoround`) vs the pack (`--pack-dir
/mnt/nvme/models/clef-pack-g128`), same window; board disk speed drifts (the pack's own
`read_io` went 39 -> 58 -> 72 thread-s on checkout-errors during one hour), so only
interleaved pairs are comparable. **`cases` are byte-identical to the pack run for both
records, in every shard variant.** Shard 7 must be present (a rsync of shards 1-6 fails at
open with ENOENT; the hub downloader already fetches 1-7).

| record (tokens) | pack moe wall | shards, reader converts (v0) | converter stage (final) | peak anon pack / shards |
|---|---|---|---|---|
| checkout-errors (295) | 41.9 / 61.3 / 72.4 s (drift) | 73.8, 77.4 s | **50.0, 51.6 s** (pack 43.4 s same window) | 686-691 / 819 MiB |
| long-incident (800) | 73.6, 73.5, 72.8 s | 91.4, 93.0 s | **77.8, 88.5 s** | 896-899 / 1020 MiB |

Phase line (long-incident): pack `read_io=39.5` thread-s (7.1 ms per 4.8 MB expert, 675 MB/s
O_DIRECT), `read_wait` 1-2; shards v0 `read_io=96-98` (reader thread = read 58 + unpack ~40 serial
on the A76; `read_wait` 46-56, the reader is the bottleneck: 1.25x the pack wall). Even raw I/O
of the shard layout is slower than the pack (58 vs 39 thread-s: two reads per expert, 465 vs
675 MB/s). Tried: (a) 3-way parallel unpack inside the reader: 91 s, no gain (the cores are
shared with the consumers); (b) unpack on the consumer threads (`glue` 55 thread-s): 96.8 s,
worse (consumers are the critical path); (c) **kept**: reader thread = I/O only, then
`ROCKET_CLEF_CONVERTERS` (default 2, max 4) converter threads unpack in parallel and deliver in stream
order (`ExpertReader::{needs_finish, finish}`, `ShardStore::{read_raw, convert}`, expert buffers
are `stride + raw extents`), `read_wait` 1-6 thread-s. Result +7-19 % wall vs the pack,
+130 MiB anon (buffers). The remaining cost is CPU: the unpack is ~10-14 ms per expert on
the A76s (~55-80 CPU-s per pass) on cores shared with the NPU consumers. Verdict: shard
streaming is usable and gives the same answers; **the pack is still the faster production
path (~10 %)**, and the lever left is a NEON `autoround::unpack` (the GPTQ word -> `[N,K]` i8
transpose) or a one-time repack. Dev-host: fmt/clippy clean, `cargo test -p rocket-inference
--no-default-features` 260+ pass (incl. `real_shards_equal_the_real_pack_bit_for_bit`).
Board artifacts (scratch, can be deleted): `/root/rocket-clef-s0/` (binaries v0-v3, run logs,
outputs); the shard dir at `/mnt/nvme/models/clef-omni-int8-autoround` is the working copy.

**Model storage (2026-11-15).** Both checkpoints live only in the shared HF cache
(`HF_HOME=/mnt/BtrTrashCan/huggingface`): `Cloudflare/clef-omni` (shards 1-13 + config/tokenizer/
joint head; shards 14-15 are talker/code2wav only and skipped) and
`moeshawky/clef-omni-int8-autoround` (shards 1-7; shard 8 + `vllm_patch.py` skipped). Tests resolve
them via `clef::testutil::{model_dir, autoround_dir}` (`CLEF_MODEL_DIR` / `CLEF_AUTOROUND_DIR`, else the
newest cache snapshot). Oracle venv rebuilt at `/mnt/BtrTrashCan/venvs/clef` (`$CLEF_VENV`). 8c gates re-run
on the real BF16 checkpoint: f32 tower cosine 1.000000000 (rel-to-peak <= 1.6e-4), image answers max|dp|
1.9e-3 (small) / 1.6e-4 (cat), top-1 equal. Known: the 8b tight backbone gate
(`media_backbone_matches_the_oracle_on_the_bf16_cpu_path`) fails on `media-image-cat` (layer cosine 0.99981,
280 router set mismatches) and `media-video-audio-small` (0.999985, 25), answers still within 1.2e-4.

## Board results, media (2026-11-16, rock-5b-plus)

Aarch64 `npu` release build (`/root/rocket-clef-media/rocket-inference`, sha256
`2a324469c0…`), model `/mnt/nvme/models/clef-omni-int8-autoround` (shards 1-7; the index
places 61 visual tensors in shard 6 and 290 in shard 7, plus the audio-tower tensors in shard
6 — all present). `taskset -c 4-7`, `ROCKET_PHASE_LOG=1 ROCKET_CLEF_TOWER_CHECK=1` on every
run, `ROCKET_MEM_LOG=1` where noted. `home-llm-gateway-embed-1`/`-decision-1` were stopped for
the runs and restored healthy afterwards; before the stop 6.1 GiB RAM / 305 GiB disk were
free (8.4 GiB RAM after). No crashes, no 422s, no code changes: the NPU tower paths work
first try. `peak anon` is the `clef phases` value; `end anon` is `decided … (N MiB anon)`.
Answers are compared to the oracle table in `clef-oracle.md` and the dev-host numbers above.

### 1. Image tower on the NPU, and its answers

One `decide` pass over `media-image-small` + `media-image-cat` (2 records, 1,299 tokens):
vision tower packed as **117 resident fp16 weights / 1,035 MiB of BOs in 5.2 s**, opened in
6.4 s; 6,038 expert reads, 295.7 s wall, peak anon 1,416 MiB (end 1,286).

| record | tower time | merged cos (rel) | DeepStack 0/1/2 cos | answer (oracle) |
|---|---|---|---|---|
| image-small, 280 patches -> 70 tokens | 2.2 s | 0.9999890 (6.86e-3) | 0.9999971 / 0.9999900 / 0.9999766 | colorful 0.9080 (0.9034), circle 0.9218 (0.9171) |
| image-cat, 2,520 patches -> 630 tokens | 26.2 s | 0.9999871 (9.86e-3) | 0.9999989 / 0.9999891 / 0.9999592 | cat 0.9539 (0.9521), indoors 0.0160 (0.0173), cuteness 2.26 (2.266) |

Every check clears the 0.9999 gate; the lowest value is DeepStack 2 on the cat image
(0.9999592), above the host fp16 emulation's 0.99996 floor.

### 2. Video, audio, audio-in-video

| record | tower pack / time | tower check (minimum cos) | answer (oracle; dev-host emu) | wall / peak anon |
|---|---|---|---|---|
| `media-video-silent` (8 frames, 2,240 patches -> 560 tokens) | vision 4.3 s / 15.5 s | merged 0.9999916, DeepStack 0.9999905 | motion 0.1785 (0.3818; 0.298), object 0.9865 (0.9849) | 199.6 s / 877 MiB |
| `media-audio-5s` (500 mel frames -> 65 tokens) | audio 197 weights / 1,254 MiB in 5.8 s / 1.1 s | features 0.9999995 (rel 8.62e-4) | speech 0.8549 (0.8596; ~0.89), speech 0.8843 (0.8991) | 91.2 s / 933 MiB |
| `media-video-audio-small` (4 frames -> 280 tokens + 204 mel frames -> 27 tokens) | vision 8.0 s + audio 1.1 s | merged 0.9999933, DeepStack 0.9999913, audio 0.9999989 | sound 0.1234 (0.1777), other 0.9472 (0.9463) | 150.6 s / 1,082 MiB |

Frames, grids and token counts are the documented ones (`192x144` source -> `448x320`,
grid `[4,20,28]`; `240x180` -> grid `[2,20,28]`). The `motion` answer is 0.12 below the
dev-host emulated-int8 run, the long-record int8 band documented in §8d (top-1 unchanged).

**ffmpeg 7.1.5 vs the dev host's n9.0.2**: the silent video's 8 decoded RGB frames (sha256
`c4926cce…`) and `speech5s.wav`'s 80,000 f32 samples (`4b50c7fc…`) are byte-identical on both
boards. The AAC track of `clef-video-audio-small.mp4` is *not*: the board decodes 32,693
samples where n9.0.2 decodes 32,000; over the common prefix 25,121/32,000 samples differ,
max |d| 8.5e-4, mean 6.5e-8. That shows up as 204 mel frames on the board vs 200 in the
oracle dump. The answer still agrees on top-1.

### 3. Memory with both towers resident, and `ROCKET_CLEF_TOWER_RELEASE=1`

One `media-mixed` record (947 tokens; image + silent video + audio) in three runs:

| env | BOs resident during the pass | peak anon | end anon | wall |
|---|---|---|---|---|
| default | attention 927 + vision 1,035 + audio 1,254 = **3,216 MiB** | 1,055 MiB | 1,306 MiB | 235.1 s |
| `ROCKET_CLEF_TOWER_RELEASE=1` | same during the pass | 888 MiB | **837 MiB** | 236.7 s |

`ROCKET_MEM_LOG=1` prints no `npu scratch` line in CLI mode (that line is a `serve` hook);
the BO totals are the three `clef: packed … MiB of BOs` lines. The release line is
`clef: released tower weights (vision=true, audio=true; the next request reopens them)`.
A fifth repeat showed the small answer differences between keep/release runs (consistent
0.0219/0.1271 vs 0.0231/0.1195 on `consistent`/`priority`) are run-to-run variance of this
long media record (expert reads 6,013 vs 6,016), **not** an effect of the knob: a default
run after the release runs reproduced the release values exactly. Top-1 is unchanged.

### 4. Mixed batch vs singles

Documented 5-record `decide` pass (`checkout-errors`, `media-image-small`, `media-audio-5s`,
`media-video-silent`, `media-video-audio-small`), `--max-state-tokens 8192`: 2,257 tokens,
one pass, 6,052 expert reads, 393.1 s, peak anon 772 MiB (end 1,098 MiB). Both towers were
opened once. Every answer is **identical to the five separate one-record runs** at the
printed precision, e.g. outage 0.9547, colorful 0.9080 / circle 0.9218, speech 0.8549,
motion 0.1785, sound 0.1234. (A 2-record image pass likewise reproduced image-small's single answer.)

### 5. Previously unmeasured gaps

| case | result |
|---|---|
| 2,405-token text request (a repeated `long-incident` state, `--max-state-tokens 8192`) | 273.5 s, 5,756 expert reads, `attn=54.17 s` (the dominant phase at this length), peak anon 1,044 MiB, answer `payment 0.9588` |
| 8 short records in one pass (156 tokens each, 1,248 rows) | 131.1 s, 5,071 expert reads (vs 8x a full pass), peak 1,092 MiB, all eight `moved 0.9841` |
| `ROCKET_CLEF_ATTN_DEVICE=cpu` on `checkout-errors` | engine line `attention projections f32 on the CPU (dequantized int8)`; 63.5 s vs 60.4 s baseline, peak 793 vs 833 MiB; `technical 0.8342` vs `0.8171`, urgency `1.8983` vs `1.8781`, outage `0.9505` vs `0.9547` (top-1 unchanged) |

**Verification**: `cargo fmt --all -- --check` clean; `cargo test -p rocket-inference
--no-default-features clef` = 132 passed, 24 ignored; the aarch64 `npu` release build
succeeds. Artifacts kept in `/root/rocket-clef-media/` (binary, fixtures, `data/`, `logs/`,
outputs); no large scratch to delete.

## Peak-memory round (2026-11-26)

Dev host, `RssAnon` sampled every 20 ms, release build, AutoRound checkpoint
(`moeshawky/clef-omni-int8-autoround`) with `ROCKET_CLEF_EMU=1` (the host
emulation of the NPU engine). Records: `long-incident` (800 tokens) and an
843-token record with `data/cat.jpeg`. "Answers" compares the output JSON with
the pre-change binary byte for byte.

| case | before | after | wall | answers |
|---|---|---|---|---|
| long-incident, 800 tok | 1,238-1,244 MiB | **796-797 MiB** | 67-68 -> 65.5-67 s | identical |
| cat.jpeg, 843 tok | 1,239 MiB | **843 MiB** | 72.4 / 72.6 s | identical |

**C1, the glibc mmap threshold.** A 48-layer pass allocates and frees several
Multi-MiB buffers per layer (`n`, `q`, `k`, `v`, `ctx`, `hid`, `n2`, the unpacked
linears, the expert buckets). glibc's *dynamic* mmap threshold rises after the
first big free (up to 32 MiB), so the next layers' buffers come from the heap and
the freed pages stay resident: the peak was ~450 MiB of retained free memory
above the live set (1,238 vs 785 MiB with `MALLOC_MMAP_THRESHOLD_=131072`, same
wall). `util::mem::pin_mmap_threshold()` pins the threshold to its built-in
128 KiB default at `ClefModel::load_kind` (an explicit env value wins) and the
process logs one line. A per-layer `malloc_trim` was measured first and recovered
only ~20 MiB: the freed blocks are fragmented between live allocations, so the
arena is never empty. Buffer reuse would be the other fix; the threshold pin is
the same effect with no code churn, and the wall is unchanged (the mmaps replace
page faults the heap suffered anyway).

**C2, bounded ordered combine.** `PackEngine::run_layer` collected every expert's
weighted `m x hidden` output (`s * top_k * hidden`: 52 MiB at 800 rows, 262 MiB at
the 4,096-row batch cap) and `combine` added them afterwards. `OrderedAcc` adds
each output into `y` as soon as its expert's turn comes, in ascending expert-id
order — the exact addition sequence `combine` used, so results are bit-identical —
and buffers out-of-order successors under a 32 MiB budget with a condvar. The
first version used a count budget (`workers + 2`), which let a straggler block its
peers for +11 s of `moe`; the byte budget removes the wait (moe 44.4 s before and
after; `combine` 0.10 -> 0.23 s). Expert outputs no longer live past their own
worker, and the per-worker `xe`/`out` buffers are reused across experts.

**C3/C4, media and copies.** `MediaFeatures::assemble` copies each tower row
straight into its destination (a per-row `Vec` allocated and copied twice per
patch, thousands of times for one image); `answer_encoded_inner` drops the
`Arc<RecordMedia>` (decoded/preprocessed pixels or mel) right after that record's
tower run; `embed_input_into` fills the batch buffer directly instead of building
a per-record `Vec` and extending; the final norm runs per record instead of over
a chunk-wide buffer that was then copied again.

Not done: the DeepStack rows (`[3 taps, image rows, hidden]`: ~100 MB for a
4,096-patch image at hidden 2048) live through the whole 48-layer pass although
they are consumed at layers 0-2. Freeing them needs the media features to be
mutable along `forward_batch_media` -> `run_batch` (today `RecordRef.media` is a
shared reference), so it is a separate, contained follow-up.

**Gates**: `cargo test -p rocket-inference --no-default-features` 378 passed;
the text and image answers byte-identical to the pre-change binary; the engine's
batch-vs-single tests (`clef::batch_tests`) cover the ordered accumulate.

### Follow-up (2026-11-27): `final_hidden` opt-out, process-wide pin

- **D, optional `final_hidden`.** `BackboneOut.final_hidden` (the last layer's
  pre-norm rows) exists for parity/debug callers; the head reads `final_normed`
  alone. `ForwardOpts::keep_final_hidden` (default `true`) lets the serving
  pipeline set `false`, and the batch paths then skip the per-record
  `x[..].to_vec()` copy (6.6 MiB at 800 rows, 33.5 MiB at the 4,096-row cap).
  The single-record path still moves `x` (free) and returns it when kept.
- **E, pin everywhere.** `util::mem::pin_mmap_threshold()` moved into `main()`,
  so every command gets the C1 behaviour (Clef keeps its own call, which also
  logs); an explicit `MALLOC_MMAP_THRESHOLD_` still wins. Measured elsewhere on
  the dev host at 2,587 tokens (f32, CPU): qwen3 −44 MiB, d3 one short case
  −47 MiB; both vectors byte-identical.

| case | before | after | answers |
|---|---|---|---|
| long-incident, 800 tok | 796-797 MiB | **749 MiB** | identical |
| cat.jpeg, 843 tok | 843 MiB | **796 MiB** | identical |

**C, media features are single-use (2026-11-27).** A record's `MediaFeatures`
held its splice rows (~20 MB for a 2,520-patch image) and the three DeepStack
taps (~62 MB) through all 48 layers, although the splice happens before layer 0
and tap `k` is consumed by layer `k`. The pass keeps `&MediaFeatures` (and the
chunk planner copies `RecordRef`s), so the two buffers moved behind
`Mutex<Vec<f32>>` / `Mutex<[Vec<f32>; DEEPSTACK_LAYERS]>`: `splice_once` frees
the rows right after the input embedding and `inject_deepstack_once(k)` frees a
tap right after it is added. `validate` accepts consumed buffers, `MediaFeatures`
has a deep manual `Clone` (tests give each arm its own copy), and
`ROCKET_CLEF_KEEP_MEDIA=1` restores the old keep-everything behaviour for A/Bs.
The measured win is smaller than the 82 MB/image arithmetic because the peak
sits in layers 0-2, where the current tap and its successors are still live; it
scales with the number of media records in the batch, which is the case this was
for (`ROCKET_CLEF_EMU=1`, AutoRound, cat.jpeg, answers byte-identical):

| batch | keep (`ROCKET_CLEF_KEEP_MEDIA=1`) | single-use | delta |
|---|---|---|---|
| 1 image record | 792 MiB | **772 MiB** | −20 MB |
| 4 image records | 1,086 MiB | **1,022 MiB** | −65 MB |

## Memory accounting (R3, 2026-11-30)

Goal: make a Clef process's memory **measurable in-process** — the resident split and the
device side — and publish a measured table. Before this round only `peak_anon_mib`
existed (one `/proc/self/status` sample per MoE layer), and the NPU side had no number at
all: the RK3588 kernel does not charge DRM buffer objects to `RssShmem` (it reads 0), so
nothing in `/proc` counts them.

**What changed.**

- `Phases` (the per-request counters) gains `peak_file_mib`, `peak_shmem_mib` and a
  constant `bo_mib`; `Phases::observe(Rss)` folds one full sample into the three resident
  peaks, and the per-layer sampler now takes **one** `rss()` per call instead of
  `rss_mib()`, so all three fields come from the same read. `peak_anon_mib` keeps its
  meaning (the anonymous high-water mark).
- **Accounting API**: `Dense::bo_bytes()`, `ExpertWorker::bo_bytes()` and
  `LayerEngine::bo_bytes()` (all defaulting to 0 — the host placements) with the sum in
  `clef::engine::bo_total`. `NpuDense` returns its packed attention weights (the `bytes`
  it already computed at build) + its context's live `scratch_bytes()`; `NpuWorker`
  returns its two resident weights (`I8Weight::bytes`) + its context's `scratch_bytes()`;
  `PackEngine` sums its dense backend and its workers.
- `PackEngine` records the build-time total once (`resident_bo_bytes`) and reports it as
  `Phases.bo_mib` — the **load-time** figure, which is also what the `clef model opened`
  line prints, so the two agree. It includes the pack scratch the `pack_weight_gw` calls
  leave behind; the first request's trim (`ROCKET_KEEP_MB`, 64 MiB) releases that, and
  `LayerEngine::bo_bytes()` then reads lower (see the table).
- **Whole-request peaks**: the engine's sampler runs once per MoE layer, which misses the
  head (it runs after the pass). New `LayerEngine::observe_memory()` (a no-op by default)
  lets `ClefModel::answer_encoded_inner` fold one more sample in after the head.
- **Lines**: `clef phases … | peak_anon=… MiB peak_file=… MiB peak_shmem=… MiB
  npu_bo=… MiB`; `clef model opened in …s (… anon, … file, … shmem; npu_bo … MiB)`; the
  `clef` span gains `peak_file_mib`/`peak_shmem_mib`/`npu_bo_mib`; the per-request
  `clef batch` and `decision request` lines carry them too (a field is omitted when 0, so
  a CPU placement keeps the old line shape). `ROCKET_MEM_LOG=1` adds the BO breakdown at
  load (`attention weights … + pack scratch …`, `expert slots … per worker`) and one
  post-trim line per request.
- `tools/clef_mem.py`: the **external** sampler (stdlib only) that cross-checks the
  in-process numbers — it runs the command as a child, samples `/proc/<pid>/status` every
  20 ms and `smaps_rollup` every 250 ms, and prints the peaks of `RssAnon`, `RssFile`,
  `RssShmem`, `VmRSS`, `Private_Clean`, `Private_Dirty`, `Shared_Clean`, `Shared_Dirty`.

**Measured table** (rock-5b-plus, cores 0-3 `taskset`, live services running, load ~3;
binary `/root/rocket-r3/rocket-inference`, pack `/mnt/nvme/models/clef-pack-g128`,
`--device auto` → `text=NPU(int8 g128 streamed experts) head=CPU(f32)`, `ROCKET_PHASE_LOG=1`
`ROCKET_MEM_LOG=1`; requests `/tmp/clef_req.json` and `/tmp/clef_req_long.json`). In-process
figures are the `clef phases` line of that run, external ones `tools/clef_mem.py`'s peaks
over the whole process life:

| request | plan | wall | `peak_anon` in / ext | `peak_file` in / ext | `peak_shmem` in / ext | `npu_bo` |
|---|---|---|---|---|---|---|
| 152 tokens | 1 | 63.0 s | 573 / 581.9 MiB | 39 / 243.2 MiB | 0 / 0 MiB | 1125 MiB |
| 152 tokens | 0 | 65.0 s | 573 / 578.3 MiB | 16 / 212.2 MiB | 0 / 0 MiB | 1125 MiB |
| 801 tokens | 1 | 162.2 s | 662 / 710.6 MiB | 43 / 243.9 MiB | 0 / 0 MiB | 1125 MiB |
| 801 tokens | 0 | 152.8 s | 662 / 696.5 MiB | 16 / 217.0 MiB | 0 / 0 MiB | 1125 MiB |

A repeat of the first row with the shipped binary reproduces it (61.5 s, 573 / 581.6 MiB
anon, `peak_file` 45 MiB, `npu_bo` 1125 MiB, JSON `cmp`-identical); the request-window
`peak_file` moves between 16 and 45 MiB with the page cache.

```sh
# reproduce (board; binary + the sampler in /root/rocket-r3, pack at /mnt/nvme/models/clef-pack-g128)
cd /root/rocket-r3
for plan in 1 0; do for case in 152 801; do
    req=/tmp/clef_req.json; [ $case = 801 ] && req=/tmp/clef_req_long.json
    ROCKET_MEM_LOG=1 ROCKET_CLEF_PLAN=$plan ROCKET_PHASE_LOG=1 \
      python3 clef_mem.py --label clef-${case}-plan${plan} -- \
      taskset -c 0-3 ./rocket-inference decide --pack-dir /mnt/nvme/models/clef-pack-g128 \
        --request "$(cat $req)" --out /root/rocket-r3/plan${plan}_${case}.json
done; done
cmp plan0_152.json plan1_152.json && cmp plan0_801.json plan1_801.json
```

The external sampler's `smaps_rollup` peaks for the same runs:

| request | plan | `Private_Dirty` | `Private_Clean` | `Shared_Clean` | `Shared_Dirty` |
|---|---|---|---|---|---|
| 152 tokens | 1 | 581.9 MiB | 225.5 MiB | 1.6 MiB | 0.2 MiB |
| 152 tokens | 0 | 577.0 MiB | 135.8 MiB | 1.7 MiB | 0.0 MiB |
| 801 tokens | 1 | 710.6 MiB | 203.4 MiB | 1.7 MiB | 0.1 MiB |
| 801 tokens | 0 | 692.1 MiB | 181.9 MiB | 1.7 MiB | 0.0 MiB |

**Verification against the external sampler.** Anon matches within 1.5 % (152 tokens) and
5.0-6.8 % (801 tokens) — the in-process samples are once per layer plus one after the
head, the external one every 20 ms, so a transient between samples is missed. `RssShmem`
is 0 on both sides, confirming that the DRM BOs are invisible to `/proc`; that is exactly
what `npu_bo` is for. The **file** peak does *not* match, and the timeline attributes it:
running the same command under a 0.5 s `smaps_rollup` timeline shows `Private_Clean`
jumping to **224 MiB at t ≈ 7.1 s**, immediately before `clef model opened in 7.2s
(491 MiB anon, 36 MiB file, …)` and back to ~9 MiB right after — that is the
`joint_head.safetensors` (218 MB, widened to f32) being read at load. The in-process
sampler starts with the first layer, so `peak_file` (39/43 MiB with the plan, 16 MiB
without) is the **request window only**; for a whole-process file figure use
`tools/clef_mem.py`. Anon and shmem are unaffected by this.

**The server lines** carry the same fields (a smoke run on port 8397, `ROCKET_CLEF_PLAN=1`;
`peak_shmem_mib` is omitted because it is 0):

```
INFO clef batch batch=1 batch_tokens=152 passes=1 experts_read=4841 peak_anon_mib=594.6 peak_file_mib=44.6 npu_bo_mib=1124.5 cache_hit_rows=0 cache_read_mib=0.0 cache_write_mib=0.0 compute_s=50.795
INFO decision request endpoint=/v1/systemone model=clef-pack-g128 questions=1 tokens=152 queue_s=0.0 compute_s=50.795 batch=1 batch_tokens=152 peak_anon_mib=594.6 peak_file_mib=44.6 npu_bo_mib=1124.5 cache_hit_rows=0 cache_read_mib=0.0 cache_write_mib=0.0 rss_mib=515.0
```

(`peak_anon` is higher than the CLI's 573 MiB because the serve process also holds the
batcher, the tokenizer clone and the Tokio runtime.)

**The `npu_bo` composition** (`ROCKET_MEM_LOG=1`, one line per component):

```
clef: packed the attention projections on the NPU: 48 layers, 927 MiB of BOs in 3.6s
clef:   attention weights 927 MiB + pack scratch 97.6 MiB
clef:   expert slots 100.0 MiB total (33.3 MiB per worker, 3 workers)
clef model opened in 5.8s (491 MiB anon, 37 MiB file, 0 MiB shmem; npu_bo 1125 MiB)
clef: npu BOs 941 MiB resident after the trim (1125 MiB at build, 64 MiB scope)
```

927 + 97.6 + 100.0 = 1124.6 ≈ 1125 MiB, i.e. `npu_bo` is exactly the sum of what the
pack prints. The 98 + 3×29 MiB of pack scratch is what the first request's
`ROCKET_KEEP_MB=64` trim releases: the truly resident device set is then **941 MiB**
(927 attention + 3 × 4.5 expert weights) for the whole text service. `ROCKET_KEEP_MB`
only bounds channels whose scratch exceeds the budget, which is why both figures are
reported rather than one.

**Not numerics.** `ROCKET_CLEF_PLAN=1` vs `0` produced byte-identical `decide` JSON in
both cases (`cmp`, sha256 `be2e77a2…` at 152 tokens and `b98fb994…` at 801), the walls
differ only within board noise (plan 63.0 / 162.2 s vs legacy 65.0 / 152.8 s), and the
memory figures of the two arms are within the same noise (the plan removes the separate
`qkv`/`oproj` allocations only).

**Where the 491 MiB anon at open comes from** (asked in the plan): the head is ~109M
params widened to f32 at load (~416 MiB, `src/clef/head.rs`), the 48 layers' small
resident tensors add ~50 MiB (the router alone is `128 × 2048 × 4 B` = 1 MiB per layer),
and the tokenizer/config add the rest. It is *not* the pack's weights: those are either
on disk (expert records) or in the NPU BOs.

**Partly attributed:** the anon residual at 801 tokens (up to 48 MiB) is a transient
inside the pass that the per-layer sample (taken after each `moe_add` returns) does not
see: the in-flight MoE buffers are the `OrderedAcc` 32 MiB budget plus each worker's
`xe`/`out` (`s × hidden × 4 B` = 6.6 MB per worker at 801 rows), i.e. ~50 MiB, which is
freed before the post-layer read. It is not retained: once the request finishes, anon
settles at 495-496 MiB (the opened figure plus the output buffer).

## Plan switch (R5, 2026-11-30)

Clef used a bespoke `ROCKET_CLEF_PLAN` reader (`clef::engine::plan_from_env`) while qwen3
and EmbeddingGemma 2 already took the shared `--plan auto|on|off` switch. R5 puts Clef on
the same switch and keeps the environment variable as an alias, so the board commands in
this document (and in the R2b/R3 notes above) keep working unchanged.

**Resolution** (`src/util/plan.rs`). `Family::supports_plan` now includes `Clef`, so
`--plan on|off` is accepted for it and every `embed`/`decide`/`serve` run prints the
startup `plan:` line next to `placement:`/`preset:`. Precedence is unchanged for the flag
and `ROCKET_PLAN`, with one addition: under `--plan auto`, Clef also reads
`ROCKET_CLEF_PLAN` (`0` = off, any other value = on), and the family variable is the more
specific one, so it wins when both are set; an explicit `--plan on|off` beats both. Only
Clef reads the alias (`Family::plan_env_alias`), so a shell exporting `ROCKET_CLEF_PLAN`
does not touch the other families. `PlanSource::Env(&'static str)` records which variable
ran, so the lines name it: `plan: auto (off, ROCKET_CLEF_PLAN=0)` /
`plan: auto (off, ROCKET_PLAN=0)`.

**Load path.** `ClefModel::{load,load_with}` resolve the switch from the environment
(direct embedders); `load_placed`/`load_kind` take it from `ResolvedLoad.plan` (the CLI and
`serve`). `Backbone::set_engine(engine, plan) -> usize` builds the 48 `BlockPlan`s only
when the switch is on **and** the engine's dense backend serves the plan's weight slots
(`NpuDense`; `CpuDense`/`EmuDense` keep `supports_plan = false`), and returns the count
the loader prints. A layer whose small tensors are missing keeps the legacy path with its
own line, so a partial registration shows as `on 47/48`. `plan_from_env()` is deleted.

The load line is one of:

```
clef: plan seam on 48/48 layers (--plan auto)
clef: plan seam off (--plan off), the legacy layer path runs on all 48 layers
clef: plan seam skipped (the CPU engine has no plan slots; --plan on), the legacy layer path runs on all 48 layers
```

(the skip form says `the emulated engine has no plan slots` under `ROCKET_CLEF_EMU=1`; an
`auto` that resolves on prints `(--plan auto)` as the reason). `ROCKET_CLEF_PLAN` is not
part of the K/V cache's variant key: the plan is bit-identical to the legacy path (R2b),
so the two arms share a namespace.

**Board gate** (one binary in `/root/rocket-r5/`, pack `/mnt/nvme/models/clef-pack-g128`,
live services running, `taskset -c 0-3`, the 152-token request `/tmp/clef_req.json`):

| arm | startup line | seam line | JSON |
|---|---|---|---|
| default (no flag, no env) | `plan: auto (on)` | `on 48/48 layers (--plan auto)` | `be2e77a2…` |
| `--plan off` | `plan: off` | `off (--plan off)` | `be2e77a2…` |
| `ROCKET_CLEF_PLAN=0` | `plan: auto (off, ROCKET_CLEF_PLAN=0)` | `off (ROCKET_CLEF_PLAN=0)` | `be2e77a2…` |
| `ROCKET_CLEF_PLAN=0 --plan on` | `plan: on` | `on 48/48 layers (--plan on)` | `be2e77a2…` |
| `ROCKET_PLAN=0` | `plan: auto (off, ROCKET_PLAN=0)` | `off (ROCKET_PLAN=0)` | `be2e77a2…` |
| `--device cpu --plan on` | `plan: on` | `skipped (the CPU engine has no plan slots; --plan on)` | `d90c2c33…` |

The five NPU arms are the same JSON as the R3 round (`be2e77a2…`) in 55.9-61.8 s (plan
58.5 s, legacy 55.9-61.8 s — board noise, as in R2b/R3); the CPU arm is the CPU-dequant
pack path, not comparable to the int8 arms. `serve` on port 8397 with the default switch
logged `plan: auto (on)` + `plan seam on 48/48 layers (--plan auto)`, answered
`/v1/systemone` with `200` and `experts_read=4841`, and was stopped afterwards.

```sh
# reproduce (board; binary at /root/rocket-r5/rocket-inference)
cd /root/rocket-r5
REQ="$(cat /tmp/clef_req.json)"
env -u ROCKET_CLEF_PLAN -u ROCKET_PLAN taskset -c 0-3 ./rocket-inference decide \
  --pack-dir /mnt/nvme/models/clef-pack-g128 --request "$REQ" --out default_152.json
env -u ROCKET_CLEF_PLAN -u ROCKET_PLAN taskset -c 0-3 ./rocket-inference decide \
  --pack-dir /mnt/nvme/models/clef-pack-g128 --plan off --request "$REQ" --out off_152.json
env -u ROCKET_PLAN ROCKET_CLEF_PLAN=0 taskset -c 0-3 ./rocket-inference decide \
  --pack-dir /mnt/nvme/models/clef-pack-g128 --request "$REQ" --out alias0_152.json
cmp default_152.json off_152.json && cmp default_152.json alias0_152.json
```

## Shared-memory leak: the lm_head mapping (2026-11-30)

`htop`'s SHR on a long-serving `serve -hf moeshawky/clef-omni-int8-autoround` process
climbed steadily. The cause was not a device BO — the RK3588 kernel keeps DRM BOs out of
`RssShmem` (the sample read 0 throughout) — but the **`LmHeadFile` mmap**.

`ClefHead::forward` reads `thinker.lm_head.weight` rows for every option token through
`LmHeadFile` (`src/clef/head.rs`), which maps the whole shard that holds the tensor
(`model-00007-of-00008.safetensors`, 5.2 GB; the tensor is BF16 `[152064, 2048]` = 622.8 MB
at file offset 3,329,558,016). The two `ShardStore` mappings of the same shard are
`madvise(DONTNEED)`ed per layer (`release_resident`) and read 0 kB, but the head's mapping
had no release call, so every request's rows (and the kernel's 64 KiB fault-around window)
stayed resident for the process lifetime; the ceiling is the whole 623 MB tensor.

Board evidence (pid of the live `home-llm-gateway-decision-1`, `smaps` of the shard-7
mappings, one 2,548-token / 120-option request):

| | before | after the request |
|---|---|---|
| `LmHeadFile` mapping rss | 1,484 kB | **18,352 kB** |
| two `ShardStore` mappings | 0 / 16 kB | 0 / 16 kB |
| `RssFile` / `RssShmem` | 15,124 / 0 kB | 32,184 / 0 kB |

**Fix**: `LmHeadFile::release()` (the existing `SafeFile::release`, a `madvise(DONTNEED)`)
called once per request after the head stage in `ClefModel::answer_inner` and
`answer_encoded_inner`. The page cache keeps the pages; the next request minor-faults only
the rows it reads. Tower shards already had this in `VisionTower::trim`/`AudioTower::trim`.

## Scratch churn and pack scratch (same round)

Four changes, all numerical no-ops:

1. **`I8Context` LRU budget** (`matmul::int8::I8Context::trim_to_budget`): the cache was
   capped at 32 shapes with insertion-order eviction and no byte budget, and Clef's trims
   were all-or-nothing (`if scratch_bytes() > keep { clear_scratch() }`). With
   `ROCKET_KEEP_MB=64`, the measured build-time scratch (97.6 MiB dense + 3x28.5 MiB
   expert) was above every per-context budget, so **every request re-allocated, zeroed and
   freed ~184 MiB of GEM BOs**. `trim_to_budget` keeps the least recently used shapes that
   fit and evicts only the rest; `NpuWorker::trim`/`NpuDense::trim` use it.
2. **Clef's own budget**: `ROCKET_CLEF_KEEP_MB` (else an explicit `ROCKET_KEEP_MB`, else
   128 MiB). 128 fits the common working set (98 dense + 29 per expert context), so a
   short/medium request no longer reallocates; `0` clears everything.
3. **Scratch-free pack/rewrite**: `pack_weight`/`rewrite_weight` only need the per-worker
   plan (n0, nsub, plan) for their scatter, but they called `scratch()` and so allocated a
   full request-sized scratch set for the pack's nominal M, pinned for the process life.
   `I8Context::plans()` returns the geometry without BOs and both paths use it. Build-time
   device footprint: attention pack scratch 97.6 -> 0 MiB, expert slots 100 -> 13.7 MiB
   (the weights alone), `npu_bo` at build 1125 -> 941 MiB.
4. **Buffer/thread reuse**: the expert stream is still per request (its queues and threads
   must be torn down to cancel speculation), but its `depth + consumers + converters`
   record buffers are pooled in `PackEngine` and reused; a unit test counts allocations
   (`a_second_request_reuses_the_expert_buffers`). The batch forward's rayon pool is
   cached on `Backbone` (keyed by the thread count) instead of built per batch.

**Board gate** (candidate host process on `/mnt/nvme/models/clef-omni-int8-autoround`,
`--device auto`, `taskset -c 0-3`, the 2,548-token / 120-option probe; the live container
was stopped for the run and restored healthy afterwards):

| | before any request | after request 1 | after request 2 |
|---|---|---|---|
| `LmHeadFile` mapping rss | 576 kB | **0 kB** | **0 kB** |
| `RssFile` | 46,584 kB | 8,980 kB | 8,980 kB |
| `RssShmem` | 0 | 0 | 0 |
| live `npu BOs` (`ROCKET_MEM_LOG=1`) | — | 1,127 MiB | 1,136 MiB |

`peak_file_mib` during request 1 was 64.7 MiB (the head's rows) and the mapping went back
to 0 afterwards. Both responses are **byte-identical** to the production container binary
and to each other. `npu_bo` in the request line is the build-time figure (941 MiB); the
live device set is the stderr `npu BOs ...` line. The 1,127 -> 1,136 MiB delta is one more
small shape class retained by the LRU; the budgets cap the set (<= 128 MiB dense, <= 128/3
per expert context, each a single shape minimum when one shape exceeds it).

Reproduce: the probe body needs `"model"` and `"state"` plus the questions; 120 `choice`
criteria over diverse vocabulary gave the file growth above. The live BO line needs
`ROCKET_MEM_LOG=1`.

## Head on demand and idle memory (2026-12-01)

With the lm_head leak fixed, the live service still sat at **681 MiB anon** after a
request (load: 535 MiB). Measuring with the service stopped attributed it exactly:

| owner | size | where |
|---|---|---|
| joint head, f32 at load | **425 MiB** | 122 tensors of `joint_head.safetensors` widened to f32 and held for the process lifetime |
| pooled expert buffers | **113 MiB** | `PackEngine`'s stream pool, `depth 8 + consumers 3 + converters 2 = 13` x 9,617,408 B (AutoRound `buffer_bytes` = stride 4,767,744 + raw 4,833,280 + 16,384) |
| `[heap]` | ~93 MiB | AutoRound index: 6.4 MB / 65,258 entries parsed into two `ShardStore`s (backbone + engine), 56,991 thinker tensors in per-shard `BTreeMap<String, TensorInfo>` |
| rest | ~50 MiB | 48 small per-layer tensors, tokenizer, engine structures |

Four changes, all numerical no-ops:

1. **Head weights on demand** (`src/clef/head.rs`): `ClefHead` keeps the
   `joint_head.safetensors` `SafeFile` (BF16 mmap) and each `Lin`/attention projection
   stores only its `TensorInfo`; the linear widens its own matrix into one reused scratch
   when it runs (`st::widen_into`, rayon) and `ClefHead::release()` madvises the mapping
   after the head stage (next to `lm_head.release()`). BF16 -> f32 is exact and the
   f32 math is unchanged, so answers are bit-identical. Largest transient is the
   4096x1024 layer weight (16 MiB f32); widening is ~109M params per record.
2. **The expert-buffer pool is removed**: the 113 MiB of idle retention was not worth
   the ~13 allocations it saved per request. The stream allocates its buffers per
   request and drops them again.
3. **The batch rayon pool is per batch again**: caching it kept the pool threads' TLS
   and allocator state alive between requests (~10-30 MiB); thread creation is
   microseconds against a pass that runs for tens of seconds.
4. **One AutoRound store**: `load_kind` opens `Arc<ShardStore>` once and passes it to
   both `Backbone::open_autoround_with` and `build_engine`, so the 6.4 MB index and each
   shard's tensor table are parsed once.

Board gate (candidate host process, AutoRound, `--device auto`, container stopped and
restored healthy):

| | before | after |
|---|---|---|
| anon at load | 535 MiB | **101 MiB** |
| anon idle after a 161-token request | 681 MiB | **127.5 MiB** (big anon maps: none; the same three 3-13 MB ones as at load) |
| anon idle after the 2,548-token probe | 681 MiB + peak | **50 MiB** (`[heap]` 20 MB rss / 80 MB VMA) |
| `RssFile` / `RssShmem` | 12 MB / 0 | 12 MB / 0 (head pages released after each request) |
| answers | — | 161-token **byte-identical to the old image**, 2,548-token **byte-identical to the previous fixed binary** |
| `npu_bo` at build | 941 MiB | 941 MiB (unchanged; device BOs are outside anon) |

The process now returns to ~50-130 MiB anon between requests; the remaining anon is the
tokenizer, the head's small f32 tensors (norms/biases), the one store's index and the
allocator's live heap. Peak during a pass is the f32 activations, unchanged.

## Performance pass 2 (2026-12-02)

Window: `home-llm-gateway-embed-1` / `-decision-1` stopped, 600 MHz module, but the
board's production transcode was running (`ffmpeg` 175 %, `deposit` 86 %, load 20-32), so
the absolute walls are inflated and drifted between runs; the interleaved deltas are what
to read. The packs: g128 (the shipped AutoRound pack) and the g256 RTN pack of
"clef-pack.md" (format v2).

### Instrumentation

`clef phases` now also prints the driver's resident-int8 counters, reset per request:
`i8: pack= emit= submit= wait= detile= fanout= calls= jobs=` (worker-summed except
`fanout`, which is per call). At 174 tokens on the g128 pack, before the host fixes, the
line read `moe=63.0 attn=12.5`, `fanout=20.6`, `rewrite=71.0` thread-s, `npu=70.9` — the
per-call pool wake and the expert-slot scatter were as large as the device wait.

### Host-path fixes (all bit-identical)

- `layout::detile_accum_i8_scaled_t` (and the dense `detile_accum_i32`) are NEON: four
  columns per step, `mul` then `add` (never FMA), with the weight scales transposed once
  per call into `[ng][N]` so a cube chunk is a contiguous load.
- `I8Context::run_workers` runs a one-worker context inline (the streamed-expert slots):
  the pool's wake+join was ~2 ms per call and the stream issues ~10 k per short request.
  `rewrite_weight` skips the per-refill scope for one worker and scatters its N-tiles with
  rayon.
- `Clef`'s `M_CLASSES` ladder is finer above 96 rows (144/160/224/448 added): a 150-row
  expert bucket was padded to 192 and paid 28 % more readback.
- `ROCKET_CLEF_READERS` (default 2): the reader pool hands experts out round-robin and
  the converters reorder through a map (a head-of-line wait deadlocks the single reorder
  thread when items arrive out of order). `CLEF_PACK_CACHE=1` keeps the buffered pages
  instead of `fadvise(DONTNEED)` per read.
- The resident attention file is no longer dropped per layer or per request; the
  streamed projections read it every layer.

150-token request, g128 pack, plan on, same window: readers 1 -> 2: `moe` 50.3 -> 41.0 s,
`read_io` 51.7 -> 80.5 thread-s; readers 4: 102.8 s (`read_io` 398.7 thread-s) — the
board's NVMe thrashes. `fanout` fell 20.6 -> 0.3 s and `rewrite` 71 -> 48-49 thread-s.

### Streamed attention projections

The 48 layers' fused q|k|v and `o` weights used to be resident (927 MiB of BOs). They are
now two slots (19.3 MiB) rewritten from `resident.safetensors` at the top of each layer;
`npu_bo` at build 941 -> **33 MiB**, after a request 225 MiB, peak anon 167-185 MiB. The
48 rewrites cost ~2-5 s per request inside `attn` on this loaded window; the file pages
stay cached (peak_file ~0.9 GiB).

### The g256 pack

`clef-pack` format v2 (see `clef-pack.md`): per-section groups (`gu_group`,
`down_group`), a separate `resident_group` for the attention projections, per-tensor
source groups read from the scales shapes, and bf16 token tables. The g256 source is an
AutoRound 0.17 RTN export of the BF16 thinker on the dev host (CPU, `--alg_configs rtn
--iters 0`, peak RAM 38.8 GB, 12 min of block quantization); pack build 40 s, verify 27-32 s.
Weight fidelity vs BF16 (`--compare-bf16`, layer 0): q/k/v/o cosine 0.999946-0.999968,
experts 0.999966-0.999975, `rms rel` 0.7-1.0 % — at least as close as the original g128
AutoRound pack. Resident file 1.51 GiB (was 2.06 GiB with f32 tables), lm_head 0.58 GiB.

### The g256 answer gate (board, g128 vs g256, `ROCKET_CLEF_READERS=2`)

`checkout-errors` (295 tokens): department **technical** in both, max |dp| **0.0127**;
urgency score 1.8781 -> 1.8787; outage p(true) 0.9547 -> 0.9533.
`long-incident` (800 tokens): owner **payments** in both, max |dp| **0.0129**; severity
score 2.2406 -> 2.2492; double_charge 0.9690 -> 0.9692; owners_assigned 0.0163 ->
0.0161. Every top-1 is unchanged; the choice probability moves ~1.3 %, which is the same
size as the int8 pack's own drift vs the f32 oracle on these records (0.0100/0.0136), so
the RTN g256 pack sits inside the existing band. The two packs in the same 800-token
window: `moe` 71.8 -> 53.1 s (-26 %), `npu` 131.6 -> 91.0 thread-s (-31 %), `detile`
56.0 -> 28.1 (-50 %), `rewrite` 59.5 -> 44.6, `attn` 41.6 -> 34.6 s (-17 %); `read_io`
is unchanged (same bytes). A tuned AutoRound run (SignRound instead of `--alg_configs
rtn --iters 0`) is expected to shrink the 1.3 % shift before g512/384 is considered.
### g512/256: the rung passes with a single-pass source

- `--group_size 512` does not divide the down projection's K=768, so AutoRound falls back
  to **384**, and its 384 export is corrupt: dequantizing the export's `down_proj`
  directly gives cosine 0.99994 on K 0..383 and **0.673** on K 384..767 (whole tensor
  0.837 vs BF16); the packer's `--compare-bf16` reports the same. It is an AutoRound/export
  bug, not a packer bug (g256 and g512 export correctly).
- A `--layer_config` down override must use the **model's** spelling
  (`thinker.model.language_model.layers.*.mlp.experts.*.down_proj`): the checkpoint
  spelling (`thinker.model.layers.*`) silently matches nothing, so both the first 384 and
  the first 256 attempts left down at the 384 fallback. The corrected run
  (`--group_size 512`, model-spelled `down=256`) exports down at g256 (direct dequant
  cosine 0.999953) and gate|up/attention at g512.
- Weight report vs BF16: q/k/v/o 0.999934-0.999960, experts 0.999958-0.999975;
  `rms rel` 0.7-1.1 % — the same band as g256 and g128.
- Answer gate (dev-host emulation; it is bit-identical to the board NPU path — the g256
  emu reproduced the board g256 numbers exactly, 0.0127 / 1.8787 / 0.9533):
  `checkout-errors` top-1 unchanged, max |dp| **0.0042**, urgency score 0.0058, outage
  0.0033; `long-incident` owner top-1 unchanged, max |dp| **0.0026**, severity score
  0.049, double_charge 0.0029, owners_assigned 0.0014. The choice probabilities are
  inside the 5e-3 target and better than the g256 pack (0.0127/0.0129). Requantizing the
  g256 source to 512/256 instead is the bad route (0.0373).
- Pack: 29.4 GiB, 55 files, groups 512/256/512, build ~1 min, verify 22 s. On the board
  the compute path is the fastest of the three packs: `npu` thread-s **28.3** (295 tok) /
  **78.3** (800 tok) vs g256's 39.8/91.0 and g128's 54.4/131.6; `detile` 5.2/18.2 vs
  8.8/28.1 and 17.8/56.0. The 800-token wall (116.6 s) is not comparable: that window's
  disk was saturated (read_io 228 thread-s, `ffmpeg`/`deposit`), so the run was read-bound
  rather than compute-bound. The board answers match the emulation exactly on both records
  (295: 0.0042 / 1.8839 / 0.9514; 800: 0.0026 / 2.2899 / 0.9661), so the emu remains a
  bit-identical gate for pack experiments.

### Measured so far (board, loaded window; deltas only)

| case | before | after host fixes | readers=2 |
|---|---|---|---|
| 174-token moe | 63.0 s | 50.3 s | 41.0 s |
| 174-token attn | 12.5 s | 10.9 s | 8.5 s |
| i8 fanout | 20.6 s | 0.3 s | 0.4 s |
| i8 rewrite | 71.0 s | 49.3 s | 47.7 s |
| build / live `npu_bo` | 941 / 1127 MiB | 33 / 225 MiB | 33 / 225 MiB |
