//! Clef `/v1/systemone` batching: validated, encoded records queue up and one worker
//! thread answers them in shared thinker passes (one expert stream per layer for the
//! whole batch). See [`super::batcher`] for when a batch is dispatched.
//!
//! The model lock discipline is unchanged: the worker takes the engine mutex for the
//! duration of a batch, so `/health` and `/v1/models` (which never touch it) stay
//! responsive, and a panic in the shared forward is contained and mapped like any
//! other compute failure (every member of the batch gets the error).

use std::sync::{Arc, Mutex};
use std::time::Instant;

use tokenizers::Tokenizer;
use tokio::sync::oneshot;

use super::batcher::{BatchLimits, Batcher, Queued};
use super::engine::{ClefPeaks, DecisionOutcome, Engine};
use super::error::{ApiError, catch_compute};
use super::telemetry;
use crate::clef::{ClefRequest, EncodedRecord};
use crate::util::http::lock_or_recover;

/// One decimal place (the log lines' presentation).
fn round10(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// `--batch-window-ms`, `--batch-max`, `--batch-max-tokens` (Clef serve only).
/// `max_records` is how many requests a worker batch holds; `max_tokens` is NOT a
/// batcher row cap — it is passed to the model, which caps the rows a pass computes
/// (the suffix of a cache hit, all rows on a cold pass).
#[derive(Debug, Clone, Copy)]
pub struct BatchSettings {
    pub window_ms: u64,
    pub max_records: usize,
    pub max_tokens: usize,
}

impl Default for BatchSettings {
    fn default() -> Self {
        Self {
            window_ms: 0,
            max_records: 8,
            max_tokens: 4096,
        }
    }
}

/// What a finished request reports.
pub(crate) struct ClefDone {
    pub outcome: DecisionOutcome,
    /// Arrival -> the batch got the model lock.
    pub queue_s: f64,
    /// The shared batch compute (the same for every member).
    pub compute_s: f64,
    pub batch_records: usize,
    pub batch_tokens: usize,
    /// The resident-set peaks over the batch and the engine's device bytes, from the
    /// phase counters.
    pub peaks: ClefPeaks,
    /// Prefix rows read from the K/V cache, and the equivalent K/V bytes read/written
    /// (MiB). Zero when no cache is installed.
    pub cache_hit_rows: usize,
    pub cache_read_mib: f64,
    pub cache_write_mib: f64,
}

pub(crate) struct ClefJob {
    pub req: ClefRequest,
    pub enc: EncodedRecord,
    pub reply: oneshot::Sender<Result<ClefDone, ApiError>>,
}

/// The handler-side half: the tokenizer the handlers encode with, and the queue.
pub(crate) struct ClefFront {
    pub tokenizer: Tokenizer,
    /// The checkpoint holds the vision tower (a clef-pack does not): `images` are served.
    pub images: bool,
    /// Per-record prompt cap (`--max-tokens`).
    pub max_tokens: usize,
    pub batcher: Batcher<ClefJob>,
}

impl std::fmt::Debug for ClefFront {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClefFront")
            .field("max_tokens", &self.max_tokens)
            .finish_non_exhaustive()
    }
}

impl ClefFront {
    pub fn start(
        engine: Arc<Mutex<Engine>>,
        tokenizer: Tokenizer,
        images: bool,
        max_tokens: usize,
        settings: BatchSettings,
    ) -> Self {
        let limits = BatchLimits {
            window: std::time::Duration::from_millis(settings.window_ms),
            max_jobs: settings.max_records.max(1),
            // Group by records and window only: the model's cache-aware chunker
            // enforces the row cap on what it actually computes (the suffix of a
            // warm pass), so five same-prefix records can share one cheap pass.
            max_cost: usize::MAX,
        };
        // the model's row cap per computed pass (suffix rows on a cache hit).
        let cap = settings.max_tokens;
        let batcher = Batcher::start(limits, move |batch| run_batch(&engine, cap, batch));
        Self {
            tokenizer,
            images,
            max_tokens,
            batcher,
        }
    }
}

/// Answer one batch: drop jobs whose client already left, run the shared pass under the
/// model lock, reply to every member.
fn run_batch(engine: &Mutex<Engine>, max_batch_tokens: usize, batch: Vec<Queued<ClefJob>>) {
    let total = batch.len();
    let live: Vec<Queued<ClefJob>> = batch
        .into_iter()
        .filter(|q| !q.job.reply.is_closed())
        .collect();
    if live.len() < total {
        tracing::debug!(
            dropped = total - live.len(),
            "skipped requests whose client left"
        );
    }
    if live.is_empty() {
        return;
    }
    let rows: usize = live.iter().map(|q| q.cost).sum();
    run_locked(engine, max_batch_tokens, live.len(), rows, live);
}

#[telemetry::instrument(
    name = "inference",
    skip_all,
    fields(
        batch = records,
        batch_tokens = rows,
        queue_s = tracing::field::Empty,
        compute_s = tracing::field::Empty,
    )
)]
fn run_locked(
    engine: &Mutex<Engine>,
    max_batch_tokens: usize,
    records: usize,
    rows: usize,
    live: Vec<Queued<ClefJob>>,
) {
    let arrived: Vec<Instant> = live.iter().map(|q| q.arrived).collect();
    let (reqs, encs, replies): (Vec<_>, Vec<_>, Vec<_>) = live.into_iter().fold(
        (Vec::new(), Vec::new(), Vec::new()),
        |(mut a, mut b, mut c), q| {
            a.push(q.job.req);
            b.push(q.job.enc);
            c.push(q.job.reply);
            (a, b, c)
        },
    );
    let mut guard = lock_or_recover(engine);
    let locked = Instant::now();
    let queue: Vec<f64> = arrived
        .iter()
        .map(|a| (locked - *a).as_secs_f64())
        .collect();
    let span = tracing::Span::current();
    span.record("queue_s", queue.iter().copied().fold(0.0, f64::max));
    let refs: Vec<&ClefRequest> = reqs.iter().collect();
    let outcome = catch_compute(|| guard.clef_batch(&refs, encs, max_batch_tokens));
    let compute_s = locked.elapsed().as_secs_f64();
    span.record("compute_s", compute_s);
    // Long requests leave their transient buffers in the allocator's arenas, and the
    // NPU scratch policy applies per request (`ROCKET_KEEP_MB`): once per batch.
    crate::util::trim_after_request();
    crate::util::log_npu_mem();
    drop(guard);

    let clone_err = |e: &ApiError| ApiError::new(e.status, e.message.clone());
    match outcome {
        Ok(done) => {
            // The file/shmem/device fields are omitted when zero (a CPU placement has no
            // device bytes), like the cache fields.
            let peak_file_mib = (done.peaks.file_mib > 0.0).then(|| round10(done.peaks.file_mib));
            let peak_shmem_mib =
                (done.peaks.shmem_mib > 0.0).then(|| round10(done.peaks.shmem_mib));
            let npu_bo_mib = (done.peaks.npu_bo_mib > 0.0).then(|| round10(done.peaks.npu_bo_mib));
            tracing::info!(
                batch = records,
                batch_tokens = done.tokens,
                passes = done.passes,
                experts_read = done.experts_read,
                peak_anon_mib = round10(done.peaks.anon_mib),
                peak_file_mib,
                peak_shmem_mib,
                npu_bo_mib,
                cache_hit_rows = done.cache_hit_rows,
                cache_read_mib = round10(done.cache_read_mib),
                cache_write_mib = round10(done.cache_write_mib),
                compute_s = (compute_s * 1000.0).round() / 1000.0,
                "clef batch"
            );
            for ((result, reply), queue_s) in done.results.into_iter().zip(replies).zip(queue) {
                let msg = result.map(|outcome| ClefDone {
                    outcome,
                    queue_s,
                    compute_s,
                    batch_records: records,
                    batch_tokens: done.tokens,
                    peaks: done.peaks,
                    cache_hit_rows: done.cache_hit_rows,
                    cache_read_mib: done.cache_read_mib,
                    cache_write_mib: done.cache_write_mib,
                });
                // a client that disconnected meanwhile is simply not answered
                let _ = reply.send(msg);
            }
        }
        Err(e) => {
            tracing::error!(batch = records, status = %e.status, error = %e.message, "clef batch failed");
            for reply in replies {
                let _ = reply.send(Err(clone_err(&e)));
            }
        }
    }
}
