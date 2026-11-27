//! One HTTP server for the loaded model.
//!
//! The route set follows the model's [`Capabilities`]: `/health` and
//! `/v1/models` always; `/v1/embeddings` (plus `/embed` for multimodal models)
//! for embedding models; `/v1/chat/completions` and the Ollama API (`/`,
//! `/api/*`) for chat models. Incompatible paths are not registered (404).
//!
//! The model sits behind one mutex (a forward is CPU-bound and single-flight);
//! panics are contained so the server survives them, and every inference
//! request is timed and logged through [`log`].

mod batcher;
mod clef_batch;
pub mod cli;
pub mod engine;
pub mod error;
mod log;
mod multimodal;
mod ollama;
mod openai;
mod systemone;
pub(crate) mod telemetry;

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::util::http::lock_or_recover;

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    middleware,
    routing::{get, post},
};
pub use clef_batch::BatchSettings;
use engine::{Capabilities, Engine, Family};
use error::{ApiError, blocking};
use log::RequestTiming;

/// The transport body limit of the media routes (`/v1/embeddings`, `/embed`,
/// `/v1/chat/completions`, the Ollama API): axum's 2 MiB default is far below one
/// base64 image, and the handlers enforce their own payload limits on top.
pub(crate) const MEDIA_BODY_LIMIT: usize = 32 * 1024 * 1024;
/// The transport body limit of `/v1/systemone`, whose media ceiling is a 32 MB
/// video **plus** up to three 8 MB images (the reference server's per-item limits,
/// ≈75 MB once base64-encoded).
pub(crate) const DECISION_BODY_LIMIT: usize = 96 * 1024 * 1024;

/// Immutable settings, kept outside the model lock so `/health`, `/v1/models`
/// and request routing never block behind a running forward.
#[derive(Debug)]
pub struct Settings {
    pub model_name: String,
    pub family: Family,
    pub capabilities: Capabilities,
    /// Prompt-token cap (embedding truncation, chat context default).
    pub max_tokens: usize,
    /// Default cap on generated tokens for chat requests.
    pub max_new_tokens: usize,
    /// Default sampling temperature (0 = greedy).
    pub temperature: f32,
    /// Clef `/v1/systemone` batching (ignored by the other families).
    pub batch: BatchSettings,
    /// `--unload-idle`: drop a deferred tower half after this long without a
    /// request that uses it (`0` keeps it resident for the process lifetime).
    pub idle_unload: Duration,
}

#[derive(Clone, Debug)]
pub(crate) struct AppState {
    pub(crate) inner: Arc<Mutex<Engine>>,
    pub(crate) settings: Arc<Settings>,
    /// The Clef request queue (`Family::Clef` only).
    pub(crate) clef: Option<Arc<clef_batch::ClefFront>>,
}

impl AppState {
    fn lock(&self) -> MutexGuard<'_, Engine> {
        lock_or_recover(&self.inner)
    }

    /// Run one inference call: wait for the model lock, time the wait and the
    /// call itself, and contain panics (through [`blocking`]). Every inference
    /// endpoint goes through this so the request logs carry consistent timings.
    ///
    /// The `inference` span and its children (`prepare`, `towers.load`,
    /// `forward`/`prefill`/`decode`, ...) are only created while trace export
    /// is on: the stdout layer keeps events only, so the disabled path costs a
    /// metadata check and leaves the log output unchanged.
    #[telemetry::instrument(
        name = "inference",
        skip_all,
        fields(
            model = %self.settings.model_name,
            queue_s = tracing::field::Empty,
            compute_s = tracing::field::Empty,
            encode_s = tracing::field::Empty,
        )
    )]
    pub(crate) async fn compute<T, F>(&self, f: F) -> Result<(T, RequestTiming), ApiError>
    where
        T: Send + 'static,
        F: FnOnce(&mut Engine) -> Result<T, ApiError> + Send + 'static,
    {
        let state = self.clone();
        let arrived = Instant::now();
        // `blocking` carries the current span (this one) onto the worker thread.
        blocking(move || {
            let mut engine = state.lock();
            let queue_s = arrived.elapsed().as_secs_f64();
            let span = tracing::Span::current();
            span.record("queue_s", queue_s);

            let t0 = Instant::now();
            crate::gemma::vision::vision_stats_reset();
            let out = f(&mut engine);
            let compute_s = t0.elapsed().as_secs_f64();
            let encode_s = crate::gemma::vision::vision_stats().total_s;
            span.record("compute_s", compute_s);
            if encode_s > 0.0 {
                span.record("encode_s", encode_s);
            }
            let timing = RequestTiming {
                queue_s,
                compute_s,
                encode_s,
            };
            // Long requests leave their transient buffers in the allocator's
            // arenas; hand them back before the next request (`ROCKET_TRIM=0`
            // disables it). The driver trim keeps the just-used shape set while
            // it fits `ROCKET_KEEP_MB` (default 64 MiB) and drops it otherwise;
            // a failed request releases its scratch too.
            crate::util::trim_after_request();
            crate::util::log_npu_mem();
            Ok((out?, timing))
        })
        .await
    }
}

/// The `--unload-idle` worker: drops deferred towers that have been idle for
/// the timeout.
///
/// A dedicated thread (like the Clef batcher). It *tries* the model lock: a
/// running request holds it, so an idle tick is skipped instead of queueing
/// behind a long forward.
struct IdleUnloader {
    stop: Option<std::sync::mpsc::Sender<()>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl IdleUnloader {
    fn start(engine: Arc<Mutex<Engine>>, timeout: Duration) -> Option<Self> {
        if timeout.is_zero() {
            return None;
        }
        // Wake often enough to honour a short timeout; the default 300 s caps at
        // 30 s, so an idle process wakes twice a minute at most.
        let tick = (timeout / 4).clamp(Duration::from_secs(1), Duration::from_secs(30));
        let (stop, rx) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::Builder::new()
            .name("idle-unload".into())
            .spawn(move || {
                loop {
                    match rx.recv_timeout(tick) {
                        Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    }
                    let mut engine = match engine.try_lock() {
                        Ok(guard) => guard,
                        Err(std::sync::TryLockError::WouldBlock) => continue,
                        Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
                    };
                    if engine.unload_idle(timeout) {
                        // The drop freed host pages and NPU BOs: give the heap
                        // back and print the scratch line under `ROCKET_MEM_LOG`.
                        crate::util::trim_after_request();
                        crate::util::log_npu_mem();
                    }
                }
            })
            .expect("spawn the idle unloader");
        Some(Self {
            stop: Some(stop),
            worker: Some(worker),
        })
    }
}

impl Drop for IdleUnloader {
    fn drop(&mut self) {
        drop(self.stop.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Serve one loaded model on `addr` until the process is stopped.
pub fn serve(addr: &str, engine: Engine, settings: Settings) -> Result<()> {
    // Installs the log subscriber; with `OTEL_SDK_ENABLED=true` it also builds
    // the OTLP exporter and installs the trace layer. The guard flushes the
    // queued spans on the way out.
    let telemetry = telemetry::Telemetry::init();
    // Release what loading and tokenizing left in the allocator's arenas before
    // the first request (the loaders trim their own transients; the tokenizer
    // parse and the engine construction happen after those trims).
    crate::util::trim_heap();
    // Mark the load-time matmul scratch as older than the first request: the
    // per-request trim then keeps only the request's own shape set.
    crate::util::trim_npu_scratch();
    crate::util::log_npu_mem();
    let capabilities = settings.capabilities;
    let model_name = settings.model_name.clone();
    let clef_tokenizer = match &engine {
        Engine::Clef(c) => Some((c.model.tokenizer().clone(), c.model.media_supported())),
        _ => None,
    };
    let inner = Arc::new(Mutex::new(engine));
    // `--unload-idle`: drop deferred towers that stay unused (`0` disables it).
    // The guard stops and joins the worker when `serve` returns.
    let _idle_unloader = IdleUnloader::start(inner.clone(), settings.idle_unload);
    let clef = clef_tokenizer.map(|(tokenizer, images)| {
        Arc::new(clef_batch::ClefFront::start(
            inner.clone(),
            tokenizer,
            images,
            settings.max_tokens,
            settings.batch,
        ))
    });
    let state = AppState {
        inner,
        settings: Arc::new(settings),
        clef: clef.clone(),
    };

    let mut app: Router<AppState> = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models));
    if capabilities.embeddings {
        app = app.route("/v1/embeddings", post(openai::embeddings));
        if capabilities.multimodal {
            app = app.route("/embed", post(multimodal::embed));
        }
    }
    if capabilities.chat {
        app = app.route("/v1/chat/completions", post(openai::chat_completions));
        app = app.merge(ollama::router());
    }
    if capabilities.decisions {
        // A d3 request may carry one video (32,000,000 decoded bytes, ~42.7 MB of
        // base64) **and** up to three images of 8,000,000 bytes each (another
        // ~32 MB), so this route takes the reference server's media-sum ceiling
        // instead of the media limit below. `d3_server.py` has no body limit at all;
        // 96 MiB covers the documented payloads with room for the JSON around them.
        if state.settings.family == Family::Clef {
            // Text-only for now: a plain JSON body, no media payloads to size for.
            app = app.route("/v1/systemone", post(systemone::systemone_clef));
        } else {
            app = app.route(
                "/v1/systemone",
                post(systemone::systemone).layer(DefaultBodyLimit::max(DECISION_BODY_LIMIT)),
            );
        }
    }
    // Base64 images (data URIs) and multi-image batches exceed axum's 2 MiB
    // default JSON body limit. Every other route keeps the media limit the README
    // documents; the handlers enforce their own byte limits on top of it.
    let app = app.layer(DefaultBodyLimit::max(MEDIA_BODY_LIMIT));
    // Outermost layer (added last), so every route and fallback is covered.
    let app = if telemetry::enabled() {
        app.layer(middleware::from_fn_with_state(
            state.clone(),
            telemetry::trace_http,
        ))
    } else {
        app
    };
    let app = app.with_state(state);

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("tokio runtime")?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .with_context(|| format!("bind {addr}"))?;
        tracing::info!(addr = %addr, model = %model_name, "listening");
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await?;
        Ok::<(), anyhow::Error>(())
    })?;
    // In-flight requests are drained above (their handlers waited for the batch worker);
    // stop the Clef batcher and export what is still queued.
    if let Some(clef) = clef {
        clef.batcher.shutdown();
    }
    drop(telemetry);
    Ok(())
}

/// Resolve when the process is asked to stop. SIGTERM is what docker stop and
/// systemd send; Ctrl+C covers interactive runs.
async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(error) = tokio::signal::ctrl_c().await {
            tracing::error!(%error, "failed to listen for Ctrl+C");
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(error) => {
                tracing::error!(%error, "failed to listen for SIGTERM");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
    tracing::info!("shutdown signal received; draining in-flight requests");
}

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({"status": "ok"}))
}

async fn list_models(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": state.settings.model_name,
            "object": "model",
            "owned_by": "local",
            "capabilities": state.settings.capabilities.names(),
        }],
    }))
}
