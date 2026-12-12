//! One HTTP server for the loaded model.
//!
//! The wire layer is `inference-api-axum` (canonical OpenAI, OpenRouter,
//! Anthropic, Ollama and SystemOne routes); [`api::RocketEngine`] maps its
//! requests onto the loaded model and [`ServerCtx::compute`] runs the model
//! under one lock with the request timings, panic containment and per-request
//! memory trimming.
//!
//! The route set follows the model's capabilities: the crate's router registers
//! every route and the service rejects a request for a capability the model does
//! not have. Two native routes are merged on top: `/embed` (EmbeddingGemma 2's
//! text+media embedding) and `/` (the Ollama identity check for chat models).
//!
//! The model sits behind one mutex (a forward is CPU-bound and single-flight);
//! panics are contained so the server survives them, and every inference
//! request is timed and logged through [`log`].

mod api;
mod batcher;
mod clef_batch;
pub mod cli;
pub mod engine;
pub mod error;
mod log;
mod multimodal;
pub(crate) mod telemetry;

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::util::http::lock_or_recover;

use anyhow::{Context, Result};
use axum::{
    Router,
    extract::DefaultBodyLimit,
    middleware,
    routing::{get, post},
};
pub use clef_batch::BatchSettings;
use engine::{Capabilities, Engine, Family};
use error::{ApiError, blocking};
use inference_api::service::{InferenceService, Limits};
use inference_api_axum::router::{ApiState, router as api_router};
use log::RequestTiming;

/// The transport body limit of the media routes (`/v1/embeddings`, `/embed`,
/// `/v1/chat/completions`, the Ollama API): axum's 2 MiB default is far below one
/// base64 image, and the handlers enforce their own payload limits on top.
pub(crate) const MEDIA_BODY_LIMIT: usize = 32 * 1024 * 1024;
/// The transport body limit of the d3 decision server, whose media ceiling is a
/// 32 MB video **plus** up to three 8 MB images (the reference server's per-item
/// limits, ≈75 MB once base64-encoded). The library keeps one global cap per
/// server, so the d3 deployment raises it for every route.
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
pub(crate) struct ServerCtx {
    pub(crate) inner: Arc<Mutex<Engine>>,
    pub(crate) settings: Arc<Settings>,
    /// The Clef request queue (`Family::Clef` only).
    pub(crate) clef: Option<Arc<clef_batch::ClefFront>>,
}

impl ServerCtx {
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
        let ctx = self.clone();
        let arrived = Instant::now();
        // `blocking` carries the current span (this one) onto the worker thread.
        blocking(move || {
            let mut engine = ctx.lock();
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

/// The service-level limits: the media body cap, no service timeout (a board
/// generation or a Clef batch can outlive any fixed limit) and the crate's
/// other defaults. The d3 server raises the one global body cap to its media
/// ceiling; the library deliberately has no per-route cap.
fn server_limits(family: Family) -> Limits {
    let max_body_bytes = if family == Family::Decision {
        DECISION_BODY_LIMIT
    } else {
        MEDIA_BODY_LIMIT
    };
    Limits {
        max_body_bytes,
        request_timeout: None,
        ..Limits::default()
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
    let family = settings.family;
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
    let ctx = ServerCtx {
        inner,
        settings: Arc::new(settings),
        clef: clef.clone(),
    };

    let service = InferenceService::from_engine(api::RocketEngine::new(ctx.clone()))
        .with_limits(server_limits(family));
    let api_state = ApiState::new(service);
    let mut app = api_router(api_state);

    // Native routes the canonical router does not own. They use the same
    // model lock/timing path as the adapter.
    let mut native: Router<ServerCtx> = Router::new();
    if capabilities.chat {
        // Ollama clients probe the root for a running server.
        native = native.route("/", get(|| async { "Ollama is running" }));
    }
    if capabilities.multimodal {
        native = native.route("/embed", post(multimodal::embed));
    }
    let native = native
        .with_state(ctx.clone())
        .layer(DefaultBodyLimit::max(MEDIA_BODY_LIMIT));
    app = app.merge(native);

    // Outermost layer (added last), so every route and fallback is covered.
    let app = if telemetry::enabled() {
        app.layer(middleware::from_fn_with_state(
            ctx.clone(),
            telemetry::trace_http,
        ))
    } else {
        app
    };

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

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode, header};
    use inference_api::service::InferenceService;
    use inference_api::testkit::FakeEngine;
    use tower::ServiceExt;

    /// The same composition `serve` builds: the canonical router plus the
    /// native routes, with a deterministic fake engine.
    fn app() -> Router {
        let service = InferenceService::from_engine(FakeEngine::new("fake-model"));
        let app = api_router(ApiState::new(service));
        app.merge(Router::new().route("/", get(|| async { "Ollama is running" })))
    }

    fn post(uri: &str, body: &str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    async fn json(response: axum::response::Response) -> serde_json::Value {
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn the_canonical_router_serves_health_models_and_the_native_root() {
        let response = app()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let response = app()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let value = json(response).await;
        assert_eq!(value["data"][0]["id"], "fake-model");

        let response = app()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(&bytes[..], b"Ollama is running");
    }

    #[tokio::test]
    async fn chat_and_embeddings_require_the_model_field() {
        for (uri, body) in [
            ("/v1/embeddings", r#"{"input":"hi"}"#),
            (
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            ),
        ] {
            let response = app().oneshot(post(uri, body)).await.unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{uri}");
        }

        let response = app()
            .oneshot(post(
                "/v1/embeddings",
                r#"{"model":"fake-model","input":"hi"}"#,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let value = json(response).await;
        assert_eq!(value["data"].as_array().unwrap().len(), 1);

        let response = app()
            .oneshot(post(
                "/v1/chat/completions",
                r#"{"model":"fake-model","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let value = json(response).await;
        assert_eq!(value["choices"][0]["message"]["content"], "hello world");
    }

    #[tokio::test]
    async fn streaming_chat_returns_sse() {
        let response = app()
            .oneshot(post(
                "/v1/chat/completions",
                r#"{"model":"fake-model","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/event-stream"
        );
    }
}
