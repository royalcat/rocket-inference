//! HTTP error plumbing shared by the native routes.
//!
//! Compute errors carry only a status and a message; the canonical
//! `inference_api` adapter maps them with [`to_api`], and the native `/embed`
//! route renders the OpenAI shape through [`ApiError`]'s `IntoResponse`.
//! Panics inside a forward are contained and mapped to errors (hard NPU device
//! failures still log + exit for a clean supervisor restart).

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::json;

use crate::util::http::panic_message;

/// A status + message, independent of the API flavor.
#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub message: String,
}

impl ApiError {
    pub fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, message)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = self.status;
        let error_type = if status.is_server_error() {
            "server_error"
        } else {
            "invalid_request_error"
        };
        (
            status,
            Json(json!({"error": {"message": self.message, "type": error_type}})),
        )
            .into_response()
    }
}

/// Map a local error onto the canonical API error, preserving the HTTP status
/// (the crate's `ErrorKind` would otherwise pick its own default for 422/503).
pub(crate) fn to_api(error: ApiError) -> inference_api::ApiError {
    use inference_api::ErrorKind;
    let status = error.status.as_u16();
    let kind = match status {
        400 | 422 => ErrorKind::InvalidRequest,
        401 => ErrorKind::Authentication,
        403 => ErrorKind::PermissionDenied,
        404 => ErrorKind::NotFound,
        429 => ErrorKind::RateLimit,
        499 => ErrorKind::Cancelled,
        501 => ErrorKind::Unsupported,
        502 => ErrorKind::Upstream,
        503 => ErrorKind::Overloaded,
        504 => ErrorKind::Timeout,
        _ => ErrorKind::Internal,
    };
    inference_api::ApiError::new(kind, error.message).with_status(status)
}

/// Run a blocking compute closure on a worker thread, converting panics and
/// join failures into HTTP errors. Every forward goes through this so a panic
/// (e.g. an NPU allocation failure) becomes a response instead of poisoning the
/// model lock and killing every later request.
pub async fn blocking<T, F>(f: F) -> Result<T, ApiError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, ApiError> + Send + 'static,
{
    let parent_span = tracing::Span::current();
    match tokio::task::spawn_blocking(move || parent_span.in_scope(|| catch_compute(f))).await {
        Ok(result) => result,
        Err(e) => Err(ApiError::internal(format!("worker: {e}"))),
    }
}

pub fn catch_compute<T>(f: impl FnOnce() -> Result<T, ApiError>) -> Result<T, ApiError> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(payload) => Err(panic_to_api(payload)),
    }
}

fn panic_to_api(payload: Box<dyn Any + Send>) -> ApiError {
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    if let Some(failure) = payload.downcast_ref::<crate::rocket::OpFailure>() {
        let rc = failure.error.rc;
        let detail = format!(
            "{} failed (rc={rc}, m={} k={} n={})",
            failure.error.op, failure.m, failure.k, failure.n
        );
        if rc == -3 {
            return ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("NPU out of memory: {detail}; retry the request"),
            );
        }
        if rc == -1 || rc == -2 {
            return ApiError::internal(format!("NPU error: {detail}"));
        }
        eprintln!("fatal NPU failure: {detail}; exiting for a clean restart");
        std::process::exit(1);
    }
    ApiError::internal(format!("internal error: {}", panic_message(&*payload)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catch_compute_turns_panics_into_server_errors() {
        let err = catch_compute::<()>(|| panic!("boom")).unwrap_err();
        assert_eq!(err.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(
            err.message.contains("boom"),
            "message was {:?}",
            err.message
        );

        let ok = catch_compute(|| Ok::<_, ApiError>(3)).unwrap();
        assert_eq!(ok, 3);
    }

    #[test]
    fn catch_compute_keeps_handler_errors() {
        let err = catch_compute::<()>(|| Err(ApiError::bad_request("bad input"))).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.message, "bad input");
    }

    #[test]
    fn to_api_keeps_the_status() {
        let error = to_api(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid questions",
        ));
        assert_eq!(error.status, 422);
        assert_eq!(error.kind, inference_api::ErrorKind::InvalidRequest);

        let error = to_api(ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "busy"));
        assert_eq!(error.status, 503);
        assert_eq!(error.kind, inference_api::ErrorKind::Overloaded);
    }
}
