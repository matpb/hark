//! The OpenAI error envelope and the mapping of every failure onto it.

use axum::Json;
use axum::extract::multipart::MultipartError;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::json;

use super::new_request_id;
use crate::audio::AudioError;
use crate::engine::EngineError;
use crate::models::ModelError;
use crate::redact::{strip_any_path, strip_paths};
use crate::vocabulary::{KeywordError, VocabularyError};

#[derive(Debug)]
pub struct ApiError {
    pub(super) status: StatusCode,
    pub(super) kind: &'static str,
    pub(super) message: String,
    pub(super) param: Option<&'static str>,
    pub(super) code: &'static str,
    pub(super) retry_after: Option<u64>,
}

impl ApiError {
    pub(super) fn invalid(
        param: &'static str,
        code: &'static str,
        message: impl Into<String>,
    ) -> ApiError {
        ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message: message.into(),
            param: Some(param),
            code,
            retry_after: None,
        }
    }

    pub(super) fn new(
        status: StatusCode,
        kind: &'static str,
        code: &'static str,
        message: String,
    ) -> ApiError {
        ApiError {
            status,
            kind,
            message,
            param: None,
            code,
            retry_after: None,
        }
    }

    pub(super) fn model(e: ModelError, param: &'static str) -> ApiError {
        ApiError {
            status: StatusCode::NOT_FOUND,
            kind: "invalid_request_error",
            message: e.to_string(),
            param: Some(param),
            code: "model_not_found",
            retry_after: None,
        }
    }

    pub(super) fn code(&self) -> &'static str {
        self.code
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({"error": {
            "message": self.message,
            "type": self.kind,
            "param": self.param,
            "code": self.code,
        }});
        let mut resp = (self.status, Json(body)).into_response();
        if let Some(secs) = self.retry_after {
            resp.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from(secs));
        }
        resp
    }
}

pub(super) fn multipart_error(e: MultipartError) -> ApiError {
    if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            "file_too_large",
            "the upload exceeds server.max_upload_mb".into(),
        );
    }
    ApiError::new(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "invalid_multipart",
        format!("malformed multipart body: {}", e.body_text()),
    )
}

pub(super) fn audio_error(e: AudioError) -> ApiError {
    let message = strip_any_path(e.to_string());
    match e {
        AudioError::TooLong(_) => ApiError {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            kind: "invalid_request_error",
            message: format!("{message}; submit long audio through the jobs API (/hark/v1/jobs)"),
            param: Some("file"),
            code: "audio_too_long",
            retry_after: None,
        },
        AudioError::FfmpegMissing(_) => ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "ffmpeg_unavailable",
            message,
        ),
        _ => ApiError::invalid("file", "invalid_audio", message),
    }
}

impl From<VocabularyError> for ApiError {
    fn from(e: VocabularyError) -> Self {
        ApiError::invalid("x_vocabulary", "invalid_value", e.to_string())
    }
}

impl From<KeywordError> for ApiError {
    fn from(e: KeywordError) -> Self {
        let code = match e {
            KeywordError::TooMany => "too_many_keywords",
            _ => "invalid_value",
        };
        ApiError::invalid("keywords", code, e.to_string())
    }
}

/// Client-safe error for an engine failure; the detail goes to the log under `request_id`.
pub(super) fn engine_error(e: EngineError, request_id: &str) -> ApiError {
    match &e {
        EngineError::Load(detail) => {
            tracing::warn!(request_id, detail = %strip_paths(detail), "model could not be loaded");
        }
        EngineError::Unavailable { .. } => {
            tracing::warn!(request_id, detail = %e, "model could not be loaded");
        }
        EngineError::NoGpuMemory { .. } => {
            tracing::warn!(request_id, detail = %e, "no GPU memory for the model");
        }
        EngineError::Run(detail) => {
            tracing::warn!(request_id, detail = %strip_paths(detail), "transcription failed");
        }
        _ => {}
    }
    client_error(e, request_id)
}

/// `engine_error` without the log line, for a failure that is logged already.
pub(super) fn client_error(e: EngineError, request_id: &str) -> ApiError {
    match e {
        EngineError::Load(_) => ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "model_unavailable",
            format!("model could not be loaded (request {request_id})"),
        ),
        EngineError::Unavailable { .. } => ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "model_unavailable",
            format!("{e} (request {request_id})"),
        ),
        EngineError::Crashed { .. } => ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "model_crashed",
            e.to_string(),
        ),
        EngineError::Busy { retry_after_secs } => ApiError {
            status: StatusCode::TOO_MANY_REQUESTS,
            kind: "rate_limit_error",
            message: e.to_string(),
            param: None,
            code: "rate_limit_exceeded",
            retry_after: Some(retry_after_secs),
        },
        EngineError::ModelBusy(_) => ApiError::new(
            StatusCode::CONFLICT,
            "invalid_request_error",
            "model_busy",
            e.to_string(),
        ),
        EngineError::Cancelled => ApiError::new(
            StatusCode::from_u16(499).unwrap_or(StatusCode::BAD_REQUEST),
            "invalid_request_error",
            "request_cancelled",
            e.to_string(),
        ),
        EngineError::KeywordsTooLong { .. } => {
            ApiError::invalid("keywords", "keywords_too_long", e.to_string())
        }
        EngineError::UnsupportedLanguage { .. } => {
            ApiError::invalid("language", "unsupported_language", e.to_string())
        }
        EngineError::NoGpuMemory { .. } => ApiError {
            retry_after: Some(30),
            ..ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "insufficient_gpu_memory",
                e.to_string(),
            )
        },
        EngineError::Run(detail) => ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "transcription_failed",
            format!("transcription failed: {}", strip_paths(&detail)),
        ),
    }
}

/// A failed or panicked blocking task: the client gets a generic message and a request id, the log the detail.
pub(super) fn internal(e: tokio::task::JoinError) -> ApiError {
    internal_with(e, &new_request_id())
}

pub(super) fn internal_with(e: tokio::task::JoinError, request_id: &str) -> ApiError {
    tracing::warn!(request_id, detail = %strip_paths(&e.to_string()), "internal error");
    ApiError::new(
        StatusCode::INTERNAL_SERVER_ERROR,
        "server_error",
        "internal_error",
        format!("internal error (request {request_id})"),
    )
}
