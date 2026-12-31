//! App state, the router, the model list, health and status.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::StatusCode;
use axum::middleware;
use axum::routing::{delete, get, post};
use serde::Serialize;
use serde_json::json;

use crate::config::Config;
use crate::engine::Transcriber;
use crate::jobs::JobManager;
use crate::models::{ModelInfo, OPENAI_ALIAS, Registry};
use crate::vocabulary::VocabularyStore;

mod admin_routes;
mod diarize_routes;
mod error;
mod form;
mod host_guard;
mod job_routes;
mod shutdown;
mod transcriptions;

pub use shutdown::{Shutdown, bind, serve_on};

use error::{
    ApiError, audio_error, client_error, engine_error, internal, internal_with, multipart_error,
};
use form::{
    Form, Format, ParsedRequest, parse_format, parse_x_diarize, read_form, refuse_embeddings,
    too_many_uploads, validate, validate_fields, validate_granularities,
};
use host_guard::{guard, guard_state};
use transcriptions::{render, speaker_error, transcriptions};

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<Config>,
    pub registry: Arc<Registry>,
    pub engine: Arc<dyn Transcriber>,
    pub vocabulary: Arc<VocabularyStore>,
    pub jobs: Arc<JobManager>,
    pub diarizer: Arc<crate::diarize::Diarizer>,
    uploads: Arc<tokio::sync::Semaphore>,
    admin: Arc<admin_routes::ModelLocks>,
}

impl AppState {
    pub fn new(
        config: Arc<Config>,
        registry: Arc<Registry>,
        engine: Arc<dyn Transcriber>,
        vocabulary: Arc<VocabularyStore>,
        jobs: Arc<JobManager>,
    ) -> AppState {
        let uploads = Arc::new(tokio::sync::Semaphore::new(
            config.server.max_concurrent_uploads,
        ));
        let diarizer = jobs.diarizer().unwrap_or_else(|| {
            Arc::new(crate::diarize::Diarizer::new(
                config.clone(),
                registry.clone(),
            ))
        });
        AppState {
            config,
            registry,
            diarizer,
            engine,
            vocabulary,
            jobs,
            uploads,
            admin: Arc::default(),
        }
    }
}

pub fn router(state: AppState) -> Router {
    let limit = (state.config.server.max_upload_mb as usize).saturating_mul(1024 * 1024);
    Router::new()
        .route(
            "/v1/audio/transcriptions",
            post(transcriptions).layer(DefaultBodyLimit::max(limit)),
        )
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(get_model))
        .route("/health", get(health))
        .route("/hark/v1/status", get(status))
        .route("/hark/v1/models", get(admin_routes::catalog))
        .route(
            "/hark/v1/models/pull",
            post(admin_routes::pull).layer(DefaultBodyLimit::max(admin_routes::MAX_BODY)),
        )
        .route("/hark/v1/models/{id}/load", post(admin_routes::load))
        .route("/hark/v1/models/{id}/unload", post(admin_routes::unload))
        .route("/hark/v1/models/{id}", delete(admin_routes::remove))
        .route(
            "/hark/v1/jobs",
            post(job_routes::submit)
                .layer(DefaultBodyLimit::max(limit))
                .get(job_routes::list),
        )
        .route(
            "/hark/v1/jobs/{id}",
            get(job_routes::get_job).delete(job_routes::remove),
        )
        .route("/hark/v1/jobs/{id}/result", get(job_routes::result))
        .route("/hark/v1/diarize/sessions", post(diarize_routes::open))
        .route(
            "/hark/v1/diarize/sessions/{id}/audio",
            post(diarize_routes::audio),
        )
        .route(
            "/hark/v1/diarize/sessions/{id}",
            axum::routing::patch(diarize_routes::patch).delete(diarize_routes::close),
        )
        .route(
            "/hark/v1/diarize",
            post(diarize_routes::file).layer(DefaultBodyLimit::max(limit)),
        )
        .route(
            "/hark/v1/embed",
            post(diarize_routes::embed).layer(DefaultBodyLimit::max(limit)),
        )
        .fallback(not_found)
        .layer(middleware::from_fn_with_state(guard_state(&state), guard))
        .with_state(state)
}

async fn not_found() -> ApiError {
    ApiError::new(
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        "not_found",
        "unknown route".into(),
    )
}

async fn status(State(state): State<AppState>) -> Json<serde_json::Value> {
    let mut v = serde_json::to_value(state.engine.status()).unwrap_or_default();
    let (queued, running) = state.jobs.counts();
    v["jobs"] = json!({"queued": queued, "running": running});
    v["default_model"] = json!(default_model_id(&state));
    v["diarization"] = state.diarizer.status_json();
    v["default_model_state"] = json!(state.engine.default_model_state());
    v["cohere"] = json!(state.engine.cohere());
    Json(v)
}

/// The catalog id `whisper-1` resolves to. An unknown or non-transcription target does not
/// resolve, so the configured default name is reported instead.
fn default_model_id(state: &AppState) -> &str {
    state
        .registry
        .resolve(OPENAI_ALIAS)
        .map_or(state.config.engine.default_model.as_str(), |entry| entry.id)
}

async fn health(State(state): State<AppState>) -> Json<serde_json::Value> {
    let degraded = state.engine.status().degraded;
    Json(json!({
        "status": if degraded { "degraded" } else { "ok" },
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

#[derive(Serialize)]
struct ModelObject {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
}

impl From<ModelInfo> for ModelObject {
    fn from(m: ModelInfo) -> Self {
        ModelObject {
            id: m.id,
            object: "model",
            created: m.created,
            owned_by: "hark",
        }
    }
}

async fn list_models(State(state): State<AppState>) -> Json<serde_json::Value> {
    let data: Vec<ModelObject> = state.registry.list().into_iter().map(Into::into).collect();
    Json(json!({"object": "list", "data": data}))
}

async fn get_model(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<ModelObject>, ApiError> {
    let info = state
        .registry
        .model_info(&id)
        .map_err(|e| ApiError::model(e, "model"))?;
    Ok(Json(info.into()))
}

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn new_request_id() -> String {
    let n = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0);
    format!("req_{:x}{:04x}", t, n & 0xffff)
}

#[cfg(test)]
mod tests;
