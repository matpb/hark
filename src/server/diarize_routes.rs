//! `/hark/v1/diarize/sessions` and `/hark/v1/embed`: live speaker turns and voiceprints. Every error is a 400.

use axum::Json;
use axum::body::{Body, to_bytes};
use axum::extract::multipart::{Multipart, MultipartRejection};
use axum::extract::{Path, State};
use serde_json::{Value, json};

use super::{ApiError, AppState};
use crate::audio::{self, DecodeLimits};
use crate::diarize::{self, DiarError};

/// Largest `/audio` body (about 33 minutes of PCM16).
const MAX_AUDIO_BYTES: usize = 64 * 1024 * 1024;
const MAX_JSON_BYTES: usize = 4096;

impl From<DiarError> for ApiError {
    fn from(e: DiarError) -> ApiError {
        ApiError::invalid(e.param, e.code, e.message)
    }
}

/// `{"x_embeddings": bool}`; no body or no key means false.
async fn embeddings_flag(body: Body) -> Result<bool, ApiError> {
    let bytes = to_bytes(body, MAX_JSON_BYTES).await.map_err(|_| {
        ApiError::invalid(
            "x_embeddings",
            "invalid_value",
            "the JSON body is too large",
        )
    })?;
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(false);
    }
    let v: Value = serde_json::from_slice(&bytes).map_err(|e| {
        ApiError::invalid(
            "x_embeddings",
            "invalid_value",
            format!("invalid JSON: {e}"),
        )
    })?;
    match &v["x_embeddings"] {
        Value::Null => Ok(false),
        Value::Bool(b) => Ok(*b),
        _ => Err(ApiError::invalid(
            "x_embeddings",
            "invalid_value",
            "x_embeddings must be true or false",
        )),
    }
}

pub(super) async fn open(
    State(state): State<AppState>,
    body: Body,
) -> Result<Json<Value>, ApiError> {
    if !state.diarizer.enabled() {
        return Err(diarize::disabled().into());
    }
    let x_embeddings = embeddings_flag(body).await?;
    let status = state.engine.status();
    let info = state.diarizer.open(x_embeddings, &status).await?;
    Ok(Json(json!({
        "id": info.id,
        "device": info.device,
        "slots_max": diarize::SLOTS_MAX,
        "voiceprint_model": info.voiceprint_model,
    })))
}

pub(super) async fn audio(
    State(state): State<AppState>,
    Path(id): Path<String>,
    body: Body,
) -> Result<Json<Value>, ApiError> {
    if !state.diarizer.enabled() {
        return Err(diarize::disabled().into());
    }
    let bytes = to_bytes(body, MAX_AUDIO_BYTES)
        .await
        .map_err(|_| DiarError {
            param: "x_diarize_session",
            code: "bad_audio",
            message: "the audio body could not be read or is too large".into(),
        })?;
    Ok(Json(state.diarizer.audio(&id, &bytes).await?))
}

pub(super) async fn patch(
    State(state): State<AppState>,
    Path(id): Path<String>,
    body: Body,
) -> Result<Json<Value>, ApiError> {
    if !state.diarizer.enabled() {
        return Err(diarize::disabled().into());
    }
    let on = embeddings_flag(body).await?;
    Ok(Json(state.diarizer.patch(&id, on).await?))
}

pub(super) async fn close(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    Ok(Json(state.diarizer.close(&id).await?))
}

fn bad_form(message: impl Into<String>) -> ApiError {
    ApiError::invalid("file", "invalid_multipart", message)
}

pub(super) async fn embed(
    State(state): State<AppState>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Json<Value>, ApiError> {
    state.diarizer.embed_ready()?;
    let mut multipart = multipart.map_err(|e| {
        bad_form(format!(
            "expected a multipart/form-data body: {}",
            e.body_text()
        ))
    })?;
    let mut file = None;
    let mut turns = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| bad_form(format!("malformed multipart body: {}", e.body_text())))?
    {
        match field.name() {
            Some("file") => {
                file =
                    Some(field.bytes().await.map_err(|e| {
                        bad_form(format!("cannot read the file: {}", e.body_text()))
                    })?);
            }
            Some("turns") => {
                turns = Some(
                    field
                        .text()
                        .await
                        .map_err(|e| bad_form(format!("cannot read turns: {}", e.body_text())))?,
                );
            }
            _ => {}
        }
    }
    let file = file.ok_or_else(|| bad_form("the `file` field is required"))?;
    let turns = turns.ok_or_else(|| {
        ApiError::invalid("turns", "missing_field", "the `turns` field is required")
    })?;
    let turns =
        diarize::parse_turns(&turns).map_err(|m| ApiError::invalid("turns", "invalid_value", m))?;
    let limits = DecodeLimits {
        ffmpeg_timeout: std::time::Duration::from_secs(state.config.server.ffmpeg_timeout_secs),
        max_secs: state.config.server.sync_max_audio_secs,
    };
    let diarizer = state.diarizer.clone();
    let out = tokio::task::spawn_blocking(move || {
        let samples = audio::decode(&file, &limits)
            .map_err(|e| ApiError::invalid("file", "invalid_audio", e.to_string()))?;
        diarizer
            .embed_blocking(&samples, &turns)
            .map_err(ApiError::from)
    })
    .await
    .map_err(super::internal)??;
    Ok(Json(out))
}
