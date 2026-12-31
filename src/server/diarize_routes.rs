//! `/hark/v1/diarize`, its sessions and `/hark/v1/embed`. Errors are 400, or 403 (path), 413 and 429 (uploads), 500.

use axum::Json;
use axum::body::{Body, to_bytes};
use axum::extract::multipart::{Multipart, MultipartRejection};
use axum::extract::{FromRequest, Path, Request, State};
use axum::http::header;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use super::{ApiError, AppState};
use crate::audio::{self, AudioError, DecodeLimits};
use crate::diarize::{self, DiarError};
use crate::jobs;

/// Largest `/audio` body (about 33 minutes of PCM16).
const MAX_AUDIO_BYTES: usize = 64 * 1024 * 1024;
const MAX_JSON_BYTES: usize = 4096;
const MAX_PATH_BODY: usize = 16 * 1024;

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
                let _permit = state
                    .uploads
                    .clone()
                    .try_acquire_owned()
                    .map_err(|_| super::too_many_uploads())?;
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

enum Input {
    Upload(axum::body::Bytes),
    Path(String),
}

fn no_input() -> ApiError {
    ApiError::invalid(
        "file",
        "invalid_request",
        "send multipart/form-data with a `file` field, or application/json with a `path`",
    )
}

fn embeddings_value(text: &str) -> Result<bool, ApiError> {
    match text.trim().to_ascii_lowercase().as_str() {
        "true" => Ok(true),
        "false" | "" => Ok(false),
        _ => Err(ApiError::invalid(
            "x_embeddings",
            "invalid_value",
            "x_embeddings must be true or false",
        )),
    }
}

async fn read_input(state: &AppState, req: Request) -> Result<(Input, bool), ApiError> {
    let ctype = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ctype.starts_with("multipart/form-data") {
        let mut mp = axum::extract::Multipart::from_request(req, state)
            .await
            .map_err(|e| {
                bad_form(format!(
                    "expected a multipart/form-data body: {}",
                    e.body_text()
                ))
            })?;
        let (mut file, mut embeddings) = (None, false);
        while let Some(field) = mp.next_field().await.map_err(super::multipart_error)? {
            match field.name() {
                Some("file") => {
                    let _permit = state
                        .uploads
                        .clone()
                        .try_acquire_owned()
                        .map_err(|_| super::too_many_uploads())?;
                    file = Some(field.bytes().await.map_err(super::multipart_error)?);
                }
                Some("x_embeddings") => {
                    let text = field.text().await.map_err(super::multipart_error)?;
                    embeddings = embeddings_value(&text)?;
                }
                _ => {}
            }
        }
        Ok((Input::Upload(file.ok_or_else(no_input)?), embeddings))
    } else if ctype.starts_with("application/json") {
        let body = to_bytes(req.into_body(), MAX_PATH_BODY)
            .await
            .map_err(|_| {
                ApiError::invalid("path", "invalid_value", "the JSON body is too large")
            })?;
        let v: Value = serde_json::from_slice(&body).map_err(|e| {
            ApiError::invalid("path", "invalid_value", format!("invalid JSON: {e}"))
        })?;
        let embeddings = match &v["x_embeddings"] {
            Value::Null => false,
            Value::Bool(b) => *b,
            _ => return Err(embeddings_value("?").unwrap_err()),
        };
        match v["path"].as_str() {
            Some(p) => Ok((Input::Path(p.to_string()), embeddings)),
            None => Err(no_input()),
        }
    } else {
        Err(no_input())
    }
}

/// `POST /hark/v1/diarize`: turns for one whole file, and voiceprints when asked.
pub(super) async fn file(
    State(state): State<AppState>,
    req: Request,
) -> Result<Json<Value>, ApiError> {
    if !state.diarizer.enabled() {
        return Err(diarize::file_disabled().into());
    }
    let (input, x_embeddings) = read_input(&state, req).await?;
    state.diarizer.file_ready(x_embeddings)?;
    let max_secs = state.config.diarization.max_audio_secs;
    let limits = DecodeLimits {
        ffmpeg_timeout: Duration::from_secs(state.config.server.ffmpeg_timeout_secs),
        max_secs,
    };
    let path = match &input {
        Input::Path(raw) => {
            let (raw, roots) = (raw.clone(), state.jobs.path_roots().to_vec());
            let resolved =
                tokio::task::spawn_blocking(move || jobs::resolve_job_path(&raw, &roots))
                    .await
                    .map_err(super::internal)?;
            Some(resolved.ok_or_else(super::job_routes::path_not_allowed)?)
        }
        Input::Upload(_) => None,
    };
    let samples = tokio::task::spawn_blocking(move || match (input, path) {
        (_, Some(p)) => audio::decode_file(&p, &limits, &AtomicBool::new(false)),
        (Input::Upload(bytes), None) => audio::decode(&bytes, &limits),
        (Input::Path(_), None) => Err(AudioError::Unsupported),
    })
    .await
    .map_err(super::internal)?
    .map_err(|e| match e {
        AudioError::TooLong(_) => ApiError::invalid(
            "file",
            "audio_too_long",
            format!("the audio is longer than diarization.max_audio_secs ({max_secs} s)"),
        ),
        e => super::audio_error(e),
    })?;
    let status = state.engine.status();
    let out = state
        .diarizer
        .diarize_file(Arc::new(samples), x_embeddings, &status)
        .await?;
    Ok(Json(out))
}
