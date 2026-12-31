//! The `/v1/audio/transcriptions` handler and its response.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::extract::multipart::{Multipart, MultipartRejection};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::json;

use super::{
    ApiError, AppState, Format, audio_error, client_error, engine_error, internal_with,
    new_request_id, read_form, validate,
};
use crate::audio::{self, DecodeLimits, SAMPLE_RATE};
use crate::engine::{MIN_SAMPLES, ModelRef, TranscribeRequest};
use crate::format;
use crate::format::Spoken;
use crate::models::Family;
use crate::pipeline::Transcription;
use crate::speaker_join::Turn;

#[derive(Default)]
struct Meta {
    model: String,
    lane: &'static str,
    audio_secs: f64,
    queue_wait_secs: f64,
}

pub(super) async fn transcriptions(
    State(state): State<AppState>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Response {
    let started = Instant::now();
    let id = new_request_id();
    let mut meta = Meta::default();
    let result = transcribe(&state, &id, multipart, &mut meta).await;
    let wall = started.elapsed().as_secs_f64();
    let rtf = if meta.audio_secs > 0.0 {
        wall / meta.audio_secs
    } else {
        0.0
    };
    let outcome = match &result {
        Ok(_) => "ok",
        Err(e) => e.code(),
    };
    tracing::info!(
        request_id = %id,
        lane = meta.lane,
        model = ?meta.model,
        audio_secs = format_args!("{:.2}", meta.audio_secs),
        queue_wait_secs = format_args!("{:.3}", meta.queue_wait_secs),
        wall_secs = format_args!("{:.3}", wall),
        rtf = format_args!("{:.3}", rtf),
        outcome,
        "transcription request"
    );
    let mut resp = match result {
        Ok(r) => r,
        Err(e) => e.into_response(),
    };
    if let Ok(v) = HeaderValue::from_str(&id) {
        resp.headers_mut().insert("x-request-id", v);
    }
    resp
}

async fn transcribe(
    state: &AppState,
    id: &str,
    multipart: Result<Multipart, MultipartRejection>,
    meta: &mut Meta,
) -> Result<Response, ApiError> {
    let multipart = multipart.map_err(|e| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_multipart",
            format!("expected a multipart/form-data body: {}", e.body_text()),
        )
    })?;
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_on_drop = CancelOnDrop(cancel.clone());
    let mut req = validate(read_form(multipart, state).await?)?;
    if let Some(param) = req.speakers {
        state
            .diarizer
            .file_ready(false)
            .map_err(|e| speaker_error(e, param))?;
    }
    req.opts.vocabulary = state
        .vocabulary
        .resolve(req.vocabulary.as_deref())
        .map_err(ApiError::from)?;
    req.opts.corrections = state.config.correction_rules();
    meta.model = req.model.clone();
    meta.lane = req.lane.as_str();
    let (entry, path) = state
        .registry
        .resolve_installed(&req.model)
        .map_err(|e| ApiError::model(e, "model"))?;
    // Refused here so that audio too short for the engine gets the same answer.
    state
        .engine
        .check_language(id, entry.id, req.opts.language.as_deref())
        .map_err(|e| client_error(e, id))?;

    let samples = decode_upload(state, id, req.audio).await?;
    let secs = samples.len() as f64 / SAMPLE_RATE as f64;
    meta.audio_secs = secs;

    let job = TranscribeRequest {
        id: id.to_string(),
        lane: req.lane,
        model: ModelRef { id: entry.id, path },
        audio: Arc::new(samples),
        opts: req.opts.clone(),
        cancel,
    };
    let (result, turns) = run_engine(state, id, job, req.speakers, entry.family).await?;
    meta.queue_wait_secs = result.queue_wait_secs;
    if state.config.server.log_text {
        tracing::debug!(request_id = %id, text = %result.text(), "transcript");
    }

    let spoken = req.speakers.map(|_| format::attribute(&result, &turns));
    let mut response = render(
        (req.format, req.opts.temperature, &req.granularities),
        &result,
        secs,
        spoken.as_ref().map(Option::as_ref),
    );
    response
        .headers_mut()
        .insert("x-hark-model", HeaderValue::from_static(entry.id));
    Ok(response)
}

/// Decodes the upload within the sync limits, off the async threads.
async fn decode_upload(state: &AppState, id: &str, bytes: Bytes) -> Result<Vec<f32>, ApiError> {
    let limits = DecodeLimits {
        ffmpeg_timeout: Duration::from_secs(state.config.server.ffmpeg_timeout_secs),
        max_secs: state.config.server.sync_max_audio_secs,
    };
    tokio::task::spawn_blocking(move || audio::decode(&bytes, &limits))
        .await
        .map_err(|e| internal_with(e, id))?
        .map_err(audio_error)
}

/// Runs the engine on `job`, with the speaker pass beside it when `speakers` asked for one.
/// Audio too short for the engine gives an empty transcript.
async fn run_engine(
    state: &AppState,
    id: &str,
    job: TranscribeRequest,
    speakers: Option<&'static str>,
    family: Family,
) -> Result<(Transcription, Vec<Turn>), ApiError> {
    let mut turns: Vec<Turn> = Vec::new();
    let result: Transcription = if job.audio.len() < MIN_SAMPLES {
        Transcription {
            language: job.opts.language.clone(),
            ..Default::default()
        }
    } else {
        let diar = speakers.map(|param| {
            let diarizer = state.diarizer.clone();
            let samples = job.audio.clone();
            let status = state.engine.status();
            AbortOnDrop(tokio::spawn(async move {
                diarizer
                    .diarize_slots(samples, &status)
                    .await
                    .map_err(|e| speaker_error(e, param))
            }))
        });
        let engine = state.engine.clone();
        let out = tokio::task::spawn_blocking(move || {
            let out = engine.run(&job);
            drop(job);
            crate::scheduler::trim_heap();
            out
        })
        .await
        .map_err(|e| internal_with(e, id))?
        // The engine has already logged a failed Cohere request.
        .map_err(|e| match family {
            Family::Cohere => client_error(e, id),
            Family::Whisper => engine_error(e, id),
        })?;
        if let Some(mut diar) = diar {
            let slots = (&mut diar.0).await.map_err(|e| internal_with(e, id))??;
            turns = slots.turns;
        }
        out
    };
    Ok((result, turns))
}

/// A transcription response. `speakers` is `None` when none were asked for and `Some(None)` for "no speech";
/// `diarized_json` always asks for them.
pub(super) fn render(
    (format, temperature, granularities): (Format, f32, &[String]),
    result: &Transcription,
    secs: f64,
    speakers: Option<Option<&Spoken>>,
) -> Response {
    let spoken = speakers.flatten();
    let text = || spoken.map_or_else(|| result.text(), format::render_text_speakers);
    match format {
        Format::DiarizedJson => Json(format::diarized_json(result, secs, spoken)).into_response(),
        Format::VerboseJson if speakers.is_some() => Json(format::verbose_json_speakers(
            result,
            secs,
            temperature,
            granularities,
            spoken,
        ))
        .into_response(),
        Format::VerboseJson => Json(format::verbose_json(
            result,
            secs,
            temperature,
            granularities,
        ))
        .into_response(),
        Format::Json => Json(json!({
            "text": text(),
            "usage": {"type": "duration", "seconds": secs},
        }))
        .into_response(),
        Format::Text => plain(text()),
        Format::Srt => plain(spoken.map_or_else(
            || format::render_srt(&result.segments),
            format::render_srt_speakers,
        )),
        Format::Vtt => plain(spoken.map_or_else(
            || format::render_vtt(&result.segments),
            format::render_vtt_speakers,
        )),
    }
}

/// A diarization failure on the transcription route names the field that asked for speakers.
pub(super) fn speaker_error(e: crate::diarize::DiarError, param: &'static str) -> ApiError {
    ApiError::invalid(param, e.code, e.message)
}

/// Aborts the task when dropped, so a pass still queued for the helper does not outlive a failed request.
struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Dropped with the handler future when the client disconnects; tells the engine to stop.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn plain(body: String) -> Response {
    ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], body).into_response()
}
