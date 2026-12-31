use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Bytes;
use axum::extract::multipart::{Multipart, MultipartError, MultipartRejection};
use axum::extract::{ConnectInfo, DefaultBodyLimit, Path, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, extract::multipart::Field};
use serde::Serialize;
use serde_json::json;

use crate::audio::{self, AudioError, DecodeLimits, SAMPLE_RATE};
use crate::auth::{self, ApiKey};
use crate::config::Config;
use crate::engine::{
    DecodeOptions, EngineError, MIN_SAMPLES, ModelRef, TranscribeRequest, Transcriber,
    is_valid_language,
};
use crate::format;
use crate::format::Spoken;
use crate::jobs::JobManager;
use crate::models::{Family, ModelError, ModelInfo, OPENAI_ALIAS, Registry};
use crate::pipeline::Transcription;
use crate::scheduler::Lane;
use crate::speaker_join::Turn;
use crate::vocabulary::{
    KeywordError, MAX_KEYWORDS, VocabularyError, VocabularyStore, request_keywords,
};

mod admin_routes;
mod diarize_routes;
mod job_routes;

const MAX_TEXT_FIELD_BYTES: usize = 64 * 1024;
/// Most multipart fields one request may carry; the real API has about a dozen.
const MAX_FORM_FIELDS: usize = 64;
const MAX_MODEL_FIELD_CHARS: usize = 128;
const MAX_GRANULARITIES: usize = 8;
/// How long running interactive requests get to finish after SIGTERM.
const DRAIN_SECS: u64 = 30;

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

#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    kind: &'static str,
    message: String,
    param: Option<&'static str>,
    code: &'static str,
    retry_after: Option<u64>,
}

impl ApiError {
    fn invalid(param: &'static str, code: &'static str, message: impl Into<String>) -> ApiError {
        ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message: message.into(),
            param: Some(param),
            code,
            retry_after: None,
        }
    }

    fn new(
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

    fn model(e: ModelError, param: &'static str) -> ApiError {
        ApiError {
            status: StatusCode::NOT_FOUND,
            kind: "invalid_request_error",
            message: e.to_string(),
            param: Some(param),
            code: "model_not_found",
            retry_after: None,
        }
    }

    fn code(&self) -> &'static str {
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

fn multipart_error(e: MultipartError) -> ApiError {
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

#[derive(Clone)]
struct Guard {
    key: Option<Arc<ApiKey>>,
    hosts: Arc<HostPolicy>,
}

/// `Host` values hark answers to: its own loopback names on its port, plus `server.allowed_hosts`.
#[derive(Debug)]
struct HostPolicy {
    allowed: Vec<String>,
}

impl HostPolicy {
    fn new(port: u16, extra: &[String]) -> HostPolicy {
        let mut allowed: Vec<String> = ["127.0.0.1", "localhost", "[::1]"]
            .iter()
            .map(|h| format!("{h}:{port}"))
            .collect();
        if port == 80 {
            allowed.extend(["127.0.0.1", "localhost", "[::1]"].map(String::from));
        }
        allowed.extend(extra.iter().map(|h| h.to_ascii_lowercase()));
        HostPolicy { allowed }
    }

    fn allows(&self, host: &str) -> bool {
        let host = host.to_ascii_lowercase();
        self.allowed.contains(&host)
    }
}

/// An unreadable key file fails closed: the daemon refuses to start on it, and a router built
/// anyway accepts no key at all.
fn guard_state(state: &AppState) -> Guard {
    let key = match auth::load_key(&state.config.server.api_key_file) {
        Ok(k) => k.map(Arc::new),
        Err(e) => {
            tracing::error!(error = %e, "api key unusable; every authenticated route will answer 401");
            Some(Arc::new(ApiKey::unusable()))
        }
    };
    let port = state.config.listen_addr().map_or(8797, |a| a.port());
    Guard {
        key,
        hosts: Arc::new(HostPolicy::new(port, &state.config.server.allowed_hosts)),
    }
}

async fn not_found() -> ApiError {
    ApiError::new(
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        "not_found",
        "unknown route".into(),
    )
}

fn forbidden(code: &'static str, message: &str) -> Response {
    ApiError::new(
        StatusCode::FORBIDDEN,
        "invalid_request_error",
        code,
        message.into(),
    )
    .into_response()
}

/// Origin check, then the Host check (DNS rebinding), then the bearer key on every route but `/health`.
/// A request without a Host header (HTTP/1.0 tools) passes only from a loopback peer.
async fn guard(State(guard): State<Guard>, req: Request, next: Next) -> Response {
    if req.headers().contains_key(header::ORIGIN) {
        return forbidden(
            "origin_forbidden",
            "requests carrying an Origin header are refused",
        );
    }
    let host = req
        .headers()
        .get(header::HOST)
        .map(|v| v.to_str().unwrap_or("\u{fffd}").to_string())
        .or_else(|| req.uri().authority().map(|a| a.to_string()));
    let host_ok = match host {
        Some(h) => guard.hosts.allows(&h),
        None => req
            .extensions()
            .get::<ConnectInfo<std::net::SocketAddr>>()
            .is_none_or(|c| c.0.ip().is_loopback()),
    };
    if !host_ok {
        return forbidden(
            "host_forbidden",
            "the Host header is not one hark answers to; see server.allowed_hosts",
        );
    }
    if req.uri().path() != "/health"
        && let Some(key) = &guard.key
    {
        let presented = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(auth::bearer_token);
        if !presented.is_some_and(|t| key.matches(t)) {
            let mut resp = ApiError {
                status: StatusCode::UNAUTHORIZED,
                kind: "invalid_request_error",
                message: "missing or incorrect API key; send `Authorization: Bearer <key>`".into(),
                param: None,
                code: "invalid_api_key",
                retry_after: None,
            }
            .into_response();
            resp.headers_mut()
                .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
            return resp;
        }
    }
    next.run(req).await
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

#[derive(Default)]
struct Form {
    file: Option<Bytes>,
    model: Option<String>,
    language: Option<String>,
    prompt: Option<String>,
    response_format: Option<String>,
    temperature: Option<String>,
    granularities: Vec<String>,
    keywords: Vec<String>,
    x_priority: Option<String>,
    x_vad: Option<String>,
    x_vocabulary: Option<String>,
    x_diarize: Option<String>,
    /// Present on any value; only the jobs route refuses it.
    x_embeddings: Option<String>,
}

async fn text_field(field: &mut Field<'_>) -> Result<String, ApiError> {
    let name = field.name().unwrap_or("field").to_string();
    let mut buf = Vec::new();
    while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
        if buf.len() + chunk.len() > MAX_TEXT_FIELD_BYTES {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "field_too_large",
                format!("field `{name}` is too large"),
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    String::from_utf8(buf).map_err(|_| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_value",
            format!("field `{name}` is not valid UTF-8"),
        )
    })
}

fn too_many_uploads() -> ApiError {
    let mut e = ApiError::new(
        StatusCode::TOO_MANY_REQUESTS,
        "rate_limit_error",
        "too_many_uploads",
        "too many uploads are being received right now; retry shortly".into(),
    );
    e.retry_after = Some(1);
    e
}

/// Reads the multipart fields; the `file` body is read under an upload permit (429 when none is free).
async fn read_form(mut mp: Multipart, state: &AppState) -> Result<Form, ApiError> {
    let mut form = Form::default();
    let mut fields = 0usize;
    while let Some(mut field) = mp.next_field().await.map_err(multipart_error)? {
        let name = field.name().unwrap_or_default().to_string();
        if matches!(name.as_str(), "keywords[]" | "keywords") {
            if form.keywords.len() >= MAX_KEYWORDS {
                return Err(KeywordError::TooMany.into());
            }
            form.keywords.push(text_field(&mut field).await?);
            continue;
        }
        fields += 1;
        if fields > MAX_FORM_FIELDS {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "too_many_fields",
                format!("a request may carry at most {MAX_FORM_FIELDS} form fields"),
            ));
        }
        match name.as_str() {
            "file" => {
                let _permit = state
                    .uploads
                    .clone()
                    .try_acquire_owned()
                    .map_err(|_| too_many_uploads())?;
                form.file = Some(field.bytes().await.map_err(multipart_error)?);
            }
            "model" => form.model = Some(text_field(&mut field).await?),
            "language" => form.language = Some(text_field(&mut field).await?),
            "prompt" => form.prompt = Some(text_field(&mut field).await?),
            "response_format" => form.response_format = Some(text_field(&mut field).await?),
            "temperature" => form.temperature = Some(text_field(&mut field).await?),
            "timestamp_granularities[]" | "timestamp_granularities" => {
                form.granularities.push(text_field(&mut field).await?)
            }
            "x_priority" => form.x_priority = Some(text_field(&mut field).await?),
            "x_vad" => form.x_vad = Some(text_field(&mut field).await?),
            "x_vocabulary" => form.x_vocabulary = Some(text_field(&mut field).await?),
            "x_diarize" => form.x_diarize = Some(text_field(&mut field).await?),
            "x_embeddings" => form.x_embeddings = Some(text_field(&mut field).await?),
            // stream is accepted; unknown fields are ignored.
            _ => {}
        }
    }
    Ok(form)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Json,
    Text,
    Srt,
    Vtt,
    VerboseJson,
    DiarizedJson,
}

struct ParsedRequest {
    audio: Bytes,
    model: String,
    format: Format,
    granularities: Vec<String>,
    vocabulary: Option<String>,
    lane: Lane,
    opts: DecodeOptions,
    /// The param that asked for speakers: `x_diarize` or `response_format`; `None` when not asked.
    speakers: Option<&'static str>,
}

/// `x_diarize`: true or false, case-insensitive; empty means false.
fn parse_x_diarize(raw: Option<&str>) -> Result<bool, ApiError> {
    let invalid = |other: &str| {
        ApiError::invalid(
            "x_diarize",
            "invalid_value",
            format!("`{other}` is not true or false"),
        )
    };
    match raw.map(str::trim) {
        None | Some("") => Ok(false),
        Some(v) if v.eq_ignore_ascii_case("true") => Ok(true),
        Some(v) if v.eq_ignore_ascii_case("false") => Ok(false),
        Some(other) => Err(invalid(other)),
    }
}

/// Voiceprints come only from the diarize and session routes: transcriptions and jobs refuse the field whatever
/// its value.
fn refuse_embeddings(form: &Form) -> Result<(), ApiError> {
    if form.x_embeddings.is_some() {
        return Err(ApiError::invalid(
            "x_embeddings",
            "invalid_value",
            "voiceprints are not available on transcriptions or jobs; use POST /hark/v1/diarize or the session routes",
        ));
    }
    Ok(())
}

fn validate(mut form: Form) -> Result<ParsedRequest, ApiError> {
    let audio = form.file.take().ok_or_else(|| {
        ApiError::invalid(
            "file",
            "missing_required_parameter",
            "you must provide the `file` field",
        )
    })?;
    refuse_embeddings(&form)?;
    let x_diarize = parse_x_diarize(form.x_diarize.as_deref())?;
    let mut req = ParsedRequest {
        audio,
        ..validate_fields_for(form, true)?
    };
    req.speakers = if req.format == Format::DiarizedJson {
        Some("response_format")
    } else {
        x_diarize.then_some("x_diarize")
    };
    Ok(req)
}

fn parse_format_for(raw: Option<&str>, diarized: bool) -> Result<Format, ApiError> {
    Ok(match raw.map(str::trim) {
        Some("diarized_json") if diarized => Format::DiarizedJson,
        None | Some("") | Some("json") => Format::Json,
        Some("text") => Format::Text,
        Some("srt") => Format::Srt,
        Some("vtt") => Format::Vtt,
        Some("verbose_json") => Format::VerboseJson,
        Some(other) => {
            return Err(ApiError::invalid(
                "response_format",
                "invalid_value",
                if diarized {
                    format!(
                        "`{other}` is not one of json, text, srt, verbose_json, vtt, diarized_json"
                    )
                } else {
                    format!("`{other}` is not one of json, text, srt, verbose_json, vtt")
                },
            ));
        }
    })
}

fn validate_granularities(granularities: &[String], format: Format) -> Result<(), ApiError> {
    if granularities.len() > MAX_GRANULARITIES {
        return Err(ApiError::invalid(
            "timestamp_granularities[]",
            "invalid_value",
            format!("at most {MAX_GRANULARITIES} granularities are accepted"),
        ));
    }
    for g in granularities {
        if g != "segment" && g != "word" {
            return Err(ApiError::invalid(
                "timestamp_granularities[]",
                "invalid_value",
                format!("`{g}` is not one of segment, word"),
            ));
        }
    }
    if !granularities.is_empty() && format != Format::VerboseJson {
        return Err(ApiError::invalid(
            "timestamp_granularities[]",
            "invalid_value",
            "timestamp_granularities[] is only allowed with response_format verbose_json",
        ));
    }
    Ok(())
}

/// Every field check except the file (`audio` comes back empty); `diarized` admits `diarized_json`.
fn validate_fields_for(form: Form, diarized: bool) -> Result<ParsedRequest, ApiError> {
    let model = form.model.filter(|m| !m.is_empty()).ok_or_else(|| {
        ApiError::invalid(
            "model",
            "missing_required_parameter",
            "you must provide the `model` field",
        )
    })?;
    if model.chars().count() > MAX_MODEL_FIELD_CHARS {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model_not_found",
            "the model id is too long".into(),
        ));
    }
    if form
        .prompt
        .as_ref()
        .is_some_and(|p| p.len() > MAX_TEXT_FIELD_BYTES)
    {
        return Err(ApiError::invalid(
            "prompt",
            "invalid_value",
            "prompt is too long",
        ));
    }
    let format = parse_format_for(form.response_format.as_deref(), diarized)?;
    let temperature = match form.temperature.as_deref().map(str::trim) {
        None | Some("") => 0.0,
        Some(t) => t
            .parse::<f32>()
            .ok()
            .filter(|t| (0.0..=1.0).contains(t))
            .ok_or_else(|| {
                ApiError::invalid(
                    "temperature",
                    "invalid_value",
                    "temperature must be a number from 0 to 1",
                )
            })?,
    };
    let language = match form.language.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(l) if is_valid_language(l) => Some(l.to_string()),
        Some(l) => {
            return Err(ApiError::invalid(
                "language",
                "invalid_value",
                format!("`{l}` is not a supported ISO-639-1 language code"),
            ));
        }
    };
    validate_granularities(&form.granularities, format)?;
    let keywords = request_keywords(&form.keywords)?;
    let lane = match form.x_priority.as_deref().map(str::trim) {
        None | Some("") | Some("interactive") => Lane::Interactive,
        Some("batch") => Lane::Batch,
        Some("live") => {
            return Err(ApiError::invalid(
                "x_priority",
                "unsupported_value",
                "x_priority `live` is reserved and not available yet",
            ));
        }
        Some(other) => {
            return Err(ApiError::invalid(
                "x_priority",
                "invalid_value",
                format!("`{other}` is not one of interactive, batch"),
            ));
        }
    };
    let vad = match form.x_vad.as_deref().map(str::trim) {
        None | Some("") => None,
        Some("true") => Some(true),
        Some("false") => Some(false),
        Some(other) => {
            return Err(ApiError::invalid(
                "x_vad",
                "invalid_value",
                format!("`{other}` is not true or false"),
            ));
        }
    };
    let prompt = form.prompt.filter(|p| !p.is_empty() && !p.contains('\0'));
    Ok(ParsedRequest {
        audio: Bytes::new(),
        model,
        format,
        granularities: form.granularities,
        vocabulary: form.x_vocabulary,
        speakers: None,
        lane,
        opts: DecodeOptions {
            language,
            prompt,
            vocabulary: Vec::new(),
            keywords,
            temperature,
            vad,
            corrections: Vec::new(),
        },
    })
}

fn audio_error(e: AudioError) -> ApiError {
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

/// Replaces every path (a word with `/` or `\`, or a `C:` drive prefix, and the rest of a spaced path) with
/// `<path>`, so log lines and client messages never carry file system layout.
pub(crate) fn strip_paths(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut out = Vec::with_capacity(words.len());
    let mut i = 0;
    while i < words.len() {
        if is_path_word(words[i]) {
            out.push("<path>");
            i = path_end(&words, i) + 1;
        } else {
            out.push(words[i]);
            i += 1;
        }
    }
    out.join(" ")
}

/// `strip_paths` for text that holds a path; any other text comes back byte for byte.
pub(crate) fn strip_any_path(text: String) -> String {
    if text.split_whitespace().any(is_path_word) {
        strip_paths(&text)
    } else {
        text
    }
}

fn is_path_word(w: &str) -> bool {
    w.contains('/') || w.contains('\\') || has_drive(w.trim_start_matches(['(', '"', '\'', '[']))
}

fn has_drive(w: &str) -> bool {
    let b = w.as_bytes();
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

/// Last word of the path at `words[start]`: its closing quote, else the last word before punctuation or a new
/// path that has a separator or first gives the name an extension.
fn path_end(words: &[&str], start: usize) -> usize {
    let first = words[start].trim_start_matches(['(', '[']);
    if let Some(quote) = first.chars().next().filter(|c| matches!(c, '"' | '\'')) {
        let closes = |w: &&str| {
            w.trim_end_matches([':', ',', ';', '.', ')', ']'])
                .ends_with(quote)
        };
        if let Some(n) = words[start..].iter().position(closes) {
            return start + n;
        }
    }
    let mut end = start;
    for i in start + 1..words.len() {
        let w = words[i];
        if words[i - 1].ends_with([':', ',', ';', ')', ']', '"', '\'']) || starts_path(w) {
            break;
        }
        if is_path_word(w) || (!has_extension(words[end]) && has_extension(w)) {
            end = i;
        }
    }
    end
}

fn starts_path(w: &str) -> bool {
    let w = w.trim_start_matches(['(', '"', '\'', '[']);
    w.starts_with(['/', '\\', '~'])
        || ["./", "../", ".\\", "..\\"]
            .iter()
            .any(|p| w.starts_with(p))
        || has_drive(w)
}

fn has_extension(w: &str) -> bool {
    let w = w.trim_end_matches(['.', ':', ',', ';', ')', ']', '"', '\'']);
    let name = w.rsplit(['/', '\\']).next().unwrap_or(w);
    let name = name.split(':').next().unwrap_or(name);
    name.rsplit_once('.').is_some_and(|(stem, ext)| {
        !stem.is_empty()
            && (2..=8).contains(&ext.len())
            && ext.chars().all(|c| c.is_ascii_alphanumeric())
            && ext.chars().any(|c| c.is_ascii_alphabetic())
    })
}

/// Client-safe error for an engine failure; the detail goes to the log under `request_id`.
fn engine_error(e: EngineError, request_id: &str) -> ApiError {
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
fn client_error(e: EngineError, request_id: &str) -> ApiError {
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

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn new_request_id() -> String {
    let n = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0);
    format!("req_{:x}{:04x}", t, n & 0xffff)
}

#[derive(Default)]
struct Meta {
    model: String,
    lane: &'static str,
    audio_secs: f64,
    queue_wait_secs: f64,
}

async fn transcriptions(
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

    let bytes = req.audio;
    let limits = DecodeLimits {
        ffmpeg_timeout: Duration::from_secs(state.config.server.ffmpeg_timeout_secs),
        max_secs: state.config.server.sync_max_audio_secs,
    };
    let samples = tokio::task::spawn_blocking(move || audio::decode(&bytes, &limits))
        .await
        .map_err(|e| internal_with(e, id))?
        .map_err(audio_error)?;
    let secs = samples.len() as f64 / SAMPLE_RATE as f64;
    meta.audio_secs = secs;

    let audio = Arc::new(samples);
    let mut turns: Vec<Turn> = Vec::new();
    let result: Transcription = if audio.len() < MIN_SAMPLES {
        Transcription {
            language: req.opts.language.clone(),
            ..Default::default()
        }
    } else {
        let diar = req.speakers.map(|param| {
            let diarizer = state.diarizer.clone();
            let samples = audio.clone();
            let status = state.engine.status();
            AbortOnDrop(tokio::spawn(async move {
                diarizer
                    .diarize_slots(samples, &status)
                    .await
                    .map_err(|e| speaker_error(e, param))
            }))
        });
        let engine = state.engine.clone();
        let job = TranscribeRequest {
            id: id.to_string(),
            lane: req.lane,
            model: ModelRef { id: entry.id, path },
            audio: audio.clone(),
            opts: req.opts.clone(),
            cancel,
        };
        let out = tokio::task::spawn_blocking(move || {
            let out = engine.run(&job);
            drop(job);
            crate::scheduler::trim_heap();
            out
        })
        .await
        .map_err(|e| internal_with(e, id))?
        // The engine has already logged a failed Cohere request.
        .map_err(|e| match entry.family {
            Family::Cohere => client_error(e, id),
            Family::Whisper => engine_error(e, id),
        })?;
        if let Some(mut diar) = diar {
            let slots = (&mut diar.0).await.map_err(|e| internal_with(e, id))??;
            turns = slots.turns;
        }
        out
    };
    meta.queue_wait_secs = result.queue_wait_secs;
    if state.config.server.log_text {
        tracing::debug!(request_id = %id, text = %result.text(), "transcript");
    }

    let mut response = if req.speakers.is_some() {
        let spoken = format::attribute(&result, &turns);
        render_speakers(
            (req.format, req.opts.temperature, &req.granularities),
            &result,
            secs,
            spoken.as_ref(),
        )
    } else {
        match req.format {
            Format::Json | Format::DiarizedJson => Json(json!({
                "text": result.text(),
                "usage": {"type": "duration", "seconds": secs},
            }))
            .into_response(),
            Format::Text => plain(result.text()),
            Format::Srt => plain(format::render_srt(&result.segments)),
            Format::Vtt => plain(format::render_vtt(&result.segments)),
            Format::VerboseJson => Json(format::verbose_json(
                &result,
                secs,
                req.opts.temperature,
                &req.granularities,
            ))
            .into_response(),
        }
    };
    response
        .headers_mut()
        .insert("x-hark-model", HeaderValue::from_static(entry.id));
    Ok(response)
}

/// The response of a request that asked for speakers; `spoken` is `None` for "no speech".
fn render_speakers(
    (format, temperature, granularities): (Format, f32, &[String]),
    result: &Transcription,
    secs: f64,
    spoken: Option<&Spoken>,
) -> Response {
    match (format, spoken) {
        (Format::DiarizedJson, s) => Json(format::diarized_json(result, secs, s)).into_response(),
        (Format::VerboseJson, s) => Json(format::verbose_json_speakers(
            result,
            secs,
            temperature,
            granularities,
            s,
        ))
        .into_response(),
        (Format::Json, Some(s)) => Json(json!({
            "text": format::render_text_speakers(s),
            "usage": {"type": "duration", "seconds": secs},
        }))
        .into_response(),
        (Format::Json, None) => Json(json!({
            "text": result.text(),
            "usage": {"type": "duration", "seconds": secs},
        }))
        .into_response(),
        (Format::Text, Some(s)) => plain(format::render_text_speakers(s)),
        (Format::Text, None) => plain(result.text()),
        (Format::Srt, Some(s)) => plain(format::render_srt_speakers(s)),
        (Format::Srt, None) => plain(format::render_srt(&result.segments)),
        (Format::Vtt, Some(s)) => plain(format::render_vtt_speakers(s)),
        (Format::Vtt, None) => plain(format::render_vtt(&result.segments)),
    }
}

/// A diarization failure on the transcription route names the field that asked for speakers.
fn speaker_error(e: crate::diarize::DiarError, param: &'static str) -> ApiError {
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

/// A failed or panicked blocking task: the client gets a generic message and a request id, the log the detail.
fn internal(e: tokio::task::JoinError) -> ApiError {
    internal_with(e, &new_request_id())
}

fn internal_with(e: tokio::task::JoinError, request_id: &str) -> ApiError {
    tracing::warn!(request_id, detail = %strip_paths(&e.to_string()), "internal error");
    ApiError::new(
        StatusCode::INTERNAL_SERVER_ERROR,
        "server_error",
        "internal_error",
        format!("internal error (request {request_id})"),
    )
}

/// SIGTERM and SIGINT handlers, installed before anything slow so an early signal is not lost.
#[cfg(unix)]
pub struct Shutdown {
    term: tokio::signal::unix::Signal,
    int: tokio::signal::unix::Signal,
}

#[cfg(unix)]
impl Shutdown {
    pub fn install() -> std::io::Result<Shutdown> {
        use tokio::signal::unix::{SignalKind, signal};
        Ok(Shutdown {
            term: signal(SignalKind::terminate())?,
            int: signal(SignalKind::interrupt())?,
        })
    }

    async fn wait(mut self) {
        tokio::select! {
            _ = self.int.recv() => {}
            _ = self.term.recv() => {}
        }
        tracing::info!("shutting down");
    }
}

/// Ctrl-C, console close and system shutdown handlers, installed before anything slow.
#[cfg(windows)]
pub struct Shutdown {
    ctrl_c: tokio::signal::windows::CtrlC,
    close: tokio::signal::windows::CtrlClose,
    shutdown: tokio::signal::windows::CtrlShutdown,
}

#[cfg(windows)]
impl Shutdown {
    pub fn install() -> std::io::Result<Shutdown> {
        use tokio::signal::windows::{ctrl_c, ctrl_close, ctrl_shutdown};
        Ok(Shutdown {
            ctrl_c: ctrl_c()?,
            close: ctrl_close()?,
            shutdown: ctrl_shutdown()?,
        })
    }

    async fn wait(mut self) {
        tokio::select! {
            _ = self.ctrl_c.recv() => {}
            _ = self.close.recv() => {}
            _ = self.shutdown.recv() => {}
        }
        tracing::info!("shutting down");
    }
}

/// Binds the listen socket; a taken address is a clear error.
pub async fn bind(addr: std::net::SocketAddr) -> anyhow::Result<tokio::net::TcpListener> {
    tokio::net::TcpListener::bind(addr).await.map_err(|e| {
        if e.kind() == std::io::ErrorKind::AddrInUse {
            anyhow::anyhow!("{addr} is already in use; is another hark running? ({e})")
        } else {
            anyhow::anyhow!("cannot listen on {addr}: {e}")
        }
    })
}

/// Serves on `listener` until SIGTERM or Ctrl-C: sends READY, stops accepting, aborts the running job
/// chunk so it resumes later, gives interactive requests `DRAIN_SECS` to finish, then stops the job runner.
pub async fn serve_on(
    listener: tokio::net::TcpListener,
    state: AppState,
    shutdown: Shutdown,
) -> anyhow::Result<()> {
    tracing::info!(addr = %listener.local_addr()?, "listening");
    crate::notify::ready();
    let jobs = state.jobs.clone();
    let engine = state.engine.clone();
    let (signalled_tx, signalled_rx) = tokio::sync::oneshot::channel::<()>();
    let jobs_for_signal = jobs.clone();
    let app = router(state).into_make_service_with_connect_info::<std::net::SocketAddr>();
    let server = axum::serve(listener, app).with_graceful_shutdown(async move {
        shutdown.wait().await;
        crate::notify::stopping();
        jobs_for_signal.begin_shutdown();
        engine.begin_shutdown();
        let _ = signalled_tx.send(());
    });
    let drained = tokio::select! {
        r = server => {
            r?;
            true
        }
        _ = async {
            let _ = signalled_rx.await;
            tokio::time::sleep(Duration::from_secs(DRAIN_SECS)).await;
        } => false,
    };
    if !drained {
        tracing::warn!(
            secs = DRAIN_SECS,
            "interactive requests still running; exiting anyway"
        );
    }
    let stopper = jobs.clone();
    let _ = tokio::task::spawn_blocking(move || stopper.stop()).await;
    tracing::info!("stopped");
    Ok(())
}

#[cfg(test)]
mod tests;
