//! The multipart fields of a transcription request and their checks.

use axum::body::Bytes;
use axum::extract::multipart::{Field, Multipart};
use axum::http::StatusCode;

use super::{ApiError, AppState, multipart_error};
use crate::engine::{DecodeOptions, is_valid_language};
use crate::scheduler::Lane;
use crate::vocabulary::{KeywordError, MAX_KEYWORDS, request_keywords};

const MAX_TEXT_FIELD_BYTES: usize = 64 * 1024;
/// Most multipart fields one request may carry; the real API has about a dozen.
const MAX_FORM_FIELDS: usize = 64;
const MAX_MODEL_FIELD_CHARS: usize = 128;
const MAX_GRANULARITIES: usize = 8;

#[derive(Default)]
pub(super) struct Form {
    pub(super) file: Option<Bytes>,
    pub(super) model: Option<String>,
    pub(super) language: Option<String>,
    pub(super) prompt: Option<String>,
    pub(super) response_format: Option<String>,
    pub(super) temperature: Option<String>,
    pub(super) granularities: Vec<String>,
    pub(super) keywords: Vec<String>,
    pub(super) x_priority: Option<String>,
    pub(super) x_vad: Option<String>,
    pub(super) x_vocabulary: Option<String>,
    pub(super) x_diarize: Option<String>,
    /// Present on any value; only the jobs route refuses it.
    pub(super) x_embeddings: Option<String>,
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

pub(super) fn too_many_uploads() -> ApiError {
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
pub(super) async fn read_form(mut mp: Multipart, state: &AppState) -> Result<Form, ApiError> {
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
pub(super) enum Format {
    Json,
    Text,
    Srt,
    Vtt,
    VerboseJson,
    DiarizedJson,
}

pub(super) struct ParsedRequest {
    pub(super) audio: Bytes,
    pub(super) model: String,
    pub(super) format: Format,
    pub(super) granularities: Vec<String>,
    pub(super) vocabulary: Option<String>,
    pub(super) lane: Lane,
    pub(super) opts: DecodeOptions,
    /// The param that asked for speakers: `x_diarize` or `response_format`; `None` when not asked.
    pub(super) speakers: Option<&'static str>,
}

/// `x_diarize`: true or false, case-insensitive; empty means false.
pub(super) fn parse_x_diarize(raw: Option<&str>) -> Result<bool, ApiError> {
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
pub(super) fn refuse_embeddings(form: &Form) -> Result<(), ApiError> {
    if form.x_embeddings.is_some() {
        return Err(ApiError::invalid(
            "x_embeddings",
            "invalid_value",
            "voiceprints are not available on transcriptions or jobs; use POST /hark/v1/diarize or the session routes",
        ));
    }
    Ok(())
}

pub(super) fn validate(mut form: Form) -> Result<ParsedRequest, ApiError> {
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
        ..validate_fields(form)?
    };
    req.speakers = if req.format == Format::DiarizedJson {
        Some("response_format")
    } else {
        x_diarize.then_some("x_diarize")
    };
    Ok(req)
}

pub(super) fn parse_format(raw: Option<&str>) -> Result<Format, ApiError> {
    Ok(match raw.map(str::trim) {
        Some("diarized_json") => Format::DiarizedJson,
        None | Some("") | Some("json") => Format::Json,
        Some("text") => Format::Text,
        Some("srt") => Format::Srt,
        Some("vtt") => Format::Vtt,
        Some("verbose_json") => Format::VerboseJson,
        Some(other) => {
            return Err(ApiError::invalid(
                "response_format",
                "invalid_value",
                format!(
                    "`{other}` is not one of json, text, srt, verbose_json, vtt, diarized_json"
                ),
            ));
        }
    })
}

pub(super) fn validate_granularities(
    granularities: &[String],
    format: Format,
) -> Result<(), ApiError> {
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

/// Every field check except the file (`audio` comes back empty).
pub(super) fn validate_fields(form: Form) -> Result<ParsedRequest, ApiError> {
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
    let format = parse_format(form.response_format.as_deref())?;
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
