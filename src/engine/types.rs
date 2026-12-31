//! What goes into a transcription and what comes back: options, requests, errors and status objects.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::pipeline::{ChunkReport, Span};
use crate::redact::strip_paths;
use crate::scheduler::{ChunkOut, Lane};

#[derive(Debug, Clone, Default)]
pub struct DecodeOptions {
    pub language: Option<String>,
    pub prompt: Option<String>,
    /// Terms of the resolved vocabulary profile, in priority order.
    pub vocabulary: Vec<String>,
    /// Request `keywords`, validated.
    pub keywords: Vec<String>,
    pub temperature: f32,
    /// Request `x_vad`; `None` uses the configured default.
    pub vad: Option<bool>,
    /// Config `[corrections]` as `(from, to)`, applied to the finished transcript.
    pub corrections: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
pub struct ModelRef {
    pub id: &'static str,
    pub path: PathBuf,
}

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("could not load model: {0}")]
    Load(String),
    #[error("transcription failed: {0}")]
    Run(String),
    #[error("request cancelled")]
    Cancelled,
    #[error("too many interactive requests are waiting")]
    Busy { retry_after_secs: u64 },
    #[error("model {0} is being deleted")]
    ModelBusy(String),
    #[error("{model} does not support the language `{language}`")]
    UnsupportedLanguage {
        model: &'static str,
        language: String,
    },
    #[error("keywords and prompt need {needed} prompt tokens; the model keeps at most {limit}")]
    KeywordsTooLong { needed: usize, limit: usize },
    #[error("{}", no_gpu_memory_text(.model, *.need_mib, *.free_mib))]
    NoGpuMemory {
        model: String,
        need_mib: u64,
        free_mib: u64,
    },
    /// The helper is missing or could not start a child.
    #[error("{model} could not be loaded: {why}")]
    Unavailable { model: &'static str, why: String },
    /// The child crashed or hung, and again on the retry.
    #[error("{model} crashed twice on this request: {why}")]
    Crashed { model: &'static str, why: String },
}

impl EngineError {
    /// The code a failed Cohere request is counted under; `None` for a busy or cancelled one.
    pub fn failure_code(&self) -> Option<&'static str> {
        Some(match self {
            EngineError::UnsupportedLanguage { .. } => "unsupported_language",
            EngineError::NoGpuMemory { .. } => "insufficient_gpu_memory",
            EngineError::Load(_) | EngineError::Unavailable { .. } => "model_unavailable",
            EngineError::Crashed { .. } => "model_crashed",
            EngineError::Run(_) => "transcription_failed",
            EngineError::Cancelled
            | EngineError::Busy { .. }
            | EngineError::ModelBusy(_)
            | EngineError::KeywordsTooLong { .. } => return None,
        })
    }
}

/// Failed Cohere requests and jobs, by error code.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct CohereFailures {
    pub unsupported_language: u64,
    pub insufficient_gpu_memory: u64,
    pub model_unavailable: u64,
    pub model_crashed: u64,
    pub transcription_failed: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct CohereFailure {
    pub reason: &'static str,
    pub message: String,
    pub time: String,
}

/// The `cohere` object of the status.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct CohereReport {
    pub failures: CohereFailures,
    pub last_failure: Option<CohereFailure>,
}

/// The `default_model_state` object of the status.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DefaultModelState {
    /// `ready`, `loading`, `not_loaded`, `waiting_for_gpu_memory` or `failed`.
    pub state: &'static str,
    pub reason: Option<&'static str>,
    pub message: Option<String>,
    pub need_mib: Option<u64>,
    pub free_mib: Option<u64>,
}

impl DefaultModelState {
    pub(super) fn of(state: &'static str) -> DefaultModelState {
        DefaultModelState {
            state,
            reason: None,
            message: None,
            need_mib: None,
            free_mib: None,
        }
    }

    pub(super) fn because(state: &'static str, error: &EngineError) -> DefaultModelState {
        let (need_mib, free_mib) = match error {
            EngineError::NoGpuMemory {
                need_mib, free_mib, ..
            } => (Some(*need_mib), Some(*free_mib)),
            _ => (None, None),
        };
        DefaultModelState {
            reason: error.failure_code(),
            message: Some(strip_paths(&error.to_string())),
            need_mib,
            free_mib,
            ..DefaultModelState::of(state)
        }
    }
}

/// Ends `NoGpuMemory::model` when the refused model is the default itself.
pub(crate) const IS_DEFAULT: &str = " (the default model)";

fn no_gpu_memory_text(model: &str, need_mib: u64, free_mib: u64) -> String {
    let (beside, instead) = if model.ends_with(IS_DEFAULT) {
        ("", "")
    } else {
        (" beside the default model", " or use the default model")
    };
    format!(
        "not enough free GPU memory to load {model}{beside}: needs about {need_mib} MiB, {free_mib} MiB free; try again later{instead}"
    )
}

/// One transcription request as the scheduler sees it.
#[derive(Debug, Clone)]
pub struct TranscribeRequest {
    pub id: String,
    pub lane: Lane,
    pub model: ModelRef,
    pub audio: Arc<Vec<f32>>,
    pub opts: DecodeOptions,
    /// Set when the client is gone; the driver stops submitting chunks.
    pub cancel: Arc<AtomicBool>,
}

/// One chunk of a job: runs on the batch lane and yields the segments with absolute times.
#[derive(Debug, Clone)]
pub struct JobChunk {
    pub job_id: String,
    pub index: usize,
    pub last: bool,
    pub model: ModelRef,
    pub audio: Arc<Vec<f32>>,
    pub span: Span,
    pub opts: Arc<DecodeOptions>,
    /// Language to decode with; `None` auto-detects.
    pub language: Option<String>,
    pub cancel: Arc<AtomicBool>,
}

/// Request language wins; otherwise detect per chunk until one yields text, then pin it.
pub(crate) struct LanguagePin {
    pub(crate) request: Option<String>,
    pub(crate) pinned: Option<String>,
}

impl LanguagePin {
    pub(crate) fn for_chunk(&self) -> Option<String> {
        self.request.clone().or_else(|| self.pinned.clone())
    }

    pub(crate) fn record(&mut self, out: &ChunkOut, used: &Option<String>) -> ChunkReport {
        let has_text = out.segments.iter().any(|s| !s.text.trim().is_empty());
        if self.request.is_none() && self.pinned.is_none() && has_text {
            self.pinned = out.detected.clone();
        }
        ChunkReport {
            offset_secs: 0.0,
            duration_secs: 0.0,
            language: used.clone().or_else(|| out.detected.clone()),
            pinned: self.request.is_none() && used.is_some(),
        }
    }
}
