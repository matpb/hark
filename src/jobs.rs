//! Persistent transcription jobs: the on-disk store, the single-job runner, expiry and restart recovery.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::engine::DecodeOptions;
use crate::pipeline::{Segment, Transcription};
use crate::scheduler::rfc3339_utc;

mod runner;
mod store;

pub use runner::JobManager;
pub use store::{new_job_id, resolve_job_path, valid_job_id};

/// Sanity cap on decoded job audio, in seconds (24 h); jobs have no sync limit.
pub const JOB_MAX_AUDIO_SECS: u64 = 24 * 3600;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Queued => "queued",
            Status::Running => "running",
            Status::Succeeded => "succeeded",
            Status::Failed => "failed",
            Status::Cancelled => "cancelled",
        }
    }

    pub fn parse(s: &str) -> Option<Status> {
        Some(match s {
            "queued" => Status::Queued,
            "running" => Status::Running,
            "succeeded" => Status::Succeeded,
            "failed" => Status::Failed,
            "cancelled" => Status::Cancelled,
            _ => return None,
        })
    }

    pub fn is_finished(self) -> bool {
        matches!(self, Status::Succeeded | Status::Failed | Status::Cancelled)
    }
}

/// The request options resolved at submit time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobOptions {
    pub model: String,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub vocabulary: Vec<String>,
    /// Request `keywords`; absent in job.json written before they existed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keywords: Vec<String>,
    /// Config `[corrections]` at submit; absent in job.json written before they existed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub corrections: Vec<(String, String)>,
    pub temperature: f32,
    pub vad: Option<bool>,
    pub granularities: Vec<String>,
    pub response_format: Option<String>,
    /// Speakers asked for; absent in job.json written before they existed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub diarize: bool,
}

impl JobOptions {
    pub fn decode_options(&self) -> DecodeOptions {
        DecodeOptions {
            language: self.language.clone(),
            prompt: self.prompt.clone(),
            vocabulary: self.vocabulary.clone(),
            keywords: self.keywords.clone(),
            temperature: self.temperature,
            vad: self.vad,
            corrections: self.corrections.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DiarState {
    Pending,
    Running,
    Succeeded,
    Failed,
}

/// The `diarization` object of a job asked to carry speakers; never turns, vectors or file names.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiarStatus {
    pub status: DiarState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speakers: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl DiarStatus {
    fn of(status: DiarState) -> DiarStatus {
        DiarStatus {
            status,
            speakers: None,
            error: None,
        }
    }

    fn failed(code: &str) -> DiarStatus {
        DiarStatus {
            error: Some(code.to_string()),
            ..DiarStatus::of(DiarState::Failed)
        }
    }
}

/// One turn of `diarization.json`, in milliseconds of the decoded audio.
pub type StoredTurn = crate::speaker_join::Turn;

/// The speaker turns of one job, written once when the pass succeeds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredDiarization {
    pub duration: f64,
    pub turns: Vec<StoredTurn>,
}

impl StoredDiarization {
    fn from_slots(s: &crate::diarize::SlotTurns) -> StoredDiarization {
        StoredDiarization {
            duration: s.duration,
            turns: s.turns.clone(),
        }
    }

    fn speakers(&self) -> usize {
        let mut slots: Vec<u8> = self.turns.iter().map(|t| t.slot).collect();
        slots.sort_unstable();
        slots.dedup();
        slots.len()
    }
}

/// Where the audio comes from until it is decoded into `audio.f32`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Source {
    Path { path: String },
    Upload { file: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobRecord {
    pub id: String,
    pub status: Status,
    pub progress: f64,
    pub audio_seconds: Option<f64>,
    pub model: String,
    pub created_ms: u64,
    pub started_ms: Option<u64>,
    pub finished_ms: Option<u64>,
    pub error: Option<String>,
    pub options: JobOptions,
    pub source: Option<Source>,
    /// Chunk spans in samples; planned once, after decoding.
    pub chunks: Option<Vec<[usize; 2]>>,
    /// Language pinned by the first chunk with text.
    pub language: Option<String>,
    pub resumed_from_chunk: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diarization: Option<DiarStatus>,
    /// Runs since the last stored chunk or clean stop; a job that keeps ending hark is failed on it.
    #[serde(default)]
    pub attempts: u32,
}

impl JobRecord {
    pub fn new(id: String, options: JobOptions, source: Source, now_ms: u64) -> JobRecord {
        JobRecord {
            diarization: options.diarize.then(|| DiarStatus::of(DiarState::Pending)),
            id,
            status: Status::Queued,
            progress: 0.0,
            audio_seconds: None,
            model: options.model.clone(),
            created_ms: now_ms,
            started_ms: None,
            finished_ms: None,
            error: None,
            options,
            source: Some(source),
            chunks: None,
            language: None,
            resumed_from_chunk: None,
            attempts: 0,
        }
    }

    pub fn view(&self) -> Value {
        let at = |ms: Option<u64>| ms.map(|m| rfc3339_utc(m / 1000));
        let mut v = json!({
            "id": self.id,
            "status": self.status,
            "progress": self.progress,
            "audio_seconds": self.audio_seconds,
            "model": self.model,
            "created_at": rfc3339_utc(self.created_ms / 1000),
            "started_at": at(self.started_ms),
            "finished_at": at(self.finished_ms),
            "error": self.error,
            "resumed_from_chunk": self.resumed_from_chunk,
        });
        if let Some(d) = &self.diarization {
            v["diarization"] = json!(d);
        }
        v
    }
}

/// One finished chunk: its segments carry absolute times.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkFile {
    pub index: usize,
    pub span: [usize; 2],
    pub language: Option<String>,
    pub detected: Option<String>,
    pub segments: Vec<Segment>,
}

/// The assembled verbose result after the repetition guard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredResult {
    pub language: Option<String>,
    pub duration: f64,
    pub temperature: f32,
    pub segments: Vec<Segment>,
    pub repetitions: usize,
}

impl StoredResult {
    pub fn transcription(&self) -> Transcription {
        Transcription {
            language: self.language.clone(),
            segments: self.segments.clone(),
            ..Default::default()
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum JobError {
    #[error("no such job")]
    NotFound,
    #[error("the job has not finished")]
    NotFinished,
    #[error("the job failed: {0}")]
    Failed(String),
    #[error("the job was cancelled")]
    Cancelled,
    #[error("too many queued jobs ({0}); wait for some to finish")]
    QueueFull(usize),
    #[error("not enough free disk space for this upload")]
    InsufficientStorage,
    #[error("{0}")]
    Io(String),
}

impl From<std::io::Error> for JobError {
    fn from(e: std::io::Error) -> Self {
        JobError::Io(e.to_string())
    }
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[derive(Debug, PartialEq, Eq)]
pub enum Removed {
    Cancelled,
    Deleted,
}

#[cfg(test)]
mod tests;
