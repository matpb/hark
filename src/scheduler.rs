//! Chunk scheduler: lanes, the state pool, batch preemption, admission and model switching.
//! `Core` is pure state (no threads, no model); `Scheduler` drives it from one dispatcher thread.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde::Serialize;

use crate::engine::{DecodeOptions, EngineError, ModelRef};
use crate::pipeline::{Segment, Span};

mod core;
mod driver;

pub use driver::{Scheduler, trim_heap};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Lane {
    Interactive,
    Batch,
    /// Reserved: present in the queues, never scheduled.
    Live,
}

impl Lane {
    pub fn as_str(self) -> &'static str {
        match self {
            Lane::Interactive => "interactive",
            Lane::Batch => "batch",
            Lane::Live => "live",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

#[derive(Debug, Clone)]
pub struct ChunkTask {
    pub audio: Arc<Vec<f32>>,
    pub span: Span,
    /// VAD pieces inside `span`, decoded back to back; empty decodes the whole span.
    pub pieces: Arc<Vec<Span>>,
    pub opts: Arc<DecodeOptions>,
    pub language: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ChunkOut {
    pub segments: Vec<Segment>,
    pub detected: Option<String>,
}

/// Why a model was loaded; status reports it as `last_load_reason`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadReason {
    Preload,
    Request,
    Admin,
    ReloadAfterIdle,
    DeviceFallback,
    GpuRetry,
    Recycle,
}

impl LoadReason {
    pub fn as_str(self) -> &'static str {
        match self {
            LoadReason::Preload => "preload",
            LoadReason::Request => "request",
            LoadReason::Admin => "admin",
            LoadReason::ReloadAfterIdle => "reload_after_idle",
            LoadReason::DeviceFallback => "device_fallback",
            LoadReason::GpuRetry => "gpu_retry",
            LoadReason::Recycle => "recycle",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ChunkFailure {
    /// The abort flag was observed by the engine; the result is discarded and the chunk requeued.
    Aborted,
    /// The state cannot be used again (whisper `-7`); only this state is retired.
    StateLost(String),
    /// The GPU ran out of memory or faulted mid-run; the engine falls back to CPU.
    DeviceFault(String),
    /// A graph failure that may be one-off: the chunk is retried once on the same device.
    Transient(String),
    /// The keywords and prompt do not fit whisper's prompt window: a client error, never retried or recorded.
    KeywordsTooLong {
        needed: usize,
        limit: usize,
    },
    Failed(String),
}

#[derive(Debug, Clone, Default)]
pub struct LoadReport {
    pub load_ms: u64,
    pub states: usize,
    pub vram_per_state_mib: Option<u64>,
    /// Set when the model could only be loaded after falling back from the GPU to the CPU.
    pub fell_back: Option<String>,
}

/// What the scheduler needs from an inference engine; one model resident at a time.
pub trait Backend: Send + Sync + 'static {
    /// Loads `model` with up to `states` states; a parked copy of it is reactivated instead.
    fn load(&self, model: &ModelRef, states: usize) -> Result<LoadReport, EngineError>;
    /// Drops every resident model, parked ones included.
    fn unload(&self);
    /// Keeps the active model resident but inactive. Backends without residency drop it.
    fn park(&self) {
        self.unload();
    }
    /// Drops a parked model.
    fn evict(&self, _id: &str) {}
    /// Drops the active model only.
    fn drop_active(&self) {
        self.unload();
    }
    /// The next `load` tries the original GPU again, falling back to the CPU if that fails.
    fn try_gpu_again(&self) {}
    /// The device inference currently runs on, when the backend knows.
    fn device(&self) -> Option<DeviceStatus> {
        None
    }
    /// Total GPU devices destroyed so far, when the backend counts them.
    fn devices_released(&self) -> Option<u64> {
        None
    }
    /// Decodes a short clip on each state of a model just loaded, before it is reported ready.
    fn warm_up(&self, _model: &ModelRef, _states: usize) {}
    /// True while another user holds the GPU device, so a recycle could not destroy it.
    fn recycle_blocked(&self) -> bool {
        false
    }
    /// Chunks other users of the GPU device decoded since the last call.
    fn take_foreign_chunks(&self) -> u64 {
        0
    }
    fn run(
        &self,
        state: usize,
        task: &ChunkTask,
        abort: &AtomicBool,
    ) -> Result<ChunkOut, ChunkFailure>;
}

#[derive(Debug)]
pub struct ChunkDone {
    pub out: ChunkOut,
    pub run_secs: f64,
    pub queue_wait_secs: f64,
}

type Reply = Result<ChunkDone, EngineError>;

pub struct ChunkRequest {
    pub request_id: String,
    pub lane: Lane,
    pub model: ModelRef,
    pub chunk: usize,
    pub task: ChunkTask,
    /// First chunk of a request: counted against `max_interactive_waiting`.
    pub admit: bool,
    /// More chunks of this request follow; keeps the state reserved briefly.
    pub last: bool,
    /// Set when the client is gone: queued chunks are dropped and a running one is aborted.
    pub cancel: Arc<AtomicBool>,
}

#[derive(Debug, Clone, Copy)]
pub struct SchedulerConfig {
    pub states: usize,
    pub max_interactive_waiting: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct LastError {
    pub message: String,
    pub time: String,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct DeviceStatus {
    pub name: String,
    pub index: Option<i32>,
    /// The GPU this process fell back from, once it has.
    pub fell_back_from: Option<String>,
}

impl Default for DeviceStatus {
    fn default() -> Self {
        DeviceStatus {
            name: "cpu".into(),
            index: None,
            fell_back_from: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelStatus {
    pub id: String,
    pub load_ms: u64,
    pub states: usize,
    pub vram_per_state_mib: Option<u64>,
    pub realtime_factor: Option<f64>,
    /// Size of the model file on disk.
    pub file_mib: Option<u64>,
    /// `true` for a model serving requests, `false` for one kept resident (`max_loaded_models` above 1).
    pub active: bool,
    /// `preload`, `request`, `admin`, `reload_after_idle`, `device_fallback`, `gpu_retry` or `recycle`.
    pub last_load_reason: &'static str,
    /// Chunks decoded since the GPU device was created; only on the active model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunks_since_recycle: Option<u64>,
    /// Device recycles since start; only on the active model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recycles: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct QueueDepths {
    pub interactive: usize,
    pub batch: usize,
    pub live: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunningStatus {
    pub state: usize,
    /// `idle`, `reserved`, `running` or `aborting`.
    pub status: &'static str,
    pub lane: Option<&'static str>,
    pub request_id: Option<String>,
    pub model: Option<String>,
    pub chunk: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct StatusReport {
    pub device: DeviceStatus,
    pub degraded: bool,
    pub models: Vec<ModelStatus>,
    pub queues: QueueDepths,
    pub running: Vec<RunningStatus>,
    pub aborted_chunks: u64,
    pub last_error: Option<LastError>,
    /// Recycles that failed to load again or released no device.
    pub recycle_failures: u64,
}

/// Unix seconds as `YYYY-MM-DDTHH:MM:SSZ`.
pub fn rfc3339_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests;
