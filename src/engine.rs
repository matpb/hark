use std::collections::{BTreeMap, HashSet};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use std::ffi::CStr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use whisper_rs::{
    DtwMode, DtwModelPreset, DtwParameters, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters, WhisperError, WhisperState, WhisperVadContext,
    WhisperVadContextParams, WhisperVadParams,
};

use crate::asr_helper::{self, Down, Health, HelperBackend, HelperConfig, Timing};
use crate::config::{Config, Device, EngineConfig};
use crate::guard;
use crate::models::{Family, Registry, catalog_entry, supports_language};
use crate::pipeline::{
    self, ChunkReport, MAX_CHUNK, MIN_ADVANCE, MIN_CHUNK, PromptStyle, PromptTooLong, Segment,
    Span, TokenInfo, Transcription,
};
use crate::scheduler::{
    Backend, ChunkDone, ChunkFailure, ChunkOut, ChunkRequest, ChunkTask, DeviceStatus, Lane,
    LoadReport, Scheduler, SchedulerConfig, StatusReport, rfc3339_utc,
};
use crate::server::strip_paths;

pub const MIN_SAMPLES: usize = MIN_CHUNK;

/// 3 s of speech (16 kHz mono s16le) decoded once after a load so the first request is warm.
const WARMUP_PCM: &[u8] = include_bytes!("../assets/warmup.s16le");
/// What one decode state takes, and the headroom a guest load leaves, in MiB.
const GUEST_MARGIN_MIB: u64 = 512;
/// How long the default model must be unused before an idle device recycle, when it is pinned.
const PINNED_RECYCLE_QUIET: Duration = Duration::from_secs(60);
/// How often a default refused for GPU memory is checked for room.
const SELF_LOAD_EVERY: Duration = Duration::from_secs(10);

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
    fn of(state: &'static str) -> DefaultModelState {
        DefaultModelState {
            state,
            reason: None,
            message: None,
            need_mib: None,
            free_mib: None,
        }
    }

    fn because(state: &'static str, error: &EngineError) -> DefaultModelState {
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

/// A helper load failure in the words a client may see.
fn unavailable(model: &'static str, error: EngineError) -> EngineError {
    match error {
        EngineError::Load(detail) => {
            let why = detail
                .strip_prefix(model)
                .and_then(|d| d.strip_prefix(": "))
                .unwrap_or(&detail);
            EngineError::Unavailable {
                model,
                why: strip_paths(why),
            }
        }
        other => other,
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

fn is_cohere(id: &str) -> bool {
    catalog_entry(id).is_some_and(|e| e.family == Family::Cohere)
}

/// True when the model `id` cannot take the requested language.
fn lacks_language(id: &str, language: Option<&str>) -> bool {
    language.is_some_and(|l| catalog_entry(id).is_some_and(|e| !supports_language(e, l)))
}

/// Drops words with no voice under them; `count_only` keeps them and only logs the count, since the
/// guard was tuned on whisper's words.
fn unvoiced_guard(
    segments: Vec<Segment>,
    speech_secs: &[(f64, f64)],
    count_only: bool,
) -> Vec<Segment> {
    if count_only {
        let (_, n) = guard::drop_unvoiced(segments.clone(), speech_secs, guard::VOICED_PAD_SECS);
        if n > 0 {
            tracing::info!("kept unvoiced words={n}");
        }
        return segments;
    }
    let (kept, n) = guard::drop_unvoiced(segments, speech_secs, guard::VOICED_PAD_SECS);
    if n > 0 {
        tracing::info!("dropped unvoiced words={n}");
    }
    kept
}

/// Seam between the HTTP layer and whisper; tests plug in a fake.
pub trait Transcriber: Send + Sync + 'static {
    fn transcribe(
        &self,
        model: &ModelRef,
        audio: &[f32],
        opts: &DecodeOptions,
    ) -> Result<Transcription, EngineError>;

    /// Scheduled entry point; fakes that only implement `transcribe` ignore lane and id.
    fn run(&self, req: &TranscribeRequest) -> Result<Transcription, EngineError> {
        self.transcribe(&req.model, &req.audio, &req.opts)
    }

    /// Static chunk plan for a job; the default is fixed 120 s windows. `None` when `cancel` was set meanwhile.
    fn plan_chunks(
        &self,
        audio: &[f32],
        _opts: &DecodeOptions,
        cancel: &AtomicBool,
    ) -> Option<Vec<Span>> {
        (!cancel.load(Ordering::SeqCst)).then(|| pipeline::plan_fixed_chunks(audio.len()))
    }

    /// One scheduled job chunk; fakes that only implement `transcribe` run the slice directly.
    fn run_job_chunk(&self, chunk: &JobChunk) -> Result<ChunkOut, EngineError> {
        if chunk.cancel.load(Ordering::SeqCst) {
            return Err(EngineError::Cancelled);
        }
        let mut opts = (*chunk.opts).clone();
        opts.language = chunk.language.clone().or(opts.language);
        // A job is corrected once, when it is assembled.
        opts.corrections.clear();
        let slice = &chunk.audio[chunk.span.start..chunk.span.end];
        let mut t = self.transcribe(&chunk.model, slice, &opts)?;
        let offset = chunk.span.start as f64 / f64::from(crate::audio::SAMPLE_RATE);
        for s in &mut t.segments {
            s.start += offset;
            s.end += offset;
            for w in &mut s.words {
                w.start += offset;
                w.end += offset;
            }
        }
        Ok(ChunkOut {
            segments: t.segments,
            detected: t.language,
        })
    }

    fn preload(&self, _model: &ModelRef) -> Result<(), EngineError> {
        Ok(())
    }

    /// Loads `model` now and waits for it; fakes have nothing to load.
    fn load_model(&self, _model: &ModelRef) -> Result<(), EngineError> {
        Ok(())
    }

    /// Unloads `id` once its states are idle; `Ok(false)` when it was not resident.
    fn unload_model(&self, _id: &str) -> Result<bool, EngineError> {
        Ok(false)
    }

    /// Marks `id` as being deleted: new and queued requests for it fail with `ModelBusy` until cleared.
    fn set_deleting(&self, _id: &str, _on: bool) {}

    fn status(&self) -> StatusReport {
        StatusReport::default()
    }

    /// Refuses a language `model` cannot take, before any audio is decoded.
    fn check_language(
        &self,
        request_id: &str,
        model: &'static str,
        language: Option<&str>,
    ) -> Result<(), EngineError> {
        match language {
            Some(l) if lacks_language(model, language) => {
                let e = EngineError::UnsupportedLanguage {
                    model,
                    language: l.to_string(),
                };
                self.note_failure(request_id, model, &e);
                Err(e)
            }
            _ => Ok(()),
        }
    }

    /// Counts and logs a request or job that `model` failed, when it is a Cohere model.
    fn note_failure(&self, _request_id: &str, _model: &str, _error: &EngineError) {}

    fn cohere(&self) -> CohereReport {
        CohereReport::default()
    }

    fn default_model_state(&self) -> DefaultModelState {
        DefaultModelState::of("not_loaded")
    }

    /// The daemon is stopping: nothing is loaded in the background any more. Does not block.
    fn begin_shutdown(&self) {}
}

/// True when `code` is a language whisper knows (ISO-639-1 and the few three-letter codes it adds).
pub fn is_valid_language(code: &str) -> bool {
    !code.is_empty()
        && code.len() <= 3
        && code.bytes().all(|b| b.is_ascii_lowercase())
        && whisper_rs::get_lang_id(code).is_some()
}

/// DTW alignment-head preset for a catalog model id; quantized variants use their base model's.
pub fn dtw_preset(id: &str) -> Option<DtwModelPreset> {
    Some(match crate::models::base_model_id(id) {
        "tiny" => DtwModelPreset::Tiny,
        "tiny.en" => DtwModelPreset::TinyEn,
        "base" => DtwModelPreset::Base,
        "base.en" => DtwModelPreset::BaseEn,
        "small" => DtwModelPreset::Small,
        "small.en" => DtwModelPreset::SmallEn,
        "medium" => DtwModelPreset::Medium,
        "medium.en" => DtwModelPreset::MediumEn,
        "large-v3" => DtwModelPreset::LargeV3,
        "large-v3-turbo" => DtwModelPreset::LargeV3Turbo,
        _ => return None,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    /// Index among GPU and iGPU devices, the numbering whisper.cpp's `gpu_device` uses.
    pub index: i32,
    pub name: String,
    pub discrete: bool,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn enumerate_gpus() -> Vec<GpuInfo> {
    use whisper_rs::whisper_rs_sys as sys;
    let mut out = Vec::new();
    // SAFETY: ggml device handles are static registry entries valid for the process; indices come from dev_count.
    unsafe {
        let n = sys::ggml_backend_dev_count();
        for i in 0..n {
            let dev = sys::ggml_backend_dev_get(i);
            let ty = sys::ggml_backend_dev_type(dev);
            let discrete = ty == sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU;
            if !discrete && ty != sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU {
                continue;
            }
            let desc = sys::ggml_backend_dev_description(dev);
            let name = if desc.is_null() {
                String::from("unknown")
            } else {
                CStr::from_ptr(desc).to_string_lossy().into_owned()
            };
            let name = if cfg!(all(feature = "metal", not(feature = "vulkan"))) {
                format!("Metal ({name})")
            } else {
                name
            };
            out.push(GpuInfo {
                index: out.len() as i32,
                name,
                discrete,
            });
        }
    }
    out
}

#[cfg(not(any(feature = "vulkan", feature = "metal")))]
pub fn enumerate_gpus() -> Vec<GpuInfo> {
    Vec::new()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DevicePick {
    Cpu,
    Gpu { index: i32, name: String },
}

/// Discrete GPUs win over integrated ones; `auto` is CPU when no GPU is visible.
pub fn pick_device(want: Device, gpus: &[GpuInfo]) -> DevicePick {
    match want {
        Device::Cpu => DevicePick::Cpu,
        Device::Gpu(n) => {
            let name = gpus
                .iter()
                .find(|g| g.index == n as i32)
                .map(|g| g.name.clone())
                .unwrap_or_else(|| format!("gpu:{n}"));
            DevicePick::Gpu {
                index: n as i32,
                name,
            }
        }
        Device::Auto => gpus
            .iter()
            .find(|g| g.discrete)
            .or_else(|| gpus.first())
            .map(|g| DevicePick::Gpu {
                index: g.index,
                name: g.name.clone(),
            })
            .unwrap_or(DevicePick::Cpu),
    }
}

/// Free device memory in MiB as ggml reports it for the GPU numbered like `enumerate_gpus`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn device_free_mib(index: i32) -> Option<u64> {
    use whisper_rs::whisper_rs_sys as sys;
    let mut n = 0;
    // SAFETY: ggml device handles are static registry entries valid for the process; indices come from dev_count.
    unsafe {
        for i in 0..sys::ggml_backend_dev_count() {
            let dev = sys::ggml_backend_dev_get(i);
            let ty = sys::ggml_backend_dev_type(dev);
            if ty != sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU
                && ty != sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU
            {
                continue;
            }
            if n == index {
                let (mut free, mut total) = (0usize, 0usize);
                sys::ggml_backend_dev_memory(dev, &mut free, &mut total);
                return Some(free as u64 / (1024 * 1024));
            }
            n += 1;
        }
    }
    None
}

#[cfg(not(any(feature = "vulkan", feature = "metal")))]
pub fn device_free_mib(_index: i32) -> Option<u64> {
    None
}

/// ggml-vulkan publishes a device before filling its buffer type (ggml-vulkan.cpp:4470 vs 5195),
/// so a parallel load calls a null pointer; serialise device enumeration, model loads and state creation.
static GGML_INIT: Mutex<()> = Mutex::new(());

static VULKAN_RELEASED: AtomicU64 = AtomicU64::new(0);

/// Vulkan devices destroyed by releases since the process started.
pub fn vulkan_devices_released_total() -> u64 {
    VULKAN_RELEASED.load(Ordering::SeqCst)
}

/// Destroys the cached ggml Vulkan devices nothing uses any more; the caller holds `GGML_INIT`.
#[cfg(feature = "vulkan")]
fn release_vulkan_devices() {
    // SAFETY: no model is resident and GGML_INIT serialises every ggml device user.
    let n = unsafe { whisper_rs::whisper_rs_sys::ggml_backend_vk_release_devices() };
    VULKAN_RELEASED.fetch_add(n.max(0) as u64, Ordering::SeqCst);
    tracing::info!("vulkan devices released: {n}");
}

#[cfg(not(feature = "vulkan"))]
fn release_vulkan_devices() {}

struct Loaded {
    id: &'static str,
    uses_dtw: bool,
    eot: i32,
    /// Whether this context was built on a GPU; only those can raise a device fault.
    on_gpu: bool,
    vram_per_state_mib: Option<u64>,
    /// `None` once a state is retired: after whisper `-7`, or a guest's GPU fault.
    states: Vec<Mutex<Option<WhisperState>>>,
    ctx: WhisperContext,
    warmed: AtomicBool,
    /// Last field: a guest is counted out only after its memory is freed.
    guest: Option<GuestGuard>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    /// Holds the default model; the only backend when pinning is off.
    Primary,
    /// Holds the other models beside a pinned default.
    Guest,
}

/// What the backends sharing one GPU device need to know about each other.
#[derive(Default)]
struct DeviceShared {
    /// Set once the GPU failed: every later load runs on the CPU.
    force_cpu: AtomicBool,
    fell_back_from: Mutex<Option<String>>,
    /// Guest models resident (active or parked) or loading.
    guests: AtomicUsize,
    /// Chunks guests decoded, not yet credited to the recycle count.
    guest_chunks: AtomicU64,
    primary_resident: AtomicBool,
    /// What the primary took at its last GPU load.
    primary_need_mib: AtomicU64,
}

impl DeviceShared {
    /// What the primary still has to take before it is resident.
    fn primary_missing_mib(&self) -> u64 {
        if self.primary_resident.load(Ordering::SeqCst) {
            0
        } else {
            self.primary_need_mib.load(Ordering::SeqCst)
        }
    }
}

/// One guest model counted in `DeviceShared::guests` for as long as it lives.
struct GuestGuard(Arc<DeviceShared>);

impl GuestGuard {
    fn new(shared: &Arc<DeviceShared>) -> GuestGuard {
        shared.guests.fetch_add(1, Ordering::SeqCst);
        GuestGuard(shared.clone())
    }
}

impl Drop for GuestGuard {
    fn drop(&mut self) {
        self.0.guests.fetch_sub(1, Ordering::SeqCst);
    }
}

/// One decode state with its beam-search KV cache, measured on Vulkan and rounded up, in MiB.
fn state_need_mib(id: &str) -> u64 {
    let base = crate::models::base_model_id(id);
    match base.strip_suffix(".en").unwrap_or(base) {
        "large-v1" | "large-v2" | "large-v3" => 1800,
        "large-v3-turbo" => 1000,
        "medium" => 1200,
        _ => 600,
    }
}

/// GPU memory a guest load asks for: its file, one state, a margin and what the default model still needs.
fn guest_need_mib(file_mib: u64, state_mib: u64, primary_missing_mib: u64) -> u64 {
    file_mib
        .saturating_add(state_mib)
        .saturating_add(GUEST_MARGIN_MIB)
        .saturating_add(primary_missing_mib)
}

/// Free memory another guest state needs: `made + 1` footprints less what is taken, plus the margin.
fn next_state_need_mib(made: u64, state_mib: u64, taken_mib: u64) -> u64 {
    made.saturating_add(1)
        .saturating_mul(state_mib)
        .saturating_sub(taken_mib)
        .saturating_add(GUEST_MARGIN_MIB)
}

fn file_mib(path: &std::path::Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len() / (1024 * 1024))
}

pub(crate) fn warmup_clip() -> Vec<f32> {
    WARMUP_PCM
        .chunks_exact(2)
        .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0)
        .collect()
}

/// A guest never moves the process to the CPU: its faulted state is given up instead.
fn device_fault(role: Role, e: &WhisperError) -> ChunkFailure {
    match role {
        Role::Primary => ChunkFailure::DeviceFault(format!("{e} while decoding on the GPU")),
        Role::Guest => {
            ChunkFailure::StateLost("GPU fault while decoding beside the default model".into())
        }
    }
}

/// Idle VAD contexts: a request takes one or builds its own, so none waits for another's run.
struct VadPool<T> {
    idle: Mutex<Vec<T>>,
    max_idle: usize,
}

impl<T> VadPool<T> {
    const MAX_IDLE: usize = 4;

    fn new() -> VadPool<T> {
        VadPool {
            idle: Mutex::new(Vec::new()),
            max_idle: Self::MAX_IDLE,
        }
    }

    fn take(&self) -> Option<T> {
        self.idle.lock().unwrap_or_else(|p| p.into_inner()).pop()
    }

    /// Keeps `item` for reuse, or hands it back when `max_idle` are already idle.
    fn give(&self, item: T) -> Option<T> {
        let mut idle = self.idle.lock().unwrap_or_else(|p| p.into_inner());
        if idle.len() < self.max_idle {
            idle.push(item);
            None
        } else {
            Some(item)
        }
    }
}

/// A model kept resident but inactive (`engine.max_loaded_models` above 1).
struct ParkedModel {
    loaded: Arc<Loaded>,
}

/// whisper.cpp inference: one context and several states per resident model, one of them active.
pub struct WhisperBackend {
    pick: DevicePick,
    role: Role,
    shared: Arc<DeviceShared>,
    /// The default model: every fresh GPU load of it is warmed up.
    warm_model: Option<&'static str>,
    /// The next load tries the original GPU again and falls back to the CPU on any failure.
    retrying: AtomicBool,
    cpu_threads: i32,
    prompt_style: PromptStyle,
    word_timestamps: BTreeMap<String, String>,
    loaded: RwLock<Option<Arc<Loaded>>>,
    parked: Mutex<Vec<ParkedModel>>,
}

/// CPU states split the thread budget: oversubscribed ggml barriers spin and starve each other.
fn decode_threads(cpu_threads: i32, states: usize, on_gpu: bool) -> i32 {
    if on_gpu {
        return cpu_threads;
    }
    (cpu_threads / states.max(1) as i32).max(1)
}

/// The patched ggml backend turns a device exception (out of device memory, device lost) into -100.
pub fn is_device_fault_code(code: i32) -> bool {
    code == -100
}

/// Graph failures (-6 encode, -8 and -9 decode) can be one-off: retried once on the same device, never a fallback.
pub fn is_transient_code(code: i32) -> bool {
    matches!(code, -6 | -8 | -9)
}

fn is_device_fault(e: &WhisperError) -> bool {
    matches!(e, WhisperError::GenericError(c) if is_device_fault_code(*c))
}

fn is_transient(e: &WhisperError) -> bool {
    matches!(e, WhisperError::GenericError(c) if is_transient_code(*c))
}

/// True when a failed GPU load ran out of device memory, judged from the error and the backend log lines.
pub fn is_device_memory_failure(error: &str, log_lines: &[String]) -> bool {
    let says = |t: &str| {
        let t = t.to_ascii_lowercase().replace('_', " ");
        t.contains("outofdevicememory")
            || t.contains("out of device memory")
            || t.contains("failed to allocate")
    };
    says(error) || log_lines.iter().any(|l| says(l))
}

const BACKEND_LOG_KEEP: usize = 128;

static BACKEND_LOG: Mutex<(u64, std::collections::VecDeque<(u64, String)>)> =
    Mutex::new((0, std::collections::VecDeque::new()));

/// Position in the backend log; lines logged after it come back from `backend_log_since`.
pub fn backend_log_marker() -> u64 {
    BACKEND_LOG.lock().unwrap_or_else(|p| p.into_inner()).0
}

pub fn backend_log_since(marker: u64) -> Vec<String> {
    let log = BACKEND_LOG.lock().unwrap_or_else(|p| p.into_inner());
    log.1
        .iter()
        .filter(|(n, _)| *n >= marker)
        .map(|(_, l)| l.clone())
        .collect()
}

fn push_backend_log(line: String) {
    let mut log = BACKEND_LOG.lock().unwrap_or_else(|p| p.into_inner());
    let n = log.0;
    log.0 += 1;
    log.1.push_back((n, line));
    while log.1.len() > BACKEND_LOG_KEEP {
        log.1.pop_front();
    }
}

struct MessageVisitor(String);

impl tracing::field::Visit for MessageVisitor {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = format!("{value:?}");
        }
    }
}

/// Tracing layer that keeps the last whisper.cpp and ggml log lines, so a failed load can be classified.
pub struct BackendLogLayer;

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for BackendLogLayer {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let mut v = MessageVisitor(String::new());
        event.record(&mut v);
        push_backend_log(v.0);
    }
}

/// Per-layer filter for `BackendLogLayer`: whisper-rs's log hooks at info and above.
pub fn backend_log_filter(meta: &tracing::Metadata<'_>) -> bool {
    meta.target().starts_with("whisper_rs") && *meta.level() <= tracing::Level::INFO
}

impl WhisperBackend {
    fn new(
        pick: DevicePick,
        cpu_threads: i32,
        prompt_style: PromptStyle,
        word_timestamps: BTreeMap<String, String>,
    ) -> WhisperBackend {
        WhisperBackend {
            pick,
            role: Role::Primary,
            shared: Arc::default(),
            warm_model: None,
            retrying: AtomicBool::new(false),
            cpu_threads,
            prompt_style,
            word_timestamps,
            loaded: RwLock::new(None),
            parked: Mutex::new(Vec::new()),
        }
    }

    /// A second backend for the other models, on the same device as this one.
    fn guest(&self) -> WhisperBackend {
        WhisperBackend {
            role: Role::Guest,
            shared: self.shared.clone(),
            warm_model: None,
            ..WhisperBackend::new(
                self.pick.clone(),
                self.cpu_threads,
                self.prompt_style,
                self.word_timestamps.clone(),
            )
        }
    }

    fn dtw_for(&self, id: &str) -> Option<DtwModelPreset> {
        let mode = self
            .word_timestamps
            .get(id)
            .or_else(|| self.word_timestamps.get(crate::models::base_model_id(id)));
        // No entry means DTW wherever a preset exists: heuristic timings put words outside speech.
        match mode.map(String::as_str) {
            Some("heuristic") => None,
            _ => dtw_preset(id),
        }
    }

    fn current_pick(&self) -> DevicePick {
        if self.shared.force_cpu.load(Ordering::SeqCst) {
            DevicePick::Cpu
        } else {
            self.pick.clone()
        }
    }

    fn free_mib(pick: &DevicePick) -> Option<u64> {
        match pick {
            DevicePick::Gpu { index, .. } => device_free_mib(*index),
            DevicePick::Cpu => None,
        }
    }

    /// Switches the process to the CPU and remembers the GPU it left; a GPU retry that works switches
    /// back, an unload or a delete does not.
    fn fall_back(&self) {
        if let DevicePick::Gpu { name, .. } = &self.pick
            && !self.shared.force_cpu.swap(true, Ordering::SeqCst)
        {
            *self
                .shared
                .fell_back_from
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = Some(name.clone());
        }
    }

    /// Builds one context with its states on `pick`; the caller holds `GGML_INIT`.
    fn build(
        &self,
        model: &ModelRef,
        states: usize,
        pick: &DevicePick,
    ) -> Result<Loaded, EngineError> {
        let mut params = WhisperContextParameters::new();
        // whisper.cpp:3741 silently disables DTW under flash attention, so they are exclusive.
        let preset = self.dtw_for(model.id);
        let uses_dtw = preset.is_some();
        match preset {
            Some(model_preset) => {
                params.flash_attn(false).dtw_parameters(DtwParameters {
                    mode: DtwMode::ModelPreset { model_preset },
                    ..DtwParameters::default()
                });
            }
            None => {
                params.flash_attn(true);
            }
        }
        match pick {
            DevicePick::Cpu => {
                params.use_gpu(false);
            }
            DevicePick::Gpu { index, .. } => {
                params.use_gpu(true).gpu_device(*index);
            }
        }
        let path = model.path.to_str().ok_or_else(|| {
            EngineError::Load(format!("model path {} is not UTF-8", model.path.display()))
        })?;
        let ctx = WhisperContext::new_with_params(path, params)
            .map_err(|e| EngineError::Load(format!("{}: {e}", model.id)))?;
        let mut made = Vec::new();
        let mut deltas = Vec::new();
        let gated = self.role == Role::Guest && matches!(pick, DevicePick::Gpu { .. });
        for i in 0..states.max(1) {
            let before = Self::free_mib(pick);
            if gated
                && i > 0
                && let Some(free) = before
            {
                let need =
                    next_state_need_mib(i as u64, state_need_mib(model.id), deltas.iter().sum());
                if free < need {
                    tracing::info!(
                        model = model.id,
                        states = i,
                        need_mib = need,
                        free_mib = free,
                        "not enough free GPU memory for another state"
                    );
                    break;
                }
            }
            match ctx.create_state() {
                Ok(s) => {
                    if let (Some(b), Some(a)) = (before, Self::free_mib(pick)) {
                        deltas.push(b.saturating_sub(a));
                    }
                    made.push(Mutex::new(Some(s)));
                }
                Err(e) if i == 0 => {
                    return Err(EngineError::Load(format!(
                        "{}: create state: {e}",
                        model.id
                    )));
                }
                Err(e) => {
                    tracing::warn!(model = model.id, error = %e, state = i, "extra state not created");
                    break;
                }
            }
        }
        let vram_per_state_mib = (!deltas.is_empty()).then(|| {
            let sum: u64 = deltas.iter().sum();
            sum / deltas.len() as u64
        });
        let eot = ctx.token_eot();
        Ok(Loaded {
            id: model.id,
            uses_dtw,
            eot,
            on_gpu: matches!(pick, DevicePick::Gpu { .. }),
            vram_per_state_mib,
            states: made,
            ctx,
            warmed: AtomicBool::new(false),
            guest: None,
        })
    }

    fn drop_loaded(&self, old: Option<Arc<Loaded>>) {
        let _guard = GGML_INIT.lock().unwrap_or_else(|p| p.into_inner());
        drop(old);
        self.release_if_empty();
    }

    /// Releases the Vulkan devices when no model, active or parked, remains in either backend;
    /// the caller holds `GGML_INIT`.
    fn release_if_empty(&self) {
        let none_active = self
            .loaded
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .is_none();
        let none_parked = self
            .parked
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_empty();
        let empty = none_active && none_parked;
        let other_holds = match self.role {
            Role::Primary => {
                self.shared.primary_resident.store(!empty, Ordering::SeqCst);
                self.shared.guests.load(Ordering::SeqCst) > 0
            }
            Role::Guest => self.shared.primary_resident.load(Ordering::SeqCst),
        };
        if empty && !other_holds {
            release_vulkan_devices();
        }
    }

    /// Decodes one chunk on `state`; the caller decides what a device fault does to the process.
    fn decode_on(
        &self,
        loaded: &Loaded,
        state: usize,
        task: &ChunkTask,
        abort: &AtomicBool,
    ) -> Result<ChunkOut, ChunkFailure> {
        let mut guard = loaded.states[state]
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let Some(st) = guard.as_mut() else {
            return Err(ChunkFailure::StateLost("state was retired".into()));
        };
        let threads = decode_threads(self.cpu_threads, loaded.states.len(), loaded.on_gpu);
        // Compacted decodes run at offset 0; seek_cs still reports the original span start.
        let decoded = if task.pieces.len() >= 2 {
            let compacted = pipeline::compact(&task.audio, &task.pieces);
            decode_chunk(
                loaded,
                st,
                &compacted.audio,
                0,
                &task.opts,
                task.language.as_deref(),
                threads,
                self.prompt_style,
                abort,
            )
            .map(|mut out| {
                out.segments = pipeline::remap_segments(out.segments, &compacted.map, 0.0);
                for seg in &mut out.segments {
                    seg.seek_cs = (task.span.start / 160) as i64;
                }
                out
            })
        } else {
            let audio = &task.audio[task.span.start..task.span.end];
            decode_chunk(
                loaded,
                st,
                audio,
                task.span.start,
                &task.opts,
                task.language.as_deref(),
                threads,
                self.prompt_style,
                abort,
            )
        };
        match decoded {
            Ok(out) => Ok(out),
            Err(DecodeFailure::Aborted) => Err(ChunkFailure::Aborted),
            Err(DecodeFailure::Whisper(WhisperError::GenericError(-7))) => {
                *guard = None;
                Err(ChunkFailure::StateLost(
                    "KV cache allocation failed (-7)".into(),
                ))
            }
            Err(DecodeFailure::Whisper(e)) if loaded.on_gpu && is_device_fault(&e) => {
                if self.role == Role::Guest {
                    *guard = None;
                }
                Err(device_fault(self.role, &e))
            }
            Err(DecodeFailure::Whisper(e)) if loaded.on_gpu && is_transient(&e) => {
                Err(ChunkFailure::Transient(e.to_string()))
            }
            Err(DecodeFailure::Whisper(e)) => Err(ChunkFailure::Failed(e.to_string())),
            Err(DecodeFailure::Prompt(e)) => Err(ChunkFailure::KeywordsTooLong {
                needed: e.needed,
                limit: e.limit,
            }),
        }
    }
}

impl Backend for WhisperBackend {
    fn load(&self, model: &ModelRef, states: usize) -> Result<LoadReport, EngineError> {
        let started = Instant::now();
        let reused = {
            let mut parked = self.parked.lock().unwrap_or_else(|p| p.into_inner());
            parked
                .iter()
                .position(|p| p.loaded.id == model.id)
                .map(|i| parked.remove(i).loaded)
        };
        if let Some(loaded) = reused {
            let report = LoadReport {
                load_ms: started.elapsed().as_millis() as u64,
                states: loaded
                    .states
                    .iter()
                    .filter(|s| s.lock().is_ok_and(|g| g.is_some()))
                    .count()
                    .max(1),
                vram_per_state_mib: loaded.vram_per_state_mib,
                fell_back: None,
            };
            *self.loaded.write().unwrap_or_else(|p| p.into_inner()) = Some(loaded);
            tracing::info!(model = model.id, ms = report.load_ms, "model reactivated");
            return Ok(report);
        }
        let _guard = GGML_INIT.lock().unwrap_or_else(|p| p.into_inner());
        let retrying = self.retrying.swap(false, Ordering::SeqCst);
        let pick = if retrying {
            self.pick.clone()
        } else {
            self.current_pick()
        };
        // What a guest on a GPU needs and what is free; `None` for every other load.
        let room =
            (self.role == Role::Guest && matches!(pick, DevicePick::Gpu { .. })).then(|| {
                let missing = if self.shared.primary_resident.load(Ordering::SeqCst) {
                    0
                } else {
                    self.shared.primary_need_mib.load(Ordering::SeqCst)
                };
                let state = state_need_mib(model.id);
                let need = guest_need_mib(file_mib(&model.path), state, missing);
                (need, Self::free_mib(&pick))
            });
        let refused = |need_mib, free_mib| EngineError::NoGpuMemory {
            model: model.id.to_string(),
            need_mib,
            free_mib,
        };
        if let Some((need, Some(free))) = room
            && free < need
        {
            return Err(refused(need, free));
        }
        let guest = (self.role == Role::Guest).then(|| GuestGuard::new(&self.shared));
        let free_before = (self.role == Role::Primary)
            .then(|| Self::free_mib(&pick))
            .flatten();
        let marker = backend_log_marker();
        let mut fell_back = None;
        let mut built = match self.build(model, states, &pick) {
            Ok(b) => {
                if retrying && b.on_gpu {
                    self.shared.force_cpu.store(false, Ordering::SeqCst);
                    *self
                        .shared
                        .fell_back_from
                        .lock()
                        .unwrap_or_else(|p| p.into_inner()) = None;
                }
                b
            }
            Err(gpu_err)
                if self.role == Role::Primary
                    && matches!(pick, DevicePick::Gpu { .. })
                    && (retrying
                        || is_device_memory_failure(
                            &gpu_err.to_string(),
                            &backend_log_since(marker),
                        )) =>
            {
                tracing::warn!(model = model.id, error = %gpu_err, "GPU load failed; retrying on the CPU");
                let gpu_msg = gpu_err.to_string();
                let b = self
                    .build(model, states, &DevicePick::Cpu)
                    .map_err(|_| gpu_err)?;
                self.fall_back();
                self.parked
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .clear();
                fell_back = Some(format!(
                    "GPU load of {} failed ({}); fell back to the CPU",
                    model.id,
                    gpu_msg.trim_start_matches("could not load model: ")
                ));
                b
            }
            Err(e) => {
                return Err(match room {
                    Some((need, free))
                        if is_device_memory_failure(&e.to_string(), &backend_log_since(marker)) =>
                    {
                        refused(need, free.unwrap_or(0))
                    }
                    _ => e,
                });
            }
        };
        built.guest = guest;
        if let Some(before) = free_before
            && built.on_gpu
            && let Some(after) = Self::free_mib(&pick)
        {
            self.shared
                .primary_need_mib
                .store(before.saturating_sub(after), Ordering::SeqCst);
        }
        let report = LoadReport {
            load_ms: started.elapsed().as_millis() as u64,
            states: built.states.len(),
            vram_per_state_mib: built.vram_per_state_mib,
            fell_back,
        };
        tracing::info!(
            model = model.id,
            dtw = built.uses_dtw,
            gpu = built.on_gpu,
            states = report.states,
            vram_per_state_mib = ?report.vram_per_state_mib,
            ms = report.load_ms,
            "model loaded"
        );
        *self.loaded.write().unwrap_or_else(|p| p.into_inner()) = Some(Arc::new(built));
        if self.role == Role::Primary {
            self.shared.primary_resident.store(true, Ordering::SeqCst);
        }
        Ok(report)
    }

    fn try_gpu_again(&self) {
        self.retrying.store(true, Ordering::SeqCst);
    }

    fn devices_released(&self) -> Option<u64> {
        matches!(self.current_pick(), DevicePick::Gpu { .. }).then(vulkan_devices_released_total)
    }

    fn unload(&self) {
        let old = self
            .loaded
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        let parked: Vec<ParkedModel> =
            std::mem::take(&mut *self.parked.lock().unwrap_or_else(|p| p.into_inner()));
        let _guard = GGML_INIT.lock().unwrap_or_else(|p| p.into_inner());
        drop(old);
        drop(parked);
        self.release_if_empty();
    }

    fn park(&self) {
        let old = self
            .loaded
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(loaded) = old {
            self.parked
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(ParkedModel { loaded });
        }
    }

    fn evict(&self, id: &str) {
        let gone = {
            let mut parked = self.parked.lock().unwrap_or_else(|p| p.into_inner());
            parked
                .iter()
                .position(|p| p.loaded.id == id)
                .map(|i| parked.remove(i))
        };
        let _guard = GGML_INIT.lock().unwrap_or_else(|p| p.into_inner());
        drop(gone);
        self.release_if_empty();
    }

    fn drop_active(&self) {
        let old = self
            .loaded
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        self.drop_loaded(old);
    }

    fn device(&self) -> Option<DeviceStatus> {
        let fell_back_from = self
            .shared
            .fell_back_from
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        Some(match self.current_pick() {
            DevicePick::Cpu => DeviceStatus {
                fell_back_from,
                ..DeviceStatus::default()
            },
            DevicePick::Gpu { index, name } => DeviceStatus {
                name,
                index: Some(index),
                fell_back_from,
            },
        })
    }

    fn run(
        &self,
        state: usize,
        task: &ChunkTask,
        abort: &AtomicBool,
    ) -> Result<ChunkOut, ChunkFailure> {
        let loaded = self
            .loaded
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
            .ok_or_else(|| ChunkFailure::Failed("no model loaded".into()))?;
        let out = self.decode_on(&loaded, state, task, abort);
        if self.role == Role::Guest {
            self.shared.guest_chunks.fetch_add(1, Ordering::SeqCst);
        }
        if matches!(out, Err(ChunkFailure::DeviceFault(_))) {
            self.fall_back();
        }
        out
    }

    fn warm_up(&self, model: &ModelRef, states: usize) {
        if self.role != Role::Primary || self.warm_model != Some(model.id) {
            return;
        }
        let Some(loaded) = self
            .loaded
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
        else {
            return;
        };
        // A reactivated parked copy was warmed when it was built.
        if !loaded.on_gpu || loaded.warmed.swap(true, Ordering::SeqCst) {
            return;
        }
        let started = Instant::now();
        let audio = Arc::new(warmup_clip());
        let task = ChunkTask {
            span: Span {
                start: 0,
                end: audio.len(),
            },
            audio,
            pieces: Arc::default(),
            opts: Arc::default(),
            language: None,
        };
        let mut failed = false;
        for state in 0..states.min(loaded.states.len()) {
            // Not `run`: a fault here is only a warning, so it must not move the process to the CPU.
            if let Err(e) = self.decode_on(&loaded, state, &task, &AtomicBool::new(false)) {
                tracing::warn!(model = model.id, state, error = ?e, "warm-up decode failed");
                failed = true;
            }
        }
        if !failed {
            tracing::info!(
                model = model.id,
                states,
                ms = started.elapsed().as_millis() as u64,
                "model warmed up"
            );
        }
    }

    fn recycle_blocked(&self) -> bool {
        self.role == Role::Primary && self.shared.guests.load(Ordering::SeqCst) > 0
    }

    fn take_foreign_chunks(&self) -> u64 {
        match self.role {
            Role::Primary => self.shared.guest_chunks.swap(0, Ordering::SeqCst),
            Role::Guest => 0,
        }
    }
}

/// whisper.cpp inference. With a whisper default pinned, `sched` only ever sees it and `guests`
/// runs every other whisper model beside it.
pub struct WhisperEngine<B: Backend = WhisperBackend> {
    pick: DevicePick,
    sched: Scheduler<B>,
    guests: Option<Scheduler<B>>,
    pinned_id: Option<&'static str>,
    vad_path: Option<PathBuf>,
    vad_default: bool,
    vad: VadPool<Box<WhisperVadContext>>,
    vad_failed: AtomicBool,
    prompt_style: PromptStyle,
    /// Runs the Cohere models; Linux only.
    helper: Option<CohereSched>,
    /// The configured default model, when it resolves.
    default_id: Option<&'static str>,
    default_load: DefaultLoad,
    cohere: Mutex<CohereReport>,
}

/// Whisper's loads of the default model, for `default_model_state`.
#[derive(Default)]
struct DefaultLoad {
    /// Calls under way that load it when it is not resident.
    pending: AtomicUsize,
    /// How the last load failed, until one works.
    failed: Mutex<Option<DefaultModelState>>,
}

/// The helper's scheduler; dropping it leaves no child behind.
struct CohereSched {
    sched: Arc<Scheduler<HelperBackend>>,
    /// Held by a background load and by an unload, so that no load outlives an unload.
    turn: Arc<Mutex<()>>,
    self_load: Option<SelfLoad>,
}

/// The thread that loads a default refused for GPU memory.
struct SelfLoad {
    stop: Sender<()>,
    thread: JoinHandle<()>,
}

impl CohereSched {
    fn new(helper: HelperBackend, cfg: SchedulerConfig) -> CohereSched {
        CohereSched {
            sched: Arc::new(Scheduler::new(helper, cfg)),
            turn: Arc::default(),
            self_load: None,
        }
    }
}

impl Drop for CohereSched {
    fn drop(&mut self) {
        let backend = self.sched.backend();
        backend.retire();
        backend.close();
        if let Some(SelfLoad { stop, thread }) = self.self_load.take() {
            drop(stop);
            let _ = thread.join();
        }
    }
}

/// Every `every`, loads or respawns a model refused for GPU memory once it fits, until `stop`
/// is dropped.
fn self_load(
    sched: &Scheduler<HelperBackend>,
    turn: &Mutex<()>,
    every: Duration,
    stop: &Receiver<()>,
) {
    while stop.recv_timeout(every) == Err(RecvTimeoutError::Timeout) {
        let backend = sched.backend();
        let Some(model) = backend.refused_model_with_room() else {
            continue;
        };
        let loaded = sched
            .status(DeviceStatus::default())
            .models
            .iter()
            .any(|m| m.id == model.id);
        if loaded {
            backend.revive();
            continue;
        }
        let _turn = turn.lock().unwrap_or_else(|p| p.into_inner());
        if backend.waiting_for_memory() {
            // The backend records and logs the outcome of the start.
            let _ = sched.load_model(model);
        }
    }
}

/// The residency and recycle limits the config asks of the schedulers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Limits {
    max_loaded: usize,
    /// `None` never unloads an idle model.
    idle: Option<Duration>,
    /// Decoded chunks before the GPU device is recreated; 0 = never.
    recycle_after: u64,
    recycle_quiet: Duration,
}

/// Only a GPU device is recycled; only a pinned whisper default must be quiet before an idle recycle.
fn scheduler_limits(cfg: &EngineConfig, pinned_whisper: bool, gpu: bool) -> Limits {
    Limits {
        max_loaded: cfg.max_loaded_models,
        idle: (cfg.idle_unload_secs > 0).then(|| Duration::from_secs(cfg.idle_unload_secs)),
        recycle_after: if gpu { cfg.recycle_after_chunks } else { 0 },
        recycle_quiet: if pinned_whisper {
            PINNED_RECYCLE_QUIET
        } else {
            Duration::ZERO
        },
    }
}

/// The scheduler that owns a model.
enum Sched<'a, B: Backend> {
    Whisper(&'a Scheduler<B>),
    Cohere(&'a Scheduler<HelperBackend>),
}

/// True when the pinned default is a whisper model: only then do guests run beside it.
fn pins_whisper(pinned_id: Option<&str>) -> bool {
    pinned_id.is_some_and(|id| !is_cohere(id))
}

/// `reserve` is the whisper backends' shared state when a whisper default is pinned.
fn helper_config(
    pick: &DevicePick,
    gpus: &[GpuInfo],
    default_model: Option<&'static str>,
    reserve: Option<Arc<DeviceShared>>,
) -> HelperConfig {
    let (device, index) = match pick {
        DevicePick::Gpu { index, name } => (Some(name.clone()), Some(*index)),
        DevicePick::Cpu => (None, None),
    };
    // The helper counts the devices of one description in this order.
    let device_ordinal = gpus
        .iter()
        .filter(|g| Some(g.index) < index && Some(&g.name) == device.as_ref())
        .count();
    HelperConfig {
        helper: asr_helper::helper_path(),
        device,
        device_ordinal,
        timing: Timing::default(),
        free_mib: Box::new(move || {
            let _guard = GGML_INIT.lock().unwrap_or_else(|p| p.into_inner());
            index.and_then(device_free_mib)
        }),
        reserve_mib: Box::new(move || {
            reserve
                .as_deref()
                .map_or(0, DeviceShared::primary_missing_mib)
        }),
        default_model,
        env: Vec::new(),
    }
}

struct VadConfig {
    path: Option<PathBuf>,
    default: bool,
}

#[derive(Default)]
struct DefaultModel {
    /// Warmed up after each load.
    id: Option<&'static str>,
    /// Kept resident beside the other models.
    pinned: bool,
}

impl WhisperEngine {
    pub fn new(device: Device, cpu_threads: i32, sched_cfg: SchedulerConfig) -> WhisperEngine {
        Self::build(
            device,
            cpu_threads,
            EngineConfig::default().vocabulary_prompt,
            sched_cfg,
            BTreeMap::new(),
            VadConfig {
                path: None,
                default: false,
            },
            DefaultModel::default(),
        )
    }

    fn build(
        device: Device,
        cpu_threads: i32,
        prompt_style: PromptStyle,
        sched_cfg: SchedulerConfig,
        word_timestamps: BTreeMap<String, String>,
        vad: VadConfig,
        default: DefaultModel,
    ) -> WhisperEngine {
        whisper_rs::install_logging_hooks();
        let gpus = {
            let _guard = GGML_INIT.lock().unwrap_or_else(|p| p.into_inner());
            enumerate_gpus()
        };
        for g in &gpus {
            tracing::debug!(index = g.index, name = %g.name, discrete = g.discrete, "gpu device");
        }
        let pick = pick_device(device, &gpus);
        match &pick {
            DevicePick::Cpu => tracing::info!(device = "cpu", "engine device"),
            DevicePick::Gpu { index, name } => {
                tracing::info!(device = %format!("gpu:{index}"), name = %name, "engine device")
            }
        }
        let mut backend =
            WhisperBackend::new(pick.clone(), cpu_threads, prompt_style, word_timestamps);
        backend.warm_model = default.id;
        let pinned_id = default.id.filter(|_| default.pinned);
        let whisper_pinned = pins_whisper(pinned_id);
        let guests = whisper_pinned.then(|| Scheduler::new(backend.guest(), sched_cfg));
        let reserve = whisper_pinned.then(|| backend.shared.clone());
        let helper = cfg!(target_os = "linux").then(|| {
            let cfg = SchedulerConfig {
                states: 1,
                ..sched_cfg
            };
            let helper = HelperBackend::new(helper_config(&pick, &gpus, default.id, reserve));
            CohereSched::new(helper, cfg)
        });
        WhisperEngine {
            pick,
            sched: Scheduler::new(backend, sched_cfg),
            guests,
            pinned_id,
            vad_path: vad.path,
            vad_default: vad.default,
            vad: VadPool::new(),
            vad_failed: AtomicBool::new(false),
            prompt_style,
            helper,
            default_id: default.id,
            default_load: DefaultLoad::default(),
            cohere: Mutex::default(),
        }
    }

    /// Engine wired from the config: device, threads, states, word-timestamp modes and the VAD model.
    pub fn from_config(cfg: &Config, registry: &Registry) -> WhisperEngine {
        let vad_path = registry.locate_file(&cfg.vad.model);
        if cfg.vad.enabled && vad_path.is_none() {
            tracing::warn!(model = %cfg.vad.model, "VAD model not found; VAD is off");
        }
        let default = registry.resolve(&cfg.engine.default_model);
        if cfg.engine.pin_default_model
            && let Err(e) = &default
        {
            tracing::warn!(error = %e, "engine.default_model does not resolve; running unpinned");
        }
        let default = DefaultModel {
            id: default.ok().map(|e| e.id),
            pinned: cfg.engine.pin_default_model,
        };
        let mut engine = Self::build(
            cfg.engine.device,
            cfg.engine.cpu_threads,
            cfg.engine.vocabulary_prompt,
            SchedulerConfig {
                states: cfg.engine.states,
                max_interactive_waiting: cfg.server.max_interactive_waiting,
            },
            cfg.models.word_timestamps.clone(),
            VadConfig {
                path: vad_path,
                default: cfg.vad.enabled,
            },
            default,
        );
        let gpu = matches!(engine.pick(), DevicePick::Gpu { .. });
        engine.apply_limits(scheduler_limits(
            &cfg.engine,
            pins_whisper(engine.pinned_id),
            gpu,
        ));
        // A Cohere default takes no memory from whisper's budget: `primary_need_mib` stays 0.
        if let Some(id) = engine.pinned_id.filter(|id| !is_cohere(id)) {
            // Until the first load measures it: the file plus one decode buffer per state.
            let need = registry.resolve_installed(id).map_or(0, |(_, path)| {
                file_mib(&path) + state_need_mib(id) * cfg.engine.states as u64
            });
            let shared = &engine.sched.backend().shared;
            shared.primary_need_mib.store(need, Ordering::SeqCst);
        }
        engine.sched.configure_gpu_retry(
            (cfg.engine.gpu_retry_secs > 0).then(|| Duration::from_secs(cfg.engine.gpu_retry_secs)),
        );
        if cfg.engine.preload {
            engine = engine.with_self_load(SELF_LOAD_EVERY);
        }
        engine
    }
}

impl<B: Backend> WhisperEngine<B> {
    /// Engine over any backend, CPU device and no VAD; the seam tests use.
    pub fn with_backend(backend: B, sched_cfg: SchedulerConfig) -> WhisperEngine<B> {
        WhisperEngine {
            pick: DevicePick::Cpu,
            sched: Scheduler::new(backend, sched_cfg),
            guests: None,
            pinned_id: None,
            vad_path: None,
            vad_default: false,
            vad: VadPool::new(),
            vad_failed: AtomicBool::new(false),
            prompt_style: PromptStyle::default(),
            helper: None,
            default_id: None,
            default_load: DefaultLoad::default(),
            cohere: Mutex::default(),
        }
    }

    /// Adds the Cohere engine over `helper`.
    pub fn with_helper(
        mut self,
        helper: HelperBackend,
        sched_cfg: SchedulerConfig,
    ) -> WhisperEngine<B> {
        let sched_cfg = SchedulerConfig {
            states: 1,
            ..sched_cfg
        };
        self.helper = Some(CohereSched::new(helper, sched_cfg));
        self
    }

    /// Loads or respawns a pinned Cohere default refused for GPU memory, looking every `every`.
    pub fn with_self_load(mut self, every: Duration) -> WhisperEngine<B> {
        if let Some(helper) = &mut self.helper
            && self.pinned_id.is_some_and(is_cohere)
        {
            helper.sched.backend().enable_self_loading();
            let (sched, turn) = (helper.sched.clone(), helper.turn.clone());
            let (stop, stopped) = mpsc::channel();
            let thread = std::thread::Builder::new()
                .name("hark-asr-load".into())
                .spawn(move || self_load(&sched, &turn, every, &stopped))
                .expect("spawn self-load thread");
            helper.self_load = Some(SelfLoad { stop, thread });
        }
        self
    }

    /// Like `with_backend`, with `pinned_id` held by `primary` and every other model by `guests`;
    /// a Cohere `pinned_id` takes no guests, as in `from_config`.
    pub fn with_backends(
        primary: B,
        guests: B,
        pinned_id: &'static str,
        sched_cfg: SchedulerConfig,
    ) -> WhisperEngine<B> {
        WhisperEngine {
            guests: pins_whisper(Some(pinned_id)).then(|| Scheduler::new(guests, sched_cfg)),
            pinned_id: Some(pinned_id),
            default_id: Some(pinned_id),
            ..Self::with_backend(primary, sched_cfg)
        }
    }

    /// The scheduler that owns model `id`.
    fn sched_for(&self, id: &str) -> Sched<'_, B> {
        if let Some(helper) = &self.helper
            && is_cohere(id)
        {
            return Sched::Cohere(&helper.sched);
        }
        Sched::Whisper(match &self.guests {
            Some(guests) if self.pinned_id != Some(id) => guests,
            _ => &self.sched,
        })
    }

    fn apply_limits(&self, limits: Limits) {
        self.configure_residency(limits.max_loaded, limits.idle);
        self.sched.configure_recycle_quiet(limits.recycle_quiet);
        self.sched.configure_recycle(limits.recycle_after);
    }

    /// With guests, `idle` and `max_loaded` apply to them; a pinned default takes one of the
    /// `max_loaded` places and is never idled out.
    fn configure_residency(&self, max_loaded: usize, idle: Option<Duration>) {
        match &self.guests {
            Some(guests) => {
                self.sched.configure_residency(1, None);
                let others = match self.pinned_id {
                    Some(_) => max_loaded.saturating_sub(1).max(1),
                    None => max_loaded,
                };
                guests.configure_residency(others, idle);
            }
            None => self.sched.configure_residency(max_loaded, idle),
        }
        if let Some(helper) = &self.helper {
            let pinned = self.pinned_id.is_some_and(is_cohere);
            helper
                .sched
                .configure_residency(1, idle.filter(|_| !pinned));
        }
    }

    fn run_chunk(&self, req: ChunkRequest) -> Result<ChunkDone, EngineError> {
        let id = req.model.id;
        self.watch_default(id, || match self.sched_for(id) {
            Sched::Cohere(sched) => {
                let (audio, span) = (req.task.audio.clone(), req.task.span);
                sched.run_chunk(req).map_err(|e| {
                    // A run that failed for want of a child keeps the type of the refused start,
                    // and one that lost two children says so.
                    let e = match e {
                        EngineError::Run(_) => sched
                            .backend()
                            .take_run_error(&audio, span, id)
                            .unwrap_or(e),
                        other => other,
                    };
                    unavailable(id, e)
                })
            }
            Sched::Whisper(sched) => {
                let done = sched.run_chunk(req);
                if !std::ptr::eq(sched, &self.sched) {
                    // Guest chunks count toward the primary's recycle, which may be asleep.
                    self.sched.nudge();
                }
                done
            }
        })
    }

    /// Runs `call`, which loads model `id` when it is not resident, noting how the default fares.
    fn watch_default<T>(
        &self,
        id: &str,
        call: impl FnOnce() -> Result<T, EngineError>,
    ) -> Result<T, EngineError> {
        if self.default_id != Some(id) {
            return call();
        }
        self.default_load.pending.fetch_add(1, Ordering::SeqCst);
        let done = call();
        match &done {
            Ok(_) => *self.default_failure() = None,
            Err(e @ (EngineError::Load(_) | EngineError::NoGpuMemory { .. })) => {
                *self.default_failure() = Some(DefaultModelState::because("failed", e));
            }
            Err(_) => {}
        }
        self.default_load.pending.fetch_sub(1, Ordering::SeqCst);
        done
    }

    fn default_failure(&self) -> std::sync::MutexGuard<'_, Option<DefaultModelState>> {
        self.default_load
            .failed
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// Held by whatever loads or unloads the Cohere model.
    fn cohere_turn(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        self.helper
            .as_ref()
            .map(|h| h.turn.lock().unwrap_or_else(|p| p.into_inner()))
    }

    /// Loads a Cohere model through `load`. The scheduler counts it loaded after its child is
    /// gone, so a child is started then, or the reason returned.
    fn load_cohere(
        &self,
        backend: &HelperBackend,
        id: &'static str,
        load: impl FnOnce() -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        // No unload comes between the two.
        let _turn = self.cohere_turn();
        load()
            .and_then(|()| backend.ensure_child())
            .map_err(|e| unavailable(id, e))
    }

    fn cohere_lock(&self) -> std::sync::MutexGuard<'_, CohereReport> {
        self.cohere.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn record_request(&self, id: &'static str, run_secs: f64, audio_secs: f64) {
        match self.sched_for(id) {
            Sched::Cohere(sched) => sched.record_request(id, run_secs, audio_secs),
            Sched::Whisper(sched) => sched.record_request(id, run_secs, audio_secs),
        }
    }

    pub fn pick(&self) -> &DevicePick {
        &self.pick
    }

    fn device_status(&self) -> DeviceStatus {
        if let Some(d) = self.sched.backend().device() {
            return d;
        }
        match &self.pick {
            DevicePick::Cpu => DeviceStatus::default(),
            DevicePick::Gpu { index, name } => DeviceStatus {
                name: name.clone(),
                index: Some(*index),
                fell_back_from: None,
            },
        }
    }

    /// Speech regions from one Silero pass, or `None` when VAD is unavailable or failed.
    fn detect_speech(&self, audio: &[f32]) -> Option<SpeechRegions> {
        let path = self.vad_path.as_ref()?;
        if self.vad_failed.load(Ordering::SeqCst) {
            return None;
        }
        let mut ctx = match self.vad.take() {
            Some(ctx) => ctx,
            None => {
                let _guard = GGML_INIT.lock().unwrap_or_else(|p| p.into_inner());
                let mut params = WhisperVadContextParams::new();
                params.set_use_gpu(false);
                // Silero's graph is tiny; extra threads spin on ggml barriers and stall concurrent requests.
                params.set_n_threads(1);
                match path
                    .to_str()
                    .filter(|p| !p.contains('\0'))
                    .ok_or(WhisperError::NullPointer)
                    .and_then(|p| WhisperVadContext::new(p, params))
                {
                    Ok(ctx) => Box::new(ctx),
                    Err(e) => {
                        tracing::warn!(error = %e, "VAD model failed to load; VAD is off");
                        self.vad_failed.store(true, Ordering::SeqCst);
                        return None;
                    }
                }
            }
        };
        let level = crate::audio::level_for_vad(audio);
        let mut guard_params = WhisperVadParams::new();
        guard_params.set_min_speech_duration(guard::GUARD_MIN_SPEECH_MS);
        let regions = ctx
            .detect_speech(&level)
            .and_then(|()| {
                let plan = region_list(ctx.segments_from_probabilities(WhisperVadParams::new())?);
                let guard = region_list(ctx.segments_from_probabilities(guard_params)?);
                Ok(SpeechRegions { plan, guard })
            })
            .map_err(|e| tracing::warn!(error = %e, "VAD run failed; decoding without VAD"))
            .ok();
        if regions.is_some() {
            drop(self.vad.give(ctx));
        }
        regions
    }
}

/// Segments as (start, end) pairs in centiseconds.
fn region_list(segs: whisper_rs::WhisperVadSegments) -> Vec<(f32, f32)> {
    (0..segs.num_segments())
        .filter_map(|i| segs.get_segment(i))
        .map(|s| (s.start, s.end))
        .collect()
}

/// VAD regions in centiseconds from one Silero pass: `plan` with whisper.cpp's default parameters, `guard` with GUARD_MIN_SPEECH_MS.
pub(crate) struct SpeechRegions {
    pub plan: Vec<(f32, f32)>,
    pub guard: Vec<(f32, f32)>,
}

/// Adds the guests' report to the primary's; `degraded`, `device` and `recycle_failures` stay the primary's.
fn merge_guests(report: &mut StatusReport, guests: StatusReport) {
    report.models.extend(guests.models.into_iter().map(|mut m| {
        m.chunks_since_recycle = None;
        m.recycles = None;
        m
    }));
    report.queues.interactive += guests.queues.interactive;
    report.queues.batch += guests.queues.batch;
    report.queues.live += guests.queues.live;
    let after = report
        .running
        .iter()
        .map(|r| r.state + 1)
        .max()
        .unwrap_or(0);
    report
        .running
        .extend(guests.running.into_iter().map(|mut r| {
            r.state += after;
            r
        }));
    report.aborted_chunks += guests.aborted_chunks;
    // RFC 3339 UTC times order as text.
    if let Some(e) = guests.last_error
        && report.last_error.as_ref().is_none_or(|p| p.time < e.time)
    {
        report.last_error = Some(e);
    }
}

/// Request language wins; otherwise detect per chunk until one yields text, then pin it.
struct LanguagePin {
    request: Option<String>,
    pinned: Option<String>,
}

impl LanguagePin {
    fn for_chunk(&self) -> Option<String> {
        self.request.clone().or_else(|| self.pinned.clone())
    }

    fn record(&mut self, out: &ChunkOut, used: &Option<String>) -> ChunkReport {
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

impl<B: Backend> Transcriber for WhisperEngine<B> {
    fn preload(&self, model: &ModelRef) -> Result<(), EngineError> {
        let loaded = self.watch_default(model.id, || match self.sched_for(model.id) {
            Sched::Cohere(sched) => {
                self.load_cohere(sched.backend(), model.id, || sched.preload(model.clone()))
            }
            Sched::Whisper(sched) => sched.preload(model.clone()),
        });
        // Leaves a VAD context in the pool for the first request.
        self.detect_speech(&warmup_clip());
        loaded
    }

    fn load_model(&self, model: &ModelRef) -> Result<(), EngineError> {
        self.watch_default(model.id, || match self.sched_for(model.id) {
            Sched::Cohere(sched) => self.load_cohere(sched.backend(), model.id, || {
                sched.load_model(model.clone())
            }),
            Sched::Whisper(sched) => sched.load_model(model.clone()),
        })
    }

    fn unload_model(&self, id: &str) -> Result<bool, EngineError> {
        if self.default_id == Some(id) {
            *self.default_failure() = None;
        }
        match self.sched_for(id) {
            Sched::Cohere(sched) => {
                let _turn = self.cohere_turn();
                sched.backend().forget();
                let was = sched.unload_model(id);
                // A start that was in flight may have recorded its refusal since.
                sched.backend().forget();
                was
            }
            Sched::Whisper(sched) => sched.unload_model(id),
        }
    }

    fn set_deleting(&self, id: &str, on: bool) {
        match self.sched_for(id) {
            Sched::Cohere(sched) => {
                sched.set_deleting(id, on);
                if on {
                    // Ends the child and any start in flight, then the wait for memory.
                    sched.backend().drop_active();
                }
            }
            Sched::Whisper(sched) => sched.set_deleting(id, on),
        }
    }

    fn note_failure(&self, request_id: &str, model: &str, error: &EngineError) {
        let Some(reason) = error.failure_code().filter(|_| is_cohere(model)) else {
            return;
        };
        let message = strip_paths(&error.to_string());
        tracing::warn!(request_id, reason, detail = %message, "cohere request failed");
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let mut report = self.cohere_lock();
        let failures = &mut report.failures;
        *match error {
            EngineError::UnsupportedLanguage { .. } => &mut failures.unsupported_language,
            EngineError::NoGpuMemory { .. } => &mut failures.insufficient_gpu_memory,
            EngineError::Load(_) | EngineError::Unavailable { .. } => {
                &mut failures.model_unavailable
            }
            EngineError::Crashed { .. } => &mut failures.model_crashed,
            _ => &mut failures.transcription_failed,
        } += 1;
        report.last_failure = Some(CohereFailure {
            reason,
            message,
            time: rfc3339_utc(secs),
        });
    }

    fn cohere(&self) -> CohereReport {
        self.cohere_lock().clone()
    }

    fn default_model_state(&self) -> DefaultModelState {
        let Some(id) = self.default_id else {
            return DefaultModelState::of("not_loaded");
        };
        if let Some(helper) = &self.helper
            && is_cohere(id)
        {
            return match helper.sched.backend().health() {
                Health::Ready => DefaultModelState::of("ready"),
                Health::Loading => DefaultModelState::of("loading"),
                // A load is under way that has not reached the helper yet.
                Health::NotLoaded if self.default_load.pending.load(Ordering::SeqCst) > 0 => {
                    DefaultModelState::of("loading")
                }
                Health::NotLoaded => DefaultModelState::of("not_loaded"),
                Health::Down(Down::NoMemory {
                    model,
                    need_mib,
                    free_mib,
                }) => DefaultModelState::because(
                    "waiting_for_gpu_memory",
                    &EngineError::NoGpuMemory {
                        model,
                        need_mib,
                        free_mib,
                    },
                ),
                Health::Down(Down::Unavailable(detail)) => DefaultModelState::because(
                    "failed",
                    &unavailable(id, EngineError::Load(detail)),
                ),
                Health::Down(Down::Crashed(why)) => DefaultModelState {
                    reason: Some("model_crashed"),
                    message: Some(format!("{id} crashed: {why}")),
                    ..DefaultModelState::of("failed")
                },
            };
        }
        let report = match self.sched_for(id) {
            Sched::Cohere(sched) => sched.status(self.device_status()),
            Sched::Whisper(sched) => sched.status(self.device_status()),
        };
        if report.models.iter().any(|m| m.id == id) {
            DefaultModelState::of("ready")
        } else if self.default_load.pending.load(Ordering::SeqCst) > 0 {
            DefaultModelState::of("loading")
        } else {
            self.default_failure()
                .clone()
                .unwrap_or_else(|| DefaultModelState::of("not_loaded"))
        }
    }

    fn begin_shutdown(&self) {
        if let Some(helper) = &self.helper {
            helper.sched.backend().stop_self_loading();
        }
    }

    fn status(&self) -> StatusReport {
        let mut report = self.sched.status(self.device_status());
        if let Some(guests) = &self.guests {
            merge_guests(&mut report, guests.status(self.device_status()));
            report.degraded |= !guests.is_alive();
        }
        // The helper never makes the daemon degraded; its idle state adds no `running` entry.
        if let Some(helper) = &self.helper {
            let mut helper = helper.sched.status(self.device_status());
            helper.running.retain(|r| r.status != "idle");
            merge_guests(&mut report, helper);
        }
        // The scheduler still counts a Cohere model loaded after its child is gone.
        if let Some(id) = self.default_id.filter(|id| is_cohere(id))
            && self.default_model_state().state != "ready"
        {
            for model in report.models.iter_mut().filter(|m| m.id == id) {
                model.active = false;
            }
        }
        report
    }

    fn transcribe(
        &self,
        model: &ModelRef,
        audio: &[f32],
        opts: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        self.run(&TranscribeRequest {
            id: "direct".into(),
            lane: Lane::Interactive,
            model: model.clone(),
            audio: Arc::new(audio.to_vec()),
            opts: opts.clone(),
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }

    fn plan_chunks(
        &self,
        audio: &[f32],
        opts: &DecodeOptions,
        cancel: &AtomicBool,
    ) -> Option<Vec<Span>> {
        if cancel.load(Ordering::SeqCst) {
            return None;
        }
        if audio.len() < MIN_SAMPLES {
            return Some(Vec::new());
        }
        let want_vad = opts.vad.unwrap_or(self.vad_default);
        let regions = want_vad
            .then(|| self.detect_speech(audio))
            .flatten()
            .map(|r| r.plan);
        if cancel.load(Ordering::SeqCst) {
            return None;
        }
        Some(match regions {
            Some(regions) => pipeline::plan_vad_chunks(&regions, audio.len()),
            None => pipeline::plan_fixed_chunks(audio.len()),
        })
    }

    fn run_job_chunk(&self, chunk: &JobChunk) -> Result<ChunkOut, EngineError> {
        let done = self.run_chunk(ChunkRequest {
            request_id: chunk.job_id.clone(),
            lane: Lane::Batch,
            model: chunk.model.clone(),
            chunk: chunk.index,
            task: ChunkTask {
                audio: chunk.audio.clone(),
                span: chunk.span,
                pieces: Arc::new(Vec::new()),
                opts: chunk.opts.clone(),
                language: chunk.language.clone(),
            },
            admit: false,
            last: chunk.last,
            cancel: chunk.cancel.clone(),
        });
        let done = done.inspect_err(|e| self.note_failure(&chunk.job_id, chunk.model.id, e))?;
        self.record_request(
            chunk.model.id,
            done.run_secs,
            chunk.span.len() as f64 / f64::from(crate::audio::SAMPLE_RATE),
        );
        Ok(done.out)
    }

    fn run(&self, req: &TranscribeRequest) -> Result<Transcription, EngineError> {
        if !is_cohere(req.model.id) {
            return self.run_model(req);
        }
        self.check_language(&req.id, req.model.id, req.opts.language.as_deref())?;
        self.run_model(req)
            .inspect_err(|e| self.note_failure(&req.id, req.model.id, e))
    }
}

impl<B: Backend> WhisperEngine<B> {
    /// Transcribes the request on the model it names.
    fn run_model(&self, req: &TranscribeRequest) -> Result<Transcription, EngineError> {
        let audio: &[f32] = &req.audio;
        let opts = &req.opts;
        let cohere = is_cohere(req.model.id);
        let mut result = Transcription {
            language: opts.language.clone(),
            ..Default::default()
        };
        if audio.len() < MIN_SAMPLES {
            return Ok(result);
        }
        let want_vad = opts.vad.unwrap_or(self.vad_default);
        let speech = self.detect_speech(audio);
        if req.cancel.load(Ordering::SeqCst) {
            return Err(EngineError::Cancelled);
        }
        if speech.as_ref().is_some_and(|r| r.guard.is_empty()) {
            tracing::info!("no speech detected; skipped decoding");
            return Ok(result);
        }
        let speech_secs = speech
            .as_ref()
            .map(|r| guard::regions_secs(&r.guard))
            .unwrap_or_default();
        let regions = if want_vad {
            speech.as_ref().map(|r| r.plan.as_slice())
        } else {
            None
        };
        let decoded_end;
        let mut lang = LanguagePin {
            request: opts.language.clone(),
            pinned: None,
        };
        let shared_opts = Arc::new(opts.clone());
        let mut segments: Vec<Segment> = Vec::new();
        let mut chunk_no = 0usize;
        let mut run_secs = 0.0f64;
        let mut queue_wait = 0.0f64;
        let mut run = |span: Span,
                       pieces: Vec<Span>,
                       last: bool,
                       segments: &mut Vec<Segment>|
         -> Result<ChunkOut, EngineError> {
            if req.cancel.load(Ordering::SeqCst) {
                return Err(EngineError::Cancelled);
            }
            let used = lang.for_chunk();
            let done = self.run_chunk(ChunkRequest {
                request_id: req.id.clone(),
                lane: req.lane,
                model: req.model.clone(),
                chunk: chunk_no,
                task: ChunkTask {
                    audio: req.audio.clone(),
                    span,
                    pieces: Arc::new(pieces),
                    opts: shared_opts.clone(),
                    language: used.clone(),
                },
                admit: chunk_no == 0,
                last,
                cancel: req.cancel.clone(),
            })?;
            chunk_no += 1;
            run_secs += done.run_secs;
            queue_wait += done.queue_wait_secs;
            let out = done.out;
            let mut report = lang.record(&out, &used);
            report.offset_secs = span.start as f64 / f64::from(crate::audio::SAMPLE_RATE);
            report.duration_secs = span.len() as f64 / f64::from(crate::audio::SAMPLE_RATE);
            result.chunks.push(report);
            segments.extend(out.segments.iter().cloned());
            Ok(out)
        };
        match regions {
            Some(regions) => {
                let plan = pipeline::plan_vad_chunks_compacted(regions, audio.len());
                decoded_end = plan.last().map_or(0, |(span, _)| span.end);
                let n = plan.len();
                for (i, (span, pieces)) in plan.into_iter().enumerate() {
                    run(span, pieces, i + 1 == n, &mut segments)?;
                }
            }
            None => {
                let decode_end = guard::decode_end(&speech_secs, audio.len());
                decoded_end = decode_end;
                let mut cursor = 0usize;
                while decode_end - cursor >= MIN_CHUNK {
                    let is_last = pipeline::window_is_last(decode_end, cursor);
                    let end = if is_last {
                        decode_end
                    } else {
                        cursor + MAX_CHUNK
                    };
                    let span = Span { start: cursor, end };
                    let mut chunk_segments = Vec::new();
                    run(span, Vec::new(), is_last, &mut chunk_segments)?;
                    let advance = pipeline::plan_advance(
                        &mut chunk_segments,
                        cursor as f64 / f64::from(crate::audio::SAMPLE_RATE),
                        span.len(),
                        is_last,
                        MIN_ADVANCE,
                    );
                    segments.extend(chunk_segments);
                    if is_last {
                        break;
                    }
                    cursor += advance;
                }
            }
        }
        if !speech_secs.is_empty() {
            segments = unvoiced_guard(segments, &speech_secs, cohere);
        }
        // Cohere takes no prompt, so it has none to echo.
        if !cohere
            && let Some(prompt) = initial_prompt(opts, self.prompt_style, usize::MAX, &|_| 0)
                .ok()
                .flatten()
        {
            let (kept, n) = guard::drop_prompt_echo(segments, &prompt, &vocabulary_terms(opts));
            segments = kept;
            if n > 0 {
                tracing::info!("dropped prompt echo words={n}");
            }
        }
        // Last speech, not the decoded end: a clip cut mid-word ends its speech before the decoded tail.
        let end_secs = speech_secs
            .iter()
            .map(|r| r.1)
            .reduce(f64::max)
            .unwrap_or(decoded_end as f64 / f64::from(crate::audio::SAMPLE_RATE));
        let (kept, n) = guard::drop_end_repeat(segments, end_secs);
        segments = kept;
        if n > 0 {
            tracing::info!("dropped end repeat words={n}");
        }
        let (mut segments, repetitions) = pipeline::finalize_segments(segments);
        pipeline::correct_segments(&mut segments, &opts.corrections);
        for r in &repetitions {
            tracing::warn!(
                phrase_words = r.phrase_words,
                count = r.count,
                start = format_args!("{:.1}", r.start),
                end = format_args!("{:.1}", r.end),
                "repetition loop collapsed"
            );
        }
        result.language = lang
            .request
            .clone()
            .or(lang.pinned.clone())
            .or_else(|| result.chunks.iter().find_map(|c| c.language.clone()));
        result.segments = segments;
        result.repetitions = repetitions;
        result.queue_wait_secs = queue_wait;
        self.record_request(
            req.model.id,
            run_secs,
            audio.len() as f64 / f64::from(crate::audio::SAMPLE_RATE),
        );
        Ok(result)
    }
}

enum DecodeFailure {
    Aborted,
    Whisper(WhisperError),
    Prompt(PromptTooLong),
}

impl From<WhisperError> for DecodeFailure {
    fn from(e: WhisperError) -> Self {
        DecodeFailure::Whisper(e)
    }
}

/// Handed to whisper.cpp as the abort callback's user data; lives on the caller's stack for one `full`.
struct AbortCtx<'a> {
    flag: &'a AtomicBool,
    tripped: AtomicBool,
}

/// ggml aborts the graph step when this returns true (whisper.cpp:2463 and :2985).
unsafe extern "C" fn abort_trampoline(user_data: *mut std::ffi::c_void) -> bool {
    // SAFETY: user_data is the &AbortCtx we passed to whisper.cpp, alive for the whole `full` call.
    let ctx = unsafe { &*(user_data as *const AbortCtx) };
    let stop = ctx.flag.load(Ordering::SeqCst);
    if stop {
        ctx.tripped.store(true, Ordering::SeqCst);
    }
    stop
}

/// Start of a repair re-decode relative to the chunk start, 500 ms before a loop's first segment.
const REPAIR_LEAD_SECS: f64 = 0.5;
/// `entropy_thold` of the repair pass: widened so whisper's temperature fallback trips on a loop.
const REPAIR_ENTROPY_THOLD: f32 = 2.9;

/// Where a repetition or collapsed-timestamp run starts in `segments`, minus the lead.
/// The result is clamped to the chunk start.
pub fn repair_start(segments: &[Segment], chunk_start_secs: f64) -> Option<f64> {
    let (_, reports) = pipeline::guard_repetitions(segments.to_vec());
    let repeats = reports.iter().map(|r| r.start);
    let collapsed = pipeline::collapsed_runs(segments, pipeline::COLLAPSED_REPAIR_MIN_WORDS)
        .into_iter()
        .map(|(start, _)| start);
    let earliest = repeats.chain(collapsed).reduce(f64::min)?;
    Some((earliest - REPAIR_LEAD_SECS).max(chunk_start_secs))
}

/// Originals before `from` trimmed to the cut, then `repaired` minus words repeated at the junction,
/// then originals starting after the repair when it stops over 1 s short of `chunk_end`.
pub fn splice_repair(
    original: Vec<Segment>,
    repaired: Vec<Segment>,
    from: f64,
    chunk_end: f64,
) -> Vec<Segment> {
    if repaired.is_empty() {
        return original;
    }
    let cut = repaired
        .iter()
        .map(|s| s.start)
        .fold(f64::INFINITY, f64::min);
    let repair_end = repaired.iter().map(|s| s.end).fold(f64::MIN, f64::max);
    let tail: Vec<Segment> = if repair_end < chunk_end - 1.0 {
        original
            .iter()
            .filter(|s| s.start >= repair_end)
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    let mut out: Vec<Segment> = Vec::new();
    for mut s in original.into_iter().filter(|s| s.start < from) {
        if s.end > cut {
            let had_words = !s.words.is_empty();
            s.end = cut.max(s.start);
            s.words.retain(|w| w.start < cut);
            for w in &mut s.words {
                w.end = w.end.min(cut);
            }
            if had_words {
                if s.words.is_empty() {
                    continue;
                }
                let words = std::mem::take(&mut s.words);
                s = pipeline::with_words(s, words);
            }
        }
        out.push(s);
    }
    let kept_words: Vec<pipeline::Word> = out.iter().flat_map(|s| s.words.clone()).collect();
    let repaired_words: Vec<pipeline::Word> =
        repaired.iter().flat_map(|s| s.words.clone()).collect();
    let mut to_drop = pipeline::junction_overlap(&kept_words, &repaired_words);
    for mut s in repaired {
        let n = s.words.len();
        if to_drop == 0 || n == 0 {
            out.push(s);
        } else if n > to_drop {
            let words = s.words.split_off(to_drop);
            to_drop = 0;
            out.push(pipeline::with_words(s, words));
        } else {
            to_drop -= n;
        }
    }
    out.extend(tail);
    out
}

/// Segments of the last `full` call on `state`, on the absolute timeline.
fn collect_segments(
    loaded: &Loaded,
    state: &WhisperState,
    offset_samples: usize,
) -> Result<Vec<Segment>, DecodeFailure> {
    let offset_secs = offset_samples as f64 / f64::from(crate::audio::SAMPLE_RATE);
    let mut segments = Vec::new();
    for i in 0..state.full_n_segments() {
        let Some(seg) = state.get_segment(i) else {
            continue;
        };
        let text = seg.to_str_lossy()?.into_owned();
        let mut tokens = Vec::new();
        for j in 0..seg.n_tokens() {
            let Some(tok) = seg.get_token(j) else {
                continue;
            };
            let d = tok.token_data();
            tokens.push(TokenInfo {
                id: d.id,
                bytes: tok.to_bytes().map(<[u8]>::to_vec).unwrap_or_default(),
                t0: d.t0,
                t1: d.t1,
                t_dtw: d.t_dtw,
                plog: d.plog,
            });
        }
        segments.push(Segment {
            id: 0,
            seek_cs: (offset_samples / 160) as i64,
            start: offset_secs + seg.start_timestamp() as f64 * 0.01,
            end: offset_secs + seg.end_timestamp() as f64 * 0.01,
            text,
            tokens: tokens.iter().map(|t| t.id).collect(),
            avg_logprob: pipeline::mean_logprob(&tokens, loaded.eot),
            no_speech_prob: f64::from(seg.no_speech_probability()),
            words: pipeline::words_from_tokens(
                &tokens,
                loaded.eot,
                loaded.uses_dtw,
                offset_secs,
                offset_secs + seg.end_timestamp() as f64 * 0.01,
            ),
        });
    }
    Ok(segments)
}

/// Decode parameters shared by the main pass and the repair pass.
fn make_params<'a>(
    opts: &DecodeOptions,
    prompt: Option<&'a str>,
    threads: i32,
    abort_ctx: &'a AbortCtx<'_>,
    language: Option<&'a str>,
) -> FullParams<'a, 'a> {
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    params.set_token_timestamps(true);
    params.set_suppress_blank(true);
    params.set_no_context(true);
    params.set_temperature(opts.temperature);
    params.set_temperature_inc(0.2);
    params.set_entropy_thold(2.4);
    params.set_logprob_thold(-1.0);
    params.set_no_speech_thold(0.6);
    params.set_n_threads(threads);
    params.set_language(language);
    if let Some(p) = prompt {
        params.set_initial_prompt(p);
    }
    // SAFETY: abort_ctx outlives every `full` of the caller, and the callback only reads atomics.
    unsafe {
        params.set_abort_callback(Some(abort_trampoline));
        params.set_abort_callback_user_data(abort_ctx as *const AbortCtx as *mut std::ffi::c_void);
    }
    params
}

/// The initial prompt of a request: profile terms, keywords and the request prompt in `style`, without NUL prompts.
fn initial_prompt(
    opts: &DecodeOptions,
    style: PromptStyle,
    limit: usize,
    count: &dyn Fn(&str) -> usize,
) -> Result<Option<String>, PromptTooLong> {
    pipeline::build_initial_prompt(
        &opts.vocabulary,
        &opts.keywords,
        opts.prompt.as_deref(),
        style,
        limit,
        count,
    )
    .map(|p| p.filter(|p| !p.contains('\0')))
}

/// Prompt tokens whisper.cpp keeps after the prev marker: max_prompt_ctx - 1 (whisper.cpp:7152).
fn prompt_token_limit(n_text_ctx: i32) -> usize {
    ((n_text_ctx.max(2) / 2) as usize).saturating_sub(1)
}

/// Profile terms, keywords, then the terms of a list-style request prompt, exact duplicates removed.
fn vocabulary_terms(opts: &DecodeOptions) -> Vec<String> {
    let mut terms = opts.vocabulary.clone();
    terms.extend(opts.keywords.iter().cloned());
    if let Some(p) = opts.prompt.as_deref() {
        terms.extend(pipeline::prompt_terms(p));
    }
    let mut seen = HashSet::new();
    terms.retain(|t| seen.insert(t.clone()));
    terms
}

#[allow(clippy::too_many_arguments)]
fn decode_chunk(
    loaded: &Loaded,
    state: &mut WhisperState,
    audio: &[f32],
    offset_samples: usize,
    opts: &DecodeOptions,
    language: Option<&str>,
    threads: i32,
    style: PromptStyle,
    abort: &AtomicBool,
) -> Result<ChunkOut, DecodeFailure> {
    let limit = prompt_token_limit(loaded.ctx.n_text_ctx());
    let count = |t: &str| {
        loaded
            .ctx
            .tokenize(t, t.len() + 8)
            .map_or(t.len(), |v| v.len())
    };
    let prompt = initial_prompt(opts, style, limit, &count).map_err(DecodeFailure::Prompt)?;
    let terms = vocabulary_terms(opts);
    let abort_ctx = AbortCtx {
        flag: abort,
        tripped: AtomicBool::new(false),
    };
    let ran = state.full(
        make_params(opts, prompt.as_deref(), threads, &abort_ctx, language),
        audio,
    );
    // A tripped callback means whisper stopped early, so even an Ok result may be truncated.
    if abort_ctx.tripped.load(Ordering::SeqCst) {
        return Err(DecodeFailure::Aborted);
    }
    ran?;

    let detected = whisper_rs::get_lang_str(state.full_lang_id_from_state()).map(str::to_string);
    let mut segments = collect_segments(loaded, state, offset_samples)?;

    let chunk_start = offset_samples as f64 / f64::from(crate::audio::SAMPLE_RATE);
    let chunk_end = chunk_start + audio.len() as f64 / f64::from(crate::audio::SAMPLE_RATE);
    if let Some(from) = repair_start(&segments, chunk_start) {
        let rel = (((from - chunk_start) * f64::from(crate::audio::SAMPLE_RATE)) as usize)
            .min(audio.len());
        if audio.len() - rel >= pipeline::MIN_CHUNK {
            let pinned = language.map(str::to_string).or_else(|| detected.clone());
            let mut repair = make_params(
                opts,
                prompt.as_deref(),
                threads,
                &abort_ctx,
                pinned.as_deref(),
            );
            repair.set_n_max_text_ctx(0);
            repair.set_entropy_thold(REPAIR_ENTROPY_THOLD);
            let ran = state.full(repair, &audio[rel..]);
            if abort_ctx.tripped.load(Ordering::SeqCst) {
                return Err(DecodeFailure::Aborted);
            }
            match ran {
                Ok(()) => {
                    let repaired = collect_segments(loaded, state, offset_samples + rel)?;
                    let original_from: Vec<Segment> =
                        segments.iter().filter(|s| s.end > from).cloned().collect();
                    let before = pipeline::damage(&original_from);
                    let after = pipeline::damage(&repaired);
                    if after < before {
                        tracing::info!(
                            from = format_args!("{from:.1}"),
                            damage_before = before,
                            damage_after = after,
                            "re-decoded a looped span"
                        );
                        segments = splice_repair(segments, repaired, from, chunk_end);
                    } else {
                        tracing::warn!(
                            from = format_args!("{from:.1}"),
                            "repair pass looped too; keeping the original"
                        );
                    }
                }
                Err(e @ WhisperError::GenericError(-7)) => return Err(e.into()),
                Err(e) if is_device_fault(&e) || is_transient(&e) => return Err(e.into()),
                Err(e) => tracing::warn!(error = %e, "repair decode failed; keeping the original"),
            }
        }
    }
    let (mut segments, dropped) = pipeline::drop_collapsed_tail(segments, chunk_end);
    if dropped > 0 {
        tracing::info!("dropped collapsed tail words={dropped}");
    }
    if !terms.is_empty() {
        for seg in &mut segments {
            seg.text = pipeline::canonical_case(&seg.text, &terms);
            for w in &mut seg.words {
                w.word = pipeline::canonical_case(&w.word, &terms);
            }
        }
    }
    Ok(ChunkOut { segments, detected })
}

#[cfg(test)]
mod tests;

/// Routing and status with a pinned default, over fake backends.
#[cfg(test)]
mod pinned_tests;
