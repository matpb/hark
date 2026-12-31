//! `Transcriber` and `WhisperEngine`, which routes each request to a backend and runs it.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use whisper_rs::WhisperVadContext;

use crate::asr_helper::{Down, Health, HelperBackend};
use crate::config::{Config, Device, EngineConfig};
use crate::guard;
use crate::models::{Registry, catalog_entry, supports_language};
use crate::pipeline::{
    self, MAX_CHUNK, MIN_ADVANCE, MIN_CHUNK, PromptStyle, RepetitionReport, Segment, Span,
    Transcription,
};
use crate::redact::strip_paths;
use crate::scheduler::{
    Backend, ChunkDone, ChunkOut, ChunkRequest, ChunkTask, DeviceStatus, Lane, Scheduler,
    SchedulerConfig, StatusReport, rfc3339_utc,
};
use crate::sys::lock;

mod backend_log;
mod cohere;
mod decode;
mod gpu;
mod types;
mod vad;
mod whisper_backend;

pub use backend_log::{BackendLogLayer, backend_log_filter};
pub use gpu::{
    DevicePick, GpuInfo, device_free_mib, enumerate_gpus, pick_device,
    vulkan_devices_released_total,
};
pub use types::{
    CohereFailure, CohereFailures, CohereReport, DecodeOptions, DefaultModelState, EngineError,
    JobChunk, ModelRef, TranscribeRequest,
};
pub(crate) use types::{IS_DEFAULT, LanguagePin};
pub use whisper_backend::{WhisperBackend, dtw_preset};

use cohere::{CohereSched, helper_config, is_cohere, unavailable};
use decode::{initial_prompt, vocabulary_terms};
use gpu::GGML_INIT;
use vad::VadPool;
use whisper_backend::{file_mib, state_need_mib};

pub const MIN_SAMPLES: usize = MIN_CHUNK;

/// 3 s of speech (16 kHz mono s16le) decoded once after a load so the first request is warm.
const WARMUP_PCM: &[u8] = include_bytes!("../assets/warmup.s16le");

/// How long the default model must be unused before an idle device recycle, when it is pinned.
const PINNED_RECYCLE_QUIET: Duration = Duration::from_secs(60);
/// How often a default refused for GPU memory is checked for room.
const SELF_LOAD_EVERY: Duration = Duration::from_secs(10);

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
            s.shift(offset);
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

pub(crate) fn warmup_clip() -> Vec<f32> {
    WARMUP_PCM
        .chunks_exact(2)
        .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0)
        .collect()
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

struct VadConfig {
    path: Option<PathBuf>,
    default: bool,
}

struct DefaultModel {
    /// Warmed up after each load.
    id: Option<&'static str>,
    /// Kept resident beside the other models.
    pinned: bool,
}

impl WhisperEngine {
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
            let _guard = lock(&GGML_INIT);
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
        lock(&self.default_load.failed)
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
        let (segments, repetitions) = post_process(
            segments,
            &speech_secs,
            decoded_end,
            opts,
            self.prompt_style,
            cohere,
        );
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

/// The passes over the decoded segments of a request: guards, final assembly and corrections.
fn post_process(
    mut segments: Vec<Segment>,
    speech_secs: &[(f64, f64)],
    decoded_end: usize,
    opts: &DecodeOptions,
    prompt_style: PromptStyle,
    cohere: bool,
) -> (Vec<Segment>, Vec<RepetitionReport>) {
    if !speech_secs.is_empty() {
        segments = unvoiced_guard(segments, speech_secs, cohere);
    }
    // Cohere takes no prompt, so it has none to echo.
    if !cohere
        && let Some(prompt) = initial_prompt(opts, prompt_style, usize::MAX, &|_| 0)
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
    (segments, repetitions)
}

#[cfg(test)]
mod tests;

/// Routing and status with a pinned default, over fake backends.
#[cfg(test)]
mod pinned_tests;
