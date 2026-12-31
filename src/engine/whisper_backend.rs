//! `WhisperBackend`: model loading, residency, CPU fallback and chunk decoding on whisper.cpp.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use whisper_rs::{
    DtwMode, DtwModelPreset, DtwParameters, WhisperContext, WhisperContextParameters, WhisperError,
    WhisperState,
};

use super::backend_log::{backend_log_marker, backend_log_since};
use super::decode::{DecodeFailure, decode_chunk};
use super::gpu::{
    DevicePick, GGML_INIT, device_free_mib, release_vulkan_devices, vulkan_devices_released_total,
};
use super::{EngineError, ModelRef, warmup_clip};
use crate::pipeline::{self, PromptStyle, Span};
use crate::scheduler::{Backend, ChunkFailure, ChunkOut, ChunkTask, DeviceStatus, LoadReport};
use crate::sys::{lock, read_lock, write_lock};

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

/// What one decode state takes, and the headroom a guest load leaves, in MiB.
const GUEST_MARGIN_MIB: u64 = 512;

pub(super) struct Loaded {
    id: &'static str,
    pub(super) uses_dtw: bool,
    pub(super) eot: i32,
    /// Whether this context was built on a GPU; only those can raise a device fault.
    on_gpu: bool,
    vram_per_state_mib: Option<u64>,
    /// `None` once a state is retired: after whisper `-7`, or a guest's GPU fault.
    pub(super) states: Vec<Mutex<Option<WhisperState>>>,
    pub(super) ctx: WhisperContext,
    warmed: AtomicBool,
    /// Last field: a guest is counted out only after its memory is freed.
    guest: Option<GuestGuard>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    /// Holds the default model; the only backend when pinning is off.
    Primary,
    /// Holds the other models beside a pinned default.
    Guest,
}

/// What the backends sharing one GPU device need to know about each other.
#[derive(Default)]
pub(super) struct DeviceShared {
    /// Set once the GPU failed: every later load runs on the CPU.
    force_cpu: AtomicBool,
    fell_back_from: Mutex<Option<String>>,
    /// Guest models resident (active or parked) or loading.
    pub(super) guests: AtomicUsize,
    /// Chunks guests decoded, not yet credited to the recycle count.
    pub(super) guest_chunks: AtomicU64,
    pub(super) primary_resident: AtomicBool,
    /// What the primary took at its last GPU load.
    pub(super) primary_need_mib: AtomicU64,
}

impl DeviceShared {
    /// What the primary still has to take before it is resident.
    pub(super) fn primary_missing_mib(&self) -> u64 {
        if self.primary_resident.load(Ordering::SeqCst) {
            0
        } else {
            self.primary_need_mib.load(Ordering::SeqCst)
        }
    }
}

/// One guest model counted in `DeviceShared::guests` for as long as it lives.
pub(super) struct GuestGuard(Arc<DeviceShared>);

impl GuestGuard {
    pub(super) fn new(shared: &Arc<DeviceShared>) -> GuestGuard {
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
pub(super) fn state_need_mib(id: &str) -> u64 {
    let base = crate::models::base_model_id(id);
    match base.strip_suffix(".en").unwrap_or(base) {
        "large-v1" | "large-v2" | "large-v3" => 1800,
        "large-v3-turbo" => 1000,
        "medium" => 1200,
        _ => 600,
    }
}

/// GPU memory a guest load asks for: its file, one state, a margin and what the default model still needs.
pub(super) fn guest_need_mib(file_mib: u64, state_mib: u64, primary_missing_mib: u64) -> u64 {
    file_mib
        .saturating_add(state_mib)
        .saturating_add(GUEST_MARGIN_MIB)
        .saturating_add(primary_missing_mib)
}

/// Free memory another guest state needs: `made + 1` footprints less what is taken, plus the margin.
pub(super) fn next_state_need_mib(made: u64, state_mib: u64, taken_mib: u64) -> u64 {
    made.saturating_add(1)
        .saturating_mul(state_mib)
        .saturating_sub(taken_mib)
        .saturating_add(GUEST_MARGIN_MIB)
}

pub(super) fn file_mib(path: &std::path::Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len() / (1024 * 1024))
}

/// A guest never moves the process to the CPU: its faulted state is given up instead.
pub(super) fn device_fault(role: Role, e: &WhisperError) -> ChunkFailure {
    match role {
        Role::Primary => ChunkFailure::DeviceFault(format!("{e} while decoding on the GPU")),
        Role::Guest => {
            ChunkFailure::StateLost("GPU fault while decoding beside the default model".into())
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
    pub(super) shared: Arc<DeviceShared>,
    /// The default model: every fresh GPU load of it is warmed up.
    pub(super) warm_model: Option<&'static str>,
    /// The next load tries the original GPU again and falls back to the CPU on any failure.
    retrying: AtomicBool,
    cpu_threads: i32,
    prompt_style: PromptStyle,
    word_timestamps: BTreeMap<String, String>,
    pub(super) loaded: RwLock<Option<Arc<Loaded>>>,
    parked: Mutex<Vec<ParkedModel>>,
}

/// CPU states split the thread budget: oversubscribed ggml barriers spin and starve each other.
pub(super) fn decode_threads(cpu_threads: i32, states: usize, on_gpu: bool) -> i32 {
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

pub(super) fn is_device_fault(e: &WhisperError) -> bool {
    matches!(e, WhisperError::GenericError(c) if is_device_fault_code(*c))
}

pub(super) fn is_transient(e: &WhisperError) -> bool {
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

impl WhisperBackend {
    pub(super) fn new(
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
    pub(super) fn guest(&self) -> WhisperBackend {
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

    pub(super) fn current_pick(&self) -> DevicePick {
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
    pub(super) fn fall_back(&self) {
        if let DevicePick::Gpu { name, .. } = &self.pick
            && !self.shared.force_cpu.swap(true, Ordering::SeqCst)
        {
            *lock(&self.shared.fell_back_from) = Some(name.clone());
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
        let _guard = lock(&GGML_INIT);
        drop(old);
        self.release_if_empty();
    }

    /// Releases the Vulkan devices when no model, active or parked, remains in either backend;
    /// the caller holds `GGML_INIT`.
    fn release_if_empty(&self) {
        let none_active = read_lock(&self.loaded).is_none();
        let none_parked = lock(&self.parked).is_empty();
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
        let mut guard = lock(&loaded.states[state]);
        let Some(st) = guard.as_mut() else {
            return Err(ChunkFailure::StateLost("state was retired".into()));
        };
        let threads = decode_threads(self.cpu_threads, loaded.states.len(), loaded.on_gpu);
        // Compacted decodes run at offset 0; seek_cs still reports the original span start.
        let compacted =
            (task.pieces.len() >= 2).then(|| pipeline::compact(&task.audio, &task.pieces));
        let (audio, offset) = match &compacted {
            Some(c) => (c.audio.as_slice(), 0),
            None => (&task.audio[task.span.start..task.span.end], task.span.start),
        };
        let decoded = decode_chunk(
            loaded,
            st,
            audio,
            offset,
            &task.opts,
            task.language.as_deref(),
            threads,
            self.prompt_style,
            abort,
        )
        .map(|mut out| {
            if let Some(c) = &compacted {
                out.segments = pipeline::remap_segments(out.segments, &c.map, 0.0);
                for seg in &mut out.segments {
                    seg.seek_cs = (task.span.start / 160) as i64;
                }
            }
            out
        });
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
            let mut parked = lock(&self.parked);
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
            *write_lock(&self.loaded) = Some(loaded);
            tracing::info!(model = model.id, ms = report.load_ms, "model reactivated");
            return Ok(report);
        }
        let _guard = lock(&GGML_INIT);
        let retrying = self.retrying.swap(false, Ordering::SeqCst);
        let pick = if retrying {
            self.pick.clone()
        } else {
            self.current_pick()
        };
        // What a guest on a GPU needs and what is free; `None` for every other load.
        let room =
            (self.role == Role::Guest && matches!(pick, DevicePick::Gpu { .. })).then(|| {
                let missing = self.shared.primary_missing_mib();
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
                    *lock(&self.shared.fell_back_from) = None;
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
                lock(&self.parked).clear();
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
        *write_lock(&self.loaded) = Some(Arc::new(built));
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
        let old = write_lock(&self.loaded).take();
        let parked: Vec<ParkedModel> = std::mem::take(&mut *lock(&self.parked));
        let _guard = lock(&GGML_INIT);
        drop(old);
        drop(parked);
        self.release_if_empty();
    }

    fn park(&self) {
        let old = write_lock(&self.loaded).take();
        if let Some(loaded) = old {
            lock(&self.parked).push(ParkedModel { loaded });
        }
    }

    fn evict(&self, id: &str) {
        let gone = {
            let mut parked = lock(&self.parked);
            parked
                .iter()
                .position(|p| p.loaded.id == id)
                .map(|i| parked.remove(i))
        };
        let _guard = lock(&GGML_INIT);
        drop(gone);
        self.release_if_empty();
    }

    fn drop_active(&self) {
        let old = write_lock(&self.loaded).take();
        self.drop_loaded(old);
    }

    fn device(&self) -> Option<DeviceStatus> {
        let fell_back_from = lock(&self.shared.fell_back_from).clone();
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
        let loaded = read_lock(&self.loaded)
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
        let Some(loaded) = read_lock(&self.loaded).clone() else {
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
