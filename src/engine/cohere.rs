//! The Cohere side of `WhisperEngine`: the helper's scheduler, its loads and its GPU reserve.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use super::gpu::{DevicePick, GGML_INIT, GpuInfo, device_free_mib};
use super::whisper_backend::DeviceShared;
use super::{CohereReport, EngineError, WhisperEngine};
use crate::asr_helper::{self, HelperBackend, HelperConfig, Timing};
use crate::models::{Family, catalog_entry};
use crate::redact::strip_paths;
use crate::scheduler::{Backend, DeviceStatus, Scheduler, SchedulerConfig};
use crate::sys::lock;

/// A helper load failure in the words a client may see.
pub(super) fn unavailable(model: &'static str, error: EngineError) -> EngineError {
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

pub(super) fn is_cohere(id: &str) -> bool {
    catalog_entry(id).is_some_and(|e| e.family == Family::Cohere)
}

/// The helper's scheduler; dropping it leaves no child behind.
pub(super) struct CohereSched {
    pub(super) sched: Arc<Scheduler<HelperBackend>>,
    /// Held by a background load and by an unload, so that no load outlives an unload.
    pub(super) turn: Arc<Mutex<()>>,
    pub(super) self_load: Option<SelfLoad>,
}

/// The thread that loads a default refused for GPU memory.
pub(super) struct SelfLoad {
    stop: Sender<()>,
    thread: JoinHandle<()>,
}

impl CohereSched {
    pub(super) fn new(helper: HelperBackend, cfg: SchedulerConfig) -> CohereSched {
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
        let _turn = lock(turn);
        if backend.waiting_for_memory() {
            // The backend records and logs the outcome of the start.
            let _ = sched.load_model(model);
        }
    }
}

/// `reserve` is the whisper backends' shared state when a whisper default is pinned.
pub(super) fn helper_config(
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
            let _guard = lock(&GGML_INIT);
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

impl<B: Backend> WhisperEngine<B> {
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

    /// Held by whatever loads or unloads the Cohere model.
    pub(super) fn cohere_turn(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        self.helper.as_ref().map(|h| lock(&h.turn))
    }

    /// Loads a Cohere model through `load`. The scheduler counts it loaded after its child is
    /// gone, so a child is started then, or the reason returned.
    pub(super) fn load_cohere(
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

    pub(super) fn cohere_lock(&self) -> std::sync::MutexGuard<'_, CohereReport> {
        lock(&self.cohere)
    }
}
