//! `Scheduler` and the threads that carry out what `Core` decides.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::core::{Action, Core, LoadPrep};
use super::{
    Backend, ChunkDone, ChunkFailure, ChunkOut, ChunkRequest, DeviceStatus, LoadReason, LoadReport,
    Reply, SchedulerConfig, StatusReport,
};
use crate::engine::{EngineError, ModelRef};
use crate::sys::lock;

enum Event {
    Wake,
    Finished {
        state: usize,
        generation: u64,
        result: Result<ChunkOut, ChunkFailure>,
        run_secs: f64,
    },
    Loaded {
        model: ModelRef,
        generation: u64,
        result: Result<LoadReport, EngineError>,
    },
    Unloaded {
        generation: u64,
        token: u64,
    },
    Evicted {
        generation: u64,
        token: u64,
    },
    Shutdown,
}

struct Shared<B> {
    backend: Arc<B>,
    core: Mutex<Core>,
    /// Model ids an admin delete is working on; requests for them are refused.
    deleting: Mutex<Vec<String>>,
    /// False once the dispatcher thread has exited.
    alive: AtomicBool,
    /// One long-lived inference thread per state index, created on first use.
    workers: Mutex<Vec<Option<Sender<Job>>>>,
    /// Recycles whose purge destroyed no GPU device.
    recycle_leaks: Arc<AtomicU64>,
}

type Job = Box<dyn FnOnce() + Send + 'static>;

impl<B> Shared<B> {
    /// Runs `job` on the thread for `state`, respawning it once if it is gone.
    fn run_on_state_thread(&self, state: usize, mut job: Job) -> std::io::Result<()> {
        let mut workers = lock(&self.workers);
        if workers.len() <= state {
            workers.resize_with(state + 1, || None);
        }
        for _ in 0..2 {
            if workers[state].is_none() {
                let (jtx, jrx) = mpsc::channel::<Job>();
                std::thread::Builder::new()
                    .name(format!("hark-state-{state}"))
                    .spawn(move || {
                        for job in jrx {
                            job();
                        }
                    })?;
                workers[state] = Some(jtx);
            }
            match workers[state].as_ref().map(|w| w.send(job)) {
                Some(Ok(())) => return Ok(()),
                Some(Err(mpsc::SendError(back))) => {
                    job = back;
                    workers[state] = None;
                }
                None => unreachable!(),
            }
        }
        Err(std::io::Error::other("inference thread keeps exiting"))
    }

    fn core(&self) -> MutexGuard<'_, Core> {
        lock(&self.core)
    }
}

const UNAVAILABLE: &str = "scheduler unavailable";

/// One dispatcher thread owns every decision; inference and model loads run on short-lived
/// threads that report back through the event channel, so the dispatcher never blocks on them.
pub struct Scheduler<B: Backend> {
    shared: Arc<Shared<B>>,
    tx: Sender<Event>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl<B: Backend> Scheduler<B> {
    pub fn new(backend: B, cfg: SchedulerConfig) -> Scheduler<B> {
        let shared = Arc::new(Shared {
            backend: Arc::new(backend),
            core: Mutex::new(Core::new(cfg)),
            deleting: Mutex::new(Vec::new()),
            alive: AtomicBool::new(true),
            workers: Mutex::new(Vec::new()),
            recycle_leaks: Arc::new(AtomicU64::new(0)),
        });
        let (tx, rx) = mpsc::channel();
        let handle = {
            let shared = shared.clone();
            let tx = tx.clone();
            std::thread::Builder::new()
                .name("hark-scheduler".into())
                .spawn(move || dispatch_loop(shared, rx, tx))
                .expect("spawn scheduler thread")
        };
        Scheduler {
            shared,
            tx,
            thread: Mutex::new(Some(handle)),
        }
    }

    pub fn backend(&self) -> &B {
        &self.shared.backend
    }

    fn unavailable() -> EngineError {
        EngineError::Run(UNAVAILABLE.into())
    }

    fn wake(&self) -> Result<(), EngineError> {
        if self.tx.send(Event::Wake).is_err() {
            self.shared.core().fail_all(UNAVAILABLE);
            return Err(Self::unavailable());
        }
        Ok(())
    }

    fn is_deleting(&self, id: &str) -> bool {
        lock(&self.shared.deleting).iter().any(|d| d == id)
    }

    /// The core to queue on unless `id` is being deleted, checked under its lock.
    /// Lock order: core, then `deleting`; `set_deleting` never holds both.
    fn core_for(&self, id: &str) -> Result<MutexGuard<'_, Core>, EngineError> {
        let core = self.shared.core();
        if self.is_deleting(id) {
            return Err(EngineError::ModelBusy(id.to_string()));
        }
        Ok(core)
    }

    /// While `on`, new requests for `id` get `ModelBusy` and the ones already queued fail the same way.
    pub fn set_deleting(&self, id: &str, on: bool) {
        {
            let mut list = lock(&self.shared.deleting);
            list.retain(|d| d != id);
            if on {
                list.push(id.to_string());
            }
        }
        if on {
            self.shared.core().fail_queued_for(id);
            let _ = self.tx.send(Event::Wake);
        }
    }

    /// Queues one chunk; the receiver yields its result.
    pub fn submit(&self, req: ChunkRequest) -> Result<Receiver<Reply>, EngineError> {
        if !self.shared.alive.load(Ordering::SeqCst) {
            return Err(Self::unavailable());
        }
        let (reply, rx) = mpsc::channel();
        self.core_for(req.model.id)?
            .submit(req, reply)
            .map_err(|b| EngineError::Busy {
                retry_after_secs: b.retry_after_secs,
            })?;
        self.wake()?;
        Ok(rx)
    }

    pub fn run_chunk(&self, req: ChunkRequest) -> Result<ChunkDone, EngineError> {
        let queued_at = Instant::now();
        let rx = self.submit(req)?;
        let mut done = rx.recv().map_err(|_| Self::unavailable())??;
        let total = queued_at.elapsed().as_secs_f64();
        done.queue_wait_secs = (total - done.run_secs).max(0.0);
        Ok(done)
    }

    /// Sets how many models stay resident and after how long an unused one is freed.
    pub fn configure_residency(&self, max_loaded: usize, idle: Option<Duration>) {
        self.shared.core().set_residency(max_loaded, idle);
        let _ = self.tx.send(Event::Wake);
    }

    /// After a CPU fallback, an idle daemon retries the GPU every `every`; `None` never.
    pub fn configure_gpu_retry(&self, every: Option<Duration>) {
        self.shared.core().set_gpu_retry(every);
        let _ = self.tx.send(Event::Wake);
    }

    fn load_with(&self, model: ModelRef, reason: LoadReason) -> Result<(), EngineError> {
        if !self.shared.alive.load(Ordering::SeqCst) {
            return Err(Self::unavailable());
        }
        let (reply, rx) = mpsc::channel();
        self.core_for(model.id)?.submit_load(model, reason, reply);
        self.wake()?;
        rx.recv().map_err(|_| Self::unavailable())?.map(|_| ())
    }

    pub fn preload(&self, model: ModelRef) -> Result<(), EngineError> {
        self.load_with(model, LoadReason::Preload)
    }

    /// Loads `model` now (waiting for idle states like a switch).
    pub fn load_model(&self, model: ModelRef) -> Result<(), EngineError> {
        self.load_with(model, LoadReason::Admin)
    }

    /// Unloads `id` once its states are idle; `Ok(false)` when it was not resident.
    pub fn unload_model(&self, id: &str) -> Result<bool, EngineError> {
        if !self.shared.alive.load(Ordering::SeqCst) {
            return Err(Self::unavailable());
        }
        let (reply, rx) = mpsc::channel();
        self.shared.core().submit_unload(id.to_string(), reply);
        self.wake()?;
        rx.recv().map_err(|_| Self::unavailable())?
    }

    /// Has the dispatcher look again, so it sees what another user of the GPU device did.
    pub(crate) fn nudge(&self) {
        let _ = self.tx.send(Event::Wake);
    }

    pub(crate) fn is_alive(&self) -> bool {
        self.shared.alive.load(Ordering::SeqCst)
    }

    pub fn record_request(&self, model_id: &'static str, run_secs: f64, audio_secs: f64) {
        self.shared
            .core()
            .record_request(model_id, run_secs, audio_secs);
    }

    /// Recreates the GPU device after `after` decoded chunks; 0 = never.
    pub fn configure_recycle(&self, after: u64) {
        self.shared.core().set_recycle(after);
        let _ = self.tx.send(Event::Wake);
    }

    /// The idle recycle waits for the active model to be unused this long.
    pub fn configure_recycle_quiet(&self, quiet: Duration) {
        self.shared.core().set_recycle_quiet(quiet);
        let _ = self.tx.send(Event::Wake);
    }

    pub fn status(&self, device: DeviceStatus) -> StatusReport {
        let mut report = self.shared.core().status(device);
        report.recycle_failures += self.shared.recycle_leaks.load(Ordering::SeqCst);
        report.degraded |= !self.shared.alive.load(Ordering::SeqCst);
        report
    }

    /// `(max_loaded, idle, recycle_after, recycle_quiet)` as configured.
    #[cfg(test)]
    pub(crate) fn limits(&self) -> (usize, Option<Duration>, u64, Duration) {
        let core = self.shared.core();
        (
            core.max_loaded,
            core.idle,
            core.recycle_after,
            core.recycle_quiet,
        )
    }

    #[cfg(test)]
    fn inject_dispatch_panic(&self) {
        let flag = self.shared.core().panic_next_dispatch.clone();
        flag.store(true, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub(crate) fn stop_dispatcher(&self) {
        let _ = self.tx.send(Event::Shutdown);
        let handle = lock(&self.thread).take();
        if let Some(h) = handle {
            let _ = h.join();
        }
    }
}

impl<B: Backend> Drop for Scheduler<B> {
    fn drop(&mut self) {
        let _ = self.tx.send(Event::Shutdown);
        let handle = lock(&self.thread).take();
        if let Some(h) = handle {
            let _ = h.join();
        }
    }
}

/// Marks the scheduler unavailable when the dispatcher thread exits for any reason.
struct AliveGuard<'a>(&'a AtomicBool);

impl Drop for AliveGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into())
}

fn handle_event<B: Backend>(shared: &Arc<Shared<B>>, tx: &Sender<Event>, ev: Event) {
    let actions = {
        let mut core = shared.core();
        match ev {
            Event::Shutdown | Event::Wake => {}
            Event::Finished {
                state,
                generation,
                result,
                run_secs,
            } => {
                if generation == core.generation {
                    core.on_finished(state, result, run_secs);
                }
            }
            Event::Loaded {
                model,
                generation,
                result,
            } => {
                if generation == core.generation {
                    core.on_loaded(model, result);
                }
            }
            Event::Unloaded { generation, token } => {
                if generation == core.generation {
                    core.on_unloaded();
                    core.flush_waiters(token);
                }
            }
            Event::Evicted { generation, token } => {
                if generation == core.generation {
                    core.flush_waiters(token);
                }
            }
        }
        core.note_shared_device(
            shared.backend.recycle_blocked(),
            shared.backend.take_foreign_chunks(),
        );
        core.dispatch()
    };
    for action in actions {
        execute(shared, tx, action);
    }
}

fn dispatch_loop<B: Backend>(shared: Arc<Shared<B>>, rx: Receiver<Event>, tx: Sender<Event>) {
    let _alive = AliveGuard(&shared.alive);
    loop {
        let wait = shared.core().next_deadline(Instant::now());
        let ev = match wait {
            Some(d) => match rx.recv_timeout(d) {
                Ok(ev) => ev,
                Err(mpsc::RecvTimeoutError::Timeout) => Event::Wake,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            },
            None => match rx.recv() {
                Ok(ev) => ev,
                Err(_) => break,
            },
        };
        if matches!(ev, Event::Shutdown) {
            break;
        }
        let handled = catch_unwind(AssertUnwindSafe(|| handle_event(&shared, &tx, ev)));
        if let Err(p) = handled {
            let what = panic_text(p.as_ref());
            tracing::error!(panic = %what, "scheduler event panicked; failing waiters and resetting");
            let _ = catch_unwind(AssertUnwindSafe(|| {
                shared.core().reset_after_panic(&what);
            }));
        }
    }
}

/// Returns freed glibc heap to the OS (glibc only); RSS swung about 7 % around its mean without it.
pub fn trim_heap() {
    crate::sys::trim_heap();
}

fn execute<B: Backend>(shared: &Arc<Shared<B>>, tx: &Sender<Event>, action: Action) {
    let backend = shared.backend.clone();
    let tx = tx.clone();
    match action {
        Action::Start {
            state,
            task,
            abort,
            generation,
        } => {
            let job: Job = Box::new({
                let tx = tx.clone();
                move || {
                    let started = Instant::now();
                    let result =
                        catch_unwind(AssertUnwindSafe(|| backend.run(state, &task, &abort)))
                            .unwrap_or_else(|_| {
                                Err(ChunkFailure::Failed("inference thread panicked".into()))
                            });
                    drop(task);
                    trim_heap();
                    let _ = tx.send(Event::Finished {
                        state,
                        generation,
                        result,
                        run_secs: started.elapsed().as_secs_f64(),
                    });
                }
            });
            if let Err(e) = shared.run_on_state_thread(state, job) {
                let _ = tx.send(Event::Finished {
                    state,
                    generation,
                    result: Err(ChunkFailure::Failed(format!("cannot start thread: {e}"))),
                    run_secs: 0.0,
                });
            }
        }
        Action::Load {
            model,
            states,
            prep,
            evict,
            generation,
            gpu_retry,
            recycle,
        } => {
            let tx2 = tx.clone();
            let model2 = model.clone();
            let leaks = shared.recycle_leaks.clone();
            let spawned = std::thread::Builder::new()
                .name("hark-load".into())
                .spawn(move || {
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        let released_before = backend.devices_released();
                        match prep {
                            LoadPrep::PurgeAll => backend.unload(),
                            LoadPrep::Park => backend.park(),
                            LoadPrep::Keep => {}
                        }
                        if recycle
                            && let (Some(b), Some(a)) =
                                (released_before, backend.devices_released())
                            && a <= b
                            && !backend.recycle_blocked()
                        {
                            leaks.fetch_add(1, Ordering::SeqCst);
                            tracing::warn!("device recycle released nothing");
                        }
                        for id in &evict {
                            backend.evict(id);
                        }
                        if gpu_retry {
                            backend.try_gpu_again();
                        }
                        let loaded = backend.load(&model2, states);
                        if let Ok(report) = &loaded
                            && let Err(p) = catch_unwind(AssertUnwindSafe(|| {
                                backend.warm_up(&model2, report.states)
                            }))
                        {
                            let what = panic_text(p.as_ref());
                            tracing::warn!(model = model2.id, panic = %what, "warm-up panicked");
                        }
                        loaded
                    }))
                    .unwrap_or_else(|_| Err(EngineError::Load("loader panicked".into())));
                    let _ = tx2.send(Event::Loaded {
                        model: model2,
                        generation,
                        result,
                    });
                });
            if let Err(e) = spawned {
                let _ = tx.send(Event::Loaded {
                    model,
                    generation,
                    result: Err(EngineError::Load(format!("cannot start thread: {e}"))),
                });
            }
        }
        Action::Unload { generation, token } => {
            let tx2 = tx.clone();
            let spawned = std::thread::Builder::new()
                .name("hark-unload".into())
                .spawn(move || {
                    let _ = catch_unwind(AssertUnwindSafe(|| backend.drop_active()));
                    let _ = tx2.send(Event::Unloaded { generation, token });
                });
            if spawned.is_err() {
                let _ = tx.send(Event::Unloaded { generation, token });
            }
        }
        Action::Evict {
            ids,
            generation,
            token,
        } => {
            let tx2 = tx.clone();
            let spawned = std::thread::Builder::new()
                .name("hark-evict".into())
                .spawn(move || {
                    let _ = catch_unwind(AssertUnwindSafe(|| {
                        for id in &ids {
                            backend.evict(id);
                        }
                    }));
                    let _ = tx2.send(Event::Evicted { generation, token });
                });
            if spawned.is_err() {
                let _ = tx.send(Event::Evicted { generation, token });
            }
        }
    }
}

#[cfg(test)]
mod tests;
