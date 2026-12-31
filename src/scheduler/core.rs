//! `Core`, the pure scheduling state machine: queues, state slots and resident models.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::{
    ChunkDone, ChunkOut, ChunkRequest, ChunkTask, Lane, LastError, LoadReason, Reply,
    SchedulerConfig, rfc3339_utc,
};
use crate::engine::{EngineError, ModelRef};

mod outcomes;

/// Rolling window for the per-model realtime factor.
const RTF_WINDOW: usize = 50;
/// Audio length assumed for a typical interactive request when estimating `Retry-After`.
const TYPICAL_REQUEST_SECS: f64 = 10.0;
/// How often the dispatcher looks for cancelled requests while work exists.
const CANCEL_POLL: Duration = Duration::from_millis(50);
/// How often a due recycle that has to wait is looked at again.
const RECYCLE_POLL: Duration = Duration::from_secs(5);

enum Work {
    Chunk(ChunkTask),
    Preload,
}

struct Queued {
    request_id: String,
    reason: LoadReason,
    lane: Lane,
    model: ModelRef,
    chunk: usize,
    work: Work,
    enqueued: Instant,
    reply: Sender<Reply>,
    cancel: Arc<AtomicBool>,
    admit: bool,
    last: bool,
    retried: bool,
    device_retried: bool,
    transient_retried: bool,
}

struct Running {
    item: Queued,
    seq: u64,
    abort: Arc<AtomicBool>,
    aborting: bool,
}

/// An idle state held for an interactive request whose next chunk is about to arrive.
struct Reserved {
    request_id: String,
    until: Instant,
    cancel: Arc<AtomicBool>,
}

enum Slot {
    Idle,
    Running(Box<Running>),
    Reserved(Reserved),
    Retired,
}

/// A loaded model: the active one, or a parked one kept so that a switch back to it is instant.
struct Resident {
    model: ModelRef,
    load_ms: u64,
    vram_per_state_mib: Option<u64>,
    states: usize,
    reason: LoadReason,
    last_used: Instant,
}

/// What the loader thread does with the resident models before it loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadPrep {
    /// Nothing is active and others may be parked: only `evict` applies.
    Keep,
    /// Park the active model, then evict.
    Park,
    /// Drop everything resident (device fallback).
    PurgeAll,
}

struct AdminUnload {
    id: String,
    reply: Sender<Result<bool, EngineError>>,
}

enum ModelState {
    None,
    Loading,
    Unloading,
    Ready(Resident),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Busy {
    pub retry_after_secs: u64,
}

#[derive(Debug)]
pub enum Action {
    Start {
        state: usize,
        task: ChunkTask,
        abort: Arc<AtomicBool>,
        generation: u64,
    },
    Load {
        model: ModelRef,
        states: usize,
        prep: LoadPrep,
        evict: Vec<&'static str>,
        generation: u64,
        /// Ask the backend to try the original GPU again for this load.
        gpu_retry: bool,
        /// A device recycle: the purge must destroy the GPU device.
        recycle: bool,
    },
    /// Drops the active model.
    Unload { generation: u64, token: u64 },
    /// Drops parked models.
    Evict {
        ids: Vec<&'static str>,
        generation: u64,
        token: u64,
    },
}

fn now_rfc3339() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    rfc3339_utc(secs)
}

pub struct Core {
    queues: [VecDeque<Queued>; 3],
    slots: Vec<Slot>,
    model: ModelState,
    want_states: usize,
    max_waiting: usize,
    seq: u64,
    aborted_total: u64,
    last_error: Option<LastError>,
    rtf: Vec<(&'static str, VecDeque<f64>)>,
    reserve_for: Duration,
    /// Bumped when the core is reset after a panic; events from older work are ignored.
    pub(super) generation: u64,
    pending_unload: bool,
    unload_token: u64,
    parked: Vec<Resident>,
    pub(super) max_loaded: usize,
    pub(super) idle: Option<Duration>,
    idle_unloaded: Vec<&'static str>,
    loading_reason: LoadReason,
    /// Set once the GPU failed and the process fell back to the CPU.
    degraded: bool,
    /// A device fault was seen: drain the running chunks, then reload on the CPU.
    reload_pending: bool,
    /// How often an idle degraded daemon tries the GPU again; `None` never.
    gpu_retry: Option<Duration>,
    retry_at: Option<Instant>,
    unload_reqs: Vec<AdminUnload>,
    waiters: Vec<(u64, Sender<Result<bool, EngineError>>)>,
    token_seq: u64,
    /// Recreate the GPU device after this many decoded chunks; 0 = never.
    pub(super) recycle_after: u64,
    chunks_since_recycle: u64,
    recycles: u64,
    recycle_failures: u64,
    /// Past twice the threshold: no new chunk starts until running ones finish and the device is recycled.
    draining: bool,
    /// Another user holds the GPU device: no recycle until it leaves.
    recycle_held: bool,
    /// How long the active model must be unused before an idle recycle.
    pub(super) recycle_quiet: Duration,
    #[cfg(test)]
    pub(super) panic_next_dispatch: Arc<AtomicBool>,
}

impl Core {
    pub fn new(cfg: SchedulerConfig) -> Core {
        Core {
            queues: Default::default(),
            slots: Vec::new(),
            model: ModelState::None,
            want_states: cfg.states.max(1),
            max_waiting: cfg.max_interactive_waiting,
            seq: 0,
            aborted_total: 0,
            last_error: None,
            rtf: Vec::new(),
            reserve_for: Duration::from_millis(250),
            generation: 0,
            pending_unload: false,
            unload_token: 0,
            parked: Vec::new(),
            max_loaded: 1,
            idle: None,
            idle_unloaded: Vec::new(),
            loading_reason: LoadReason::Request,
            degraded: false,
            reload_pending: false,
            gpu_retry: None,
            retry_at: None,
            unload_reqs: Vec::new(),
            waiters: Vec::new(),
            token_seq: 0,
            recycle_after: 0,
            chunks_since_recycle: 0,
            recycles: 0,
            recycle_failures: 0,
            draining: false,
            recycle_held: false,
            recycle_quiet: Duration::ZERO,
            #[cfg(test)]
            panic_next_dispatch: Arc::new(AtomicBool::new(false)),
        }
    }

    /// After a fallback, an idle daemon reloads the active model on the original GPU every `every`.
    pub fn set_gpu_retry(&mut self, every: Option<Duration>) {
        self.gpu_retry = every;
        if self.degraded {
            self.retry_at = self.retry_deadline();
        }
    }

    /// Recreates the GPU device after `after` decoded chunks; 0 turns it off.
    pub fn set_recycle(&mut self, after: u64) {
        self.recycle_after = after;
    }

    /// The idle recycle waits until the active model has been unused this long; the hard limit does not.
    pub fn set_recycle_quiet(&mut self, quiet: Duration) {
        self.recycle_quiet = quiet;
    }

    /// What the other users of the GPU device did: whether they still hold it, and the chunks they decoded.
    pub(super) fn note_shared_device(&mut self, held: bool, foreign_chunks: u64) {
        self.recycle_held = held;
        if !self.degraded {
            self.chunks_since_recycle = self.chunks_since_recycle.saturating_add(foreign_chunks);
        }
    }

    fn recycle_due(&self) -> bool {
        self.recycle_after > 0 && !self.degraded && self.chunks_since_recycle >= self.recycle_after
    }

    fn mark_degraded(&mut self) {
        self.degraded = true;
        self.retry_at = self.retry_deadline();
    }

    /// When the GPU is tried again; a time `Instant` cannot hold is never.
    fn retry_deadline(&self) -> Option<Instant> {
        self.gpu_retry.and_then(|d| Instant::now().checked_add(d))
    }

    /// `max_loaded` models stay resident at once; a model unused for `idle` is freed.
    pub fn set_residency(&mut self, max_loaded: usize, idle: Option<Duration>) {
        self.max_loaded = max_loaded.max(1);
        self.idle = idle;
    }

    fn next_token(&mut self) -> u64 {
        self.token_seq += 1;
        self.token_seq
    }

    fn rtf_mean(&self, id: &str) -> Option<f64> {
        let (_, h) = self.rtf.iter().find(|(m, _)| *m == id)?;
        (!h.is_empty()).then(|| h.iter().sum::<f64>() / h.len() as f64)
    }

    pub fn record_request(&mut self, model_id: &'static str, run_secs: f64, audio_secs: f64) {
        if audio_secs <= 0.0 || !run_secs.is_finite() {
            return;
        }
        let idx = match self.rtf.iter().position(|(m, _)| *m == model_id) {
            Some(i) => i,
            None => {
                self.rtf.push((model_id, VecDeque::new()));
                self.rtf.len() - 1
            }
        };
        let h = &mut self.rtf[idx].1;
        if h.len() == RTF_WINDOW {
            h.pop_front();
        }
        h.push_back(run_secs / audio_secs);
    }

    fn live_states(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| !matches!(s, Slot::Retired))
            .count()
    }

    /// States an interactive chunk can take right now: idle or reserved.
    fn free_states(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| matches!(s, Slot::Idle | Slot::Reserved(_)))
            .count()
    }

    fn running_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| matches!(s, Slot::Running(_)))
            .count()
    }

    fn record_error(&mut self, message: String) {
        self.last_error = Some(LastError {
            message,
            time: now_rfc3339(),
        });
    }

    /// Seconds a refused client should wait: queued interactive work drained at the rolling rate.
    fn retry_after(&self) -> u64 {
        let rtf = match &self.model {
            ModelState::Ready(m) => self.rtf_mean(m.model.id),
            _ => None,
        }
        .unwrap_or(0.2)
        .max(0.01);
        let states = self.live_states().max(1) as f64;
        let waiting = self.queues[Lane::Interactive.index()].len() as f64;
        let secs = rtf * TYPICAL_REQUEST_SECS * (waiting / states + 1.0);
        (secs.ceil() as u64).max(1)
    }

    pub fn submit(&mut self, req: ChunkRequest, reply: Sender<Reply>) -> Result<(), Busy> {
        if req.lane == Lane::Interactive && req.admit {
            let first_chunks = self.queues[Lane::Interactive.index()]
                .iter()
                .filter(|q| q.admit && matches!(q.work, Work::Chunk(_)))
                .count();
            if (first_chunks + 1).saturating_sub(self.free_states()) > self.max_waiting {
                return Err(Busy {
                    retry_after_secs: self.retry_after(),
                });
            }
        }
        self.queues[req.lane.index()].push_back(Queued {
            request_id: req.request_id,
            reason: LoadReason::Request,
            lane: req.lane,
            model: req.model,
            chunk: req.chunk,
            work: Work::Chunk(req.task),
            enqueued: Instant::now(),
            reply,
            cancel: req.cancel,
            admit: req.admit,
            last: req.last,
            retried: false,
            device_retried: false,
            transient_retried: false,
        });
        Ok(())
    }

    /// Queues a model load that replies when the model is ready.
    pub fn submit_load(&mut self, model: ModelRef, reason: LoadReason, reply: Sender<Reply>) {
        self.queues[Lane::Interactive.index()].push_back(Queued {
            request_id: String::new(),
            reason,
            lane: Lane::Interactive,
            model,
            chunk: 0,
            work: Work::Preload,
            enqueued: Instant::now(),
            reply,
            cancel: Arc::new(AtomicBool::new(false)),
            admit: false,
            last: true,
            retried: false,
            device_retried: false,
            transient_retried: false,
        });
    }

    /// Queues an unload of `id` for once its states are idle; the reply says whether it was resident.
    pub fn submit_unload(&mut self, id: String, reply: Sender<Result<bool, EngineError>>) {
        self.unload_reqs.push(AdminUnload { id, reply });
    }

    /// Interactive always first; `live` is never scheduled.
    fn next_lane(&self) -> Option<usize> {
        [Lane::Interactive, Lane::Batch]
            .into_iter()
            .map(Lane::index)
            .find(|&l| !self.queues[l].is_empty())
    }

    /// Drops cancelled work, aborts cancelled running chunks and frees expired reservations.
    fn sweep(&mut self, now: Instant) {
        for q in &mut self.queues {
            if q.iter().any(|i| i.cancel.load(Ordering::SeqCst)) {
                let (gone, keep): (Vec<_>, Vec<_>) =
                    q.drain(..).partition(|i| i.cancel.load(Ordering::SeqCst));
                q.extend(keep);
                for item in gone {
                    let _ = item.reply.send(Err(EngineError::Cancelled));
                }
            }
        }
        for slot in &mut self.slots {
            match slot {
                Slot::Running(r) if r.item.cancel.load(Ordering::SeqCst) && !r.aborting => {
                    r.aborting = true;
                    r.abort.store(true, Ordering::SeqCst);
                }
                Slot::Reserved(r) if now >= r.until || r.cancel.load(Ordering::SeqCst) => {
                    *slot = Slot::Idle;
                }
                _ => {}
            }
        }
    }

    /// How long the dispatcher may sleep before it must look again.
    pub fn next_deadline(&self, now: Instant) -> Option<Duration> {
        let busy = self.queues.iter().any(|q| !q.is_empty())
            || self
                .slots
                .iter()
                .any(|s| matches!(s, Slot::Running(_) | Slot::Reserved(_)));
        let reserved = self
            .slots
            .iter()
            .filter_map(|s| match s {
                Slot::Reserved(r) => Some(r.until.saturating_duration_since(now)),
                _ => None,
            })
            .min();
        let poll = busy.then_some(CANCEL_POLL);
        let idle = self.idle.and_then(|limit| {
            let active = match &self.model {
                ModelState::Ready(r) if !busy => Some(r.last_used),
                _ => None,
            };
            active
                .into_iter()
                .chain(self.parked.iter().map(|p| p.last_used))
                // A time `Instant` cannot hold is never reached.
                .filter_map(|t| t.checked_add(limit))
                .map(|at| at.saturating_duration_since(now))
                .min()
        });
        let retry = match (&self.model, self.retry_at) {
            (ModelState::Ready(_), Some(at)) if self.degraded && !busy => {
                Some(at.saturating_duration_since(now))
            }
            _ => None,
        };
        let recycle = match &self.model {
            ModelState::Ready(r)
                if self.recycle_due() && (self.recycle_held || !self.recycle_quiet.is_zero()) =>
            {
                let quiet_left = (r.last_used + self.recycle_quiet).saturating_duration_since(now);
                Some(if self.recycle_held || quiet_left.is_zero() {
                    RECYCLE_POLL
                } else {
                    quiet_left.clamp(CANCEL_POLL, RECYCLE_POLL)
                })
            }
            _ => None,
        };
        [reserved, poll, idle, retry, recycle]
            .into_iter()
            .flatten()
            .min()
    }

    /// Once the retry interval passed and nothing runs, reloads the active model on the original GPU.
    fn start_gpu_retry(&mut self, now: Instant, actions: &mut Vec<Action>) {
        let due = self.degraded && self.retry_at.is_some_and(|at| at <= now);
        let quiet = self.queues.iter().all(VecDeque::is_empty)
            && self.slots.iter().all(|s| matches!(s, Slot::Idle))
            && !self.reload_pending
            && !self.pending_unload
            && self.unload_reqs.is_empty();
        if !due || !quiet || !matches!(self.model, ModelState::Ready(_)) {
            return;
        }
        self.retry_at = None;
        if let Some(model) = self.reload_active(LoadReason::GpuRetry, actions) {
            tracing::info!(model, "trying the GPU again");
        }
    }

    /// Purges every resident model and loads the ready one again; returns its id.
    fn reload_active(
        &mut self,
        reason: LoadReason,
        actions: &mut Vec<Action>,
    ) -> Option<&'static str> {
        let ModelState::Ready(r) = std::mem::replace(&mut self.model, ModelState::Loading) else {
            return None;
        };
        let id = r.model.id;
        self.slots.clear();
        self.parked.clear();
        self.loading_reason = reason;
        actions.push(Action::Load {
            model: r.model,
            states: self.want_states,
            prep: LoadPrep::PurgeAll,
            evict: Vec::new(),
            generation: self.generation,
            gpu_retry: reason == LoadReason::GpuRetry,
            recycle: reason == LoadReason::Recycle,
        });
        Some(id)
    }

    /// Frees parked models, and the active one, that sat unused for the idle limit.
    fn expire_idle(&mut self, now: Instant, actions: &mut Vec<Action>) {
        let Some(limit) = self.idle else { return };
        let expired: Vec<&'static str> = self
            .parked
            .iter()
            .filter(|p| now.saturating_duration_since(p.last_used) >= limit)
            .map(|p| p.model.id)
            .collect();
        if !expired.is_empty() {
            self.parked.retain(|p| !expired.contains(&p.model.id));
            self.idle_unloaded.extend(expired.iter().copied());
            actions.push(Action::Evict {
                ids: expired,
                generation: self.generation,
                token: 0,
            });
        }
        let quiet = self.queues.iter().all(VecDeque::is_empty)
            && self.slots.iter().all(|s| matches!(s, Slot::Idle))
            && !self.reload_pending
            && !self.pending_unload;
        if quiet
            && let ModelState::Ready(r) = &self.model
            && now.saturating_duration_since(r.last_used) >= limit
        {
            self.idle_unloaded.push(r.model.id);
            self.begin_unload(0);
        }
    }

    /// Answers queued admin unloads: the active model goes once its states are idle, a parked one at once.
    fn process_unload_requests(&mut self, actions: &mut Vec<Action>) {
        for req in std::mem::take(&mut self.unload_reqs) {
            let active = matches!(&self.model, ModelState::Ready(m) if m.model.id == req.id);
            if active {
                if self.running_count() == 0 && !self.reload_pending && !self.pending_unload {
                    let token = self.next_token();
                    self.waiters.push((token, req.reply));
                    self.begin_unload(token);
                } else {
                    self.unload_reqs.push(req);
                }
                continue;
            }
            if let Some(i) = self.parked.iter().position(|p| p.model.id == req.id) {
                let gone = self.parked.remove(i);
                let token = self.next_token();
                self.waiters.push((token, req.reply));
                actions.push(Action::Evict {
                    ids: vec![gone.model.id],
                    generation: self.generation,
                    token,
                });
                continue;
            }
            if matches!(self.model, ModelState::Loading | ModelState::Unloading) {
                self.unload_reqs.push(req);
                continue;
            }
            let _ = req.reply.send(Ok(false));
        }
    }

    /// Reloads the active model after a full purge so the GPU device is recreated: when idle past
    /// `recycle_after` chunks, or once running chunks drained past twice that.
    fn start_recycle(&mut self, now: Instant, actions: &mut Vec<Action>) {
        self.draining = false;
        let n = self.recycle_after;
        if !self.recycle_due() || self.recycle_held {
            return;
        }
        let ModelState::Ready(ready) = &self.model else {
            return;
        };
        let quiet = now.saturating_duration_since(ready.last_used) >= self.recycle_quiet;
        if self.reload_pending || self.pending_unload || !self.unload_reqs.is_empty() {
            return;
        }
        let idle = self.queues[Lane::Interactive.index()].is_empty()
            && self.queues[Lane::Batch.index()].is_empty()
            && self
                .slots
                .iter()
                .all(|s| matches!(s, Slot::Idle | Slot::Retired));
        let hard = self.chunks_since_recycle >= n.saturating_mul(2);
        let drained = hard && self.running_count() == 0;
        // Past the hard limit the quiet time no longer applies.
        if !(idle && (quiet || hard)) && !drained {
            self.draining = hard;
            return;
        }
        if let Some(model) = self.reload_active(LoadReason::Recycle, actions) {
            tracing::info!(
                model,
                chunks = self.chunks_since_recycle,
                "recycling the GPU device"
            );
        }
    }

    /// After a device fault, once no chunk is running, reloads the model on the CPU.
    fn start_fault_reload(&mut self, actions: &mut Vec<Action>) {
        if !self.reload_pending {
            return;
        }
        match &self.model {
            ModelState::Ready(_) => {}
            ModelState::None => {
                self.reload_pending = false;
                return;
            }
            _ => return,
        }
        if self.running_count() > 0 {
            return;
        }
        self.reload_pending = false;
        self.reload_active(LoadReason::DeviceFallback, actions);
    }

    fn touch_active(&mut self, now: Instant) {
        if let ModelState::Ready(r) = &mut self.model {
            r.last_used = now;
        }
    }

    pub fn flush_waiters(&mut self, token: u64) {
        if token == 0 {
            return;
        }
        for (t, reply) in std::mem::take(&mut self.waiters) {
            if t == token {
                let _ = reply.send(Ok(true));
            } else {
                self.waiters.push((t, reply));
            }
        }
    }

    /// Slot for `item`: the one reserved for its request, else an idle one, else (interactive
    /// only) a state reserved for another request.
    fn pick_slot(&self, item: &Queued) -> Option<usize> {
        let own = self
            .slots
            .iter()
            .position(|s| matches!(s, Slot::Reserved(r) if r.request_id == item.request_id));
        own.or_else(|| self.slots.iter().position(|s| matches!(s, Slot::Idle)))
            .or_else(|| {
                (item.lane == Lane::Interactive)
                    .then(|| {
                        self.slots
                            .iter()
                            .position(|s| matches!(s, Slot::Reserved(_)))
                    })
                    .flatten()
            })
    }

    pub fn dispatch(&mut self) -> Vec<Action> {
        self.dispatch_at(Instant::now())
    }

    /// `dispatch` as of `now`, so that tests can make up the time.
    fn dispatch_at(&mut self, now: Instant) -> Vec<Action> {
        #[cfg(test)]
        if self.panic_next_dispatch.swap(false, Ordering::SeqCst) {
            panic!("injected dispatch panic");
        }
        self.sweep(now);
        let mut actions = Vec::new();
        self.expire_idle(now, &mut actions);
        self.process_unload_requests(&mut actions);
        self.start_fault_reload(&mut actions);
        self.start_gpu_retry(now, &mut actions);
        self.start_recycle(now, &mut actions);
        if self.pending_unload {
            self.pending_unload = false;
            actions.push(Action::Unload {
                generation: self.generation,
                token: std::mem::take(&mut self.unload_token),
            });
        }
        loop {
            if matches!(self.model, ModelState::Loading | ModelState::Unloading)
                || self.reload_pending
            {
                break;
            }
            let Some(lane) = self.next_lane() else { break };
            let head = self.queues[lane].front().expect("lane is non-empty");
            let matches_loaded =
                matches!(&self.model, ModelState::Ready(m) if m.model.id == head.model.id);
            if matches_loaded {
                if matches!(head.work, Work::Preload) {
                    self.touch_active(now);
                    let item = self.queues[lane].pop_front().expect("head exists");
                    let _ = item.reply.send(Ok(ChunkDone {
                        out: ChunkOut::default(),
                        run_secs: 0.0,
                        queue_wait_secs: item.enqueued.elapsed().as_secs_f64(),
                    }));
                    continue;
                }
                if self.draining {
                    break;
                }
                let Some(state) = self.pick_slot(head) else {
                    break;
                };
                let item = self.queues[lane].pop_front().expect("head exists");
                self.touch_active(now);
                let Work::Chunk(task) = &item.work else {
                    unreachable!("preload handled above");
                };
                let task = task.clone();
                let abort = Arc::new(AtomicBool::new(false));
                self.seq += 1;
                self.slots[state] = Slot::Running(Box::new(Running {
                    item,
                    seq: self.seq,
                    abort: abort.clone(),
                    aborting: false,
                }));
                actions.push(Action::Start {
                    state,
                    task,
                    abort,
                    generation: self.generation,
                });
                continue;
            }
            // Another model is wanted: wait for every state to drain, then swap. A batch head
            // never evicts the model an interactive request still holds a state on.
            if self.running_count() > 0 {
                break;
            }
            if lane == Lane::Batch.index()
                && self.slots.iter().any(|s| matches!(s, Slot::Reserved(_)))
            {
                break;
            }
            let model = head.model.clone();
            let mut reason = head.reason;
            let prev = match std::mem::replace(&mut self.model, ModelState::Loading) {
                ModelState::Ready(r) => Some(r),
                _ => None,
            };
            self.slots.clear();
            let prep = if prev.is_some() {
                LoadPrep::Park
            } else if self.max_loaded == 1 {
                LoadPrep::PurgeAll
            } else {
                LoadPrep::Keep
            };
            let mut resident = std::mem::take(&mut self.parked);
            resident.extend(prev);
            resident.retain(|p| p.model.id != model.id);
            let mut evict = Vec::new();
            while resident.len() + 1 > self.max_loaded {
                let lru = resident
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, p)| p.last_used)
                    .map(|(i, _)| i)
                    .expect("resident is non-empty");
                evict.push(resident.remove(lru).model.id);
            }
            self.parked = resident;
            if self.idle_unloaded.contains(&model.id) {
                self.idle_unloaded.retain(|id| *id != model.id);
                if reason == LoadReason::Request {
                    reason = LoadReason::ReloadAfterIdle;
                }
            }
            self.loading_reason = reason;
            actions.push(Action::Load {
                model,
                states: self.want_states,
                prep,
                evict,
                generation: self.generation,
                gpu_retry: false,
                recycle: false,
            });
            break;
        }
        self.preempt();
        actions
    }

    /// Aborts the newest batch chunks an interactive head needs; all of them for another model.
    fn preempt(&mut self) {
        if self.draining {
            return;
        }
        let ModelState::Ready(ready) = &self.model else {
            return;
        };
        let interactive = &self.queues[Lane::Interactive.index()];
        let Some(head) = interactive.front() else {
            return;
        };
        let running: Vec<&Running> = self
            .slots
            .iter()
            .filter_map(|s| match s {
                Slot::Running(r) => Some(&**r),
                _ => None,
            })
            .collect();
        if running.is_empty() || running.iter().any(|r| r.item.lane != Lane::Batch) {
            return;
        }
        let in_flight = running.iter().filter(|r| r.aborting).count();
        let mut victims: Vec<(u64, usize)> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s {
                Slot::Running(r) if !r.aborting => Some((r.seq, i)),
                _ => None,
            })
            .collect();
        victims.sort_unstable();
        let count = if head.model.id != ready.model.id {
            victims.len()
        } else {
            let runnable = interactive
                .iter()
                .filter(|q| matches!(q.work, Work::Chunk(_)) && q.model.id == ready.model.id)
                .count();
            runnable.saturating_sub(self.free_states() + in_flight)
        };
        for _ in 0..count {
            let Some((_, i)) = victims.pop() else {
                break;
            };
            if let Slot::Running(r) = &mut self.slots[i] {
                r.aborting = true;
                r.abort.store(true, Ordering::SeqCst);
            }
        }
    }

    fn begin_unload(&mut self, token: u64) {
        self.model = ModelState::Unloading;
        self.slots.clear();
        self.pending_unload = true;
        self.unload_token = token;
    }
}

#[cfg(test)]
mod tests;
