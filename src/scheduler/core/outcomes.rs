//! What `Core` does with what comes back: finished chunks, loads, failures, and the status report.

use std::sync::atomic::Ordering;
use std::time::Instant;

use super::{Core, ModelState, Reserved, Resident, Slot};
use crate::engine::{EngineError, ModelRef};
use crate::scheduler::{
    ChunkDone, ChunkFailure, ChunkOut, DeviceStatus, Lane, LoadReason, LoadReport, ModelStatus,
    QueueDepths, RunningStatus, StatusReport,
};

impl Core {
    pub fn on_finished(
        &mut self,
        state: usize,
        result: Result<ChunkOut, ChunkFailure>,
        run_secs: f64,
    ) {
        self.on_finished_at(state, result, run_secs, Instant::now());
    }

    /// `on_finished` as of `now`.
    pub(super) fn on_finished_at(
        &mut self,
        state: usize,
        result: Result<ChunkOut, ChunkFailure>,
        run_secs: f64,
        now: Instant,
    ) {
        let Some(slot) = self.slots.get_mut(state) else {
            return;
        };
        let Slot::Running(run) = std::mem::replace(slot, Slot::Idle) else {
            *slot = Slot::Idle;
            return;
        };
        let mut item = run.item;
        let cancelled = item.cancel.load(Ordering::SeqCst);
        if !self.degraded {
            self.chunks_since_recycle += 1;
        }
        self.touch_active(now);
        match result {
            Ok(out) => {
                let _ = item.reply.send(Ok(ChunkDone {
                    out,
                    run_secs,
                    queue_wait_secs: 0.0,
                }));
                if item.lane == Lane::Interactive && !item.last && !cancelled {
                    self.slots[state] = Slot::Reserved(Reserved {
                        request_id: item.request_id,
                        until: now + self.reserve_for,
                        cancel: item.cancel,
                    });
                }
            }
            Err(ChunkFailure::Aborted) if cancelled => {
                let _ = item.reply.send(Err(EngineError::Cancelled));
            }
            Err(ChunkFailure::Aborted) => {
                self.aborted_total += 1;
                item.enqueued = Instant::now();
                self.queues[item.lane.index()].push_front(item);
            }
            Err(ChunkFailure::StateLost(msg)) => {
                self.slots[state] = Slot::Retired;
                self.record_error(format!("state {state} retired: {msg}"));
                if cancelled {
                    let _ = item.reply.send(Err(EngineError::Cancelled));
                } else if !item.retried && self.live_states() > 0 {
                    item.retried = true;
                    item.enqueued = Instant::now();
                    self.queues[item.lane.index()].push_front(item);
                } else {
                    let _ = item.reply.send(Err(EngineError::Run(
                        "not enough memory for this model, try a smaller one".into(),
                    )));
                }
                if self.live_states() == 0 {
                    self.begin_unload(0);
                }
            }
            Err(ChunkFailure::DeviceFault(msg)) => {
                if cancelled {
                    self.record_error(msg);
                    let _ = item.reply.send(Err(EngineError::Cancelled));
                } else if item.device_retried || (self.degraded && !self.reload_pending) {
                    self.record_error(msg.clone());
                    let _ = item.reply.send(Err(EngineError::Run(msg)));
                } else {
                    self.record_error(format!("GPU fault, falling back to the CPU: {msg}"));
                    self.mark_degraded();
                    self.reload_pending = true;
                    item.device_retried = true;
                    item.enqueued = Instant::now();
                    self.queues[item.lane.index()].push_front(item);
                }
            }
            Err(ChunkFailure::Transient(msg)) => {
                if cancelled {
                    let _ = item.reply.send(Err(EngineError::Cancelled));
                } else if !item.transient_retried {
                    self.record_error(format!("decode failed, retrying once: {msg}"));
                    item.transient_retried = true;
                    item.enqueued = Instant::now();
                    self.queues[item.lane.index()].push_front(item);
                } else {
                    self.record_error(msg.clone());
                    let _ = item.reply.send(Err(EngineError::Run(msg)));
                }
            }
            Err(ChunkFailure::KeywordsTooLong { needed, limit }) => {
                let reply = if cancelled {
                    EngineError::Cancelled
                } else {
                    EngineError::KeywordsTooLong { needed, limit }
                };
                let _ = item.reply.send(Err(reply));
            }
            Err(ChunkFailure::Failed(msg)) => {
                self.record_error(msg.clone());
                let _ = item.reply.send(Err(EngineError::Run(msg)));
            }
        }
    }

    pub fn on_unloaded(&mut self) {
        if matches!(self.model, ModelState::Unloading) {
            self.model = ModelState::None;
        }
    }

    /// Fails every queued and running waiter and returns to an empty, loadable state.
    pub fn reset_after_panic(&mut self, what: &str) {
        let msg = format!("scheduler panic: {what}");
        self.generation += 1;
        self.record_error(msg.clone());
        let err = || EngineError::Run(format!("internal error: {msg}"));
        for q in &mut self.queues {
            for item in q.drain(..) {
                let _ = item.reply.send(Err(err()));
            }
        }
        for slot in self.slots.drain(..) {
            if let Slot::Running(r) = slot {
                r.abort.store(true, Ordering::SeqCst);
                let _ = r.item.reply.send(Err(err()));
            }
        }
        for req in self.unload_reqs.drain(..) {
            let _ = req.reply.send(Err(err()));
        }
        for (_, reply) in self.waiters.drain(..) {
            let _ = reply.send(Err(err()));
        }
        self.reload_pending = false;
        self.model = if self.pending_unload {
            ModelState::Unloading
        } else {
            ModelState::None
        };
    }

    /// Fails the queued work for `id` with `ModelBusy`; running chunks finish.
    pub fn fail_queued_for(&mut self, id: &str) {
        for q in &mut self.queues {
            let (failed, keep): (Vec<_>, Vec<_>) = q.drain(..).partition(|i| i.model.id == id);
            q.extend(keep);
            for item in failed {
                let _ = item.reply.send(Err(EngineError::ModelBusy(id.to_string())));
            }
        }
    }

    /// Fails everything queued; used when the dispatcher can no longer be reached.
    pub fn fail_all(&mut self, what: &str) {
        for q in &mut self.queues {
            for item in q.drain(..) {
                let _ = item.reply.send(Err(EngineError::Run(what.into())));
            }
        }
    }

    pub fn on_loaded(&mut self, model: ModelRef, result: Result<LoadReport, EngineError>) {
        match result {
            Ok(report) => {
                self.slots = (0..report.states).map(|_| Slot::Idle).collect();
                if self.parked.is_empty() {
                    self.chunks_since_recycle = 0;
                }
                if self.loading_reason == LoadReason::Recycle {
                    self.recycles += 1;
                }
                let retried = self.loading_reason == LoadReason::GpuRetry;
                if let Some(msg) = &report.fell_back {
                    self.mark_degraded();
                    self.record_error(msg.clone());
                } else if retried && self.degraded {
                    self.degraded = false;
                    self.retry_at = None;
                    tracing::info!(model = model.id, "back on the GPU; no longer degraded");
                } else if self.degraded {
                    self.retry_at = self.retry_deadline();
                }
                self.model = ModelState::Ready(Resident {
                    model,
                    load_ms: report.load_ms,
                    vram_per_state_mib: report.vram_per_state_mib,
                    states: report.states,
                    reason: self.loading_reason,
                    last_used: Instant::now(),
                });
            }
            Err(e) => {
                self.model = ModelState::None;
                self.slots.clear();
                if self.loading_reason == LoadReason::Recycle {
                    self.recycle_failures += 1;
                }
                let msg = e.to_string();
                self.record_error(msg.clone());
                let for_waiter = || match &e {
                    EngineError::NoGpuMemory {
                        model,
                        need_mib,
                        free_mib,
                    } => EngineError::NoGpuMemory {
                        model: model.clone(),
                        need_mib: *need_mib,
                        free_mib: *free_mib,
                    },
                    _ => EngineError::Load(
                        msg.trim_start_matches("could not load model: ").to_string(),
                    ),
                };
                for q in &mut self.queues {
                    let (failed, keep): (Vec<_>, Vec<_>) =
                        q.drain(..).partition(|i| i.model.id == model.id);
                    q.extend(keep);
                    for item in failed {
                        let _ = item.reply.send(Err(for_waiter()));
                    }
                }
            }
        }
    }

    pub fn status(&self, device: DeviceStatus) -> StatusReport {
        let mut running = Vec::new();
        for (i, s) in self.slots.iter().enumerate() {
            match s {
                Slot::Reserved(r) => running.push(RunningStatus {
                    state: i,
                    status: "reserved",
                    lane: Some("interactive"),
                    request_id: Some(r.request_id.clone()),
                    model: None,
                    chunk: None,
                }),
                Slot::Idle => running.push(RunningStatus {
                    state: i,
                    status: "idle",
                    lane: None,
                    request_id: None,
                    model: None,
                    chunk: None,
                }),
                Slot::Running(r) => running.push(RunningStatus {
                    state: i,
                    status: if r.aborting { "aborting" } else { "running" },
                    lane: Some(r.item.lane.as_str()),
                    request_id: Some(r.item.request_id.clone()),
                    model: Some(r.item.model.id.to_string()),
                    chunk: Some(r.item.chunk),
                }),
                Slot::Retired => {}
            }
        }
        let file_mib = |path: &std::path::Path| {
            std::fs::metadata(path)
                .ok()
                .map(|f| f.len() / (1024 * 1024))
        };
        let mut models = match &self.model {
            ModelState::Ready(m) => vec![ModelStatus {
                id: m.model.id.to_string(),
                load_ms: m.load_ms,
                states: self.live_states(),
                vram_per_state_mib: m.vram_per_state_mib,
                realtime_factor: self.rtf_mean(m.model.id),
                file_mib: file_mib(&m.model.path),
                active: true,
                last_load_reason: m.reason.as_str(),
                chunks_since_recycle: Some(self.chunks_since_recycle),
                recycles: Some(self.recycles),
            }],
            _ => Vec::new(),
        };
        models.extend(self.parked.iter().map(|p| ModelStatus {
            id: p.model.id.to_string(),
            load_ms: p.load_ms,
            states: p.states,
            vram_per_state_mib: p.vram_per_state_mib,
            realtime_factor: self.rtf_mean(p.model.id),
            file_mib: file_mib(&p.model.path),
            active: false,
            last_load_reason: p.reason.as_str(),
            chunks_since_recycle: None,
            recycles: None,
        }));
        StatusReport {
            device,
            degraded: self.degraded,
            models,
            queues: QueueDepths {
                interactive: self.queues[Lane::Interactive.index()].len(),
                batch: self.queues[Lane::Batch.index()].len(),
                live: self.queues[Lane::Live.index()].len(),
            },
            running,
            aborted_chunks: self.aborted_total,
            last_error: self.last_error.clone(),
            recycle_failures: self.recycle_failures,
        }
    }
}
