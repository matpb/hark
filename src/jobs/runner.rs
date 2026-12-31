//! `JobManager`: the queue, the single-job runner, expiry and restart recovery.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::store::{JobStore, free_bytes, resolve_job_path};
use super::{
    ChunkFile, DiarState, DiarStatus, JOB_MAX_AUDIO_SECS, JobError, JobOptions, JobRecord, Removed,
    Source, Status, StoredDiarization, StoredResult, now_ms,
};
use crate::audio::{self, DecodeLimits, SAMPLE_RATE};
use crate::config::{Config, expand_tilde};
use crate::diarize::{DiarError, Diarizer, SlotTurns};
use crate::engine::{JobChunk, LanguagePin, ModelRef, Transcriber};
use crate::models::Registry;
use crate::pipeline::{self, Span};
use crate::sys::lock;

const SWEEP_EVERY: Duration = Duration::from_secs(3600);
pub(super) const DAY_MS: u64 = 86_400_000;
/// How long a delete waits for the runner to finish winding down a cancelled job.
const WIND_DOWN_WAIT: Duration = Duration::from_secs(15);
/// Runs without a stored chunk or a clean stop after which an interrupted job is failed, not requeued.
const MAX_ATTEMPTS: u32 = 3;

/// Marks `rec` failed with a client-safe `message`.
fn mark_failed(rec: &mut JobRecord, message: String) {
    rec.status = Status::Failed;
    rec.error = Some(message);
    rec.finished_ms = Some(now_ms());
    if rec
        .diarization
        .as_ref()
        .is_some_and(|d| matches!(d.status, DiarState::Pending | DiarState::Running))
    {
        rec.diarization = Some(DiarStatus::failed("job_failed"));
    }
}

struct Current {
    id: String,
    cancel: Arc<AtomicBool>,
}

pub(super) struct State {
    pub(super) jobs: HashMap<String, JobRecord>,
    current: Option<Current>,
}

/// Why a job's run ended without a result.
pub(super) enum Stop {
    /// Cancelled, deleted or the daemon is stopping; the job keeps whatever state the caller set.
    Halted,
    Failed(String),
}

/// The shared diarizer and the runtime its passes run on.
struct DiarCtx {
    diarizer: Arc<Diarizer>,
    rt: tokio::runtime::Handle,
}

/// A diarization pass running on the runtime; aborted when dropped so a halted job leaves no queued pass.
pub(super) struct Pass {
    pub(super) handle: tokio::task::JoinHandle<Result<SlotTurns, DiarError>>,
    pub(super) rt: tokio::runtime::Handle,
}

impl Drop for Pass {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

pub struct JobManager {
    pub(super) store: JobStore,
    diar: Mutex<Option<DiarCtx>>,
    pub(super) cfg: Arc<Config>,
    pub(super) registry: Arc<Registry>,
    pub(super) engine: Arc<dyn Transcriber>,
    state: Mutex<State>,
    shutdown: AtomicBool,
    wake: Sender<()>,
    rx: Mutex<Option<Receiver<()>>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl JobManager {
    /// Opens the store, loads every job on disk and requeues the ones a restart interrupted.
    pub fn open(
        cfg: Arc<Config>,
        registry: Arc<Registry>,
        engine: Arc<dyn Transcriber>,
    ) -> std::io::Result<Arc<JobManager>> {
        let store = JobStore::open(&expand_tilde(&cfg.jobs.dir))?;
        let (wake, rx) = mpsc::channel();
        let mgr = Arc::new(JobManager {
            store,
            diar: Mutex::new(None),
            cfg,
            registry,
            engine,
            state: Mutex::new(State {
                jobs: HashMap::new(),
                current: None,
            }),
            shutdown: AtomicBool::new(false),
            wake,
            rx: Mutex::new(Some(rx)),
            thread: Mutex::new(None),
        });
        mgr.recover();
        mgr.sweep_expired(now_ms());
        Ok(mgr)
    }

    /// Hands the manager the shared diarizer and the runtime for its passes; call before `start`.
    pub fn set_diarizer(&self, diarizer: Arc<Diarizer>, rt: tokio::runtime::Handle) {
        *lock(&self.diar) = Some(DiarCtx { diarizer, rt });
    }

    pub fn diarizer(&self) -> Option<Arc<Diarizer>> {
        lock(&self.diar).as_ref().map(|c| c.diarizer.clone())
    }

    /// The stored speaker turns of a job; an error when the pass has not succeeded.
    pub fn diarization(&self, id: &str) -> std::io::Result<StoredDiarization> {
        self.store.read_diarization(id)
    }

    pub(super) fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    fn recover(&self) {
        let mut st = self.state();
        for id in self.store.ids() {
            if !self.store.job_dir(&id).join("job.json").exists() {
                tracing::warn!(job = %id, "removing a job directory that never got a job.json");
                self.store.delete(&id);
                continue;
            }
            let mut rec = match self.store.read_job(&id) {
                Ok(r) => r,
                Err(e) => {
                    tracing::warn!(job = %id, error = %e, "skipping a corrupt job directory");
                    continue;
                }
            };
            if rec.status == Status::Running && rec.attempts >= MAX_ATTEMPTS {
                let message = format!(
                    "hark stopped unexpectedly {MAX_ATTEMPTS} times while running this job"
                );
                tracing::warn!(job = %id, error = %message, "job failed");
                mark_failed(&mut rec, message);
                if let Err(e) = self.store.write_job(&rec) {
                    tracing::warn!(job = %id, error = %e, "could not fail an interrupted job");
                    continue;
                }
                self.remove_job_audio(&id, &rec.source);
            } else if rec.status == Status::Running {
                rec.status = Status::Queued;
                let done = self.store.done_chunks(&id);
                if done > 0 {
                    rec.resumed_from_chunk = Some(done);
                }
                if let Err(e) = self.store.write_job(&rec) {
                    tracing::warn!(job = %id, error = %e, "could not requeue an interrupted job");
                    continue;
                }
                tracing::info!(job = %id, resumed_from_chunk = done, "interrupted job requeued");
            }
            st.jobs.insert(id, rec);
        }
    }

    /// Removes what a failed job no longer needs: its decoded audio and staged upload.
    fn remove_job_audio(&self, id: &str, source: &Option<Source>) {
        self.store.remove_audio(id);
        self.store.remove_staged(id, source);
    }

    /// Starts the runner thread: queued jobs one at a time, then the hourly expiry sweep.
    pub fn start(self: &Arc<Self>) {
        self.start_sweeping(SWEEP_EVERY);
    }

    /// `start` with the expiry sweep every `every`.
    pub(super) fn start_sweeping(self: &Arc<Self>, every: Duration) {
        let Some(rx) = lock(&self.rx).take() else {
            return;
        };
        let me = self.clone();
        let handle = std::thread::Builder::new()
            .name("hark-jobs".into())
            .spawn(move || me.runner(rx, every))
            .expect("spawn job runner");
        *lock(&self.thread) = Some(handle);
        let _ = self.wake.send(());
    }

    /// Aborts the running chunk and tells the runner to exit; the job resumes at that chunk later.
    pub fn begin_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(cur) = &self.state().current {
            cur.cancel.store(true, Ordering::SeqCst);
        }
        let _ = self.wake.send(());
    }

    pub fn stop(&self) {
        self.begin_shutdown();
        let handle = lock(&self.thread).take();
        if let Some(h) = handle {
            let _ = h.join();
        }
    }

    pub fn path_roots(&self) -> &[String] {
        &self.cfg.jobs.path_roots
    }

    pub fn get(&self, id: &str) -> Option<JobRecord> {
        self.state().jobs.get(id).cloned()
    }

    /// Newest first, optionally one status.
    pub fn list(&self, status: Option<Status>, limit: usize) -> Vec<JobRecord> {
        let mut all: Vec<JobRecord> = self
            .state()
            .jobs
            .values()
            .filter(|j| status.is_none_or(|s| j.status == s))
            .cloned()
            .collect();
        all.sort_by(|a, b| (b.created_ms, &b.id).cmp(&(a.created_ms, &a.id)));
        all.truncate(limit);
        all
    }

    /// `(queued, running)`.
    pub fn counts(&self) -> (usize, usize) {
        let st = self.state();
        let n = |s| st.jobs.values().filter(|j| j.status == s).count();
        (n(Status::Queued), n(Status::Running))
    }

    pub fn submit(
        &self,
        id: String,
        options: JobOptions,
        source: Source,
    ) -> Result<JobRecord, JobError> {
        let rec = JobRecord::new(id, options, source, now_ms());
        {
            let mut st = self.state();
            let stored = self
                .check_queue(&st)
                .and_then(|()| self.store.write_job(&rec).map_err(JobError::from));
            if let Err(e) = stored {
                drop(st);
                // The staged upload has no job to own it; a `path` source is left alone.
                if matches!(rec.source, Some(Source::Upload { .. })) {
                    self.store.delete(&rec.id);
                }
                return Err(e);
            }
            st.jobs.insert(rec.id.clone(), rec.clone());
        }
        let _ = self.wake.send(());
        Ok(rec)
    }

    fn check_queue(&self, st: &State) -> Result<(), JobError> {
        let queued = st
            .jobs
            .values()
            .filter(|j| j.status == Status::Queued)
            .count();
        if queued >= self.cfg.jobs.max_queued {
            return Err(JobError::QueueFull(self.cfg.jobs.max_queued));
        }
        Ok(())
    }

    /// Refuses early when the queue is already full.
    pub fn ensure_queue_room(&self) -> Result<(), JobError> {
        self.check_queue(&self.state())
    }

    /// Refuses an upload of `len` bytes that would leave less than `jobs.min_free_mb` on the jobs filesystem.
    pub fn ensure_space(&self, len: u64) -> Result<(), JobError> {
        let free = free_bytes(self.store.dir())?;
        let keep = self.cfg.jobs.min_free_mb.saturating_mul(1024 * 1024);
        if free < len.saturating_add(keep) {
            return Err(JobError::InsufficientStorage);
        }
        Ok(())
    }

    /// Checks the free space, then stages the upload inside the job's own directory.
    pub fn stage_upload(&self, id: &str, bytes: &[u8]) -> Result<String, JobError> {
        self.ensure_space(bytes.len() as u64)?;
        Ok(self.store.stage_upload(id, bytes)?)
    }

    /// Cancels a queued or running job; deletes a finished one with its directory.
    pub fn remove(&self, id: &str) -> Result<(Removed, JobRecord), JobError> {
        let mut st = self.state();
        let rec = st.jobs.get_mut(id).ok_or(JobError::NotFound)?;
        if !rec.status.is_finished() {
            let was_running = rec.status == Status::Running;
            rec.status = Status::Cancelled;
            rec.finished_ms = Some(now_ms());
            let snapshot = rec.clone();
            self.store.write_job(&snapshot)?;
            if was_running && let Some(cur) = st.current.as_ref().filter(|c| c.id == id) {
                cur.cancel.store(true, Ordering::SeqCst);
            }
            drop(st);
            self.store.remove_staged(id, &snapshot.source);
            if !was_running {
                self.store.remove_audio(id);
            }
            return Ok((Removed::Cancelled, snapshot));
        }
        let snapshot = rec.clone();
        st.jobs.remove(id);
        drop(st);
        self.wait_until_idle(id);
        self.store.delete(id);
        Ok((Removed::Deleted, snapshot))
    }

    fn wait_until_idle(&self, id: &str) {
        let end = Instant::now() + WIND_DOWN_WAIT;
        while Instant::now() < end && self.state().current.as_ref().is_some_and(|c| c.id == id) {
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    pub fn result(&self, id: &str) -> Result<(StoredResult, JobRecord), JobError> {
        let rec = self.get(id).ok_or(JobError::NotFound)?;
        match rec.status {
            Status::Succeeded => {
                let r = self.store.read_result(id)?;
                Ok((r, rec))
            }
            Status::Failed => Err(JobError::Failed(rec.error.clone().unwrap_or_default())),
            Status::Cancelled => Err(JobError::Cancelled),
            Status::Queued | Status::Running => Err(JobError::NotFinished),
        }
    }

    /// Deletes finished jobs whose `finished_at` is older than `keep_results_days`.
    pub fn sweep_expired(&self, now_ms: u64) -> usize {
        let keep = self.cfg.jobs.keep_results_days.saturating_mul(DAY_MS);
        let expired: Vec<String> = self
            .state()
            .jobs
            .values()
            .filter(|j| j.status.is_finished())
            .filter(|j| {
                j.finished_ms
                    .is_some_and(|f| f.saturating_add(keep) <= now_ms)
            })
            .map(|j| j.id.clone())
            .collect();
        for id in &expired {
            self.state().jobs.remove(id);
            self.store.delete(id);
            tracing::info!(job = %id, "expired job deleted");
        }
        expired.len()
    }

    fn runner(self: Arc<Self>, rx: Receiver<()>, every: Duration) {
        let mut next_sweep = Instant::now() + every;
        while !self.shutdown.load(Ordering::SeqCst) {
            if let Some(id) = self.claim_next() {
                self.run_job(&id);
                continue;
            }
            let wait = next_sweep.saturating_duration_since(Instant::now());
            match rx.recv_timeout(wait) {
                Ok(()) | Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            if Instant::now() >= next_sweep {
                self.sweep_expired(now_ms());
                next_sweep = Instant::now() + every;
            }
        }
    }

    /// Oldest queued job, marked running and made current in one step.
    pub(super) fn claim_next(&self) -> Option<String> {
        let mut st = self.state();
        let id = st
            .jobs
            .values()
            .filter(|j| j.status == Status::Queued)
            .min_by(|a, b| (a.created_ms, &a.id).cmp(&(b.created_ms, &b.id)))?
            .id
            .clone();
        let rec = st.jobs.get_mut(&id)?;
        rec.status = Status::Running;
        rec.started_ms.get_or_insert_with(now_ms);
        rec.attempts = rec.attempts.saturating_add(1);
        let snapshot = rec.clone();
        if let Err(e) = self.store.write_job(&snapshot) {
            tracing::error!(job = %id, error = %e, "could not persist a job start");
        }
        st.current = Some(Current {
            id: id.clone(),
            cancel: Arc::new(AtomicBool::new(false)),
        });
        Some(id)
    }

    /// Applies `f` to a job that is still running, then persists it; false when it is not.
    pub(super) fn update_running(&self, id: &str, f: impl FnOnce(&mut JobRecord)) -> bool {
        let mut st = self.state();
        let Some(rec) = st.jobs.get_mut(id).filter(|r| r.status == Status::Running) else {
            return false;
        };
        f(rec);
        let snapshot = rec.clone();
        if let Err(e) = self.store.write_job(&snapshot) {
            tracing::error!(job = %id, error = %e, "could not persist job progress");
        }
        true
    }

    fn run_job(&self, id: &str) {
        let cancel = self
            .state()
            .current
            .as_ref()
            .map(|c| c.cancel.clone())
            .unwrap_or_default();
        tracing::info!(job = %id, "job started");
        let outcome = match self.run_job_inner(id, &cancel) {
            // A decoder or helper may be stopped along with the daemon; that is not the job's failure.
            Err(Stop::Failed(msg)) if self.shutdown.load(Ordering::SeqCst) => {
                tracing::warn!(job = %id, error = %msg, "job failed during shutdown; it is retried");
                Err(Stop::Halted)
            }
            outcome => outcome,
        };
        match outcome {
            Ok(()) => tracing::info!(job = %id, "job succeeded"),
            Err(Stop::Failed(msg)) => {
                tracing::warn!(job = %id, error = %msg, "job failed");
                let message = crate::redact::strip_any_path(msg);
                if self.update_running(id, |r| mark_failed(r, message)) {
                    self.remove_job_audio(id, &self.get(id).and_then(|r| r.source));
                }
            }
            Err(Stop::Halted) => {
                if self.shutdown.load(Ordering::SeqCst) {
                    self.update_running(id, |r| r.attempts = 0);
                    tracing::info!(job = %id, "job stopped for shutdown; it resumes at its next chunk");
                } else {
                    tracing::info!(job = %id, "job cancelled");
                    self.store.remove_audio(id);
                }
            }
        }
        self.state().current = None;
    }

    fn halted(&self, cancel: &AtomicBool) -> bool {
        cancel.load(Ordering::SeqCst) || self.shutdown.load(Ordering::SeqCst)
    }

    fn run_job_inner(&self, id: &str, cancel: &Arc<AtomicBool>) -> Result<(), Stop> {
        let rec = self.get(id).ok_or(Stop::Halted)?;
        let fail = |what: &str, e: &dyn std::fmt::Display| Stop::Failed(format!("{what}: {e}"));

        let samples = if self.store.audio_path(id).exists() {
            self.store
                .read_audio(id)
                .map_err(|e| fail("could not read the decoded audio", &e))?
        } else {
            let samples = self.decode_source(&rec, cancel)?;
            if self.halted(cancel) {
                return Err(Stop::Halted);
            }
            self.store
                .write_audio(id, &samples)
                .map_err(|e| fail("could not store the decoded audio", &e))?;
            samples
        };
        let secs = samples.len() as f64 / f64::from(SAMPLE_RATE);
        self.store.remove_staged(id, &rec.source);
        if !self.update_running(id, |r| {
            r.audio_seconds = Some(secs);
            r.source = None;
        }) {
            return Err(Stop::Halted);
        }
        if self.halted(cancel) {
            return Err(Stop::Halted);
        }

        let audio = Arc::new(samples);
        let mut pass = self.begin_diarization(id, &rec, &audio);
        let opts = Arc::new(rec.options.decode_options());
        let plan: Vec<[usize; 2]> = match rec.chunks.clone() {
            Some(p) => p,
            None => {
                let p: Vec<[usize; 2]> = self
                    .engine
                    .plan_chunks(&audio, &opts, cancel)
                    .ok_or(Stop::Halted)?
                    .into_iter()
                    .map(|s| [s.start, s.end])
                    .collect();
                let saved = p.clone();
                if !self.update_running(id, |r| r.chunks = Some(saved)) {
                    return Err(Stop::Halted);
                }
                p
            }
        };
        if self.halted(cancel) {
            return Err(Stop::Halted);
        }

        let n = plan.len();
        let mut lang = LanguagePin {
            request: rec.options.language.clone(),
            pinned: rec.language.clone(),
        };
        let model = if n > 0 {
            let (entry, path) = self
                .registry
                .resolve_installed(&rec.options.model)
                .map_err(|e| fail("model unavailable", &e))?;
            Some(ModelRef { id: entry.id, path })
        } else {
            None
        };
        let first = self.store.done_chunks(id);
        for (index, bounds) in plan.iter().enumerate().skip(first) {
            if self.halted(cancel) {
                return Err(Stop::Halted);
            }
            self.settle_diarization(id, &mut pass, false, cancel)?;
            let used = lang.for_chunk();
            let chunk = JobChunk {
                job_id: id.to_string(),
                index,
                last: index + 1 == n,
                model: model.clone().expect("a model exists when chunks do"),
                audio: audio.clone(),
                span: Span {
                    start: bounds[0],
                    end: bounds[1],
                },
                opts: opts.clone(),
                language: used.clone(),
                cancel: cancel.clone(),
            };
            let out = match self.engine.run_job_chunk(&chunk) {
                Ok(out) => out,
                Err(crate::engine::EngineError::Cancelled) => return Err(Stop::Halted),
                Err(e) => return Err(Stop::Failed(e.to_string())),
            };
            let report = lang.record(&out, &used);
            let file = ChunkFile {
                index,
                span: *bounds,
                language: report.language,
                detected: out.detected,
                segments: out.segments,
            };
            self.store
                .write_chunk(id, &file)
                .map_err(|e| fail("could not store a finished chunk", &e))?;
            let pin = lang.pinned.clone();
            let progress = (index + 1) as f64 / n as f64;
            if !self.update_running(id, |r| {
                r.progress = progress;
                r.language = pin;
                r.attempts = 0;
            }) {
                return Err(Stop::Halted);
            }
        }

        let result = self
            .assemble(id, &rec, n, lang.pinned, secs)
            .map_err(|e| fail("could not assemble the result", &e))?;
        self.store
            .write_result(id, &result)
            .map_err(|e| fail("could not store the result", &e))?;
        self.settle_diarization(id, &mut pass, true, cancel)?;
        if !self.update_running(id, |r| {
            r.status = Status::Succeeded;
            r.progress = 1.0;
            r.finished_ms = Some(now_ms());
        }) {
            return Err(Stop::Halted);
        }
        self.store.remove_audio(id);
        Ok(())
    }

    /// Starts the speaker pass over the whole decoded audio unless it is already stored or failed.
    fn begin_diarization(&self, id: &str, rec: &JobRecord, audio: &Arc<Vec<f32>>) -> Option<Pass> {
        if !rec.options.diarize {
            return None;
        }
        if let Ok(done) = self.store.read_diarization(id) {
            let speakers = done.speakers();
            self.update_running(id, |r| {
                r.diarization = Some(DiarStatus {
                    speakers: Some(speakers),
                    ..DiarStatus::of(DiarState::Succeeded)
                })
            });
            return None;
        }
        if rec
            .diarization
            .as_ref()
            .is_some_and(|d| d.status == DiarState::Failed)
        {
            return None;
        }
        let ctx = lock(&self.diar);
        let Some(ctx) = ctx.as_ref() else {
            drop(ctx);
            self.update_running(id, |r| {
                r.diarization = Some(DiarStatus::failed("diarizer_not_installed"))
            });
            return None;
        };
        let diarizer = ctx.diarizer.clone();
        let rt = ctx.rt.clone();
        let samples = audio.clone();
        let status = self.engine.status();
        let handle = rt.spawn(async move { diarizer.diarize_slots(samples, &status).await });
        self.update_running(id, |r| {
            r.diarization = Some(DiarStatus::of(DiarState::Running))
        });
        Some(Pass { handle, rt })
    }

    /// Stores the pass's turns and records its outcome once it has finished; with `wait` it blocks for that.
    /// A failed pass never fails the job.
    pub(super) fn settle_diarization(
        &self,
        id: &str,
        pass: &mut Option<Pass>,
        wait: bool,
        cancel: &AtomicBool,
    ) -> Result<(), Stop> {
        let Some(p) = pass.as_mut() else {
            return Ok(());
        };
        while !p.handle.is_finished() {
            if !wait {
                return Ok(());
            }
            if self.halted(cancel) {
                return Err(Stop::Halted);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let mut p = pass.take().expect("checked above");
        let outcome = match p.rt.block_on(&mut p.handle) {
            Ok(Ok(slots)) => {
                let stored = StoredDiarization::from_slots(&slots);
                match self.store.write_diarization(id, &stored) {
                    Ok(()) => DiarStatus {
                        speakers: Some(stored.speakers()),
                        ..DiarStatus::of(DiarState::Succeeded)
                    },
                    Err(e) => {
                        tracing::warn!(job = %id, error = %e, "could not store the speaker turns");
                        DiarStatus::failed("diarization_failed")
                    }
                }
            }
            Ok(Err(e)) => DiarStatus::failed(e.code),
            Err(_) => DiarStatus::failed("diarization_failed"),
        };
        // A failure recorded during shutdown would stop the pass from running again after the restart.
        if outcome.status == DiarState::Failed && self.shutdown.load(Ordering::SeqCst) {
            return Err(Stop::Halted);
        }
        if self.update_running(id, |r| r.diarization = Some(outcome)) {
            Ok(())
        } else {
            Err(Stop::Halted)
        }
    }

    fn decode_source(&self, rec: &JobRecord, cancel: &AtomicBool) -> Result<Vec<f32>, Stop> {
        let limits = DecodeLimits {
            ffmpeg_timeout: Duration::from_secs(self.cfg.jobs.ffmpeg_timeout_secs),
            max_secs: JOB_MAX_AUDIO_SECS,
        };
        let path = match &rec.source {
            Some(Source::Path { path }) => resolve_job_path(path, &self.cfg.jobs.path_roots)
                .ok_or_else(|| {
                    Stop::Failed("the audio file is gone or no longer under jobs.path_roots".into())
                })?,
            Some(Source::Upload { file }) => self
                .store
                .staged_path(&rec.id, file)
                .filter(|p| p.is_file())
                .ok_or_else(|| Stop::Failed("the staged upload is gone".into()))?,
            None => return Err(Stop::Failed("the job has no audio".into())),
        };
        audio::decode_file(&path, &limits, cancel).map_err(|e| match e {
            audio::AudioError::Cancelled => Stop::Halted,
            e => Stop::Failed(e.to_string()),
        })
    }

    fn assemble(
        &self,
        id: &str,
        rec: &JobRecord,
        n: usize,
        pinned: Option<String>,
        secs: f64,
    ) -> std::io::Result<StoredResult> {
        let mut segments = Vec::new();
        let mut first_language = None;
        for i in 0..n {
            let chunk = self.store.read_chunk(id, i)?;
            if first_language.is_none() {
                first_language = chunk.language.clone();
            }
            segments.extend(chunk.segments);
        }
        let (mut segments, repetitions) = pipeline::finalize_segments(segments);
        pipeline::correct_segments(&mut segments, &rec.options.corrections);
        for r in &repetitions {
            tracing::warn!(
                job = %id,
                phrase_words = r.phrase_words,
                count = r.count,
                "repetition loop collapsed"
            );
        }
        Ok(StoredResult {
            language: rec.options.language.clone().or(pinned).or(first_language),
            duration: secs,
            temperature: rec.options.temperature,
            segments,
            repetitions: repetitions.len(),
        })
    }
}
