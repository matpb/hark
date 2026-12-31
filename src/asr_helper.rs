//! Cohere Transcribe through the external `asr-helper` program (protocol 1): one child process per
//! loaded model, spawned and owned by one long-lived supervisor thread.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::json;

use crate::audio::SAMPLE_RATE;
use crate::config::expand_tilde;
use crate::engine::{EngineError, IS_DEFAULT, ModelRef, warmup_clip};
use crate::models::{CatalogEntry, Registry};
use crate::pipeline::{self, Segment, Span, Word};
use crate::scheduler::{Backend, ChunkFailure, ChunkOut, ChunkTask, LoadReport};
use crate::server::strip_paths;

/// Free GPU memory needed before the helper is started.
pub const MIN_FREE_MIB: u64 = 3112;
const PROTOCOL: u32 = 1;
/// Copies of the warm-up clip decoded before a load is ready, long enough to compile the pipelines.
const WARMUP_REPEATS: usize = 4;
/// How often a pending hello or run looks at its abort flag and its limits.
const POLL: Duration = Duration::from_millis(10);
/// How often an idle child is looked at.
const IDLE_POLL: Duration = Duration::from_millis(100);
/// How long the write of a run may still take once its reply is in.
const WRITE_GRACE: Duration = Duration::from_secs(1);

/// `HARK_ASR_HELPER` when set, else the installed helper.
pub fn helper_path() -> PathBuf {
    std::env::var_os("HARK_ASR_HELPER").map_or_else(
        || expand_tilde("~/.local/lib/asr-helper/asr-helper"),
        PathBuf::from,
    )
}

/// What is missing for `entry` to run, one message each.
pub fn missing_files(
    helper: &std::path::Path,
    registry: &Registry,
    entry: &CatalogEntry,
) -> Vec<String> {
    let mut out = Vec::new();
    if !helper.is_file() {
        out.push(format!(
            "the asr helper is not at {}; {} cannot run",
            helper.display(),
            entry.id
        ));
    }
    if registry.locate(entry).is_none() {
        out.push(format!(
            "{} ({}) is not installed; run hark models pull {}",
            entry.id, entry.file, entry.id
        ));
    }
    out
}

/// The limits on a child; tests shorten them.
#[derive(Debug, Clone, Copy)]
pub struct Timing {
    pub hello: Duration,
    /// The limit of the run that warms a new child up.
    pub warmup: Duration,
    /// A run may take this plus `run_per_audio` times the audio length.
    pub run_base: Duration,
    pub run_per_audio: f64,
    /// How long a cancelled run may take to answer.
    pub cancel_grace: Duration,
    /// How long a child may take to exit once its stdin is closed.
    pub exit_grace: Duration,
}

impl Default for Timing {
    fn default() -> Timing {
        Timing {
            hello: Duration::from_secs(30),
            warmup: Duration::from_secs(30),
            run_base: Duration::from_secs(4),
            run_per_audio: 0.1,
            cancel_grace: Duration::from_secs(3),
            exit_grace: Duration::from_secs(2),
        }
    }
}

pub struct HelperConfig {
    pub helper: PathBuf,
    /// GPU description handed to `--device`; `None` when hark runs on the CPU.
    pub device: Option<String>,
    /// Which of the Vulkan devices with that description is meant, counted from 0.
    pub device_ordinal: usize,
    pub timing: Timing,
    /// Free memory of that device in MiB; `None` when unknown.
    pub free_mib: Box<dyn Fn() -> Option<u64> + Send>,
    /// Memory to leave free beyond `MIN_FREE_MIB`, for a default model that is not resident.
    pub reserve_mib: Box<dyn Fn() -> u64 + Send>,
    /// The catalog id of the default model; refusing it gives no advice to use the default.
    pub default_model: Option<&'static str>,
    /// Extra environment of the child; tests steer their fake with it.
    pub env: Vec<(String, String)>,
}

#[derive(Debug, Deserialize)]
struct ReplyWord {
    word: String,
    start: f64,
    end: f64,
}

/// One piece of up to 35 s of a reply, times relative to the audio sent.
#[derive(Debug, Deserialize)]
struct Piece {
    start: f64,
    end: f64,
    text: String,
    #[serde(default)]
    words: Vec<ReplyWord>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum Line {
    Hello {
        protocol: u32,
        device: String,
    },
    Result {
        id: u64,
        #[serde(default)]
        text: String,
        #[serde(default)]
        truncated: bool,
        segments: Vec<Piece>,
    },
    Cancelled {
        id: u64,
    },
    Error {
        id: Option<u64>,
        #[serde(default)]
        code: String,
        #[serde(default)]
        message: String,
    },
}

struct Answer {
    text: String,
    truncated: bool,
    pieces: Vec<Piece>,
}

struct Job {
    pcm: Vec<u8>,
    samples: usize,
    language: Option<String>,
    abort: Arc<AtomicBool>,
}

/// What a run gets instead of an answer.
enum RunError {
    Chunk(ChunkFailure),
    /// No child could be started for it.
    Start(EngineError),
    /// The child crashed or hung and was killed.
    Crashed(String),
}

impl From<ChunkFailure> for RunError {
    fn from(failure: ChunkFailure) -> RunError {
        RunError::Chunk(failure)
    }
}

enum Request {
    Load {
        model: ModelRef,
        reply: Sender<Result<(), EngineError>>,
    },
    Run {
        job: Job,
        reply: Sender<Result<Answer, RunError>>,
    },
    Close {
        reply: Sender<()>,
    },
    /// Starts a child when there is none and says how that went; with `refused_only`, only after
    /// a refusal for GPU memory.
    Revive {
        refused_only: bool,
        reply: Sender<Result<(), EngineError>>,
    },
}

/// Bytes for the child's stdin; `done` hears whether they were written.
struct Outgoing {
    bytes: Vec<u8>,
    done: Option<Sender<bool>>,
}

struct MemoryGate {
    free_mib: Box<dyn Fn() -> Option<u64> + Send>,
    reserve_mib: Box<dyn Fn() -> u64 + Send>,
}

/// What the attempts at the run over `span` of `audio` ran into.
struct RunFault {
    audio: Weak<Vec<f32>>,
    span: Span,
    /// The start the last attempt was refused.
    refused: Option<EngineError>,
    /// Attempts that lost their child, and why the last one did.
    crashes: u32,
    why: String,
}

impl RunFault {
    fn is_for(&self, audio: &Arc<Vec<f32>>, span: Span) -> bool {
        std::ptr::eq(self.audio.as_ptr(), Arc::as_ptr(audio)) && self.span == span
    }
}

/// Why there is no child although one was wanted.
#[derive(Debug, Clone)]
pub(crate) enum Down {
    NoMemory {
        model: String,
        need_mib: u64,
        free_mib: u64,
    },
    /// The detail of the load error of a start that failed otherwise.
    Unavailable(String),
    Crashed(String),
}

/// The state of the child.
#[derive(Debug, Clone)]
pub(crate) enum Health {
    Ready,
    Loading,
    NotLoaded,
    Down(Down),
}

/// What the backend and its supervisor both see.
struct Shared {
    default_model: Option<&'static str>,
    /// Behind a lock so that the self-load can ask while the supervisor is busy.
    gate: Mutex<MemoryGate>,
    /// A child exists, loading or loaded.
    child: AtomicBool,
    /// The child finished its warm-up.
    ready: AtomicBool,
    /// Closes not served yet, a drop included; a start gives up while there is one.
    closing: AtomicUsize,
    /// Starts asked for whose outcome is not recorded yet.
    starting: AtomicUsize,
    down: Mutex<Option<Down>>,
    /// The model of the last load.
    model: Mutex<Option<ModelRef>>,
    /// A start refused for memory is retried in the background.
    self_loading: AtomicBool,
    /// The daemon is stopping: no background start any more.
    quitting: AtomicBool,
    /// Kept until the engine takes them or the audio is gone.
    faults: Mutex<Vec<RunFault>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

impl Shared {
    /// `(need, free)` in MiB when the gate refuses a child; `None` also when free memory is unknown.
    fn short_of_memory(&self) -> Option<(u64, u64)> {
        let gate = lock(&self.gate);
        // Free first: asking waits for a whisper load, after which the reserve is gone.
        let free = (gate.free_mib)()?;
        let need = MIN_FREE_MIB.saturating_add((gate.reserve_mib)());
        (free < need).then_some((need, free))
    }

    /// Records why there is no child; logs one line when a wait for memory starts and one when it ends.
    fn set_down(&self, next: Option<Down>, outcome: &str) {
        let mut down = lock(&self.down);
        let waited = matches!(*down, Some(Down::NoMemory { .. }));
        if self.self_loading.load(Ordering::SeqCst) {
            match &next {
                Some(Down::NoMemory {
                    model,
                    need_mib,
                    free_mib,
                }) if !waited => {
                    tracing::info!(%model, need_mib, free_mib, "waiting for GPU memory");
                }
                Some(Down::NoMemory { .. }) => {}
                _ if waited => tracing::info!(outcome, "stopped waiting for GPU memory"),
                _ => {}
            }
        }
        *down = next;
    }

    fn waiting_for_memory(&self) -> bool {
        matches!(*lock(&self.down), Some(Down::NoMemory { .. }))
    }

    /// The fault record of the run over `span` of `audio`, made when there is none.
    fn fault(&self, audio: &Arc<Vec<f32>>, span: Span, note: impl FnOnce(&mut RunFault)) {
        let mut faults = lock(&self.faults);
        if let Some(fault) = faults.iter_mut().find(|f| f.is_for(audio, span)) {
            return note(fault);
        }
        let mut fault = RunFault {
            audio: Arc::downgrade(audio),
            span,
            refused: None,
            crashes: 0,
            why: String::new(),
        };
        note(&mut fault);
        faults.push(fault);
    }
}

/// Marks that a child exists for as long as its session does.
struct Live(Arc<Shared>);

impl Drop for Live {
    fn drop(&mut self) {
        self.0.ready.store(false, Ordering::SeqCst);
        self.0.child.store(false, Ordering::SeqCst);
    }
}

/// Counts a start as under way until it is dropped.
struct Starting(Arc<Shared>);

impl Starting {
    fn new(shared: &Arc<Shared>) -> Starting {
        shared.starting.fetch_add(1, Ordering::SeqCst);
        Starting(shared.clone())
    }
}

impl Drop for Starting {
    fn drop(&mut self) {
        self.0.starting.fetch_sub(1, Ordering::SeqCst);
    }
}

struct Session {
    child: Child,
    /// Dropping it closes the child's stdin.
    stdin: Sender<Outgoing>,
    /// Stdout lines; `None` is end of file.
    lines: Receiver<Option<String>>,
    _live: Live,
}

impl Session {
    fn kill(mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    /// Closes stdin and waits `grace` for the exit, then kills; the child is always reaped.
    fn close(self, grace: Duration) {
        let Session {
            mut child, stdin, ..
        } = self;
        drop(stdin);
        let deadline = Instant::now() + grace;
        while matches!(child.try_wait(), Ok(None)) && Instant::now() < deadline {
            std::thread::sleep(POLL);
        }
        let _ = child.kill();
        let _ = child.wait();
    }

    /// True when the child exited or said something nobody asked for.
    fn spoiled(&mut self) -> bool {
        !matches!(self.lines.try_recv(), Err(TryRecvError::Empty))
            || !matches!(self.child.try_wait(), Ok(None))
    }
}

fn pcm_bytes(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

fn write_stdin(mut stdin: ChildStdin, rx: Receiver<Outgoing>) {
    for out in rx {
        let ok = stdin
            .write_all(&out.bytes)
            .and_then(|()| stdin.flush())
            .is_ok();
        if let Some(done) = out.done {
            let _ = done.send(ok);
        }
        if !ok {
            break;
        }
    }
}

/// Calls `line` for each line of `from` until it ends or `line` returns false.
fn each_line(from: impl Read, mut line: impl FnMut(String) -> bool) {
    let mut reader = BufReader::new(from);
    let mut buf = Vec::new();
    while reader.read_until(b'\n', &mut buf).is_ok_and(|n| n > 0) {
        if !line(String::from_utf8_lossy(&buf).trim_end().to_string()) {
            break;
        }
        buf.clear();
    }
}

/// What the supervisor needs to start a child and run it.
struct ChildConfig {
    helper: PathBuf,
    device: Option<String>,
    device_ordinal: usize,
    timing: Timing,
    env: Vec<(String, String)>,
}

struct Supervisor {
    config: ChildConfig,
    shared: Arc<Shared>,
    session: Option<Session>,
    model: Option<ModelRef>,
    /// Never reused, across children too.
    next_id: u64,
}

impl Supervisor {
    fn serve(mut self, requests: Receiver<Request>) {
        loop {
            let request = if self.session.is_some() {
                match requests.recv_timeout(IDLE_POLL) {
                    Ok(r) => r,
                    Err(RecvTimeoutError::Timeout) => {
                        self.drop_spoiled();
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            } else {
                match requests.recv() {
                    Ok(r) => r,
                    Err(_) => break,
                }
            };
            match request {
                Request::Load { model, reply } => {
                    self.close();
                    let started = self.load(&model);
                    self.model = Some(model);
                    let _ = reply.send(started);
                }
                Request::Run { job, reply } => {
                    let _ = reply.send(self.run(job));
                }
                Request::Close { reply } => {
                    self.close();
                    self.shared.closing.fetch_sub(1, Ordering::SeqCst);
                    let _ = reply.send(());
                }
                Request::Revive {
                    refused_only,
                    reply,
                } => {
                    let _ = reply.send(self.revive(refused_only));
                }
            }
        }
        self.close();
    }

    /// A start nothing can abort but a close.
    fn load(&mut self, model: &ModelRef) -> Result<(), EngineError> {
        self.start(model, &AtomicBool::new(false)).map_err(|e| {
            e.unwrap_or_else(|| EngineError::Load(format!("{}: the load was stopped", model.id)))
        })
    }

    fn revive(&mut self, refused_only: bool) -> Result<(), EngineError> {
        self.drop_spoiled();
        if self.session.is_some() || (refused_only && !self.shared.waiting_for_memory()) {
            return Ok(());
        }
        match self.model.clone() {
            Some(model) => self.load(&model),
            None => Ok(()),
        }
    }

    fn close(&mut self) {
        if let Some(session) = self.session.take() {
            session.close(self.config.timing.exit_grace);
        }
    }

    fn drop_spoiled(&mut self) {
        if self.session.as_mut().is_some_and(Session::spoiled)
            && let Some(session) = self.session.take()
        {
            tracing::warn!("the idle asr helper exited or spoke out of turn; killed");
            session.kill();
            let why = "the idle asr helper exited or spoke out of turn".to_string();
            self.shared
                .set_down(Some(Down::Crashed(why)), "the helper was lost");
        }
    }

    /// True when `abort` is set or a close is waiting.
    fn stopped(&self, abort: &AtomicBool) -> bool {
        abort.load(Ordering::SeqCst) || self.shared.closing.load(Ordering::SeqCst) > 0
    }

    /// Starts a child for `model` and records the outcome. `Err(None)` when `abort` or a close
    /// stopped it, which is no failure.
    fn start(&mut self, model: &ModelRef, abort: &AtomicBool) -> Result<(), Option<EngineError>> {
        let _starting = Starting::new(&self.shared);
        let started = self.spawn(model, abort);
        match &started {
            Ok(()) => {
                self.shared.set_down(None, "the model is loaded");
                for fault in lock(&self.shared.faults).iter_mut() {
                    fault.refused = None;
                }
            }
            Err(Some(EngineError::NoGpuMemory {
                model,
                need_mib,
                free_mib,
            })) => {
                let down = Down::NoMemory {
                    model: model.clone(),
                    need_mib: *need_mib,
                    free_mib: *free_mib,
                };
                self.shared.set_down(Some(down), "refused");
            }
            Err(Some(e)) => {
                let detail = match e {
                    EngineError::Load(detail) => detail.clone(),
                    other => other.to_string(),
                };
                self.shared
                    .set_down(Some(Down::Unavailable(detail)), "the start failed");
            }
            Err(None) => {}
        }
        started
    }

    /// Spawns a child, waits for its hello and warms it up. Only this thread spawns: the child's
    /// PR_SET_PDEATHSIG fires when the spawning thread exits.
    fn spawn(&mut self, model: &ModelRef, abort: &AtomicBool) -> Result<(), Option<EngineError>> {
        if self.stopped(abort) {
            return Err(None);
        }
        let load = |m: String| Some(EngineError::Load(format!("{}: {m}", model.id)));
        let Some(device) = self.config.device.clone() else {
            return Err(load(
                "the asr helper needs a GPU and hark runs on the CPU".into(),
            ));
        };
        if !self.config.helper.is_file() {
            tracing::warn!(path = %self.config.helper.display(), "the asr helper is not installed");
            return Err(load("the asr helper is not installed".into()));
        }
        if !model.path.is_file() {
            return Err(load("the model file is not installed".into()));
        }
        if let Some((need_mib, free_mib)) = self.shared.short_of_memory() {
            let mark = match self.shared.default_model {
                Some(id) if id == model.id => IS_DEFAULT,
                _ => "",
            };
            return Err(Some(EngineError::NoGpuMemory {
                model: format!("{}{mark}", model.id),
                need_mib,
                free_mib,
            }));
        }
        let mut command = Command::new(&self.config.helper);
        command
            .arg("--model")
            .arg(&model.path)
            .arg("--device")
            .arg(&device);
        // Only when needed: an older helper does not know the argument.
        if self.config.device_ordinal > 0 {
            command
                .arg("--device-ordinal")
                .arg(self.config.device_ordinal.to_string());
        }
        command
            .envs(self.config.env.iter().map(|(k, v)| (k, v)))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            // SAFETY: prctl is async-signal-safe and takes no pointers here.
            unsafe {
                command.pre_exec(|| {
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                    Ok(())
                });
            }
        }
        let mut child = command.spawn().map_err(|e| {
            let helper = self.config.helper.display();
            tracing::warn!(path = %helper, error = %e, "cannot start the asr helper");
            load(format!("cannot start the asr helper: {e}"))
        })?;
        self.shared.child.store(true, Ordering::SeqCst);
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        let (stdin_tx, stdin_rx) = mpsc::channel();
        let (lines_tx, lines) = mpsc::channel();
        let threads = std::thread::Builder::new()
            .name("hark-asr-stdin".into())
            .spawn(move || write_stdin(stdin, stdin_rx))
            .and_then(|_| {
                std::thread::Builder::new()
                    .name("hark-asr-stdout".into())
                    .spawn(move || {
                        each_line(stdout, |l| lines_tx.send(Some(l)).is_ok());
                        let _ = lines_tx.send(None);
                    })
            })
            .and_then(|_| {
                std::thread::Builder::new()
                    .name("hark-asr-stderr".into())
                    .spawn(move || {
                        each_line(stderr, |l| {
                            tracing::debug!(target: "asr_helper", "{l}");
                            true
                        })
                    })
            });
        let session = Session {
            child,
            stdin: stdin_tx,
            lines,
            _live: Live(self.shared.clone()),
        };
        let hello = match threads {
            Ok(_) => self.hello(&session, &device, abort),
            Err(e) => Err(Some(format!("cannot start thread: {e}"))),
        };
        match hello.and_then(|()| self.warm_up(&session, abort)) {
            Ok(()) => {
                self.session = Some(session);
                self.shared.ready.store(true, Ordering::SeqCst);
                Ok(())
            }
            Err(why) => {
                session.kill();
                Err(why.and_then(load))
            }
        }
    }

    /// `Err(None)` when the start was stopped.
    fn hello(
        &self,
        session: &Session,
        device: &str,
        abort: &AtomicBool,
    ) -> Result<(), Option<String>> {
        let limit = self.config.timing.hello;
        let deadline = Instant::now() + limit;
        let line = loop {
            if self.stopped(abort) {
                return Err(None);
            }
            match session.lines.recv_timeout(POLL) {
                Ok(Some(line)) => break line,
                Ok(None) | Err(RecvTimeoutError::Disconnected) => {
                    return Err(Some("the asr helper exited before its hello".into()));
                }
                Err(RecvTimeoutError::Timeout) if Instant::now() >= deadline => {
                    return Err(Some(format!(
                        "the asr helper sent no hello within {} s",
                        limit.as_secs_f64()
                    )));
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
        };
        match serde_json::from_str::<Line>(&line) {
            Ok(Line::Hello {
                protocol,
                device: on,
            }) => {
                if protocol != PROTOCOL {
                    Err(format!(
                        "the asr helper speaks protocol {protocol}, not {PROTOCOL}"
                    ))
                } else if on != device {
                    Err(format!("the asr helper loaded on {on:?}, not {device:?}"))
                } else {
                    Ok(())
                }
            }
            Ok(Line::Error { code, message, .. }) => Err(child_error(&code, &message)),
            _ => Err("the asr helper sent an unreadable hello".into()),
        }
        .map_err(Some)
    }

    /// One run before the child counts as loaded: with an empty driver shader cache the first
    /// long clip takes seconds to compile pipelines.
    fn warm_up(&mut self, session: &Session, abort: &AtomicBool) -> Result<(), Option<String>> {
        let clip = warmup_clip().repeat(WARMUP_REPEATS);
        let job = Job {
            pcm: pcm_bytes(&clip),
            samples: clip.len(),
            language: None,
            abort: Arc::default(),
        };
        let id = self.take_id();
        let timing = &self.config.timing;
        let failed = |why: String| Some(format!("the warm-up run failed: {why}"));
        let stop = || self.stopped(abort);
        match exchange(session, id, job, timing, timing.warmup, &stop) {
            Ok(Ok(_)) => Ok(()),
            _ if stop() => Err(None),
            Ok(Err(ChunkFailure::Failed(why))) => Err(failed(why)),
            Ok(Err(_)) => Err(failed("no answer".into())),
            Err(broken) => Err(failed(broken.why)),
        }
    }

    fn take_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn run(&mut self, job: Job) -> Result<Answer, RunError> {
        self.drop_spoiled();
        if self.session.is_none() {
            let model = self
                .model
                .clone()
                .ok_or_else(|| ChunkFailure::Transient("no asr helper is loaded".into()))?;
            self.start(&model, &job.abort).map_err(|e| match e {
                Some(e) => RunError::Start(e),
                None => RunError::Chunk(ChunkFailure::Aborted),
            })?;
        }
        let Some(session) = self.session.take() else {
            return Err(ChunkFailure::Transient("no asr helper is running".into()).into());
        };
        let id = self.take_id();
        let timing = &self.config.timing;
        let secs = job.samples as f64 / f64::from(SAMPLE_RATE);
        let limit = timing.run_base + Duration::from_secs_f64(secs * timing.run_per_audio);
        match exchange(&session, id, job, timing, limit, &|| false) {
            Ok(answer) => {
                self.session = Some(session);
                Ok(answer?)
            }
            Err(Broken { why, reply }) => {
                tracing::warn!(reason = %why, "asr helper killed");
                session.kill();
                self.shared
                    .set_down(Some(Down::Crashed(why)), "the helper was lost");
                Err(match reply {
                    ChunkFailure::Transient(why) => RunError::Crashed(why),
                    other => other.into(),
                })
            }
        }
    }
}

/// Why a child can no longer be used, and what its run gets.
struct Broken {
    why: String,
    reply: ChunkFailure,
}

impl Broken {
    fn new(why: &str) -> Broken {
        Broken {
            why: why.to_string(),
            reply: ChunkFailure::Transient(why.to_string()),
        }
    }
}

/// The child's error text without file paths; the raw text goes to the log only.
fn child_error(code: &str, message: &str) -> String {
    let raw = format!("{code}: {message}");
    tracing::warn!(detail = %raw, "the asr helper reported an error");
    strip_paths(&raw)
}

/// One run on a live child; given up without a cancel once `stop` is true.
fn exchange(
    session: &Session,
    id: u64,
    job: Job,
    timing: &Timing,
    limit: Duration,
    stop: &dyn Fn() -> bool,
) -> Result<Result<Answer, ChunkFailure>, Broken> {
    let gone = || Broken::new("the asr helper stopped reading");
    let header = json!({"op": "run", "id": id, "samples": job.samples, "language": job.language});
    let mut bytes = format!("{header}\n").into_bytes();
    bytes.extend_from_slice(&job.pcm);
    let (done, written) = mpsc::channel();
    let deadline = Instant::now() + limit;
    session
        .stdin
        .send(Outgoing {
            bytes,
            done: Some(done),
        })
        .map_err(|_| gone())?;
    let mut wrote = false;
    let mut cancelled: Option<Instant> = None;
    let answer = loop {
        match session.lines.recv_timeout(POLL) {
            Ok(Some(line)) => match serde_json::from_str::<Line>(&line) {
                Ok(Line::Result {
                    id: got,
                    text,
                    truncated,
                    segments,
                }) if got == id => {
                    break Ok(Answer {
                        text,
                        truncated,
                        pieces: segments,
                    });
                }
                Ok(Line::Cancelled { id: got }) if got == id && cancelled.is_some() => {
                    break Err(ChunkFailure::Aborted);
                }
                Ok(Line::Error {
                    id: Some(got),
                    code,
                    message,
                }) if got == id => {
                    break Err(ChunkFailure::Failed(child_error(&code, &message)));
                }
                _ => {
                    return Err(Broken::new(
                        "the asr helper sent a reply that does not fit the run",
                    ));
                }
            },
            Ok(None) | Err(RecvTimeoutError::Disconnected) => {
                return Err(Broken::new("the asr helper exited during a run"));
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
        if !wrote {
            match written.try_recv() {
                Ok(true) => wrote = true,
                Ok(false) | Err(TryRecvError::Disconnected) => return Err(gone()),
                Err(TryRecvError::Empty) => {}
            }
        }
        if cancelled.is_none() && job.abort.load(Ordering::SeqCst) {
            let line = format!("{}\n", json!({"op": "cancel", "id": id}));
            session
                .stdin
                .send(Outgoing {
                    bytes: line.into_bytes(),
                    done: None,
                })
                .map_err(|_| gone())?;
            cancelled = Some(Instant::now());
        }
        if cancelled.is_some_and(|at| at.elapsed() >= timing.cancel_grace) {
            return Err(Broken::new("the asr helper did not answer a cancel"));
        }
        if Instant::now() >= deadline {
            return Err(Broken::new("the asr helper passed the deadline of a run"));
        }
        if stop() {
            return Err(Broken::new("the start of the asr helper was stopped"));
        }
    };
    // A child that answered without taking the audio cannot be trusted with the next run.
    if !wrote && written.recv_timeout(WRITE_GRACE) != Ok(true) {
        return Err(match answer {
            Err(refused @ ChunkFailure::Failed(_)) => Broken {
                why: "the asr helper refused a run without reading it".into(),
                reply: refused,
            },
            _ => gone(),
        });
    }
    Ok(answer)
}

/// The scheduler backend over the helper; one state.
pub struct HelperBackend {
    tx: Option<Sender<Request>>,
    thread: Option<JoinHandle<()>>,
    shared: Arc<Shared>,
}

impl HelperBackend {
    pub fn new(config: HelperConfig) -> HelperBackend {
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new(Shared {
            default_model: config.default_model,
            gate: Mutex::new(MemoryGate {
                free_mib: config.free_mib,
                reserve_mib: config.reserve_mib,
            }),
            child: AtomicBool::new(false),
            ready: AtomicBool::new(false),
            closing: AtomicUsize::new(0),
            starting: AtomicUsize::new(0),
            down: Mutex::default(),
            model: Mutex::default(),
            self_loading: AtomicBool::new(false),
            quitting: AtomicBool::new(false),
            faults: Mutex::default(),
        });
        let supervisor = Supervisor {
            config: ChildConfig {
                helper: config.helper,
                device: config.device,
                device_ordinal: config.device_ordinal,
                timing: config.timing,
                env: config.env,
            },
            shared: shared.clone(),
            session: None,
            model: None,
            next_id: 1,
        };
        let thread = std::thread::Builder::new()
            .name("hark-asr".into())
            .spawn(move || supervisor.serve(rx))
            .expect("spawn asr helper supervisor");
        HelperBackend {
            tx: Some(tx),
            thread: Some(thread),
            shared,
        }
    }

    /// What the runs over `span` of `audio` of `model` ran into, when it says more than their
    /// failure: the refused start, or two lost children.
    pub(crate) fn take_run_error(
        &self,
        audio: &Arc<Vec<f32>>,
        span: Span,
        model: &'static str,
    ) -> Option<EngineError> {
        let mut faults = lock(&self.shared.faults);
        let i = faults.iter().position(|f| f.is_for(audio, span))?;
        let fault = faults.swap_remove(i);
        fault.refused.or_else(|| {
            (fault.crashes >= 2).then_some(EngineError::Crashed {
                model,
                why: fault.why,
            })
        })
    }

    pub(crate) fn health(&self) -> Health {
        // Read first: a start records its child or its refusal before it stops counting.
        let starting = self.shared.starting.load(Ordering::SeqCst) > 0;
        if self.shared.child.load(Ordering::SeqCst) {
            return match self.shared.ready.load(Ordering::SeqCst) {
                true => Health::Ready,
                false => Health::Loading,
            };
        }
        // A recorded failure stands until the next start spawns or records its own.
        match lock(&self.shared.down).clone() {
            Some(down) => Health::Down(down),
            None if starting => Health::Loading,
            None => Health::NotLoaded,
        }
    }

    /// The model was unloaded or is being deleted: nothing brings it back by itself.
    pub(crate) fn forget(&self) {
        self.shared.set_down(None, "the model was unloaded");
    }

    pub(crate) fn waiting_for_memory(&self) -> bool {
        self.shared.waiting_for_memory()
    }

    pub(crate) fn enable_self_loading(&self) {
        self.shared.self_loading.store(true, Ordering::SeqCst);
    }

    /// No background start from now on. Does not block.
    pub(crate) fn stop_self_loading(&self) {
        self.shared.quitting.store(true, Ordering::SeqCst);
    }

    /// The model refused for GPU memory, once the gate would let it start.
    pub(crate) fn refused_model_with_room(&self) -> Option<ModelRef> {
        if self.shared.quitting.load(Ordering::SeqCst)
            || self.shared.child.load(Ordering::SeqCst)
            || !self.shared.waiting_for_memory()
        {
            return None;
        }
        let short = self.shared.short_of_memory();
        if let Some(Down::NoMemory {
            need_mib, free_mib, ..
        }) = &mut *lock(&self.shared.down)
            && let Some((need, free)) = short
        {
            (*need_mib, *free_mib) = (need, free);
        }
        match short {
            Some(_) => None,
            None => lock(&self.shared.model).clone(),
        }
    }

    /// Starts a child for a model that is loaded but lost its child to a refused start.
    pub(crate) fn revive(&self) {
        // The supervisor records and logs the outcome of the start.
        let _ = self.restart(true);
    }

    /// Starts a child for the loaded model when there is none, whatever took the last one.
    pub(crate) fn ensure_child(&self) -> Result<(), EngineError> {
        self.restart(false)
    }

    fn restart(&self, refused_only: bool) -> Result<(), EngineError> {
        let gone = || EngineError::Load("the asr helper supervisor is gone".into());
        let (reply, done) = mpsc::channel();
        // Covers the wait for the supervisor. Not the self-load's retry, whose reply can outlast an unload.
        let _starting = (!refused_only).then(|| Starting::new(&self.shared));
        if !self.send(Request::Revive {
            refused_only,
            reply,
        }) {
            return Err(gone());
        }
        done.recv().map_err(|_| gone())?
    }

    /// Every later start gives up; for the end of the engine.
    pub(crate) fn retire(&self) {
        self.shared.closing.fetch_add(1, Ordering::SeqCst);
    }

    /// A close is waiting for the supervisor.
    #[cfg(test)]
    pub(crate) fn closing(&self) -> bool {
        self.shared.closing.load(Ordering::SeqCst) > 0
    }

    #[cfg(test)]
    pub(crate) fn reserve_mib(&self) -> u64 {
        (lock(&self.shared.gate).reserve_mib)()
    }

    #[cfg(test)]
    pub(crate) fn default_model(&self) -> Option<&'static str> {
        self.shared.default_model
    }

    fn send(&self, request: Request) -> bool {
        self.tx.as_ref().is_some_and(|tx| tx.send(request).is_ok())
    }

    /// Ends the child, if any, and returns once it is reaped; a start in progress is stopped.
    pub fn close(&self) {
        self.shared.closing.fetch_add(1, Ordering::SeqCst);
        let (reply, done) = mpsc::channel();
        if self.send(Request::Close { reply }) {
            let _ = done.recv();
        }
    }
}

impl Drop for HelperBackend {
    fn drop(&mut self) {
        self.shared.closing.fetch_add(1, Ordering::SeqCst);
        drop(self.tx.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The reply's pieces as segments on the timeline of the task's audio.
fn absolute_pieces(
    answer: Answer,
    task: &ChunkTask,
    compacted: Option<&pipeline::Compacted>,
    sent_secs: f64,
) -> Vec<Segment> {
    let mut pieces = answer.pieces;
    if pieces.is_empty() && !answer.text.trim().is_empty() {
        pieces.push(Piece {
            start: 0.0,
            end: sent_secs,
            text: answer.text,
            words: Vec::new(),
        });
    }
    let segments: Vec<Segment> = pieces
        .into_iter()
        .map(|p| Segment {
            id: 0,
            seek_cs: (task.span.start / 160) as i64,
            start: p.start,
            end: p.end,
            text: p.text,
            tokens: Vec::new(),
            avg_logprob: 0.0,
            no_speech_prob: 0.0,
            words: p
                .words
                .into_iter()
                .map(|w| Word {
                    word: w.word,
                    start: w.start,
                    end: w.end,
                })
                .collect(),
        })
        .collect();
    if let Some(c) = compacted {
        return pipeline::remap_segments(segments, &c.map, 0.0);
    }
    let offset = task.span.start as f64 / f64::from(SAMPLE_RATE);
    segments
        .into_iter()
        .map(|mut s| {
            s.start += offset;
            s.end += offset;
            for w in &mut s.words {
                w.start += offset;
                w.end += offset;
            }
            s
        })
        .collect()
}

impl Backend for HelperBackend {
    fn load(&self, model: &ModelRef, _states: usize) -> Result<LoadReport, EngineError> {
        let started = Instant::now();
        let gone = || EngineError::Load("the asr helper supervisor is gone".into());
        let (reply, loaded) = mpsc::channel();
        *lock(&self.shared.model) = Some(model.clone());
        // Covers the wait for the supervisor, which may still be closing the last child.
        let _starting = Starting::new(&self.shared);
        if !self.send(Request::Load {
            model: model.clone(),
            reply,
        }) {
            return Err(gone());
        }
        loaded.recv().map_err(|_| gone())??;
        let load_ms = started.elapsed().as_millis() as u64;
        tracing::info!(model = model.id, ms = load_ms, "model loaded");
        Ok(LoadReport {
            load_ms,
            states: 1,
            vram_per_state_mib: None,
            fell_back: None,
        })
    }

    fn unload(&self) {
        self.close();
    }

    fn evict(&self, _id: &str) {
        self.close();
    }

    /// An admin or idle unload.
    fn drop_active(&self) {
        // No start between the two, or a refused one would record the wait again.
        self.shared.closing.fetch_add(1, Ordering::SeqCst);
        self.close();
        self.forget();
        self.shared.closing.fetch_sub(1, Ordering::SeqCst);
    }

    fn run(
        &self,
        _state: usize,
        task: &ChunkTask,
        abort: &AtomicBool,
    ) -> Result<ChunkOut, ChunkFailure> {
        let compacted =
            (task.pieces.len() >= 2).then(|| pipeline::compact(&task.audio, &task.pieces));
        let audio: &[f32] = match &compacted {
            Some(c) => &c.audio,
            None => &task.audio[task.span.start..task.span.end],
        };
        let flag = Arc::new(AtomicBool::new(false));
        let job = Job {
            pcm: pcm_bytes(audio),
            samples: audio.len(),
            language: task.language.clone(),
            abort: flag.clone(),
        };
        let gone = || ChunkFailure::Transient("the asr helper supervisor is gone".into());
        // An earlier attempt's refusal is stale, and a record without its audio is of no use.
        lock(&self.shared.faults).retain_mut(|f| {
            if f.is_for(&task.audio, task.span) {
                f.refused = None;
            }
            f.audio.strong_count() > 0
        });
        let (reply, answered) = mpsc::channel();
        if !self.send(Request::Run { job, reply }) {
            return Err(gone());
        }
        let answer = loop {
            if abort.load(Ordering::SeqCst) {
                flag.store(true, Ordering::SeqCst);
            }
            match answered.recv_timeout(POLL) {
                Ok(Ok(answer)) => break answer,
                Ok(Err(RunError::Chunk(failure))) => return Err(failure),
                Ok(Err(RunError::Start(error))) => {
                    let why = error.to_string();
                    self.shared
                        .fault(&task.audio, task.span, |f| f.refused = Some(error));
                    return Err(ChunkFailure::Transient(why));
                }
                Ok(Err(RunError::Crashed(why))) => {
                    self.shared.fault(&task.audio, task.span, |f| {
                        f.crashes += 1;
                        f.why.clone_from(&why);
                    });
                    return Err(ChunkFailure::Transient(why));
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Err(gone()),
            }
        };
        lock(&self.shared.faults).retain(|f| !f.is_for(&task.audio, task.span));
        if answer.truncated {
            tracing::warn!("the asr helper truncated its transcript");
        }
        let sent_secs = audio.len() as f64 / f64::from(SAMPLE_RATE);
        let pieces = absolute_pieces(answer, task, compacted.as_ref(), sent_secs);
        let (segments, spread) = pipeline::sentence_segments(&pieces);
        if spread > 0 {
            tracing::warn!(
                words = spread,
                "no word times; spread evenly over the piece"
            );
        }
        Ok(ChunkOut {
            segments,
            detected: None,
        })
    }
}

#[cfg(all(test, target_os = "linux"))]
pub(crate) mod tests {
    use std::io::Write;
    use std::process::Command;
    use std::sync::atomic::AtomicU64;

    use super::*;

    const FAKE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/fake-asr-helper.py"
    );

    const PATIENT: Duration = Duration::from_secs(60);

    fn scratch(tag: &str) -> (PathBuf, ModelRef) {
        let dir = std::env::temp_dir().join(format!("hark-helper-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cohere.gguf");
        std::fs::write(&path, b"x").unwrap();
        let model = ModelRef {
            id: "cohere-transcribe-2",
            path,
        };
        (dir, model)
    }

    fn config(helper: &str, env: Vec<(String, String)>) -> HelperConfig {
        if helper == FAKE {
            crate::require::python3();
        }
        HelperConfig {
            helper: helper.into(),
            device: Some("cpu".into()),
            device_ordinal: 0,
            // No healthy child reaches these, however loaded the machine.
            timing: Timing {
                hello: PATIENT,
                warmup: PATIENT,
                run_base: PATIENT,
                ..Timing::default()
            },
            free_mib: Box::new(|| None),
            reserve_mib: Box::new(|| 0),
            default_model: None,
            env,
        }
    }

    #[test]
    fn dropping_the_backend_stops_a_load() {
        let (dir, model) = scratch("drop");
        let env = vec![
            ("FAKE_ASR_DIR".to_string(), dir.display().to_string()),
            ("FAKE_ASR_HELLO".to_string(), "silent".to_string()),
        ];
        let backend = HelperBackend::new(config(FAKE, env));
        // Sent without waiting: `load` would borrow the backend until it is done.
        let (reply, loaded) = mpsc::channel();
        assert!(backend.send(Request::Load { model, reply }));
        let starts = dir.join("starts.jsonl");
        until("the child starts", || {
            std::fs::read_to_string(&starts).is_ok_and(|s| s.ends_with('\n'))
        });
        let start: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&starts).unwrap()).unwrap();
        let started = Instant::now();
        drop(backend);
        // Far below the hello limit, which is what a drop that did not stop the load would take.
        assert!(started.elapsed() < WAIT);
        assert!(!std::path::Path::new(&format!("/proc/{}", start["pid"])).exists());
        assert!(matches!(loaded.try_recv(), Ok(Err(EngineError::Load(_)))));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_start_error_is_kept_for_its_run_until_a_start_succeeds() {
        let (dir, model) = scratch("starterror");
        let env = vec![
            ("FAKE_ASR_DIR".to_string(), dir.display().to_string()),
            ("FAKE_ASR_PLAN".to_string(), "crash,ok".to_string()),
        ];
        let free = Arc::new(AtomicU64::new(1 << 20));
        let mut helper = config(FAKE, env);
        let asked = free.clone();
        helper.free_mib = Box::new(move || Some(asked.load(Ordering::SeqCst)));
        let backend = HelperBackend::new(helper);
        backend.load(&model, 1).unwrap();
        let task = |span: Span| ChunkTask {
            audio: Arc::new(vec![0.0; 32_000]),
            span,
            pieces: Arc::default(),
            opts: Arc::default(),
            language: None,
        };
        let span = Span {
            start: 0,
            end: 32_000,
        };
        let other = Span {
            start: 16_000,
            end: 32_000,
        };
        let run = |task: &ChunkTask| backend.run(0, task, &AtomicBool::new(false));
        let first = task(span);
        assert!(matches!(run(&first), Err(ChunkFailure::Transient(_))));
        free.store(100, Ordering::SeqCst);
        assert!(matches!(run(&first), Err(ChunkFailure::Transient(_))));
        let another = task(span);
        assert!(
            backend
                .take_run_error(&another.audio, span, model.id)
                .is_none()
        );
        assert!(
            backend
                .take_run_error(&first.audio, other, model.id)
                .is_none()
        );
        assert!(matches!(
            backend.take_run_error(&first.audio, span, model.id),
            Some(EngineError::NoGpuMemory { free_mib: 100, .. })
        ));
        assert!(
            backend
                .take_run_error(&first.audio, span, model.id)
                .is_none()
        );
        assert!(matches!(run(&first), Err(ChunkFailure::Transient(_))));
        free.store(1 << 20, Ordering::SeqCst);
        assert!(run(&another).is_ok());
        assert!(
            backend
                .take_run_error(&first.audio, span, model.id)
                .is_none()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// What a held look at the gate waits for: the free memory to answer with.
    type Held = (Sender<()>, Receiver<u64>);

    /// A memory gate on which a test can hold the supervisor's next look.
    #[derive(Clone)]
    pub(crate) struct HeldGate {
        pub free: Arc<AtomicU64>,
        next: Arc<Mutex<Option<Held>>>,
    }

    impl HeldGate {
        pub(crate) fn new(free: u64) -> HeldGate {
            HeldGate {
                free: Arc::new(AtomicU64::new(free)),
                next: Arc::default(),
            }
        }

        /// The signal that the look was reached, and the sender of its answer.
        pub(crate) fn hold(&self) -> (Receiver<()>, Sender<u64>) {
            let (entered, seen) = mpsc::channel();
            let (answer, held) = mpsc::channel();
            *lock(&self.next) = Some((entered, held));
            (seen, answer)
        }

        pub(crate) fn free_mib(&self) -> Box<dyn Fn() -> Option<u64> + Send> {
            let gate = self.clone();
            Box::new(move || {
                let supervisor = std::thread::current().name() == Some("hark-asr");
                let held = supervisor.then(|| lock(&gate.next).take()).flatten();
                Some(match held {
                    Some((entered, answer)) => {
                        entered.send(()).unwrap();
                        answer.recv_timeout(WAIT).expect("the gate opens")
                    }
                    None => gate.free.load(Ordering::SeqCst),
                })
            })
        }
    }

    pub(crate) const WAIT: Duration = Duration::from_secs(30);

    pub(crate) fn until(what: &str, mut done: impl FnMut() -> bool) {
        let end = Instant::now() + WAIT;
        while !done() {
            assert!(Instant::now() < end, "timed out waiting until {what}");
            std::thread::sleep(POLL);
        }
    }

    /// The pids of the fake's starts under `dir`.
    pub(crate) fn pids(dir: &std::path::Path) -> Vec<u64> {
        std::fs::read_to_string(dir.join("starts.jsonl"))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .filter_map(|s| s["pid"].as_u64())
            .collect()
    }

    /// Kills the newest child and waits until the supervisor saw it go.
    pub(crate) fn lose_child(backend: &HelperBackend, dir: &std::path::Path) {
        let pid = *pids(dir).last().expect("a child");
        let killed = Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .status()
            .unwrap();
        assert!(killed.success());
        until("the loss is seen", || {
            matches!(backend.health(), Health::Down(Down::Crashed(_)))
        });
    }

    fn held_backend(tag: &str) -> (HelperBackend, PathBuf, ModelRef, HeldGate) {
        let (dir, model) = scratch(tag);
        let gate = HeldGate::new(1 << 20);
        let env = vec![("FAKE_ASR_DIR".to_string(), dir.display().to_string())];
        let mut helper = config(FAKE, env);
        helper.free_mib = gate.free_mib();
        let backend = HelperBackend::new(helper);
        backend.load(&model, 1).unwrap();
        (backend, dir, model, gate)
    }

    #[test]
    fn a_drop_active_ends_a_wait_that_a_start_in_flight_records_again() {
        let (backend, dir, _, gate) = held_backend("dropwait");
        lose_child(&backend, &dir);
        gate.free.store(100, Ordering::SeqCst);
        let task = ChunkTask {
            audio: Arc::new(vec![0.0; 32_000]),
            span: Span {
                start: 0,
                end: 32_000,
            },
            pieces: Arc::default(),
            opts: Arc::default(),
            language: None,
        };
        backend.run(0, &task, &AtomicBool::new(false)).unwrap_err();
        assert!(backend.waiting_for_memory());
        let (entered, answer) = gate.hold();
        std::thread::scope(|s| {
            s.spawn(|| backend.revive());
            entered
                .recv_timeout(WAIT)
                .expect("the start is in the gate");
            let dropped = s.spawn(|| backend.drop_active());
            until("the close is asked for", || backend.closing());
            answer.send(100).unwrap();
            dropped.join().unwrap();
        });
        assert!(!backend.waiting_for_memory());
        assert!(matches!(backend.health(), Health::NotLoaded));
        assert_eq!(pids(&dir).len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn no_start_gets_between_the_close_and_the_forget_of_a_drop_active() {
        let (backend, dir, model, _) = held_backend("dropgap");
        let pid = pids(&dir)[0];
        std::thread::scope(|s| {
            // Holds `forget` back once the close is done.
            let down = lock(&backend.shared.down);
            s.spawn(|| backend.drop_active());
            until("the child is closed", || {
                !std::path::Path::new(&format!("/proc/{pid}")).exists()
            });
            let (reply, loaded) = mpsc::channel();
            assert!(backend.send(Request::Load { model, reply }));
            let mut answer = None;
            until("the start is answered or spawns", || {
                answer = answer.take().or_else(|| loaded.try_recv().ok());
                answer.is_some() || pids(&dir).len() > 1
            });
            assert_eq!(pids(&dir).len(), 1, "a child started");
            assert!(matches!(answer, Some(Err(EngineError::Load(_)))));
            drop(down);
        });
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_held_start_reports_loading_until_a_refusal_stands() {
        let (dir, model) = scratch("starting");
        let gate = HeldGate::new(1 << 20);
        let env = vec![("FAKE_ASR_DIR".to_string(), dir.display().to_string())];
        let mut helper = config(FAKE, env);
        helper.free_mib = gate.free_mib();
        let backend = HelperBackend::new(helper);
        let refused = || {
            matches!(
                backend.health(),
                Health::Down(Down::NoMemory { free_mib: 100, .. })
            )
        };
        assert!(matches!(backend.health(), Health::NotLoaded));
        let (entered, answer) = gate.hold();
        std::thread::scope(|s| {
            let load = s.spawn(|| backend.load(&model, 1));
            entered
                .recv_timeout(WAIT)
                .expect("the start is in the gate");
            assert!(matches!(backend.health(), Health::Loading));
            answer.send(100).unwrap();
            assert!(load.join().unwrap().is_err());
        });
        assert!(refused());
        // A retry looks at the gate again; the refusal stays on show.
        let (entered, answer) = gate.hold();
        std::thread::scope(|s| {
            let retry = s.spawn(|| backend.ensure_child());
            entered
                .recv_timeout(WAIT)
                .expect("the retry is in the gate");
            assert!(refused());
            answer.send(100).unwrap();
            assert!(retry.join().unwrap().is_err());
        });
        assert!(refused());
        assert_eq!(pids(&dir), Vec::<u64>::new());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn revive_waits_for_a_refusal_for_memory_and_ensure_child_does_not() {
        let (backend, dir, _, gate) = held_backend("revivekinds");
        lose_child(&backend, &dir);
        backend.revive();
        assert_eq!(pids(&dir).len(), 1);
        gate.free.store(100, Ordering::SeqCst);
        assert!(matches!(
            backend.ensure_child(),
            Err(EngineError::NoGpuMemory { free_mib: 100, .. })
        ));
        assert!(backend.waiting_for_memory());
        gate.free.store(1 << 20, Ordering::SeqCst);
        backend.ensure_child().unwrap();
        backend.ensure_child().unwrap();
        assert_eq!(pids(&dir).len(), 2);
        assert!(matches!(backend.health(), Health::Ready));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<u8>>>);

    impl Write for Log {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            lock(&self.0).extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_wait_for_memory_logs_one_line_at_its_start_and_one_at_its_end() {
        let backend = HelperBackend::new(config(FAKE, Vec::new()));
        let log = Log::default();
        let writer = log.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        let short = |free_mib| {
            Some(Down::NoMemory {
                model: "cohere-transcribe-2".into(),
                need_mib: 3112,
                free_mib,
            })
        };
        let count = |what: &str| {
            let text = String::from_utf8_lossy(&log.0.lock().unwrap()).into_owned();
            text.lines().filter(|l| l.contains(what)).count()
        };
        tracing::subscriber::with_default(subscriber, || {
            // Without the self-load nobody waits.
            backend.shared.set_down(short(1), "refused");
            backend.forget();
            assert_eq!(count("waiting for GPU memory"), 0);
            backend.enable_self_loading();
            for free in [1, 2, 3] {
                backend.shared.set_down(short(free), "refused");
            }
            assert_eq!(count("waiting for GPU memory"), 1);
            assert_eq!(count("stopped waiting"), 0);
            backend.shared.set_down(None, "the model is loaded");
            backend.shared.set_down(None, "the model is loaded");
        });
        assert_eq!(count("stopped waiting for GPU memory"), 1);
        assert_eq!(count("the model is loaded"), 1);
        assert_eq!(count("waiting for GPU memory"), 2, "the start and the end");
    }

    #[test]
    fn a_missing_helper_is_logged_with_its_path() {
        let (dir, model) = scratch("path");
        let backend = HelperBackend::new(config("/nonexistent/asr-helper", Vec::new()));
        let mut supervisor = Supervisor {
            config: ChildConfig {
                helper: "/nonexistent/asr-helper".into(),
                device: Some("cpu".into()),
                device_ordinal: 0,
                timing: Timing::default(),
                env: Vec::new(),
            },
            shared: backend.shared.clone(),
            session: None,
            model: None,
            next_id: 1,
        };
        let log = Log::default();
        let writer = log.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        let started = tracing::subscriber::with_default(subscriber, || {
            supervisor.start(&model, &AtomicBool::new(false))
        });
        let error = started.unwrap_err().expect("a failure").to_string();
        assert!(!error.contains('/'), "{error}");
        let log = String::from_utf8(lock(&log.0).clone()).unwrap();
        assert!(
            log.lines()
                .any(|l| l.contains(" WARN ") && l.contains("path=/nonexistent/asr-helper")),
            "{log}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
