//! Cohere Transcribe through the external `asr-helper` program (protocol 1): one child process per
//! loaded model, spawned and owned by one long-lived supervisor thread.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::json;

use crate::audio::SAMPLE_RATE;
use crate::config::expand_tilde;
use crate::engine::{EngineError, ModelRef, warmup_clip};
use crate::models::{CatalogEntry, Registry};
use crate::pipeline::{self, Segment, Word};
use crate::scheduler::{Backend, ChunkFailure, ChunkOut, ChunkTask, LoadReport};

/// Free GPU memory needed before the helper is started.
pub const MIN_FREE_MIB: u64 = 3112;
const PROTOCOL: u32 = 1;
/// Copies of the warm-up clip decoded before a load is ready, long enough to compile the pipelines.
const WARMUP_REPEATS: usize = 4;
/// How often a pending run looks at its abort flag and its limits.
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
            hello: Duration::from_secs(60),
            warmup: Duration::from_secs(60),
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
    pub timing: Timing,
    /// Free memory of that device in MiB; `None` when unknown.
    pub free_mib: Box<dyn Fn() -> Option<u64> + Send>,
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

enum Request {
    Load {
        model: ModelRef,
        reply: Sender<Result<(), EngineError>>,
    },
    Run {
        job: Job,
        reply: Sender<Result<Answer, ChunkFailure>>,
    },
    Close {
        reply: Sender<()>,
    },
}

/// Bytes for the child's stdin; `done` hears whether they were written.
struct Outgoing {
    bytes: Vec<u8>,
    done: Option<Sender<bool>>,
}

struct Session {
    child: Child,
    /// Dropping it closes the child's stdin.
    stdin: Sender<Outgoing>,
    /// Stdout lines; `None` is end of file.
    lines: Receiver<Option<String>>,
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

struct Supervisor {
    config: HelperConfig,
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
                    let started = self.start(&model);
                    self.model = Some(model);
                    let _ = reply.send(started);
                }
                Request::Run { job, reply } => {
                    let _ = reply.send(self.run(job));
                }
                Request::Close { reply } => {
                    self.close();
                    let _ = reply.send(());
                }
            }
        }
        self.close();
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
        }
    }

    /// Spawns a child for `model`, waits for its hello and warms it up. Only this thread spawns:
    /// the child's PR_SET_PDEATHSIG fires when the spawning thread exits.
    fn start(&mut self, model: &ModelRef) -> Result<(), EngineError> {
        let load = |m: String| EngineError::Load(format!("{}: {m}", model.id));
        let Some(device) = self.config.device.clone() else {
            return Err(load(
                "the asr helper needs a GPU and hark runs on the CPU".into(),
            ));
        };
        if !self.config.helper.is_file() {
            return Err(load(format!(
                "the asr helper is not at {}",
                self.config.helper.display()
            )));
        }
        if !model.path.is_file() {
            return Err(load("the model file is not installed".into()));
        }
        if let Some(free_mib) = (self.config.free_mib)()
            && free_mib < MIN_FREE_MIB
        {
            return Err(EngineError::NoGpuMemory {
                model: model.id.to_string(),
                need_mib: MIN_FREE_MIB,
                free_mib,
            });
        }
        let mut command = Command::new(&self.config.helper);
        command
            .arg("--model")
            .arg(&model.path)
            .arg("--device")
            .arg(&device)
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
        let mut child = command
            .spawn()
            .map_err(|e| load(format!("cannot start the asr helper: {e}")))?;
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
        };
        let hello = match threads {
            Ok(_) => self.hello(&session, &device),
            Err(e) => Err(format!("cannot start thread: {e}")),
        };
        match hello.and_then(|()| self.warm_up(&session)) {
            Ok(()) => {
                self.session = Some(session);
                Ok(())
            }
            Err(message) => {
                session.kill();
                Err(load(message))
            }
        }
    }

    fn hello(&self, session: &Session, device: &str) -> Result<(), String> {
        let limit = self.config.timing.hello;
        let line = match session.lines.recv_timeout(limit) {
            Ok(Some(line)) => line,
            Ok(None) | Err(RecvTimeoutError::Disconnected) => {
                return Err("the asr helper exited before its hello".into());
            }
            Err(RecvTimeoutError::Timeout) => {
                return Err(format!(
                    "the asr helper sent no hello within {} s",
                    limit.as_secs_f64()
                ));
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
            Ok(Line::Error { code, message, .. }) => Err(format!("{code}: {message}")),
            _ => Err("the asr helper sent an unreadable hello".into()),
        }
    }

    /// One run before the child counts as loaded: with an empty driver shader cache the first
    /// long clip takes seconds to compile pipelines.
    fn warm_up(&mut self, session: &Session) -> Result<(), String> {
        let clip = warmup_clip().repeat(WARMUP_REPEATS);
        let job = Job {
            pcm: pcm_bytes(&clip),
            samples: clip.len(),
            language: None,
            abort: Arc::default(),
        };
        let id = self.take_id();
        let timing = &self.config.timing;
        let failed = |why: String| format!("the warm-up run failed: {why}");
        match exchange(session, id, job, timing, timing.warmup) {
            Ok(Ok(_)) => Ok(()),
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

    fn run(&mut self, job: Job) -> Result<Answer, ChunkFailure> {
        self.drop_spoiled();
        if self.session.is_none() {
            let model = self
                .model
                .clone()
                .ok_or_else(|| ChunkFailure::Transient("no asr helper is loaded".into()))?;
            self.start(&model)
                .map_err(|e| ChunkFailure::Transient(e.to_string()))?;
        }
        let Some(session) = self.session.take() else {
            return Err(ChunkFailure::Transient("no asr helper is running".into()));
        };
        let id = self.take_id();
        let timing = &self.config.timing;
        let secs = job.samples as f64 / f64::from(SAMPLE_RATE);
        let limit = timing.run_base + Duration::from_secs_f64(secs * timing.run_per_audio);
        match exchange(&session, id, job, timing, limit) {
            Ok(answer) => {
                self.session = Some(session);
                answer
            }
            Err(Broken { why, reply }) => {
                tracing::warn!(reason = %why, "asr helper killed");
                session.kill();
                Err(reply)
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

/// One run on a live child.
fn exchange(
    session: &Session,
    id: u64,
    job: Job,
    timing: &Timing,
    limit: Duration,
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
                    break Err(ChunkFailure::Failed(format!("{code}: {message}")));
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
}

impl HelperBackend {
    pub fn new(config: HelperConfig) -> HelperBackend {
        let (tx, rx) = mpsc::channel();
        let supervisor = Supervisor {
            config,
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
        }
    }

    fn send(&self, request: Request) -> bool {
        self.tx.as_ref().is_some_and(|tx| tx.send(request).is_ok())
    }

    /// Ends the child, if any, and returns once it is reaped.
    pub fn close(&self) {
        let (reply, done) = mpsc::channel();
        if self.send(Request::Close { reply }) {
            let _ = done.recv();
        }
    }
}

impl Drop for HelperBackend {
    fn drop(&mut self) {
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
        let (reply, answered) = mpsc::channel();
        if !self.send(Request::Run { job, reply }) {
            return Err(gone());
        }
        let answer = loop {
            if abort.load(Ordering::SeqCst) {
                flag.store(true, Ordering::SeqCst);
            }
            match answered.recv_timeout(POLL) {
                Ok(answer) => break answer?,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Err(gone()),
            }
        };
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
