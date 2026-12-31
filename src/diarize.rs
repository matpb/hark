//! Speaker diarization through the external `speaker-helper` program (protocol 1): live sessions, voiceprints and file passes.
//! The daemon only spawns the helper and speaks its stdin/stdout protocol; no vector, turn or audio is logged or stored.

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStderr, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::config::{Config, expand_tilde};
use crate::models::Registry;
use crate::scheduler::StatusReport;
use crate::server::strip_paths;
use crate::sys::lock;

pub const SLOTS_MAX: u32 = 8;
/// Most samples the helper accepts in one frame (10 s at 16 kHz).
pub const MAX_FRAME_SAMPLES: usize = 160_000;
const CONTROL_FRAME: u32 = 0xFFFF_FFFF;
const HELLO_TIMEOUT: Duration = Duration::from_secs(120);
const STEP_TIMEOUT: Duration = Duration::from_secs(120);
const EXIT_GRACE: Duration = Duration::from_secs(10);
const EMBED_TIMEOUT: Duration = Duration::from_secs(600);
const MAX_TURNS: usize = 20_000;
const FILE_TIMEOUT_FLOOR: Duration = Duration::from_secs(60);
/// Samples per 64 KiB stdin block of a file pass.
const BLOCK_SAMPLES: usize = 16_384;
/// A speaker with less speech than this gets no voiceprint.
const MIN_PRINT_SECS: f64 = 5.0;
const SAMPLE_RATE: f64 = 16_000.0;

const DIAR_PARAM: &str = "x_diarize";

const SESSION_PARAM: &str = "x_diarize_session";
const EMBED_PARAM: &str = "x_embeddings";

/// A 400 on a diarization route: `param` names the request field and `code` is a stable identifier
/// of the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiarError {
    pub param: &'static str,
    pub code: &'static str,
    pub message: String,
}

fn session_err(code: &'static str, message: impl Into<String>) -> DiarError {
    DiarError {
        param: SESSION_PARAM,
        code,
        message: message.into(),
    }
}

fn embed_err(code: &'static str, message: impl Into<String>) -> DiarError {
    DiarError {
        param: EMBED_PARAM,
        code,
        message: message.into(),
    }
}

fn file_err(code: &'static str, message: impl Into<String>) -> DiarError {
    DiarError {
        param: DIAR_PARAM,
        code,
        message: message.into(),
    }
}

fn off_message() -> &'static str {
    "speaker diarization is off; set `enabled = true` under [diarization] in the config or start with `hark serve --diarization`"
}

/// The 400 every diarization route answers while `[diarization] enabled` is false.
pub fn disabled() -> DiarError {
    session_err("diarization_disabled", off_message())
}

/// The same refusal with `param: "x_diarize"`, for `POST /hark/v1/diarize`.
pub fn file_disabled() -> DiarError {
    file_err("diarization_disabled", off_message())
}

fn expired() -> DiarError {
    session_err(
        "session_expired",
        "the diarization session is unknown or has ended; open a new one",
    )
}

/// What a successful open reports to the client.
#[derive(Debug, Clone)]
pub struct OpenInfo {
    pub id: String,
    pub device: String,
    pub voiceprint_model: Option<String>,
}

struct Hello {
    device: String,
    vram_mib: u64,
    embeddings: Option<bool>,
}

enum OpenFailure {
    NotInstalled(String),
    VoiceprintUnavailable(String),
    NoCapacity(String),
}

impl From<OpenFailure> for DiarError {
    fn from(f: OpenFailure) -> DiarError {
        match f {
            OpenFailure::NotInstalled(m) => session_err("diarizer_not_installed", m),
            OpenFailure::VoiceprintUnavailable(m) => session_err("voiceprint_model_unavailable", m),
            OpenFailure::NoCapacity(m) => session_err("no_capacity", m),
        }
    }
}

struct Request {
    frames: Vec<Vec<u8>>,
    close: bool,
    reply: tokio::sync::oneshot::Sender<Result<Vec<Value>, ()>>,
}

struct Session {
    id: String,
    tx: mpsc::Sender<Request>,
    dead: Arc<AtomicBool>,
    started: Instant,
    device: String,
    vram_mib: u64,
    slots: Mutex<BTreeSet<u32>>,
}

enum State {
    Empty,
    Opening,
    Live(Arc<Session>),
}

/// What the last file pass left behind for `/hark/v1/status`; codes and numbers only.
#[derive(Default)]
struct FileStats {
    device: Option<String>,
    device_reason: Option<&'static str>,
    last_error: Option<&'static str>,
    load_secs: Option<f64>,
    realtime_factor: Option<f64>,
}

/// Shared with the blocking thread of a pass, which outlives a dropped request.
struct FileShared {
    permits: Arc<tokio::sync::Semaphore>,
    running: AtomicU64,
    queued: AtomicU64,
    stats: Mutex<FileStats>,
}

/// Decrements a counter when dropped.
struct Counted<'a>(&'a AtomicU64);

impl<'a> Counted<'a> {
    fn new(c: &'a AtomicU64) -> Counted<'a> {
        c.fetch_add(1, Ordering::SeqCst);
        Counted(c)
    }
}

impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The helper's turns for one file with their slot numbers, times in milliseconds.
pub struct SlotTurns {
    pub duration: f64,
    pub turns: Vec<crate::speaker_join::Turn>,
}

pub struct Diarizer {
    config: Arc<Config>,
    registry: Arc<Registry>,
    state: Mutex<State>,
    last_vram_mib: AtomicU64,
    files: Arc<FileShared>,
    timeout_floor: Duration,
}

/// Puts the slot back to `Empty` when an open is dropped or fails before it went live.
struct OpeningGuard<'a>(&'a Diarizer);

impl Drop for OpeningGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.0.lock();
        if matches!(*st, State::Opening) {
            *st = State::Empty;
        }
    }
}

impl Diarizer {
    pub fn new(config: Arc<Config>, registry: Arc<Registry>) -> Diarizer {
        Diarizer {
            registry,
            state: Mutex::new(State::Empty),
            last_vram_mib: AtomicU64::new(0),
            files: Arc::new(FileShared {
                permits: Arc::new(tokio::sync::Semaphore::new(
                    config.diarization.max_concurrent.max(1),
                )),
                running: AtomicU64::new(0),
                queued: AtomicU64::new(0),
                stats: Mutex::new(FileStats::default()),
            }),
            timeout_floor: FILE_TIMEOUT_FLOOR,
            config,
        }
    }

    /// Replaces the 60 s floor of the per-pass timeout; for tests.
    pub fn with_timeout_floor(mut self, floor: Duration) -> Diarizer {
        self.timeout_floor = floor;
        self
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        lock(&self.state)
    }

    pub fn enabled(&self) -> bool {
        self.config.diarization.enabled
    }

    fn helper_path(&self) -> Option<PathBuf> {
        let p = expand_tilde(&self.config.diarization.helper);
        p.is_file().then_some(p)
    }

    fn model_file(&self, id: &str) -> Option<PathBuf> {
        let entry = self.registry.lookup_catalog(id).ok()?;
        self.registry.locate(entry)
    }

    fn diar_model(&self) -> Option<PathBuf> {
        self.model_file(&self.config.diarization.model)
    }

    /// The helper and the diarization model, or `diarizer_not_installed` under `param`.
    fn helper_and_model(&self, param: &'static str) -> Result<(PathBuf, PathBuf), DiarError> {
        self.helper_path()
            .zip(self.diar_model())
            .ok_or_else(|| DiarError {
                param,
                code: "diarizer_not_installed",
                message: "the speaker helper or the diarization model is not installed; see diarization.helper and `hark models pull nemotron3-diar`".into(),
            })
    }

    fn voiceprint_missing(&self, param: &'static str) -> DiarError {
        DiarError {
            param,
            code: "voiceprint_model_not_installed",
            message: format!(
                "the voiceprint model is not installed; run `hark models pull {}`",
                self.config.diarization.voiceprint_model
            ),
        }
    }

    fn embed_model(&self) -> Option<PathBuf> {
        self.model_file(&self.config.diarization.voiceprint_model)
    }

    pub fn installed(&self) -> bool {
        self.helper_path().is_some() && self.diar_model().is_some()
    }

    pub fn voiceprint_model_installed(&self) -> bool {
        self.embed_model().is_some()
    }

    /// The `diarization` object of `GET /hark/v1/status`: never an id, vector or audio.
    pub fn status_json(&self) -> Value {
        let session = {
            let mut st = self.lock();
            match &*st {
                State::Live(s) if s.dead.load(Ordering::SeqCst) => {
                    *st = State::Empty;
                    Value::Null
                }
                State::Live(s) => json!({
                    "device": s.device,
                    "age_secs": s.started.elapsed().as_secs(),
                    "slots": lock(&s.slots).len(),
                    "vram_mib": s.vram_mib,
                }),
                _ => Value::Null,
            }
        };
        let stats = lock(&self.files.stats);
        json!({
            "enabled": self.enabled(),
            "installed": self.installed(),
            "voiceprint_model_installed": self.voiceprint_model_installed(),
            "session": session,
            "model": self.config.diarization.model,
            "device": stats.device,
            "device_reason": stats.device_reason,
            "running": self.files.running.load(Ordering::SeqCst),
            "queued": self.files.queued.load(Ordering::SeqCst),
            "last_error": stats.last_error,
            "load_secs": stats.load_secs,
            "realtime_factor": stats.realtime_factor,
        })
    }

    fn reserve_mib(&self, status: &StatusReport) -> u64 {
        let seen = status
            .models
            .iter()
            .filter(|m| m.active)
            .chain(status.models.iter())
            .find_map(|m| m.vram_per_state_mib);
        match seen {
            Some(v) => {
                self.last_vram_mib.store(v, Ordering::SeqCst);
                v
            }
            None => self.last_vram_mib.load(Ordering::SeqCst),
        }
    }

    pub async fn open(
        &self,
        x_embeddings: bool,
        status: &StatusReport,
    ) -> Result<OpenInfo, DiarError> {
        let cfg = &self.config.diarization;
        if !cfg.enabled {
            return Err(disabled());
        }
        let (helper, diar_model) = self.helper_and_model(SESSION_PARAM)?;
        let embed_model = self.embed_model();
        if x_embeddings && embed_model.is_none() {
            return Err(self.voiceprint_missing(SESSION_PARAM));
        }
        if status.degraded {
            return Err(session_err(
                "no_capacity",
                "hark is running on the CPU after a GPU failure; live diarization needs the GPU",
            ));
        }
        let reserve = self.reserve_mib(status);
        let device = if cfg.device == "auto" {
            helper_auto_device(&status.device.name)
        } else {
            cfg.device.clone()
        };

        {
            let mut st = self.lock();
            match &*st {
                State::Opening => return Err(limit_err()),
                State::Live(s) if !s.dead.load(Ordering::SeqCst) => return Err(limit_err()),
                _ => {}
            }
            *st = State::Opening;
        }
        let guard = OpeningGuard(self);

        let mut cmd = Command::new(helper);
        cmd.args(["--protocol", "1", "--preset", "streaming", "--diar-model"])
            .arg(&diar_model)
            .args(["--device", &device])
            .args(["--reserve-mib", &reserve.to_string()])
            .args(["--lease-secs", &cfg.lease_secs.to_string()])
            .args(["--embeddings", if x_embeddings { "true" } else { "false" }]);
        if let Some(p) = &embed_model {
            cmd.arg("--embed-model").arg(p);
        }

        let (open_tx, open_rx) = tokio::sync::oneshot::channel();
        let (tx, rx) = mpsc::channel();
        let dead = Arc::new(AtomicBool::new(false));
        let thread_dead = dead.clone();
        std::thread::Builder::new()
            .name("hark-diarize-session".into())
            .spawn(move || run_session(cmd, open_tx, rx, thread_dead))
            .map_err(|e| session_err("no_capacity", format!("cannot start a thread: {e}")))?;
        let hello = open_rx
            .await
            .map_err(|_| session_err("no_capacity", "the speaker helper did not start"))?
            .map_err(DiarError::from)?;

        let mut raw = [0u8; 32];
        crate::sys::fill_random(&mut raw)
            .map_err(|e| session_err("no_capacity", format!("no random source: {e}")))?;
        let id: String = raw.iter().map(|b| format!("{b:02x}")).collect();
        let voiceprint_model = (x_embeddings && hello.embeddings.unwrap_or(true))
            .then(|| cfg.voiceprint_model.clone());
        let session = Arc::new(Session {
            id: id.clone(),
            tx,
            dead,
            started: Instant::now(),
            device: hello.device.clone(),
            vram_mib: hello.vram_mib,
            slots: Mutex::new(BTreeSet::new()),
        });
        *self.lock() = State::Live(session);
        drop(guard);
        tracing::info!(device = %hello.device, "diarization session opened");
        Ok(OpenInfo {
            id,
            device: hello.device,
            voiceprint_model,
        })
    }

    fn get(&self, id: &str) -> Result<Arc<Session>, DiarError> {
        if !self.enabled() {
            return Err(disabled());
        }
        let mut st = self.lock();
        match &*st {
            State::Live(s) if same_id(&s.id, id) => {
                if s.dead.load(Ordering::SeqCst) {
                    *st = State::Empty;
                    Err(expired())
                } else {
                    Ok(s.clone())
                }
            }
            _ => Err(expired()),
        }
    }

    fn remove(&self, id: &str) {
        let mut st = self.lock();
        if matches!(&*st, State::Live(s) if s.id == id) {
            *st = State::Empty;
        }
    }

    async fn exchange(
        &self,
        s: &Arc<Session>,
        frames: Vec<Vec<u8>>,
        close: bool,
    ) -> Result<Vec<Value>, DiarError> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        let sent = s.tx.send(Request {
            frames,
            close,
            reply,
        });
        let out = match sent {
            Ok(()) => rx.await.map_err(|_| ()).and_then(|r| r),
            Err(_) => Err(()),
        };
        out.map_err(|()| {
            self.remove(&s.id);
            expired()
        })
    }

    fn note_slots(s: &Session, v: &Value) {
        let mut slots = lock(&s.slots);
        for t in v["turns"].as_array().into_iter().flatten() {
            if let Some(n) = t["slot"].as_u64() {
                slots.insert(n as u32);
            }
        }
        if let Some(m) = v["voiceprints"].as_object() {
            slots.extend(m.keys().filter_map(|k| k.parse::<u32>().ok()));
        }
    }

    pub async fn audio(&self, id: &str, body: &[u8]) -> Result<Value, DiarError> {
        let s = self.get(id)?;
        if body.is_empty() || !body.len().is_multiple_of(2) {
            return Err(session_err(
                "bad_audio",
                "the body must be PCM16 little-endian mono 16 kHz, a whole number of samples and not empty",
            ));
        }
        let lines = self.exchange(&s, pcm_frames(body), false).await?;
        let merged = merge_steps(&lines);
        Self::note_slots(&s, &merged);
        Ok(merged)
    }

    pub async fn patch(&self, id: &str, embeddings: bool) -> Result<Value, DiarError> {
        let s = self.get(id)?;
        let payload = json!({"embeddings": embeddings}).to_string();
        let mut frame = Vec::new();
        frame.extend_from_slice(&CONTROL_FRAME.to_le_bytes());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(payload.as_bytes());
        let lines = self.exchange(&s, vec![frame], false).await?;
        match lines.last().and_then(|l| l["warning"].as_str()) {
            Some("voiceprint_model_not_installed") => {
                return Err(embed_err(
                    "voiceprint_model_not_installed",
                    "the voiceprint model is not installed; the session keeps running without voiceprints",
                ));
            }
            Some("voiceprint_model_unavailable") => {
                return Err(embed_err(
                    "voiceprint_model_unavailable",
                    "the voiceprint model could not be loaded; the session keeps running without voiceprints",
                ));
            }
            _ => {}
        }
        let merged = merge_steps(&lines);
        Self::note_slots(&s, &merged);
        Ok(merged)
    }

    pub async fn close(&self, id: &str) -> Result<Value, DiarError> {
        let s = self.get(id)?;
        let lines = self.exchange(&s, Vec::new(), true).await?;
        self.remove(&s.id);
        Ok(merge_steps(&lines))
    }

    /// The checks of `POST /hark/v1/diarize` that need no audio, run before any decoding.
    pub fn file_ready(&self, x_embeddings: bool) -> Result<(), DiarError> {
        if !self.enabled() {
            return Err(file_disabled());
        }
        self.helper_and_model(DIAR_PARAM)?;
        if x_embeddings && !self.voiceprint_model_installed() {
            return Err(self.voiceprint_missing(EMBED_PARAM));
        }
        Ok(())
    }

    /// Speaker turns (and voiceprints when asked) for one decoded file, through the helper's offline preset.
    pub async fn diarize_file(
        &self,
        samples: Arc<Vec<f32>>,
        x_embeddings: bool,
        status: &StatusReport,
    ) -> Result<Value, DiarError> {
        self.file_pass(samples, x_embeddings, false, status).await
    }

    /// The file pass without letters or voiceprints: the helper's slots as it printed them.
    pub async fn diarize_slots(
        &self,
        samples: Arc<Vec<f32>>,
        status: &StatusReport,
    ) -> Result<SlotTurns, DiarError> {
        let v = self.file_pass(samples, false, true, status).await?;
        parse_slot_turns(&v).ok_or_else(|| {
            file_err(
                "diarization_failed",
                "the speaker helper failed on this file",
            )
        })
    }

    async fn file_pass(
        &self,
        samples: Arc<Vec<f32>>,
        x_embeddings: bool,
        slots_only: bool,
        status: &StatusReport,
    ) -> Result<Value, DiarError> {
        let cfg = &self.config.diarization;
        if !cfg.enabled {
            return Err(file_disabled());
        }
        let (helper, diar_model) = self.helper_and_model(DIAR_PARAM)?;
        let embed_model = x_embeddings
            .then(|| {
                self.embed_model()
                    .ok_or_else(|| self.voiceprint_missing(EMBED_PARAM))
            })
            .transpose()?;
        let (device, reason) = if cfg.device == "cpu" {
            ("cpu".to_string(), Some("configured"))
        } else if status.degraded {
            ("cpu".to_string(), Some("hark_degraded"))
        } else {
            let d = if cfg.device == "auto" {
                helper_auto_device(&status.device.name)
            } else {
                cfg.device.clone()
            };
            if d == "cpu" {
                (d, Some("configured"))
            } else {
                (d, None)
            }
        };
        let audio_secs = samples.len() as f64 / SAMPLE_RATE;
        let plan = FilePlan {
            helper,
            diar_model,
            embed_model,
            embeddings: x_embeddings,
            slots_only,
            device,
            reason,
            reserve: self.reserve_mib(status),
            timeout: file_timeout(self.timeout_floor, audio_secs),
            samples,
            voiceprint_model: cfg.voiceprint_model.clone(),
        };

        let queued = Counted::new(&self.files.queued);
        let permit = self
            .files
            .permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| file_err("diarization_failed", "the diarization queue is closed"))?;
        drop(queued);
        let files = self.files.clone();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let _running = Counted::new(&files.running);
            let started = Instant::now();
            let out = run_file_pass(&plan);
            let wall = started.elapsed().as_secs_f64();
            let mut st = lock(&files.stats);
            if let Some(l) = out.load_secs {
                st.load_secs = Some(l);
            }
            match out.result {
                Ok(done) => {
                    st.device = Some(out.device.clone());
                    st.device_reason = out.reason;
                    st.last_error = None;
                    st.realtime_factor = (audio_secs > 0.0).then(|| wall / audio_secs);
                    tracing::info!(
                        device = %out.device,
                        device_reason = ?out.reason,
                        audio_secs,
                        wall_secs = wall,
                        speakers = done["speakers"].as_array().map_or(0, Vec::len),
                        "diarization file pass"
                    );
                    Ok(done)
                }
                Err(e) => {
                    st.last_error = Some(e.code);
                    tracing::info!(
                        device = %out.device,
                        device_reason = ?out.reason,
                        audio_secs,
                        wall_secs = wall,
                        code = e.code,
                        "diarization file pass failed"
                    );
                    Err(e)
                }
            }
        })
        .await
        .map_err(|_| file_err("diarization_failed", "the diarization pass was interrupted"))?
    }

    /// Checks everything `POST /hark/v1/embed` needs before the body is read.
    pub fn embed_ready(&self) -> Result<(PathBuf, PathBuf), DiarError> {
        if !self.enabled() {
            return Err(disabled());
        }
        let Some(helper) = self.helper_path() else {
            return Err(embed_err(
                "diarizer_not_installed",
                "the speaker helper is not installed; see diarization.helper",
            ));
        };
        let model = self
            .embed_model()
            .ok_or_else(|| self.voiceprint_missing(EMBED_PARAM))?;
        Ok((helper, model))
    }

    /// Voiceprints for `turns` over `samples` through `speaker-helper embed`; blocking.
    pub fn embed_blocking(&self, samples: &[f32], turns: &[EmbedTurn]) -> Result<Value, DiarError> {
        let (helper, model) = self.embed_ready()?;
        let dir = TempDir::create().map_err(|e| {
            embed_err(
                "embed_failed",
                format!("cannot create a temporary directory: {e}"),
            )
        })?;
        let turns_file = dir.path.join("turns.json");
        let list: Vec<Value> = turns
            .iter()
            .map(|t| json!({"slot": t.slot, "start": t.start, "end": t.end}))
            .collect();
        let mut opts = std::fs::OpenOptions::new();
        crate::sys::private_file(&mut opts)
            .write(true)
            .create_new(true);
        opts.open(&turns_file)
            .and_then(|mut f| f.write_all(Value::Array(list).to_string().as_bytes()))
            .map_err(|e| embed_err("embed_failed", format!("cannot write the turns file: {e}")))?;

        let mut child = Command::new(helper)
            .args(["embed", "--protocol", "1", "--embed-model"])
            .arg(model)
            .arg("--turns")
            .arg(&turns_file)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                embed_err(
                    "diarizer_not_installed",
                    format!("cannot start the speaker helper: {e}"),
                )
            })?;
        if let Some(err) = child.stderr.take() {
            log_stderr(err);
        }
        let mut stdin = child.stdin.take();
        let mut bytes = Vec::with_capacity(samples.len() * 4);
        for s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        let writer = std::thread::spawn(move || {
            if let Some(mut w) = stdin.take() {
                let _ = w.write_all(&bytes);
            }
        });
        let lines = spawn_line_reader(child.stdout.take().expect("piped stdout"), None);

        let deadline = Instant::now() + EMBED_TIMEOUT;
        let mut result = None;
        let mut error_code = String::new();
        let mut error_message = String::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match lines.recv_timeout(left) {
                Ok(Some(line)) => {
                    let v: Value = serde_json::from_str(&line).unwrap_or(Value::Null);
                    match v["type"].as_str() {
                        Some("result") => result = Some(v),
                        Some("error") => {
                            error_code = v["code"].as_str().unwrap_or_default().to_string();
                            error_message = v["message"].as_str().unwrap_or_default().to_string();
                        }
                        _ => {}
                    }
                }
                Ok(None) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    let _ = child.kill();
                    break;
                }
            }
        }
        let status = child.wait();
        let _ = writer.join();
        drop(dir);
        let code = status.ok().and_then(|s| s.code());
        match (code, result) {
            (Some(0), Some(v)) => Ok(json!({"voiceprints": v["voiceprints"]})),
            (Some(4), _) => Err(embed_err(
                "voiceprint_model_unavailable",
                helper_message(&error_message, "the voiceprint model could not be loaded"),
            )),
            (Some(3), _) => Err(embed_err(
                "no_capacity",
                helper_message(&error_message, "the speaker helper refused the request"),
            )),
            _ => {
                tracing::debug!(code = %error_code, "speaker helper embed failed");
                Err(embed_err(
                    "embed_failed",
                    helper_message(&error_message, "the speaker helper failed"),
                ))
            }
        }
    }
}

/// `max(floor, audio / 4)`: the wall-clock limit of one helper run.
fn file_timeout(floor: Duration, audio_secs: f64) -> Duration {
    floor.max(Duration::from_secs_f64(audio_secs / 4.0))
}

/// Everything one file pass needs, decided before it queues.
struct FilePlan {
    helper: PathBuf,
    diar_model: PathBuf,
    embed_model: Option<PathBuf>,
    embeddings: bool,
    slots_only: bool,
    device: String,
    reason: Option<&'static str>,
    reserve: u64,
    timeout: Duration,
    samples: Arc<Vec<f32>>,
    voiceprint_model: String,
}

/// What one helper run printed and how it ended.
#[derive(Default)]
struct RunOutcome {
    code: Option<i32>,
    timed_out: bool,
    result: Option<Value>,
    load_secs: Option<f64>,
    hello_device: Option<String>,
    error_code: String,
    error_message: String,
}

struct PassOutcome {
    result: Result<Value, DiarError>,
    device: String,
    reason: Option<&'static str>,
    load_secs: Option<f64>,
}

/// Why a GPU run is rerun on the CPU; `None` when it is final (success, or a model problem).
fn cpu_retry_reason(out: &RunOutcome) -> Option<&'static str> {
    match out.code {
        Some(0) if out.result.is_some() && !out.timed_out => None,
        Some(3) if !out.timed_out => Some("low_vram"),
        Some(2) if !out.timed_out && out.error_code == "device_not_found" => {
            Some("device_not_found")
        }
        Some(2 | 4) if !out.timed_out => None,
        _ => Some("vulkan_failed"),
    }
}

/// One GPU attempt when planned, then at most one CPU rerun. Blocking: it waits for each child.
fn run_file_pass(plan: &FilePlan) -> PassOutcome {
    let mut device = plan.device.clone();
    let mut reason = plan.reason;
    let mut out = run_offline(plan, &device);
    let mut load_secs = out.load_secs;
    if device != "cpu"
        && let Some(r) = cpu_retry_reason(&out)
    {
        device = "cpu".into();
        reason = Some(r);
        out = run_offline(plan, &device);
        load_secs = out.load_secs.or(load_secs);
    }
    let shown = out.hello_device.clone().unwrap_or_else(|| device.clone());
    let result = finish_file_pass(plan, out);
    PassOutcome {
        result,
        device: shown,
        reason,
        load_secs,
    }
}

fn finish_file_pass(plan: &FilePlan, out: RunOutcome) -> Result<Value, DiarError> {
    let failed = || {
        file_err(
            "diarization_failed",
            "the speaker helper failed on this file",
        )
    };
    if out.timed_out {
        return Err(file_err(
            "diarization_failed",
            "the speaker helper ran out of time on this file",
        ));
    }
    match out.code {
        Some(0) => match out.result.as_ref().and_then(|r| {
            let fallback = plan.samples.len() as f64 / SAMPLE_RATE;
            if plan.slots_only {
                build_slot_response(r, fallback)
            } else {
                build_file_response(r, fallback, plan.embeddings, &plan.voiceprint_model)
            }
        }) {
            Some(v) => Ok(v),
            None => Err(failed()),
        },
        Some(4) if out.error_code == "embed_model_unavailable" => Err(embed_err(
            "voiceprint_model_unavailable",
            helper_message(
                &out.error_message,
                "the voiceprint model could not be loaded",
            ),
        )),
        Some(4) => Err(file_err(
            "diarizer_not_installed",
            helper_message(
                &out.error_message,
                "the diarization model could not be loaded; run `hark models pull nemotron3-diar`",
            ),
        )),
        _ => {
            tracing::debug!(code = %out.error_code, "speaker helper file pass failed");
            Err(failed())
        }
    }
}

/// Runs the helper once on `device`, feeding the samples on stdin in 64 KiB blocks.
fn run_offline(plan: &FilePlan, device: &str) -> RunOutcome {
    let mut cmd = Command::new(&plan.helper);
    cmd.args(["--protocol", "1", "--preset", "offline", "--diar-model"])
        .arg(&plan.diar_model)
        .args(["--device", device])
        .args(["--reserve-mib", &plan.reserve.to_string()])
        .args([
            "--embeddings",
            if plan.embeddings { "true" } else { "false" },
        ]);
    if let (true, Some(p)) = (plan.embeddings, &plan.embed_model) {
        cmd.arg("--embed-model").arg(p);
    }
    let mut out = RunOutcome::default();
    let mut child = match cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(error = %e, "cannot start the speaker helper");
            return out;
        }
    };
    if let Some(err) = child.stderr.take() {
        log_stderr(err);
    }
    let stdin = child.stdin.take();
    let samples = plan.samples.clone();
    let writer = std::thread::spawn(move || {
        if let Some(mut w) = stdin {
            let mut block = Vec::with_capacity(BLOCK_SAMPLES * 4);
            for chunk in samples.chunks(BLOCK_SAMPLES) {
                block.clear();
                for s in chunk {
                    block.extend_from_slice(&s.to_le_bytes());
                }
                if w.write_all(&block).is_err() {
                    break;
                }
            }
        }
    });
    let lines = spawn_line_reader(child.stdout.take().expect("piped stdout"), None);
    let deadline = Instant::now() + plan.timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        match lines.recv_timeout(left) {
            Ok(Some(line)) => {
                let v = parse_line(&line);
                match v["type"].as_str() {
                    Some("hello") => {
                        out.load_secs = v["load_secs"].as_f64();
                        out.hello_device = v["device"].as_str().map(String::from);
                    }
                    Some("result") => out.result = Some(v),
                    Some("error") => {
                        out.error_code = v["code"].as_str().unwrap_or_default().to_string();
                        out.error_message = v["message"].as_str().unwrap_or_default().to_string();
                    }
                    _ => {}
                }
            }
            Ok(None) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                out.timed_out = true;
                let _ = child.kill();
                break;
            }
        }
    }
    out.code = reap(&mut child);
    let _ = writer.join();
    out
}

/// Letters in order of first appearance of each slot: the first slot seen is `A`.
pub(crate) fn slot_letter(index: usize) -> String {
    let mut n = index;
    let mut s = String::new();
    loop {
        s.insert(0, char::from(b'A' + (n % 26) as u8));
        if n < 26 {
            return s;
        }
        n = n / 26 - 1;
    }
}

/// The response of `POST /hark/v1/diarize` from the helper's `result` line; `None` when it is malformed.
fn build_file_response(
    result: &Value,
    fallback_duration: f64,
    embeddings: bool,
    model: &str,
) -> Option<Value> {
    let mut letters: Vec<(u64, String)> = Vec::new();
    let mut turns = Vec::new();
    for t in result["turns"].as_array()? {
        let slot = t["slot"].as_u64()?;
        let (start, end) = (t["start"].as_f64()?, t["end"].as_f64()?);
        let pos = match letters.iter().position(|(s, _)| *s == slot) {
            Some(p) => p,
            None => {
                letters.push((slot, slot_letter(letters.len())));
                letters.len() - 1
            }
        };
        turns.push(json!({"speaker": letters[pos].1, "start": start, "end": end}));
    }
    let duration = result["duration"].as_f64().unwrap_or(fallback_duration);
    let mut out = json!({
        "duration": duration,
        "speakers": letters.iter().map(|(_, l)| l.clone()).collect::<Vec<_>>(),
        "turns": turns,
    });
    if embeddings {
        let mut speakers = serde_json::Map::new();
        for (slot, letter) in &letters {
            let p = &result["voiceprints"][slot.to_string()];
            if p["speech_secs"]
                .as_f64()
                .is_some_and(|s| s >= MIN_PRINT_SECS)
                && p["vector"].is_array()
            {
                speakers.insert(
                    letter.clone(),
                    json!({"speech_secs": p["speech_secs"], "vector": p["vector"]}),
                );
            }
        }
        out["voiceprints"] = json!({"model": model, "dims": 192, "speakers": speakers});
    }
    Some(out)
}

/// The helper's turns with their slots, as an intermediate value for `diarize_slots`; `None` when malformed.
fn build_slot_response(result: &Value, fallback_duration: f64) -> Option<Value> {
    let mut slots: Vec<u64> = Vec::new();
    let mut turns = Vec::new();
    for t in result["turns"].as_array()? {
        let slot = t["slot"].as_u64()?;
        let (start, end) = (t["start"].as_f64()?, t["end"].as_f64()?);
        if !slots.contains(&slot) {
            slots.push(slot);
        }
        turns.push(json!({"slot": slot, "start": start, "end": end}));
    }
    Some(json!({
        "duration": result["duration"].as_f64().unwrap_or(fallback_duration),
        "speakers": slots,
        "turns": turns,
    }))
}

fn parse_slot_turns(v: &Value) -> Option<SlotTurns> {
    let ms = |x: f64| (x * 1000.0).round() as i64;
    let mut turns = Vec::new();
    for t in v["turns"].as_array()? {
        turns.push(crate::speaker_join::Turn {
            slot: u8::try_from(t["slot"].as_u64()?).ok()?,
            start_ms: ms(t["start"].as_f64()?),
            end_ms: ms(t["end"].as_f64()?),
        });
    }
    Some(SlotTurns {
        duration: v["duration"].as_f64()?,
        turns,
    })
}

/// hark's Metal name ("Metal (Apple M4)") is not a helper device description, so macOS lets the helper pick its GPU.
fn helper_auto_device(hark_device: &str) -> String {
    if cfg!(target_os = "macos") && hark_device != "cpu" {
        "auto".into()
    } else {
        hark_device.into()
    }
}

fn limit_err() -> DiarError {
    session_err(
        "session_limit",
        "a diarization session is already open; only one runs at a time",
    )
}

fn helper_message(message: &str, fallback: &str) -> String {
    if message.is_empty() {
        fallback.to_string()
    } else {
        strip_paths(message)
    }
}

fn same_id(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

/// One turn of an embed request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbedTurn {
    pub slot: u32,
    pub start: f64,
    pub end: f64,
}

/// Parses and checks the `turns` field of `POST /hark/v1/embed`.
pub fn parse_turns(text: &str) -> Result<Vec<EmbedTurn>, String> {
    let v: Value =
        serde_json::from_str(text).map_err(|e| format!("turns is not valid JSON: {e}"))?;
    let list = v.as_array().ok_or("turns must be a JSON array")?;
    if list.is_empty() || list.len() > MAX_TURNS {
        return Err(format!("turns must hold 1 to {MAX_TURNS} entries"));
    }
    list.iter()
        .map(|t| {
            let slot = t["slot"]
                .as_u64()
                .filter(|n| *n <= u64::from(u32::MAX))
                .ok_or("each turn needs a non-negative integer slot")?;
            let start = t["start"].as_f64().filter(|x| x.is_finite() && *x >= 0.0);
            let end = t["end"].as_f64().filter(|x| x.is_finite());
            match (start, end) {
                (Some(start), Some(end)) if end > start => Ok(EmbedTurn {
                    slot: slot as u32,
                    start,
                    end,
                }),
                _ => Err("each turn needs finite start >= 0 and end > start".to_string()),
            }
        })
        .collect()
}

/// PCM16 LE bytes to helper frames: u32 LE count then f32 LE samples, at most 10 s each.
fn pcm_frames(body: &[u8]) -> Vec<Vec<u8>> {
    body.chunks(MAX_FRAME_SAMPLES * 2)
        .map(|chunk| {
            let n = chunk.len() / 2;
            let mut frame = Vec::with_capacity(4 + n * 4);
            frame.extend_from_slice(&(n as u32).to_le_bytes());
            for s in chunk.chunks_exact(2) {
                let v = f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0;
                frame.extend_from_slice(&v.to_le_bytes());
            }
            frame
        })
        .collect()
}

/// Joins the step lines of one request: turns in order, voiceprints with later lines winning, the rest from the last line.
fn merge_steps(lines: &[Value]) -> Value {
    let mut out = lines.last().cloned().unwrap_or_else(|| json!({}));
    let mut turns = Vec::new();
    let mut prints = serde_json::Map::new();
    for l in lines {
        turns.extend(l["turns"].as_array().into_iter().flatten().cloned());
        if let Some(m) = l["voiceprints"].as_object() {
            for (k, v) in m {
                prints.insert(k.clone(), v.clone());
            }
        }
    }
    if let Some(o) = out.as_object_mut() {
        o.remove("type");
        o.insert("turns".into(), Value::Array(turns));
        if prints.is_empty() {
            o.remove("voiceprints");
        } else {
            o.insert("voiceprints".into(), Value::Object(prints));
        }
    }
    out
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn create() -> std::io::Result<TempDir> {
        let mut raw = [0u8; 8];
        crate::sys::fill_random(&mut raw)?;
        let name: String = raw.iter().map(|b| format!("{b:02x}")).collect();
        let path = std::env::temp_dir().join(format!("hark-embed-{name}"));
        crate::sys::private_dir_builder().create(&path)?;
        Ok(TempDir { path })
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Child stderr is diagnostics only; each line goes to the debug log.
fn log_stderr(stderr: ChildStderr) {
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            tracing::debug!(target: "speaker_helper", "{line}");
        }
    });
}

/// Forwards stdout lines; `None` marks end of file, and `dead` is set then when given.
fn spawn_line_reader(
    stdout: ChildStdout,
    dead: Option<Arc<AtomicBool>>,
) -> mpsc::Receiver<Option<String>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if tx.send(Some(line)).is_err() {
                break;
            }
        }
        if let Some(d) = dead {
            d.store(true, Ordering::SeqCst);
        }
        let _ = tx.send(None);
    });
    rx
}

fn parse_line(line: &str) -> Value {
    serde_json::from_str(line).unwrap_or(Value::Null)
}

/// Waits for the child to exit, killing it after the grace period.
fn reap(child: &mut Child) -> Option<i32> {
    let deadline = Instant::now() + EXIT_GRACE;
    loop {
        match child.try_wait() {
            Ok(Some(s)) => return s.code(),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                return child.wait().ok().and_then(|s| s.code());
            }
        }
    }
}

/// Owns one session child. Runs on its own thread for the whole session, because the helper's
/// PR_SET_PDEATHSIG fires when the spawning thread exits.
fn run_session(
    mut cmd: Command,
    open_tx: tokio::sync::oneshot::Sender<Result<Hello, OpenFailure>>,
    rx: mpsc::Receiver<Request>,
    dead: Arc<AtomicBool>,
) {
    let mut child = match cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            dead.store(true, Ordering::SeqCst);
            let _ = open_tx.send(Err(OpenFailure::NotInstalled(format!(
                "cannot start the speaker helper: {e}"
            ))));
            return;
        }
    };
    if let Some(err) = child.stderr.take() {
        log_stderr(err);
    }
    let mut stdin = child.stdin.take();
    let lines = spawn_line_reader(
        child.stdout.take().expect("piped stdout"),
        Some(dead.clone()),
    );

    let started = Instant::now();
    let hello_deadline = started + HELLO_TIMEOUT;
    let mut error_code = String::new();
    let mut error_message = String::new();
    let mut hello = None;
    loop {
        let left = hello_deadline.saturating_duration_since(Instant::now());
        match lines.recv_timeout(left) {
            Ok(Some(line)) => {
                let v = parse_line(&line);
                match v["type"].as_str() {
                    Some("hello") => {
                        hello = Some(Hello {
                            device: v["device"].as_str().unwrap_or("unknown").to_string(),
                            vram_mib: v["vram_mib"].as_u64().unwrap_or(0),
                            embeddings: v["embeddings"].as_bool(),
                        });
                        break;
                    }
                    Some("error") => {
                        error_code = v["code"].as_str().unwrap_or_default().to_string();
                        error_message = v["message"].as_str().unwrap_or_default().to_string();
                    }
                    _ => {}
                }
            }
            Ok(None) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = child.kill();
                break;
            }
        }
    }
    let Some(hello) = hello else {
        drop(stdin.take());
        let code = reap(&mut child);
        dead.store(true, Ordering::SeqCst);
        let failure = match code {
            Some(4) if error_code == "embed_model_unavailable" => {
                OpenFailure::VoiceprintUnavailable(helper_message(
                    &error_message,
                    "the voiceprint model could not be loaded",
                ))
            }
            Some(4) => OpenFailure::NotInstalled(helper_message(
                &error_message,
                "the diarization model could not be loaded",
            )),
            _ => OpenFailure::NoCapacity(helper_message(
                &error_message,
                "the speaker helper could not start a session",
            )),
        };
        let _ = open_tx.send(Err(failure));
        return;
    };
    let device = hello.device.clone();
    if open_tx.send(Ok(hello)).is_err() {
        drop(stdin.take());
        reap(&mut child);
        dead.store(true, Ordering::SeqCst);
        return;
    }

    loop {
        let req = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(r) => r,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if dead.load(Ordering::SeqCst) {
                    break;
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        if serve_request(req, &mut stdin, &lines, &mut child, &dead) {
            break;
        }
    }
    dead.store(true, Ordering::SeqCst);
    drop(stdin.take());
    reap(&mut child);
    tracing::info!(
        device = %device,
        duration_secs = started.elapsed().as_secs(),
        "diarization session closed"
    );
}

/// Answers one request; returns true when the session is over.
fn serve_request(
    req: Request,
    stdin: &mut Option<std::process::ChildStdin>,
    lines: &mpsc::Receiver<Option<String>>,
    child: &mut Child,
    dead: &AtomicBool,
) -> bool {
    let Request {
        frames,
        close,
        reply,
    } = req;
    if dead.load(Ordering::SeqCst) {
        let _ = reply.send(Err(()));
        return true;
    }
    let mut steps = Vec::new();
    for frame in &frames {
        let wrote = stdin
            .as_mut()
            .is_some_and(|w| w.write_all(frame).and_then(|()| w.flush()).is_ok());
        if !wrote {
            let _ = reply.send(Err(()));
            return true;
        }
        match next_step(lines, child) {
            Some(v) => steps.push(v),
            None => {
                let _ = reply.send(Err(()));
                return true;
            }
        }
    }
    if close {
        drop(stdin.take());
        let mut last = None;
        while let Ok(Some(line)) = lines.recv_timeout(STEP_TIMEOUT) {
            let v = parse_line(&line);
            if v["type"] == "final" {
                last = Some(v);
            }
        }
        let _ = reply.send(last.map(|v| vec![v]).ok_or(()));
        return true;
    }
    let _ = reply.send(Ok(steps));
    false
}

/// The next `step` line; `None` when the helper ended, errored or went silent.
fn next_step(lines: &mpsc::Receiver<Option<String>>, child: &mut Child) -> Option<Value> {
    let deadline = Instant::now() + STEP_TIMEOUT;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        match lines.recv_timeout(left) {
            Ok(Some(line)) => {
                let v = parse_line(&line);
                match v["type"].as_str() {
                    Some("step") => return Some(v),
                    Some("final") | Some("error") => return None,
                    _ => {}
                }
            }
            Ok(None) | Err(mpsc::RecvTimeoutError::Disconnected) => return None,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = child.kill();
                return None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_split_at_ten_seconds() {
        let body = vec![0u8; 25 * 16_000 * 2];
        let frames = pcm_frames(&body);
        let counts: Vec<u32> = frames
            .iter()
            .map(|f| u32::from_le_bytes(f[..4].try_into().unwrap()))
            .collect();
        assert_eq!(counts, [160_000, 160_000, 80_000]);
        assert_eq!(frames[2].len(), 4 + 80_000 * 4);
    }

    #[test]
    fn pcm_scales_to_unit_floats() {
        let frames = pcm_frames(&[0x00, 0x80, 0xff, 0x7f]);
        let f = |i: usize| f32::from_le_bytes(frames[0][4 + i * 4..8 + i * 4].try_into().unwrap());
        assert_eq!(f(0), -1.0);
        assert!((f(1) - 32767.0 / 32768.0).abs() < 1e-6);
    }

    #[test]
    fn merge_concatenates_turns_and_later_vectors_win() {
        let a = json!({"type":"step","received_secs":10.0,"turns":[{"slot":0,"start":0.0,"end":1.0}],
            "voiceprints":{"0":{"speech_secs":5.0,"vector":[1.0]}}});
        let b = json!({"type":"step","received_secs":20.0,"turns":[{"slot":1,"start":11.0,"end":12.0}],
            "voiceprints":{"0":{"speech_secs":6.0,"vector":[2.0]}}});
        let m = merge_steps(&[a, b]);
        assert!(m.get("type").is_none());
        assert_eq!(m["received_secs"], 20.0);
        assert_eq!(m["turns"].as_array().unwrap().len(), 2);
        assert_eq!(m["voiceprints"]["0"]["speech_secs"], 6.0);
        let none = merge_steps(&[json!({"type":"step","received_secs":1.0,"turns":[]})]);
        assert!(none.get("voiceprints").is_none());
    }

    #[test]
    fn letters_follow_first_appearance_and_small_prints_drop() {
        let r = json!({"type":"result","duration":9.0,"speakers":3,
            "turns":[{"slot":2,"start":0.0,"end":1.0},{"slot":0,"start":1.0,"end":2.0},{"slot":2,"start":2.0,"end":3.0}],
            "voiceprints":{"0":{"speech_secs":4.9,"vector":[1.0]},"1":{"speech_secs":50.0,"vector":[2.0]},"2":{"speech_secs":5.0,"vector":[3.0]}}});
        let v = build_file_response(&r, 1.0, true, "m").unwrap();
        assert_eq!(v["speakers"], json!(["A", "B"]));
        assert_eq!(v["turns"][0]["speaker"], "A");
        assert_eq!(v["turns"][1]["speaker"], "B");
        assert_eq!(v["turns"][2]["speaker"], "A");
        let sp = v["voiceprints"]["speakers"].as_object().unwrap();
        assert_eq!(sp.keys().collect::<Vec<_>>(), ["A"]);
        assert_eq!(v["voiceprints"]["model"], "m");
        let none = build_file_response(&json!({"turns":[]}), 2.5, false, "m").unwrap();
        assert_eq!(none, json!({"duration": 2.5, "speakers": [], "turns": []}));
        assert!(build_file_response(&json!({"duration": 1.0}), 1.0, false, "m").is_none());
        assert_eq!(slot_letter(25), "Z");
        assert_eq!(slot_letter(26), "AA");
    }

    #[test]
    fn timeout_is_a_quarter_of_the_audio_with_a_floor() {
        let floor = Duration::from_secs(60);
        assert_eq!(file_timeout(floor, 100.0), floor);
        assert_eq!(file_timeout(floor, 14_400.0), Duration::from_secs(3600));
    }

    #[test]
    fn cpu_retry_follows_the_exit_code() {
        let run = |code, error: &str, result: bool| RunOutcome {
            code,
            result: result.then(|| json!({})),
            error_code: error.into(),
            ..Default::default()
        };
        assert_eq!(cpu_retry_reason(&run(Some(0), "", true)), None);
        assert_eq!(
            cpu_retry_reason(&run(Some(0), "", false)),
            Some("vulkan_failed")
        );
        assert_eq!(
            cpu_retry_reason(&run(Some(3), "no_capacity", false)),
            Some("low_vram")
        );
        assert_eq!(
            cpu_retry_reason(&run(Some(2), "device_not_found", false)),
            Some("device_not_found")
        );
        assert_eq!(cpu_retry_reason(&run(Some(2), "usage", false)), None);
        assert_eq!(cpu_retry_reason(&run(Some(4), "", false)), None);
        assert_eq!(
            cpu_retry_reason(&run(Some(1), "", false)),
            Some("vulkan_failed")
        );
        assert_eq!(
            cpu_retry_reason(&run(None, "", false)),
            Some("vulkan_failed")
        );
        let t = RunOutcome {
            timed_out: true,
            ..Default::default()
        };
        assert_eq!(cpu_retry_reason(&t), Some("vulkan_failed"));
    }

    #[test]
    fn turns_are_validated() {
        assert!(parse_turns(r#"[{"slot":0,"start":1.0,"end":2.5}]"#).is_ok());
        for bad in [
            "",
            "{}",
            "[]",
            r#"[{"slot":-1,"start":1,"end":2}]"#,
            r#"[{"slot":0,"start":2,"end":1}]"#,
            r#"[{"slot":0,"start":"a","end":1}]"#,
        ] {
            assert!(parse_turns(bad).is_err(), "{bad}");
        }
    }

    #[tokio::test]
    async fn not_installed_errors_name_the_asking_param_code_and_message() {
        let dir = std::env::temp_dir().join(format!("hark-diar-missing-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let helper = dir.join("helper");
        std::fs::write(&helper, b"x").unwrap();
        let diarizer = |helper: &std::path::Path| {
            let mut cfg = Config::default();
            cfg.diarization.enabled = true;
            cfg.diarization.helper = helper.display().to_string();
            let registry = Registry::new(vec![dir.clone()], Default::default());
            Diarizer::new(Arc::new(cfg), Arc::new(registry))
        };
        let error = |param, code, message: &str| DiarError {
            param,
            code,
            message: message.into(),
        };
        let status = StatusReport::default();
        let audio = Arc::new(vec![0.0f32; 16]);

        let none = diarizer(&dir.join("absent"));
        let both = "the speaker helper or the diarization model is not installed; see diarization.helper and `hark models pull nemotron3-diar`";
        let session = error("x_diarize_session", "diarizer_not_installed", both);
        let file = error("x_diarize", "diarizer_not_installed", both);
        assert_eq!(none.open(false, &status).await.unwrap_err(), session);
        assert_eq!(none.file_ready(false).unwrap_err(), file);
        let pass = none.diarize_file(audio.clone(), false, &status).await;
        assert_eq!(pass.unwrap_err(), file);
        assert_eq!(
            none.embed_ready().unwrap_err(),
            error(
                "x_embeddings",
                "diarizer_not_installed",
                "the speaker helper is not installed; see diarization.helper"
            )
        );

        std::fs::write(dir.join("Nemotron-3-Diarization.q8_0.gguf"), b"x").unwrap();
        let bare = diarizer(&helper);
        let print = format!(
            "the voiceprint model is not installed; run `hark models pull {}`",
            bare.config.diarization.voiceprint_model
        );
        let session = error(
            "x_diarize_session",
            "voiceprint_model_not_installed",
            &print,
        );
        let embed = error("x_embeddings", "voiceprint_model_not_installed", &print);
        assert_eq!(bare.open(true, &status).await.unwrap_err(), session);
        assert_eq!(bare.file_ready(true).unwrap_err(), embed);
        let pass = bare.diarize_file(audio, true, &status).await;
        assert_eq!(pass.unwrap_err(), embed);
        assert_eq!(bare.embed_ready().unwrap_err(), embed);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
