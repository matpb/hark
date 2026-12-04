//! Speaker diarization through the external `speaker-helper` program (protocol 1): live sessions and voiceprints.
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

pub const SLOTS_MAX: u32 = 8;
/// Most samples the helper accepts in one frame (10 s at 16 kHz).
pub const MAX_FRAME_SAMPLES: usize = 160_000;
const CONTROL_FRAME: u32 = 0xFFFF_FFFF;
const HELLO_TIMEOUT: Duration = Duration::from_secs(120);
const STEP_TIMEOUT: Duration = Duration::from_secs(120);
const EXIT_GRACE: Duration = Duration::from_secs(10);
const EMBED_TIMEOUT: Duration = Duration::from_secs(600);
const MAX_TURNS: usize = 20_000;

const SESSION_PARAM: &str = "x_diarize_session";
const EMBED_PARAM: &str = "x_embeddings";

/// A 400 on a diarization route: `param` and `code` follow the contract of spec 16.4.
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

fn off_message() -> &'static str {
    "speaker diarization is off; set `enabled = true` under [diarization] in the config or start with `hark serve --diarization`"
}

/// The 400 every diarization route answers while `[diarization] enabled` is false.
pub fn disabled() -> DiarError {
    session_err("diarization_disabled", off_message())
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

pub struct Diarizer {
    config: Arc<Config>,
    registry: Arc<Registry>,
    state: Mutex<State>,
    last_vram_mib: AtomicU64,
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
            config,
            registry,
            state: Mutex::new(State::Empty),
            last_vram_mib: AtomicU64::new(0),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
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
                    "slots": s.slots.lock().unwrap_or_else(|p| p.into_inner()).len(),
                    "vram_mib": s.vram_mib,
                }),
                _ => Value::Null,
            }
        };
        json!({
            "enabled": self.enabled(),
            "installed": self.installed(),
            "voiceprint_model_installed": self.voiceprint_model_installed(),
            "session": session,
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
        let (Some(helper), Some(diar_model)) = (self.helper_path(), self.diar_model()) else {
            return Err(session_err(
                "diarizer_not_installed",
                "the speaker helper or the diarization model is not installed; see diarization.helper and `hark models pull nemotron3-diar`",
            ));
        };
        let embed_model = self.embed_model();
        if x_embeddings && embed_model.is_none() {
            return Err(session_err(
                "voiceprint_model_not_installed",
                format!(
                    "the voiceprint model is not installed; run `hark models pull {}`",
                    cfg.voiceprint_model
                ),
            ));
        }
        if status.degraded {
            return Err(session_err(
                "no_capacity",
                "hark is running on the CPU after a GPU failure; live diarization needs the GPU",
            ));
        }
        let reserve = self.reserve_mib(status);
        let device = if cfg.device == "auto" {
            status.device.name.clone()
        } else {
            cfg.device.clone()
        };
        let device = if device == "cpu" {
            "cpu".into()
        } else {
            device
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
        let mut slots = s.slots.lock().unwrap_or_else(|p| p.into_inner());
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
        let Some(model) = self.embed_model() else {
            return Err(embed_err(
                "voiceprint_model_not_installed",
                format!(
                    "the voiceprint model is not installed; run `hark models pull {}`",
                    self.config.diarization.voiceprint_model
                ),
            ));
        };
        Ok((helper, model))
    }

    /// Voiceprints for `turns` over `samples` through `speaker-helper embed`; blocking.
    pub fn embed_blocking(&self, samples: &[f32], turns: &[Turn]) -> Result<Value, DiarError> {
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
        message.to_string()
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
pub struct Turn {
    pub slot: u32,
    pub start: f64,
    pub end: f64,
}

/// Parses and checks the `turns` field of `POST /hark/v1/embed`.
pub fn parse_turns(text: &str) -> Result<Vec<Turn>, String> {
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
                (Some(start), Some(end)) if end > start => Ok(Turn {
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
}
