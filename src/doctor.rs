//! `hark doctor`: one line per check (ok, warn or FAIL); the exit code is non-zero on any FAIL.

use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::config::{Config, Device, default_config_path, expand_tilde};
use crate::engine::{DevicePick, GpuInfo, enumerate_gpus, pick_device};
use crate::models::{CATALOG, CatalogEntry, Family, Registry};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Ok(String),
    Warn(String),
    Fail(String),
}

impl Verdict {
    fn label(&self) -> &'static str {
        match self {
            Verdict::Ok(_) => "ok  ",
            Verdict::Warn(_) => "warn",
            Verdict::Fail(_) => "FAIL",
        }
    }

    fn message(&self) -> &str {
        match self {
            Verdict::Ok(m) | Verdict::Warn(m) | Verdict::Fail(m) => m,
        }
    }
}

pub const LIBEGL_FIX: &str = "export LD_PRELOAD=<system libEGL.so.1> before starting hark (/usr/lib64/libEGL.so.1 on Fedora, /usr/lib/x86_64-linux-gnu/libEGL.so.1 on Debian and Ubuntu; systemd: Environment=LD_PRELOAD=... in a drop-in)";

fn describe_gpus(gpus: &[GpuInfo]) -> String {
    gpus.iter()
        .map(|g| {
            format!(
                "gpu:{} {} ({})",
                g.index,
                g.name,
                if g.discrete { "discrete" } else { "integrated" }
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Verdict on the device `engine.device` would pick, given the visible Vulkan devices and whether
/// `nvidia-smi` reports an NVIDIA card.
pub fn device_verdict(want: Device, gpus: &[GpuInfo], nvidia_card: bool) -> Verdict {
    let listing = if gpus.is_empty() {
        "no Vulkan devices".to_string()
    } else {
        describe_gpus(gpus)
    };
    let pick = pick_device(want, gpus);
    let any_discrete = gpus.iter().any(|g| g.discrete);
    match pick {
        DevicePick::Cpu if want == Device::Cpu => {
            Verdict::Ok(format!("engine.device = cpu; Vulkan: {listing}"))
        }
        DevicePick::Cpu => {
            if nvidia_card {
                Verdict::Warn(format!(
                    "no Vulkan device visible but nvidia-smi reports an NVIDIA card, hark would run on CPU; fix: {LIBEGL_FIX}"
                ))
            } else {
                Verdict::Warn(format!("{listing}; hark would run on CPU"))
            }
        }
        DevicePick::Gpu { index, name } => {
            let picked_discrete = gpus.iter().find(|g| g.index == index).map(|g| g.discrete);
            match picked_discrete {
                Some(false) if any_discrete => Verdict::Fail(format!(
                    "engine.device would pick the integrated GPU gpu:{index} {name} while a discrete GPU exists; set engine.device to its gpu:N. Vulkan: {listing}"
                )),
                Some(false) if nvidia_card => Verdict::Warn(format!(
                    "only the integrated GPU {name} is visible but nvidia-smi reports an NVIDIA card; fix: {LIBEGL_FIX}. Vulkan: {listing}"
                )),
                Some(false) => Verdict::Ok(format!(
                    "picks gpu:{index} {name} (integrated, the only GPU). Vulkan: {listing}"
                )),
                Some(true) => Verdict::Ok(format!(
                    "picks gpu:{index} {name} (discrete). Vulkan: {listing}"
                )),
                None => Verdict::Fail(format!(
                    "engine.device = gpu:{index} but no such Vulkan device. Vulkan: {listing}"
                )),
            }
        }
    }
}

/// What answers on the configured listen address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PortState {
    Free,
    Hark { status: String, version: String },
    Other(String),
}

pub fn port_verdict(addr: &str, state: &PortState) -> Verdict {
    match state {
        PortState::Free => Verdict::Ok(format!("{addr} is free")),
        PortState::Hark { status, version } if status == "ok" => {
            Verdict::Ok(format!("{addr} is answered by hark {version} (status ok)"))
        }
        PortState::Hark { status, version } => Verdict::Warn(format!(
            "{addr} is answered by hark {version} (status {status})"
        )),
        PortState::Other(why) => Verdict::Fail(format!(
            "{addr} is in use and /health is not hark's: {why}; change server.listen or stop the other program"
        )),
    }
}

pub fn permission_verdict(problem: Option<String>, path: &Path) -> Verdict {
    match problem {
        None => Verdict::Ok(format!("{} is a private regular file", path.display())),
        Some(p) => Verdict::Fail(p),
    }
}

/// `systemctl --user show` properties of the unit.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UnitState {
    pub load_state: String,
    pub unit_file_state: String,
    pub active_state: String,
    pub sub_state: String,
    pub private_tmp: bool,
}

pub fn parse_unit_show(out: &str) -> UnitState {
    let mut u = UnitState::default();
    for line in out.lines() {
        if let Some((k, v)) = line.split_once('=') {
            match k {
                "LoadState" => u.load_state = v.into(),
                "UnitFileState" => u.unit_file_state = v.into(),
                "ActiveState" => u.active_state = v.into(),
                "SubState" => u.sub_state = v.into(),
                "PrivateTmp" => u.private_tmp = v == "yes",
                _ => {}
            }
        }
    }
    u
}

pub fn unit_verdict(u: &UnitState) -> Verdict {
    if u.load_state != "loaded" {
        return Verdict::Warn("hark.service is not installed (run scripts/install.sh)".into());
    }
    let enabled = u.unit_file_state == "enabled";
    let active = u.active_state == "active";
    match (enabled, active) {
        (true, true) => Verdict::Ok(format!(
            "hark.service is enabled and active ({})",
            u.sub_state
        )),
        (false, true) => Verdict::Fail(format!(
            "hark.service is active but not enabled ({}); run systemctl --user enable hark",
            u.unit_file_state
        )),
        _ => Verdict::Fail(format!(
            "hark.service is {} ({}), unit file {}; see journalctl --user -u hark",
            u.active_state, u.sub_state, u.unit_file_state
        )),
    }
}

pub fn hash_verdict(what: &str, file: &Path, expected: &str, actual: &str) -> Verdict {
    if actual == expected {
        Verdict::Ok(format!("{what} {} sha256 matches the pin", file.display()))
    } else {
        Verdict::Fail(format!(
            "{what} {}: sha256 {actual} does not match the pinned {expected}; re-download it with hark models pull",
            file.display()
        ))
    }
}

fn run(cmd: impl AsRef<Path>, args: &[&str]) -> Result<String, String> {
    let cmd = cmd.as_ref();
    let out = Command::new(cmd)
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("cannot run {}: {e}", cmd.display()))?;
    if !out.status.success() {
        return Err(format!("{} exited with {}", cmd.display(), out.status));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[cfg(target_os = "macos")]
const UNIT_LABEL: &str = "launchd agent";
#[cfg(target_os = "macos")]
const FFMPEG_HINT: &str = "brew install ffmpeg";
#[cfg(windows)]
const UNIT_LABEL: &str = "scheduled task";
#[cfg(windows)]
const FFMPEG_HINT: &str = "winget install Gyan.FFmpeg";
#[cfg(not(any(target_os = "macos", windows)))]
const UNIT_LABEL: &str = "systemd unit";
#[cfg(not(any(target_os = "macos", windows)))]
const FFMPEG_HINT: &str =
    "use your package manager, for example apt install ffmpeg or dnf install ffmpeg";

fn check_ffmpeg() -> Verdict {
    ffmpeg_verdict(&crate::audio::ffmpeg_program())
}

/// Runs `program -version`; the line names its path, unless it is the bare name the system resolves.
fn ffmpeg_verdict(program: &Path) -> Verdict {
    match run(program, &["-hide_banner", "-version"]) {
        Ok(out) => {
            let version = out.lines().next().unwrap_or("ffmpeg");
            Verdict::Ok(if program == Path::new("ffmpeg") {
                version.to_string()
            } else {
                format!("{} ({version})", program.display())
            })
        }
        Err(e) => Verdict::Fail(format!("{e}; install ffmpeg ({FFMPEG_HINT})")),
    }
}

/// True when `nvidia-smi -L` lists an NVIDIA GPU; always false off Linux.
#[cfg(not(target_os = "linux"))]
pub fn nvidia_card_present() -> bool {
    false
}

/// True when `nvidia-smi -L` lists an NVIDIA GPU.
#[cfg(target_os = "linux")]
pub fn nvidia_card_present() -> bool {
    run("nvidia-smi", &["-L"])
        .map(|o| o.lines().any(|l| l.starts_with("GPU ")))
        .unwrap_or(false)
}

fn check_device(cfg: &Config) -> Verdict {
    if !cfg!(any(feature = "vulkan", feature = "metal")) && cfg.engine.device != Device::Cpu {
        return Verdict::Warn(
            "this binary was built without the vulkan or metal feature; it runs on CPU".into(),
        );
    }
    device_verdict(cfg.engine.device, &enumerate_gpus(), nvidia_card_present())
}

/// Warns when a path root sits under /tmp or /var/tmp while the service has PrivateTmp: the service sees
/// its own empty /tmp, so jobs for files there would be refused or fail.
pub fn path_roots_verdict(roots: &[String], unit: &UnitState) -> Verdict {
    let under_tmp: Vec<&String> = roots
        .iter()
        .filter(|r| {
            let p = expand_tilde(r);
            let p = std::fs::canonicalize(&p).unwrap_or(p);
            p.starts_with("/tmp") || p.starts_with("/var/tmp")
        })
        .collect();
    if under_tmp.is_empty() || unit.load_state != "loaded" || !unit.private_tmp {
        return Verdict::Ok(format!("{} path root(s)", roots.len()));
    }
    Verdict::Warn(format!(
        "jobs.path_roots entry {} is under /tmp or /var/tmp, but hark.service runs with PrivateTmp=yes and cannot see those files; use a root outside /tmp (for example under your home)",
        under_tmp[0]
    ))
}

#[cfg(not(target_os = "linux"))]
fn unit_state() -> Option<UnitState> {
    None
}

#[cfg(target_os = "linux")]
fn unit_state() -> Option<UnitState> {
    let out = run(
        "systemctl",
        &[
            "--user",
            "show",
            "hark.service",
            "--property=LoadState,UnitFileState,ActiveState,SubState,PrivateTmp",
        ],
    )
    .ok()?;
    Some(parse_unit_show(&out))
}

#[cfg(target_os = "macos")]
fn check_unit() -> Verdict {
    // SAFETY: getuid has no preconditions and cannot fail.
    let uid = unsafe { libc::getuid() };
    let target = format!("gui/{uid}/com.matpb.hark");
    match run("launchctl", &["print", &target]) {
        Ok(_) => Verdict::Ok(format!("launchd agent {target} is loaded")),
        Err(e) => Verdict::Warn(format!(
            "launchd agent com.matpb.hark is not loaded ({e}); run scripts/install-macos.sh"
        )),
    }
}

#[cfg(windows)]
fn check_unit() -> Verdict {
    match run("schtasks", &["/Query", "/TN", "hark"]) {
        Ok(_) => Verdict::Ok("Scheduled Task hark is registered".into()),
        Err(e) => Verdict::Warn(format!(
            "Scheduled Task hark is not registered ({e}); run scripts/install-windows.ps1"
        )),
    }
}

#[cfg(target_os = "linux")]
fn check_unit() -> Verdict {
    match run(
        "systemctl",
        &[
            "--user",
            "show",
            "hark.service",
            "--property=LoadState,UnitFileState,ActiveState,SubState,PrivateTmp",
        ],
    ) {
        Ok(out) => unit_verdict(&parse_unit_show(&out)),
        Err(e) => Verdict::Warn(format!("cannot query the systemd user manager: {e}")),
    }
}

/// How doctor talks to a hark on `addr`: a short timeout, and loopback for a wildcard bind.
fn dial(addr: std::net::SocketAddr) -> (ureq::Agent, std::net::SocketAddr) {
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(3))
        .build();
    let dial = if addr.ip().is_unspecified() {
        let ip: std::net::IpAddr = if addr.is_ipv4() {
            std::net::Ipv4Addr::LOCALHOST.into()
        } else {
            std::net::Ipv6Addr::LOCALHOST.into()
        };
        std::net::SocketAddr::new(ip, addr.port())
    } else {
        addr
    };
    (agent, dial)
}

fn probe_port(addr: std::net::SocketAddr) -> PortState {
    if std::net::TcpListener::bind(addr).is_ok() {
        return PortState::Free;
    }
    let (agent, dial) = dial(addr);
    match agent.get(&format!("http://{dial}/health")).call() {
        Ok(r) => match r.into_string() {
            Ok(body) => match serde_json::from_str::<serde_json::Value>(&body) {
                Ok(v) if v.get("version").is_some() && v.get("status").is_some() => {
                    PortState::Hark {
                        status: v["status"].as_str().unwrap_or("?").to_string(),
                        version: v["version"].as_str().unwrap_or("?").to_string(),
                    }
                }
                _ => PortState::Other("the /health body is not hark's".into()),
            },
            Err(e) => PortState::Other(format!("unreadable /health body: {e}")),
        },
        Err(e) => PortState::Other(format!("/health failed: {e}")),
    }
}

/// `GET /hark/v1/status` of the hark on `addr`, with the key of `server.api_key_file` when set.
fn read_status(addr: std::net::SocketAddr, key_file: &str) -> Result<serde_json::Value, String> {
    let (agent, dial) = dial(addr);
    let mut request = agent.get(&format!("http://{dial}/hark/v1/status"));
    if !key_file.is_empty() {
        let key = std::fs::read_to_string(expand_tilde(key_file))
            .map_err(|e| format!("cannot read server.api_key_file: {e}"))?;
        request = request.set("Authorization", &format!("Bearer {}", key.trim()));
    }
    let body = request
        .call()
        .map_err(|e| e.to_string())?
        .into_string()
        .map_err(|e| e.to_string())?;
    serde_json::from_str(&body).map_err(|e| e.to_string())
}

/// The row for a running hark's default model; `None` for an older hark, which reports none.
pub fn default_model_state_verdict(status: &serde_json::Value) -> Option<Verdict> {
    let model = &status["default_model_state"];
    let state = model["state"].as_str()?;
    let fine = matches!(state, "ready" | "loading");
    let mut text = state.to_string();
    if !fine && let Some(message) = model["message"].as_str() {
        text = format!("{state}: {message}");
    }
    let last = &status["cohere"]["last_failure"];
    if let Some(message) = last["message"].as_str() {
        let time = last["time"].as_str().unwrap_or("?");
        text.push_str(&format!("; last Cohere failure: {message} ({time})"));
    }
    Some(if fine {
        Verdict::Ok(text)
    } else {
        Verdict::Warn(text)
    })
}

/// The "default model state" row of the hark that answers on `addr`.
fn check_default_model_state(addr: std::net::SocketAddr, key_file: &str) -> Option<Verdict> {
    match read_status(addr, key_file) {
        Ok(status) => default_model_state_verdict(&status),
        Err(e) => Some(Verdict::Warn(format!(
            "cannot read the status of the running hark: {e}"
        ))),
    }
}

fn sha256_file(path: &Path, label: &str) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let total = f.metadata()?.len();
    let show = total > 64 << 20 && std::io::stderr().is_terminal();
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        done += n as u64;
        if show {
            eprint!("\r  hashing {label}: {}%", done * 100 / total.max(1));
        }
    }
    if show {
        eprint!("\r{:width$}\r", "", width = 40 + label.len());
        let _ = std::io::stderr().flush();
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn check_model_file(what: &str, entry: &CatalogEntry, path: &Path) -> Verdict {
    match sha256_file(path, entry.file) {
        Ok(actual) => hash_verdict(what, path, entry.sha256, &actual),
        Err(e) => Verdict::Fail(format!("{what} {}: cannot read: {e}", path.display())),
    }
}

/// A Cohere default model needs the helper program; the model file has its own check.
pub fn asr_helper_verdict(path: &Path) -> Verdict {
    if path.is_file() {
        Verdict::Ok(format!("{} is present", path.display()))
    } else {
        Verdict::Fail(format!(
            "asr helper not found at {}; install it there or set HARK_ASR_HELPER",
            path.display()
        ))
    }
}

fn check_models(cfg: &Config, registry: &Registry, all: bool) -> Vec<(String, Verdict)> {
    let mut out = Vec::new();
    if registry
        .resolve(&cfg.engine.default_model)
        .is_ok_and(|e| e.family == Family::Cohere)
    {
        out.push((
            "asr helper".into(),
            asr_helper_verdict(&crate::asr_helper::helper_path()),
        ));
    }
    match registry.resolve(&cfg.engine.default_model) {
        Err(e) => out.push((
            "default model".into(),
            Verdict::Fail(format!("engine.default_model: {e}")),
        )),
        Ok(entry) => match registry.locate(entry) {
            None => out.push((
                "default model".into(),
                Verdict::Fail(format!(
                    "{} ({}) is not installed; run hark models pull {}",
                    entry.id, entry.file, entry.id
                )),
            )),
            Some(p) => out.push((
                "default model".into(),
                check_model_file(entry.id, entry, &p),
            )),
        },
    }
    if cfg.vad.enabled {
        let name = cfg.vad.model.as_str();
        let pin = CATALOG.iter().find(|e| e.file == name);
        match (registry.locate_file(name), pin) {
            (None, _) => out.push((
                "vad model".into(),
                Verdict::Warn(format!(
                    "{name} is not installed, silence trimming is off; run hark models pull <vad model id>"
                )),
            )),
            (Some(p), Some(entry)) => {
                out.push(("vad model".into(), check_model_file("vad", entry, &p)))
            }
            (Some(p), None) => out.push((
                "vad model".into(),
                Verdict::Warn(format!("{} has no catalog pin to check", p.display())),
            )),
        }
    }
    if all {
        for entry in CATALOG {
            let Some(p) = registry.locate(entry) else {
                continue;
            };
            if cfg.vad.enabled && entry.file == cfg.vad.model {
                continue;
            }
            if registry.resolve(&cfg.engine.default_model).ok() == Some(entry) {
                continue;
            }
            out.push((
                format!("model {}", entry.id),
                check_model_file(entry.id, entry, &p),
            ));
        }
    }
    out
}

/// How one `<helper> --protocol 1` probe ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HelperProbe {
    Exited {
        code: Option<i32>,
        /// `code` of the JSON error object on the first stdout line, when there is one.
        error_code: Option<String>,
        stderr_first_line: String,
    },
    TimedOut,
    CannotStart(String),
}

/// The helper given no model must exit 2 with a JSON usage error; anything else means it cannot run here.
pub fn helper_verdict(path: &Path, probe: &HelperProbe) -> Verdict {
    match probe {
        HelperProbe::Exited {
            code: Some(2),
            error_code: Some(_),
            ..
        } => Verdict::Ok(format!("{} starts", path.display())),
        HelperProbe::Exited {
            code,
            stderr_first_line,
            ..
        } => {
            let status = code.map_or("no exit code (signal)".to_string(), |c| format!("exit {c}"));
            Verdict::Fail(format!(
                "{} did not start cleanly: {status}; stderr: {stderr_first_line}",
                path.display()
            ))
        }
        HelperProbe::TimedOut => Verdict::Fail(format!(
            "{} did not answer within 10 s and was killed",
            path.display()
        )),
        HelperProbe::CannotStart(e) => {
            Verdict::Fail(format!("{} cannot be run: {e}", path.display()))
        }
    }
}

fn first_line_cut(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    text.lines()
        .next()
        .unwrap_or("")
        .chars()
        .take(200)
        .collect()
}

fn error_code_of(stdout: &[u8]) -> Option<String> {
    let line = String::from_utf8_lossy(stdout);
    let v: serde_json::Value = serde_json::from_str(line.lines().next()?).ok()?;
    (v.get("type")?.as_str()? == "error").then(|| v["code"].as_str().unwrap_or("").to_string())
}

/// Runs `<helper> --protocol 1` with no model (it exits 2 with a usage error), killing it after `limit`.
pub fn probe_helper(path: &Path, limit: Duration) -> HelperProbe {
    let mut child = match Command::new(path)
        .args(["--protocol", "1"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return HelperProbe::CannotStart(e.to_string()),
    };
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if start.elapsed() >= limit => {
                let _ = child.kill();
                let _ = child.wait();
                return HelperProbe::TimedOut;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => return HelperProbe::CannotStart(e.to_string()),
        }
    };
    let mut out = Vec::new();
    let mut err = Vec::new();
    if let Some(mut s) = child.stdout.take() {
        let _ = s.by_ref().take(1 << 16).read_to_end(&mut out);
    }
    if let Some(mut s) = child.stderr.take() {
        let _ = s.by_ref().take(1 << 16).read_to_end(&mut err);
    }
    HelperProbe::Exited {
        code: status.code(),
        error_code: error_code_of(&out),
        stderr_first_line: first_line_cut(&err),
    }
}

pub fn helper_missing_verdict(path: &Path) -> Verdict {
    Verdict::Fail(format!(
        "speaker helper not found at {}; install hark from a release archive, or set [diarization] helper",
        path.display()
    ))
}

pub fn diar_model_verdict(id: &str, installed: bool) -> Verdict {
    if installed {
        Verdict::Ok(format!("{id} is installed"))
    } else {
        Verdict::Fail(format!("{id} is not installed; run: hark models pull {id}"))
    }
}

pub fn voiceprint_model_verdict(id: &str, installed: bool) -> Verdict {
    if installed {
        Verdict::Ok(format!("{id} is installed"))
    } else {
        Verdict::Warn(format!(
            "{id} is not installed, voiceprints are unavailable; run: hark models pull {id}"
        ))
    }
}

fn check_diarization(cfg: &Config, registry: &Registry) -> Vec<(String, Verdict)> {
    let d = &cfg.diarization;
    if !d.enabled {
        return vec![(
            "diarization".into(),
            Verdict::Ok(
                "off; to turn it on set enabled = true under [diarization] (see docs/diarization.md)"
                    .into(),
            ),
        )];
    }
    let helper = expand_tilde(&d.helper);
    let helper_v = if helper.is_file() {
        helper_verdict(&helper, &probe_helper(&helper, Duration::from_secs(10)))
    } else {
        helper_missing_verdict(&helper)
    };
    let installed = |id: &str| {
        registry
            .lookup_catalog(id)
            .ok()
            .and_then(|e| registry.locate(e))
            .is_some()
    };
    vec![
        ("diarization helper".into(), helper_v),
        (
            "diarization model".into(),
            diar_model_verdict(&d.model, installed(&d.model)),
        ),
        (
            "voiceprint model".into(),
            voiceprint_model_verdict(&d.voiceprint_model, installed(&d.voiceprint_model)),
        ),
    ]
}

fn report(name: &str, v: &Verdict, failed: &mut bool) {
    if matches!(v, Verdict::Fail(_)) {
        *failed = true;
    }
    println!("{}  {name}: {}", v.label(), v.message());
}

/// Runs every check and prints the report; returns the process exit code.
pub fn run_doctor(config: Option<PathBuf>, all: bool) -> i32 {
    let path = config.unwrap_or_else(default_config_path);
    let mut failed = false;
    report("ffmpeg", &check_ffmpeg(), &mut failed);

    let cfg = match Config::load(&path) {
        Ok(c) => {
            let msg = if path.exists() {
                format!("{} parses and validates", path.display())
            } else {
                format!("{} not present, using defaults", path.display())
            };
            report("config", &Verdict::Ok(msg), &mut failed);
            c
        }
        Err(e) => {
            report("config", &Verdict::Fail(e.to_string()), &mut failed);
            Config::default()
        }
    };

    report("vulkan", &check_device(&cfg), &mut failed);

    let registry = Registry::from_config(&cfg);
    for (name, v) in check_models(&cfg, &registry, all) {
        report(&name, &v, &mut failed);
    }

    for (name, v) in check_diarization(&cfg, &registry) {
        report(&name, &v, &mut failed);
    }

    if !cfg.server.api_key_file.is_empty() {
        let p = expand_tilde(&cfg.server.api_key_file);
        let v = match crate::auth::load_key(&cfg.server.api_key_file) {
            Ok(_) => permission_verdict(None, &p),
            Err(e) => permission_verdict(Some(e), &p),
        };
        report("api_key_file", &v, &mut failed);
    }

    match cfg.listen_addr() {
        Ok(addr) => {
            let port = probe_port(addr);
            report("port", &port_verdict(&addr.to_string(), &port), &mut failed);
            if matches!(port, PortState::Hark { .. })
                && let Some(v) = check_default_model_state(addr, &cfg.server.api_key_file)
            {
                report("default model state", &v, &mut failed);
            }
        }
        Err(e) => report("port", &Verdict::Fail(e.to_string()), &mut failed),
    }

    report(UNIT_LABEL, &check_unit(), &mut failed);
    if let Some(unit) = unit_state() {
        report(
            "jobs.path_roots",
            &path_roots_verdict(&cfg.jobs.path_roots, &unit),
            &mut failed,
        );
    }
    if failed { 1 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn a_cohere_default_needs_the_helper_and_the_model_file() {
        let missing = Path::new("/nonexistent/asr-helper");
        assert!(matches!(
            asr_helper_verdict(missing),
            Verdict::Fail(m) if m == "asr helper not found at /nonexistent/asr-helper; \
                install it there or set HARK_ASR_HELPER"
        ));
        let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        assert!(matches!(asr_helper_verdict(&here), Verdict::Ok(_)));

        let registry = Registry::new(Vec::new(), Default::default());
        let mut cfg = Config::default();
        cfg.engine.default_model = "cohere-transcribe-2".into();
        let rows = check_models(&cfg, &registry, false);
        assert!(rows.iter().any(|(name, _)| name == "asr helper"));
        assert!(rows.iter().any(|(_, v)| matches!(
            v,
            Verdict::Fail(m) if m.contains("cohere-transcribe-2")
        )));
        cfg.engine.default_model = "large-v3-turbo".into();
        let rows = check_models(&cfg, &registry, false);
        assert!(!rows.iter().any(|(name, _)| name == "asr helper"));
    }

    fn gpu(index: i32, name: &str, discrete: bool) -> GpuInfo {
        GpuInfo {
            index,
            name: name.into(),
            discrete,
        }
    }

    #[test]
    fn auto_with_both_picks_discrete_and_is_ok() {
        let g = [gpu(0, "Intel", false), gpu(1, "NVIDIA", true)];
        assert!(matches!(
            device_verdict(Device::Auto, &g, true),
            Verdict::Ok(m) if m.contains("gpu:1") && m.contains("discrete")
        ));
    }

    #[test]
    fn explicit_igpu_with_a_discrete_present_fails() {
        let g = [gpu(0, "Intel", false), gpu(1, "NVIDIA", true)];
        assert!(matches!(
            device_verdict(Device::Gpu(0), &g, true),
            Verdict::Fail(m) if m.contains("integrated")
        ));
    }

    #[test]
    fn only_igpu_with_nvidia_smi_card_warns_with_the_libegl_fix() {
        let g = [gpu(0, "Intel", false)];
        assert!(matches!(
            device_verdict(Device::Auto, &g, true),
            Verdict::Warn(m) if m.contains("libEGL")
        ));
        assert!(matches!(
            device_verdict(Device::Auto, &g, false),
            Verdict::Ok(_)
        ));
    }

    #[test]
    fn no_devices_and_cpu_and_bad_index() {
        assert!(matches!(
            device_verdict(Device::Auto, &[], true),
            Verdict::Warn(m) if m.contains("libEGL")
        ));
        assert!(matches!(
            device_verdict(Device::Auto, &[], false),
            Verdict::Warn(_)
        ));
        assert!(matches!(
            device_verdict(Device::Cpu, &[], false),
            Verdict::Ok(_)
        ));
        assert!(matches!(
            device_verdict(Device::Gpu(3), &[gpu(0, "A", true)], false),
            Verdict::Fail(_)
        ));
    }

    #[test]
    fn port_verdicts() {
        let a = "127.0.0.1:8797";
        assert!(matches!(port_verdict(a, &PortState::Free), Verdict::Ok(_)));
        let ok = PortState::Hark {
            status: "ok".into(),
            version: "0.1.0".into(),
        };
        assert!(matches!(port_verdict(a, &ok), Verdict::Ok(m) if m.contains("0.1.0")));
        let deg = PortState::Hark {
            status: "degraded".into(),
            version: "0.1.0".into(),
        };
        assert!(matches!(port_verdict(a, &deg), Verdict::Warn(_)));
        assert!(matches!(
            port_verdict(a, &PortState::Other("nginx".into())),
            Verdict::Fail(m) if m.contains("nginx")
        ));
    }

    #[test]
    fn port_probe_sees_free_and_foreign_listeners() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        assert!(matches!(probe_port(addr), PortState::Other(_)));
        drop(l);
        assert_eq!(probe_port(addr), PortState::Free);
    }

    #[cfg(unix)]
    #[test]
    fn permission_verdicts_wrap_the_key_file_rules() {
        let p = Path::new("/k");
        assert!(matches!(permission_verdict(None, p), Verdict::Ok(_)));
        let problem = crate::auth::key_file_problem(p, true, 1, 1, 0o644);
        assert!(matches!(
            permission_verdict(problem, p),
            Verdict::Fail(m) if m.contains("0644")
        ));
    }

    #[test]
    fn unit_verdicts() {
        let show =
            "LoadState=loaded\nUnitFileState=enabled\nActiveState=active\nSubState=running\n";
        let u = parse_unit_show(show);
        assert_eq!(u.sub_state, "running");
        assert!(matches!(unit_verdict(&u), Verdict::Ok(_)));
        let missing =
            parse_unit_show("LoadState=not-found\nUnitFileState=\nActiveState=inactive\n");
        assert!(matches!(unit_verdict(&missing), Verdict::Warn(_)));
        let off = UnitState {
            load_state: "loaded".into(),
            unit_file_state: "disabled".into(),
            active_state: "inactive".into(),
            sub_state: "dead".into(),
            private_tmp: false,
        };
        assert!(matches!(unit_verdict(&off), Verdict::Fail(_)));
        let not_enabled = UnitState {
            unit_file_state: "disabled".into(),
            active_state: "active".into(),
            ..off.clone()
        };
        assert!(matches!(unit_verdict(&not_enabled), Verdict::Fail(m) if m.contains("enable")));
        let failed = UnitState {
            unit_file_state: "enabled".into(),
            active_state: "failed".into(),
            sub_state: "failed".into(),
            ..off
        };
        assert!(matches!(unit_verdict(&failed), Verdict::Fail(_)));
    }

    #[test]
    fn hash_verdicts_and_file_hashing() {
        let p = std::env::temp_dir().join(format!("hark-doctor-{}.bin", std::process::id()));
        std::fs::write(&p, b"abc").unwrap();
        let digest = sha256_file(&p, "t").unwrap();
        assert_eq!(
            digest,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!(matches!(
            hash_verdict("m", &p, &digest, &digest),
            Verdict::Ok(_)
        ));
        assert!(matches!(
            hash_verdict("m", &p, &"0".repeat(64), &digest),
            Verdict::Fail(_)
        ));
        std::fs::remove_file(p).ok();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn path_roots_under_tmp_warn_only_when_the_unit_has_private_tmp() {
        let unit = |private_tmp: bool, load: &str| UnitState {
            load_state: load.into(),
            private_tmp,
            ..UnitState::default()
        };
        let roots = |r: &[&str]| r.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let v = path_roots_verdict(&roots(&["~", "/tmp/media"]), &unit(true, "loaded"));
        assert!(
            matches!(&v, Verdict::Warn(m) if m.contains("/tmp/media") && m.contains("PrivateTmp")),
            "{v:?}"
        );
        let v = path_roots_verdict(&roots(&["/var/tmp"]), &unit(true, "loaded"));
        assert!(matches!(v, Verdict::Warn(_)));
        let v = path_roots_verdict(&roots(&["/tmp/media"]), &unit(false, "loaded"));
        assert!(matches!(v, Verdict::Ok(_)), "no PrivateTmp, no problem");
        let v = path_roots_verdict(&roots(&["/tmp/media"]), &unit(true, "not-found"));
        assert!(matches!(v, Verdict::Ok(_)), "no unit installed");
        let v = path_roots_verdict(&roots(&["~", "/srv/audio", "/tmpx"]), &unit(true, "loaded"));
        assert!(matches!(v, Verdict::Ok(_)));
        let parsed = parse_unit_show("LoadState=loaded\nPrivateTmp=yes\n");
        assert!(parsed.private_tmp);
        assert!(!parse_unit_show("PrivateTmp=no\n").private_tmp);
    }

    #[test]
    fn unit_show_ignores_unknown_lines() {
        let u = parse_unit_show("Foo=bar\nnoequals\nLoadState=loaded\n");
        assert_eq!(u.load_state, "loaded");
    }

    #[test]
    fn helper_verdicts() {
        let p = Path::new("/h");
        let usage = HelperProbe::Exited {
            code: Some(2),
            error_code: Some("usage".into()),
            stderr_first_line: String::new(),
        };
        assert!(matches!(helper_verdict(p, &usage), Verdict::Ok(m) if m.contains("starts")));
        let loader = HelperProbe::Exited {
            code: Some(127),
            error_code: None,
            stderr_first_line: "libfoo.so: cannot open".into(),
        };
        assert!(matches!(
            helper_verdict(p, &loader),
            Verdict::Fail(m) if m.contains("exit 127") && m.contains("libfoo")
        ));
        let no_json = HelperProbe::Exited {
            code: Some(2),
            error_code: None,
            stderr_first_line: String::new(),
        };
        assert!(matches!(helper_verdict(p, &no_json), Verdict::Fail(_)));
        let signal = HelperProbe::Exited {
            code: None,
            error_code: None,
            stderr_first_line: String::new(),
        };
        assert!(matches!(helper_verdict(p, &signal), Verdict::Fail(m) if m.contains("signal")));
        assert!(matches!(
            helper_verdict(p, &HelperProbe::TimedOut),
            Verdict::Fail(m) if m.contains("10 s")
        ));
        assert!(matches!(
            helper_missing_verdict(p),
            Verdict::Fail(m) if m.contains("/h") && m.contains("release archive")
        ));
    }

    #[test]
    fn model_verdicts_fail_for_diarizer_and_warn_for_voiceprints() {
        assert!(matches!(
            diar_model_verdict("nemotron3-diar", true),
            Verdict::Ok(_)
        ));
        assert!(matches!(
            diar_model_verdict("nemotron3-diar", false),
            Verdict::Fail(m) if m.contains("hark models pull nemotron3-diar")
        ));
        assert!(matches!(
            voiceprint_model_verdict("t", true),
            Verdict::Ok(_)
        ));
        assert!(matches!(
            voiceprint_model_verdict("t", false),
            Verdict::Warn(m) if m.contains("hark models pull t")
        ));
    }

    #[test]
    fn disabled_diarization_is_one_ok_line() {
        let cfg = Config::default();
        let registry = Registry::from_config(&cfg);
        let lines = check_diarization(&cfg, &registry);
        assert_eq!(lines.len(), 1);
        assert!(matches!(&lines[0].1, Verdict::Ok(m) if m.contains("docs/diarization.md")));
    }

    #[test]
    fn error_code_reads_the_first_json_line_only() {
        assert_eq!(
            error_code_of(b"{\"type\":\"error\",\"code\":\"usage\"}\nmore"),
            Some("usage".into())
        );
        assert_eq!(error_code_of(b"{\"type\":\"ready\"}"), None);
        assert_eq!(error_code_of(b"not json"), None);
        assert_eq!(first_line_cut("x".repeat(300).as_bytes()).len(), 200);
    }

    #[cfg(unix)]
    #[test]
    fn the_ffmpeg_line_shows_the_path_of_the_program() {
        crate::require::ffmpeg();
        let dir = std::env::temp_dir().join(format!("hark-ffmpeg-line-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // A link, not a written script: executing a file just written can hit "text file busy".
        let link = dir.join("ffmpeg");
        std::os::unix::fs::symlink(crate::audio::ffmpeg_program(), &link).unwrap();
        let out = run(&link, &["-hide_banner", "-version"]).unwrap();
        let version = out.lines().next().unwrap();
        assert!(version.starts_with("ffmpeg version "), "{version}");
        assert_eq!(
            ffmpeg_verdict(&link),
            Verdict::Ok(format!("{} ({version})", link.display()))
        );
        let gone = dir.join("gone/ffmpeg");
        assert_eq!(
            ffmpeg_verdict(&gone),
            Verdict::Fail(format!(
                "cannot run {}: No such file or directory (os error 2); install ffmpeg ({FFMPEG_HINT})",
                gone.display()
            ))
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn doctor_checks_the_ffmpeg_the_decoder_starts() {
        crate::require::ffmpeg();
        let program = crate::audio::ffmpeg_program();
        assert!(program.is_absolute(), "{}", program.display());
        let row = check_ffmpeg();
        let start = format!("{} (ffmpeg version ", program.display());
        assert!(
            matches!(&row, Verdict::Ok(m) if m.starts_with(&start)),
            "{row:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn probe_runs_a_script_and_kills_a_hanging_one() {
        let dir = std::env::temp_dir().join(format!("hark-probe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Links to a committed script: a script written here could still be open for writing in a
        // process another test just forked, and running it would fail with "Text file busy".
        let fixture = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/fake-probe-helper.sh"
        );
        let link = |name: &str| {
            let p = dir.join(name);
            std::os::unix::fs::symlink(fixture, &p).unwrap();
            p
        };
        let limit = Duration::from_secs(30);
        let good = link("good");
        let probe = probe_helper(&good, limit);
        assert!(
            matches!(&probe, HelperProbe::Exited { code: Some(2), error_code: Some(c), .. } if c == "usage")
        );
        assert!(matches!(helper_verdict(&good, &probe), Verdict::Ok(_)));
        assert!(matches!(
            probe_helper(&link("bad"), limit),
            HelperProbe::Exited { code: Some(127), stderr_first_line, .. } if stderr_first_line == "loader broke"
        ));
        assert_eq!(
            probe_helper(&link("hang"), Duration::from_millis(300)),
            HelperProbe::TimedOut
        );
        assert!(matches!(
            probe_helper(&dir.join("nope"), Duration::from_secs(1)),
            HelperProbe::CannotStart(_)
        ));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_default_model_state_row_warns_unless_ready_or_loading() {
        use serde_json::json;
        let row = |state: &str, message: Option<&str>, last: serde_json::Value| {
            default_model_state_verdict(&json!({
                "default_model_state": {"state": state, "message": message},
                "cohere": {"last_failure": last},
            }))
        };
        for state in ["ready", "loading"] {
            assert_eq!(
                row(state, None, json!(null)),
                Some(Verdict::Ok(state.into()))
            );
        }
        assert_eq!(
            row("not_loaded", None, json!(null)),
            Some(Verdict::Warn("not_loaded".into()))
        );
        for state in ["waiting_for_gpu_memory", "failed"] {
            assert_eq!(
                row(state, Some("why"), json!(null)),
                Some(Verdict::Warn(format!("{state}: why")))
            );
        }
        let last = json!({"reason": "model_crashed", "message": "it crashed", "time": "T"});
        assert_eq!(
            row("ready", None, last.clone()),
            Some(Verdict::Ok(
                "ready; last Cohere failure: it crashed (T)".into()
            ))
        );
        assert_eq!(
            row("failed", Some("why"), last),
            Some(Verdict::Warn(
                "failed: why; last Cohere failure: it crashed (T)".into()
            ))
        );
        // An older hark has no such key.
        let old = json!({"version": "0.1.0", "fell_back_from": null});
        assert_eq!(default_model_state_verdict(&old), None);
    }

    #[test]
    fn the_status_of_a_running_hark_is_read_with_the_api_key() {
        use std::io::{Read, Write};
        let dir = std::env::temp_dir().join(format!("hark-doctor-{}-status", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let key = dir.join("key");
        std::fs::write(&key, "s3cret\n").unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let answers = [
                ("200 OK", r#"{"default_model_state":{"state":"ready"}}"#),
                ("200 OK", r#"{"version":"0.1.0"}"#),
                ("401 Unauthorized", "{}"),
            ];
            answers.map(|(code, body)| {
                let mut stream = listener.accept().unwrap().0;
                let mut request = Vec::new();
                let mut buf = [0; 1024];
                while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                    let n = stream.read(&mut buf).unwrap();
                    assert!(n > 0, "closed early");
                    request.extend_from_slice(&buf[..n]);
                }
                let length = body.len();
                write!(
                    stream,
                    "HTTP/1.1 {code}\r\ncontent-length: {length}\r\nconnection: close\r\n\r\n{body}"
                )
                .unwrap();
                String::from_utf8(request).unwrap()
            })
        });
        let wildcard = std::net::SocketAddr::new([0, 0, 0, 0].into(), addr.port());
        let file = key.display().to_string();
        assert_eq!(
            check_default_model_state(wildcard, &file),
            Some(Verdict::Ok("ready".into()))
        );
        assert_eq!(check_default_model_state(addr, ""), None);
        match check_default_model_state(addr, "") {
            Some(Verdict::Warn(text)) => {
                assert!(text.starts_with("cannot read the status of the running hark: "));
                assert!(text.contains("401"), "{text}");
            }
            other => panic!("{other:?}"),
        }
        let requests = server.join().unwrap();
        assert!(requests[0].starts_with("GET /hark/v1/status HTTP/1.1\r\n"));
        assert!(requests[0].contains("\r\nAuthorization: Bearer s3cret\r\n"));
        assert!(!requests[1].contains("Authorization"));
        let _ = std::fs::remove_dir_all(dir);
    }
}
