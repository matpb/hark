use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::Deserialize;

use crate::pipeline::PromptStyle;

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("cannot read config {0}: {1}")]
    Read(PathBuf, std::io::Error),
    #[error("invalid config {0}: {1}")]
    Parse(PathBuf, toml::de::Error),
    #[error("{0}")]
    Invalid(String),
}

#[derive(Debug, Clone, PartialEq, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub server: ServerConfig,
    pub engine: EngineConfig,
    pub models: ModelsConfig,
    pub aliases: BTreeMap<String, String>,
    pub vad: VadConfig,
    pub jobs: JobsConfig,
    pub diarization: DiarizationConfig,
    pub vocabulary: BTreeMap<String, VocabularyProfile>,
    /// Whole words replaced after decoding, ignoring case: heard = written.
    pub corrections: BTreeMap<String, String>,
}

const MAX_CORRECTIONS: usize = 200;
const MAX_CORRECTION_CHARS: usize = 64;

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    pub listen: String,
    pub allow_non_loopback: bool,
    /// Non-loopback bind with no `api_key_file` is refused unless this is set.
    pub allow_unauthenticated_remote: bool,
    /// Extra `Host` header values accepted besides the loopback names, for non-loopback setups.
    pub allowed_hosts: Vec<String>,
    pub api_key_file: String,
    pub max_upload_mb: u64,
    /// Upload bodies read at once, interactive and job routes together; more get 429.
    pub max_concurrent_uploads: usize,
    pub sync_max_audio_secs: u64,
    pub max_interactive_waiting: usize,
    pub ffmpeg_timeout_secs: u64,
    /// Debug-level logging of transcript text; off unless asked for.
    pub log_text: bool,
    /// Append logs to this file instead of stderr; empty keeps stderr.
    pub log_file: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:8797".into(),
            allow_non_loopback: false,
            allow_unauthenticated_remote: false,
            allowed_hosts: Vec::new(),
            api_key_file: String::new(),
            max_upload_mb: 500,
            max_concurrent_uploads: 4,
            sync_max_audio_secs: 1800,
            max_interactive_waiting: 16,
            ffmpeg_timeout_secs: 300,
            log_text: false,
            log_file: String::new(),
        }
    }
}

/// `auto`, `cpu` or `gpu:N`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(try_from = "String")]
pub enum Device {
    Auto,
    Cpu,
    Gpu(u32),
}

impl FromStr for Device {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Device::Auto),
            "cpu" => Ok(Device::Cpu),
            _ => s
                .strip_prefix("gpu:")
                .and_then(|n| n.parse::<u32>().ok())
                .map(Device::Gpu)
                .ok_or_else(|| format!("invalid engine.device {s:?}, expected auto, cpu or gpu:N")),
        }
    }
}

impl TryFrom<String> for Device {
    type Error = String;
    fn try_from(s: String) -> Result<Self, String> {
        s.parse()
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfig {
    pub device: Device,
    pub default_model: String,
    pub preload: bool,
    pub states: usize,
    pub max_loaded_models: usize,
    pub idle_unload_secs: u64,
    /// Keeps the default model resident; other models run beside it and idle out on their own.
    pub pin_default_model: bool,
    pub cpu_threads: i32,
    /// After a GPU fallback, how often an idle daemon tries to go back to the GPU; 0 = never.
    pub gpu_retry_secs: u64,
    /// Decoded chunks after which the GPU device is recreated to free driver bookkeeping; 0 = never.
    pub recycle_after_chunks: u64,
    /// How vocabulary terms are written into the initial prompt: `sentence` or `list`.
    pub vocabulary_prompt: PromptStyle,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            device: Device::Auto,
            default_model: "large-v3-turbo".into(),
            preload: true,
            states: 2,
            max_loaded_models: 1,
            idle_unload_secs: 900,
            pin_default_model: false,
            cpu_threads: 8,
            gpu_retry_secs: 600,
            recycle_after_chunks: 500,
            vocabulary_prompt: PromptStyle::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelsConfig {
    pub dir: String,
    pub extra_dirs: Vec<String>,
    pub word_timestamps: BTreeMap<String, String>,
}

impl Default for ModelsConfig {
    fn default() -> Self {
        Self {
            dir: default_models_dir(),
            extra_dirs: vec![format!("{}/models", wspr_dir())],
            word_timestamps: BTreeMap::from([("large-v3-turbo".to_string(), "dtw".to_string())]),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VadConfig {
    pub enabled: bool,
    pub model: String,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            model: "ggml-silero-v5.1.2.bin".into(),
        }
    }
}

/// Optional speaker diarization through the external `speaker-helper` program; off by default (about 1 GB of VRAM).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DiarizationConfig {
    pub enabled: bool,
    pub helper: String,
    /// Catalog id of the diarization model.
    pub model: String,
    /// Catalog id of the voiceprint model.
    pub voiceprint_model: String,
    /// `auto` (hark's own GPU by description), `cpu`, or an exact device description.
    pub device: String,
    /// Seconds without audio after which the helper closes a session.
    pub lease_secs: u64,
    /// File passes (`POST /hark/v1/diarize`) running at once; more wait in a FIFO.
    pub max_concurrent: usize,
    /// Longest file `POST /hark/v1/diarize` accepts, in seconds of decoded audio.
    pub max_audio_secs: u64,
}

/// Where the installers put the speaker helper: `%LOCALAPPDATA%\hark\speaker-helper` on Windows, `~/.local/lib/speaker-helper` elsewhere.
#[cfg(windows)]
pub fn default_helper() -> String {
    match dirs::data_local_dir() {
        Some(d) => d
            .join("hark")
            .join("speaker-helper")
            .join("speaker-helper.exe")
            .to_string_lossy()
            .into_owned(),
        None => "~/.local/lib/speaker-helper/speaker-helper.exe".into(),
    }
}

/// Where the installers put the speaker helper: `%LOCALAPPDATA%\hark\speaker-helper` on Windows, `~/.local/lib/speaker-helper` elsewhere.
#[cfg(not(windows))]
pub fn default_helper() -> String {
    "~/.local/lib/speaker-helper/speaker-helper".into()
}

impl Default for DiarizationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            helper: default_helper(),
            model: "nemotron3-diar".into(),
            voiceprint_model: "titanet-large-192".into(),
            device: "auto".into(),
            lease_secs: 30,
            max_concurrent: 1,
            max_audio_secs: 14_400,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct JobsConfig {
    pub dir: String,
    pub path_roots: Vec<String>,
    pub keep_results_days: u64,
    pub ffmpeg_timeout_secs: u64,
    /// A job upload is refused (507) when it would leave less than this much free on the jobs filesystem.
    pub min_free_mb: u64,
    /// Queued jobs beyond this are refused with 429.
    pub max_queued: usize,
}

impl Default for JobsConfig {
    fn default() -> Self {
        Self {
            dir: default_jobs_dir(),
            path_roots: vec!["~".into()],
            keep_results_days: 7,
            ffmpeg_timeout_secs: 3600,
            min_free_mb: 2048,
            max_queued: 100,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VocabularyProfile {
    pub terms: Vec<String>,
    pub files: Vec<String>,
    pub wspr_config: String,
}

/// Profile names are `[a-z0-9_-]{1,64}`.
pub fn valid_profile_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// A directory under a `dirs` base as a string, or `fallback` when the OS gives no base.
#[cfg(not(target_os = "linux"))]
fn under(base: Option<PathBuf>, rest: &str, fallback: &str) -> String {
    base.map(|b| b.join(rest).to_string_lossy().into_owned())
        .unwrap_or_else(|| fallback.to_string())
}

/// Default `models.dir`: `~/.local/share/hark/models` on Linux, `dirs::data_dir()/hark/models` elsewhere.
pub fn default_models_dir() -> String {
    #[cfg(target_os = "linux")]
    {
        "~/.local/share/hark/models".into()
    }
    #[cfg(not(target_os = "linux"))]
    {
        under(dirs::data_dir(), "hark/models", "~/hark/models")
    }
}

/// Default `jobs.dir`: `~/.local/state/hark/jobs` on Linux, `dirs::data_local_dir()/hark/jobs` elsewhere.
pub fn default_jobs_dir() -> String {
    #[cfg(target_os = "linux")]
    {
        "~/.local/state/hark/jobs".into()
    }
    #[cfg(not(target_os = "linux"))]
    {
        under(dirs::data_local_dir(), "hark/jobs", "~/hark/jobs")
    }
}

/// Wspr's own folder (its `paths.rs` rule): `~/.config/Wspr` on Linux, `dirs::data_dir()/Wspr` elsewhere.
pub fn wspr_dir() -> String {
    #[cfg(target_os = "linux")]
    {
        "~/.config/Wspr".into()
    }
    #[cfg(not(target_os = "linux"))]
    {
        under(dirs::data_dir(), "Wspr", "~/Wspr")
    }
}

pub fn default_config_path() -> PathBuf {
    #[cfg(target_os = "linux")]
    {
        expand_tilde("~/.config/hark/config.toml")
    }
    #[cfg(not(target_os = "linux"))]
    {
        dirs::config_dir()
            .map(|d| d.join("hark").join("config.toml"))
            .unwrap_or_else(|| expand_tilde("~/hark/config.toml"))
    }
}

/// Expands a leading `~` or `~/` to the home directory; other input is returned as is.
pub fn expand_tilde(p: &str) -> PathBuf {
    let home = dirs::home_dir;
    if p == "~" {
        return home().unwrap_or_else(|| PathBuf::from(p));
    }
    match (p.strip_prefix("~/"), home()) {
        (Some(rest), Some(h)) => h.join(rest),
        _ => PathBuf::from(p),
    }
}

/// Canonical form of a path that may not exist yet: the deepest existing ancestor is resolved
/// through symlinks and the missing tail is appended as written.
fn canonical_lenient(path: &Path) -> PathBuf {
    let mut tail = Vec::new();
    let mut cur = path.to_path_buf();
    loop {
        if let Ok(c) = std::fs::canonicalize(&cur) {
            return tail.iter().rev().fold(c, |acc, part| acc.join(part));
        }
        match (cur.file_name().map(|n| n.to_os_string()), cur.parent()) {
            (Some(name), Some(parent)) => {
                tail.push(name);
                cur = parent.to_path_buf();
            }
            _ => return path.to_path_buf(),
        }
    }
}

/// The first `extra_dirs` entry that `models_dir` equals or sits inside, compared canonically.
fn models_dir_inside_extra(models_dir: &str, extra_dirs: &[String]) -> Option<String> {
    let own = canonical_lenient(&expand_tilde(models_dir));
    extra_dirs
        .iter()
        .find(|e| own.starts_with(canonical_lenient(&expand_tilde(e))))
        .cloned()
}

impl Config {
    /// A missing file yields the defaults; a present file must parse and validate.
    pub fn load(path: &Path) -> Result<Config, ConfigError> {
        let cfg = match std::fs::read_to_string(path) {
            Ok(text) => Self::from_toml(&text).map_err(|e| match e {
                ConfigError::Parse(_, err) => ConfigError::Parse(path.to_path_buf(), err),
                other => other,
            })?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let cfg = Config::default();
                cfg.validate()?;
                cfg
            }
            Err(e) => return Err(ConfigError::Read(path.to_path_buf(), e)),
        };
        Ok(cfg)
    }

    pub fn from_toml(text: &str) -> Result<Config, ConfigError> {
        let cfg: Config =
            toml::from_str(text).map_err(|e| ConfigError::Parse(PathBuf::new(), e))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let addr = self.listen_addr()?;
        if !addr.ip().is_loopback() && !self.server.allow_non_loopback {
            return Err(ConfigError::Invalid(format!(
                "server.listen {addr} is not a loopback address; set server.allow_non_loopback = true to expose hark"
            )));
        }
        if self.server.allow_non_loopback
            && !addr.ip().is_loopback()
            && self.server.api_key_file.is_empty()
            && !self.server.allow_unauthenticated_remote
        {
            return Err(ConfigError::Invalid(
                "server.allow_non_loopback needs server.api_key_file; set server.allow_unauthenticated_remote = true to expose hark without a key".into(),
            ));
        }
        if self.server.max_concurrent_uploads == 0 {
            return Err(ConfigError::Invalid(
                "server.max_concurrent_uploads must be at least 1".into(),
            ));
        }
        if self.jobs.max_queued == 0 {
            return Err(ConfigError::Invalid(
                "jobs.max_queued must be at least 1".into(),
            ));
        }
        if let Some(extra) = models_dir_inside_extra(&self.models.dir, &self.models.extra_dirs) {
            return Err(ConfigError::Invalid(format!(
                "models.dir {} is the same as, or inside, models.extra_dirs entry {extra}; extra_dirs are read-only, so hark would delete from them",
                self.models.dir
            )));
        }
        if self.server.max_upload_mb == 0 {
            return Err(ConfigError::Invalid(
                "server.max_upload_mb must be at least 1".into(),
            ));
        }
        if self.server.max_interactive_waiting == 0 {
            return Err(ConfigError::Invalid(
                "server.max_interactive_waiting must be at least 1".into(),
            ));
        }
        if self.server.ffmpeg_timeout_secs == 0 {
            return Err(ConfigError::Invalid(
                "server.ffmpeg_timeout_secs must be at least 1".into(),
            ));
        }
        if self.jobs.ffmpeg_timeout_secs == 0 {
            return Err(ConfigError::Invalid(
                "jobs.ffmpeg_timeout_secs must be at least 1".into(),
            ));
        }
        if self.jobs.keep_results_days == 0 {
            return Err(ConfigError::Invalid(
                "jobs.keep_results_days must be at least 1".into(),
            ));
        }
        for (id, mode) in &self.models.word_timestamps {
            // Only whisper models have alignment heads; Cohere's words come from its helper.
            let cohere = crate::models::catalog_entry(id)
                .is_some_and(|e| e.family == crate::models::Family::Cohere);
            match (mode.as_str(), crate::engine::dtw_preset(id)) {
                ("heuristic", _) | ("dtw", Some(_)) => {}
                ("dtw", None) if cohere => {}
                ("dtw", None) => {
                    return Err(ConfigError::Invalid(format!(
                        "models.word_timestamps.{id}: no DTW alignment-head preset for this model"
                    )));
                }
                _ => {
                    return Err(ConfigError::Invalid(format!(
                        "models.word_timestamps.{id} must be \"dtw\" or \"heuristic\""
                    )));
                }
            }
        }
        for name in self.vocabulary.keys() {
            if !valid_profile_name(name) || name == "none" {
                return Err(ConfigError::Invalid(format!(
                    "vocabulary profile name {name:?} must match [a-z0-9_-]{{1,64}} and not be \"none\""
                )));
            }
        }
        self.validate_corrections()?;
        if self.engine.recycle_after_chunks > 1_000_000_000 {
            return Err(ConfigError::Invalid(
                "engine.recycle_after_chunks must be 0 or at most 1000000000".into(),
            ));
        }
        if !(1..=8).contains(&self.engine.max_loaded_models) {
            return Err(ConfigError::Invalid(
                "engine.max_loaded_models must be between 1 and 8".into(),
            ));
        }
        if self.server.max_upload_mb > 16 * 1024 {
            return Err(ConfigError::Invalid(
                "server.max_upload_mb must be at most 16384".into(),
            ));
        }
        if !(1..=8).contains(&self.engine.states) {
            return Err(ConfigError::Invalid(
                "engine.states must be between 1 and 8".into(),
            ));
        }
        if self.engine.cpu_threads < 1 {
            return Err(ConfigError::Invalid(
                "engine.cpu_threads must be at least 1".into(),
            ));
        }
        Ok(())
    }

    fn validate_corrections(&self) -> Result<(), ConfigError> {
        let invalid = |m: String| Err(ConfigError::Invalid(format!("[corrections] {m}")));
        let n = self.corrections.len();
        if n > MAX_CORRECTIONS {
            return invalid(format!("has {n} entries; at most {MAX_CORRECTIONS}"));
        }
        let mut seen: BTreeMap<String, &str> = BTreeMap::new();
        for (from, to) in &self.corrections {
            for s in [from, to] {
                if s.trim().is_empty() {
                    return invalid(format!("{s:?} must not be empty"));
                }
                if s.contains(char::is_whitespace) {
                    return invalid(format!("{s:?} must be a single word"));
                }
                if s.contains(char::is_control) {
                    return invalid(format!("{s:?} must not contain control characters"));
                }
                if s.chars().count() > MAX_CORRECTION_CHARS {
                    return invalid(format!(
                        "{s:?} must be at most {MAX_CORRECTION_CHARS} characters"
                    ));
                }
            }
            let folded = from.chars().flat_map(char::to_lowercase).collect();
            if let Some(other) = seen.insert(folded, from) {
                return invalid(format!("{other:?} and {from:?} differ only in case"));
            }
        }
        Ok(())
    }

    /// `[corrections]` as the `(from, to)` pairs the decode options carry.
    pub fn correction_rules(&self) -> Vec<(String, String)> {
        self.corrections
            .iter()
            .map(|(from, to)| (from.clone(), to.clone()))
            .collect()
    }

    /// Address clients dial: `server.listen`, with a wildcard bind (0.0.0.0, [::]) replaced by loopback.
    pub fn client_addr(&self) -> String {
        match self.listen_addr() {
            Ok(a) if a.ip().is_unspecified() => loopback_for_wildcard(a).to_string(),
            _ => self.server.listen.clone(),
        }
    }

    pub fn listen_addr(&self) -> Result<SocketAddr, ConfigError> {
        self.server.listen.parse().map_err(|e| {
            ConfigError::Invalid(format!(
                "server.listen {:?} is not a socket address: {e}",
                self.server.listen
            ))
        })
    }
}

/// `addr` as something to connect to: a wildcard bind (0.0.0.0, [::]) becomes loopback.
pub(crate) fn loopback_for_wildcard(addr: SocketAddr) -> SocketAddr {
    if !addr.ip().is_unspecified() {
        return addr;
    }
    let ip: std::net::IpAddr = if addr.is_ipv4() {
        std::net::Ipv4Addr::LOCALHOST.into()
    } else {
        std::net::Ipv6Addr::LOCALHOST.into()
    };
    SocketAddr::new(ip, addr.port())
}

#[cfg(test)]
mod tests;
