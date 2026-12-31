//! Vocabulary profiles: terms from config, term files and Wspr's config, held behind an
//! atomically swapped snapshot and reloaded on SIGHUP or when a referenced file changes.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime};

use crate::config::{Config, VocabularyProfile, expand_tilde, valid_profile_name};

pub const DEFAULT_PROFILE: &str = "default";
pub const NO_PROFILE: &str = "none";
/// Wspr's `config.json`, inside Wspr's own folder.
pub fn default_wspr_config() -> String {
    format!("{}/config.json", crate::config::wspr_dir())
}
const WSPR_POINTER: &str = "/transcription/custom_vocabulary";
const MAX_FILE_BYTES: u64 = 1 << 20;
pub const POLL_INTERVAL: Duration = Duration::from_secs(2);

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum VocabularyError {
    #[error("`{0}` is not a valid vocabulary profile name (expected [a-z0-9_-]{{1,64}} or none)")]
    InvalidName(String),
    #[error("vocabulary profile `{0}` does not exist")]
    Unknown(String),
}

pub const MAX_KEYWORDS: usize = 100;
pub const MAX_KEYWORD_CHARS: usize = 50;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KeywordError {
    #[error("a request may carry at most {MAX_KEYWORDS} keywords")]
    TooMany,
    #[error("keywords[{0}] is empty")]
    Empty(usize),
    #[error("keywords[{0}] must not contain '<', '>', line breaks or other control characters")]
    Forbidden(usize),
    #[error("keywords[{0}] is longer than {MAX_KEYWORD_CHARS} characters")]
    TooLong(usize),
}

/// Trimmed request keywords in order, later duplicates ignoring case dropped (first spelling kept).
pub fn request_keywords(raw: &[String]) -> Result<Vec<String>, KeywordError> {
    if raw.len() > MAX_KEYWORDS {
        return Err(KeywordError::TooMany);
    }
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(raw.len());
    for (i, item) in raw.iter().enumerate() {
        let term = item.trim();
        if term.is_empty() {
            return Err(KeywordError::Empty(i));
        }
        if term
            .chars()
            .any(|c| matches!(c, '<' | '>' | '\u{2028}' | '\u{2029}') || c.is_control())
        {
            return Err(KeywordError::Forbidden(i));
        }
        if term.chars().count() > MAX_KEYWORD_CHARS {
            return Err(KeywordError::TooLong(i));
        }
        if seen.insert(term.to_lowercase()) {
            out.push(term.to_string());
        }
    }
    Ok(out)
}

type Stamp = Option<(SystemTime, u64)>;

fn stamp(path: &Path) -> Stamp {
    std::fs::metadata(path)
        .ok()
        .map(|m| (m.modified().unwrap_or(SystemTime::UNIX_EPOCH), m.len()))
}

/// One immutable generation of every profile's merged terms, plus the files it was built from.
#[derive(Debug, Default)]
pub struct Snapshot {
    profiles: BTreeMap<String, Vec<String>>,
    watched: Vec<(PathBuf, Stamp)>,
}

impl Snapshot {
    pub fn terms(&self, name: &str) -> Option<&[String]> {
        self.profiles.get(name).map(Vec::as_slice)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.profiles.keys().map(String::as_str)
    }
}

/// Lines of a term file: one term per line, `#` comment lines and blank lines skipped.
pub fn parse_term_file(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_string)
        .collect()
}

fn read_term_file(path: &Path) -> Vec<String> {
    match std::fs::metadata(path) {
        Ok(m) if m.len() > MAX_FILE_BYTES => {
            tracing::warn!(file = %path.display(), "vocabulary file is over 1 MiB; ignored");
            return Vec::new();
        }
        Ok(_) => {}
        Err(e) => {
            tracing::warn!(file = %path.display(), error = %e, "vocabulary file unreadable; ignored");
            return Vec::new();
        }
    }
    match std::fs::read_to_string(path) {
        Ok(text) => parse_term_file(&text),
        Err(e) => {
            tracing::warn!(file = %path.display(), error = %e, "vocabulary file unreadable; ignored");
            Vec::new()
        }
    }
}

/// Terms from Wspr's `/transcription/custom_vocabulary`. A missing file is normal (debug log);
/// malformed JSON or a missing pointer yields no terms and a warning; non-string entries are skipped.
pub fn read_wspr_terms(path: &Path) -> Vec<String> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            tracing::debug!(file = %path.display(), "no Wspr config; skipping its vocabulary");
            return Vec::new();
        }
        Err(e) => {
            tracing::warn!(file = %path.display(), error = %e, "Wspr config unreadable; ignored");
            return Vec::new();
        }
    };
    let json: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(file = %path.display(), error = %e, "Wspr config is not valid JSON; ignored");
            return Vec::new();
        }
    };
    let Some(list) = json.pointer(WSPR_POINTER).and_then(|v| v.as_array()) else {
        tracing::warn!(file = %path.display(), pointer = WSPR_POINTER, "Wspr config has no vocabulary list; ignored");
        return Vec::new();
    };
    let terms: Vec<String> = list
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    if terms.len() != list.len() {
        tracing::warn!(file = %path.display(), pointer = WSPR_POINTER, skipped = list.len() - terms.len(), "Wspr vocabulary has non-string entries; skipped");
    }
    terms
}

/// Config terms, then each file in order, then the Wspr list; trimmed, deduplicated, first wins.
fn merge_terms(groups: impl IntoIterator<Item = Vec<String>>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for t in groups.into_iter().flatten() {
        let t = t.trim();
        if !t.is_empty() && !t.contains('\0') && seen.insert(t.to_string()) {
            out.push(t.to_string());
        }
    }
    out
}

fn build_snapshot(tables: &BTreeMap<String, VocabularyProfile>) -> Snapshot {
    let mut tables = tables.clone();
    tables
        .entry(DEFAULT_PROFILE.to_string())
        .or_insert_with(|| VocabularyProfile {
            terms: Vec::new(),
            files: Vec::new(),
            wspr_config: default_wspr_config(),
        });
    let mut snap = Snapshot::default();
    let mut watched: Vec<PathBuf> = Vec::new();
    for (name, p) in &tables {
        let mut groups = vec![p.terms.clone()];
        for f in &p.files {
            let path = expand_tilde(f);
            groups.push(read_term_file(&path));
            watched.push(path);
        }
        if !p.wspr_config.is_empty() {
            let path = expand_tilde(&p.wspr_config);
            groups.push(read_wspr_terms(&path));
            watched.push(path);
        }
        let terms = merge_terms(groups);
        tracing::info!(profile = %name, terms = terms.len(), "vocabulary profile loaded");
        snap.profiles.insert(name.clone(), terms);
    }
    watched.sort();
    watched.dedup();
    snap.watched = watched
        .into_iter()
        .map(|p| {
            let s = stamp(&p);
            (p, s)
        })
        .collect();
    snap
}

pub struct VocabularyStore {
    tables: RwLock<BTreeMap<String, VocabularyProfile>>,
    current: RwLock<Arc<Snapshot>>,
}

impl VocabularyStore {
    pub fn new(tables: &BTreeMap<String, VocabularyProfile>) -> VocabularyStore {
        VocabularyStore {
            tables: RwLock::new(tables.clone()),
            current: RwLock::new(Arc::new(build_snapshot(tables))),
        }
    }

    /// The current generation; a held snapshot never changes under the caller.
    pub fn snapshot(&self) -> Arc<Snapshot> {
        self.current
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    fn swap(&self, snap: Snapshot) {
        *self.current.write().unwrap_or_else(|p| p.into_inner()) = Arc::new(snap);
    }

    /// `None` is `default`, `none` is no vocabulary, anything else must be a known profile.
    pub fn resolve(&self, name: Option<&str>) -> Result<Vec<String>, VocabularyError> {
        let name = name.map(str::trim).filter(|n| !n.is_empty());
        let name = name.unwrap_or(DEFAULT_PROFILE);
        if name == NO_PROFILE {
            return Ok(Vec::new());
        }
        if !valid_profile_name(name) {
            return Err(VocabularyError::InvalidName(name.to_string()));
        }
        self.snapshot()
            .terms(name)
            .map(<[String]>::to_vec)
            .ok_or_else(|| VocabularyError::Unknown(name.to_string()))
    }

    pub fn replace_tables(&self, tables: &BTreeMap<String, VocabularyProfile>) {
        *self.tables.write().unwrap_or_else(|p| p.into_inner()) = tables.clone();
        self.swap(build_snapshot(tables));
    }

    /// Rebuilds when any referenced file changed in mtime or size; true when it did.
    pub fn refresh_files(&self) -> bool {
        let snap = self.snapshot();
        if snap.watched.iter().all(|(p, s)| stamp(p) == *s) {
            return false;
        }
        let tables = self
            .tables
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        self.swap(build_snapshot(&tables));
        tracing::info!("vocabulary files changed; profiles reloaded");
        true
    }

    /// SIGHUP path: re-read only `[vocabulary.*]`. A bad file keeps the previous profiles.
    pub fn reload_from_config_file(&self, path: &Path, running: &Config) -> Result<(), String> {
        let new = Config::load(path).map_err(|e| {
            tracing::warn!(error = %e, "config reload failed; keeping the previous vocabulary");
            e.to_string()
        })?;
        let strip = |c: &Config| Config {
            vocabulary: BTreeMap::new(),
            ..c.clone()
        };
        if strip(&new) != strip(running) {
            tracing::info!("config keys outside [vocabulary.*] changed; they need a restart");
        }
        self.replace_tables(&new.vocabulary);
        Ok(())
    }

    /// Starts the SIGHUP and file-change reloader; the handler is installed before this returns.
    pub fn spawn_watcher(
        self: &Arc<Self>,
        config_path: PathBuf,
        running: Arc<Config>,
    ) -> std::io::Result<tokio::task::JoinHandle<()>> {
        #[cfg(unix)]
        let mut hup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())?;
        #[cfg(not(unix))]
        let mut hup = ();
        let store = self.clone();
        Ok(tokio::spawn(async move {
            let mut tick = tokio::time::interval_at(
                tokio::time::Instant::from_std(Instant::now() + POLL_INTERVAL),
                POLL_INTERVAL,
            );
            loop {
                let s = store.clone();
                tokio::select! {
                    _ = hup_recv(&mut hup) => {
                        tracing::info!("SIGHUP: reloading vocabulary profiles");
                        let (path, running) = (config_path.clone(), running.clone());
                        let _ = tokio::task::spawn_blocking(move || {
                            let _ = s.reload_from_config_file(&path, &running);
                        })
                        .await;
                    }
                    _ = tick.tick() => {
                        let _ = tokio::task::spawn_blocking(move || s.refresh_files()).await;
                    }
                }
            }
        }))
    }
}

#[cfg(unix)]
async fn hup_recv(hup: &mut tokio::signal::unix::Signal) {
    hup.recv().await;
}

/// No SIGHUP off unix; the file poll still reloads.
#[cfg(not(unix))]
async fn hup_recv(_: &mut ()) {
    std::future::pending::<()>().await
}

#[cfg(test)]
mod tests;
