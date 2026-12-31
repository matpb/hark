//! Model downloads: HTTPS to huggingface.co (and the CDN it redirects to) only, streamed to
//! `<file>.part` while hashing, checked against the catalog pin, fsynced and renamed into place.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::models::CatalogEntry;

const MAX_REDIRECTS: usize = 5;
/// Slowest rate a pull may average before it is aborted.
const MIN_PULL_BYTES_PER_SEC: u64 = 1024 * 1024;
const MIN_PULL_DEADLINE: Duration = Duration::from_secs(600);

/// Overall time a download of `size` bytes may take: at least 600 s, else size at 1 MiB/s.
pub fn pull_deadline(size: u64) -> Duration {
    MIN_PULL_DEADLINE.max(Duration::from_secs(size / MIN_PULL_BYTES_PER_SEC))
}

/// Takes the exclusive lock a running pull holds on its part file; false when someone else holds it.
fn lock_part(file: &std::fs::File) -> bool {
    crate::sys::try_lock_exclusive(file).unwrap_or(false)
}

/// Deletes `*.part` files no pull holds (a crashed one left them) in `dir`; returns how many.
/// A part file another running hark is downloading into stays: that pull holds its lock.
pub fn remove_stale_parts(dir: &Path) -> usize {
    let mut n = 0;
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "part") || !path.is_file() {
            continue;
        }
        let Ok(file) = std::fs::OpenOptions::new().write(true).open(&path) else {
            continue;
        };
        if lock_part(&file) && std::fs::remove_file(&path).is_ok() {
            n += 1;
        }
    }
    n
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PullError {
    #[error("{0}")]
    Network(String),
    #[error("{0}")]
    Mismatch(String),
    #[error("{0}")]
    Io(String),
    #[error("{0}")]
    Timeout(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PullOutcome {
    AlreadyInstalled,
    Downloaded { bytes: u64 },
}

#[derive(Debug, Clone)]
pub struct PullSpec {
    pub file: String,
    pub url: String,
    pub sha256: String,
    pub size: u64,
}

impl PullSpec {
    pub fn from_entry(e: &CatalogEntry) -> PullSpec {
        PullSpec {
            file: e.file.to_string(),
            url: e.url(),
            sha256: e.sha256.to_string(),
            size: e.size,
        }
    }
}

/// An opened download: the body and the Content-Length when the server sent one.
pub struct Download {
    pub body: Box<dyn Read + Send>,
    pub length: Option<u64>,
}

pub trait Fetch: Send + Sync {
    fn open(&self, url: &str) -> Result<Download, PullError>;
}

/// True for `https://` URLs on huggingface.co (first hop) or on its CDN hosts (redirect hops).
/// The host comes from the same `url` parser the HTTP client uses, so the check and the connection agree.
pub fn url_allowed(url: &str, redirect: bool) -> bool {
    let Ok(parsed) = url::Url::parse(url) else {
        return false;
    };
    if parsed.scheme() != "https"
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.port().is_some()
    {
        return false;
    }
    let Some(host) = parsed.host_str() else {
        return false;
    };
    if host == "huggingface.co" {
        return true;
    }
    redirect && (host.ends_with(".huggingface.co") || host == "hf.co" || host.ends_with(".hf.co"))
}

/// Resolves a `Location` header against the URL it came from; unparsable input stays as is and fails the host check.
fn resolve_location(from: &str, location: &str) -> String {
    url::Url::parse(from)
        .and_then(|base| base.join(location))
        .map_or_else(|_| location.to_string(), String::from)
}

pub struct HfFetch {
    agent: ureq::Agent,
    /// The URL check of every hop, `url_allowed`; tests replace it to reach a local stub.
    allow: fn(&str, bool) -> bool,
}

impl Default for HfFetch {
    fn default() -> Self {
        HfFetch {
            agent: ureq::AgentBuilder::new()
                .redirects(0)
                .timeout_connect(Duration::from_secs(15))
                .timeout_read(Duration::from_secs(60))
                .build(),
            allow: url_allowed,
        }
    }
}

impl Fetch for HfFetch {
    fn open(&self, url: &str) -> Result<Download, PullError> {
        let mut current = url.to_string();
        for hop in 0..=MAX_REDIRECTS {
            if !(self.allow)(&current, hop > 0) {
                return Err(PullError::Network(format!(
                    "refusing to download from {}",
                    current.split('?').next().unwrap_or("")
                )));
            }
            match self.agent.get(&current).call() {
                Ok(resp) if (300..400).contains(&resp.status()) => {
                    let loc = resp.header("location").ok_or_else(|| {
                        PullError::Network("redirect without a Location header".into())
                    })?;
                    current = resolve_location(&current, loc);
                }
                Ok(resp) => {
                    let length = resp.header("content-length").and_then(|v| v.parse().ok());
                    return Ok(Download {
                        body: Box::new(resp.into_reader()),
                        length,
                    });
                }
                Err(ureq::Error::Status(code, resp)) if (300..400).contains(&code) => {
                    let loc = resp.header("location").ok_or_else(|| {
                        PullError::Network("redirect without a Location header".into())
                    })?;
                    current = resolve_location(&current, loc);
                }
                Err(ureq::Error::Status(code, _)) => {
                    return Err(PullError::Network(format!("download failed: HTTP {code}")));
                }
                Err(e) => return Err(PullError::Network(format!("download failed: {e}"))),
            }
        }
        Err(PullError::Network("too many redirects".into()))
    }
}

fn io_err(what: &str, e: std::io::Error) -> PullError {
    PullError::Io(format!("{what}: {e}"))
}

/// Downloads `spec` into `dir` within `pull_deadline`; a file already there is left alone.
pub fn pull(dir: &Path, spec: &PullSpec, fetch: &dyn Fetch) -> Result<PullOutcome, PullError> {
    pull_within(dir, spec, fetch, pull_deadline(spec.size))
}

pub fn pull_within(
    dir: &Path,
    spec: &PullSpec,
    fetch: &dyn Fetch,
    deadline: Duration,
) -> Result<PullOutcome, PullError> {
    let target = dir.join(&spec.file);
    if target.is_file() {
        return Ok(PullOutcome::AlreadyInstalled);
    }
    std::fs::create_dir_all(dir).map_err(|e| io_err("creating the models directory", e))?;
    let part = dir.join(format!("{}.part", spec.file));
    let result = download_to(&part, spec, fetch, Instant::now() + deadline);
    match result {
        Ok(bytes) => {
            std::fs::rename(&part, &target).map_err(|e| {
                let _ = std::fs::remove_file(&part);
                io_err("moving the model into place", e)
            })?;
            if let Ok(d) = std::fs::File::open(dir) {
                let _ = d.sync_all();
            }
            Ok(PullOutcome::Downloaded { bytes })
        }
        Err(e) => {
            let _ = std::fs::remove_file(&part);
            Err(e)
        }
    }
}

fn download_to(
    part: &Path,
    spec: &PullSpec,
    fetch: &dyn Fetch,
    deadline: Instant,
) -> Result<u64, PullError> {
    let mut dl = fetch.open(&spec.url)?;
    if let Some(len) = dl.length
        && len != spec.size
    {
        return Err(PullError::Mismatch(format!(
            "{}: the server announces {len} bytes, expected {}",
            spec.file, spec.size
        )));
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(part)
        .map_err(|e| io_err("creating the part file", e))?;
    if !lock_part(&file) {
        return Err(PullError::Io(format!(
            "{}: another process is downloading this model",
            spec.file
        )));
    }
    file.set_len(0)
        .map_err(|e| io_err("resetting the part file", e))?;
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        if Instant::now() >= deadline {
            return Err(PullError::Timeout(format!(
                "{}: the download did not finish in time and was aborted",
                spec.file
            )));
        }
        let n = dl
            .body
            .read(&mut buf)
            .map_err(|e| PullError::Network(format!("download interrupted: {e}")))?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > spec.size {
            return Err(PullError::Mismatch(format!(
                "{}: the download is larger than the expected {} bytes",
                spec.file, spec.size
            )));
        }
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n])
            .map_err(|e| io_err("writing the part file", e))?;
    }
    if total != spec.size {
        return Err(PullError::Mismatch(format!(
            "{}: got {total} bytes, expected {}",
            spec.file, spec.size
        )));
    }
    let digest = hex(&hasher.finalize());
    if digest != spec.sha256 {
        return Err(PullError::Mismatch(format!(
            "{}: SHA-256 {digest} does not match the pinned {}",
            spec.file, spec.sha256
        )));
    }
    file.sync_all()
        .map_err(|e| io_err("syncing the part file", e))?;
    Ok(total)
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

struct Cell {
    done: Mutex<Option<Result<PullOutcome, PullError>>>,
    cv: Condvar,
}

/// Runs one download per key; concurrent callers wait for it and share its result.
#[derive(Default)]
pub struct Pulls {
    inflight: Mutex<HashMap<String, Arc<Cell>>>,
}

impl Pulls {
    /// True for the caller that actually ran `work`.
    pub fn run(
        &self,
        key: &str,
        work: impl FnOnce() -> Result<PullOutcome, PullError>,
    ) -> (Result<PullOutcome, PullError>, bool) {
        let (cell, leader) = {
            let mut map = self.inflight.lock().unwrap_or_else(|p| p.into_inner());
            match map.get(key) {
                Some(c) => (c.clone(), false),
                None => {
                    let c = Arc::new(Cell {
                        done: Mutex::new(None),
                        cv: Condvar::new(),
                    });
                    map.insert(key.to_string(), c.clone());
                    (c, true)
                }
            }
        };
        if leader {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
                .unwrap_or_else(|_| Err(PullError::Io("the download thread panicked".into())));
            self.inflight
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(key);
            *cell.done.lock().unwrap_or_else(|p| p.into_inner()) = Some(result.clone());
            cell.cv.notify_all();
            return (result, true);
        }
        let mut guard = cell.done.lock().unwrap_or_else(|p| p.into_inner());
        while guard.is_none() {
            guard = cell.cv.wait(guard).unwrap_or_else(|p| p.into_inner());
        }
        (guard.clone().expect("set before notify"), false)
    }
}

/// Process-wide coordinator, so every route shares one download per file.
pub fn global() -> &'static Pulls {
    static P: OnceLock<Pulls> = OnceLock::new();
    P.get_or_init(Pulls::default)
}

pub fn pull_key(dir: &Path, file: &str) -> String {
    let p: PathBuf = dir.join(file);
    p.display().to_string()
}

#[cfg(test)]
mod tests;
