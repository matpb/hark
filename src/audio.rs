#[cfg(unix)]
use std::ffi::OsStr;
use std::fs::OpenOptions;
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub const SAMPLE_RATE: u32 = 16_000;

/// Plain media demuxers ffmpeg may open for an upload; playlist and concat formats are excluded.
const FORMAT_WHITELIST: &str = "wav,w64,mp3,aac,flac,ogg,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,amr,aiff,caf,au,mpeg,mpegts,asf,avi,flv,ac3,eac3,dts,truehd,wv,ape,tta,mpc,mpc8,mlp,gsm,voc,spdif";

/// How long a decoder ended by someone else's signal waits for `cancel` before it counts as a failure.
const SIGNAL_GRACE: Duration = Duration::from_secs(1);

/// Where Homebrew and MacPorts put ffmpeg; the PATH launchd gives an agent names none of these.
#[cfg(unix)]
const FFMPEG_ELSEWHERE: &[&str] = if cfg!(target_os = "macos") {
    &[
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/opt/local/bin/ffmpeg",
    ]
} else {
    &[]
};

/// What to start as ffmpeg, looked up on every call. It is the bare name when the search finds none, and
/// always on Windows, so that the system resolves it and reports why it cannot.
pub fn ffmpeg_program() -> PathBuf {
    #[cfg(unix)]
    {
        let elsewhere: Vec<PathBuf> = FFMPEG_ELSEWHERE.iter().map(PathBuf::from).collect();
        if let Some(found) = find_ffmpeg(std::env::var_os("PATH").as_deref(), &elsewhere) {
            return found;
        }
    }
    PathBuf::from("ffmpeg")
}

/// The first `ffmpeg` this user can execute: in the directories of `path`, then among `elsewhere`.
#[cfg(unix)]
fn find_ffmpeg(path: Option<&OsStr>, elsewhere: &[PathBuf]) -> Option<PathBuf> {
    path.into_iter()
        .flat_map(std::env::split_paths)
        .map(|dir| dir.join("ffmpeg"))
        .chain(elsewhere.iter().cloned())
        .find(|file| is_executable(file))
}

#[cfg(unix)]
fn is_executable(file: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    // SAFETY: `name` is a NUL-terminated string that outlives the call.
    file.is_file()
        && std::ffi::CString::new(file.as_os_str().as_bytes())
            .is_ok_and(|name| unsafe { libc::access(name.as_ptr(), libc::X_OK) } == 0)
}

#[derive(Debug, PartialEq, thiserror::Error)]
pub enum AudioError {
    #[error("not a WAV file")]
    Unsupported,
    #[error("WAV sample rate {0} Hz is not 16000 Hz")]
    SampleRate(u32),
    #[error("could not decode audio: {0}")]
    Decode(String),
    #[error("audio is longer than the {0} s limit")]
    TooLong(u64),
    #[error("ffmpeg is not available: {0}")]
    FfmpegMissing(String),
    #[error("decoding was cancelled")]
    Cancelled,
}

/// Limits applied while decoding one upload.
#[derive(Debug, Clone, Copy)]
pub struct DecodeLimits {
    pub ffmpeg_timeout: Duration,
    pub max_secs: u64,
}

/// Decodes a WAV body to mono 16 kHz f32. Never panics on bad input.
pub fn decode_wav(bytes: &[u8]) -> Result<Vec<f32>, AudioError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(AudioError::Unsupported);
    }
    let mut reader =
        hound::WavReader::new(Cursor::new(bytes)).map_err(|e| AudioError::Decode(e.to_string()))?;
    let spec = reader.spec();
    if spec.sample_rate != SAMPLE_RATE {
        return Err(AudioError::SampleRate(spec.sample_rate));
    }
    let channels = spec.channels as usize;
    if channels == 0 {
        return Err(AudioError::Decode("zero channels".into()));
    }
    let err = |e: hound::Error| AudioError::Decode(e.to_string());
    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<Result<_, _>>()
            .map_err(err)?,
        (hound::SampleFormat::Int, bits @ (8 | 16 | 24 | 32)) => {
            let scale = (1u64 << (bits - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()
                .map_err(err)?
        }
        (fmt, bits) => {
            return Err(AudioError::Decode(format!(
                "unsupported WAV sample format {fmt:?} with {bits} bits"
            )));
        }
    };
    if channels == 1 {
        return Ok(interleaved);
    }
    Ok(interleaved
        .chunks_exact(channels)
        .map(|f| f.iter().sum::<f32>() / channels as f32)
        .collect())
}

/// WAV PCM at 16 kHz stays in-process; everything else goes through ffmpeg.
pub fn decode(bytes: &[u8], limits: &DecodeLimits) -> Result<Vec<f32>, AudioError> {
    let samples = match decode_wav(bytes) {
        Ok(s) => s,
        Err(_) => decode_ffmpeg(bytes, limits)?,
    };
    if samples.is_empty() {
        return Err(AudioError::Decode("the file contains no audio".into()));
    }
    if samples.len() as u64 > limits.max_secs.saturating_mul(u64::from(SAMPLE_RATE)) {
        return Err(AudioError::TooLong(limits.max_secs));
    }
    Ok(samples)
}

/// Decodes a file on disk (a staged upload or an allowed local path) like `decode` does a body.
pub fn decode_file(
    path: &Path,
    limits: &DecodeLimits,
    cancel: &AtomicBool,
) -> Result<Vec<f32>, AudioError> {
    let wav = std::fs::metadata(path)
        .ok()
        .filter(|m| m.len() <= 512 * 1024 * 1024)
        .and_then(|_| std::fs::read(path).ok())
        .and_then(|b| decode_wav(&b).ok());
    if cancel.load(Ordering::SeqCst) {
        return Err(AudioError::Cancelled);
    }
    let samples = match wav {
        Some(s) => s,
        None => run_ffmpeg(path, limits, cancel)?,
    };
    if samples.is_empty() {
        return Err(AudioError::Decode("the file contains no audio".into()));
    }
    if samples.len() as u64 > limits.max_secs.saturating_mul(u64::from(SAMPLE_RATE)) {
        return Err(AudioError::TooLong(limits.max_secs));
    }
    Ok(samples)
}

#[cfg(target_os = "linux")]
fn current_uid() -> u32 {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata("/proc/self")
        .map(|m| m.uid())
        .unwrap_or(0)
}

/// `$XDG_RUNTIME_DIR/hark`, else `<tmp>/hark-<uid>`, created 0700 and owned by us.
#[cfg(target_os = "linux")]
pub fn upload_dir() -> Result<PathBuf, std::io::Error> {
    use std::os::unix::fs::MetadataExt;
    let dir = match std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        Some(r) => PathBuf::from(r).join("hark"),
        None => std::env::temp_dir().join(format!("hark-{}", current_uid())),
    };
    match crate::sys::private_dir_builder().create(&dir) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e),
    }
    let meta = std::fs::symlink_metadata(&dir)?;
    if !meta.is_dir() || meta.uid() != current_uid() {
        return Err(std::io::Error::other(format!(
            "{} is not a directory owned by this user",
            dir.display()
        )));
    }
    Ok(dir)
}

/// `<tmp>/hark`; on macOS the temp dir is already per-user, on Windows it is under the user profile.
#[cfg(not(target_os = "linux"))]
pub fn upload_dir() -> Result<PathBuf, std::io::Error> {
    let dir = std::env::temp_dir().join("hark");
    match crate::sys::private_dir_builder().create(&dir) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e),
    }
    let meta = std::fs::symlink_metadata(&dir)?;
    if !meta.is_dir() {
        return Err(std::io::Error::other(format!(
            "{} is not a directory",
            dir.display()
        )));
    }
    Ok(dir)
}

/// A scratch file that is removed on drop, on every path.
struct TempFile(PathBuf);

impl TempFile {
    fn create(bytes: &[u8]) -> Result<TempFile, std::io::Error> {
        let mut rnd = [0u8; 16];
        crate::sys::fill_random(&mut rnd)?;
        let name: String = rnd.iter().map(|b| format!("{b:02x}")).collect();
        let path = upload_dir()?.join(format!("{name}.upload"));
        let mut f = crate::sys::private_file(OpenOptions::new().write(true).create_new(true))
            .open(&path)?;
        let tmp = TempFile(path);
        f.write_all(bytes)?;
        Ok(tmp)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn decode_ffmpeg(bytes: &[u8], limits: &DecodeLimits) -> Result<Vec<f32>, AudioError> {
    let tmp = TempFile::create(bytes)
        .map_err(|e| AudioError::Decode(format!("could not stage the upload: {e}")))?;
    run_ffmpeg(&tmp.0, limits, &AtomicBool::new(false))
}

/// Runs ffmpeg to completion; setting `cancel` kills the child and yields `AudioError::Cancelled`.
fn run_ffmpeg(
    path: &Path,
    limits: &DecodeLimits,
    cancel: &AtomicBool,
) -> Result<Vec<f32>, AudioError> {
    let mut child = Command::new(ffmpeg_program())
        .args(["-nostdin", "-hide_banner", "-loglevel", "error"])
        .args([
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            FORMAT_WHITELIST,
        ])
        .arg("-i")
        .arg(path)
        .args(["-ar", "16000", "-ac", "1", "-f", "f32le", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| AudioError::FfmpegMissing(e.to_string()))?;
    let mut stdout = child.stdout.take().expect("stdout piped");
    let mut stderr = child.stderr.take().expect("stderr piped");
    let max_bytes =
        (limits.max_secs.saturating_add(1) as usize).saturating_mul(4 * SAMPLE_RATE as usize);
    let over = Arc::new(AtomicBool::new(false));
    let over_flag = over.clone();
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 64 * 1024];
        loop {
            match stdout.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if buf.len() + n > max_bytes {
                        over_flag.store(true, Ordering::Relaxed);
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
            }
        }
        buf
    });
    let err_reader = std::thread::spawn(move || {
        let mut s = Vec::new();
        let _ = (&mut stderr).take(4096).read_to_end(&mut s);
        let _ = std::io::copy(&mut stderr, &mut std::io::sink());
        s
    });
    // A time `Instant` cannot hold is never reached.
    let deadline = Instant::now().checked_add(limits.ffmpeg_timeout);
    let mut timed_out = false;
    let mut cancelled = false;
    let status = loop {
        if let Some(st) = child
            .try_wait()
            .map_err(|e| AudioError::Decode(e.to_string()))?
        {
            break Some(st);
        }
        let too_big = over.load(Ordering::Relaxed);
        cancelled = cancel.load(Ordering::SeqCst);
        if cancelled || too_big || deadline.is_some_and(|at| Instant::now() >= at) {
            timed_out = !too_big && !cancelled;
            let _ = child.kill();
            break child.wait().ok();
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let buf = reader.join().unwrap_or_default();
    let over = over.load(Ordering::Relaxed);
    let err_text = String::from_utf8_lossy(&err_reader.join().unwrap_or_default()).into_owned();
    if cancelled {
        return Err(AudioError::Cancelled);
    }
    if over {
        return Err(AudioError::TooLong(limits.max_secs));
    }
    if timed_out {
        return Err(AudioError::Decode(format!(
            "ffmpeg did not finish within {} s",
            limits.ffmpeg_timeout.as_secs()
        )));
    }
    if !status.is_some_and(|s| s.success()) {
        // ffmpeg exits 255 on SIGTERM; a stop may reach it before the daemon has set `cancel`.
        if status.is_some_and(|s| matches!(s.code(), None | Some(255))) {
            let end = Instant::now() + SIGNAL_GRACE;
            while !cancel.load(Ordering::SeqCst) && Instant::now() < end {
                std::thread::sleep(Duration::from_millis(10));
            }
            if cancel.load(Ordering::SeqCst) {
                return Err(AudioError::Cancelled);
            }
        }
        let line = err_text.lines().last().unwrap_or("").trim();
        let line = line.replace(&path.display().to_string(), "the upload");
        return Err(AudioError::Decode(format!(
            "ffmpeg could not decode the file: {line}"
        )));
    }
    Ok(buf
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .map(|v| if v.is_finite() { v } else { 0.0 })
        .collect())
}

/// Level-normalized copy for VAD only: per 150 ms frame gain toward peak 0.95, capped at 10x, smoothed over 15 frames.
pub fn level_for_vad(audio: &[f32]) -> Vec<f32> {
    const FRAME: usize = 2400;
    const RADIUS: usize = 7;
    const SIGMA: f32 = 2.33;
    if audio.is_empty() {
        return Vec::new();
    }
    let clean = |v: f32| if v.is_finite() { v } else { 0.0 };
    let gains: Vec<f32> = audio
        .chunks(FRAME)
        .map(|f| {
            let peak = f.iter().fold(0.0f32, |m, &v| m.max(clean(v).abs()));
            if peak < 1e-9 {
                10.0
            } else {
                (0.95 / peak).min(10.0)
            }
        })
        .collect();
    let n = gains.len();
    let window = |i: usize| i.saturating_sub(RADIUS)..=(i + RADIUS).min(n - 1);
    let mins: Vec<f32> = (0..n)
        .map(|i| {
            gains[window(i)]
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min)
        })
        .collect();
    let smooth: Vec<f32> = (0..n)
        .map(|i| {
            let (mut sum, mut wsum) = (0.0f32, 0.0f32);
            for j in window(i) {
                let d = j as f32 - i as f32;
                let w = (-d * d / (2.0 * SIGMA * SIGMA)).exp();
                sum += w * mins[j];
                wsum += w;
            }
            sum / wsum
        })
        .collect();
    let center =
        |k: usize| (k * FRAME) as f32 + (FRAME.min(audio.len() - k * FRAME) as f32 - 1.0) / 2.0;
    let mut out = Vec::with_capacity(audio.len());
    let mut k = 0usize;
    for (i, &x) in audio.iter().enumerate() {
        let pos = i as f32;
        while k + 1 < n && center(k + 1) <= pos {
            k += 1;
        }
        let g = if (k == 0 && pos <= center(0)) || (k + 1 >= n && pos >= center(k)) {
            smooth[k]
        } else {
            let (c0, c1) = (center(k), center(k + 1));
            let t = ((pos - c0) / (c1 - c0)).clamp(0.0, 1.0);
            smooth[k] + (smooth[k + 1] - smooth[k]) * t
        };
        out.push((clean(x) * g).clamp(-1.0, 1.0));
    }
    out
}

#[cfg(test)]
mod tests;
