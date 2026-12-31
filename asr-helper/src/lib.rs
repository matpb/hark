//! Protocol 1 between hark and the helper, generic over the transcription engine.

use std::fs::File;
use std::io::{self, BufRead, Read, Write};
use std::os::fd::{AsFd, AsRawFd};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::Instant;

use serde_json::Value;
use transcribe_cpp::{Error, Transcript};

pub const PROTOCOL: u32 = 1;
/// Ten minutes of 16 kHz audio.
pub const MAX_SAMPLES: u64 = 9_600_000;

/// Set by the stdin thread, polled by the library between decode steps.
pub type CancelFlag = transcribe_cpp::CancelToken;

pub trait Engine {
    fn run(&mut self, pcm: &[f32], language: Option<&str>, cancel: &CancelFlag) -> Outcome;
}

#[derive(Debug, PartialEq)]
pub enum Outcome {
    Done(Output),
    Cancelled,
    Failed { code: &'static str, message: String },
}

#[derive(Debug, PartialEq)]
pub struct Output {
    pub text: String,
    pub truncated: bool,
    pub segments: Vec<Segment>,
}

/// Times are seconds from the start of the run's audio.
#[derive(Debug, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub words: Vec<Word>,
}

#[derive(Debug, PartialEq)]
pub struct Word {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

/// What a library run means on the protocol. `was_truncated` applies to an `Ok` result.
pub fn outcome(
    result: transcribe_cpp::Result<Transcript>,
    was_truncated: bool,
    language: Option<&str>,
    languages: &[String],
) -> Outcome {
    let error = match result {
        Ok(transcript) => return Outcome::Done(output(&transcript, was_truncated)),
        Err(error) => error,
    };
    let code = match &error {
        Error::Aborted { .. } => return Outcome::Cancelled,
        Error::OutputTruncated { partial, .. } | Error::OutputRepetition { partial, .. } => {
            let partial = partial.as_deref().cloned().unwrap_or_default();
            return Outcome::Done(output(&partial, true));
        }
        // The binding folds every unsupported status into one variant.
        Error::Unsupported(_) if language.is_some_and(|l| !languages.iter().any(|k| k == l)) => {
            "unsupported_language"
        }
        // A NUL can only come from the language string.
        Error::Nul(_) => "unsupported_language",
        Error::InvalidArgument(_) | Error::InputTooShort(_) | Error::InputTooLong(_) => {
            "invalid_audio"
        }
        _ => "failed",
    };
    Outcome::Failed {
        code,
        message: error.to_string(),
    }
}

fn output(transcript: &Transcript, truncated: bool) -> Output {
    let seconds = |ms: i64| ms as f64 / 1000.0;
    let segments = transcript.segments.iter().map(|segment| {
        let first = usize::try_from(segment.first_word).unwrap_or(0);
        let count = usize::try_from(segment.n_words).unwrap_or(0);
        Segment {
            start: seconds(segment.t0_ms),
            end: seconds(segment.t1_ms),
            text: segment.text.trim().to_string(),
            words: transcript
                .words
                .iter()
                .skip(first)
                .take(count)
                .map(|word| Word {
                    word: word.text.trim().to_string(),
                    start: seconds(word.t0_ms),
                    end: seconds(word.t1_ms),
                })
                .collect(),
        }
    });
    Output {
        text: transcript.text.trim().to_string(),
        truncated,
        segments: segments.collect(),
    }
}

/// A JSON string or number literal.
fn json(value: impl Into<Value>) -> String {
    value.into().to_string()
}

fn list<T>(items: &[T], item: impl Fn(&T) -> String) -> String {
    let items: Vec<String> = items.iter().map(item).collect();
    format!("[{}]", items.join(","))
}

/// The one reply to run `id`, without its newline.
pub fn reply_line(id: u64, outcome: &Outcome, run_ms: u64) -> String {
    match outcome {
        Outcome::Done(output) => {
            let segments = list(&output.segments, |segment| {
                let words = list(&segment.words, |word| {
                    format!(
                        r#"{{"word":{},"start":{},"end":{}}}"#,
                        json(word.word.as_str()),
                        json(word.start),
                        json(word.end)
                    )
                });
                format!(
                    r#"{{"start":{},"end":{},"text":{},"words":{words}}}"#,
                    json(segment.start),
                    json(segment.end),
                    json(segment.text.as_str())
                )
            });
            format!(
                r#"{{"type":"result","id":{id},"text":{},"truncated":{},"segments":{segments},"run_ms":{run_ms}}}"#,
                json(output.text.as_str()),
                output.truncated
            )
        }
        Outcome::Cancelled => format!(r#"{{"type":"cancelled","id":{id}}}"#),
        Outcome::Failed { code, message } => format!(
            r#"{{"type":"error","id":{id},"code":{},"message":{}}}"#,
            json(*code),
            json(message.as_str())
        ),
    }
}

pub fn hello_line(device: &str, languages: &[String], load_ms: u64, warm_ms: u64) -> String {
    format!(
        r#"{{"type":"hello","protocol":{PROTOCOL},"device":{},"languages":{},"load_ms":{load_ms},"warm_ms":{warm_ms}}}"#,
        json(device),
        list(languages, |language| json(language.as_str()))
    )
}

pub fn startup_error_line(code: &str, message: &str) -> String {
    format!(
        r#"{{"type":"error","code":{},"message":{}}}"#,
        json(code),
        json(message)
    )
}

/// Index of the Vulkan device number `ordinal`, from 0, among those with exactly this
/// description, from (kind, description) pairs.
pub fn find_device<'a>(
    devices: impl IntoIterator<Item = (&'a str, &'a str)>,
    wanted: &str,
    ordinal: usize,
) -> Option<usize> {
    devices
        .into_iter()
        .enumerate()
        .filter(|(_, (kind, description))| *kind == "vulkan" && *description == wanted)
        .nth(ordinal)
        .map(|(index, _)| index)
}

/// Writes a diagnostic to stderr; a closed stderr is ignored.
pub fn log(message: &str) {
    let _ = writeln!(io::stderr(), "asr-helper: {message}");
}

/// Returns a duplicate of fd 1 for the protocol and points fd 1 at stderr.
pub fn claim_stdout() -> io::Result<File> {
    let protocol = io::stdout().as_fd().try_clone_to_owned()?;
    // SAFETY: both descriptors are the process's standard streams.
    if unsafe { libc::dup2(io::stderr().as_raw_fd(), libc::STDOUT_FILENO) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(File::from(protocol))
}

/// Ends the process without exit handlers, which crash the NVIDIA driver.
pub fn quit(code: i32) -> ! {
    let _ = io::stdout().flush();
    // SAFETY: _exit has no preconditions.
    unsafe { libc::_exit(code) }
}

struct Job {
    id: u64,
    pcm: Vec<f32>,
    language: Option<String>,
    cancel: CancelFlag,
}

/// The run that has no reply yet.
type Pending = Arc<Mutex<Option<(u64, CancelFlag)>>>;

fn lock(pending: &Pending) -> MutexGuard<'_, Option<(u64, CancelFlag)>> {
    pending.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Serves until `input` ends and returns the exit code. The caller must then end the
/// process: a run may still be in progress on the engine's thread.
pub fn serve<W, E>(input: impl BufRead, mut output: W, mut engine: E) -> i32
where
    W: Write + Send + 'static,
    E: Engine + Send + 'static,
{
    let pending = Pending::default();
    let (jobs, queue) = channel::<Job>();
    let answered = Arc::clone(&pending);
    thread::spawn(move || {
        for job in queue {
            let start = Instant::now();
            let outcome = engine.run(&job.pcm, job.language.as_deref(), &job.cancel);
            let line = reply_line(job.id, &outcome, start.elapsed().as_millis() as u64);
            // Cleared before the write: the host may send its next run as soon as it reads.
            *lock(&answered) = None;
            writeln!(output, "{line}")
                .and_then(|()| output.flush())
                .expect("cannot write the reply");
        }
    });
    let code = match read_input(input, &pending, &jobs) {
        Ok(()) => 0,
        Err(violation) => {
            log(&violation);
            2
        }
    };
    // The engine thread stays parked: freeing the model here would race the caller's exit.
    std::mem::forget(jobs);
    code
}

/// Reads commands until EOF; an error is a protocol violation.
fn read_input(
    mut input: impl BufRead,
    pending: &Pending,
    jobs: &Sender<Job>,
) -> Result<(), String> {
    let mut line = Vec::new();
    loop {
        line.clear();
        let read = input
            .read_until(b'\n', &mut line)
            .map_err(|e| format!("cannot read stdin: {e}"))?;
        if read == 0 {
            return Ok(());
        }
        if line.pop() != Some(b'\n') {
            return Err("end of input inside a header".into());
        }
        let header: Value =
            serde_json::from_slice(&line).map_err(|e| format!("unparsable header: {e}"))?;
        let id = header["id"].as_u64();
        match header["op"].as_str() {
            Some("cancel") => {
                let id = id.ok_or("cancel without a valid id")?;
                if let Some((current, cancel)) = lock(pending).as_ref()
                    && *current == id
                {
                    cancel.cancel();
                }
            }
            Some("run") => {
                let id = id.ok_or("run without a valid id")?;
                let samples = header["samples"]
                    .as_u64()
                    .filter(|n| (1..=MAX_SAMPLES).contains(n))
                    .ok_or_else(|| format!("samples must be 1 to {MAX_SAMPLES}"))?;
                let language = match &header["language"] {
                    Value::Null => None,
                    Value::String(language) => Some(language.clone()),
                    _ => return Err("language must be a string or null".into()),
                };
                let cancel = CancelFlag::new();
                {
                    let mut current = lock(pending);
                    if current.is_some() {
                        return Err(format!("run {id} sent before the previous reply"));
                    }
                    *current = Some((id, cancel.clone()));
                }
                let pcm = read_pcm(&mut input, samples as usize)?;
                jobs.send(Job {
                    id,
                    pcm,
                    language,
                    cancel,
                })
                .map_err(|_| "the engine thread is gone")?;
            }
            _ => return Err("unknown op".into()),
        }
    }
}

/// Reads little-endian f32 samples, replacing non-finite ones with 0.0.
fn read_pcm(input: &mut impl Read, samples: usize) -> Result<Vec<f32>, String> {
    let mut bytes = vec![0; samples * 4];
    input
        .read_exact(&mut bytes)
        .map_err(|e| format!("cannot read the audio payload: {e}"))?;
    let samples = bytes.chunks_exact(4).map(|b| {
        let sample = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if sample.is_finite() { sample } else { 0.0 }
    });
    Ok(samples.collect())
}
