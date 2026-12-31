//! Loads Cohere Transcribe 2 through transcribe.cpp and serves protocol 1 on stdio.

use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Instant;

use asr_helper::{
    CancelFlag, Engine, Outcome, PROTOCOL, claim_stdout, find_device, hello_line, log, outcome,
    quit, serve, startup_error_line,
};
use transcribe_cpp::{
    Backend, BackendMask, Error, Model, ModelOptions, RunOptions, Session, TimestampKind,
    TranscriptStyle, devices, init_backends_with,
};

const USAGE: &str =
    "usage: asr-helper --model PATH --device DEVICE [--device-ordinal N] | --version";
const WARM_UP_SAMPLES: usize = 16_000;

struct Cohere {
    session: Session,
    languages: Vec<String>,
}

impl Engine for Cohere {
    fn run(&mut self, pcm: &[f32], language: Option<&str>, cancel: &CancelFlag) -> Outcome {
        self.session.set_cancel_token(cancel);
        let result = self.session.run(pcm, &run_options(language));
        let truncated = self.session.was_truncated();
        outcome(result, truncated, language, &self.languages)
    }
}

fn run_options(language: Option<&str>) -> RunOptions {
    RunOptions {
        timestamps: TimestampKind::Word,
        transcript_style: TranscriptStyle::Clean,
        language: language.map(str::to_owned),
        ..Default::default()
    }
}

enum Args {
    Version,
    Serve {
        model: PathBuf,
        device: String,
        ordinal: usize,
    },
}

fn parse_args(args: Vec<OsString>) -> Option<Args> {
    if args == ["--version"] {
        return Some(Args::Version);
    }
    let (mut model, mut device, mut ordinal) = (None, None, None);
    let mut args = args.into_iter();
    while let Some(flag) = args.next() {
        let value = args.next()?;
        if value.as_encoded_bytes().starts_with(b"--") {
            return None;
        }
        match flag.to_str()? {
            "--model" if model.is_none() => model = Some(PathBuf::from(value)),
            "--device" if device.is_none() => device = Some(value.into_string().ok()?),
            "--device-ordinal" if ordinal.is_none() => {
                ordinal = Some(value.to_str()?.parse().ok()?);
            }
            _ => return None,
        }
    }
    Some(Args::Serve {
        model: model?,
        device: device?,
        ordinal: ordinal.unwrap_or(0),
    })
}

/// A start-up failure: its protocol code and message.
type Failure = (&'static str, String);

fn device_failure(error: Error) -> Failure {
    ("device_unavailable", error.to_string())
}

fn load_failure(error: Error) -> Failure {
    let code = match error {
        Error::Backend(_) | Error::OutOfMemory(_) => "device_unavailable",
        _ => "model_unavailable",
    };
    (code, error.to_string())
}

/// The backend and exact device to load on. For `cpu` no GPU driver is loaded.
fn select_device(wanted: &str, ordinal: usize) -> Result<ModelOptions, Failure> {
    let backend = if wanted == "cpu" {
        Backend::Cpu
    } else {
        Backend::Vulkan
    };
    init_backends_with(None::<&Path>, BackendMask::for_backend(backend)).map_err(device_failure)?;
    let mut options = ModelOptions {
        backend,
        ..Default::default()
    };
    if backend == Backend::Vulkan {
        let mut found = devices();
        let pairs = found
            .iter()
            .map(|d| (d.kind.as_str(), d.description.as_str()));
        let index = find_device(pairs, wanted, ordinal).ok_or_else(|| {
            let message = format!("no Vulkan device {ordinal} is described as {wanted:?}");
            ("device_unavailable", message)
        })?;
        options.device = Some(found.swap_remove(index));
    }
    Ok(options)
}

/// Loads and warms the model; returns it with load and warm-up times in milliseconds.
fn start(model: &Path, device: &str, ordinal: usize) -> Result<(Cohere, u64, u64), Failure> {
    let options = select_device(device, ordinal)?;
    let clock = Instant::now();
    let model = Model::load_with(model, &options).map_err(load_failure)?;
    let languages = model.capabilities().map_err(load_failure)?.languages;
    let mut session = model.session().map_err(load_failure)?;
    let load_ms = clock.elapsed().as_millis() as u64;
    let clock = Instant::now();
    match session.run(&[0.0; WARM_UP_SAMPLES], &run_options(None)) {
        // Silence may loop to the token cap, which still warms the model.
        Ok(_) | Err(Error::OutputTruncated { .. } | Error::OutputRepetition { .. }) => {}
        Err(error) => return Err(load_failure(error)),
    }
    let warm_ms = clock.elapsed().as_millis() as u64;
    Ok((Cohere { session, languages }, load_ms, warm_ms))
}

/// Runs `load`, ending the process at once if stdin hangs up meanwhile.
/// Nothing is read, so commands stay queued for `serve`.
fn unless_hung_up<T>(load: impl FnOnce() -> T) -> T {
    let loading = AtomicBool::new(true);
    thread::scope(|scope| {
        scope.spawn(|| {
            let mut stdin = libc::pollfd {
                fd: libc::STDIN_FILENO,
                events: 0,
                revents: 0,
            };
            while loading.load(Ordering::SeqCst) {
                // SAFETY: one valid pollfd.
                if unsafe { libc::poll(&mut stdin, 1, 20) } > 0 {
                    if stdin.revents & libc::POLLHUP != 0 {
                        quit(0);
                    }
                    break;
                }
            }
        });
        let loaded = load();
        loading.store(false, Ordering::SeqCst);
        loaded
    })
}

/// Has the kernel kill this process when its parent dies.
#[cfg(target_os = "linux")]
fn die_with_parent() {
    // SAFETY: neither call takes pointers.
    unsafe {
        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
        if libc::getppid() == 1 {
            libc::_exit(1);
        }
    }
}

fn main() {
    #[cfg(target_os = "linux")]
    die_with_parent();
    // A panic must not unwind into the runtime's exit handlers.
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        report(info);
        quit(101);
    }));

    let (model, device, ordinal) = match parse_args(std::env::args_os().skip(1).collect()) {
        Some(Args::Serve {
            model,
            device,
            ordinal,
        }) => (model, device, ordinal),
        Some(Args::Version) => {
            println!(
                "asr-helper {} protocol {PROTOCOL}",
                env!("CARGO_PKG_VERSION")
            );
            quit(0);
        }
        None => {
            log(USAGE);
            quit(2);
        }
    };
    let mut out = match claim_stdout() {
        Ok(out) => out,
        Err(error) => {
            log(&format!("cannot set up stdout: {error}"));
            quit(1);
        }
    };
    let (line, engine) = match unless_hung_up(|| start(&model, &device, ordinal)) {
        Ok((engine, load_ms, warm_ms)) => (
            hello_line(&device, &engine.languages, load_ms, warm_ms),
            Some(engine),
        ),
        Err((code, message)) => (startup_error_line(code, &message), None),
    };
    if let Err(error) = writeln!(out, "{line}") {
        log(&format!("cannot write to stdout: {error}"));
        quit(1);
    }
    match engine {
        Some(engine) => quit(serve(std::io::stdin().lock(), out, engine)),
        None => quit(4),
    }
}
