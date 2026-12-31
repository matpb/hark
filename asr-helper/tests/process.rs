//! Exit paths and fd handling, seen from a parent process. No model and no GPU.

use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use asr_helper::{CancelFlag, Engine, Outcome, Output, claim_stdout, quit, serve};

const HELPER: &str = env!("CARGO_BIN_EXE_asr-helper");
const ROLE: &str = "ASR_HELPER_TEST_ROLE";

struct Noisy;

impl Engine for Noisy {
    fn run(&mut self, _: &[f32], language: Option<&str>, _: &CancelFlag) -> Outcome {
        println!("noise from println");
        // SAFETY: plain writes of NUL-terminated or sized static data.
        unsafe {
            libc::write(1, c"noise from write\n".as_ptr().cast(), 17);
            libc::puts(c"noise from puts".as_ptr());
            libc::fflush(std::ptr::null_mut());
        }
        if language == Some("hang") {
            eprintln!("running");
            thread::sleep(Duration::from_secs(60));
        }
        Outcome::Done(Output {
            text: "ok".into(),
            truncated: false,
            segments: Vec::new(),
        })
    }
}

extern "C" fn exit_handler() {
    // SAFETY: a write of static data.
    unsafe { libc::write(2, c"ATEXIT".as_ptr().cast(), 6) };
}

/// The child that stands for the helper, with a fake engine.
fn fake_helper() -> ! {
    // SAFETY: registers a plain function.
    unsafe { libc::atexit(exit_handler) };
    let out = claim_stdout().unwrap();
    quit(serve(std::io::stdin().lock(), out, Noisy))
}

/// Starts the real helper, reports its pid, and exits when told to.
fn short_lived_parent(model: &str) -> ! {
    let child = Command::new(HELPER)
        .args(["--model", model, "--device", "cpu"])
        // Never hangs up, so only the parent's death can end the helper.
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    println!("{}", child.id());
    std::io::stdout().flush().unwrap();
    std::io::stdin().read_line(&mut String::new()).unwrap();
    std::process::exit(0)
}

fn spawn(command: &mut Command) -> Child {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

fn fake() -> Child {
    spawn(Command::new(std::env::current_exe().unwrap()).env(ROLE, "fake"))
}

/// Exit status, stdout and stderr of a child given `input` then EOF.
fn finish(mut child: Child, input: &[u8]) -> (Option<i32>, String, String) {
    let _ = child.stdin.take().unwrap().write_all(input);
    wait(child)
}

fn wait(mut child: Child) -> (Option<i32>, String, String) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() > deadline {
            child.kill().unwrap();
            panic!("child did not exit");
        }
        thread::sleep(Duration::from_millis(5));
    }
    let output = child.wait_with_output().unwrap();
    (
        output.status.code(),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

fn run_header(id: u64, samples: u64, language: &str) -> Vec<u8> {
    format!("{{\"op\":\"run\",\"id\":{id},\"samples\":{samples},\"language\":\"{language}\"}}\n")
        .into_bytes()
}

fn noise_stays_off_the_protocol() {
    let mut child = fake();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    stdin.write_all(&run_header(5, 1, "en")).unwrap();
    stdin.write_all(&[0; 4]).unwrap();
    let mut line = String::new();
    stdout.read_line(&mut line).unwrap();
    let expected =
        r#"{"type":"result","id":5,"text":"ok","truncated":false,"segments":[],"run_ms":"#;
    assert!(line.starts_with(expected), "{line:?}");
    assert!(line.ends_with("}\n"), "{line:?}");
    drop(stdin);
    let mut rest = String::new();
    stdout.read_to_string(&mut rest).unwrap();
    assert_eq!(rest, "");
    let (code, _, stderr) = wait(child);
    assert_eq!(code, Some(0));
    for noise in ["noise from println", "noise from write", "noise from puts"] {
        assert!(stderr.contains(noise), "{stderr:?}");
    }
    assert!(!stderr.contains("ATEXIT"), "{stderr:?}");
}

fn eof_during_a_run_exits_0_within_a_second() {
    let mut child = fake();
    let mut stdin = child.stdin.take().unwrap();
    let mut stderr = BufReader::new(child.stderr.take().unwrap());
    stdin.write_all(&run_header(1, 1, "hang")).unwrap();
    stdin.write_all(&[0; 4]).unwrap();
    let mut line = String::new();
    while !line.contains("running") {
        line.clear();
        assert_ne!(stderr.read_line(&mut line).unwrap(), 0, "no run started");
    }
    let start = Instant::now();
    drop(stdin);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        assert!(start.elapsed() < Duration::from_secs(1), "still running");
        thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(status.code(), Some(0));
    let mut stdout = String::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut stdout)
        .unwrap();
    assert_eq!(stdout, "");
    let mut rest = String::new();
    stderr.read_to_string(&mut rest).unwrap();
    assert!(!rest.contains("ATEXIT"), "{rest:?}");
}

fn violations_and_truncation_exit_2_with_a_message() {
    let mut truncated = run_header(1, 4, "en");
    truncated.extend([0; 7]);
    let mut twice = run_header(1, 1, "hang");
    twice.extend([0; 4]);
    twice.extend(run_header(2, 1, "en"));
    for input in [
        run_header(1, 0, "en"),
        run_header(1, 9_600_001, "en"),
        truncated,
        twice,
        b"{\"op\":\"nope\"}\n".to_vec(),
        b"nonsense\n".to_vec(),
    ] {
        let (code, stdout, stderr) = finish(fake(), &input);
        assert_eq!(code, Some(2), "{stderr}");
        assert_eq!(stdout, "");
        assert!(stderr.contains("asr-helper: "), "{stderr:?}");
        assert!(!stderr.contains("ATEXIT"), "{stderr:?}");
    }
}

fn version_is_printed() {
    let (code, stdout, stderr) = finish(spawn(Command::new(HELPER).arg("--version")), b"");
    assert_eq!(
        (code, stdout.as_str(), stderr.as_str()),
        (Some(0), "asr-helper 0.1.0 protocol 1\n", "")
    );
}

fn bad_arguments_exit_2() {
    for args in [
        &[][..],
        &["--model", "m"],
        &["--device", "cpu"],
        &["--model", "m", "--device"],
        &["--model", "--device", "cpu"],
        &["--model", "m", "--device", "cpu", "--fast"],
        &["--model", "m", "--device", "cpu", "extra"],
        &["--model", "m", "--model", "n", "--device", "cpu"],
        &["--model", "m", "--device", "cpu", "--device", "cpu"],
        &["--model=m", "--device=cpu"],
        &["--version", "--fast"],
        &["--model", "m", "--device", "cpu", "--device-ordinal"],
        &["--model", "m", "--device", "cpu", "--device-ordinal", ""],
        &["--model", "m", "--device", "cpu", "--device-ordinal", "-1"],
        &["--model", "m", "--device", "cpu", "--device-ordinal", "one"],
        &[
            "--model",
            "m",
            "--device",
            "cpu",
            "--device-ordinal",
            "1",
            "--device-ordinal",
            "1",
        ],
        &["--model", "m", "--device-ordinal", "1"],
    ] {
        let (code, stdout, stderr) = finish(spawn(Command::new(HELPER).args(args)), b"");
        assert_eq!((code, stdout.as_str()), (Some(2), ""), "{args:?}");
        assert!(
            stderr.contains("usage: asr-helper --model PATH --device DEVICE [--device-ordinal N]"),
            "{stderr:?}"
        );
    }
}

fn a_device_ordinal_is_accepted() {
    for ordinal in ["0", "1"] {
        let child = spawn(Command::new(HELPER).args([
            "--model",
            "/nonexistent/model.gguf",
            "--device",
            "cpu",
            "--device-ordinal",
            ordinal,
        ]));
        let (code, stdout, stderr) = wait(child);
        assert_eq!(code, Some(4), "{stderr}");
        let expected = r#"{"type":"error","code":"model_unavailable","message":""#;
        assert!(stdout.starts_with(expected), "{stdout:?}");
    }
}

fn a_model_that_cannot_load_is_one_error_line_and_exit_4() {
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    for model in ["/nonexistent/model.gguf", manifest] {
        let child = spawn(Command::new(HELPER).args(["--device", "cpu", "--model", model]));
        // Stdin stays open, as a host waiting for hello keeps it.
        let (code, stdout, stderr) = wait(child);
        assert_eq!(code, Some(4), "{stderr}");
        assert_eq!(stdout.lines().count(), 1, "{stdout:?}");
        let expected = r#"{"type":"error","code":"model_unavailable","message":""#;
        assert!(stdout.starts_with(expected), "{stdout:?}");
        assert!(stdout.ends_with("\"}\n"), "{stdout:?}");
    }
}

fn alive(pid: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| {
        !stat
            .rsplit(')')
            .next()
            .unwrap()
            .trim_start()
            .starts_with('Z')
    })
}

/// A FIFO given as the model holds the helper inside the load until it is written.
fn model_fifo(name: &str) -> String {
    let fifo = format!(
        "{}/{name}-{}.fifo",
        env!("CARGO_TARGET_TMPDIR"),
        std::process::id()
    );
    let path = CString::new(fifo.clone()).unwrap();
    // SAFETY: a NUL-terminated path.
    assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
    fifo
}

/// Opens once the helper opens its end, which is after its start-up code.
fn hold_load(fifo: &str) -> File {
    OpenOptions::new().write(true).open(fifo).unwrap()
}

fn eof_during_the_model_load_exits_0_within_a_second() {
    let fifo = model_fifo("load");
    let mut child = spawn(Command::new(HELPER).args(["--model", &fifo, "--device", "cpu"]));
    let writer = hold_load(&fifo);
    let start = Instant::now();
    drop(child.stdin.take());
    while child.try_wait().unwrap().is_none() {
        if start.elapsed() > Duration::from_secs(1) {
            child.kill().unwrap();
            panic!("still loading");
        }
        thread::sleep(Duration::from_millis(2));
    }
    let (code, stdout, _) = wait(child);
    assert_eq!((code, stdout.as_str()), (Some(0), ""));
    drop(writer);
    std::fs::remove_file(&fifo).unwrap();
}

fn the_helper_dies_with_its_parent() {
    let fifo = model_fifo("orphan");
    let mut parent = spawn(
        Command::new(std::env::current_exe().unwrap())
            .env(ROLE, "parent")
            .arg(&fifo),
    );
    let mut pid = String::new();
    BufReader::new(parent.stdout.take().unwrap())
        .read_line(&mut pid)
        .unwrap();
    let pid: u32 = pid.trim().parse().unwrap();
    let writer = hold_load(&fifo);
    assert!(alive(pid));
    drop(parent.stdin.take());
    parent.wait().unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while alive(pid) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    let survived = alive(pid);
    drop(writer);
    std::fs::remove_file(&fifo).unwrap();
    assert!(!survived, "helper outlived its parent");
}

fn main() {
    match std::env::var(ROLE).as_deref() {
        Ok("fake") => fake_helper(),
        Ok("parent") => short_lived_parent(&std::env::args().nth(1).unwrap()),
        _ => {}
    }
    let tests: [(&str, fn()); 9] = [
        ("a_device_ordinal_is_accepted", a_device_ordinal_is_accepted),
        ("noise_stays_off_the_protocol", noise_stays_off_the_protocol),
        (
            "eof_during_a_run_exits_0_within_a_second",
            eof_during_a_run_exits_0_within_a_second,
        ),
        (
            "violations_and_truncation_exit_2_with_a_message",
            violations_and_truncation_exit_2_with_a_message,
        ),
        ("version_is_printed", version_is_printed),
        ("bad_arguments_exit_2", bad_arguments_exit_2),
        (
            "a_model_that_cannot_load_is_one_error_line_and_exit_4",
            a_model_that_cannot_load_is_one_error_line_and_exit_4,
        ),
        (
            "eof_during_the_model_load_exits_0_within_a_second",
            eof_during_the_model_load_exits_0_within_a_second,
        ),
        (
            "the_helper_dies_with_its_parent",
            the_helper_dies_with_its_parent,
        ),
    ];
    for (name, test) in tests {
        test();
        println!("test {name} ... ok");
    }
}
