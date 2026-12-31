//! The protocol loop driven in process through a fake engine.

use std::io::{BufReader, Read, Write};
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use asr_helper::{
    CancelFlag, Engine, MAX_SAMPLES, Outcome, Output, Segment, Word, find_device, hello_line,
    outcome, reply_line, serve, startup_error_line,
};
use transcribe_cpp::{Error, Transcript};

const WAIT: Duration = Duration::from_secs(10);

struct Fake<F>(F);

impl<F: FnMut(&[f32], Option<&str>, &CancelFlag) -> Outcome> Engine for Fake<F> {
    fn run(&mut self, pcm: &[f32], language: Option<&str>, cancel: &CancelFlag) -> Outcome {
        (self.0)(pcm, language, cancel)
    }
}

/// Yields the chunks sent to it; a rendezvous send returns once earlier chunks were processed.
struct ChunkReader {
    chunks: Receiver<Vec<u8>>,
    pending: Vec<u8>,
}

impl Read for ChunkReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        while self.pending.is_empty() {
            match self.chunks.recv() {
                Ok(chunk) => self.pending = chunk,
                Err(_) => return Ok(0),
            }
        }
        let n = buf.len().min(self.pending.len());
        buf[..n].copy_from_slice(&self.pending[..n]);
        self.pending.drain(..n);
        Ok(n)
    }
}

struct LineWriter {
    lines: Sender<String>,
    pending: Vec<u8>,
}

impl Write for LineWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        for &byte in buf {
            if byte == b'\n' {
                let line = String::from_utf8(std::mem::take(&mut self.pending)).unwrap();
                let _ = self.lines.send(line);
            } else {
                self.pending.push(byte);
            }
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct Host {
    input: SyncSender<Vec<u8>>,
    replies: Receiver<String>,
    server: JoinHandle<i32>,
}

impl Host {
    fn start<F>(run: F) -> Host
    where
        F: FnMut(&[f32], Option<&str>, &CancelFlag) -> Outcome + Send + 'static,
    {
        let (input, chunks) = sync_channel(0);
        let (lines, replies) = channel();
        let server = thread::spawn(move || {
            let reader = BufReader::new(ChunkReader {
                chunks,
                pending: Vec::new(),
            });
            let writer = LineWriter {
                lines,
                pending: Vec::new(),
            };
            serve(reader, writer, Fake(run))
        });
        Host {
            input,
            replies,
            server,
        }
    }

    fn send(&self, bytes: impl Into<Vec<u8>>) {
        self.input
            .send(bytes.into())
            .expect("server stopped reading");
    }

    /// Returns once everything sent before has been processed.
    fn sync(&self) {
        self.send(Vec::new());
    }

    fn run(&self, id: u64, pcm: &[f32]) {
        self.send(run_bytes(id, pcm, r#""en""#));
    }

    fn cancel(&self, id: u64) {
        self.send(format!("{{\"op\":\"cancel\",\"id\":{id}}}\n"));
    }

    fn reply(&self) -> String {
        self.replies.recv_timeout(WAIT).expect("no reply")
    }

    /// Closes stdin and returns the exit code and the replies not yet read.
    fn close(self) -> (i32, Vec<String>) {
        drop(self.input);
        let code = self.server.join().unwrap();
        (code, self.replies.try_iter().collect())
    }

    /// The exit code of a server that stops on its own, stdin still open.
    fn exit_code(self) -> i32 {
        let deadline = Instant::now() + WAIT;
        while !self.server.is_finished() {
            assert!(Instant::now() < deadline, "server did not stop");
            thread::sleep(Duration::from_millis(5));
        }
        self.server.join().unwrap()
    }
}

fn run_bytes(id: u64, pcm: &[f32], language: &str) -> Vec<u8> {
    let mut bytes = format!(
        "{{\"op\":\"run\",\"id\":{id},\"samples\":{},\"language\":{language}}}\n",
        pcm.len()
    )
    .into_bytes();
    bytes.extend(pcm.iter().flat_map(|s| s.to_le_bytes()));
    bytes
}

fn done(text: &str) -> Outcome {
    Outcome::Done(Output {
        text: text.to_string(),
        truncated: false,
        segments: Vec::new(),
    })
}

fn done_line(id: u64, text: &str) -> String {
    format!(
        r#"{{"type":"result","id":{id},"text":"{text}","truncated":false,"segments":[],"run_ms":"#
    )
}

/// Splits a result line at run_ms, checking that the value is an integer.
fn without_run_ms(line: &str) -> String {
    let at = line.find(r#""run_ms":"#).expect("no run_ms") + r#""run_ms":"#.len();
    let number = line[at..].strip_suffix('}').expect("run_ms is not last");
    number.parse::<u64>().expect("run_ms is not an integer");
    line[..at].to_string()
}

fn example() -> Outcome {
    Outcome::Done(Output {
        text: "And so, my fellow Americans.".into(),
        truncated: false,
        segments: vec![Segment {
            start: 0.0,
            end: 11.0,
            text: "And so, my fellow Americans.".into(),
            words: vec![Word {
                word: "And".into(),
                start: 0.32,
                end: 0.58,
            }],
        }],
    })
}

const EXAMPLE: &str = r#"{"type":"result","id":7,"text":"And so, my fellow Americans.","truncated":false,"segments":[{"start":0.0,"end":11.0,"text":"And so, my fellow Americans.","words":[{"word":"And","start":0.32,"end":0.58}]}],"run_ms":153}"#;

#[test]
fn result_line_matches_the_example_byte_for_byte() {
    assert_eq!(reply_line(7, &example(), 153), EXAMPLE);
    let host = Host::start(|_, _, _| example());
    host.run(7, &[0.0; 4]);
    let line = host.reply();
    assert_eq!(without_run_ms(&line), EXAMPLE.strip_suffix("153}").unwrap());
    assert_eq!(host.close(), (0, vec![]));
}

#[test]
fn result_line_lists_every_segment_and_word_and_escapes_strings() {
    let word = |w: &str, start, end| Word {
        word: w.into(),
        start,
        end,
    };
    let out = Outcome::Done(Output {
        text: "a \"b\"\n\u{e9}".into(),
        truncated: true,
        segments: vec![
            Segment {
                start: 0.0,
                end: 1.5,
                text: "a\\".into(),
                words: vec![word("a", 0.0, 0.5), word("b", 0.5, 1.5)],
            },
            Segment {
                start: 1.5,
                end: 600.0,
                text: "c".into(),
                words: vec![],
            },
        ],
    });
    assert_eq!(
        reply_line(0, &out, 0),
        "{\"type\":\"result\",\"id\":0,\"text\":\"a \\\"b\\\"\\n\u{e9}\",\"truncated\":true,\"segments\":[\
         {\"start\":0.0,\"end\":1.5,\"text\":\"a\\\\\",\"words\":[{\"word\":\"a\",\"start\":0.0,\"end\":0.5},{\"word\":\"b\",\"start\":0.5,\"end\":1.5}]},\
         {\"start\":1.5,\"end\":600.0,\"text\":\"c\",\"words\":[]}],\"run_ms\":0}"
    );
}

#[test]
fn engine_gets_the_samples_and_the_language() {
    let (seen, calls) = channel();
    let host = Host::start(move |pcm, language, _| {
        seen.send((pcm.to_vec(), language.map(str::to_owned)))
            .unwrap();
        done("")
    });
    host.send(run_bytes(1, &[0.25, -1.0, 1.5], r#""fr""#));
    host.reply();
    host.send(run_bytes(2, &[0.5], "null"));
    host.reply();
    let mut absent = b"{\"op\":\"run\",\"id\":3,\"samples\":1}\n".to_vec();
    absent.extend(0.5f32.to_le_bytes());
    host.send(absent);
    host.reply();
    assert_eq!(
        calls.try_iter().collect::<Vec<_>>(),
        vec![
            (vec![0.25, -1.0, 1.5], Some("fr".to_string())),
            (vec![0.5], None),
            (vec![0.5], None),
        ]
    );
}

#[test]
fn payload_split_over_many_reads_is_reassembled() {
    let (seen, calls) = channel();
    let host = Host::start(move |pcm, _, _| {
        seen.send(pcm.to_vec()).unwrap();
        done("")
    });
    let pcm: Vec<f32> = (0..5000).map(|i| i as f32).collect();
    for chunk in run_bytes(1, &pcm, "null").chunks(7) {
        host.send(chunk);
    }
    host.reply();
    assert_eq!(calls.recv().unwrap(), pcm);
}

#[test]
fn non_finite_samples_become_zero() {
    let (seen, calls) = channel();
    let host = Host::start(move |pcm, _, _| {
        seen.send(pcm.to_vec()).unwrap();
        done("")
    });
    host.run(1, &[f32::NAN, 0.5, f32::INFINITY, f32::NEG_INFINITY, -2.0]);
    host.reply();
    assert_eq!(calls.recv().unwrap(), vec![0.0, 0.5, 0.0, 0.0, -2.0]);
}

/// Waits for the flag as a run polling between decode steps does.
fn run_until_cancelled(cancel: &CancelFlag) -> Outcome {
    let deadline = Instant::now() + WAIT;
    while !cancel.is_cancelled() {
        if Instant::now() > deadline {
            return done("never cancelled");
        }
        thread::sleep(Duration::from_millis(2));
    }
    Outcome::Cancelled
}

/// A fake that starts its run only when the test releases it, then checks the flag once.
fn gated() -> (Sender<()>, Host) {
    let (release, gate) = channel::<()>();
    let host = Host::start(move |_, _, cancel| {
        gate.recv_timeout(WAIT).unwrap();
        if cancel.is_cancelled() {
            Outcome::Cancelled
        } else {
            done("finished")
        }
    });
    (release, host)
}

#[test]
fn cancel_during_a_run() {
    let (started, running) = channel();
    let host = Host::start(move |_, _, cancel| {
        started.send(()).unwrap();
        run_until_cancelled(cancel)
    });
    host.run(7, &[0.0]);
    running.recv_timeout(WAIT).unwrap();
    host.cancel(7);
    assert_eq!(host.reply(), r#"{"type":"cancelled","id":7}"#);
    assert_eq!(host.close(), (0, vec![]));
}

#[test]
fn cancel_before_the_run_starts_still_cancels() {
    let (release, host) = gated();
    host.run(7, &[0.0]);
    host.cancel(7);
    host.sync();
    release.send(()).unwrap();
    assert_eq!(host.reply(), r#"{"type":"cancelled","id":7}"#);
}

#[test]
fn cancel_for_another_id_is_ignored() {
    let (release, host) = gated();
    host.run(7, &[0.0]);
    host.cancel(8);
    host.cancel(6);
    host.sync();
    release.send(()).unwrap();
    assert_eq!(without_run_ms(&host.reply()), done_line(7, "finished"));
}

#[test]
fn each_run_has_a_fresh_flag() {
    let (release, host) = gated();
    host.run(7, &[0.0]);
    host.cancel(7);
    host.sync();
    release.send(()).unwrap();
    assert_eq!(host.reply(), r#"{"type":"cancelled","id":7}"#);
    // A cancel for a run not yet announced, or already answered, is dropped.
    host.cancel(8);
    host.cancel(7);
    host.run(8, &[0.0]);
    host.sync();
    release.send(()).unwrap();
    assert_eq!(without_run_ms(&host.reply()), done_line(8, "finished"));
    host.run(7, &[0.0]);
    host.sync();
    release.send(()).unwrap();
    assert_eq!(without_run_ms(&host.reply()), done_line(7, "finished"));
}

#[test]
fn a_run_that_finishes_despite_a_cancel_is_a_result() {
    let (release, gate) = channel::<()>();
    let host = Host::start(move |_, _, _| {
        gate.recv_timeout(WAIT).unwrap();
        done("finished")
    });
    host.run(7, &[0.0]);
    host.cancel(7);
    host.sync();
    release.send(()).unwrap();
    assert_eq!(without_run_ms(&host.reply()), done_line(7, "finished"));
    assert_eq!(host.close(), (0, vec![]));
}

#[test]
fn a_failed_run_is_one_error_and_the_loop_goes_on() {
    let mut codes = ["unsupported_language", "invalid_audio", "failed"].into_iter();
    let host = Host::start(move |_, _, _| match codes.next() {
        Some(code) => Outcome::Failed {
            code,
            message: "say \"no\"".into(),
        },
        None => done("ok"),
    });
    for (id, code) in [
        (1, "unsupported_language"),
        (2, "invalid_audio"),
        (3, "failed"),
    ] {
        host.run(id, &[0.0]);
        assert_eq!(
            host.reply(),
            format!(r#"{{"type":"error","id":{id},"code":"{code}","message":"say \"no\""}}"#)
        );
    }
    host.run(4, &[0.0]);
    assert_eq!(without_run_ms(&host.reply()), done_line(4, "ok"));
    assert_eq!(host.close(), (0, vec![]));
}

#[test]
fn eof_without_a_run_is_code_0() {
    let host = Host::start(|_, _, _| done(""));
    assert_eq!(host.close(), (0, vec![]));
}

#[test]
fn eof_during_a_run_returns_at_once_without_a_reply() {
    let (started, running) = channel();
    let host = Host::start(move |_, _, _| {
        started.send(()).unwrap();
        thread::sleep(Duration::from_secs(60));
        done("late")
    });
    host.run(1, &[0.0]);
    running.recv_timeout(WAIT).unwrap();
    let start = Instant::now();
    assert_eq!(host.close(), (0, vec![]));
    assert!(start.elapsed() < Duration::from_secs(1));
}

struct DropProbe(Sender<()>);

impl Engine for DropProbe {
    fn run(&mut self, _: &[f32], _: Option<&str>, _: &CancelFlag) -> Outcome {
        done("")
    }
}

impl Drop for DropProbe {
    fn drop(&mut self) {
        let _ = self.0.send(());
    }
}

#[test]
fn the_engine_is_not_freed_when_serving_ends() {
    let (dropped, drops) = channel();
    let code = serve(&b""[..], std::io::sink(), DropProbe(dropped));
    assert_eq!(code, 0);
    // The sender stays alive inside the engine, so nothing arrives.
    assert_eq!(
        drops.recv_timeout(Duration::from_millis(300)),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
    );
}

fn violation(input: &[u8]) -> i32 {
    let host = Host::start(|_, _, _| panic!("a violation reached the engine"));
    host.send(input);
    host.exit_code()
}

#[test]
fn zero_and_oversized_samples_are_violations() {
    assert_eq!(MAX_SAMPLES, 9_600_000);
    for samples in ["0", "9600001", "18446744073709551615", "1e30", "-1", "1.5"] {
        let header =
            format!("{{\"op\":\"run\",\"id\":1,\"samples\":{samples},\"language\":null}}\n");
        assert_eq!(violation(header.as_bytes()), 2, "samples {samples}");
    }
}

#[test]
fn the_largest_run_is_accepted() {
    let (seen, calls) = channel();
    let host = Host::start(move |pcm, _, _| {
        seen.send(pcm.len()).unwrap();
        done("")
    });
    host.run(1, &vec![0.0; 9_600_000]);
    host.reply();
    assert_eq!(calls.recv().unwrap(), 9_600_000);
}

#[test]
fn unparsable_headers_and_unknown_ops_are_violations() {
    let deep = format!("{}\n", "[".repeat(100_000));
    for header in [
        "\n",
        "nonsense\n",
        "[]\n",
        "{}\n",
        "{\"op\":\"stop\",\"id\":1}\n",
        "{\"op\":\"cancel\"}\n",
        "{\"op\":\"cancel\",\"id\":\"1\"}\n",
        "{\"op\":\"run\",\"samples\":1}\n",
        "{\"op\":\"run\",\"id\":1}\n",
        "{\"op\":\"run\",\"id\":1,\"samples\":1,\"language\":5}\n",
        deep.as_str(),
    ] {
        assert_eq!(violation(header.as_bytes()), 2, "header {:.60?}", header);
    }
}

#[test]
fn a_second_run_before_the_reply_is_a_violation() {
    let host = Host::start(|_, _, _| {
        thread::sleep(Duration::from_secs(60));
        done("")
    });
    host.run(1, &[0.0]);
    host.send("{\"op\":\"run\",\"id\":2,\"samples\":1,\"language\":null}\n");
    assert_eq!(host.exit_code(), 2);
}

#[test]
fn eof_inside_a_payload_or_header_is_code_2() {
    for input in [
        &b"{\"op\":\"run\",\"id\":1,\"samples\":2}\n\0\0\0\0\0"[..],
        &b"{\"op\":\"run\",\"id\":1,\"samples\":2}\n"[..],
        &b"{\"op\":\"cancel\",\"id\":1}"[..],
    ] {
        let host = Host::start(|_, _, _| done(""));
        host.send(input);
        assert_eq!(host.close(), (2, vec![]));
    }
}

fn transcript() -> Transcript {
    let segment = |t0_ms, t1_ms, first_word, n_words, text: &str| transcribe_cpp::Segment {
        t0_ms,
        t1_ms,
        first_word,
        n_words,
        text: text.into(),
        ..Default::default()
    };
    let word = |t0_ms, t1_ms, text: &str| transcribe_cpp::Word {
        t0_ms,
        t1_ms,
        text: text.into(),
        ..Default::default()
    };
    Transcript {
        text: " One two. Three. ".into(),
        segments: vec![
            segment(0, 1500, 0, 2, " One two. "),
            segment(1500, 2000, 2, 0, "uh"),
            segment(2000, 35010, 2, 1, "Three."),
        ],
        words: vec![
            word(320, 580, " One"),
            word(600, 1010, "two. "),
            word(2010, 2900, "Three."),
        ],
        ..Default::default()
    }
}

fn converted(truncated: bool) -> Outcome {
    let word = |w: &str, start, end| Word {
        word: w.into(),
        start,
        end,
    };
    Outcome::Done(Output {
        text: "One two. Three.".into(),
        truncated,
        segments: vec![
            Segment {
                start: 0.0,
                end: 1.5,
                text: "One two.".into(),
                words: vec![word("One", 0.32, 0.58), word("two.", 0.6, 1.01)],
            },
            Segment {
                start: 1.5,
                end: 2.0,
                text: "uh".into(),
                words: vec![],
            },
            Segment {
                start: 2.0,
                end: 35.01,
                text: "Three.".into(),
                words: vec![word("Three.", 2.01, 2.9)],
            },
        ],
    })
}

fn languages() -> Vec<String> {
    vec!["en".into(), "fr".into()]
}

fn map(result: transcribe_cpp::Result<Transcript>, language: Option<&str>) -> Outcome {
    outcome(result, false, language, &languages())
}

#[test]
fn words_follow_their_segment_and_times_are_seconds() {
    assert_eq!(map(Ok(transcript()), Some("en")), converted(false));
    assert_eq!(map(Ok(Transcript::default()), None), done(""));
}

#[test]
fn a_truncated_run_is_a_result_with_the_partial_text() {
    let partial = || Some(Box::new(transcript()));
    assert_eq!(
        outcome(Ok(transcript()), true, None, &languages()),
        converted(true)
    );
    let cap = Error::OutputTruncated {
        message: "cap".into(),
        partial: partial(),
    };
    assert_eq!(map(Err(cap), None), converted(true));
    let repeat = Error::OutputRepetition {
        message: "loop".into(),
        partial: partial(),
    };
    assert_eq!(map(Err(repeat), None), converted(true));
}

#[test]
fn an_aborted_run_is_cancelled_even_with_a_partial() {
    let aborted = Error::Aborted {
        message: "run".into(),
        partial: Some(Box::new(transcript())),
    };
    assert_eq!(map(Err(aborted), None), Outcome::Cancelled);
}

#[test]
fn library_errors_map_to_protocol_codes() {
    let failed = |code, message: &str| Outcome::Failed {
        code,
        message: message.into(),
    };
    let unsupported = || Err(Error::Unsupported("x".into()));
    assert_eq!(
        map(unsupported(), Some("sv")),
        failed("unsupported_language", "unsupported request: x")
    );
    assert_eq!(
        map(unsupported(), Some("en")),
        failed("failed", "unsupported request: x")
    );
    assert_eq!(
        map(unsupported(), None),
        failed("failed", "unsupported request: x")
    );
    assert_eq!(
        map(Err(Error::InvalidArgument("x".into())), None),
        failed("invalid_audio", "invalid argument: x")
    );
    assert_eq!(
        map(Err(Error::InputTooShort("x".into())), None),
        failed("invalid_audio", "input too short: x")
    );
    assert_eq!(
        map(Err(Error::InputTooLong("x".into())), None),
        failed("invalid_audio", "input too long: x")
    );
    assert_eq!(
        map(Err(Error::OutOfMemory("x".into())), None),
        failed("failed", "out of memory: x")
    );
    assert_eq!(
        map(Err(Error::Other("x".into())), Some("sv")),
        failed("failed", "x")
    );
}

#[test]
fn hello_and_start_up_error_lines() {
    assert_eq!(
        hello_line("NVIDIA GeForce RTX 5060 Ti", &languages(), 812, 140),
        r#"{"type":"hello","protocol":1,"device":"NVIDIA GeForce RTX 5060 Ti","languages":["en","fr"],"load_ms":812,"warm_ms":140}"#
    );
    assert_eq!(
        hello_line("cpu", &[], 0, 0),
        r#"{"type":"hello","protocol":1,"device":"cpu","languages":[],"load_ms":0,"warm_ms":0}"#
    );
    assert_eq!(
        startup_error_line("device_unavailable", "no \"x\""),
        r#"{"type":"error","code":"device_unavailable","message":"no \"x\""}"#
    );
}

#[test]
fn only_the_exact_vulkan_description_is_picked() {
    let devices = [
        ("cpu", "GPU A"),
        ("vulkan", "GPU A Ti"),
        ("cuda", "GPU A"),
        ("vulkan", "GPU A"),
        ("vulkan", "GPU A"),
    ];
    assert_eq!(find_device(devices, "GPU A", 0), Some(3));
    for wanted in ["GPU", "gpu a", "GPU A ", ""] {
        assert_eq!(find_device(devices, wanted, 0), None, "{wanted:?}");
    }
    assert_eq!(find_device([], "GPU A", 0), None);
}

#[test]
fn the_ordinal_counts_the_vulkan_devices_of_that_description() {
    let devices = [
        ("vulkan", "GPU A"),
        ("vulkan", "GPU B"),
        ("cuda", "GPU A"),
        ("vulkan", "GPU A"),
        ("vulkan", "GPU A"),
    ];
    for (ordinal, index) in [(0, Some(0)), (1, Some(3)), (2, Some(4)), (3, None)] {
        assert_eq!(find_device(devices, "GPU A", ordinal), index, "{ordinal}");
    }
    assert_eq!(find_device(devices, "GPU B", 0), Some(1));
    assert_eq!(find_device(devices, "GPU B", 1), None);
    assert_eq!(find_device(devices, "GPU A", usize::MAX), None);
}
