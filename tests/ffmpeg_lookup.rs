//! The decoder is looked up on every call. One test only: it rewrites PATH.

#![cfg(target_os = "linux")]

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::Duration;

use hark::audio::{AudioError, DecodeLimits, decode, ffmpeg_program};

/// One second at 8 kHz, which only ffmpeg decodes.
fn wav_8k() -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 8_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut buf = Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(&mut buf, spec).unwrap();
    for _ in 0..8_000 {
        writer.write_sample(0i16).unwrap();
    }
    writer.finalize().unwrap();
    buf.into_inner()
}

#[test]
fn a_missing_ffmpeg_is_reported_without_a_path_and_found_once_installed() {
    let real = ffmpeg_program();
    assert!(real.is_absolute(), "this test needs ffmpeg on PATH");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("ffmpeg-lookup-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // SAFETY: the only test of this binary, so no other thread reads the environment.
    unsafe { std::env::set_var("PATH", &dir) };
    let limits = DecodeLimits {
        ffmpeg_timeout: Duration::from_secs(30),
        max_secs: 60,
    };

    assert_eq!(ffmpeg_program(), PathBuf::from("ffmpeg"));
    let err = decode(&wav_8k(), &limits).unwrap_err();
    let why = "No such file or directory (os error 2)";
    assert_eq!(err, AudioError::FfmpegMissing(why.into()));
    assert_eq!(err.to_string(), format!("ffmpeg is not available: {why}"));

    std::os::unix::fs::symlink(&real, dir.join("ffmpeg")).unwrap();
    assert_eq!(ffmpeg_program(), dir.join("ffmpeg"));
    let samples = decode(&wav_8k(), &limits).unwrap();
    assert!(
        (samples.len() as i64 - 16_000).abs() < 400,
        "{}",
        samples.len()
    );
    let _ = std::fs::remove_dir_all(dir);
}
