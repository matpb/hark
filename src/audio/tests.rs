use super::*;

fn sine(amp: f32, secs: usize) -> Vec<f32> {
    (0..secs * SAMPLE_RATE as usize)
        .map(|i| amp * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / SAMPLE_RATE as f32).sin())
        .collect()
}

fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |m, v| m.max(v.abs()))
}

#[test]
fn level_keeps_length_and_zeros() {
    let a = sine(0.3, 1);
    assert_eq!(level_for_vad(&a[..12345]).len(), 12345);
    assert!(level_for_vad(&[]).is_empty());
    assert!(level_for_vad(&[0.0; 50_000]).iter().all(|&v| v == 0.0));
}

#[test]
fn level_caps_quiet_sine_at_10x() {
    let out = level_for_vad(&sine(0.01, 3));
    let p = peak(&out[16_000..32_000]);
    assert!((0.09..=0.105).contains(&p), "{p}");
}

#[test]
fn level_brings_loud_sine_to_about_095() {
    let out = level_for_vad(&sine(0.5, 3));
    let p = peak(&out[16_000..32_000]);
    assert!((0.9..=0.96).contains(&p), "{p}");
}

#[test]
fn level_output_is_finite_and_bounded() {
    let mut a = sine(2.0, 1);
    a[10] = f32::NAN;
    a[20] = f32::INFINITY;
    let out = level_for_vad(&a);
    assert!(
        out.iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
    );
}

#[test]
fn level_lifts_quiet_tail_after_loud_head() {
    let mut a = sine(0.8, 2);
    a.extend(sine(0.06, 4));
    let out = level_for_vad(&a);
    let p = peak(&out[4 * 16_000..]);
    assert!(p >= 0.5, "{p}");
}

fn wav(rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut buf = Cursor::new(Vec::new());
    let mut w = hound::WavWriter::new(&mut buf, spec).unwrap();
    for s in samples {
        w.write_sample(*s).unwrap();
    }
    w.finalize().unwrap();
    buf.into_inner()
}

#[test]
fn garbage_body_is_rejected_without_panic() {
    assert_eq!(
        decode_wav(b"not audio at all"),
        Err(AudioError::Unsupported)
    );
    assert_eq!(decode_wav(b""), Err(AudioError::Unsupported));
    assert!(decode_wav(b"RIFF\0\0\0\0WAVEjunkjunkjunk").is_err());
    let mut truncated = wav(16_000, 1, &[1, 2, 3, 4]);
    truncated.truncate(30);
    let _ = decode_wav(&truncated);
}

#[test]
fn stereo_16k_is_downmixed() {
    let out = decode_wav(&wav(16_000, 2, &[16384, -16384, 8192, 8192])).unwrap();
    assert_eq!(out.len(), 2);
    assert!(out[0].abs() < 1e-6);
    assert!((out[1] - 0.25).abs() < 1e-6);
}

#[test]
fn mono_16k_scales_to_unit_range() {
    let out = decode_wav(&wav(16_000, 1, &[i16::MIN, 0, 16384])).unwrap();
    assert_eq!(out, vec![-1.0, 0.0, 0.5]);
}

#[test]
fn wrong_sample_rate_is_rejected() {
    assert_eq!(
        decode_wav(&wav(44_100, 1, &[0, 0])),
        Err(AudioError::SampleRate(44_100))
    );
}

fn limits() -> DecodeLimits {
    DecodeLimits {
        ffmpeg_timeout: Duration::from_secs(30),
        max_secs: 1800,
    }
}

#[test]
fn wav_44k_stereo_decodes_through_ffmpeg() {
    crate::require::ffmpeg();
    let frames = 44_100usize;
    let mut samples = Vec::new();
    for i in 0..frames {
        let v = ((i as f32 / 44_100.0 * 440.0 * std::f32::consts::TAU).sin() * 8000.0) as i16;
        samples.push(v);
        samples.push(v);
    }
    let out = decode(&wav(44_100, 2, &samples), &limits()).unwrap();
    assert!((out.len() as i64 - 16_000).abs() < 400, "len {}", out.len());
    assert!(out.iter().any(|v| v.abs() > 0.1));
}

#[test]
fn an_ffmpeg_timeout_past_the_clock_is_never_reached() {
    crate::require::ffmpeg();
    let unlimited = DecodeLimits {
        ffmpeg_timeout: Duration::from_secs(u64::MAX),
        max_secs: 1800,
    };
    let out = decode(&wav(44_100, 1, &vec![0i16; 44_100]), &unlimited).unwrap();
    assert!((out.len() as i64 - 16_000).abs() < 400, "len {}", out.len());
}

#[test]
fn garbage_is_invalid_audio() {
    crate::require::ffmpeg();
    let err = decode(b"definitely not audio", &limits()).unwrap_err();
    assert!(matches!(err, AudioError::Decode(_)), "{err:?}");
}

#[cfg(unix)]
#[test]
fn temp_file_is_private_and_removed_on_drop() {
    use std::os::unix::fs::MetadataExt;
    let tmp = TempFile::create(b"x").unwrap();
    let path = tmp.0.clone();
    assert_eq!(std::fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
    drop(tmp);
    assert!(!path.exists());
}

#[test]
fn empty_and_too_long_are_refused() {
    crate::require::ffmpeg();
    assert!(matches!(
        decode(&wav(16_000, 1, &[]), &limits()),
        Err(AudioError::Decode(_))
    ));
    let short = DecodeLimits {
        ffmpeg_timeout: Duration::from_secs(30),
        max_secs: 1,
    };
    assert_eq!(
        decode(&wav(16_000, 1, &vec![0i16; 40_000]), &short),
        Err(AudioError::TooLong(1))
    );
    assert_eq!(
        decode(&wav(44_100, 1, &vec![0i16; 44_100 * 5]), &short),
        Err(AudioError::TooLong(1))
    );
}

#[cfg(target_os = "linux")]
#[test]
fn upload_dir_is_private() {
    use std::os::unix::fs::MetadataExt;
    let mode = std::fs::metadata(upload_dir().unwrap()).unwrap().mode() & 0o777;
    assert_eq!(mode, 0o700);
}

#[test]
fn float_wav_decodes() {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut buf = Cursor::new(Vec::new());
    let mut w = hound::WavWriter::new(&mut buf, spec).unwrap();
    w.write_sample(0.5f32).unwrap();
    w.finalize().unwrap();
    assert_eq!(decode_wav(&buf.into_inner()).unwrap(), vec![0.5]);
}

const JFK: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/jfk.wav");

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("hark-audio-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn encode(ext: &str, codec: &[&str]) -> Vec<u8> {
    let d = scratch(ext);
    let out = d.join(format!("jfk.{ext}"));
    let st = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-y", "-i", JFK])
        .args(codec)
        .arg(&out)
        .status()
        .unwrap();
    assert!(st.success(), "ffmpeg could not make {ext}");
    let bytes = std::fs::read(&out).unwrap();
    let _ = std::fs::remove_dir_all(&d);
    bytes
}

#[test]
fn common_containers_still_decode_under_the_format_whitelist() {
    crate::require::ffmpeg();
    for (ext, codec) in [
        ("mp3", &["-c:a", "libmp3lame"][..]),
        ("m4a", &["-c:a", "aac"]),
        ("ogg", &["-c:a", "libopus"]),
        ("flac", &["-c:a", "flac"]),
        ("webm", &["-c:a", "libopus"]),
    ] {
        let out = decode(&encode(ext, codec), &limits()).unwrap_or_else(|e| panic!("{ext}: {e}"));
        let secs = out.len() as f64 / 16_000.0;
        assert!((secs - 11.0).abs() < 0.5, "{ext}: {secs} s");
        assert!(out.iter().any(|v| v.abs() > 0.05), "{ext}: silent");
    }
}

#[test]
fn playlist_uploads_cannot_read_local_files() {
    crate::require::ffmpeg();
    let d = scratch("playlist");
    let wav_path = d.join("secret.wav");
    std::fs::copy(JFK, &wav_path).unwrap();
    let m3u8 = b"#EXTM3U\n#EXTINF:1,\nfile:///etc/hostname\n".to_vec();
    let hls = format!(
        "#EXTM3U\n#EXT-X-TARGETDURATION:11\n#EXTINF:11,\n{}\n#EXT-X-ENDLIST\n",
        wav_path.display()
    );
    let concat = format!("ffconcat version 1.0\nfile {}\n", wav_path.display());
    for (name, body) in [
        ("m3u8", m3u8),
        ("hls-local-wav", hls.into_bytes()),
        ("ffconcat", concat.into_bytes()),
    ] {
        let err = decode(&body, &limits()).unwrap_err();
        let AudioError::Decode(msg) = &err else {
            panic!("{name}: {err:?}");
        };
        assert!(!msg.contains(wav_path.to_str().unwrap()), "{name}: {msg}");
        assert!(!msg.contains(".upload"), "{name}: {msg}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn ffmpeg_errors_name_the_upload_not_the_temp_path() {
    crate::require::ffmpeg();
    let tmp = TempFile::create(b"not media").unwrap();
    let err = run_ffmpeg(&tmp.0, &limits(), &AtomicBool::new(false))
        .unwrap_err()
        .to_string();
    assert!(!err.contains(tmp.0.to_str().unwrap()), "{err}");
    assert!(!err.contains("hark"), "{err}");
}

#[test]
fn a_cancel_flag_kills_a_running_ffmpeg_promptly() {
    crate::require::ffmpeg();
    let d = scratch("cancel");
    let long = d.join("long.wav");
    let st = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
        .args(["sine=frequency=300:duration=14400:sample_rate=8000"])
        .args(["-ac", "1"])
        .arg(&long)
        .status()
        .unwrap();
    assert!(st.success());
    let cancel = Arc::new(AtomicBool::new(false));
    let flag = cancel.clone();
    let setter = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        flag.store(true, Ordering::SeqCst);
    });
    let started = Instant::now();
    let r = decode_file(
        &long,
        &DecodeLimits {
            ffmpeg_timeout: Duration::from_secs(600),
            max_secs: 24 * 3600,
        },
        &cancel,
    );
    setter.join().unwrap();
    assert_eq!(r, Err(AudioError::Cancelled));
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "{:?}",
        started.elapsed()
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// `<root>/<dir>/ffmpeg`, an empty file with `mode`.
#[cfg(unix)]
fn program(root: &Path, dir: &str, mode: u32) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(root.join(dir)).unwrap();
    let file = root.join(dir).join("ffmpeg");
    std::fs::write(&file, "").unwrap();
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(mode)).unwrap();
    file
}

#[cfg(unix)]
fn path_of(dirs: &[&Path]) -> std::ffi::OsString {
    std::env::join_paths(dirs).unwrap()
}

#[cfg(unix)]
#[test]
fn ffmpeg_is_taken_from_path_first_then_from_the_candidates() {
    let root = scratch("find");
    let first = program(&root, "first", 0o755);
    let second = program(&root, "second", 0o755);
    let extra = program(&root, "extra", 0o755);
    let empty = root.join("empty");
    let both = path_of(&[&empty, first.parent().unwrap(), second.parent().unwrap()]);
    let found = find_ffmpeg(Some(&both), std::slice::from_ref(&extra));
    assert_eq!(found, Some(first));

    let without = path_of(&[&empty]);
    let candidates = [root.join("gone/ffmpeg"), extra.clone(), second];
    assert_eq!(
        find_ffmpeg(Some(&without), &candidates),
        Some(extra.clone())
    );
    assert_eq!(find_ffmpeg(None, &candidates), Some(extra));
    let _ = std::fs::remove_dir_all(root);
}

#[cfg(unix)]
#[test]
fn a_plain_file_or_a_directory_named_ffmpeg_is_skipped() {
    let root = scratch("skip");
    let plain = program(&root, "plain", 0o644);
    let folder = root.join("folder/ffmpeg");
    std::fs::create_dir_all(&folder).unwrap();
    let good = program(&root, "good", 0o755);
    let bad = path_of(&[plain.parent().unwrap(), folder.parent().unwrap()]);
    let all = path_of(&[
        plain.parent().unwrap(),
        folder.parent().unwrap(),
        good.parent().unwrap(),
    ]);
    assert_eq!(find_ffmpeg(Some(&all), &[]), Some(good.clone()));
    let candidates = [plain, folder];
    assert_eq!(find_ffmpeg(Some(&bad), &candidates), None);
    let [plain, folder] = candidates;
    let candidates = [plain, folder, good.clone()];
    assert_eq!(find_ffmpeg(Some(&bad), &candidates), Some(good));
    let _ = std::fs::remove_dir_all(root);
}

#[cfg(unix)]
#[test]
fn an_ffmpeg_installed_after_a_failed_search_is_found() {
    let root = scratch("later");
    let path = path_of(&[&root.join("bin")]);
    let candidates = [root.join("opt/ffmpeg")];
    assert_eq!(find_ffmpeg(Some(&path), &candidates), None);
    assert_eq!(find_ffmpeg(None, &[]), None);
    let installed = program(&root, "opt", 0o755);
    assert_eq!(find_ffmpeg(Some(&path), &candidates), Some(installed));
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn format_whitelist_names_are_all_real_demuxer_aliases() {
    crate::require::ffmpeg();
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-demuxers"])
        .output()
        .unwrap();
    let listing = String::from_utf8_lossy(&out.stdout);
    let known: std::collections::HashSet<&str> = listing
        .lines()
        .skip(4)
        .filter_map(|l| l.split_whitespace().nth(1))
        .flat_map(|n| n.split(','))
        .collect();
    for name in FORMAT_WHITELIST.split(',') {
        assert!(known.contains(name), "{name} is not an ffmpeg demuxer");
    }
}
