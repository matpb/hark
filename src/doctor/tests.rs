use super::*;

#[cfg(target_os = "linux")]
#[test]
fn a_cohere_default_needs_the_helper_and_the_model_file() {
    let missing = Path::new("/nonexistent/asr-helper");
    assert!(matches!(
        asr_helper_verdict(missing),
        Verdict::Fail(m) if m == "asr helper not found at /nonexistent/asr-helper; \
                install it there or set HARK_ASR_HELPER"
    ));
    let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    assert!(matches!(asr_helper_verdict(&here), Verdict::Ok(_)));

    let registry = Registry::new(Vec::new(), Default::default());
    let mut cfg = Config::default();
    cfg.engine.default_model = "cohere-transcribe-2".into();
    let rows = check_models(&cfg, &registry, false);
    assert!(rows.iter().any(|(name, _)| name == "asr helper"));
    assert!(rows.iter().any(|(_, v)| matches!(
        v,
        Verdict::Fail(m) if m.contains("cohere-transcribe-2")
    )));
    cfg.engine.default_model = "large-v3-turbo".into();
    let rows = check_models(&cfg, &registry, false);
    assert!(!rows.iter().any(|(name, _)| name == "asr helper"));
}

fn gpu(index: i32, name: &str, discrete: bool) -> GpuInfo {
    GpuInfo {
        index,
        name: name.into(),
        discrete,
    }
}

#[test]
fn auto_with_both_picks_discrete_and_is_ok() {
    let g = [gpu(0, "Intel", false), gpu(1, "NVIDIA", true)];
    assert!(matches!(
        device_verdict(Device::Auto, &g, true),
        Verdict::Ok(m) if m.contains("gpu:1") && m.contains("discrete")
    ));
}

#[test]
fn explicit_igpu_with_a_discrete_present_fails() {
    let g = [gpu(0, "Intel", false), gpu(1, "NVIDIA", true)];
    assert!(matches!(
        device_verdict(Device::Gpu(0), &g, true),
        Verdict::Fail(m) if m.contains("integrated")
    ));
}

#[test]
fn only_igpu_with_nvidia_smi_card_warns_with_the_libegl_fix() {
    let g = [gpu(0, "Intel", false)];
    assert!(matches!(
        device_verdict(Device::Auto, &g, true),
        Verdict::Warn(m) if m.contains("libEGL")
    ));
    assert!(matches!(
        device_verdict(Device::Auto, &g, false),
        Verdict::Ok(_)
    ));
}

#[test]
fn no_devices_and_cpu_and_bad_index() {
    assert!(matches!(
        device_verdict(Device::Auto, &[], true),
        Verdict::Warn(m) if m.contains("libEGL")
    ));
    assert!(matches!(
        device_verdict(Device::Auto, &[], false),
        Verdict::Warn(_)
    ));
    assert!(matches!(
        device_verdict(Device::Cpu, &[], false),
        Verdict::Ok(_)
    ));
    assert!(matches!(
        device_verdict(Device::Gpu(3), &[gpu(0, "A", true)], false),
        Verdict::Fail(_)
    ));
}

#[test]
fn port_verdicts() {
    let a = "127.0.0.1:8797";
    assert!(matches!(port_verdict(a, &PortState::Free), Verdict::Ok(_)));
    let ok = PortState::Hark {
        status: "ok".into(),
        version: "0.1.0".into(),
    };
    assert!(matches!(port_verdict(a, &ok), Verdict::Ok(m) if m.contains("0.1.0")));
    let deg = PortState::Hark {
        status: "degraded".into(),
        version: "0.1.0".into(),
    };
    assert!(matches!(port_verdict(a, &deg), Verdict::Warn(_)));
    assert!(matches!(
        port_verdict(a, &PortState::Other("nginx".into())),
        Verdict::Fail(m) if m.contains("nginx")
    ));
}

#[test]
fn port_probe_sees_free_and_foreign_listeners() {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    assert!(matches!(probe_port(addr), PortState::Other(_)));
    drop(l);
    assert_eq!(probe_port(addr), PortState::Free);
}

#[cfg(unix)]
#[test]
fn permission_verdicts_wrap_the_key_file_rules() {
    let p = Path::new("/k");
    assert!(matches!(permission_verdict(None, p), Verdict::Ok(_)));
    let problem = crate::auth::key_file_problem(p, true, 1, 1, 0o644);
    assert!(matches!(
        permission_verdict(problem, p),
        Verdict::Fail(m) if m.contains("0644")
    ));
}

#[test]
fn unit_verdicts() {
    let show = "LoadState=loaded\nUnitFileState=enabled\nActiveState=active\nSubState=running\n";
    let u = parse_unit_show(show);
    assert_eq!(u.sub_state, "running");
    assert!(matches!(unit_verdict(&u), Verdict::Ok(_)));
    let missing = parse_unit_show("LoadState=not-found\nUnitFileState=\nActiveState=inactive\n");
    assert!(matches!(unit_verdict(&missing), Verdict::Warn(_)));
    let off = UnitState {
        load_state: "loaded".into(),
        unit_file_state: "disabled".into(),
        active_state: "inactive".into(),
        sub_state: "dead".into(),
        private_tmp: false,
    };
    assert!(matches!(unit_verdict(&off), Verdict::Fail(_)));
    let not_enabled = UnitState {
        unit_file_state: "disabled".into(),
        active_state: "active".into(),
        ..off.clone()
    };
    assert!(matches!(unit_verdict(&not_enabled), Verdict::Fail(m) if m.contains("enable")));
    let failed = UnitState {
        unit_file_state: "enabled".into(),
        active_state: "failed".into(),
        sub_state: "failed".into(),
        ..off
    };
    assert!(matches!(unit_verdict(&failed), Verdict::Fail(_)));
}

#[test]
fn hash_verdicts_and_file_hashing() {
    let p = std::env::temp_dir().join(format!("hark-doctor-{}.bin", std::process::id()));
    std::fs::write(&p, b"abc").unwrap();
    let digest = sha256_file(&p, "t").unwrap();
    assert_eq!(
        digest,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert!(matches!(
        hash_verdict("m", &p, &digest, &digest),
        Verdict::Ok(_)
    ));
    assert!(matches!(
        hash_verdict("m", &p, &"0".repeat(64), &digest),
        Verdict::Fail(_)
    ));
    std::fs::remove_file(p).ok();
}

#[cfg(target_os = "linux")]
#[test]
fn path_roots_under_tmp_warn_only_when_the_unit_has_private_tmp() {
    let unit = |private_tmp: bool, load: &str| UnitState {
        load_state: load.into(),
        private_tmp,
        ..UnitState::default()
    };
    let roots = |r: &[&str]| r.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let v = path_roots_verdict(&roots(&["~", "/tmp/media"]), &unit(true, "loaded"));
    assert!(
        matches!(&v, Verdict::Warn(m) if m.contains("/tmp/media") && m.contains("PrivateTmp")),
        "{v:?}"
    );
    let v = path_roots_verdict(&roots(&["/var/tmp"]), &unit(true, "loaded"));
    assert!(matches!(v, Verdict::Warn(_)));
    let v = path_roots_verdict(&roots(&["/tmp/media"]), &unit(false, "loaded"));
    assert!(matches!(v, Verdict::Ok(_)), "no PrivateTmp, no problem");
    let v = path_roots_verdict(&roots(&["/tmp/media"]), &unit(true, "not-found"));
    assert!(matches!(v, Verdict::Ok(_)), "no unit installed");
    let v = path_roots_verdict(&roots(&["~", "/srv/audio", "/tmpx"]), &unit(true, "loaded"));
    assert!(matches!(v, Verdict::Ok(_)));
    let parsed = parse_unit_show("LoadState=loaded\nPrivateTmp=yes\n");
    assert!(parsed.private_tmp);
    assert!(!parse_unit_show("PrivateTmp=no\n").private_tmp);
}

#[test]
fn unit_show_ignores_unknown_lines() {
    let u = parse_unit_show("Foo=bar\nnoequals\nLoadState=loaded\n");
    assert_eq!(u.load_state, "loaded");
}

#[test]
fn helper_verdicts() {
    let p = Path::new("/h");
    let usage = HelperProbe::Exited {
        code: Some(2),
        error_code: Some("usage".into()),
        stderr_first_line: String::new(),
    };
    assert!(matches!(helper_verdict(p, &usage), Verdict::Ok(m) if m.contains("starts")));
    let loader = HelperProbe::Exited {
        code: Some(127),
        error_code: None,
        stderr_first_line: "libfoo.so: cannot open".into(),
    };
    assert!(matches!(
        helper_verdict(p, &loader),
        Verdict::Fail(m) if m.contains("exit 127") && m.contains("libfoo")
    ));
    let no_json = HelperProbe::Exited {
        code: Some(2),
        error_code: None,
        stderr_first_line: String::new(),
    };
    assert!(matches!(helper_verdict(p, &no_json), Verdict::Fail(_)));
    let signal = HelperProbe::Exited {
        code: None,
        error_code: None,
        stderr_first_line: String::new(),
    };
    assert!(matches!(helper_verdict(p, &signal), Verdict::Fail(m) if m.contains("signal")));
    assert!(matches!(
        helper_verdict(p, &HelperProbe::TimedOut),
        Verdict::Fail(m) if m.contains("10 s")
    ));
    assert!(matches!(
        helper_missing_verdict(p),
        Verdict::Fail(m) if m.contains("/h") && m.contains("release archive")
    ));
}

#[test]
fn model_verdicts_fail_for_diarizer_and_warn_for_voiceprints() {
    assert!(matches!(
        diar_model_verdict("nemotron3-diar", true),
        Verdict::Ok(_)
    ));
    assert!(matches!(
        diar_model_verdict("nemotron3-diar", false),
        Verdict::Fail(m) if m.contains("hark models pull nemotron3-diar")
    ));
    assert!(matches!(
        voiceprint_model_verdict("t", true),
        Verdict::Ok(_)
    ));
    assert!(matches!(
        voiceprint_model_verdict("t", false),
        Verdict::Warn(m) if m.contains("hark models pull t")
    ));
}

#[test]
fn disabled_diarization_is_one_ok_line() {
    let cfg = Config::default();
    let registry = Registry::from_config(&cfg);
    let lines = check_diarization(&cfg, &registry);
    assert_eq!(lines.len(), 1);
    assert!(matches!(&lines[0].1, Verdict::Ok(m) if m.contains("docs/diarization.md")));
}

#[test]
fn error_code_reads_the_first_json_line_only() {
    assert_eq!(
        error_code_of(b"{\"type\":\"error\",\"code\":\"usage\"}\nmore"),
        Some("usage".into())
    );
    assert_eq!(error_code_of(b"{\"type\":\"ready\"}"), None);
    assert_eq!(error_code_of(b"not json"), None);
    assert_eq!(first_line_cut("x".repeat(300).as_bytes()).len(), 200);
}

#[cfg(unix)]
#[test]
fn the_ffmpeg_line_shows_the_path_of_the_program() {
    crate::require::ffmpeg();
    let dir = std::env::temp_dir().join(format!("hark-ffmpeg-line-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // A link, not a written script: executing a file just written can hit "text file busy".
    let link = dir.join("ffmpeg");
    std::os::unix::fs::symlink(crate::audio::ffmpeg_program(), &link).unwrap();
    let out = run(&link, &["-hide_banner", "-version"]).unwrap();
    let version = out.lines().next().unwrap();
    assert!(version.starts_with("ffmpeg version "), "{version}");
    assert_eq!(
        ffmpeg_verdict(&link),
        Verdict::Ok(format!("{} ({version})", link.display()))
    );
    let gone = dir.join("gone/ffmpeg");
    assert_eq!(
        ffmpeg_verdict(&gone),
        Verdict::Fail(format!(
            "cannot run {}: No such file or directory (os error 2); install ffmpeg ({FFMPEG_HINT})",
            gone.display()
        ))
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[cfg(unix)]
#[test]
fn doctor_checks_the_ffmpeg_the_decoder_starts() {
    crate::require::ffmpeg();
    let program = crate::audio::ffmpeg_program();
    assert!(program.is_absolute(), "{}", program.display());
    let row = check_ffmpeg();
    let start = format!("{} (ffmpeg version ", program.display());
    assert!(
        matches!(&row, Verdict::Ok(m) if m.starts_with(&start)),
        "{row:?}"
    );
}

#[cfg(unix)]
#[test]
fn probe_runs_a_script_and_kills_a_hanging_one() {
    let dir = std::env::temp_dir().join(format!("hark-probe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // Links to a committed script: a script written here could still be open for writing in a
    // process another test just forked, and running it would fail with "Text file busy".
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/fake-probe-helper.sh"
    );
    let link = |name: &str| {
        let p = dir.join(name);
        std::os::unix::fs::symlink(fixture, &p).unwrap();
        p
    };
    let limit = Duration::from_secs(30);
    let good = link("good");
    let probe = probe_helper(&good, limit);
    assert!(
        matches!(&probe, HelperProbe::Exited { code: Some(2), error_code: Some(c), .. } if c == "usage")
    );
    assert!(matches!(helper_verdict(&good, &probe), Verdict::Ok(_)));
    assert!(matches!(
        probe_helper(&link("bad"), limit),
        HelperProbe::Exited { code: Some(127), stderr_first_line, .. } if stderr_first_line == "loader broke"
    ));
    assert_eq!(
        probe_helper(&link("hang"), Duration::from_millis(300)),
        HelperProbe::TimedOut
    );
    assert!(matches!(
        probe_helper(&dir.join("nope"), Duration::from_secs(1)),
        HelperProbe::CannotStart(_)
    ));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_default_model_state_row_warns_unless_ready_or_loading() {
    use serde_json::json;
    let row = |state: &str, message: Option<&str>, last: serde_json::Value| {
        default_model_state_verdict(&json!({
            "default_model_state": {"state": state, "message": message},
            "cohere": {"last_failure": last},
        }))
    };
    for state in ["ready", "loading"] {
        assert_eq!(
            row(state, None, json!(null)),
            Some(Verdict::Ok(state.into()))
        );
    }
    assert_eq!(
        row("not_loaded", None, json!(null)),
        Some(Verdict::Warn("not_loaded".into()))
    );
    for state in ["waiting_for_gpu_memory", "failed"] {
        assert_eq!(
            row(state, Some("why"), json!(null)),
            Some(Verdict::Warn(format!("{state}: why")))
        );
    }
    let last = json!({"reason": "model_crashed", "message": "it crashed", "time": "T"});
    assert_eq!(
        row("ready", None, last.clone()),
        Some(Verdict::Ok(
            "ready; last Cohere failure: it crashed (T)".into()
        ))
    );
    assert_eq!(
        row("failed", Some("why"), last),
        Some(Verdict::Warn(
            "failed: why; last Cohere failure: it crashed (T)".into()
        ))
    );
    // An older hark has no such key.
    let old = json!({"version": "0.1.0", "fell_back_from": null});
    assert_eq!(default_model_state_verdict(&old), None);
}

#[test]
fn the_status_of_a_running_hark_is_read_with_the_api_key() {
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("hark-doctor-{}-status", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let key = dir.join("key");
    std::fs::write(&key, "s3cret\n").unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let answers = [
            ("200 OK", r#"{"default_model_state":{"state":"ready"}}"#),
            ("200 OK", r#"{"version":"0.1.0"}"#),
            ("401 Unauthorized", "{}"),
        ];
        answers.map(|(code, body)| {
            let mut stream = listener.accept().unwrap().0;
            let mut request = Vec::new();
            let mut buf = [0; 1024];
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = stream.read(&mut buf).unwrap();
                assert!(n > 0, "closed early");
                request.extend_from_slice(&buf[..n]);
            }
            let length = body.len();
            write!(
                stream,
                "HTTP/1.1 {code}\r\ncontent-length: {length}\r\nconnection: close\r\n\r\n{body}"
            )
            .unwrap();
            String::from_utf8(request).unwrap()
        })
    });
    let wildcard = std::net::SocketAddr::new([0, 0, 0, 0].into(), addr.port());
    let file = key.display().to_string();
    assert_eq!(
        check_default_model_state(wildcard, &file),
        Some(Verdict::Ok("ready".into()))
    );
    assert_eq!(check_default_model_state(addr, ""), None);
    match check_default_model_state(addr, "") {
        Some(Verdict::Warn(text)) => {
            assert!(text.starts_with("cannot read the status of the running hark: "));
            assert!(text.contains("401"), "{text}");
        }
        other => panic!("{other:?}"),
    }
    let requests = server.join().unwrap();
    assert!(requests[0].starts_with("GET /hark/v1/status HTTP/1.1\r\n"));
    assert!(requests[0].contains("\r\nAuthorization: Bearer s3cret\r\n"));
    assert!(!requests[1].contains("Authorization"));
    let _ = std::fs::remove_dir_all(dir);
}
