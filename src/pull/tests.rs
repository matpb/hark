use super::*;
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Mem {
    data: Vec<u8>,
    announce: Option<u64>,
    opens: AtomicUsize,
}

impl Fetch for Mem {
    fn open(&self, _url: &str) -> Result<Download, PullError> {
        self.opens.fetch_add(1, Ordering::SeqCst);
        Ok(Download {
            body: Box::new(Cursor::new(self.data.clone())),
            length: self.announce,
        })
    }
}

fn spec_for(data: &[u8]) -> PullSpec {
    PullSpec {
        file: "ggml-test.bin".into(),
        url: "https://huggingface.co/x/ggml-test.bin".into(),
        sha256: hex(&Sha256::digest(data)),
        size: data.len() as u64,
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("hark-pull-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn good_download_lands_renamed_without_a_part_file() {
    let dir = tmp("good");
    let data = vec![7u8; 700_000];
    let f = Mem {
        data: data.clone(),
        announce: Some(data.len() as u64),
        opens: AtomicUsize::new(0),
    };
    let out = pull(&dir, &spec_for(&data), &f).unwrap();
    assert_eq!(out, PullOutcome::Downloaded { bytes: 700_000 });
    assert_eq!(std::fs::read(dir.join("ggml-test.bin")).unwrap(), data);
    assert!(!dir.join("ggml-test.bin.part").exists());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn hash_mismatch_deletes_the_part_file_and_installs_nothing() {
    let dir = tmp("badhash");
    let data = vec![1u8; 1000];
    let mut spec = spec_for(&data);
    spec.sha256 = "0".repeat(64);
    let f = Mem {
        data,
        announce: None,
        opens: AtomicUsize::new(0),
    };
    let err = pull(&dir, &spec, &f).unwrap_err();
    assert!(matches!(err, PullError::Mismatch(_)), "{err}");
    assert!(err.to_string().contains("SHA-256"), "{err}");
    assert!(!dir.join("ggml-test.bin").exists());
    assert!(!dir.join("ggml-test.bin.part").exists());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn wrong_size_is_refused_before_and_while_streaming() {
    let dir = tmp("size");
    let data = vec![2u8; 500];
    let spec = spec_for(&data);
    let announced = Mem {
        data: data.clone(),
        announce: Some(9999),
        opens: AtomicUsize::new(0),
    };
    assert!(matches!(
        pull(&dir, &spec, &announced),
        Err(PullError::Mismatch(_))
    ));
    let long = Mem {
        data: vec![2u8; 600],
        announce: None,
        opens: AtomicUsize::new(0),
    };
    assert!(matches!(
        pull(&dir, &spec, &long),
        Err(PullError::Mismatch(_))
    ));
    let short = Mem {
        data: vec![2u8; 400],
        announce: None,
        opens: AtomicUsize::new(0),
    };
    assert!(matches!(
        pull(&dir, &spec, &short),
        Err(PullError::Mismatch(_))
    ));
    assert!(!dir.join("ggml-test.bin.part").exists());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn an_installed_file_is_not_downloaded_again() {
    let dir = tmp("again");
    let data = vec![3u8; 100];
    let f = Mem {
        data: data.clone(),
        announce: None,
        opens: AtomicUsize::new(0),
    };
    let spec = spec_for(&data);
    pull(&dir, &spec, &f).unwrap();
    assert_eq!(
        pull(&dir, &spec, &f).unwrap(),
        PullOutcome::AlreadyInstalled
    );
    assert_eq!(f.opens.load(Ordering::SeqCst), 1);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn only_https_huggingface_hosts_are_allowed() {
    let ok = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin";
    assert!(url_allowed(ok, false));
    assert!(!url_allowed("http://huggingface.co/x", false));
    assert!(!url_allowed("https://evil.example/x", false));
    assert!(!url_allowed("https://huggingface.co.evil.example/x", false));
    assert!(!url_allowed("https://huggingface.co@evil.example/x", true));
    assert!(!url_allowed("https://us.aws.cdn.hf.co/x", false));
    assert!(url_allowed("https://us.aws.cdn.hf.co/xet/abc?X=1", true));
    assert!(url_allowed("https://cdn-lfs.huggingface.co/x", true));
    assert!(!url_allowed("https://nothf.co/x", true));
    assert!(!url_allowed("http://us.aws.cdn.hf.co/x", true));
}

#[test]
fn the_host_check_agrees_with_the_url_parser() {
    for bad in [
        "https://evil.com\\.huggingface.co/x",
        "https://huggingface.co@evil.com/",
        "https://huggingface.co:pw@huggingface.co/x",
        "https://evil.com/huggingface.co",
        "https://evil.com/?h=huggingface.co",
        "https://huggingface.co./x",
        "https://huggingface.co:8443/x",
        "https://evil.com#@huggingface.co/",
        "https://x.hf.co./y",
        "ftp://huggingface.co/x",
        "not a url",
    ] {
        assert!(!url_allowed(bad, true), "{bad}");
        assert!(!url_allowed(bad, false), "{bad}");
    }
    assert!(url_allowed("https://HuggingFace.CO/x", false));
    assert!(url_allowed("https://US.AWS.CDN.HF.CO/x", true));
    assert!(url_allowed("https://hf.co/x", true));
    let parsed = url::Url::parse("https://evil.com\\.huggingface.co/x").unwrap();
    assert_eq!(parsed.host_str(), Some("evil.com"));
}

/// Answers each request with `reply(path)` (status line, headers and body) and records the paths.
fn stub(reply: fn(&str, &str) -> String) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (log, at) = (seen.clone(), base.clone());
    std::thread::spawn(move || {
        for mut s in listener.incoming().flatten() {
            let mut head = Vec::new();
            let mut byte = [0u8];
            while !head.ends_with(b"\r\n\r\n") && s.read(&mut byte).is_ok_and(|n| n == 1) {
                head.push(byte[0]);
            }
            let head = String::from_utf8_lossy(&head);
            let path = head.split(' ').nth(1).unwrap_or_default().to_string();
            log.lock().unwrap().push(path.clone());
            let _ = s.write_all(reply(&at, &path).as_bytes());
        }
    });
    (base, seen)
}

/// `/a` redirects to `/b?token=1` (relative), `/b` to `/c` (absolute), `/c` is the file.
fn two_hops(base: &str, path: &str) -> String {
    let moved = |status: &str, to: String| {
        format!(
            "HTTP/1.1 {status}\r\nLocation: {to}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
    };
    match path {
        "/a" => moved("302 Found", "/b?token=1".into()),
        "/b?token=1" => moved("307 Temporary Redirect", format!("{base}/c")),
        _ => "HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\ndata".into(),
    }
}

thread_local! {
    /// The `(url, redirect)` of every check `open` made on this thread.
    static CHECKED: std::cell::RefCell<Vec<(String, bool)>> = Default::default();
}

fn record(url: &str, redirect: bool) -> bool {
    CHECKED.with_borrow_mut(|c| c.push((url.to_string(), redirect)));
    true
}

#[test]
fn the_default_fetch_refuses_a_url_off_the_allowlist_without_a_request() {
    let (base, seen) = stub(two_hops);
    let err = HfFetch::default()
        .open(&format!("{base}/a?sig=secret"))
        .err()
        .unwrap();
    assert_eq!(
        err,
        PullError::Network(format!("refusing to download from {base}/a"))
    );
    assert!(seen.lock().unwrap().is_empty());
}

#[test]
fn the_http_client_hands_a_redirect_back_without_following_it() {
    let (base, seen) = stub(two_hops);
    let resp = HfFetch::default()
        .agent
        .get(&format!("{base}/a"))
        .call()
        .unwrap();
    assert_eq!(resp.status(), 302);
    assert_eq!(*seen.lock().unwrap(), ["/a"]);
}

#[test]
fn the_first_url_and_every_redirect_hop_are_checked() {
    let (base, seen) = stub(two_hops);
    let fetch = HfFetch {
        allow: record,
        ..HfFetch::default()
    };
    let mut dl = fetch.open(&format!("{base}/a")).unwrap();
    let mut body = String::new();
    dl.body.read_to_string(&mut body).unwrap();
    assert_eq!((body.as_str(), dl.length), ("data", Some(4)));
    assert_eq!(
        CHECKED.take(),
        [
            (format!("{base}/a"), false),
            (format!("{base}/b?token=1"), true),
            (format!("{base}/c"), true),
        ]
    );
    assert_eq!(*seen.lock().unwrap(), ["/a", "/b?token=1", "/c"]);
}

#[test]
fn a_redirect_hop_off_the_allowlist_is_never_requested() {
    let (base, seen) = stub(two_hops);
    let fetch = HfFetch {
        allow: |url, _| !url.ends_with("/b?token=1"),
        ..HfFetch::default()
    };
    let err = fetch.open(&format!("{base}/a")).err().unwrap();
    assert_eq!(
        err,
        PullError::Network(format!("refusing to download from {base}/b"))
    );
    assert_eq!(*seen.lock().unwrap(), ["/a"]);
}

#[test]
fn redirect_locations_resolve_like_the_url_parser() {
    assert_eq!(
        resolve_location("https://huggingface.co/a/b", "//evil.com/x"),
        "https://evil.com/x"
    );
    assert_eq!(
        resolve_location("https://huggingface.co/a/b", "c?d=1"),
        "https://huggingface.co/a/c?d=1"
    );
    assert!(!url_allowed(
        &resolve_location("https://huggingface.co/a", "https://evil.com\\.hf.co/x"),
        true
    ));
}

#[test]
fn the_pull_deadline_is_ten_minutes_or_one_mib_per_second() {
    assert_eq!(pull_deadline(0), Duration::from_secs(600));
    assert_eq!(pull_deadline(32 * 1024 * 1024), Duration::from_secs(600));
    assert_eq!(
        pull_deadline(3_095_033_483),
        Duration::from_secs(3_095_033_483 / (1024 * 1024))
    );
}

struct Slow;
impl Fetch for Slow {
    fn open(&self, _url: &str) -> Result<Download, PullError> {
        struct Drip;
        impl Read for Drip {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                std::thread::sleep(Duration::from_millis(50));
                buf[0] = 1;
                Ok(1)
            }
        }
        Ok(Download {
            body: Box::new(Drip),
            length: None,
        })
    }
}

#[test]
fn a_pull_past_its_deadline_aborts_and_removes_the_part_file() {
    let dir = tmp("deadline");
    let spec = PullSpec {
        size: 1_000_000,
        ..spec_for(b"x")
    };
    let started = Instant::now();
    let err = pull_within(&dir, &spec, &Slow, Duration::from_millis(300)).unwrap_err();
    assert!(matches!(err, PullError::Timeout(_)), "{err}");
    // Without the deadline this drip takes hours.
    assert!(started.elapsed() < Duration::from_secs(30));
    assert!(!dir.join("ggml-test.bin.part").exists());
    assert!(!dir.join("ggml-test.bin").exists());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn a_part_file_a_running_pull_holds_is_not_stale() {
    let dir = tmp("held");
    std::fs::create_dir_all(&dir).unwrap();
    let held = dir.join("ggml-a.bin.part");
    let f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&held)
        .unwrap();
    assert!(lock_part(&f));
    std::fs::write(dir.join("ggml-b.bin.part"), b"x").unwrap();
    assert_eq!(remove_stale_parts(&dir), 1);
    assert!(held.exists(), "a held part file is left alone");
    drop(f);
    // A child forked by another test can hold the lock for a moment after the close.
    let mut removed = 0;
    for _ in 0..100 {
        removed = remove_stale_parts(&dir);
        if removed == 1 {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(removed, 1);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn stale_part_files_are_removed_and_counted() {
    let dir = tmp("stale");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("ggml-a.bin.part"), b"x").unwrap();
    std::fs::write(dir.join("ggml-b.bin.part"), b"x").unwrap();
    std::fs::write(dir.join("ggml-c.bin"), b"keep").unwrap();
    assert_eq!(remove_stale_parts(&dir), 2);
    assert!(dir.join("ggml-c.bin").exists());
    assert_eq!(remove_stale_parts(&dir), 0);
    assert_eq!(remove_stale_parts(&dir.join("missing")), 0);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn relative_locations_resolve_against_the_current_host() {
    assert_eq!(
        resolve_location("https://huggingface.co/a/b", "/c/d"),
        "https://huggingface.co/c/d"
    );
    assert_eq!(
        resolve_location("https://huggingface.co/a/b", "https://x.hf.co/z"),
        "https://x.hf.co/z"
    );
}

#[test]
fn concurrent_pulls_of_one_key_share_one_download() {
    let pulls = Arc::new(Pulls::default());
    let ran = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let pulls = pulls.clone();
        let ran = ran.clone();
        handles.push(std::thread::spawn(move || {
            pulls.run("k", || {
                ran.fetch_add(1, Ordering::SeqCst);
                // The map, the leader and three followers hold the cell once all have joined.
                let end = Instant::now() + Duration::from_secs(20);
                while pulls
                    .inflight
                    .lock()
                    .unwrap()
                    .get("k")
                    .map_or(0, Arc::strong_count)
                    < 5
                {
                    assert!(Instant::now() < end, "the followers never joined");
                    std::thread::sleep(Duration::from_millis(1));
                }
                Ok(PullOutcome::Downloaded { bytes: 1 })
            })
        }));
    }
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(ran.load(Ordering::SeqCst), 1);
    assert_eq!(results.iter().filter(|(_, leader)| *leader).count(), 1);
    assert!(results.iter().all(|(r, _)| r.is_ok()));
    let (again, leader) = pulls.run("k", || Ok(PullOutcome::AlreadyInstalled));
    assert!(leader && again.is_ok(), "the key is free once done");
}
