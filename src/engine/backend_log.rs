//! The last whisper.cpp and ggml log lines, kept to classify a failed load.

use std::sync::Mutex;

use crate::sys::lock;

const BACKEND_LOG_KEEP: usize = 128;

static BACKEND_LOG: Mutex<(u64, std::collections::VecDeque<(u64, String)>)> =
    Mutex::new((0, std::collections::VecDeque::new()));

/// Position in the backend log; lines logged after it come back from `backend_log_since`.
pub(super) fn backend_log_marker() -> u64 {
    lock(&BACKEND_LOG).0
}

pub(super) fn backend_log_since(marker: u64) -> Vec<String> {
    let log = lock(&BACKEND_LOG);
    log.1
        .iter()
        .filter(|(n, _)| *n >= marker)
        .map(|(_, l)| l.clone())
        .collect()
}

pub(super) fn push_backend_log(line: String) {
    let mut log = lock(&BACKEND_LOG);
    let n = log.0;
    log.0 += 1;
    log.1.push_back((n, line));
    while log.1.len() > BACKEND_LOG_KEEP {
        log.1.pop_front();
    }
}

struct MessageVisitor(String);

impl tracing::field::Visit for MessageVisitor {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = format!("{value:?}");
        }
    }
}

/// Tracing layer that keeps the last whisper.cpp and ggml log lines, so a failed load can be classified.
pub struct BackendLogLayer;

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for BackendLogLayer {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let mut v = MessageVisitor(String::new());
        event.record(&mut v);
        push_backend_log(v.0);
    }
}

/// Per-layer filter for `BackendLogLayer`: whisper-rs's log hooks at info and above.
pub fn backend_log_filter(meta: &tracing::Metadata<'_>) -> bool {
    meta.target().starts_with("whisper_rs") && *meta.level() <= tracing::Level::INFO
}
