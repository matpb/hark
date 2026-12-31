use super::*;

pub(super) fn model(id: &'static str) -> ModelRef {
    ModelRef {
        id,
        path: format!("/models/{id}.bin").into(),
    }
}

pub(super) fn task() -> ChunkTask {
    ChunkTask {
        audio: Arc::new(vec![0.0; 16_000]),
        span: Span {
            start: 0,
            end: 16_000,
        },
        pieces: Arc::new(Vec::new()),
        opts: Arc::new(DecodeOptions::default()),
        language: None,
    }
}

pub(super) fn req(
    id: &str,
    lane: Lane,
    m: &'static str,
    chunk: usize,
    admit: bool,
) -> ChunkRequest {
    ChunkRequest {
        request_id: id.into(),
        lane,
        model: model(m),
        chunk,
        task: task(),
        admit,
        last: true,
        cancel: Arc::new(AtomicBool::new(false)),
    }
}

#[test]
fn rfc3339_formats_known_instants() {
    assert_eq!(rfc3339_utc(0), "1970-01-01T00:00:00Z");
    assert_eq!(rfc3339_utc(1_792_000_000), "2026-10-14T17:46:40Z");
}

pub(super) fn report(states: usize) -> LoadReport {
    LoadReport {
        load_ms: 7,
        states,
        vram_per_state_mib: None,
        fell_back: None,
    }
}
