//! The Silero pass: speech regions and the pool of its contexts.

use std::sync::Mutex;
use std::sync::atomic::Ordering;

use whisper_rs::{WhisperError, WhisperVadContext, WhisperVadContextParams, WhisperVadParams};

use super::WhisperEngine;
use super::gpu::GGML_INIT;
use crate::guard;
use crate::scheduler::Backend;
use crate::sys::lock;

/// Idle VAD contexts: a request takes one or builds its own, so none waits for another's run.
pub(super) struct VadPool<T> {
    idle: Mutex<Vec<T>>,
    max_idle: usize,
}

impl<T> VadPool<T> {
    const MAX_IDLE: usize = 4;

    pub(super) fn new() -> VadPool<T> {
        VadPool {
            idle: Mutex::new(Vec::new()),
            max_idle: Self::MAX_IDLE,
        }
    }

    pub(super) fn take(&self) -> Option<T> {
        lock(&self.idle).pop()
    }

    /// Keeps `item` for reuse, or hands it back when `max_idle` are already idle.
    pub(super) fn give(&self, item: T) -> Option<T> {
        let mut idle = lock(&self.idle);
        if idle.len() < self.max_idle {
            idle.push(item);
            None
        } else {
            Some(item)
        }
    }
}

impl<B: Backend> WhisperEngine<B> {
    /// Speech regions from one Silero pass, or `None` when VAD is unavailable or failed.
    pub(super) fn detect_speech(&self, audio: &[f32]) -> Option<SpeechRegions> {
        let path = self.vad_path.as_ref()?;
        if self.vad_failed.load(Ordering::SeqCst) {
            return None;
        }
        let mut ctx = match self.vad.take() {
            Some(ctx) => ctx,
            None => {
                let _guard = lock(&GGML_INIT);
                let mut params = WhisperVadContextParams::new();
                params.set_use_gpu(false);
                // Silero's graph is tiny; extra threads spin on ggml barriers and stall concurrent requests.
                params.set_n_threads(1);
                match path
                    .to_str()
                    .filter(|p| !p.contains('\0'))
                    .ok_or(WhisperError::NullPointer)
                    .and_then(|p| WhisperVadContext::new(p, params))
                {
                    Ok(ctx) => Box::new(ctx),
                    Err(e) => {
                        tracing::warn!(error = %e, "VAD model failed to load; VAD is off");
                        self.vad_failed.store(true, Ordering::SeqCst);
                        return None;
                    }
                }
            }
        };
        let level = crate::audio::level_for_vad(audio);
        let mut guard_params = WhisperVadParams::new();
        guard_params.set_min_speech_duration(guard::GUARD_MIN_SPEECH_MS);
        let regions = ctx
            .detect_speech(&level)
            .and_then(|()| {
                let plan = region_list(ctx.segments_from_probabilities(WhisperVadParams::new())?);
                let guard = region_list(ctx.segments_from_probabilities(guard_params)?);
                Ok(SpeechRegions { plan, guard })
            })
            .map_err(|e| tracing::warn!(error = %e, "VAD run failed; decoding without VAD"))
            .ok();
        if regions.is_some() {
            drop(self.vad.give(ctx));
        }
        regions
    }
}

/// Segments as (start, end) pairs in centiseconds.
fn region_list(segs: whisper_rs::WhisperVadSegments) -> Vec<(f32, f32)> {
    (0..segs.num_segments())
        .filter_map(|i| segs.get_segment(i))
        .map(|s| (s.start, s.end))
        .collect()
}

/// VAD regions in centiseconds from one Silero pass: `plan` with whisper.cpp's default parameters, `guard` with GUARD_MIN_SPEECH_MS.
pub(crate) struct SpeechRegions {
    pub plan: Vec<(f32, f32)>,
    pub guard: Vec<(f32, f32)>,
}
