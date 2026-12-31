//! Pure pipeline logic with no model access: chunk planning, words from tokens,
//! the repetition guard, final assembly and the initial-prompt seam.

use serde::{Deserialize, Serialize};

use crate::audio::SAMPLE_RATE;

mod correction;
mod prompt;
mod repetition;
mod sentences;
mod tokens;
mod vad_plan;

pub use correction::{canonical_case, correct_segments};
pub use prompt::{PromptStyle, PromptTooLong, build_initial_prompt, prompt_terms};
pub(crate) use repetition::normalized_word;
pub use repetition::{
    COLLAPSED_REPAIR_MIN_WORDS, RepetitionReport, collapsed_runs, damage, drop_collapsed_tail,
    finalize_segments, guard_repetitions, junction_overlap, with_words,
};
pub use sentences::sentence_segments;
use tokens::strip_punct;
pub use tokens::{TokenInfo, mean_logprob, words_from_tokens};
pub use vad_plan::{
    Compacted, MapEntry, compact, map_time, plan_advance, plan_fixed_chunks, plan_vad_chunks,
    plan_vad_chunks_compacted, remap_segments, window_is_last,
};

const SR: usize = SAMPLE_RATE as usize;
/// Longest chunk handed to whisper, in samples (120 s).
pub const MAX_CHUNK: usize = 120 * SR;
/// Whisper's minimum input (1 s); shorter VAD chunks are widened to this.
pub const MIN_CHUNK: usize = SR;
/// Windowed mode never advances less than this (30 s).
pub const MIN_ADVANCE: usize = 30 * SR;

/// Kept audio from each side of a compacted gap, in samples (0.2 s).
pub const GAP_KEEP: usize = SR / 2;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub id: usize,
    /// Offset of the chunk this segment came from, in centiseconds.
    pub seek_cs: i64,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub tokens: Vec<i32>,
    pub avg_logprob: f64,
    pub no_speech_prob: f64,
    pub words: Vec<Word>,
}

impl Segment {
    /// Moves the segment and its words `secs` later.
    pub(crate) fn shift(&mut self, secs: f64) {
        self.start += secs;
        self.end += secs;
        for w in &mut self.words {
            w.start += secs;
            w.end += secs;
        }
    }
}

/// What one chunk was decoded with; `pinned` is true when the language came from an earlier chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkReport {
    pub offset_secs: f64,
    pub duration_secs: f64,
    pub language: Option<String>,
    pub pinned: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Transcription {
    /// ISO-639-1 code of the language used for the transcript.
    pub language: Option<String>,
    pub segments: Vec<Segment>,
    pub chunks: Vec<ChunkReport>,
    pub repetitions: Vec<RepetitionReport>,
    /// Seconds the request's chunks spent queued, summed.
    pub queue_wait_secs: f64,
}

impl Transcription {
    pub fn text(&self) -> String {
        self.segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<String>()
            .trim()
            .to_string()
    }

    pub fn words(&self) -> impl Iterator<Item = &Word> {
        self.segments.iter().flat_map(|s| s.words.iter())
    }
}

/// A slice of the original audio, in samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }
}

#[cfg(test)]
mod tests;
