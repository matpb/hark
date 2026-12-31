//! Silence guard: drops text whisper invents where the VAD heard no speech.

use std::collections::HashSet;

use crate::audio::SAMPLE_RATE;
use crate::pipeline::{self, MIN_CHUNK, Segment, Word};

/// Seconds kept after the last speech when decoding with x_vad=false.
pub const TAIL_KEEP_SECS: f64 = 0.6;
/// Minimum speech run for the silence guard's VAD regions; short words like "Cool" stay voiced.
pub const GUARD_MIN_SPEECH_MS: i32 = 100;
/// Longest word, in seconds, that counts as a pinned copy at the end.
pub const END_REPEAT_MAX_WORD_SECS: f64 = 0.08;
/// A copy must end within this many seconds of the decoded audio's end.
pub const END_REPEAT_EDGE_SECS: f64 = 0.15;
/// A word counts as voiced when its midpoint lies within this many seconds of a speech region.
pub const VOICED_PAD_SECS: f64 = 0.3;

/// VAD regions in centiseconds (the `guard` list of `detect_speech`) to sorted, merged seconds.
pub fn regions_secs(cs: &[(f32, f32)]) -> Vec<(f64, f64)> {
    let mut sorted: Vec<(f64, f64)> = cs
        .iter()
        .map(|&(a, b)| (f64::from(a), f64::from(b)))
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (a, b) in sorted {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    merged
        .into_iter()
        .map(|(a, b)| (a / 100.0, b / 100.0))
        .collect()
}

/// Samples to decode with x_vad=false: the last region end plus `TAIL_KEEP_SECS`, at least `MIN_CHUNK`, at most `total`.
pub fn decode_end(regions: &[(f64, f64)], total: usize) -> usize {
    match regions.iter().map(|r| r.1).reduce(f64::max) {
        Some(end) => {
            let keep = ((end + TAIL_KEEP_SECS) * f64::from(SAMPLE_RATE)).ceil() as usize;
            keep.max(MIN_CHUNK).min(total)
        }
        None => total,
    }
}

/// Drops segments with no word near a region, then words after the last region end plus `pad`.
/// Returns the kept segments and the dropped word count; no regions keeps everything.
pub fn drop_unvoiced(
    segments: Vec<Segment>,
    regions: &[(f64, f64)],
    pad: f64,
) -> (Vec<Segment>, usize) {
    let Some(last_end) = regions.iter().map(|r| r.1).reduce(f64::max) else {
        return (segments, 0);
    };
    let near = |t: f64| regions.iter().any(|r| t >= r.0 - pad && t <= r.1 + pad);
    let mid = |w: &Word| (w.start + w.end) / 2.0;
    let mut kept = Vec::with_capacity(segments.len());
    let mut dropped = 0;
    for seg in segments {
        if seg.words.is_empty() {
            if regions
                .iter()
                .any(|r| seg.start <= r.1 + pad && seg.end >= r.0 - pad)
            {
                kept.push(seg);
            }
            continue;
        }
        if !seg.words.iter().any(|w| near(mid(w))) {
            dropped += seg.words.len();
            continue;
        }
        let total = seg.words.len();
        let words: Vec<Word> = seg
            .words
            .iter()
            .filter(|w| mid(w) <= last_end + pad)
            .cloned()
            .collect();
        dropped += total - words.len();
        if words.len() == total {
            kept.push(seg);
        } else if !words.is_empty() {
            kept.push(pipeline::with_words(seg, words));
        }
    }
    (kept, dropped)
}

/// Lowercased `word` with non-alphanumerics stripped.
fn normalized_word(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Lowercased words with non-alphanumerics stripped and empties removed.
fn normalized_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(normalized_word)
        .filter(|w| !w.is_empty())
        .collect()
}

/// Drops segments of 2+ words that equal a run of consecutive prompt words (the first may be a word
/// suffix) holding at least 2 words of `terms`. Returns the kept segments and the dropped word count.
pub fn drop_prompt_echo(
    segments: Vec<Segment>,
    prompt: &str,
    terms: &[String],
) -> (Vec<Segment>, usize) {
    let prompt = normalized_words(prompt);
    let term_words: HashSet<String> = terms.iter().flat_map(|t| normalized_words(t)).collect();
    let mut kept = Vec::with_capacity(segments.len());
    let mut dropped = 0;
    for seg in segments {
        let words = normalized_words(&seg.text);
        let echo = words.len() >= 2
            && prompt.windows(words.len()).any(|win| {
                win[0].ends_with(words[0].as_str())
                    && win[1..] == words[1..]
                    && win.iter().filter(|w| term_words.contains(*w)).count() >= 2
            });
        if echo {
            dropped += if seg.words.is_empty() {
                words.len()
            } else {
                seg.words.len()
            };
        } else {
            kept.push(seg);
        }
    }
    (kept, dropped)
}

/// Drops copies of the last 1 to 3 words repeated at the very end; returns kept segments and dropped word count.
pub fn drop_end_repeat(segments: Vec<Segment>, end_secs: f64) -> (Vec<Segment>, usize) {
    let mut flat: Vec<(usize, usize)> = segments
        .iter()
        .enumerate()
        .flat_map(|(i, s)| (0..s.words.len()).map(move |j| (i, j)))
        .collect();
    let word = |&(i, j): &(usize, usize)| &segments[i].words[j];
    let mut dropped = 0;
    while let Some(k) = (1..=3).find(|&k| {
        let n = flat.len();
        n >= 2 * k
            && word(&flat[n - 1]).end >= end_secs - END_REPEAT_EDGE_SECS
            && flat[n - k..].iter().all(|p| {
                let w = word(p);
                w.end - w.start <= END_REPEAT_MAX_WORD_SECS
            })
            && (0..k).all(|d| {
                normalized_word(&word(&flat[n - k + d]).word)
                    == normalized_word(&word(&flat[n - 2 * k + d]).word)
            })
    }) {
        flat.truncate(flat.len() - k);
        dropped += k;
    }
    if dropped == 0 {
        return (segments, 0);
    }
    let mut left = vec![0usize; segments.len()];
    for &(i, _) in &flat {
        left[i] += 1;
    }
    let kept = segments
        .into_iter()
        .zip(left)
        .filter_map(|(seg, n)| {
            if seg.words.is_empty() || n == seg.words.len() {
                Some(seg)
            } else if n == 0 {
                None
            } else {
                let words = seg.words[..n].to_vec();
                Some(pipeline::with_words(seg, words))
            }
        })
        .collect();
    (kept, dropped)
}

#[cfg(test)]
mod tests;
