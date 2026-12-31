//! Repetition loops and collapsed timestamps: detection, removal and final assembly.

use super::{Segment, Word, strip_punct};

const REPEAT_MAX_PHRASE_WORDS: usize = 12;
const REPEAT_MIN_COUNT: [usize; REPEAT_MAX_PHRASE_WORDS + 1] =
    [0, 10, 8, 6, 5, 3, 3, 3, 3, 3, 3, 3, 3];
/// Minimum words in a run whose timestamps all fall inside COLLAPSED_SPAN_SECS.
pub const COLLAPSED_MIN_WORDS: usize = 8;
/// Collapsed words that trigger a repair re-decode; the repair is kept only if the damage drops.
pub const COLLAPSED_REPAIR_MIN_WORDS: usize = 3;
pub const COLLAPSED_SPAN_SECS: f64 = 0.1;
/// Collapsed runs starting within this many seconds of the chunk end are dropped, not re-decoded.
pub const COLLAPSED_TAIL_SECS: f64 = 1.0;

/// One collapsed repetition run; the phrase text is deliberately not kept.
#[derive(Debug, Clone, PartialEq)]
pub struct RepetitionReport {
    pub count: usize,
    pub phrase_words: usize,
    pub dropped_words: usize,
    pub start: f64,
    pub end: f64,
}

/// Lowercased `word` with non-alphanumerics stripped.
pub(crate) fn normalized_word(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Maximal runs of a consecutively repeated phrase: `(start_word, phrase_len, count)`.
fn detect_repeat_runs(keys: &[String]) -> Vec<(usize, usize, usize)> {
    let n = keys.len();
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        let mut hit = None;
        for len in 1..=REPEAT_MAX_PHRASE_WORDS {
            if i + 2 * len > n {
                continue;
            }
            let mut count = 1;
            let mut j = i + len;
            while j + len <= n && keys[i..i + len] == keys[j..j + len] {
                count += 1;
                j += len;
            }
            if count >= REPEAT_MIN_COUNT[len] {
                hit = Some((len, count));
                break;
            }
        }
        match hit {
            Some((len, count)) => {
                runs.push((i, len, count));
                i += len * count;
            }
            None => i += 1,
        }
    }
    runs
}

/// Collapses degenerate repetition runs over the whole transcript, keeping the first
/// occurrence. Words inside dropped spans go too; emptied segments are removed.
pub fn guard_repetitions(segments: Vec<Segment>) -> (Vec<Segment>, Vec<RepetitionReport>) {
    let mut flat: Vec<(usize, &str)> = Vec::new();
    for (idx, seg) in segments.iter().enumerate() {
        for w in seg.text.split_whitespace() {
            flat.push((idx, w));
        }
    }
    let keys: Vec<String> = flat.iter().map(|(_, w)| normalized_word(w)).collect();
    let runs = detect_repeat_runs(&keys);
    if runs.is_empty() {
        return (segments, Vec::new());
    }
    let mut dropped = vec![false; flat.len()];
    let mut reports = Vec::new();
    for (start, len, count) in runs {
        let first_seg = flat[start].0;
        let last_seg = flat[start + len * count - 1].0;
        for slot in dropped.iter_mut().skip(start + len).take(len * (count - 1)) {
            *slot = true;
        }
        reports.push(RepetitionReport {
            count,
            phrase_words: len,
            dropped_words: len * (count - 1),
            start: segments[first_seg].start,
            end: segments[last_seg].end,
        });
    }

    let mut kept: Vec<Vec<&str>> = vec![Vec::new(); segments.len()];
    let mut drop_flags: Vec<Vec<bool>> = vec![Vec::new(); segments.len()];
    for (i, (seg_idx, w)) in flat.iter().enumerate() {
        drop_flags[*seg_idx].push(dropped[i]);
        if !dropped[i] {
            kept[*seg_idx].push(w);
        }
    }
    let rebuilt: Vec<Option<Segment>> = segments
        .iter()
        .enumerate()
        .map(|(idx, seg)| {
            if !drop_flags[idx].iter().any(|d| *d) {
                return Some(seg.clone());
            }
            if kept[idx].is_empty() {
                return None;
            }
            let lead = if seg.text.starts_with(char::is_whitespace) {
                " "
            } else {
                ""
            };
            let text_words: Vec<&str> = seg.text.split_whitespace().collect();
            Some(Segment {
                text: format!("{lead}{}", kept[idx].join(" ")),
                words: surviving_words(&seg.words, &text_words, &drop_flags[idx]),
                ..seg.clone()
            })
        })
        .collect();
    (rebuilt.into_iter().flatten().collect(), reports)
}

/// (start, end) of every word in order, clamped forward as in `finalize_segments`.
fn clamped_times(segments: &[Segment]) -> Vec<(f64, f64)> {
    let mut last_start = f64::NEG_INFINITY;
    segments
        .iter()
        .flat_map(|s| s.words.iter())
        .map(|w| {
            let start = w.start.max(last_start);
            last_start = start;
            (start, w.end.max(start))
        })
        .collect()
}

/// (first word index, word count) of each maximal run of >= `min_words` collapsed words.
fn collapsed_index_runs(segments: &[Segment], min_words: usize) -> Vec<(usize, usize)> {
    let times = clamped_times(segments);
    let mut runs = Vec::new();
    let mut i = 0;
    while i < times.len() {
        let first = times[i].0;
        let mut j = i;
        while j < times.len() && times[j].1 - first <= COLLAPSED_SPAN_SECS {
            j += 1;
        }
        let count = j - i;
        if count >= min_words {
            runs.push((i, count));
            i = j;
        } else {
            i += 1;
        }
    }
    runs
}

/// (start, word count) of each maximal run of >= `min_words` words spanning <= COLLAPSED_SPAN_SECS.
/// Times are clamped forward as in `finalize_segments`, so words that jump back count as collapsed.
pub fn collapsed_runs(segments: &[Segment], min_words: usize) -> Vec<(f64, usize)> {
    let times = clamped_times(segments);
    collapsed_index_runs(segments, min_words)
        .into_iter()
        .map(|(i, n)| (times[i].0, n))
        .collect()
}

/// `seg` with only `words`: text rebuilt from them (leading space kept), end moved to the last word.
pub fn with_words(seg: Segment, words: Vec<Word>) -> Segment {
    let lead = if seg.text.starts_with(char::is_whitespace) {
        " "
    } else {
        ""
    };
    let joined: Vec<&str> = words.iter().map(|w| w.word.as_str()).collect();
    let text = format!("{lead}{}", joined.join(" "));
    let end = words.last().map_or(seg.end, |w| w.end);
    Segment {
        text,
        end,
        words,
        ..seg
    }
}

/// Longest junction overlap `junction_overlap` looks for.
const JUNCTION_MAX_WORDS: usize = 6;

/// Words at the end of `kept` repeated at the start of `next`, compared lowercase with
/// non-alphanumerics stripped; the longest match up to 6 words, 0 when none.
pub fn junction_overlap(kept: &[Word], next: &[Word]) -> usize {
    let tail: Vec<String> = kept[kept.len().saturating_sub(JUNCTION_MAX_WORDS)..]
        .iter()
        .map(|w| normalized_word(&w.word))
        .collect();
    let head: Vec<String> = next
        .iter()
        .take(JUNCTION_MAX_WORDS)
        .map(|w| normalized_word(&w.word))
        .collect();
    (1..=tail.len().min(head.len()))
        .rev()
        .find(|&k| {
            let t = &tail[tail.len() - k..];
            t == &head[..k] && t.iter().all(|w| !w.is_empty())
        })
        .unwrap_or(0)
}

/// Removes words of collapsed runs starting at or after `chunk_end - COLLAPSED_TAIL_SECS`; returns words removed.
/// Segments that lose every word are removed; partly emptied segments are rebuilt from their kept words.
pub fn drop_collapsed_tail(segments: Vec<Segment>, chunk_end: f64) -> (Vec<Segment>, usize) {
    let times = clamped_times(&segments);
    let tail_start = chunk_end - COLLAPSED_TAIL_SECS;
    let mut dropped = vec![false; times.len()];
    let mut removed = 0;
    for (first, count) in collapsed_index_runs(&segments, COLLAPSED_MIN_WORDS) {
        if times[first].0 >= tail_start {
            dropped[first..first + count].fill(true);
            removed += count;
        }
    }
    if removed == 0 {
        return (segments, 0);
    }
    let mut out = Vec::with_capacity(segments.len());
    let mut flat = 0;
    for seg in segments {
        let gone = &dropped[flat..flat + seg.words.len()];
        flat += gone.len();
        if gone.iter().all(|d| !*d) {
            out.push(seg);
        } else if !gone.iter().all(|d| *d) {
            let words: Vec<Word> = seg
                .words
                .iter()
                .zip(gone)
                .filter(|(_, d)| !**d)
                .map(|(w, _)| w.clone())
                .collect();
            out.push(with_words(seg, words));
        }
    }
    (out, removed)
}

/// Words inside collapsed runs plus words dropped by the repetition guard.
pub fn damage(segments: &[Segment]) -> usize {
    let collapsed: usize = collapsed_runs(segments, COLLAPSED_REPAIR_MIN_WORDS)
        .iter()
        .map(|(_, n)| n)
        .sum();
    let (_, reports) = guard_repetitions(segments.to_vec());
    let dropped: usize = reports.iter().map(|r| r.dropped_words).sum();
    collapsed + dropped
}

/// Aligns token-built words to the whitespace words of the text and drops the flagged ones.
fn surviving_words(words: &[Word], text_words: &[&str], dropped: &[bool]) -> Vec<Word> {
    let mut out = Vec::new();
    let mut wi = 0;
    for (tw, drop) in text_words.iter().zip(dropped) {
        if wi < words.len() && strip_punct(tw) == words[wi].word {
            if !drop {
                out.push(words[wi].clone());
            }
            wi += 1;
        }
    }
    out
}

/// Orders words, runs the guard over the whole transcript and renumbers segment ids.
pub fn finalize_segments(mut segments: Vec<Segment>) -> (Vec<Segment>, Vec<RepetitionReport>) {
    let mut last_start = f64::NEG_INFINITY;
    for w in segments.iter_mut().flat_map(|s| s.words.iter_mut()) {
        w.start = w.start.max(last_start);
        w.end = w.end.max(w.start);
        last_start = w.start;
    }
    let (mut segments, reports) = guard_repetitions(segments);
    for (i, s) in segments.iter_mut().enumerate() {
        s.id = i;
    }
    (segments, reports)
}

#[cfg(test)]
mod tests;
