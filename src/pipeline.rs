//! Pure pipeline logic with no model access: chunk planning, words from tokens,
//! the repetition guard, final assembly and the initial-prompt seam.

use serde::{Deserialize, Serialize};

use crate::audio::SAMPLE_RATE;

const SR: usize = SAMPLE_RATE as usize;
/// Longest chunk handed to whisper, in samples (120 s).
pub const MAX_CHUNK: usize = 120 * SR;
/// Whisper's minimum input (1 s); shorter VAD chunks are widened to this.
pub const MIN_CHUNK: usize = SR;
/// Windowed mode never advances less than this (30 s).
pub const MIN_ADVANCE: usize = 30 * SR;
const VAD_PAD: usize = SR / 5;
const VAD_MERGE_GAP: usize = 2 * SR;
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

/// How vocabulary terms are written into whisper's initial prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PromptStyle {
    #[default]
    Sentence,
    List,
}

/// "We talked about A, B and C." One term: "We talked about A." Two: "We talked about A and B." No terms: "".
pub fn sentence(terms: &[String]) -> String {
    let Some((last, head)) = terms.split_last() else {
        return String::new();
    };
    let mut out = String::from("We talked about ");
    if !head.is_empty() {
        out.push_str(&head.join(", "));
        out.push_str(" and ");
    }
    out.push_str(last);
    out.push('.');
    out
}

/// Request keywords and prompt that do not fit whisper's prompt window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptTooLong {
    pub needed: usize,
    pub limit: usize,
}

/// Profile terms, keywords, then the request prompt, in `style`. Over `limit` tokens (per `count`) profile
/// terms drop from the end; with keywords, a prompt over `limit` even without them is an error.
pub fn build_initial_prompt(
    terms: &[String],
    keywords: &[String],
    request: Option<&str>,
    style: PromptStyle,
    limit: usize,
    count: &dyn Fn(&str) -> usize,
) -> Result<Option<String>, PromptTooLong> {
    let request = request.map(str::trim).filter(|p| !p.is_empty());
    let prompt_list = match style {
        PromptStyle::Sentence => request
            .map(prompt_terms)
            .filter(|t| t.len() >= 2)
            .unwrap_or_default(),
        PromptStyle::List => Vec::new(),
    };
    let prose = if prompt_list.is_empty() {
        request
    } else {
        None
    };
    let keyword_keys: Vec<String> = keywords.iter().map(|k| k.to_lowercase()).collect();
    let request_terms: Vec<String> = keywords
        .iter()
        .cloned()
        .chain(
            prompt_list
                .into_iter()
                .filter(|t| !keyword_keys.contains(&t.to_lowercase())),
        )
        .collect();
    let profile: Vec<String> = if request_terms.is_empty() {
        terms.to_vec()
    } else {
        let lower: Vec<String> = request_terms.iter().map(|t| t.to_lowercase()).collect();
        terms
            .iter()
            .filter(|t| !lower.contains(&t.to_lowercase()))
            .cloned()
            .collect()
    };
    let compose = |n: usize| -> String {
        let all: Vec<String> = profile[..n].iter().chain(&request_terms).cloned().collect();
        let head = match style {
            PromptStyle::List => all.join(", "),
            PromptStyle::Sentence => sentence(&all),
        };
        [head.as_str(), prose.unwrap_or_default()]
            .into_iter()
            .filter(|p| !p.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    };
    if !keywords.is_empty() {
        let needed = count(&compose(0));
        if needed > limit {
            return Err(PromptTooLong { needed, limit });
        }
    }
    let (mut lo, mut hi) = (0usize, profile.len());
    if hi > 0 && count(&compose(hi)) <= limit {
        lo = hi;
    }
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if count(&compose(mid)) <= limit {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let prompt = compose(lo);
    Ok((!prompt.is_empty()).then_some(prompt))
}

/// Byte length of the prefix of `text` that equals `term` ignoring case, if any.
fn match_len(text: &str, term: &str) -> Option<usize> {
    let mut chars = text.char_indices();
    for t in term.chars() {
        let (_, c) = chars.next()?;
        if !c.to_lowercase().eq(t.to_lowercase()) {
            return None;
        }
    }
    Some(chars.next().map_or(text.len(), |(i, _)| i))
}

/// Rewrites whole-word, case-insensitive matches of `terms` to their spelling, only for terms with an
/// uppercase letter after the first ("OKAPI", "DataGrid"); "Laravel" or "tmux" stay as decoded.
pub fn canonical_case(text: &str, terms: &[String]) -> String {
    let mut mixed: Vec<&str> = terms
        .iter()
        .map(|t| t.trim())
        .filter(|t| t.chars().skip(1).any(char::is_uppercase))
        .collect();
    if mixed.is_empty() {
        return text.to_string();
    }
    mixed.sort_by_key(|t| std::cmp::Reverse(t.chars().count()));
    let pairs: Vec<(&str, &str)> = mixed.into_iter().map(|t| (t, t)).collect();
    scan_words(text, 0..text.len(), &pairs, false)
}

/// Replaces whole words equal to a rule's `from`, ignoring case, with its `to`; longest `from`
/// first. A word glued into a compound such as a URL, an address or a path stays.
pub fn replace_words(text: &str, rules: &[(String, String)]) -> String {
    if rules.is_empty() {
        return text.to_string();
    }
    scan_words(text, 0..text.len(), &correction_pairs(rules), true)
}

fn correction_pairs(rules: &[(String, String)]) -> Vec<(&str, &str)> {
    let mut pairs: Vec<(&str, &str)> = rules
        .iter()
        .map(|(from, to)| (from.as_str(), to.as_str()))
        .collect();
    pairs.sort_by_key(|(from, _)| std::cmp::Reverse(from.chars().count()));
    pairs
}

/// Applies the rules to the text and the words of every segment.
pub fn correct_segments(segments: &mut [Segment], rules: &[(String, String)]) {
    if rules.is_empty() {
        return;
    }
    let pairs = correction_pairs(rules);
    for seg in segments {
        // A word lost its edge punctuation, so what it is glued to shows only in the text.
        let mut from = 0;
        for w in &mut seg.words {
            let token = w.word.trim();
            let Some(at) = seg.text[from..].find(token) else {
                w.word = replace_words(&w.word, rules);
                continue;
            };
            let span = from + at..from + at + token.len();
            from = span.end;
            let lead = w.word.len() - w.word.trim_start().len();
            let corrected = scan_words(&seg.text, span.clone(), &pairs, true);
            w.word.replace_range(lead..lead + span.len(), &corrected);
        }
        seg.text = replace_words(&seg.text, rules);
    }
}

/// True when a joiner next to `text[start..end]` makes it part of a longer token.
fn is_glued(text: &str, start: usize, end: usize) -> bool {
    fn joins(mut side: impl Iterator<Item = char>) -> bool {
        match side.next() {
            Some('@' | '/' | '\\' | '_') => true,
            Some('-' | '.' | ':') => side.next().is_some_and(char::is_alphanumeric),
            _ => false,
        }
    }
    joins(text[..start].chars().rev()) || joins(text[end..].chars())
}

/// One left-to-right pass over `text[range]`: at each word start the first matching `from` is
/// written as its `to`. The whole text decides where a word starts and ends.
fn scan_words(
    text: &str,
    range: std::ops::Range<usize>,
    pairs: &[(&str, &str)],
    skip_glued: bool,
) -> String {
    let mut out = String::with_capacity(range.len());
    let mut i = range.start;
    let mut prev_alnum = text[..i]
        .chars()
        .next_back()
        .is_some_and(char::is_alphanumeric);
    while i < range.end {
        let rest = &text[i..range.end];
        let found = if prev_alnum {
            None
        } else {
            pairs.iter().find_map(|&(from, to)| {
                let n = match_len(rest, from)?;
                let after_ok = !text[i + n..]
                    .chars()
                    .next()
                    .is_some_and(char::is_alphanumeric);
                (after_ok && !(skip_glued && is_glued(text, i, i + n))).then_some((n, to))
            })
        };
        if let Some((n, to)) = found {
            out.push_str(to);
            i += n;
            prev_alnum = true;
            continue;
        }
        let Some(c) = rest.chars().next() else { break };
        out.push(c);
        prev_alnum = c.is_alphanumeric();
        i += c.len_utf8();
    }
    out
}

/// Terms of a prompt that is a plain list (items split on ',' and '\n', 1 to 4 words, at most 40
/// chars, not ending in '.', '?' or '!'); an empty Vec when any item fails that, as for prose.
pub fn prompt_terms(prompt: &str) -> Vec<String> {
    let mut terms = Vec::new();
    for item in prompt.split([',', '\n']).map(str::trim) {
        if item.is_empty() {
            continue;
        }
        let words = item.split_whitespace().count();
        if words > 4 || item.chars().count() > 40 || item.ends_with(['.', '?', '!']) {
            return Vec::new();
        }
        terms.push(item.to_string());
    }
    terms
}

/// Padded, merged and split VAD regions (centiseconds) as sorted, disjoint spans.
fn vad_pieces(regions_cs: &[(f32, f32)], total: usize) -> Vec<Span> {
    let to_samples = |cs: f32| ((cs.max(0.0) as f64) * 160.0) as usize;
    let mut regions: Vec<Span> = regions_cs
        .iter()
        .filter(|(s, e)| s.is_finite() && e.is_finite())
        .map(|&(s, e)| Span {
            start: to_samples(s).min(total),
            end: to_samples(e).min(total),
        })
        .filter(|r| !r.is_empty())
        .map(|r| Span {
            start: r.start.saturating_sub(VAD_PAD),
            end: (r.end + VAD_PAD).min(total),
        })
        .collect();
    regions.sort_by_key(|r| r.start);

    let mut merged: Vec<Span> = Vec::new();
    for r in regions {
        match merged.last_mut() {
            Some(last) if r.start < last.end + VAD_MERGE_GAP => last.end = last.end.max(r.end),
            _ => merged.push(r),
        }
    }

    let mut pieces = Vec::new();
    for r in merged {
        let mut s = r.start;
        while r.end - s > MAX_CHUNK {
            pieces.push(Span {
                start: s,
                end: s + MAX_CHUNK,
            });
            s += MAX_CHUNK;
        }
        pieces.push(Span {
            start: s,
            end: r.end,
        });
    }
    pieces
}

/// A chunk's outer span (first piece start to last piece end) and the pieces inside it.
type Group = (Span, Vec<Span>);

/// VAD regions (centiseconds) to chunks: pad 200 ms, merge gaps under 2 s, split regions
/// over 120 s, group up to 120 s; chunks under 1 s are widened (audio under 1 s plans nothing).
pub fn plan_vad_chunks(regions_cs: &[(f32, f32)], total: usize) -> Vec<Span> {
    let mut chunks: Vec<Group> = Vec::new();
    for p in vad_pieces(regions_cs, total) {
        match chunks.last_mut() {
            Some((c, _)) if p.end - c.start <= MAX_CHUNK => c.end = p.end,
            _ => chunks.push((p, Vec::new())),
        }
    }
    widen_short_chunks(chunks, total)
        .into_iter()
        .map(|(c, _)| c)
        .collect()
}

/// Like plan_vad_chunks, but each chunk carries its pieces and is grouped by compacted length <= MAX_CHUNK.
pub fn plan_vad_chunks_compacted(
    regions_cs: &[(f32, f32)],
    total: usize,
) -> Vec<(Span, Vec<Span>)> {
    let mut chunks: Vec<Group> = Vec::new();
    let mut open_len = 0usize;
    for p in vad_pieces(regions_cs, total) {
        match chunks.last_mut() {
            Some((c, members)) if open_len + kept_gap(p.start - c.end) + p.len() <= MAX_CHUNK => {
                open_len += kept_gap(p.start - c.end) + p.len();
                c.end = p.end;
                members.push(p);
            }
            _ => {
                open_len = p.len();
                chunks.push((p, vec![p]));
            }
        }
    }
    widen_short_chunks(chunks, total)
}

/// Samples a gap of `gap` samples keeps once compacted.
fn kept_gap(gap: usize) -> usize {
    gap.min(2 * GAP_KEEP)
}

/// Centres a 1 s window on each short chunk, which then carries the window as its only piece;
/// a window that would overlap a neighbour is dropped.
fn widen_short_chunks(chunks: Vec<Group>, total: usize) -> Vec<Group> {
    if total < MIN_CHUNK {
        return Vec::new();
    }
    let spans: Vec<Span> = chunks.iter().map(|(c, _)| *c).collect();
    let mut out: Vec<Group> = Vec::with_capacity(chunks.len());
    for (i, (c, pieces)) in chunks.into_iter().enumerate() {
        if c.len() >= MIN_CHUNK {
            out.push((c, pieces));
            continue;
        }
        let start = ((c.start + c.end) / 2)
            .saturating_sub(MIN_CHUNK / 2)
            .min(total - MIN_CHUNK);
        let wide = Span {
            start,
            end: start + MIN_CHUNK,
        };
        let clear_before = i == 0 || spans[i - 1].end <= wide.start;
        let clear_after = spans.get(i + 1).is_none_or(|n| wide.end <= n.start);
        if clear_before && clear_after {
            out.push((wide, vec![wide]));
        }
    }
    out
}

/// One copied stretch: `len` samples from `orig` placed at `comp` in the compacted chunk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapEntry {
    pub comp: usize,
    pub orig: usize,
    pub len: usize,
}

/// Compacted audio plus the map back to original sample positions.
pub struct Compacted {
    pub audio: Vec<f32>,
    pub map: Vec<MapEntry>,
}

/// Copies `pieces` (sorted, disjoint, inside `audio`) back to back; a gap of at most
/// 2 * GAP_KEEP is kept whole, a longer one keeps GAP_KEEP from each side.
pub fn compact(audio: &[f32], pieces: &[Span]) -> Compacted {
    let mut out: Vec<f32> = Vec::new();
    let mut map: Vec<MapEntry> = Vec::new();
    let mut prev: Option<Span> = None;
    for &p in pieces {
        if let Some(q) = prev {
            let gap = p.start - q.end;
            if gap <= 2 * GAP_KEEP {
                copy_stretch(audio, &mut out, &mut map, q.end, gap);
            } else {
                copy_stretch(audio, &mut out, &mut map, q.end, GAP_KEEP);
                copy_stretch(audio, &mut out, &mut map, p.start - GAP_KEEP, GAP_KEEP);
            }
        }
        copy_stretch(audio, &mut out, &mut map, p.start, p.len());
        prev = Some(p);
    }
    Compacted { audio: out, map }
}

/// Appends `audio[orig..orig + len]` and its map entry; an empty stretch adds nothing.
fn copy_stretch(
    audio: &[f32],
    out: &mut Vec<f32>,
    map: &mut Vec<MapEntry>,
    orig: usize,
    len: usize,
) {
    if len == 0 {
        return;
    }
    map.push(MapEntry {
        comp: out.len(),
        orig,
        len,
    });
    out.extend_from_slice(&audio[orig..orig + len]);
}

/// Original time in seconds for a compacted time `t_secs`; monotonic, clamped to the last entry's end.
pub fn map_time(map: &[MapEntry], t_secs: f64) -> f64 {
    let Some(last) = map.last() else {
        return 0.0;
    };
    let end = (last.comp + last.len) as f64;
    // Rounded to the nearest sample so float error at a sample boundary cannot move a timestamp.
    let x = (t_secs * SR as f64).round().clamp(0.0, end) as usize;
    let i = map.partition_point(|e| e.comp <= x);
    let e = map[i.max(1) - 1];
    (e.orig + x.saturating_sub(e.comp).min(e.len)) as f64 / SR as f64
}

/// Maps every segment's start/end and every word's start/end through `map_time`, then adds `offset_secs`.
pub fn remap_segments(segments: Vec<Segment>, map: &[MapEntry], offset_secs: f64) -> Vec<Segment> {
    let at = |t: f64| map_time(map, t) + offset_secs;
    segments
        .into_iter()
        .map(|s| {
            let words: Vec<Word> = s
                .words
                .into_iter()
                .map(|w| Word {
                    start: at(w.start),
                    end: at(w.end),
                    ..w
                })
                .collect();
            // A segment edge inside a kept gap maps to the wrong piece; the words bound it instead.
            let (mut start, mut end) = (at(s.start), at(s.end));
            if let (Some(first), Some(last)) = (words.first(), words.last()) {
                start = start.max(first.start);
                end = end.min(last.end).max(start);
            }
            Segment {
                start,
                end,
                words,
                ..s
            }
        })
        .collect()
}

/// Static plan for jobs without VAD: back-to-back windows of at most `MAX_CHUNK`, the last
/// absorbing a remainder under 1 s. Audio under 1 s plans nothing.
pub fn plan_fixed_chunks(total: usize) -> Vec<Span> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while total - cursor >= MIN_CHUNK {
        let last = window_is_last(total, cursor);
        let end = if last { total } else { cursor + MAX_CHUNK };
        out.push(Span { start: cursor, end });
        cursor = end;
        if last {
            break;
        }
    }
    out
}

/// Windowed mode: the final chunk absorbs a remainder under 1 s so no tail is skipped.
pub fn window_is_last(total: usize, cursor: usize) -> bool {
    total - cursor <= MAX_CHUNK + MIN_CHUNK
}

/// How far the window cursor moves; a non-final chunk gives back its last segment
/// (decoded against a zero-padded tail) and the next chunk starts at that segment.
pub fn plan_advance(
    segments: &mut Vec<Segment>,
    chunk_start_secs: f64,
    slice_len: usize,
    is_last: bool,
    min_advance: usize,
) -> usize {
    if is_last || segments.len() < 2 {
        return slice_len;
    }
    let tail = segments.pop().expect("len >= 2");
    let advance = ((tail.start - chunk_start_secs).max(0.0) * f64::from(SAMPLE_RATE)) as usize;
    advance.clamp(min_advance.min(slice_len), slice_len)
}

/// One token of a decoded segment, in the units whisper.cpp reports (centiseconds).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenInfo {
    pub id: i32,
    pub bytes: Vec<u8>,
    pub t0: i64,
    pub t1: i64,
    pub t_dtw: i64,
    pub plog: f32,
}

fn is_punct(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(c as u32,
            0xA1 | 0xA7 | 0xAB | 0xB6 | 0xB7 | 0xBB | 0xBF
            | 0x2010..=0x2027 | 0x2030..=0x205E
            | 0x3001..=0x3003 | 0x3008..=0x3011
            | 0xFF01..=0xFF0F | 0xFF1A..=0xFF1F)
}

pub fn strip_punct(s: &str) -> &str {
    s.trim_matches(is_punct)
}

/// Groups text tokens (id below end-of-text) into words with absolute times.
pub fn words_from_tokens(
    tokens: &[TokenInfo],
    eot: i32,
    use_dtw: bool,
    offset_secs: f64,
    segment_end: f64,
) -> Vec<Word> {
    struct Acc {
        bytes: Vec<u8>,
        start: i64,
        end: i64,
    }
    let mut accs: Vec<Acc> = Vec::new();
    for t in tokens.iter().filter(|t| t.id < eot && !t.bytes.is_empty()) {
        let start = if use_dtw && t.t_dtw >= 0 {
            t.t_dtw
        } else {
            t.t0
        };
        if accs.is_empty() || t.bytes[0] == b' ' {
            accs.push(Acc {
                bytes: t.bytes.clone(),
                start,
                end: t.t1,
            });
        } else if let Some(a) = accs.last_mut() {
            a.bytes.extend_from_slice(&t.bytes);
            a.end = t.t1;
        }
    }
    let cs = |v: i64| offset_secs + v as f64 * 0.01;
    let mut out: Vec<Word> = Vec::new();
    let mut raw_ends: Vec<f64> = Vec::new();
    let mut last_start = f64::NEG_INFINITY;
    for a in accs {
        let text = String::from_utf8_lossy(&a.bytes);
        let word = strip_punct(text.trim());
        if word.is_empty() {
            continue;
        }
        let start = cs(a.start).max(last_start);
        last_start = start;
        raw_ends.push(cs(a.end));
        out.push(Word {
            word: word.to_string(),
            start,
            end: start,
        });
    }
    fix_word_ends(&mut out, &raw_ends, segment_end);
    out
}

/// End = max(t1, start) clamped to the next word's start; under 20 ms it becomes the next
/// word's start. A zero-length last word ends at the segment end.
fn fix_word_ends(words: &mut [Word], raw_ends: &[f64], segment_end: f64) {
    const MIN_WORD_SECS: f64 = 0.02;
    for i in 0..words.len() {
        let start = words[i].start;
        let mut end = raw_ends[i].max(start);
        match words.get(i + 1).map(|w| w.start) {
            Some(next) => {
                end = end.min(next);
                if end - start < MIN_WORD_SECS {
                    end = next;
                }
            }
            None => {
                if end <= start {
                    end = segment_end.max(start);
                }
            }
        }
        words[i].end = end;
    }
}

/// Mean log probability of the text tokens.
pub fn mean_logprob(tokens: &[TokenInfo], eot: i32) -> f64 {
    let (sum, n) = tokens
        .iter()
        .filter(|t| t.id < eot)
        .fold((0.0f64, 0usize), |(s, n), t| (s + f64::from(t.plog), n + 1));
    if n == 0 || !sum.is_finite() {
        0.0
    } else {
        sum / n as f64
    }
}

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

/// A silence this long between two words ends a sentence segment.
const SENTENCE_GAP_SECS: f64 = 1.0;
/// Longest sentence segment.
const SENTENCE_MAX_SECS: f64 = 30.0;
/// The most silence a segment takes in before its first word.
const SENTENCE_LEAD_SECS: f64 = 1.0;
/// Absorbs float error when word times are compared with the limits above.
const TIME_EPS: f64 = 1e-6;

/// True when `token` ends in sentence punctuation, closing quotes and brackets aside.
fn ends_sentence(token: &str) -> bool {
    token
        .trim_end_matches(['"', '\'', '\u{201d}', '\u{2019}', '\u{bb}', ')', ']', '}'])
        .ends_with(['.', '?', '!', '\u{2026}'])
}

/// A token that is only an opening quote or bracket.
fn is_opening(token: &str) -> bool {
    token.chars().all(|c| {
        matches!(
            c,
            '\u{ab}'
                | '('
                | '['
                | '{'
                | '\u{201c}'
                | '\u{2018}'
                | '\u{201e}'
                | '\u{bf}'
                | '\u{a1}'
                | '\u{300c}'
                | '\u{300e}'
        )
    })
}

/// A token that is only punctuation closing what stands before it.
fn is_trailing(token: &str) -> bool {
    token.chars().all(|c| {
        matches!(
            c,
            '.' | '?'
                | '!'
                | '\u{2026}'
                | ':'
                | ';'
                | ','
                | '%'
                | '\u{bb}'
                | '\u{201d}'
                | '\u{2019}'
                | ')'
                | ']'
                | '}'
                | '\u{300d}'
                | '\u{300f}'
        )
    })
}

fn push_token(segment: &mut Segment, token: &str) {
    segment.text.push(' ');
    segment.text.push_str(token);
}

/// The times of each token: the next word it equals, or `None`. `None` overall when a word is
/// left without its token.
fn token_times(tokens: &[&str], words: &[Word]) -> Option<Vec<Option<(f64, f64)>>> {
    let mut next = 0;
    let times = tokens
        .iter()
        .map(|token| {
            let word = words.get(next).filter(|w| w.word.trim() == *token)?;
            next += 1;
            Some((word.start, word.end.max(word.start)))
        })
        .collect();
    (next == words.len()).then_some(times)
}

/// Builds sentence segments piece by piece, carrying the last word's end across them.
#[derive(Default)]
struct Sentences<'a> {
    out: Vec<Segment>,
    prev_end: Option<f64>,
    tokens: Vec<&'a str>,
    /// Opening marks without a time, held for the segment of the next timed word.
    opening: Vec<&'a str>,
    words: Vec<Word>,
    start: Option<f64>,
    end: f64,
    /// `seek_cs` of the piece being read.
    seek_cs: i64,
}

impl<'a> Sentences<'a> {
    fn start_at(&self, first_word: f64) -> f64 {
        self.prev_end.map_or(first_word, |end| {
            end.max(first_word - SENTENCE_LEAD_SECS).min(first_word)
        })
    }

    fn word(&mut self, token: &str, start: f64, end: f64) {
        let word = strip_punct(token);
        if !word.is_empty() {
            self.words.push(Word {
                word: word.to_string(),
                start,
                end,
            });
        }
    }

    fn timed(&mut self, token: &'a str, start: f64, end: f64) {
        let full = self.start.is_some_and(|from| {
            start - self.end >= SENTENCE_GAP_SECS - TIME_EPS
                || end - from > SENTENCE_MAX_SECS + TIME_EPS
        });
        if full {
            self.close();
        }
        if self.start.is_none() {
            self.start = Some(self.start_at(start));
        }
        self.end = end;
        self.prev_end = Some(end);
        self.tokens.append(&mut self.opening);
        self.tokens.push(token);
        self.word(token, start, end);
    }

    /// Ends the open segment; without a timed token there is none and the text stays open.
    fn close(&mut self) {
        let Some(start) = self.start.take() else {
            return;
        };
        let words = std::mem::take(&mut self.words);
        self.out.push(Segment {
            id: 0,
            seek_cs: self.seek_cs,
            start,
            end: self.end,
            text: format!(" {}", std::mem::take(&mut self.tokens).join(" ")),
            tokens: Vec::new(),
            avg_logprob: 0.0,
            no_speech_prob: 0.0,
            words,
        });
    }

    fn piece(&mut self, piece: &'a Segment, spread: &mut usize) {
        let tokens: Vec<&str> = piece.text.split_whitespace().collect();
        if tokens.is_empty() {
            return;
        }
        self.seek_cs = piece.seek_cs;
        let times = if piece.words.is_empty() {
            *spread += tokens.len();
            let step = (piece.end - piece.start).max(0.0) / tokens.len() as f64;
            let at = |i: usize| piece.start + i as f64 * step;
            Some(
                (0..tokens.len())
                    .map(|i| Some((at(i), at(i + 1))))
                    .collect(),
            )
        } else {
            token_times(&tokens, &piece.words)
        };
        let first = self.out.len();
        match times {
            Some(times) => {
                for (token, time) in tokens.into_iter().zip(times) {
                    if time.is_none() && is_opening(token) {
                        self.opening.push(token);
                        continue;
                    }
                    // Closing punctuation never starts a segment.
                    if self.start.is_none()
                        && self.tokens.is_empty()
                        && self.opening.is_empty()
                        && is_trailing(token)
                        && let Some(last) = self.out[first..].last_mut()
                    {
                        push_token(last, token);
                        continue;
                    }
                    match time {
                        Some((start, end)) => self.timed(token, start, end),
                        None => {
                            self.tokens.append(&mut self.opening);
                            self.tokens.push(token);
                        }
                    }
                    if ends_sentence(token) {
                        self.close();
                    }
                }
                self.close();
                // Text after the last word has no time of its own: it stays with that word.
                self.tokens.append(&mut self.opening);
                if let Some(last) = self.out[first..].last_mut() {
                    for token in self.tokens.drain(..) {
                        push_token(last, token);
                    }
                }
            }
            // A word without its token: one segment, keeping every word the engine timed.
            None => {
                let start = piece.words[0].start;
                self.start = Some(self.start_at(start));
                for w in &piece.words {
                    self.end = w.end.max(w.start);
                    self.word(w.word.trim(), w.start, self.end);
                }
                self.prev_end = Some(self.end);
                self.tokens = tokens;
                self.close();
            }
        }
    }
}

/// Cuts decoded pieces (absolute times, words as the engine reported them) into sentence-sized
/// segments. Returns them with the number of tokens spread evenly over pieces that had no words.
pub fn sentence_segments(pieces: &[Segment]) -> (Vec<Segment>, usize) {
    let mut builder = Sentences::default();
    let mut spread = 0;
    for piece in pieces {
        builder.piece(piece, &mut spread);
    }
    (builder.out, spread)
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
