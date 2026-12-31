//! Chunk planning from VAD regions or fixed windows, and the map back from compacted audio.

use super::{GAP_KEEP, MAX_CHUNK, MIN_CHUNK, SR, Segment, Span, Word};
use crate::audio::SAMPLE_RATE;

const VAD_PAD: usize = SR / 5;
const VAD_MERGE_GAP: usize = 2 * SR;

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

#[cfg(test)]
mod tests;
