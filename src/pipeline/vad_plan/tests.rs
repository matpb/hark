//! Chunk planning, compaction and time mapping tests.

use super::*;
use crate::pipeline::MIN_ADVANCE;
use crate::pipeline::tests::{seg, timed};

#[test]
fn fixed_plan_is_contiguous_and_absorbs_a_short_tail() {
    assert!(plan_fixed_chunks(MIN_CHUNK - 1).is_empty());
    assert_eq!(plan_fixed_chunks(MIN_CHUNK).len(), 1);
    let total = 2 * MAX_CHUNK + 40 * SR;
    let plan = plan_fixed_chunks(total);
    assert_eq!(plan.len(), 3);
    assert_eq!(plan[0].start, 0);
    assert_eq!(plan.last().unwrap().end, total);
    for w in plan.windows(2) {
        assert_eq!(w[0].end, w[1].start);
    }
    let plan = plan_fixed_chunks(MAX_CHUNK + 500);
    assert_eq!(plan.len(), 1, "a tail under 1 s joins the last chunk");
    assert_eq!(plan[0].end, MAX_CHUNK + 500);
}

fn cs(secs: f32) -> f32 {
    secs * 100.0
}

#[test]
fn vad_regions_are_padded_and_clamped() {
    let total = 10 * SR;
    let c = plan_vad_chunks(&[(cs(0.05), cs(2.0)), (cs(9.9), cs(10.0))], total);
    assert_eq!(c.len(), 1);
    assert_eq!(c[0].start, 0);
    assert_eq!(c[0].end, total);
    let c = plan_vad_chunks(&[(cs(3.0), cs(4.5))], total);
    assert_eq!(
        c,
        vec![Span {
            start: 3 * SR - VAD_PAD,
            end: 4 * SR + SR / 2 + VAD_PAD
        }]
    );
}

#[test]
fn vad_gaps_under_two_seconds_merge_and_over_stay_split() {
    let total = 60 * SR;
    let merged = plan_vad_chunks(&[(cs(1.0), cs(3.0)), (cs(4.5), cs(6.0))], total);
    assert_eq!(merged.len(), 1);
    let rr = &[(cs(1.0), cs(3.0)), (cs(9.0), cs(11.0))];
    let grouped = plan_vad_chunks(rr, total);
    assert_eq!(grouped.len(), 1, "split regions still group into one chunk");
    assert_eq!(grouped[0].start, SR - VAD_PAD);
    assert_eq!(grouped[0].end, 11 * SR + VAD_PAD);
}

#[test]
fn vad_groups_up_to_120_seconds_then_starts_a_new_chunk() {
    let total = 400 * SR;
    let regions = [
        (cs(10.0), cs(20.0)),
        (cs(100.0), cs(110.0)),
        (cs(140.0), cs(150.0)),
        (cs(300.0), cs(310.0)),
    ];
    let c = plan_vad_chunks(&regions, total);
    assert_eq!(c.len(), 3);
    assert!(c.iter().all(|s| s.len() <= MAX_CHUNK));
    assert_eq!(c[0].start, 10 * SR - VAD_PAD);
    assert_eq!(c[0].end, 110 * SR + VAD_PAD);
    assert_eq!(c[1].start, 140 * SR - VAD_PAD);
}

#[test]
fn vad_region_over_120_seconds_is_split_at_hard_boundaries() {
    let total = 400 * SR;
    let c = plan_vad_chunks(&[(cs(10.0), cs(300.0))], total);
    assert_eq!(c.len(), 3);
    assert!(c.iter().all(|s| s.len() <= MAX_CHUNK));
    assert_eq!(c[1].start, c[0].end);
    assert_eq!(c[2].start, c[1].end);
    assert_eq!(c[2].end, 300 * SR + VAD_PAD);
}

#[test]
fn vad_no_regions_or_tiny_chunks_plan_nothing() {
    assert!(plan_vad_chunks(&[], 10 * SR).is_empty());
    assert_eq!(plan_vad_chunks(&[(cs(1.0), cs(1.2))], 10 * SR).len(), 1);
    assert!(plan_vad_chunks(&[(f32::NAN, 5.0), (5.0, f32::INFINITY)], 10 * SR).is_empty());
    assert!(plan_vad_chunks(&[(cs(5.0), cs(4.0))], 10 * SR).is_empty());
}

#[test]
fn window_plan_advance_drops_the_tail_and_respects_the_minimum() {
    let mut segs = vec![
        seg(0.0, 50.0, "a"),
        seg(50.0, 100.0, "b"),
        seg(100.0, 119.0, "c"),
    ];
    let adv = plan_advance(&mut segs, 0.0, MAX_CHUNK, false, MIN_ADVANCE);
    assert_eq!(segs.len(), 2);
    assert_eq!(adv, 100 * SR);
    let mut segs = vec![seg(0.0, 5.0, "a"), seg(6.0, 9.0, "b")];
    assert_eq!(
        plan_advance(&mut segs, 0.0, MAX_CHUNK, false, MIN_ADVANCE),
        MIN_ADVANCE
    );
    let mut segs = vec![seg(0.0, 5.0, "a"), seg(6.0, 9.0, "b")];
    assert_eq!(
        plan_advance(&mut segs, 0.0, MAX_CHUNK, true, MIN_ADVANCE),
        MAX_CHUNK
    );
    assert_eq!(segs.len(), 2);
    let mut one = vec![seg(0.0, 100.0, "a")];
    assert_eq!(
        plan_advance(&mut one, 0.0, MAX_CHUNK, false, MIN_ADVANCE),
        MAX_CHUNK
    );
    let mut segs = vec![seg(0.0, 1.0, "a"), seg(500.0, 501.0, "b")];
    assert_eq!(plan_advance(&mut segs, 0.0, 16_000, false, 0), 16_000);
}

#[test]
fn window_last_absorbs_a_short_remainder() {
    assert!(window_is_last(MAX_CHUNK, 0));
    assert!(window_is_last(MAX_CHUNK + MIN_CHUNK, 0));
    assert!(!window_is_last(MAX_CHUNK + MIN_CHUNK + 1, 0));
}

#[test]
fn a_short_chunk_is_widened_to_one_second_centered_on_the_speech() {
    let total = 60 * SR;
    let c = plan_vad_chunks(&[(cs(30.0), cs(30.3))], total);
    assert_eq!(c.len(), 1);
    assert_eq!(c[0].len(), MIN_CHUNK);
    let mid = (c[0].start + c[0].end) / 2;
    assert!(mid.abs_diff(30 * SR + SR * 3 / 20) <= 1, "{c:?}");
}

#[test]
fn a_widened_chunk_is_clamped_to_the_buffer() {
    let total = 10 * SR;
    let head = plan_vad_chunks(&[(cs(0.0), cs(0.1))], total);
    assert_eq!(
        head,
        vec![Span {
            start: 0,
            end: MIN_CHUNK
        }]
    );
    let tail = plan_vad_chunks(&[(cs(9.95), cs(10.0))], total);
    assert_eq!(
        tail,
        vec![Span {
            start: total - MIN_CHUNK,
            end: total
        }]
    );
}

#[test]
fn audio_under_one_second_plans_nothing() {
    assert!(plan_vad_chunks(&[(cs(0.1), cs(0.5))], SR - 1).is_empty());
    assert_eq!(plan_vad_chunks(&[(cs(0.1), cs(0.5))], SR).len(), 1);
}

#[test]
fn a_widened_chunk_that_would_overlap_a_neighbour_is_dropped() {
    let total = 400 * SR;
    let c = plan_vad_chunks(&[(cs(10.0), cs(130.4)), (cs(130.5), cs(131.0))], total);
    assert!(c.iter().all(|s| s.len() >= MIN_CHUNK));
    assert!(c.windows(2).all(|p| p[0].end <= p[1].start), "{c:?}");
}

fn ramp(n: usize) -> Vec<f32> {
    (0..n).map(|i| i as f32).collect()
}

fn span(start: usize, end: usize) -> Span {
    Span { start, end }
}

/// Compacted length by brute force: piece lengths plus each gap kept up to 2 * GAP_KEEP.
fn compacted_len(pieces: &[Span]) -> usize {
    let mut n = 0;
    for (i, p) in pieces.iter().enumerate() {
        n += p.len();
        if i > 0 {
            n += (p.start - pieces[i - 1].end).min(2 * GAP_KEEP);
        }
    }
    n
}

fn assert_secs(got: f64, want: f64) {
    assert!((got - want).abs() < 1e-9, "got {got}, want {want}");
}

fn secs(samples: usize) -> f64 {
    samples as f64 / SR as f64
}

/// Original sample of compacted sample `c` for the fixture pieces [0, 16000) and
/// [80000, 96000) with kept gap sides `k`; an independent statement of the mapping.
fn orig_of(c: usize, k: usize) -> usize {
    let head_end = 16_000 + k;
    let tail_end = 16_000 + 2 * k;
    if c < head_end {
        c
    } else if c < tail_end {
        80_000 - k + (c - head_end)
    } else {
        80_000 + (c - tail_end)
    }
}

/// Pieces [0, 1 s) and [5 s, 6 s) of a 6.25 s ramp: a 4 s gap, compacted to 2 * GAP_KEEP.
fn long_gap_map() -> Vec<MapEntry> {
    compact(&ramp(100_000), &[span(0, 16_000), span(80_000, 96_000)]).map
}

#[test]
fn compact_keeps_the_head_and_tail_of_a_long_gap() {
    let k = GAP_KEEP;
    let audio = ramp(100_000);
    let c = compact(&audio, &[span(0, 16_000), span(80_000, 96_000)]);
    assert_eq!(c.audio.len(), 32_000 + 2 * k);
    assert_eq!(
        c.map,
        vec![
            MapEntry {
                comp: 0,
                orig: 0,
                len: 16_000
            },
            MapEntry {
                comp: 16_000,
                orig: 16_000,
                len: k
            },
            MapEntry {
                comp: 16_000 + k,
                orig: 80_000 - k,
                len: k
            },
            MapEntry {
                comp: 16_000 + 2 * k,
                orig: 80_000,
                len: 16_000
            },
        ]
    );
    let want: Vec<f32> = (0..16_000)
        .chain(16_000..16_000 + k)
        .chain(80_000 - k..80_000)
        .chain(80_000..96_000)
        .map(|i| i as f32)
        .collect();
    assert_eq!(c.audio, want);
}

#[test]
fn compact_keeps_a_short_gap_whole() {
    let k = GAP_KEEP;
    let audio = ramp(32_000 + k);
    let c = compact(&audio, &[span(0, 16_000), span(16_000 + k, 32_000 + k)]);
    assert_eq!(c.audio.len(), 32_000 + k);
    assert_eq!(
        c.map,
        vec![
            MapEntry {
                comp: 0,
                orig: 0,
                len: 16_000
            },
            MapEntry {
                comp: 16_000,
                orig: 16_000,
                len: k
            },
            MapEntry {
                comp: 16_000 + k,
                orig: 16_000 + k,
                len: 16_000
            },
        ]
    );
}

#[test]
fn compact_switches_to_two_halves_just_past_the_whole_gap_limit() {
    let k = GAP_KEEP;
    let audio = ramp(32_001 + 2 * k);
    let whole = compact(
        &audio,
        &[span(0, 16_000), span(16_000 + 2 * k, 32_000 + 2 * k)],
    );
    assert_eq!(
        whole.map.len(),
        3,
        "a gap of exactly 2 * GAP_KEEP is kept whole"
    );
    assert_eq!(
        whole.map[1],
        MapEntry {
            comp: 16_000,
            orig: 16_000,
            len: 2 * k
        }
    );
    let split = compact(
        &audio,
        &[span(0, 16_000), span(16_001 + 2 * k, 32_001 + 2 * k)],
    );
    assert_eq!(
        split.map,
        vec![
            MapEntry {
                comp: 0,
                orig: 0,
                len: 16_000
            },
            MapEntry {
                comp: 16_000,
                orig: 16_000,
                len: k
            },
            MapEntry {
                comp: 16_000 + k,
                orig: 16_001 + k,
                len: k
            },
            MapEntry {
                comp: 16_000 + 2 * k,
                orig: 16_001 + 2 * k,
                len: 16_000
            },
        ]
    );
}

#[test]
fn compact_of_one_piece_or_none() {
    let audio = ramp(50_000);
    let one = compact(&audio, &[span(1_000, 1_500)]);
    assert_eq!(
        one.map,
        vec![MapEntry {
            comp: 0,
            orig: 1_000,
            len: 500
        }]
    );
    let want: Vec<f32> = (1_000..1_500).map(|i| i as f32).collect();
    assert_eq!(one.audio, want);
    let none = compact(&audio, &[]);
    assert!(none.audio.is_empty() && none.map.is_empty());
}

#[test]
fn map_time_matches_the_contract_examples() {
    let k = GAP_KEEP;
    let map = long_gap_map();
    let at = |c: usize| map_time(&map, secs(c));
    assert_secs(at(0), 0.0);
    assert_secs(at(SR / 2), 0.5);
    assert_secs(at(16_000 + k / 2), secs(16_000 + k / 2));
    assert_secs(at(16_000 + k), secs(80_000 - k));
    assert_secs(at(16_000 + k + k / 2), secs(80_000 - k + k / 2));
    assert_secs(at(16_000 + 2 * k + 1_600), 5.1);
    assert_secs(at(32_000 + 2 * k), 6.0);
    assert_secs(at(32_000 + 2 * k + SR), 6.0);
    assert_secs(map_time(&[], 1.0), 0.0);
    for c in 0..=32_000 + 2 * k {
        assert_secs(at(c), secs(orig_of(c, k)));
    }
}

#[test]
fn map_time_never_goes_back() {
    let map = long_gap_map();
    let mut prev = f64::NEG_INFINITY;
    for k in 0..=3_000 {
        let v = map_time(&map, k as f64 * 0.001);
        assert!(v >= prev, "went back at step {k}: {prev} -> {v}");
        prev = v;
    }
}

#[test]
fn remap_segments_maps_words_and_keeps_them_monotonic() {
    let k = GAP_KEEP;
    // Compacted sample ranges: piece 1, head of the gap, tail of the gap, piece 2.
    let ranges = [
        ("a", 8_000, 14_400),
        ("b", 16_000 + k / 4, 16_000 + k / 2),
        ("c", 16_000 + k, 16_000 + k + 1_600),
        ("d", 16_000 + 2 * k + 1_600, 16_000 + 2 * k + 3_200),
    ];
    let words: Vec<(&str, f64, f64)> = ranges
        .iter()
        .map(|&(w, s, e)| (w, secs(s), secs(e)))
        .collect();
    let seg = timed(&words);
    let out = remap_segments(vec![seg.clone()], &long_gap_map(), 2.0);
    assert_eq!(out.len(), 1);
    assert_secs(out[0].start, secs(orig_of(8_000, k)) + 2.0);
    assert_secs(out[0].end, secs(orig_of(16_000 + 2 * k + 3_200, k)) + 2.0);
    assert_eq!(out[0].text, seg.text);
    assert_eq!(out[0].words.len(), ranges.len());
    for (w, &(word, s, e)) in out[0].words.iter().zip(&ranges) {
        assert_eq!(w.word, word);
        assert_secs(w.start, secs(orig_of(s, k)) + 2.0);
        assert_secs(w.end, secs(orig_of(e, k)) + 2.0);
    }
    for pair in out[0].words.windows(2) {
        assert!(pair[1].start >= pair[0].start);
        assert!(pair[0].end <= pair[1].start + 1e-9);
    }
}

#[test]
fn remap_segments_bounds_a_segment_by_its_words() {
    let k = GAP_KEEP;
    // The raw start sits in the head of the gap; the words sit in piece 2.
    let raw_start = 16_000 + k / 2;
    let first = 16_000 + 2 * k + 800;
    let last_end = 16_000 + 2 * k + 6_000;
    let bounded = Segment {
        start: secs(raw_start),
        end: secs(32_000 + 2 * k),
        words: vec![
            Word {
                word: "one".into(),
                start: secs(first),
                end: secs(first + 1_600),
            },
            Word {
                word: "two".into(),
                start: secs(first + 3_200),
                end: secs(last_end),
            },
        ],
        ..seg(0.0, 0.0, "")
    };
    assert!(
        secs(orig_of(raw_start, k)) < secs(orig_of(first, k)),
        "the raw start must map before the first word"
    );
    let out = remap_segments(vec![bounded], &long_gap_map(), 0.0);
    let s = &out[0];
    assert_eq!(s.words[0].start, secs(orig_of(first, k)));
    assert_eq!(s.start, s.words[0].start);
    assert_eq!(s.words[1].end, secs(orig_of(last_end, k)));
    assert_eq!(
        s.end, s.words[1].end,
        "end is the last word's end, not the raw end"
    );

    let bare = Segment {
        start: secs(raw_start),
        end: secs(16_000 + k + k / 2),
        ..seg(0.0, 0.0, "")
    };
    let out = remap_segments(vec![bare], &long_gap_map(), 1.0);
    assert!(out[0].words.is_empty());
    assert_secs(out[0].start, secs(orig_of(raw_start, k)) + 1.0);
    assert_secs(out[0].end, secs(orig_of(16_000 + k + k / 2, k)) + 1.0);
}

#[test]
fn remap_segments_handles_a_long_transcript() {
    let words: Vec<(&str, f64, f64)> = (0..8_000)
        .map(|k| {
            let s = k as f64 * 0.0003;
            ("w", s, s + 0.0002)
        })
        .collect();
    let out = remap_segments(vec![timed(&words)], &long_gap_map(), 0.0);
    assert_eq!(out[0].words.len(), 8_000);
    assert!(out[0].words.windows(2).all(|p| p[0].start <= p[1].start));
}

#[test]
fn vad_plan_keeps_its_output_for_grouped_regions() {
    let total = 400 * SR;
    let regions = [
        (cs(10.0), cs(20.0)),
        (cs(100.0), cs(110.0)),
        (cs(140.0), cs(150.0)),
        (cs(300.0), cs(310.0)),
    ];
    assert_eq!(
        plan_vad_chunks(&regions, total),
        vec![
            span(156_800, 1_763_200),
            span(2_236_800, 2_403_200),
            span(4_796_800, 4_963_200),
        ]
    );
}

#[test]
fn compacted_plan_splits_three_fifty_second_regions_into_two_chunks() {
    let total = 240 * SR;
    let regions = [
        (cs(10.0), cs(60.0)),
        (cs(90.0), cs(140.0)),
        (cs(170.0), cs(220.0)),
    ];
    let piece = |a: usize, b: usize| span(a * SR - VAD_PAD, b * SR + VAD_PAD);
    let plan = plan_vad_chunks_compacted(&regions, total);
    assert_eq!(
        plan,
        vec![
            (
                span(10 * SR - VAD_PAD, 140 * SR + VAD_PAD),
                vec![piece(10, 60), piece(90, 140)]
            ),
            (
                span(170 * SR - VAD_PAD, 220 * SR + VAD_PAD),
                vec![piece(170, 220)]
            ),
        ]
    );
    let piece_len = 50 * SR + 2 * VAD_PAD;
    assert_eq!(compacted_len(&plan[0].1), 2 * piece_len + 2 * GAP_KEEP);
    assert_eq!(compacted_len(&plan[1].1), piece_len);
    for (outer, pieces) in &plan {
        assert!(
            pieces
                .iter()
                .all(|p| outer.start <= p.start && p.end <= outer.end)
        );
    }
}

#[test]
fn compacted_plan_joins_regions_whose_raw_span_exceeds_two_minutes() {
    let total = 200 * SR;
    let regions = [(cs(10.0), cs(60.0)), (cs(85.0), cs(135.0))];
    let plan = plan_vad_chunks_compacted(&regions, total);
    assert_eq!(
        plan,
        vec![(
            span(10 * SR - VAD_PAD, 135 * SR + VAD_PAD),
            vec![
                span(10 * SR - VAD_PAD, 60 * SR + VAD_PAD),
                span(85 * SR - VAD_PAD, 135 * SR + VAD_PAD),
            ]
        )]
    );
    assert_eq!(
        plan_vad_chunks(&regions, total).len(),
        2,
        "the raw span is 125.4 s"
    );
}

#[test]
fn compacted_plan_keeps_all_pieces_of_a_group_that_fits_compacted() {
    let total = 400 * SR;
    let regions = [
        (cs(10.0), cs(20.0)),
        (cs(100.0), cs(110.0)),
        (cs(140.0), cs(150.0)),
        (cs(300.0), cs(310.0)),
    ];
    assert_eq!(
        plan_vad_chunks_compacted(&regions, total),
        vec![(
            span(156_800, 4_963_200),
            vec![
                span(156_800, 323_200),
                span(1_596_800, 1_763_200),
                span(2_236_800, 2_403_200),
                span(4_796_800, 4_963_200),
            ]
        )]
    );
}

#[test]
fn compacted_plan_widens_a_short_chunk_into_its_own_piece() {
    let total = 60 * SR;
    let regions = [(cs(30.0), cs(30.3))];
    assert_eq!(
        plan_vad_chunks_compacted(&regions, total),
        vec![(span(474_400, 490_400), vec![span(474_400, 490_400)])]
    );
    assert_eq!(
        plan_vad_chunks(&regions, total),
        vec![span(474_400, 490_400)]
    );
}

#[test]
fn compacted_plan_plans_nothing_without_regions_or_audio() {
    assert!(plan_vad_chunks_compacted(&[], 10 * SR).is_empty());
    assert!(plan_vad_chunks_compacted(&[(cs(0.1), cs(0.5))], SR - 1).is_empty());
    assert!(plan_vad_chunks_compacted(&[(f32::NAN, 5.0)], 10 * SR).is_empty());
}

#[test]
fn compacted_plan_fills_each_chunk_to_the_limit_on_a_long_recording() {
    // Regions of 1 s every 5 s: each piece is 1.4 s and each gap keeps min(gap, 2 * GAP_KEEP).
    let k = GAP_KEEP;
    let piece = SR + 2 * VAD_PAD;
    let kept = (5 * SR - piece).min(2 * k);
    let per_group = (MAX_CHUNK + kept) / (piece + kept);
    let regions: Vec<(f32, f32)> = (0..2_000)
        .map(|i| ((500 * i + 100) as f32, (500 * i + 200) as f32))
        .collect();
    let plan = plan_vad_chunks_compacted(&regions, 10_000 * SR);
    let sizes: Vec<usize> = plan.iter().map(|(_, p)| p.len()).collect();
    let groups = 2_000usize.div_ceil(per_group);
    assert_eq!(sizes.len(), groups);
    assert!(sizes[..groups - 1].iter().all(|&n| n == per_group));
    assert_eq!(sizes[groups - 1], 2_000 - (groups - 1) * per_group);
    assert_eq!(sizes.iter().sum::<usize>(), 2_000);
    assert_eq!(plan[0].0.start, SR - VAD_PAD);
    assert_eq!(
        compacted_len(&plan[0].1),
        per_group * piece + (per_group - 1) * kept
    );
    assert!(plan.iter().all(|(_, p)| compacted_len(p) <= MAX_CHUNK));
    assert!(
        (per_group + 1) * piece + per_group * kept > MAX_CHUNK,
        "one more piece must not fit"
    );
}
