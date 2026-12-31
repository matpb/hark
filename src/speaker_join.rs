//! Assigns each transcribed word to a speaker slot inside the Them track.
//!
//! Pure: the turns come from a diarizer, outside this module. Nothing here reads audio or storage.

use serde::{Deserialize, Serialize};

/// Largest gap between a word and a turn that still lets the turn claim the word.
const EDGE_TOLERANCE_MS: i64 = 250;

/// A word's span in milliseconds of the audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JoinWord {
    pub start_ms: i64,
    pub end_ms: i64,
}

/// One stretch of speech by one speaker slot, in milliseconds of the track.
/// Also a turn of `diarization.json`, so the field names and order are part of that file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Turn {
    pub slot: u8,
    pub start_ms: i64,
    pub end_ms: i64,
}

/// The slot of each word, same length and order as `words`. `None` only when `turns` is empty.
pub fn join(words: &[JoinWord], turns: &[Turn]) -> Vec<Option<u8>> {
    if turns.is_empty() {
        return vec![None; words.len()];
    }
    let mut slots: Vec<Option<u8>> = words
        .iter()
        .map(|word| by_overlap(word, turns).or_else(|| by_edge(word, turns)))
        .collect();
    if !words.is_empty() && slots.iter().all(Option::is_none) {
        slots[0] = closest(&words[0], turns).map(|(_, slot)| slot);
    }
    fill_from_neighbours(&mut slots);
    slots
}

/// The slot with the most overlap in ms; a zero-length word scores 0 against any turn holding its instant.
fn by_overlap(word: &JoinWord, turns: &[Turn]) -> Option<u8> {
    let mut totals: [Option<i64>; 256] = [None; 256];
    for turn in turns {
        if let Some(ms) = overlap_ms(word, turn) {
            let total = totals[usize::from(turn.slot)].get_or_insert(0);
            *total = total.saturating_add(ms);
        }
    }
    totals
        .iter()
        .enumerate()
        .filter_map(|(slot, total)| total.map(|total| (total, slot as u8)))
        .max_by_key(|&(total, slot)| (total, std::cmp::Reverse(slot)))
        .map(|(_, slot)| slot)
}

/// `None` when the turn does not overlap the word.
fn overlap_ms(word: &JoinWord, turn: &Turn) -> Option<i64> {
    if word.start_ms == word.end_ms {
        let at = word.start_ms;
        return (turn.start_ms <= at && at <= turn.end_ms).then_some(0);
    }
    let ms = word
        .end_ms
        .min(turn.end_ms)
        .saturating_sub(word.start_ms.max(turn.start_ms));
    (ms > 0).then_some(ms)
}

/// The slot of the nearest turn, when its gap is within the edge tolerance.
fn by_edge(word: &JoinWord, turns: &[Turn]) -> Option<u8> {
    closest(word, turns)
        .filter(|&(gap, _)| gap <= EDGE_TOLERANCE_MS)
        .map(|(_, slot)| slot)
}

/// The gap and slot of the nearest turn, the earlier one on a tie.
fn closest(word: &JoinWord, turns: &[Turn]) -> Option<(i64, u8)> {
    turns
        .iter()
        .map(|turn| (gap_ms(word, turn), turn.start_ms, turn.slot))
        .min_by_key(|&(gap, start, _)| (gap, start))
        .map(|(gap, _, slot)| (gap, slot))
}

/// Milliseconds between the word's interval and the turn's, zero when they touch or overlap.
fn gap_ms(word: &JoinWord, turn: &Turn) -> i64 {
    turn.start_ms
        .saturating_sub(word.end_ms)
        .max(word.start_ms.saturating_sub(turn.end_ms))
        .max(0)
}

/// Unassigned words take the previous word's slot, or the next assigned word's when none precedes them.
fn fill_from_neighbours(slots: &mut [Option<u8>]) {
    for i in 1..slots.len() {
        if slots[i].is_none() {
            slots[i] = slots[i - 1];
        }
    }
    if let Some(first) = slots.iter().position(Option::is_some) {
        let slot = slots[first];
        slots[..first].fill(slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(start_ms: i64, end_ms: i64) -> JoinWord {
        JoinWord { start_ms, end_ms }
    }

    fn t(slot: u8, start_ms: i64, end_ms: i64) -> Turn {
        Turn {
            slot,
            start_ms,
            end_ms,
        }
    }

    #[test]
    fn one_word_inside_one_turn_takes_that_slot() {
        assert_eq!(join(&[w(0, 400)], &[t(0, 0, 1_000)]), vec![Some(0)]);
    }

    #[test]
    fn length_and_order_follow_the_words() {
        let words = [w(0, 100), w(200, 300), w(400, 500)];
        let turns = [t(1, 0, 150), t(0, 350, 600)];
        assert_eq!(join(&words, &turns), vec![Some(1), Some(1), Some(0)]);
    }

    #[test]
    fn the_longest_overlap_wins() {
        let turns = [t(0, 0, 300), t(1, 300, 1_000)];
        assert_eq!(join(&[w(0, 400)], &turns), vec![Some(0)]);
    }

    #[test]
    fn overlap_is_summed_across_all_turns_of_a_slot() {
        // Slot 0 overlaps 100 + 100 = 200 ms; slot 1 overlaps 150 ms in one turn.
        let turns = [t(1, 100, 250), t(0, 0, 100), t(0, 200, 300)];
        assert_eq!(join(&[w(0, 400)], &turns), vec![Some(0)]);
    }

    #[test]
    fn an_overlap_tie_goes_to_the_lower_slot() {
        let turns = [t(5, 0, 200), t(2, 200, 400)];
        assert_eq!(join(&[w(0, 400)], &turns), vec![Some(2)]);
    }

    #[test]
    fn a_word_with_no_overlap_takes_the_nearest_turn_within_250_ms() {
        let turns = [t(0, 0, 900), t(1, 1_500, 2_000)];
        assert_eq!(join(&[w(1_000, 1_200)], &turns), vec![Some(0)]);
    }

    #[test]
    fn a_gap_of_exactly_250_ms_counts_and_251_does_not() {
        // Word 1 sits 250 ms from turn 0, in reach. At 251 it is out of reach and takes word 2's slot.
        let words = [w(1_000, 1_200), w(1_700, 1_800)];
        let at_250 = [t(0, 0, 750), t(1, 1_500, 1_600)];
        assert_eq!(join(&words, &at_250), vec![Some(0), Some(1)]);
        let at_251 = [t(0, 0, 749), t(1, 1_500, 1_600)];
        assert_eq!(join(&words, &at_251), vec![Some(1), Some(1)]);
    }

    #[test]
    fn a_word_outside_every_tolerance_is_unassigned_until_a_neighbour_decides() {
        // Gaps are 300 and 300: neither turn is within 250 ms. Word 2 overlaps slot 1, so word 1 takes slot 1.
        let words = [w(1_000, 1_200), w(1_600, 1_800)];
        let turns = [t(0, 0, 700), t(1, 1_500, 2_000)];
        assert_eq!(join(&words, &turns), vec![Some(1), Some(1)]);
    }

    #[test]
    fn a_lone_word_with_no_turn_in_reach_takes_the_nearest_turn() {
        // Gaps 300 and 300: the earlier turn wins the tie.
        let turns = [t(0, 0, 700), t(1, 1_500, 2_000)];
        assert_eq!(join(&[w(1_000, 1_200)], &turns), vec![Some(0)]);
    }

    #[test]
    fn an_edge_tie_goes_to_the_earlier_turn() {
        // Both turns are exactly 250 ms away; the one starting at 0 is earlier, whatever the input order.
        let turns = [t(4, 1_450, 1_600), t(9, 0, 750)];
        assert_eq!(join(&[w(1_000, 1_200)], &turns), vec![Some(9)]);
    }

    #[test]
    fn an_unassigned_word_takes_the_previous_word_slot() {
        let words = [w(0, 100), w(5_000, 5_100)];
        let turns = [t(2, 0, 100)];
        assert_eq!(join(&words, &turns), vec![Some(2), Some(2)]);
    }

    #[test]
    fn leading_unassigned_words_take_the_next_assigned_slot() {
        let words = [w(1_000, 1_100), w(0, 100)];
        let turns = [t(2, 0, 100)];
        assert_eq!(join(&words, &turns), vec![Some(2), Some(2)]);
    }

    #[test]
    fn a_chain_of_unassigned_words_follows_the_word_before_it() {
        let words = [w(0, 100), w(5_000, 5_100), w(9_000, 9_100), w(9_200, 9_300)];
        let turns = [t(3, 0, 100)];
        assert_eq!(join(&words, &turns), vec![Some(3); 4]);
    }

    #[test]
    fn no_words_give_no_slots() {
        assert_eq!(join(&[], &[t(0, 0, 100)]), Vec::<Option<u8>>::new());
        assert_eq!(join(&[], &[]), Vec::<Option<u8>>::new());
    }

    #[test]
    fn no_turns_leave_every_word_unassigned() {
        let words = [w(0, 100), w(200, 300), w(400, 500)];
        assert_eq!(join(&words, &[]), vec![None, None, None]);
    }

    #[test]
    fn a_zero_length_word_counts_as_overlapping_a_turn_holding_its_instant() {
        assert_eq!(join(&[w(500, 500)], &[t(2, 0, 1_000)]), vec![Some(2)]);
        assert_eq!(join(&[w(1_000, 1_000)], &[t(2, 0, 1_000)]), vec![Some(2)]);
    }

    #[test]
    fn a_zero_length_word_in_two_turns_takes_the_lower_slot() {
        // Both turns hold the instant, each with 0 ms of overlap: a tie.
        let turns = [t(5, 0, 1_000), t(3, 400, 600)];
        assert_eq!(join(&[w(500, 500)], &turns), vec![Some(3)]);
    }

    #[test]
    fn a_zero_length_word_outside_every_turn_takes_the_nearest_within_250_ms() {
        assert_eq!(join(&[w(1_100, 1_100)], &[t(0, 0, 1_000)]), vec![Some(0)]);
    }

    #[test]
    fn duplicate_words_get_the_same_slot() {
        let words = [w(0, 400), w(0, 400)];
        assert_eq!(join(&words, &[t(1, 0, 400)]), vec![Some(1), Some(1)]);
    }

    #[test]
    fn the_input_words_are_not_changed() {
        let words = vec![w(0, 400), w(1_000, 1_200)];
        let before = words.clone();
        let _ = join(&words, &[t(0, 0, 900)]);
        assert_eq!(words, before);
    }

    #[test]
    fn a_thousand_times_larger_track_assigns_every_word_in_order() {
        let words: Vec<JoinWord> = (0..5_000).map(|i| w(i * 1_000, i * 1_000 + 400)).collect();
        let turns: Vec<Turn> = (0..5_000)
            .map(|i| t((i % 2) as u8, i * 1_000, i * 1_000 + 400))
            .collect();
        let slots = join(&words, &turns);
        assert_eq!(slots.len(), 5_000);
        let expected: Vec<Option<u8>> = (0..5_000).map(|i| Some((i % 2) as u8)).collect();
        assert_eq!(slots, expected);
    }

    #[test]
    fn huge_millisecond_values_neither_overflow_nor_lose_the_word() {
        // The gap saturates at i64::MAX: out of tolerance, so the lone word falls back to the nearest turn.
        let words = [w(i64::MIN, i64::MIN + 10)];
        let turns = [t(0, i64::MAX - 10, i64::MAX)];
        assert_eq!(join(&words, &turns), vec![Some(0)]);
        let near = [w(i64::MAX - 500, i64::MAX - 100)];
        assert_eq!(
            join(&near, &[t(1, i64::MAX - 600, i64::MAX)]),
            vec![Some(1)]
        );
    }
}
