//! Core rules, dense state indexing, policy trait, and fast game simulator for Pig.

#![forbid(unsafe_code)]

use game_rng::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

/// Supported Pig dice rulesets.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PigVariant {
    /// Standard 1-die Pig: roll 1 -> lose turn total; roll 2..=6 -> add to turn total.
    OneDie,
    /// Two-Dice Pig:
    /// - Snake eyes (1, 1): lose turn total AND reset banked score to 0.
    /// - Single 1 (1, 2..=6 or 2..=6, 1): lose turn total (banked score unchanged).
    /// - Neither die is 1: add `d1 + d2` (4..=12) to turn total.
    TwoDice,
}

impl PigVariant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OneDie => "one_die",
            Self::TwoDice => "two_dice",
        }
    }
}

/// Complete rules configuration for 2-player Pig.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct PigRules {
    /// Target banked score needed to win (standard = 100).
    pub target: u16,
    /// Dice variant (standard = `PigVariant::OneDie`).
    pub variant: PigVariant,
}

impl Default for PigRules {
    fn default() -> Self {
        Self::standard()
    }
}

impl PigRules {
    /// Standard 2-player single-die Pig to 100 points.
    pub const fn standard() -> Self {
        Self {
            target: 100,
            variant: PigVariant::OneDie,
        }
    }

    /// Standard 1-die Pig with a configurable target score.
    pub const fn one_die(target: u16) -> Self {
        assert!(target >= 2, "target must be >= 2");
        Self {
            target,
            variant: PigVariant::OneDie,
        }
    }

    /// Two-Dice Pig with a configurable target score.
    pub const fn two_dice(target: u16) -> Self {
        assert!(target >= 2, "target must be >= 2");
        Self {
            target,
            variant: PigVariant::TwoDice,
        }
    }

    /// Total number of non-terminal states `(i, j, k)` with `0 <= i < T`, `0 <= j < T`,
    /// `0 <= k < T - i`.
    #[inline]
    pub const fn num_states(self) -> usize {
        let t = self.target as usize;
        // For each i in 0..t, there are t choices for j and (t - i) choices for k.
        // Sum_{i=0..t-1} t * (t - i) = t * t * (t + 1) / 2.
        t * t * (t + 1) / 2
    }
}

/// Non-terminal decision/chance state from the active player's perspective.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct PigState {
    /// Active player's banked score (`0 <= my_score < target`).
    pub my_score: u16,
    /// Opponent's banked score (`0 <= opp_score < target`).
    pub opp_score: u16,
    /// Active player's unbanked turn total (`0 <= turn_total < target - my_score`).
    pub turn_total: u16,
}

/// Legal player action in Pig.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum PigAction {
    Roll,
    Hold,
}

/// Dense bijective state indexer for `(my_score, opp_score, turn_total)`.
///
/// Layout: ordered by `(my_score, opp_score, turn_total)` with precomputed per-`i` offsets
/// so indexing is O(1) with a single array lookup and two additions.
#[derive(Clone, Debug)]
pub struct StateIndexer {
    target: usize,
    /// Starting flat index for all states with `my_score == i`.
    i_offsets: Vec<usize>,
    total_states: usize,
}

impl StateIndexer {
    pub fn new(target: u16) -> Self {
        let t = target as usize;
        let mut i_offsets = Vec::with_capacity(t);
        let mut acc = 0usize;
        for i in 0..t {
            i_offsets.push(acc);
            acc += t * (t - i);
        }
        Self {
            target: t,
            i_offsets,
            total_states: acc,
        }
    }

    #[inline]
    pub fn target(&self) -> u16 {
        self.target as u16
    }

    #[inline]
    pub fn num_states(&self) -> usize {
        self.total_states
    }

    /// Encodes `(i, j, k)` into a dense flat index in `0..self.num_states()`.
    #[inline]
    pub fn encode(&self, i: u16, j: u16, k: u16) -> usize {
        let iu = i as usize;
        let ju = j as usize;
        let ku = k as usize;
        let k_len = self.target - iu;
        debug_assert!(iu < self.target);
        debug_assert!(ju < self.target);
        debug_assert!(ku < k_len);
        self.i_offsets[iu] + ju * k_len + ku
    }

    /// Convenience helper for encoding a `PigState`.
    #[inline]
    pub fn encode_state(&self, s: PigState) -> usize {
        self.encode(s.my_score, s.opp_score, s.turn_total)
    }

    /// Decodes a flat index back into `PigState`.
    pub fn decode(&self, idx: usize) -> PigState {
        debug_assert!(idx < self.total_states);
        // Binary search i_offsets for largest i with i_offsets[i] <= idx.
        let i = match self.i_offsets.binary_search(&idx) {
            Ok(pos) => pos,
            Err(pos) => pos - 1,
        };
        let rem = idx - self.i_offsets[i];
        let k_len = self.target - i;
        let j = rem / k_len;
        let k = rem % k_len;
        PigState {
            my_score: i as u16,
            opp_score: j as u16,
            turn_total: k as u16,
        }
    }
}

/// Strategy interface for 2-player Pig.
///
/// Implementations are only queried at non-terminal states where `turn_total > 0`
/// and `my_score + turn_total < rules.target` (at `turn_total == 0`, rolling is mandatory;
/// once `my_score + turn_total >= rules.target`, holding wins immediately).
pub trait PigPolicy: Sync {
    /// Probability of choosing `Hold` in `[0.0, 1.0]` at `state`.
    /// Deterministic policies simply return `1.0` for `Hold` and `0.0` for `Roll`.
    fn hold_prob(&self, rules: &PigRules, state: PigState) -> f64;

    /// Deterministic action decision (defaults to `hold_prob >= 0.5`).
    #[inline]
    fn action(&self, rules: &PigRules, state: PigState) -> PigAction {
        if state.turn_total == 0 {
            PigAction::Roll
        } else if state.my_score + state.turn_total >= rules.target
            || self.hold_prob(rules, state) >= 0.5
        {
            PigAction::Hold
        } else {
            PigAction::Roll
        }
    }
}

/// Exact outcome distribution for Two-Dice Pig non-1 sums `(sum, count_out_of_36)`.
pub const TWO_DICE_SUM_WEIGHTS: [(u16, f64); 9] = [
    (4, 1.0 / 36.0),
    (5, 2.0 / 36.0),
    (6, 3.0 / 36.0),
    (7, 4.0 / 36.0),
    (8, 5.0 / 36.0),
    (9, 4.0 / 36.0),
    (10, 3.0 / 36.0),
    (11, 2.0 / 36.0),
    (12, 1.0 / 36.0),
];

/// Probability of rolling exactly one 1 in Two-Dice Pig (`10/36`).
pub const TWO_DICE_SINGLE_ONE_PROB: f64 = 10.0 / 36.0;

/// Probability of rolling snake eyes `(1, 1)` in Two-Dice Pig (`1/36`).
pub const TWO_DICE_SNAKE_EYES_PROB: f64 = 1.0 / 36.0;

/// Outcome of a single simulated Pig game.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GameOutcome {
    /// Winning player index (`0` = first player, `1` = second player).
    pub winner: usize,
    /// Total number of turns completed (including the winning turn).
    pub total_turns: u32,
    /// Total number of rolls made by both players.
    pub total_rolls: u32,
    /// Number of turns that ended in a pig-out (single 1 or snake eyes).
    pub pig_outs: u32,
    /// Number of snake-eyes score resets (always 0 in `OneDie`).
    pub snake_eyes: u32,
}

/// Simulates one complete game of 2-player Pig between `p0` (first mover) and `p1` (second mover).
pub fn simulate_game<P0: PigPolicy + ?Sized, P1: PigPolicy + ?Sized>(
    rules: &PigRules,
    p0: &P0,
    p1: &P1,
    rng: &mut Xoshiro256PlusPlus,
) -> GameOutcome {
    let mut scores = [0u16; 2];
    let mut active = 0usize;
    let mut total_turns = 0u32;
    let mut total_rolls = 0u32;
    let mut pig_outs = 0u32;
    let mut snake_eyes = 0u32;

    loop {
        total_turns += 1;
        let mut turn_total = 0u16;

        loop {
            total_rolls += 1;
            match rules.variant {
                PigVariant::OneDie => {
                    let die = (rng.gen_range_u64(6) as u16) + 1;
                    if die == 1 {
                        pig_outs += 1;
                        active ^= 1;
                        break;
                    }
                    turn_total = turn_total.saturating_add(die);
                }
                PigVariant::TwoDice => {
                    let d1 = (rng.gen_range_u64(6) as u16) + 1;
                    let d2 = (rng.gen_range_u64(6) as u16) + 1;
                    if d1 == 1 && d2 == 1 {
                        pig_outs += 1;
                        snake_eyes += 1;
                        scores[active] = 0;
                        active ^= 1;
                        break;
                    } else if d1 == 1 || d2 == 1 {
                        pig_outs += 1;
                        active ^= 1;
                        break;
                    }
                    turn_total = turn_total.saturating_add(d1 + d2);
                }
            }

            // Immediate win once banked + turn total reaches target.
            if scores[active].saturating_add(turn_total) >= rules.target {
                return GameOutcome {
                    winner: active,
                    total_turns,
                    total_rolls,
                    pig_outs,
                    snake_eyes,
                };
            }

            let state = PigState {
                my_score: scores[active],
                opp_score: scores[active ^ 1],
                turn_total,
            };
            let hold_p = if active == 0 {
                p0.hold_prob(rules, state)
            } else {
                p1.hold_prob(rules, state)
            };
            let do_hold = if hold_p <= 0.0 {
                false
            } else if hold_p >= 1.0 {
                true
            } else {
                rng.next_f64() < hold_p
            };

            if do_hold {
                scores[active] += turn_total;
                active ^= 1;
                break;
            }
        }
    }
}

/// Simple fixed-threshold baseline policy: hold once `turn_total >= threshold` (or winning).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HoldAtPolicy {
    pub threshold: u16,
}

impl HoldAtPolicy {
    pub const fn new(threshold: u16) -> Self {
        Self { threshold }
    }
}

impl PigPolicy for HoldAtPolicy {
    #[inline]
    fn hold_prob(&self, rules: &PigRules, state: PigState) -> f64 {
        if state.turn_total == 0 {
            0.0
        } else if state.my_score + state.turn_total >= rules.target
            || state.turn_total >= self.threshold
        {
            1.0
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_indexer_is_bijective() {
        for target in [2u16, 5, 10, 25, 100] {
            let idx = StateIndexer::new(target);
            let rules = PigRules::one_die(target);
            assert_eq!(idx.num_states(), rules.num_states());
            if target <= 25 {
                let mut seen = vec![false; idx.num_states()];
                for i in 0..target {
                    for j in 0..target {
                        for k in 0..(target - i) {
                            let flat = idx.encode(i, j, k);
                            assert!(!seen[flat]);
                            seen[flat] = true;
                            let decoded = idx.decode(flat);
                            assert_eq!(
                                decoded,
                                PigState {
                                    my_score: i,
                                    opp_score: j,
                                    turn_total: k,
                                }
                            );
                        }
                    }
                }
                assert!(seen.into_iter().all(|x| x));
            }
        }
    }

    #[test]
    fn two_dice_probabilities_sum_to_one() {
        let sum_non_one: f64 = TWO_DICE_SUM_WEIGHTS.iter().map(|(_, p)| *p).sum();
        let total = sum_non_one + TWO_DICE_SINGLE_ONE_PROB + TWO_DICE_SNAKE_EYES_PROB;
        assert!((total - 1.0).abs() < 1e-15);
    }

    #[test]
    fn simulation_terminates_and_is_deterministic() {
        let rules = PigRules::standard();
        let pol = HoldAtPolicy::new(20);
        let mut rng1 = Xoshiro256PlusPlus::from_seed(42);
        let mut rng2 = Xoshiro256PlusPlus::from_seed(42);
        for _ in 0..100 {
            let o1 = simulate_game(&rules, &pol, &pol, &mut rng1);
            let o2 = simulate_game(&rules, &pol, &pol, &mut rng2);
            assert_eq!(o1, o2);
            assert!(o1.winner <= 1);
            assert!(o1.total_turns >= 1);
            assert!(o1.total_rolls >= o1.total_turns);
        }
    }
}
