//! Tiny Chinese Poker exact oracle (`P = 2` and `P = 3`), full-tree CFR+, exact Best Response /
//! NashConv evaluator, and `game_cfr::Game` wrapper for ES-MCCFR & LBR verification.
//!
//! Tiny Chinese Poker rules:
//! - Deck of `num_ranks * num_suits` cards (`rank` in `1..=num_ranks`, suit irrelevant to rank).
//! - Each of `P` players is dealt 4 cards without replacement and simultaneously sets:
//!   - **Front** (1 card): rank key `r << 4`
//!   - **Middle** (1 card): rank key `r << 4`
//!   - **Back** (2 cards): Pair `(1 << 8) | (r << 4)` or High Card `(hi << 4) | lo` (`hi > lo`)
//! - Valid setting: `Back >= Middle >= Front` (no foul).
//! - Exact **1–6 scoring** pairwise across all `P` players (`+1/-1/0` per line, `+3/-3` sweep bonus).

#![forbid(unsafe_code)]

use std::collections::HashMap;

use game_cfr::{regret_matching, Game};
use game_rng::Xoshiro256PlusPlus;
use game_store::InfoSetStore;
use serde::{Deserialize, Serialize};

/// A valid setting of a 4-card Tiny Chinese Poker hand into `(front: 1, middle: 1, back: 2)`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct TinySetting {
    pub front_rank: u16,
    pub mid_rank: u16,
    pub back_rank: u16,
}

impl TinySetting {
    /// Pairwise 1–6 score from `self`'s perspective against `other`.
    #[inline]
    pub fn score_vs(&self, other: &Self) -> i32 {
        let f = cmp_u16(self.front_rank, other.front_rank);
        let m = cmp_u16(self.mid_rank, other.mid_rank);
        let b = cmp_u16(self.back_rank, other.back_rank);
        let sum = f + m + b;
        let bonus = if f == 1 && m == 1 && b == 1 {
            3
        } else if f == -1 && m == -1 && b == -1 {
            -3
        } else {
            0
        };
        sum + bonus
    }
}

#[inline]
fn cmp_u16(a: u16, b: u16) -> i32 {
    match a.cmp(&b) {
        std::cmp::Ordering::Greater => 1,
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
    }
}

#[inline]
fn eval_2card(r0: u8, r1: u8) -> u16 {
    let (hi, lo) = if r0 >= r1 { (r0, r1) } else { (r1, r0) };
    if hi == lo {
        (1u16 << 8) | ((hi as u16) << 4)
    } else {
        ((hi as u16) << 4) | (lo as u16)
    }
}

/// Generates all distinct valid non-fouling settings for a sorted 4-card rank hand (`ranks` in `1..=R`).
pub fn tiny_valid_settings(hand: [u8; 4]) -> Vec<TinySetting> {
    let mut out = Vec::new();
    // Choose 2 indices for Back, 1 for Middle, 1 for Front.
    for i in 0..4 {
        for j in (i + 1)..4 {
            let back_rank = eval_2card(hand[i], hand[j]);
            let mut rem = [0u8; 2];
            let mut ri = 0;
            for (k, &r) in hand.iter().enumerate() {
                if k != i && k != j {
                    rem[ri] = r;
                    ri += 1;
                }
            }
            for &(f_r, m_r) in &[(rem[0], rem[1]), (rem[1], rem[0])] {
                let front_rank = (f_r as u16) << 4;
                let mid_rank = (m_r as u16) << 4;
                if back_rank >= mid_rank && mid_rank >= front_rank {
                    let s = TinySetting {
                        front_rank,
                        mid_rank,
                        back_rank,
                    };
                    if !out.contains(&s) {
                        out.push(s);
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out
}

/// Exact Tiny Chinese Poker specification.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TinySpec {
    pub num_players: usize,
    pub num_ranks: u8,
    pub num_suits: u8,
}

impl TinySpec {
    /// Standard Tiny T2: 2 players, 10-card deck (5 ranks x 2 suits), 4 cards each.
    pub const T2: Self = Self {
        num_players: 2,
        num_ranks: 5,
        num_suits: 2,
    };

    /// Standard Tiny T3: 3 players, 12-card deck (4 ranks x 3 suits), 4 cards each.
    pub const T3: Self = Self {
        num_players: 3,
        num_ranks: 4,
        num_suits: 3,
    };

    pub const fn deck_size(self) -> usize {
        (self.num_ranks as usize) * (self.num_suits as usize)
    }
}

/// Precomputed exact Tiny Chinese Poker game with all canonical hands and exact conditional deal weights.
#[derive(Clone, Debug)]
pub struct TinyExactGame {
    pub spec: TinySpec,
    /// Canonical sorted 4-card rank hands (`1..=num_ranks`).
    pub hands: Vec<[u8; 4]>,
    /// Lookup from sorted `[u8; 4]` to hand index.
    pub hand_index: HashMap<[u8; 4], usize>,
    /// Valid settings per hand.
    pub actions: Vec<Vec<TinySetting>>,
    /// Exact deal probabilities `pair_prob[h0][h1]` = `P(hand0 = h0, hand1 = h1)` (sums to 1.0).
    /// Because pairwise 1–6 scoring is additive and symmetric across all `P - 1` opponents,
    /// `E[u_i(a_i, sigma_{-i}) | h_i]` for any `P` depends ONLY on `pair_prob[h_i][h_opp]`!
    pub pair_prob: Vec<Vec<f64>>,
    /// Marginal hand probabilities `hand_prob[h]`.
    pub hand_prob: Vec<f64>,
}

impl TinyExactGame {
    pub fn build(spec: TinySpec) -> Self {
        assert!((2..=3).contains(&spec.num_players));
        let deck_size = spec.deck_size();
        assert!(deck_size >= spec.num_players * 4);

        // Enumerate all canonical sorted 4-card rank hands feasible with `num_suits` copies per rank.
        let mut hands = Vec::new();
        let mut hand_index = HashMap::new();
        for a in 1..=spec.num_ranks {
            for b in a..=spec.num_ranks {
                for c in b..=spec.num_ranks {
                    for d in c..=spec.num_ranks {
                        let h = [a, b, c, d];
                        // Check no rank exceeds num_suits.
                        let mut counts = [0u8; 16];
                        for &r in &h {
                            counts[r as usize] += 1;
                        }
                        if counts.iter().all(|&cnt| cnt <= spec.num_suits) {
                            let idx = hands.len();
                            hands.push(h);
                            hand_index.insert(h, idx);
                        }
                    }
                }
            }
        }

        let actions: Vec<Vec<TinySetting>> = hands.iter().map(|&h| tiny_valid_settings(h)).collect();
        let n_hands = hands.len();
        let mut pair_counts = vec![vec![0u64; n_hands]; n_hands];
        let mut total_pairs = 0u64;

        // Exact enumeration of all ordered pairs of disjoint 4-card hands from the deck!
        let mut deck = Vec::with_capacity(deck_size);
        for r in 1..=spec.num_ranks {
            for _ in 0..spec.num_suits {
                deck.push(r);
            }
        }

        // Enumerate all C(deck_size, 4) choices for player 0, then all C(deck_size-4, 4) for player 1.
        for i0 in 0..deck_size {
            for i1 in (i0 + 1)..deck_size {
                for i2 in (i1 + 1)..deck_size {
                    for i3 in (i2 + 1)..deck_size {
                        let mut h0 = [deck[i0], deck[i1], deck[i2], deck[i3]];
                        h0.sort_unstable();
                        let idx0 = hand_index[&h0];

                        let mut rem = Vec::with_capacity(deck_size - 4);
                        for (k, &r) in deck.iter().enumerate() {
                            if k != i0 && k != i1 && k != i2 && k != i3 {
                                rem.push(r);
                            }
                        }
                        let m = rem.len();
                        for j0 in 0..m {
                            for j1 in (j0 + 1)..m {
                                for j2 in (j1 + 1)..m {
                                    for j3 in (j2 + 1)..m {
                                        let mut h1 = [rem[j0], rem[j1], rem[j2], rem[j3]];
                                        h1.sort_unstable();
                                        let idx1 = hand_index[&h1];
                                        pair_counts[idx0][idx1] += 1;
                                        total_pairs += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let inv_total = 1.0 / (total_pairs as f64);
        let mut pair_prob = vec![vec![0.0f64; n_hands]; n_hands];
        let mut hand_prob = vec![0.0f64; n_hands];
        for h0 in 0..n_hands {
            let mut sum = 0.0;
            for h1 in 0..n_hands {
                let p = (pair_counts[h0][h1] as f64) * inv_total;
                pair_prob[h0][h1] = p;
                sum += p;
            }
            hand_prob[h0] = sum;
        }

        Self {
            spec,
            hands,
            hand_index,
            actions,
            pair_prob,
            hand_prob,
        }
    }

    /// Evaluates exact EV of strategy `p_strat` against `(P - 1)` copies of `opp_strat`.
    pub fn eval_ev(&self, p_strat: &[Vec<f64>], opp_strat: &[Vec<f64>]) -> f64 {
        let mult = (self.spec.num_players - 1) as f64;
        let mut ev = 0.0;
        for (h0, (acts0, p0_row)) in self.actions.iter().zip(p_strat.iter()).enumerate() {
            for (h1, (acts1, p1_row)) in self.actions.iter().zip(opp_strat.iter()).enumerate() {
                let prob = self.pair_prob[h0][h1];
                if prob == 0.0 {
                    continue;
                }
                let mut pair_ev = 0.0;
                for (a0, &p0) in p0_row.iter().enumerate() {
                    if p0 == 0.0 {
                        continue;
                    }
                    for (a1, &p1) in p1_row.iter().enumerate() {
                        if p1 == 0.0 {
                            continue;
                        }
                        pair_ev += p0 * p1 * (acts0[a0].score_vs(&acts1[a1]) as f64);
                    }
                }
                ev += prob * pair_ev;
            }
        }
        mult * ev
    }

    /// Computes exact Best Response EV (which equals exact exploitability per seat since symmetric value = 0.0)
    /// against `(P - 1)` copies of `opp_strat`.
    pub fn exact_best_response_gain(&self, opp_strat: &[Vec<f64>]) -> f64 {
        let mult = (self.spec.num_players - 1) as f64;
        let mut total_br_ev = 0.0;
        for h0 in 0..self.hands.len() {
            let acts0 = &self.actions[h0];
            let mut best_a_ev = f64::NEG_INFINITY;
            for s0 in acts0 {
                let mut a_ev = 0.0;
                for (h1, (acts1, p1_row)) in self.actions.iter().zip(opp_strat.iter()).enumerate() {
                    let prob = self.pair_prob[h0][h1];
                    if prob == 0.0 {
                        continue;
                    }
                    for (a1, &p1) in p1_row.iter().enumerate() {
                        if p1 > 0.0 {
                            a_ev += prob * p1 * (s0.score_vs(&acts1[a1]) as f64);
                        }
                    }
                }
                if a_ev > best_a_ev {
                    best_a_ev = a_ev;
                }
            }
            total_br_ev += best_a_ev;
        }
        mult * total_br_ev
    }

    /// Solves the exact symmetric Nash equilibrium using full-tree CFR+ with linear averaging.
    pub fn solve_cfr_plus(&self, iterations: usize) -> (Vec<Vec<f64>>, f64) {
        let n_hands = self.hands.len();
        let mut regrets: Vec<Vec<f64>> = self
            .actions
            .iter()
            .map(|a| vec![0.0f64; a.len()])
            .collect();
        let mut strat_sum: Vec<Vec<f64>> = self
            .actions
            .iter()
            .map(|a| vec![0.0f64; a.len()])
            .collect();
        let mut cur_strat: Vec<Vec<f64>> = self
            .actions
            .iter()
            .map(|a| vec![1.0 / (a.len() as f64); a.len()])
            .collect();

        for iter in 1..=iterations {
            for h in 0..n_hands {
                regret_matching(&regrets[h], &mut cur_strat[h]);
            }

            let weight = iter as f64;
            for h0 in 0..n_hands {
                let n_act = self.actions[h0].len();
                let mut action_vals = vec![0.0f64; n_act];
                for (a0, s0) in self.actions[h0].iter().enumerate() {
                    let mut v = 0.0;
                    for (h1, (acts1, p1_row)) in
                        self.actions.iter().zip(cur_strat.iter()).enumerate()
                    {
                        let prob = self.pair_prob[h0][h1];
                        if prob == 0.0 {
                            continue;
                        }
                        for (a1, &p1) in p1_row.iter().enumerate() {
                            if p1 > 0.0 {
                                v += prob * p1 * (s0.score_vs(&acts1[a1]) as f64);
                            }
                        }
                    }
                    action_vals[a0] = v;
                }
                let node_v: f64 = cur_strat[h0]
                    .iter()
                    .zip(&action_vals)
                    .map(|(&p, &v)| p * v)
                    .sum();
                for a0 in 0..n_act {
                    // CFR+ regret floor at 0.0
                    regrets[h0][a0] = (regrets[h0][a0] + action_vals[a0] - node_v).max(0.0);
                    strat_sum[h0][a0] += weight * cur_strat[h0][a0];
                }
            }
        }

        let avg: Vec<Vec<f64>> = strat_sum
            .iter()
            .map(|row| {
                let s: f64 = row.iter().sum();
                if s > 0.0 {
                    row.iter().map(|&x| x / s).collect()
                } else {
                    vec![1.0 / (row.len() as f64); row.len()]
                }
            })
            .collect();

        let br_gain = self.exact_best_response_gain(&avg);
        (avg, br_gain)
    }

    /// Extracts an average strategy from a `game_store::InfoSetStore` trained via `TinyMccfrGame`.
    pub fn extract_strategy_from_store<S: InfoSetStore>(&self, store: &S) -> Vec<Vec<f64>> {
        let mut out = Vec::with_capacity(self.hands.len());
        for (h, acts) in self.actions.iter().enumerate() {
            let mut probs = vec![0.0; acts.len()];
            if acts.len() == 1 {
                probs[0] = 1.0;
            } else if !store.average_strategy(h as u64 + 1, acts.len(), &mut probs) {
                let u = 1.0 / (acts.len() as f64);
                probs.fill(u);
            }
            out.push(probs);
        }
        out
    }
}

/// `game_cfr::Game` wrapper around `TinyExactGame` to verify ES-MCCFR & LBR against the exact oracle.
pub struct TinyMccfrGame {
    pub exact: TinyExactGame,
    /// Optional frozen opponent strategy (for LBR verification where only seat 0 deviates).
    pub frozen_opp: Option<Vec<Vec<f64>>>,
    deck_template: Vec<u8>,
}

impl TinyMccfrGame {
    pub fn new(exact: TinyExactGame) -> Self {
        let mut deck_template = Vec::with_capacity(exact.spec.deck_size());
        for r in 1..=exact.spec.num_ranks {
            for _ in 0..exact.spec.num_suits {
                deck_template.push(r);
            }
        }
        Self {
            exact,
            frozen_opp: None,
            deck_template,
        }
    }

    pub fn with_frozen_opponents(mut self, opp: Vec<Vec<f64>>) -> Self {
        self.frozen_opp = Some(opp);
        self
    }
}

#[derive(Clone, Debug)]
pub struct TinyState {
    pub hand_ids: [usize; 3],
    pub chosen: [Option<usize>; 3],
    pub next_player: usize,
}

impl Game for TinyMccfrGame {
    type State = TinyState;
    type Action = usize;

    fn num_players(&self) -> usize {
        self.exact.spec.num_players
    }

    fn max_actions(&self) -> usize {
        self.exact
            .actions
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(1)
    }

    fn sample_initial_state(&self, rng: &mut Xoshiro256PlusPlus) -> Self::State {
        let p = self.exact.spec.num_players;
        let mut deck = self.deck_template.clone();
        let n = deck.len();
        let need = p * 4;
        for i in 0..need {
            let j = i + rng.gen_range_u64((n - i) as u64) as usize;
            deck.swap(i, j);
        }
        let mut hand_ids = [0usize; 3];
        for (seat, slot) in hand_ids.iter_mut().enumerate().take(p) {
            let mut h = [
                deck[seat * 4],
                deck[seat * 4 + 1],
                deck[seat * 4 + 2],
                deck[seat * 4 + 3],
            ];
            h.sort_unstable();
            *slot = self.exact.hand_index[&h];
        }
        // If frozen_opp is active (LBR mode for seat 0), pre-sample opponent actions immediately!
        let mut chosen = [None; 3];
        if let Some(ref opp) = self.frozen_opp {
            for seat in 1..p {
                let h = hand_ids[seat];
                chosen[seat] = Some(rng.sample_categorical(&opp[h]));
            }
        }
        TinyState {
            hand_ids,
            chosen,
            next_player: 0,
        }
    }

    fn is_terminal(&self, state: &Self::State) -> bool {
        if self.frozen_opp.is_some() {
            state.chosen[0].is_some()
        } else {
            state.next_player >= self.exact.spec.num_players
        }
    }

    fn terminal_utility(&self, state: &Self::State, traverser: usize) -> f64 {
        let p = self.exact.spec.num_players;
        let my_s = self.exact.actions[state.hand_ids[traverser]][state.chosen[traverser].unwrap()];
        let mut total = 0i32;
        for opp in 0..p {
            if opp == traverser {
                continue;
            }
            let opp_s = self.exact.actions[state.hand_ids[opp]][state.chosen[opp].unwrap()];
            total += my_s.score_vs(&opp_s);
        }
        total as f64
    }

    fn current_player(&self, state: &Self::State) -> usize {
        state.next_player
    }

    fn info_key(&self, state: &Self::State, player: usize) -> u64 {
        // Symmetric across seats: share a single table keyed by hand_id + 1 (never EMPTY_KEY).
        (state.hand_ids[player] as u64) + 1
    }

    fn legal_actions(&self, state: &Self::State, out: &mut Vec<Self::Action>) {
        let h = state.hand_ids[state.next_player];
        let n = self.exact.actions[h].len();
        for a in 0..n {
            out.push(a);
        }
    }

    fn apply_action(&self, state: &Self::State, action: Self::Action) -> Self::State {
        let mut next = state.clone();
        next.chosen[next.next_player] = Some(action);
        next.next_player += 1;
        next
    }
}

#[cfg(test)]
mod tests {
    use game_cfr::{run_es_mccfr, MccfrConfig};
    use game_store::HashTable;

    use super::*;

    #[test]
    fn tiny_t2_and_t3_cfr_plus_and_es_mccfr_converge_to_zero_exploitability() {
        for spec in [TinySpec::T2, TinySpec::T3] {
            let exact = TinyExactGame::build(spec);
            let prob_sum: f64 = exact.hand_prob.iter().sum();
            assert!((prob_sum - 1.0).abs() < 1e-12);

            let (cfr_strat, cfr_br) = exact.solve_cfr_plus(4_000);
            let self_ev = exact.eval_ev(&cfr_strat, &cfr_strat);
            assert!(
                self_ev.abs() < 1e-12,
                "symmetric game value must be 0.0, got {self_ev}"
            );
            assert!(
                cfr_br < 1e-4,
                "CFR+ exploitability too high for {:?}: {cfr_br}",
                spec
            );

            // Cross-check ES-MCCFR using libs/game-cfr + libs/game-store.
            let game = TinyMccfrGame::new(exact.clone());
            let store = HashTable::with_max_rows(256, 256 * 16);
            let cfg = MccfrConfig {
                total_iterations: 400_000,
                num_epochs: 100,
                num_threads: 2,
                master_seed: 2026,
                p_tag: spec.num_players as u8,
                ..MccfrConfig::default()
            };
            let _ = run_es_mccfr(&game, &store, &cfg, |_, _, _| {});
            let mc_strat = exact.extract_strategy_from_store(&store);
            let mc_br = exact.exact_best_response_gain(&mc_strat);
            assert!(
                mc_br < 5e-3,
                "ES-MCCFR exploitability too high for {:?}: {mc_br}",
                spec
            );
        }
    }

    #[test]
    fn tiny_t3_lbr_recovers_over_95_percent_of_exact_br_against_uniform() {
        let exact = TinyExactGame::build(TinySpec::T3);
        let uniform: Vec<Vec<f64>> = exact
            .actions
            .iter()
            .map(|a| vec![1.0 / (a.len() as f64); a.len()])
            .collect();
        let exact_br_gain = exact.exact_best_response_gain(&uniform);
        assert!(exact_br_gain > 0.1, "uniform should be exploitable");

        let lbr_game = TinyMccfrGame::new(exact.clone()).with_frozen_opponents(uniform.clone());
        let lbr_store = HashTable::with_max_rows(256, 256 * 16);
        let cfg = MccfrConfig {
            total_iterations: 200_000,
            num_epochs: 50,
            num_threads: 2,
            master_seed: 99,
            p_tag: 3,
            single_traverser: Some(0),
            ..MccfrConfig::default()
        };
        let _ = run_es_mccfr(&lbr_game, &lbr_store, &cfg, |_, _, _| {});
        let lbr_strat = exact.extract_strategy_from_store(&lbr_store);
        let lbr_ev = exact.eval_ev(&lbr_strat, &uniform);
        let recovery = lbr_ev / exact_br_gain;
        assert!(
            (0.95..=1.001).contains(&recovery),
            "LBR recovery out of bounds: {recovery:.4} (lbr_ev={lbr_ev:.6}, exact={exact_br_gain:.6})"
        );
    }
}
