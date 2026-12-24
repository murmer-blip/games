//! Human-memorizable Liar's Dice strategy family `H(theta)` (levels H1, H2, H3).
//!
//! Per Fable §5, every face `x` receives one scalar score:
//!
//! ```text
//! S(x) = B + mine(x) + kappa * claims(x)
//! ```
//!
//! where:
//! - `B` is `b_wild` when `wild == WildState::Wild` and `x != 1`, otherwise `b_pure`.
//! - `mine(x)` is `counts[x] + counts[ones]` when `wild == WildState::Wild` and `x != 1`,
//!   otherwise `counts[x]`.
//! - `claims(x)` is `pub_state.support_count_other_than(x, seat).min(2)` — literally the number of
//!   other players besides the acting seat who have bid face `x` so far this round, capped at `2`
//!   (forced to `0` in H1 where `kappa == 0.0`).
//! - The surplus of bid `(f, x)` is `d(f, x) = f - S(x)`.

use ld_core::{Action, BidId, CallModel, FaceRank, HandId, HandTable, Policy, PubState, Rules, WildState};
use ld_eval::HitAwarePolicy;
use serde::{Deserialize, Serialize};

/// Floating-point tolerance for exact boundary equality checks (`|d - T| <= BOUNDARY_EPS`).
pub const BOUNDARY_EPS: f64 = 1e-9;

/// Rounds `x` to the nearest half-integer (`0.5` step).
#[inline]
pub fn round_half(x: f64) -> f64 {
    (x * 2.0).round() / 2.0
}

/// Default memorized wild base `B_wild` for `p` players (`5.0, 6.5, 8.5, 10.0, 11.5` for `P = 4..=8`).
#[inline]
pub fn default_b_wild(p: u8) -> f64 {
    round_half(5.0 * (p.saturating_sub(1)) as f64 / 3.0)
}

/// Default memorized pure base `B_pure` for `p` players (`2.5, 3.5, 4.0, 5.0, 6.0` for `P = 4..=8`).
#[inline]
pub fn default_b_pure(p: u8) -> f64 {
    round_half(5.0 * (p.saturating_sub(1)) as f64 / 6.0)
}

/// Complexity tier of the human-memorizable strategy family `H(theta)`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum HumanLevel {
    /// Rules 1, 2 (minimal raise on best face), and 4 with `kappa = 0`, no jumps, no ones-break,
    /// no OOT calls, and no mixing (pure).
    H1,
    /// Adds `kappa` claim weighting, jump threshold `t_j`, raise comfort cap `t_r`, wild-break
    /// ones rule `(k_ones, t_ones)`, and out-of-turn call threshold `t_x` (pure).
    H2,
    /// Adds boundary call mixing `pi` and bluff mixing `beta` (mixed).
    H3,
}

impl HumanLevel {
    /// All three levels in canonical increasing complexity order.
    pub const ALL: [HumanLevel; 3] = [HumanLevel::H1, HumanLevel::H2, HumanLevel::H3];
}

/// Concrete parameter vector `theta` for a single player count `P`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HumanParams {
    pub level: HumanLevel,
    /// Memorized others' wild base (half-integer grid).
    pub b_wild: f64,
    /// Memorized others' pure base (half-integer grid).
    pub b_pure: f64,
    /// Claim weight per other claiming player (capped at 2); `0.0` in H1.
    pub kappa: f64,
    /// In-turn call surplus cutoff when standing bid is Wild.
    pub t_c_wild: f64,
    /// In-turn call surplus cutoff when standing bid is Pure (or on face 1).
    pub t_c_pure: f64,
    /// Opening surplus offset: `open_f = max(open_min, floor(S(best) + t_o)).min(max_freq)`.
    pub t_o: f64,
    /// Jump threshold in H2/H3: jump to highest legal `f` on chosen face with `d <= t_j`.
    pub t_j: f64,
    /// Raise comfort cap in H2/H3: if best face exceeds `t_r`, switch to another face with `d <= t_r`;
    /// if no legal bid has `d <= t_r`, make minimum raise on best face.
    pub t_r: f64,
    /// Minimum own `1`s required to trigger wild-break bid on `1`s in H2/H3 (`1..=5`; `6` disables).
    pub k_ones: u8,
    /// Maximum pure surplus `d_pure` allowed to bid `1`s when Wild in H2/H3.
    pub t_ones: f64,
    /// Out-of-turn call surplus cutoff (`t_x > t_c`), disabled in H1 or `CallModel::NextOnly`.
    pub t_x: f64,
    /// H3 boundary call probability when `|d - t_c| <= 1e-9` or `|d - t_x| <= 1e-9`; `1.0` in H1/H2.
    pub pi: f64,
    /// H3 bluff probability: treat a uniformly chosen zero-count non-1 face as having `+2` copies.
    pub beta: f64,
}

impl HumanParams {
    /// Returns sensible default parameters for player count `p` and `level`.
    pub fn default_for_p(p: u8, level: HumanLevel) -> Self {
        let mut params = Self {
            level,
            b_wild: default_b_wild(p),
            b_pure: default_b_pure(p),
            kappa: match level {
                HumanLevel::H1 => 0.0,
                HumanLevel::H2 | HumanLevel::H3 => 0.5,
            },
            t_c_wild: 2.0,
            t_c_pure: 1.5,
            t_o: 0.0,
            t_j: match level {
                HumanLevel::H1 => -10.0,
                HumanLevel::H2 | HumanLevel::H3 => -1.0,
            },
            t_r: match level {
                HumanLevel::H1 => 10.0,
                HumanLevel::H2 | HumanLevel::H3 => 1.5,
            },
            k_ones: match level {
                HumanLevel::H1 => 6,
                HumanLevel::H2 | HumanLevel::H3 => 3,
            },
            t_ones: match level {
                HumanLevel::H1 => -10.0,
                HumanLevel::H2 | HumanLevel::H3 => 0.0,
            },
            t_x: match level {
                HumanLevel::H1 => 10.0,
                HumanLevel::H2 | HumanLevel::H3 => 4.0,
            },
            pi: match level {
                HumanLevel::H1 | HumanLevel::H2 => 1.0,
                HumanLevel::H3 => 0.5,
            },
            beta: match level {
                HumanLevel::H1 | HumanLevel::H2 => 0.0,
                HumanLevel::H3 => 0.10,
            },
        };
        params.canonicalize();
        params
    }

    /// Normalizes inactive fields according to `self.level` and clamps probabilities to `[0, 1]`.
    pub fn canonicalize(&mut self) {
        match self.level {
            HumanLevel::H1 => {
                self.kappa = 0.0;
                self.t_j = -10.0;
                self.t_r = 10.0;
                self.k_ones = 6;
                self.t_ones = -10.0;
                self.t_x = 10.0;
                self.pi = 1.0;
                self.beta = 0.0;
            }
            HumanLevel::H2 => {
                self.k_ones = self.k_ones.clamp(1, 6);
                let min_tx = self.t_c_wild.max(self.t_c_pure) + 0.5;
                if self.t_x < min_tx {
                    self.t_x = min_tx;
                }
                self.pi = 1.0;
                self.beta = 0.0;
            }
            HumanLevel::H3 => {
                self.k_ones = self.k_ones.clamp(1, 6);
                let min_tx = self.t_c_wild.max(self.t_c_pure) + 0.5;
                if self.t_x < min_tx {
                    self.t_x = min_tx;
                }
                self.pi = self.pi.clamp(0.0, 1.0);
                self.beta = self.beta.clamp(0.0, 1.0);
            }
        }
    }
}

/// Player-count-independent ("universal") parameter vector `theta` storing offsets relative to
/// `default_b_wild(p)` and `default_b_pure(p)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UniversalHumanParams {
    pub level: HumanLevel,
    pub delta_b_wild: f64,
    pub delta_b_pure: f64,
    pub kappa: f64,
    pub t_c_wild: f64,
    pub t_c_pure: f64,
    pub t_o: f64,
    pub t_j: f64,
    pub t_r: f64,
    pub k_ones: u8,
    pub t_ones: f64,
    pub t_x: f64,
    pub pi: f64,
    pub beta: f64,
}

impl UniversalHumanParams {
    /// Default universal offsets for `level`.
    pub fn default_for_level(level: HumanLevel) -> Self {
        let p4 = HumanParams::default_for_p(4, level);
        Self::from_params_for_p(4, &p4)
    }

    /// Converts concrete `params` at player count `p` into universal offsets.
    pub fn from_params_for_p(p: u8, params: &HumanParams) -> Self {
        let mut out = Self {
            level: params.level,
            delta_b_wild: round_half(params.b_wild - default_b_wild(p)),
            delta_b_pure: round_half(params.b_pure - default_b_pure(p)),
            kappa: params.kappa,
            t_c_wild: params.t_c_wild,
            t_c_pure: params.t_c_pure,
            t_o: params.t_o,
            t_j: params.t_j,
            t_r: params.t_r,
            k_ones: params.k_ones,
            t_ones: params.t_ones,
            t_x: params.t_x,
            pi: params.pi,
            beta: params.beta,
        };
        out.canonicalize();
        out
    }

    /// Instantiates concrete `HumanParams` for player count `p`:
    /// `b_wild = round_half(5*(p-1)/3) + delta_b_wild`, `b_pure = round_half(5*(p-1)/6) + delta_b_pure`.
    pub fn to_params_for_p(&self, p: u8) -> HumanParams {
        let mut params = HumanParams {
            level: self.level,
            b_wild: default_b_wild(p) + self.delta_b_wild,
            b_pure: default_b_pure(p) + self.delta_b_pure,
            kappa: self.kappa,
            t_c_wild: self.t_c_wild,
            t_c_pure: self.t_c_pure,
            t_o: self.t_o,
            t_j: self.t_j,
            t_r: self.t_r,
            k_ones: self.k_ones,
            t_ones: self.t_ones,
            t_x: self.t_x,
            pi: self.pi,
            beta: self.beta,
        };
        params.canonicalize();
        params
    }

    /// Normalizes inactive fields according to `self.level`.
    pub fn canonicalize(&mut self) {
        let mut tmp = self.to_params_for_p(4);
        tmp.canonicalize();
        self.kappa = tmp.kappa;
        self.t_j = tmp.t_j;
        self.t_r = tmp.t_r;
        self.k_ones = tmp.k_ones;
        self.t_ones = tmp.t_ones;
        self.t_x = tmp.t_x;
        self.pi = tmp.pi;
        self.beta = tmp.beta;
    }
}

/// Compact representation of a single `eval_for_counts` distribution (at most 2 support actions).
#[derive(Copy, Clone, Debug)]
enum EvalDist {
    Pure(usize),
    Split(usize, f64, usize, f64),
}

impl EvalDist {
    #[inline]
    fn add_scaled(self, weight: f64, out_probs: &mut [f64]) {
        match self {
            EvalDist::Pure(i) => {
                out_probs[i] += weight;
            }
            EvalDist::Split(i, pi, j, pj) => {
                out_probs[i] += weight * pi;
                out_probs[j] += weight * pj;
            }
        }
    }
}

/// Executable policy implementing the human-memorizable strategy family `H(theta)`.
///
/// Implements both `ld_core::Policy` and `ld_eval::HitAwarePolicy` (never falls back).
#[derive(Clone, Debug)]
pub struct HumanPolicy {
    pub params: HumanParams,
    pub hands: HandTable,
}

impl HumanPolicy {
    /// Creates a `HumanPolicy` from `params` and a prebuilt `HandTable`.
    pub fn new(params: HumanParams, hands: HandTable) -> Self {
        Self { params, hands }
    }

    /// Convenience constructor building `HandTable` for `rules`.
    pub fn for_rules(rules: &Rules, params: HumanParams) -> Self {
        Self::new(params, HandTable::new(rules.dice, rules.faces))
    }

    /// Computes the scalar face score `S(x) = B + mine(x) + kappa * claims(x)` for a hand.
    ///
    /// Note on `claims(x)`: uses `pub_state.support_count_other_than(x, seat).min(2)` —
    /// literally the count of other players besides `seat` who have bid `x` this round (capped at 2),
    /// which is what a human player tracks at the table (and `0` in H1 where `kappa == 0.0`).
    #[inline]
    pub fn face_score(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        hand: HandId,
        rank: FaceRank,
    ) -> f64 {
        let counts = self.hands.counts(hand);
        self.face_score_for_counts(rules, pub_state, seat, counts, rank)
    }

    /// Computes `S(x)` directly from a rank-indexed count array `[u8; 6]` (supports virtual bluff
    /// counts where `counts[z]` is temporarily raised to `2`).
    #[inline]
    pub fn face_score_for_counts(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        counts: &[u8; 6],
        rank: FaceRank,
    ) -> f64 {
        let ones = rules.ones_rank();
        let is_wild_face = pub_state.wild == WildState::Wild && rank != ones;
        let mine = if is_wild_face {
            counts[rank.0 as usize] + counts[ones.0 as usize]
        } else {
            counts[rank.0 as usize]
        };
        let base = if is_wild_face {
            self.params.b_wild
        } else {
            self.params.b_pure
        };
        let claims = if self.params.level == HumanLevel::H1 {
            0.0
        } else {
            pub_state.support_count_other_than(rank, seat).min(2) as f64
        };
        let kappa = if self.params.level == HumanLevel::H1 {
            0.0
        } else {
            self.params.kappa
        };
        base + (mine as f64) + kappa * claims
    }

    /// Computes bid surplus `d(f, x) = f - S(x)` for `bid` under `counts`.
    #[inline]
    pub fn bid_surplus_for_counts(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        counts: &[u8; 6],
        bid: BidId,
    ) -> f64 {
        let freq = rules.bid_freq(bid) as f64;
        let rank = rules.bid_rank(bid);
        freq - self.face_score_for_counts(rules, pub_state, seat, counts, rank)
    }

    /// Finds the best eligible face rank (highest `S(x)`, ties broken to higher `FaceRank`).
    #[inline]
    fn best_face_for_counts(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        counts: &[u8; 6],
    ) -> (FaceRank, f64) {
        let limit = if pub_state.wild == WildState::Wild {
            rules.faces - 1
        } else {
            rules.faces
        };
        let mut best_rank = FaceRank(0);
        let mut best_score = f64::NEG_INFINITY;
        for r in 0..limit {
            let rank = FaceRank(r);
            let s = self.face_score_for_counts(rules, pub_state, seat, counts, rank);
            // Ties break to higher FaceRank since `r` increases monotonically.
            if s >= best_score - 1e-12 {
                best_score = s;
                best_rank = rank;
            }
        }
        (best_rank, best_score)
    }

    /// Selects the action index for an opening bid given `counts`.
    fn choose_open_index(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        counts: &[u8; 6],
        actions: &[Action],
    ) -> usize {
        let ones = rules.ones_rank();
        // Rule 3 (H2/H3): when Wild, open on 1s if holding >= k_ones and pure surplus <= t_ones.
        if self.params.level != HumanLevel::H1
            && pub_state.wild == WildState::Wild
            && counts[ones.0 as usize] >= self.params.k_ones
        {
            let s_ones = self.face_score_for_counts(rules, pub_state, seat, counts, ones);
            let min_d_ones = (rules.open_min as f64) - s_ones;
            if min_d_ones <= self.params.t_ones + BOUNDARY_EPS {
                let desired_f = (s_ones + self.params.t_o)
                    .floor()
                    .clamp(rules.open_min as f64, rules.max_freq() as f64)
                    as u8;
                let max_ones_f = (s_ones + self.params.t_ones)
                    .floor()
                    .clamp(rules.open_min as f64, rules.max_freq() as f64)
                    as u8;
                let target_f = desired_f.min(max_ones_f).max(rules.open_min);
                if let Some(idx) = find_bid_on_face_near_freq(rules, actions, ones, target_f) {
                    return idx;
                }
            }
        }

        // Rule 4: open on best face at max(open_min, floor(S(best) + t_o)).min(max_freq).
        let (best_rank, best_score) = self.best_face_for_counts(rules, pub_state, seat, counts);
        let open_f = (best_score + self.params.t_o)
            .floor()
            .clamp(rules.open_min as f64, rules.max_freq() as f64) as u8;

        find_bid_on_face_near_freq(rules, actions, best_rank, open_f)
            .or_else(|| min_bid_index(actions))
            .unwrap_or(0)
    }

    /// Selects the action index for a raise (assuming at least one `Action::Bid` exists in `actions`).
    fn choose_raise_index(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        counts: &[u8; 6],
        actions: &[Action],
    ) -> usize {
        let ones = rules.ones_rank();
        let is_h1 = self.params.level == HumanLevel::H1;

        // Rule 3 (H2/H3): when Wild, bid 1s if holding >= k_ones and lowest legal 1s bid has d_pure <= t_ones.
        if !is_h1
            && pub_state.wild == WildState::Wild
            && counts[ones.0 as usize] >= self.params.k_ones
        {
            if let Some((idx, bid)) = min_bid_on_face(rules, actions, ones) {
                let d_pure = self.bid_surplus_for_counts(rules, pub_state, seat, counts, bid);
                if d_pure <= self.params.t_ones + BOUNDARY_EPS {
                    return idx;
                }
            }
        }

        let limit = if pub_state.wild == WildState::Wild {
            rules.faces - 1
        } else {
            rules.faces
        };

        // Precompute S(r) and the lowest legal bid in `actions` for each eligible face `r`.
        let mut scores = [f64::NEG_INFINITY; 6];
        let mut min_on_face: [Option<(usize, BidId)>; 6] = [None; 6];

        let mut best_rank = FaceRank(0);
        let mut best_score = f64::NEG_INFINITY;
        for r in 0..limit {
            let rank = FaceRank(r);
            let s = self.face_score_for_counts(rules, pub_state, seat, counts, rank);
            scores[r as usize] = s;
            if s >= best_score - 1e-12 {
                best_score = s;
                best_rank = rank;
            }
        }

        for (idx, &act) in actions.iter().enumerate() {
            if let Action::Bid(b) = act {
                let r = rules.bid_rank(b).0 as usize;
                if r < limit as usize {
                    match min_on_face[r] {
                        None => min_on_face[r] = Some((idx, b)),
                        Some((_, cur)) if b < cur => min_on_face[r] = Some((idx, b)),
                        _ => {}
                    }
                }
            }
        }

        // H1: minimal legal raise on best face (fallback to lowest legal bid in `actions`).
        if is_h1 {
            if let Some((idx, _)) = min_on_face[best_rank.0 as usize] {
                return idx;
            }
            return min_bid_index(actions).unwrap_or(0);
        }

        // H2/H3 Rule 2:
        // Prefer best face if its lowest legal raise has d <= t_r; otherwise look for any eligible
        // face with a legal raise having d <= t_r (picking lowest d, ties to higher S, then higher rank).
        // If no legal bid has d <= t_r, fall back to minimum raise on best face.
        let mut chosen_rank = best_rank;
        let best_comfortable = min_on_face[best_rank.0 as usize].is_some_and(|(_, b)| {
            let d = (rules.bid_freq(b) as f64) - scores[best_rank.0 as usize];
            d <= self.params.t_r + BOUNDARY_EPS
        });

        if !best_comfortable {
            let mut alt_best: Option<(FaceRank, f64, f64)> = None; // (rank, d, score)
            for r in 0..limit {
                if let Some((_, b)) = min_on_face[r as usize] {
                    let s = scores[r as usize];
                    let d = (rules.bid_freq(b) as f64) - s;
                    if d <= self.params.t_r + BOUNDARY_EPS {
                        let rank = FaceRank(r);
                        let better = match alt_best {
                            None => true,
                            Some((_, cur_d, cur_s)) => {
                                d < cur_d - 1e-12
                                    || ((d - cur_d).abs() <= 1e-12 && s >= cur_s - 1e-12)
                            }
                        };
                        if better {
                            alt_best = Some((rank, d, s));
                        }
                    }
                }
            }
            if let Some((rank, _, _)) = alt_best {
                chosen_rank = rank;
            }
        }

        // On `chosen_rank`, jump to the highest legal `f` with `d <= t_j` (if any), else min raise.
        if let Some((min_idx, min_bid)) = min_on_face[chosen_rank.0 as usize] {
            let s = scores[chosen_rank.0 as usize];
            let min_d = (rules.bid_freq(min_bid) as f64) - s;
            if min_d <= self.params.t_j + BOUNDARY_EPS {
                let mut jump_best = (min_idx, min_bid);
                for (idx, &act) in actions.iter().enumerate() {
                    if let Action::Bid(b) = act {
                        if rules.bid_rank(b) == chosen_rank && b > jump_best.1 {
                            let d = (rules.bid_freq(b) as f64) - s;
                            if d <= self.params.t_j + BOUNDARY_EPS {
                                jump_best = (idx, b);
                            }
                        }
                    }
                }
                return jump_best.0;
            }
            return min_idx;
        }

        // Edge case (e.g., standing is `(max_freq, 6)` so no non-1 raise exists): lowest legal bid.
        min_bid_index(actions).unwrap_or(0)
    }

    /// Evaluates the pure / boundary-mixed distribution for a single count vector `counts`.
    fn eval_for_counts(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        counts: &[u8; 6],
        actions: &[Action],
    ) -> EvalDist {
        if actions.len() == 1 {
            return EvalDist::Pure(0);
        }

        match pub_state.standing {
            None => EvalDist::Pure(self.choose_open_index(rules, pub_state, seat, counts, actions)),
            Some(standing) => {
                let role = pub_state.role_of(rules, seat);
                let st_rank = rules.bid_rank(standing);
                let st_freq = rules.bid_freq(standing);
                let s_st = self.face_score_for_counts(rules, pub_state, seat, counts, st_rank);
                let d_st = (st_freq as f64) - s_st;

                if role >= 2 {
                    // Out-of-turn (OOT) decision: {Call, Pass}.
                    let pass_idx = actions.iter().position(|&a| a == Action::Pass);
                    let call_idx = actions.iter().position(|&a| a == Action::Call);

                    if self.params.level == HumanLevel::H1
                        || rules.call_model == CallModel::NextOnly
                    {
                        return EvalDist::Pure(pass_idx.unwrap_or(0));
                    }

                    let tx = self.params.t_x;
                    if d_st > tx + BOUNDARY_EPS {
                        EvalDist::Pure(call_idx.unwrap_or(0))
                    } else if (d_st - tx).abs() <= BOUNDARY_EPS {
                        if self.params.level == HumanLevel::H3 {
                            let p_call = self.params.pi.clamp(0.0, 1.0);
                            match (call_idx, pass_idx) {
                                (Some(ci), Some(pi)) if p_call > 0.0 && p_call < 1.0 => {
                                    EvalDist::Split(ci, p_call, pi, 1.0 - p_call)
                                }
                                (Some(ci), _) if p_call >= 1.0 => EvalDist::Pure(ci),
                                (_, Some(pi)) if p_call <= 0.0 => EvalDist::Pure(pi),
                                (Some(ci), _) => EvalDist::Pure(ci),
                                (None, Some(pi)) => EvalDist::Pure(pi),
                                (None, None) => EvalDist::Pure(0),
                            }
                        } else {
                            EvalDist::Pure(call_idx.unwrap_or(0))
                        }
                    } else {
                        EvalDist::Pure(pass_idx.unwrap_or(0))
                    }
                } else {
                    // Next (role == 1): Call or Raise.
                    let call_idx = actions.iter().position(|&a| a == Action::Call);
                    let has_bid = actions.iter().any(|a| matches!(a, Action::Bid(_)));
                    if !has_bid {
                        return EvalDist::Pure(call_idx.unwrap_or(0));
                    }

                    let is_wild_st =
                        pub_state.wild == WildState::Wild && !rules.is_ones_rank(st_rank);
                    let t_c = if is_wild_st {
                        self.params.t_c_wild
                    } else {
                        self.params.t_c_pure
                    };

                    if d_st > t_c + BOUNDARY_EPS {
                        EvalDist::Pure(call_idx.unwrap_or(0))
                    } else if (d_st - t_c).abs() <= BOUNDARY_EPS {
                        if self.params.level == HumanLevel::H3 {
                            let p_call = self.params.pi.clamp(0.0, 1.0);
                            if p_call >= 1.0 {
                                EvalDist::Pure(call_idx.unwrap_or(0))
                            } else {
                                let raise_idx =
                                    self.choose_raise_index(rules, pub_state, seat, counts, actions);
                                if p_call <= 0.0 {
                                    EvalDist::Pure(raise_idx)
                                } else if let Some(ci) = call_idx {
                                    EvalDist::Split(ci, p_call, raise_idx, 1.0 - p_call)
                                } else {
                                    EvalDist::Pure(raise_idx)
                                }
                            }
                        } else {
                            EvalDist::Pure(call_idx.unwrap_or(0))
                        }
                    } else {
                        let raise_idx =
                            self.choose_raise_index(rules, pub_state, seat, counts, actions);
                        EvalDist::Pure(raise_idx)
                    }
                }
            }
        }
    }
}

impl Policy for HumanPolicy {
    fn action_probs(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) {
        assert_eq!(
            actions.len(),
            out_probs.len(),
            "actions len ({}) != out_probs len ({})",
            actions.len(),
            out_probs.len()
        );
        assert!(!actions.is_empty(), "actions must not be empty");
        out_probs.fill(0.0);

        if actions.len() == 1 {
            out_probs[0] = 1.0;
            return;
        }

        let counts = self.hands.counts(hand);
        let dist_real = self.eval_for_counts(rules, pub_state, seat, counts, actions);

        if self.params.level != HumanLevel::H3 {
            dist_real.add_scaled(1.0, out_probs);
            return;
        }

        let beta = self.params.beta.clamp(0.0, 1.0);
        if beta <= 0.0 {
            dist_real.add_scaled(1.0, out_probs);
            return;
        }

        // Exact analytical H3 bluff mixing over all non-1 faces `z` with `counts[z] == 0`.
        let non_ones = (rules.faces - 1) as usize;
        let mut zero_faces = [0usize; 6];
        let mut n_zero = 0usize;
        for (r, &c) in counts.iter().enumerate().take(non_ones) {
            if c == 0 {
                zero_faces[n_zero] = r;
                n_zero += 1;
            }
        }

        if n_zero == 0 {
            dist_real.add_scaled(1.0, out_probs);
            return;
        }

        dist_real.add_scaled(1.0 - beta, out_probs);
        let w_z = beta / (n_zero as f64);
        for &z in &zero_faces[..n_zero] {
            let mut virtual_counts = *counts;
            virtual_counts[z] = 2;
            let dist_z = self.eval_for_counts(rules, pub_state, seat, &virtual_counts, actions);
            dist_z.add_scaled(w_z, out_probs);
        }

        // Guard against tiny floating-point drift so sum is strictly 1.0.
        let sum: f64 = out_probs.iter().sum();
        if (sum - 1.0).abs() > 1e-12 && sum > 0.0 && sum.is_finite() {
            let inv = 1.0 / sum;
            for p in out_probs.iter_mut() {
                *p *= inv;
            }
        }
    }
}

impl HitAwarePolicy for HumanPolicy {
    #[inline]
    fn query_probs(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        _bid_mask: Option<u16>,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) -> bool {
        self.action_probs(rules, pub_state, seat, hand, actions, out_probs);
        true
    }
}

#[inline]
fn min_bid_index(actions: &[Action]) -> Option<usize> {
    let mut best: Option<(usize, BidId)> = None;
    for (i, &a) in actions.iter().enumerate() {
        if let Action::Bid(b) = a {
            match best {
                None => best = Some((i, b)),
                Some((_, cur)) if b < cur => best = Some((i, b)),
                _ => {}
            }
        }
    }
    best.map(|(i, _)| i)
}

#[inline]
fn min_bid_on_face(rules: &Rules, actions: &[Action], rank: FaceRank) -> Option<(usize, BidId)> {
    let mut best: Option<(usize, BidId)> = None;
    for (i, &a) in actions.iter().enumerate() {
        if let Action::Bid(b) = a {
            if rules.bid_rank(b) == rank {
                match best {
                    None => best = Some((i, b)),
                    Some((_, cur)) if b < cur => best = Some((i, b)),
                    _ => {}
                }
            }
        }
    }
    best
}

/// Finds `Action::Bid((target_freq, rank))` in `actions`, falling back gracefully to the highest
/// legal bid on `rank` with `freq <= target_freq`, or the lowest legal bid on `rank` in `actions`.
#[inline]
fn find_bid_on_face_near_freq(
    rules: &Rules,
    actions: &[Action],
    rank: FaceRank,
    target_freq: u8,
) -> Option<usize> {
    if let Some(target_bid) = rules.make_bid(target_freq, rank) {
        if let Some(idx) = actions.iter().position(|&a| a == Action::Bid(target_bid)) {
            return Some(idx);
        }
    }
    let mut best_le: Option<(usize, BidId)> = None;
    let mut best_min: Option<(usize, BidId)> = None;
    for (i, &a) in actions.iter().enumerate() {
        if let Action::Bid(b) = a {
            if rules.bid_rank(b) == rank {
                let f = rules.bid_freq(b);
                if f <= target_freq {
                    match best_le {
                        None => best_le = Some((i, b)),
                        Some((_, cur)) if b > cur => best_le = Some((i, b)),
                        _ => {}
                    }
                }
                match best_min {
                    None => best_min = Some((i, b)),
                    Some((_, cur)) if b < cur => best_min = Some((i, b)),
                    _ => {}
                }
            }
        }
    }
    best_le.or(best_min).map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ld_abs::{legal_actions, ActionMode};

    fn assert_valid_dist(probs: &[f64], expect_pure: bool) {
        assert!(!probs.is_empty());
        let mut sum = 0.0;
        let mut max_p = 0.0f64;
        for &p in probs {
            assert!(p.is_finite(), "non-finite prob {p}");
            assert!(p >= -1e-15, "negative prob {p}");
            sum += p;
            if p > max_p {
                max_p = p;
            }
        }
        assert!(
            (sum - 1.0).abs() < 1e-9,
            "probs must sum to 1.0, got {sum} ({probs:?})"
        );
        if expect_pure {
            assert!(
                (max_p - 1.0).abs() < 1e-12,
                "expected pure distribution (max_p == 1.0), got {max_p} ({probs:?})"
            );
        }
    }

    #[test]
    fn default_bases_match_spec_p4_to_p8() {
        let expected_wild = [(4, 5.0), (5, 6.5), (6, 8.5), (7, 10.0), (8, 11.5)];
        let expected_pure = [(4, 2.5), (5, 3.5), (6, 4.0), (7, 5.0), (8, 6.0)];
        for (p, w) in expected_wild {
            assert_eq!(default_b_wild(p), w);
        }
        for (p, pu) in expected_pure {
            assert_eq!(default_b_pure(p), pu);
        }
    }

    #[test]
    fn universal_params_to_params_for_p() {
        let u = UniversalHumanParams {
            level: HumanLevel::H2,
            delta_b_wild: 0.5,
            delta_b_pure: -0.5,
            kappa: 0.5,
            t_c_wild: 2.0,
            t_c_pure: 1.5,
            t_o: 0.0,
            t_j: -1.0,
            t_r: 1.5,
            k_ones: 3,
            t_ones: 0.0,
            t_x: 4.0,
            pi: 1.0,
            beta: 0.0,
        };
        for p in 4u8..=8 {
            let hp = u.to_params_for_p(p);
            assert_eq!(hp.b_wild, default_b_wild(p) + 0.5);
            assert_eq!(hp.b_pure, default_b_pure(p) - 0.5);
            assert_eq!(hp.level, HumanLevel::H2);
        }
    }

    #[test]
    fn policy_invariants_across_levels_models_and_edge_states() {
        let hands = HandTable::new(5, 6);
        let hand_all_ones = hands.counts_to_id(&[0, 0, 0, 0, 0, 5]);
        let hand_all_different_non1 = hands.counts_to_id(&[1, 1, 1, 1, 1, 0]);
        let hand_five_twos = hands.counts_to_id(&[5, 0, 0, 0, 0, 0]);
        let hand_mixed = hands.counts_to_id(&[0, 2, 0, 1, 0, 2]);
        let test_hands = [
            hand_all_ones,
            hand_all_different_non1,
            hand_five_twos,
            hand_mixed,
        ];

        for p in 4u8..=8 {
            for call_model in [CallModel::OpenCw, CallModel::NextOnly] {
                let rules = Rules::standard(p, call_model);
                for level in HumanLevel::ALL {
                    let params = HumanParams::default_for_p(p, level);
                    let policy = HumanPolicy::new(params, hands.clone());
                    let expect_pure = level != HumanLevel::H3;

                    for mode in [ActionMode::Abstract, ActionMode::FullLegal] {
                        // 1. Opening state.
                        let open_pub = PubState::new_round();
                        let open_actions = legal_actions(&rules, &open_pub, 0, mode);
                        let mut probs = vec![0.0; open_actions.len()];
                        for &h in &test_hands {
                            let hit = policy.query_probs(
                                &rules,
                                &open_pub,
                                None,
                                0,
                                h,
                                open_actions.as_slice(),
                                &mut probs,
                            );
                            assert!(hit);
                            assert_valid_dist(&probs, expect_pure);
                        }

                        // 2. Next state (Wild).
                        let bid_wild = rules.make_bid(rules.open_min + 2, FaceRank(2)).unwrap();
                        let wild_pub = open_pub.apply_bid(&rules, 0, bid_wild);
                        let next_actions = legal_actions(&rules, &wild_pub, 1, mode);
                        let mut next_probs = vec![0.0; next_actions.len()];
                        for &h in &test_hands {
                            policy.action_probs(
                                &rules,
                                &wild_pub,
                                1,
                                h,
                                next_actions.as_slice(),
                                &mut next_probs,
                            );
                            assert_valid_dist(&next_probs, expect_pure);
                        }

                        // 3. Next state (Pure, after wild break on 1s and another non-1 raise).
                        let bid_ones = rules
                            .make_bid(rules.open_min + 2, rules.ones_rank())
                            .unwrap();
                        let pure_pub_1 = wild_pub.apply_bid(&rules, 1, bid_ones);
                        let bid_pure_non1 = rules.make_bid(rules.open_min + 3, FaceRank(3)).unwrap();
                        let pure_pub_2 = pure_pub_1.apply_bid(&rules, 2, bid_pure_non1);
                        let pure_seat = pure_pub_2.next_seat(&rules);
                        let pure_actions = legal_actions(&rules, &pure_pub_2, pure_seat, mode);
                        let mut pure_probs = vec![0.0; pure_actions.len()];
                        for &h in &test_hands {
                            policy.action_probs(
                                &rules,
                                &pure_pub_2,
                                pure_seat,
                                h,
                                pure_actions.as_slice(),
                                &mut pure_probs,
                            );
                            assert_valid_dist(&pure_probs, expect_pure);
                        }

                        // 4. OOT state under OpenCw (Wild and Pure).
                        if call_model == CallModel::OpenCw {
                            for pub_st in [wild_pub, pure_pub_2] {
                                let oot_seat = (pub_st.guesser + 2) % p;
                                let oot_actions = legal_actions(&rules, &pub_st, oot_seat, mode);
                                let mut oot_probs = vec![0.0; oot_actions.len()];
                                for &h in &test_hands {
                                    policy.action_probs(
                                        &rules,
                                        &pub_st,
                                        oot_seat,
                                        h,
                                        oot_actions.as_slice(),
                                        &mut oot_probs,
                                    );
                                    assert_valid_dist(&oot_probs, expect_pure);
                                    if level == HumanLevel::H1 {
                                        let pass_idx = oot_actions
                                            .iter()
                                            .position(|&a| a == Action::Pass)
                                            .unwrap();
                                        assert_eq!(oot_probs[pass_idx], 1.0);
                                    }
                                }
                            }
                        }

                        // 5. Top bid `(max_freq, 1)` where legal_actions == [Action::Call].
                        let top_bid = rules.make_bid(rules.max_freq(), rules.ones_rank()).unwrap();
                        let top_pub = open_pub.apply_bid(&rules, 0, top_bid);
                        let top_actions = legal_actions(&rules, &top_pub, 1, mode);
                        assert_eq!(top_actions.as_slice(), &[Action::Call]);
                        let mut top_probs = [0.0f64; 1];
                        for &h in &test_hands {
                            policy.action_probs(
                                &rules,
                                &top_pub,
                                1,
                                h,
                                top_actions.as_slice(),
                                &mut top_probs,
                            );
                            assert_eq!(top_probs[0], 1.0);
                        }

                        // 6. Penultimate bid `(max_freq, 6)` where only `(max_freq, 1)` raise exists.
                        let penult_bid = rules.make_bid(rules.max_freq(), FaceRank(4)).unwrap();
                        let penult_pub = open_pub.apply_bid(&rules, 0, penult_bid);
                        let penult_actions = legal_actions(&rules, &penult_pub, 1, mode);
                        let mut penult_probs = vec![0.0; penult_actions.len()];
                        for &h in &test_hands {
                            policy.action_probs(
                                &rules,
                                &penult_pub,
                                1,
                                h,
                                penult_actions.as_slice(),
                                &mut penult_probs,
                            );
                            assert_valid_dist(&penult_probs, expect_pure);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn h3_boundary_pi_and_bluff_beta_are_exact() {
        let rules = Rules::standard(4, CallModel::OpenCw);
        let hands = HandTable::new(5, 6);

        // 1. Exact boundary mixing at Next (`beta = 0.0`, `pi = 0.35`).
        // P=4, b_wild = 5.0, kappa = 0.0. Hand = [1, 1, 1, 1, 1, 0] -> mine(4) = 1 -> S(4) = 6.0.
        // Standing bid = 8x4 -> d = 8.0 - 6.0 = 2.0 == t_c_wild.
        let mut params = HumanParams::default_for_p(4, HumanLevel::H3);
        params.kappa = 0.0;
        params.t_c_wild = 2.0;
        params.t_x = 4.0;
        params.pi = 0.35;
        params.beta = 0.0;
        let policy = HumanPolicy::new(params.clone(), hands.clone());

        let hand_no_zeros = hands.counts_to_id(&[1, 1, 1, 1, 1, 0]);
        let st_bid = rules.make_bid(8, FaceRank(2)).unwrap(); // 8x4
        let pub_st = PubState::new_round().apply_bid(&rules, 0, st_bid);
        let actions = legal_actions(&rules, &pub_st, 1, ActionMode::FullLegal);
        let mut probs = vec![0.0; actions.len()];
        policy.action_probs(&rules, &pub_st, 1, hand_no_zeros, actions.as_slice(), &mut probs);
        assert_valid_dist(&probs, false);
        assert!((probs[0] - 0.35).abs() < 1e-12, "expected Call prob 0.35, got {}", probs[0]);
        let non_call_sum: f64 = probs[1..].iter().sum();
        assert!((non_call_sum - 0.65).abs() < 1e-12);

        // 2. Exact boundary mixing at OOT (`d == t_x == 4.0`, `pi = 0.35`).
        let st_oot = rules.make_bid(10, FaceRank(2)).unwrap(); // 10x4 -> d = 10 - 6 = 4.0 == t_x
        let pub_oot = PubState::new_round().apply_bid(&rules, 0, st_oot);
        let oot_actions = legal_actions(&rules, &pub_oot, 2, ActionMode::FullLegal);
        let mut oot_probs = vec![0.0; oot_actions.len()];
        policy.action_probs(
            &rules,
            &pub_oot,
            2,
            hand_no_zeros,
            oot_actions.as_slice(),
            &mut oot_probs,
        );
        assert!((oot_probs[0] - 0.35).abs() < 1e-12);
        assert!((oot_probs[1] - 0.65).abs() < 1e-12);

        // 3. Exact bluff mixing (`beta = 0.20`) on Opening:
        // Hand = [1, 1, 1, 0, 0, 2] -> two zero-count non-1 faces: rank 3 (face 5) and rank 4 (face 6).
        // Under real counts, best non-1 face is rank 2 (face 4, count 1+2=3, S=8.0) -> opens 8x4.
        // Under virtual z=3 (face 5 -> count 2+2=4, S=9.0) -> opens 9x5.
        // Under virtual z=4 (face 6 -> count 2+2=4, S=9.0) -> opens 9x6.
        // Expected distribution: 0.80 on 8x4, 0.10 on 9x5, 0.10 on 9x6!
        let mut b_params = HumanParams::default_for_p(4, HumanLevel::H3);
        b_params.t_o = 0.0;
        b_params.k_ones = 6; // disable ones opening
        b_params.beta = 0.20;
        let b_policy = HumanPolicy::new(b_params, hands.clone());
        let hand_two_zeros = hands.counts_to_id(&[1, 1, 1, 0, 0, 2]);
        let open_pub = PubState::new_round();
        let open_actions = legal_actions(&rules, &open_pub, 0, ActionMode::FullLegal);
        let mut open_probs = vec![0.0; open_actions.len()];
        b_policy.action_probs(
            &rules,
            &open_pub,
            0,
            hand_two_zeros,
            open_actions.as_slice(),
            &mut open_probs,
        );
        assert_valid_dist(&open_probs, false);

        let idx_8x4 = open_actions
            .iter()
            .position(|&a| a == Action::Bid(rules.make_bid(8, FaceRank(2)).unwrap()))
            .unwrap();
        let idx_9x5 = open_actions
            .iter()
            .position(|&a| a == Action::Bid(rules.make_bid(9, FaceRank(3)).unwrap()))
            .unwrap();
        let idx_9x6 = open_actions
            .iter()
            .position(|&a| a == Action::Bid(rules.make_bid(9, FaceRank(4)).unwrap()))
            .unwrap();

        assert!((open_probs[idx_8x4] - 0.80).abs() < 1e-12);
        assert!((open_probs[idx_9x5] - 0.10).abs() < 1e-12);
        assert!((open_probs[idx_9x6] - 0.10).abs() < 1e-12);
    }

    #[test]
    fn h2_rules_kappa_jump_ones_and_comfort_cap() {
        let rules = Rules::standard(4, CallModel::OpenCw);
        let hands = HandTable::new(5, 6);
        let mut params = HumanParams::default_for_p(4, HumanLevel::H2);
        params.kappa = 1.0;
        params.t_c_wild = 2.0;
        params.t_j = -1.0;
        params.t_r = 1.0;
        params.k_ones = 3;
        params.t_ones = 0.0;
        let policy = HumanPolicy::new(params, hands.clone());

        // Ones-break trigger: 4 ones, standing 5x2 -> lowest 1s bid is 5x1, S_pure(1) = 2.5 + 4 = 6.5,
        // d_pure = 5 - 6.5 = -1.5 <= t_ones (0.0) -> bids 5x1!
        let hand_4_ones = hands.counts_to_id(&[1, 0, 0, 0, 0, 4]);
        let st = rules.make_bid(5, FaceRank(0)).unwrap(); // 5x2
        let pub_st = PubState::new_round().apply_bid(&rules, 0, st);
        let actions = legal_actions(&rules, &pub_st, 1, ActionMode::FullLegal);
        let mut probs = vec![0.0; actions.len()];
        policy.action_probs(&rules, &pub_st, 1, hand_4_ones, actions.as_slice(), &mut probs);
        let idx_5x1 = actions
            .iter()
            .position(|&a| a == Action::Bid(rules.make_bid(5, rules.ones_rank()).unwrap()))
            .unwrap();
        assert_eq!(probs[idx_5x1], 1.0);

        // 2. Verify kappa increases S(rank) for other players' claims.
        let pub_k = PubState::new_round()
            .apply_bid(&rules, 0, rules.make_bid(5, FaceRank(0)).unwrap())
            .apply_bid(&rules, 1, rules.make_bid(5, FaceRank(1)).unwrap());
        let s_with_claim = policy.face_score(&rules, &pub_k, 2, hand_4_ones, FaceRank(0));
        let s_no_claim = policy.face_score(&rules, &pub_k, 2, hand_4_ones, FaceRank(2));
        // hand_4_ones has counts[0]=1, counts[2]=0, ones=4; claim on rank 0 adds +1.0.
        assert!((s_with_claim - (5.0 + 5.0 + 1.0)).abs() < 1e-12);
        assert!((s_no_claim - (5.0 + 4.0 + 0.0)).abs() < 1e-12);

        // 3. H2 jump (`t_j = -1.0`): hand with 5 sixes (0 ones -> no ones-break), S(6) = 5.0 + 5 = 10.0.
        // Standing 5x2 -> d(5x2) = 5.0 - 6.0 = -1.0 <= t_c_wild (2.0) -> Raise on best face 6.
        // Highest legal f on face 6 with f - 10.0 <= -1.0 is 9x6 (jumps from 5x6 to 9x6).
        let hand_5_sixes = hands.counts_to_id(&[0, 0, 0, 0, 5, 0]);
        let mut jump_probs = vec![0.0; actions.len()];
        policy.action_probs(
            &rules,
            &pub_st,
            1,
            hand_5_sixes,
            actions.as_slice(),
            &mut jump_probs,
        );
        let idx_9x6 = actions
            .iter()
            .position(|&a| a == Action::Bid(rules.make_bid(9, FaceRank(4)).unwrap()))
            .unwrap();
        assert_eq!(jump_probs[idx_9x6], 1.0);

        // With `t_j = -10.0` (disabled sentinel), the same state makes minimal raise 5x6.
        let mut no_jump_params = policy.params.clone();
        no_jump_params.t_j = -10.0;
        let no_jump_policy = HumanPolicy::new(no_jump_params, hands.clone());
        let mut no_jump_probs = vec![0.0; actions.len()];
        no_jump_policy.action_probs(
            &rules,
            &pub_st,
            1,
            hand_5_sixes,
            actions.as_slice(),
            &mut no_jump_probs,
        );
        let idx_5x6 = actions
            .iter()
            .position(|&a| a == Action::Bid(rules.make_bid(5, FaceRank(4)).unwrap()))
            .unwrap();
        assert_eq!(no_jump_probs[idx_5x6], 1.0);

        // 4. H2 comfort cap (`t_r`) switch and fallback:
        // Seat 0 bids 5x2 (claim on face 2), seat 1 bids 8x5 (standing). Seat 2 holds [2,0,0,0,2,1].
        // With kappa = 0.5: S(2) = 5.0 + 3 + 0.5 = 8.5 (best face, min raise 9x2 has d = +0.5),
        // S(6) = 5.0 + 3 + 0.0 = 8.0 (min raise 8x6 has d = 0.0), S(5) = 6.0 (d(8x5) = 2.0 <= 2.5).
        let pub_cap = PubState::new_round()
            .apply_bid(&rules, 0, rules.make_bid(5, FaceRank(0)).unwrap())
            .apply_bid(&rules, 1, rules.make_bid(8, FaceRank(3)).unwrap());
        let hand_cap = hands.counts_to_id(&[2, 0, 0, 0, 2, 1]);
        let cap_actions = legal_actions(&rules, &pub_cap, 2, ActionMode::FullLegal);

        // 4a. With t_r = 0.0: best face 9x2 (d = +0.5 > 0.0) is uncomfortable, so switch to 8x6 (d = 0.0 <= 0.0).
        let mut cap_params = HumanParams::default_for_p(4, HumanLevel::H2);
        cap_params.kappa = 0.5;
        cap_params.t_c_wild = 2.5;
        cap_params.t_j = -10.0;
        cap_params.t_r = 0.0;
        cap_params.k_ones = 6;
        let cap_policy = HumanPolicy::new(cap_params.clone(), hands.clone());
        let mut cap_probs = vec![0.0; cap_actions.len()];
        cap_policy.action_probs(
            &rules,
            &pub_cap,
            2,
            hand_cap,
            cap_actions.as_slice(),
            &mut cap_probs,
        );
        let idx_8x6 = cap_actions
            .iter()
            .position(|&a| a == Action::Bid(rules.make_bid(8, FaceRank(4)).unwrap()))
            .unwrap();
        assert_eq!(cap_probs[idx_8x6], 1.0);

        // 4b. With t_r = -0.5: no legal face has d <= -0.5, so fall back to minimal raise on best face (9x2).
        cap_params.t_r = -0.5;
        let fb_policy = HumanPolicy::new(cap_params, hands);
        let mut fb_probs = vec![0.0; cap_actions.len()];
        fb_policy.action_probs(
            &rules,
            &pub_cap,
            2,
            hand_cap,
            cap_actions.as_slice(),
            &mut fb_probs,
        );
        let idx_9x2 = cap_actions
            .iter()
            .position(|&a| a == Action::Bid(rules.make_bid(9, FaceRank(0)).unwrap()))
            .unwrap();
        assert_eq!(fb_probs[idx_9x2], 1.0);
    }

    #[test]
    fn p8_low_t_o_allows_opening_at_open_min() {
        let rules = Rules::standard(8, CallModel::OpenCw);
        let hands = HandTable::new(5, 6);
        assert_eq!(rules.open_min, 9);
        assert_eq!(default_b_wild(8), 11.5);

        let open_pub = PubState::new_round();
        let open_actions = legal_actions(&rules, &open_pub, 0, ActionMode::FullLegal);

        // Hand with mine = 2 on best face (face 2): S(2) = 11.5 + 2 = 13.5.
        // With t_o = -4.5: floor(13.5 - 4.5) = 9 == P + 1.
        let hand_mine2 = hands.counts_to_id(&[2, 1, 1, 1, 0, 0]);
        let mut params = HumanParams::default_for_p(8, HumanLevel::H2);
        params.t_o = -4.5;
        params.k_ones = 6;
        let policy = HumanPolicy::new(params.clone(), hands.clone());
        let mut probs = vec![0.0; open_actions.len()];
        policy.action_probs(
            &rules,
            &open_pub,
            0,
            hand_mine2,
            open_actions.as_slice(),
            &mut probs,
        );
        let idx_9x2 = open_actions
            .iter()
            .position(|&a| a == Action::Bid(rules.make_bid(9, FaceRank(0)).unwrap()))
            .unwrap();
        assert_eq!(probs[idx_9x2], 1.0);

        // Average hand with mine = 3 on best face (face 2): S(2) = 11.5 + 3 = 14.5.
        // With t_o = -5.0: floor(14.5 - 5.0) = 9 == P + 1.
        let hand_mine3 = hands.counts_to_id(&[2, 1, 1, 0, 0, 1]);
        params.t_o = -5.0;
        let policy_m5 = HumanPolicy::new(params, hands);
        let mut probs_m5 = vec![0.0; open_actions.len()];
        policy_m5.action_probs(
            &rules,
            &open_pub,
            0,
            hand_mine3,
            open_actions.as_slice(),
            &mut probs_m5,
        );
        assert_eq!(probs_m5[idx_9x2], 1.0);
    }
}

