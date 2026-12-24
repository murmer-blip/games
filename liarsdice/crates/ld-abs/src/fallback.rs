use ld_core::{Action, BidId, FaceRank, HandId, HandTable, Policy, ProbTable, PubState, Rules, WildState};

/// Next-player call probability threshold for `FallbackPolicy`.
pub const NEXT_CALL_THRESHOLD: f64 = 0.25;

/// Out-of-turn (OOT) call probability threshold for `FallbackPolicy`.
pub const OOT_CALL_THRESHOLD: f64 = 0.05;

/// Naive-q fallback policy used for unvisited infosets and baseline benchmarking.
#[derive(Clone, Debug)]
pub struct FallbackPolicy {
    pub probs: ProbTable,
    pub hands: HandTable,
}

impl FallbackPolicy {
    /// Constructs a `FallbackPolicy` from prebuilt probability and hand tables.
    pub fn new(probs: ProbTable, hands: HandTable) -> Self {
        assert_eq!(
            probs.faces(),
            hands.faces(),
            "ProbTable faces ({}) must match HandTable faces ({})",
            probs.faces(),
            hands.faces()
        );
        Self { probs, hands }
    }

    /// Convenience constructor building `ProbTable` and `HandTable` for `rules`.
    pub fn for_rules(rules: &Rules) -> Self {
        Self::new(
            ProbTable::for_rules(rules),
            HandTable::new(rules.dice, rules.faces),
        )
    }

    /// Selects the naive opening face rank for `hand`: the non-1 rank maximizing
    /// `own_match_count(Wild)` with ties broken by higher `FaceRank`.
    #[inline]
    pub fn best_opening_rank(&self, rules: &Rules, hand: HandId) -> FaceRank {
        // Because wild 1s add to any non-1 face x, c_x + c_1 >= c_1 always holds,
        // so the best non-1 face in 0..(faces - 1) always achieves the global max.
        let mut best_rank = FaceRank(0);
        let mut best_count = 0u8;
        for r in 0..(rules.faces - 1) {
            let rank = FaceRank(r);
            let count = self.hands.own_match_count(rules, hand, rank, WildState::Wild);
            if count >= best_count {
                best_count = count;
                best_rank = rank;
            }
        }
        best_rank
    }
}

impl Policy for FallbackPolicy {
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

        match pub_state.standing {
            None => {
                let best_rank = self.best_opening_rank(rules, hand);
                let target = rules
                    .make_bid(rules.open_min, best_rank)
                    .expect("opening bid (open_min, best_rank) must be valid");
                if let Some(idx) = actions.iter().position(|&a| a == Action::Bid(target)) {
                    out_probs[idx] = 1.0;
                    return;
                }
                // Defensive fallback if a caller passed a restricted slice without `target`.
                let idx = min_bid_index(actions).unwrap_or(0);
                out_probs[idx] = 1.0;
            }
            Some(standing) => {
                let role = pub_state.role_of(rules, seat);
                let rank = rules.bid_rank(standing);
                let own_match = self.hands.own_match_count(rules, hand, rank, pub_state.wild);
                let q = self.probs.prob_bid_true(rules, standing, pub_state.wild, own_match);

                if role >= 2 {
                    // OOT: Call if q < 0.05, else Pass.
                    let want = if q < OOT_CALL_THRESHOLD {
                        Action::Call
                    } else {
                        Action::Pass
                    };
                    let idx = actions.iter().position(|&a| a == want).unwrap_or(0);
                    out_probs[idx] = 1.0;
                } else {
                    // Next (role == 1): Call if q < 0.25 or no raise available; else minimum raise.
                    if q < NEXT_CALL_THRESHOLD || actions.len() == 1 {
                        let idx = actions.iter().position(|&a| a == Action::Call).unwrap_or(0);
                        out_probs[idx] = 1.0;
                    } else if let Some(idx) = min_bid_index(actions) {
                        out_probs[idx] = 1.0;
                    } else {
                        let idx = actions.iter().position(|&a| a == Action::Call).unwrap_or(0);
                        out_probs[idx] = 1.0;
                    }
                }
            }
        }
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
