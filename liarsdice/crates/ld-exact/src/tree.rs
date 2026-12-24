use ld_core::{Action, BidId, CallModel, HandId, HandTable, PubState, Rules, WildState};

/// Maximum number of distinct bids supported by `ExactGame` (`2^16 = 65536` public bid masks).
pub const MAX_EXACT_BIDS: usize = 16;

/// Maximum number of multiset hand classes supported by `ExactGame` stack-allocated buffers.
pub const MAX_EXACT_HANDS: usize = 64;

/// Maximum number of seats supported by `ExactGame`.
pub const MAX_EXACT_SEATS: usize = 8;

/// Maximum total dice supported by `ExactGame` (`p * dice <= 40`).
const MAX_TOTAL_DICE: usize = 40;

/// One full deal of hands to all seats `0..rules.p` with its exact product probability.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Deal {
    /// Hands for seats `0..rules.p`; entries `rules.p..8` are `HandId(0)`.
    pub hands: [HandId; MAX_EXACT_SEATS],
    /// Exact probability of this deal (`prod_s hand_prob(hands[s])`).
    pub prob: f64,
}

/// One public decision node in the exact extensive-form game tree.
///
/// Pairing `(id, hand)` uniquely identifies an exact perfect-recall infoset.
#[derive(Clone, Debug)]
pub struct PublicDecisionNode {
    /// Dense index in `ExactGame::decision_nodes`.
    pub id: usize,
    /// Full bid history bitmask (`bit b` set iff `BidId(b)` has been made).
    pub bid_mask: u32,
    /// Exact `PubState` corresponding to `bid_mask`.
    pub pub_state: PubState,
    /// Acting seat (`0..rules.p`).
    pub seat: u8,
    /// Clockwise role offset (`0` = opener, `1` = next, `2..p-1` = OOT).
    pub role: u8,
    /// Exact ordered legal actions at this decision node.
    pub actions: Vec<Action>,
    /// Starting offset in `ExactStrategy`'s flat probability buffer.
    ///
    /// Hand `h` occupies `prob_offset + h * actions.len() .. prob_offset + (h + 1) * actions.len()`.
    pub prob_offset: usize,
}

/// Public bidding history node indexed directly by `bid_mask in 0..(1 << num_bids)`.
#[derive(Clone, Debug)]
pub struct BidMaskNode {
    pub bid_mask: u32,
    pub pub_state: PubState,
    /// Primary decision node ID (`Opener` if `bid_mask == 0`, else `Next`).
    pub primary_node_id: usize,
    /// OOT decision node IDs for clockwise roles `2..p` (empty if `NextOnly`, `p == 2`, opening, or top bid).
    pub oot_node_ids: Vec<usize>,
}

/// Exact extensive-form game tree and deal table for a small `Rules` instance (such as Tiny T2 or T3).
#[derive(Clone, Debug)]
pub struct ExactGame {
    pub rules: Rules,
    pub hand_table: HandTable,
    pub hand_probs: Vec<f64>,
    pub deals: Vec<Deal>,
    pub bid_nodes: Vec<BidMaskNode>,
    pub decision_nodes: Vec<PublicDecisionNode>,
    pub total_strategy_entries: usize,
    /// Flat match counts indexed by `((bid_id * 2 + wild_idx) * num_hands + hand_id)`.
    match_counts: Vec<u8>,
}

impl ExactGame {
    /// Builds the exact public game tree and deal table for `rules`.
    ///
    /// Panics if `rules.num_bids() > MAX_EXACT_BIDS` or `hand_table.num_classes() > MAX_EXACT_HANDS`.
    pub fn new(rules: Rules) -> Self {
        rules.validate();
        let num_bids = rules.num_bids();
        assert!(
            num_bids <= MAX_EXACT_BIDS,
            "ExactGame supports at most {} bids, got {}",
            MAX_EXACT_BIDS,
            num_bids
        );
        let p = rules.p as usize;
        assert!(p <= MAX_EXACT_SEATS);
        assert!((rules.total_dice() as usize) <= MAX_TOTAL_DICE);

        let hand_table = HandTable::new(rules.dice, rules.faces);
        let num_hands = hand_table.num_classes();
        assert!(
            num_hands <= MAX_EXACT_HANDS,
            "ExactGame supports at most {} hand classes, got {}",
            MAX_EXACT_HANDS,
            num_hands
        );

        let hand_probs: Vec<f64> = hand_table.classes().iter().map(|c| c.prob).collect();

        // Precompute match counts for every (bid_id, wild_state, hand_id).
        let mut match_counts = vec![0u8; num_bids * 2 * num_hands];
        for b in 0..num_bids {
            let rank = rules.bid_rank(BidId(b as u8));
            for (wild_idx, wild) in [WildState::Wild, WildState::Pure].into_iter().enumerate() {
                let base = (b * 2 + wild_idx) * num_hands;
                for h in 0..num_hands {
                    match_counts[base + h] =
                        hand_table.own_match_count(&rules, HandId(h as u8), rank, wild);
                }
            }
        }

        // Enumerate all num_hands^p deals with exact product probabilities.
        let num_deals = num_hands.pow(p as u32);
        let mut deals = Vec::with_capacity(num_deals);
        let mut cur_hands = [HandId(0); MAX_EXACT_SEATS];
        Self::enumerate_deals(0, p, &hand_probs, 1.0, &mut cur_hands, &mut deals);
        debug_assert_eq!(deals.len(), num_deals);

        // Build public tree over all 2^num_bids bid masks.
        let num_masks = 1usize << num_bids;
        let mut bid_nodes = Vec::with_capacity(num_masks);
        let mut decision_nodes = Vec::new();
        let mut total_strategy_entries = 0usize;

        for mask_usize in 0..num_masks {
            let mask = mask_usize as u32;
            let pub_state = Self::reconstruct_pub_state(&rules, mask);

            if mask == 0 {
                let actions: Vec<Action> = (0..num_bids).map(|b| Action::Bid(BidId(b as u8))).collect();
                let id = decision_nodes.len();
                let prob_offset = total_strategy_entries;
                total_strategy_entries += num_hands * actions.len();
                decision_nodes.push(PublicDecisionNode {
                    id,
                    bid_mask: mask,
                    pub_state,
                    seat: 0,
                    role: 0,
                    actions,
                    prob_offset,
                });
                bid_nodes.push(BidMaskNode {
                    bid_mask: mask,
                    pub_state,
                    primary_node_id: id,
                    oot_node_ids: Vec::new(),
                });
            } else {
                let standing = pub_state.standing.expect("non-zero mask has standing bid");
                let standing_idx = standing.0 as usize;
                let next_seat = pub_state.next_seat(&rules);
                let num_raises = num_bids - 1 - standing_idx;

                let mut next_actions = Vec::with_capacity(1 + num_raises);
                next_actions.push(Action::Call);
                for b in (standing_idx + 1)..num_bids {
                    next_actions.push(Action::Bid(BidId(b as u8)));
                }

                let primary_id = decision_nodes.len();
                let prob_offset = total_strategy_entries;
                total_strategy_entries += num_hands * next_actions.len();
                decision_nodes.push(PublicDecisionNode {
                    id: primary_id,
                    bid_mask: mask,
                    pub_state,
                    seat: next_seat,
                    role: 1,
                    actions: next_actions,
                    prob_offset,
                });

                let mut oot_node_ids = Vec::new();
                if rules.call_model == CallModel::OpenCw && p >= 3 && num_raises > 0 {
                    oot_node_ids.reserve(p - 2);
                    for role in 2..p {
                        let oot_seat = ((pub_state.guesser as usize + role) % p) as u8;
                        let oot_actions = vec![Action::Call, Action::Pass];
                        let oot_id = decision_nodes.len();
                        let oot_offset = total_strategy_entries;
                        total_strategy_entries += num_hands * oot_actions.len();
                        decision_nodes.push(PublicDecisionNode {
                            id: oot_id,
                            bid_mask: mask,
                            pub_state,
                            seat: oot_seat,
                            role: role as u8,
                            actions: oot_actions,
                            prob_offset: oot_offset,
                        });
                        oot_node_ids.push(oot_id);
                    }
                }

                bid_nodes.push(BidMaskNode {
                    bid_mask: mask,
                    pub_state,
                    primary_node_id: primary_id,
                    oot_node_ids,
                });
            }
        }

        Self {
            rules,
            hand_table,
            hand_probs,
            deals,
            bid_nodes,
            decision_nodes,
            total_strategy_entries,
            match_counts,
        }
    }

    fn enumerate_deals(
        seat: usize,
        p: usize,
        hand_probs: &[f64],
        prob_so_far: f64,
        cur: &mut [HandId; MAX_EXACT_SEATS],
        out: &mut Vec<Deal>,
    ) {
        if seat == p {
            out.push(Deal {
                hands: *cur,
                prob: prob_so_far,
            });
            return;
        }
        for (h, &hp) in hand_probs.iter().enumerate() {
            cur[seat] = HandId(h as u8);
            Self::enumerate_deals(seat + 1, p, hand_probs, prob_so_far * hp, cur, out);
        }
    }

    /// Reconstructs the exact `PubState` for a `bid_mask` by replaying set bits in ascending order.
    pub fn reconstruct_pub_state(rules: &Rules, bid_mask: u32) -> PubState {
        let mut state = PubState::new_round();
        let mut rem = bid_mask;
        let mut turn = 0usize;
        while rem != 0 {
            let b = rem.trailing_zeros() as u8;
            rem &= rem - 1;
            let bidder = (turn % rules.p as usize) as u8;
            state = state.apply_bid(rules, bidder, BidId(b));
            turn += 1;
        }
        state
    }

    /// Number of players `P`.
    #[inline]
    pub const fn num_players(&self) -> usize {
        self.rules.p as usize
    }

    /// Number of distinct legal bids.
    #[inline]
    pub const fn num_bids(&self) -> usize {
        self.rules.num_bids()
    }

    /// Number of distinct multiset hand classes.
    #[inline]
    pub fn num_hands(&self) -> usize {
        self.hand_probs.len()
    }

    /// Number of public decision nodes (`Opener` + `Next` + `OOT`).
    #[inline]
    pub fn num_decision_nodes(&self) -> usize {
        self.decision_nodes.len()
    }

    /// Total number of exact perfect-recall infosets (`num_decision_nodes * num_hands`).
    #[inline]
    pub fn num_infosets(&self) -> usize {
        self.decision_nodes.len() * self.num_hands()
    }

    /// Precomputed match count slice of length `num_hands()` for `(bid, wild)`.
    #[inline]
    pub(crate) fn match_counts_slice(&self, bid: BidId, wild: WildState) -> &[u8] {
        let wild_idx = match wild {
            WildState::Wild => 0,
            WildState::Pure => 1,
        };
        let n = self.num_hands();
        let base = ((bid.0 as usize) * 2 + wild_idx) * n;
        &self.match_counts[base..base + n]
    }

    /// Computes exact counterfactual payoff vector `out_cfv[0..num_hands]` for traverser `tr`
    /// at a terminal call `(pub_state.standing, pub_state.wild, pub_state.guesser, caller)`
    /// given `opp_reach[seat][0..num_hands]` for all seats `seat != tr`.
    ///
    /// Payoff is `-1.0` to the loser and `0.0` to every other player.
    #[inline]
    pub(crate) fn terminal_cfv(
        &self,
        pub_state: &PubState,
        caller: u8,
        tr: usize,
        opp_reach: &[[f64; MAX_EXACT_HANDS]; MAX_EXACT_SEATS],
        out_cfv: &mut [f64; MAX_EXACT_HANDS],
    ) {
        let num_hands = self.num_hands();
        let standing = pub_state.standing.expect("terminal call requires standing bid");
        let wild = pub_state.wild;
        let guesser = pub_state.guesser;
        let tr_u8 = tr as u8;
        if tr_u8 != guesser && tr_u8 != caller {
            out_cfv[..num_hands].fill(0.0);
            return;
        }

        let p = self.num_players();
        let dice = self.rules.dice as usize;
        let freq = self.rules.bid_freq(standing) as usize;
        let mc = self.match_counts_slice(standing, wild);

        // Exact distribution of total matching dice held by all opponents `s != tr`,
        // weighted by product of opponent reach probabilities.
        let mut other_dist = [0.0f64; MAX_TOTAL_DICE + 1];
        other_dist[0] = 1.0;
        let mut cur_max = 0usize;

        for (s, seat_reach) in opp_reach.iter().enumerate().take(p) {
            if s == tr {
                continue;
            }
            let mut seat_dist = [0.0f64; 6]; // dice <= 5, so count in 0..=5
            for h in 0..num_hands {
                seat_dist[mc[h] as usize] += seat_reach[h];
            }
            let next_max = cur_max + dice;
            let mut next_dist = [0.0f64; MAX_TOTAL_DICE + 1];
            for (c_prev, &p_prev) in other_dist.iter().enumerate().take(cur_max + 1) {
                if p_prev == 0.0 {
                    continue;
                }
                for (c_add, &p_add) in seat_dist.iter().enumerate().take(dice + 1) {
                    next_dist[c_prev + c_add] += p_prev * p_add;
                }
            }
            other_dist[..=next_max].copy_from_slice(&next_dist[..=next_max]);
            cur_max = next_max;
        }

        if tr_u8 == caller {
            // Caller loses iff own + others >= freq.
            for h in 0..num_hands {
                let own = mc[h] as usize;
                let need = freq.saturating_sub(own);
                let mut loss_prob = 0.0;
                if need <= cur_max {
                    for &p_c in &other_dist[need..=cur_max] {
                        loss_prob += p_c;
                    }
                }
                out_cfv[h] = -loss_prob;
            }
        } else {
            // Guesser loses iff own + others < freq.
            for h in 0..num_hands {
                let own = mc[h] as usize;
                let limit = freq.saturating_sub(own).min(cur_max + 1);
                let mut loss_prob = 0.0;
                for &p_c in &other_dist[..limit] {
                    loss_prob += p_c;
                }
                out_cfv[h] = -loss_prob;
            }
        }
    }
}
