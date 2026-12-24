use ld_core::{BidId, HandId, PubState, Rules, WildState, NO_LAST_RANK};
use serde::{Deserialize, Serialize};

/// Infoset abstraction level.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum AbstractionLevel {
    /// Compact tabular abstraction used for training (dense bijective index).
    A1 = 0,
    /// Finer abstraction used for best-response verification / escalation (hash table).
    A2 = 1,
}

impl AbstractionLevel {
    /// Converts raw 2-bit level code into `AbstractionLevel`.
    #[inline]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        match bits {
            0 => Some(Self::A1),
            1 => Some(Self::A2),
            _ => None,
        }
    }
}

/// Extracted A1 infoset features for a decision node `(pub_state, seat, hand)`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct A1Features {
    /// Canonical multiset hand class id (`0..num_hand_classes`).
    pub hand: u8,
    /// Standing `BidId.0`, or `0xFF` (`BidId::NONE.0`) at opening.
    pub standing: u8,
    /// Clockwise role offset (`0` opener, `1` Next, `2..P-1` OOT).
    pub role: u8,
    /// `1` if `WildState::Wild`, `0` if `WildState::Pure`.
    pub wild: u8,
    /// Previous bid `FaceRank.0` (`0..faces`), or `7` (`NO_LAST_RANK`) if no prior bid.
    pub prev_rank: u8,
    /// Frequency jump capped at `3`: `0` at opening; `(f - open_min).min(3)` on first bid;
    /// `(f - f_prev).min(3)` otherwise.
    pub gap: u8,
    /// Number of distinct seats other than `guesser` who bid the standing face, capped at `2`
    /// (`0` at opening).
    pub sup: u8,
    /// `1` if `seat` has already bid this round, `0` otherwise (`0` at opening).
    pub lap: u8,
}

impl A1Features {
    /// Extracts A1 features from `(rules, pub_state, seat, hand)`.
    #[inline]
    pub fn extract(rules: &Rules, pub_state: &PubState, seat: u8, hand: HandId) -> Self {
        debug_assert!(seat < rules.p);
        let role = pub_state.role_of(rules, seat);
        let wild = u8::from(pub_state.wild == WildState::Wild);

        match pub_state.standing {
            None => Self {
                hand: hand.0,
                standing: BidId::NONE.0,
                role,
                wild,
                prev_rank: NO_LAST_RANK,
                gap: 0,
                sup: 0,
                lap: 0,
            },
            Some(st) => {
                let f = rules.bid_freq(st);
                let (prev_rank, gap) = match pub_state.prev {
                    None => (NO_LAST_RANK, f.saturating_sub(rules.open_min).min(3)),
                    Some(prev) => (
                        rules.bid_rank(prev).0,
                        f.saturating_sub(rules.bid_freq(prev)).min(3),
                    ),
                };
                let sup = pub_state
                    .support_count_other_than(rules.bid_rank(st), pub_state.guesser)
                    .min(2);
                let lap = u8::from(pub_state.has_acted(seat));

                Self {
                    hand: hand.0,
                    standing: st.0,
                    role,
                    wild,
                    prev_rank,
                    gap,
                    sup,
                    lap,
                }
            }
        }
    }
}

/// Extracted A2 infoset features (superset of `A1Features`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct A2Features {
    // --- A1 fields ---
    pub hand: u8,
    pub standing: u8,
    pub role: u8,
    pub wild: u8,
    pub prev_rank: u8,
    pub gap: u8,
    pub sup: u8,
    pub lap: u8,
    // --- A2 extra fields ---
    /// 6-bit mask of all `FaceRank`s bid at least once so far this round.
    pub faces_mask: u8,
    /// Second-previous bid `FaceRank.0` (`0..faces`), or `7` (`NO_LAST_RANK`) if none.
    pub prev2_rank: u8,
    /// Frequency jump `(f_prev - f_prev2).min(3)` if both `prev` and `prev2` exist, else `0`.
    pub gap2: u8,
    /// Total bids placed so far this round, capped at `15`.
    pub n_bids: u8,
    /// Actor's own most recent bid `FaceRank.0` (`0..faces`), or `7` (`NO_LAST_RANK`) if none.
    pub own_last_rank: u8,
}

impl A2Features {
    /// Extracts A2 features from `(rules, pub_state, seat, hand)`.
    #[inline]
    pub fn extract(rules: &Rules, pub_state: &PubState, seat: u8, hand: HandId) -> Self {
        let a1 = A1Features::extract(rules, pub_state, seat, hand);
        let faces_mask = pub_state.bid_faces_mask();
        let prev2_rank = match pub_state.prev2 {
            None => NO_LAST_RANK,
            Some(p2) => rules.bid_rank(p2).0,
        };
        let gap2 = match (pub_state.prev, pub_state.prev2) {
            (Some(p), Some(p2)) => rules
                .bid_freq(p)
                .saturating_sub(rules.bid_freq(p2))
                .min(3),
            _ => 0,
        };
        let n_bids = pub_state.n_bids.min(15);
        let own_last_rank = pub_state.last_bid_rank_by_seat[seat as usize];

        Self {
            hand: a1.hand,
            standing: a1.standing,
            role: a1.role,
            wild: a1.wild,
            prev_rank: a1.prev_rank,
            gap: a1.gap,
            sup: a1.sup,
            lap: a1.lap,
            faces_mask,
            prev2_rank,
            gap2,
            n_bids,
            own_last_rank,
        }
    }

    /// Projects these A2 features down to their corresponding `A1Features`.
    #[inline]
    pub const fn to_a1(&self) -> A1Features {
        A1Features {
            hand: self.hand,
            standing: self.standing,
            role: self.role,
            wild: self.wild,
            prev_rank: self.prev_rank,
            gap: self.gap,
            sup: self.sup,
            lap: self.lap,
        }
    }
}

/// Convenience function extracting `A1Features` from `(rules, pub_state, seat, hand)`.
#[inline]
pub fn extract_a1(rules: &Rules, pub_state: &PubState, seat: u8, hand: HandId) -> A1Features {
    A1Features::extract(rules, pub_state, seat, hand)
}

/// Convenience function extracting `A2Features` from `(rules, pub_state, seat, hand)`.
#[inline]
pub fn extract_a2(rules: &Rules, pub_state: &PubState, seat: u8, hand: HandId) -> A2Features {
    A2Features::extract(rules, pub_state, seat, hand)
}
