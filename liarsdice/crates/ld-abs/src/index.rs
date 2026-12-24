use ld_core::{BidId, CallModel, HandId, PubState, Rules, NO_LAST_RANK};

use crate::features::A1Features;

const INVALID_PUB_IDX: u32 = u32::MAX;

/// Compact 32-bit storage of the public portion of `A1Features` (20 bits used).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct PackedA1Pub(u32);

impl PackedA1Pub {
    #[inline]
    const fn pack(
        standing: u8,
        role: u8,
        wild: u8,
        prev_rank: u8,
        gap: u8,
        sup: u8,
        lap: u8,
    ) -> Self {
        let bits = (standing as u32)
            | (((role as u32) & 0x7) << 8)
            | (((wild as u32) & 0x1) << 11)
            | (((prev_rank as u32) & 0x7) << 12)
            | (((gap as u32) & 0x3) << 15)
            | (((sup as u32) & 0x3) << 17)
            | (((lap as u32) & 0x1) << 19);
        Self(bits)
    }

    #[inline]
    const fn unpack(self, hand: u8) -> A1Features {
        let b = self.0;
        A1Features {
            hand,
            standing: (b & 0xFF) as u8,
            role: ((b >> 8) & 0x7) as u8,
            wild: ((b >> 11) & 0x1) as u8,
            prev_rank: ((b >> 12) & 0x7) as u8,
            gap: ((b >> 15) & 0x3) as u8,
            sup: ((b >> 17) & 0x3) as u8,
            lap: ((b >> 19) & 0x1) as u8,
        }
    }
}

/// Dense bijective indexer for reachable A1 infosets.
///
/// Maps every valid reachable A1 public state `(standing, role, wild, prev_rank, gap, sup, lap)`
/// bijectively to `pub_idx in 0..num_pub_states`, and every infoset to
/// `slot = pub_idx * num_hand_classes + hand as usize`.
///
/// Lookup (`slot` / `decode_slot`) is O(1) via compact precomputed lookup tables.
#[derive(Clone, Debug)]
pub struct A1Indexer {
    rules: Rules,
    num_hand_classes: usize,
    num_bids: usize,
    num_roles: usize,
    num_pr: usize,
    /// Flat lookup from packed in-round raw tuple index -> `pub_idx` (or `INVALID_PUB_IDX`).
    /// Opening state (`standing == 0xFF`) is always `pub_idx == 0`.
    encode_lut: Vec<u32>,
    /// Inverse lookup from `pub_idx in 0..num_pub_states` -> packed A1 public features.
    decode_lut: Vec<PackedA1Pub>,
}

impl A1Indexer {
    /// Builds the dense bijective `A1Indexer` for `rules` and `num_hand_classes`.
    pub fn new(rules: &Rules, num_hand_classes: usize) -> Self {
        rules.validate();
        assert!(
            (1..=256).contains(&num_hand_classes),
            "num_hand_classes must be in 1..=256, got {}",
            num_hand_classes
        );

        let num_bids = rules.num_bids();
        let num_roles = match rules.call_model {
            CallModel::NextOnly => 1usize,
            CallModel::OpenCw => (rules.p - 1) as usize,
        };
        let num_pr = rules.faces as usize + 1; // 0..faces plus sentinel slot at index `faces`
        let raw_len = num_bids * num_roles * num_pr * 2 * 4 * 3 * 2;

        let mut encode_lut = vec![INVALID_PUB_IDX; raw_len];
        let mut decode_lut = Vec::new();

        // pub_idx = 0: unique opening state.
        decode_lut.push(PackedA1Pub::pack(
            BidId::NONE.0,
            0,
            1, // WildState::Wild
            NO_LAST_RANK,
            0,
            0,
            0,
        ));

        let ones_rank = rules.ones_rank().0;
        let max_sup = (rules.p - 1).min(2);

        for b in 0..num_bids {
            let bid = BidId(b as u8);
            let f = rules.bid_freq(bid);
            let r = rules.bid_rank(bid).0;
            let fo = f - rules.open_min;

            for role_idx in 0..num_roles {
                let role = (role_idx + 1) as u8;

                // 1) First bid of round: prev_rank == NO_LAST_RANK (7).
                //    Unique valid (wild, gap, sup=0, lap=0).
                {
                    let wild = u8::from(r != ones_rank);
                    let gap = fo.min(3);
                    let sup = 0u8;
                    let lap = 0u8;
                    let pr_idx = rules.faces as usize;
                    let raw = Self::raw_index(
                        num_roles, num_pr, b, role_idx, pr_idx, wild, gap, sup, lap,
                    );
                    let pub_idx = decode_lut.len() as u32;
                    encode_lut[raw] = pub_idx;
                    decode_lut.push(PackedA1Pub::pack(
                        bid.0,
                        role,
                        wild,
                        NO_LAST_RANK,
                        gap,
                        sup,
                        lap,
                    ));
                }

                // 2) Subsequent bids: prev_rank in 0..rules.faces.
                for pr in 0..rules.faces {
                    for gap in 0..=3u8 {
                        // Strict ordering prev < standing & f_prev >= open_min.
                        if gap == 0 {
                            if pr >= r {
                                continue;
                            }
                        } else if fo < gap {
                            continue;
                        }

                        let max_prev_fo = fo - gap;
                        let max_prev_id =
                            (max_prev_fo as usize) * (rules.faces as usize) + (pr as usize);

                        for wild in 0..=1u8 {
                            // Any bid on ones (standing or prev) forces Pure (wild == 0).
                            if (r == ones_rank || pr == ones_rank) && wild == 1 {
                                continue;
                            }
                            // If neither standing nor prev is ones, Pure requires an earlier
                            // ones bid strictly below prev, which requires f_prev > open_min.
                            let need_ones = usize::from(wild == 0 && r != ones_rank && pr != ones_rank);
                            if need_ones == 1 && max_prev_fo == 0 {
                                continue;
                            }

                            for sup in 0..=max_sup {
                                // prev was placed by (guesser - 1) mod P != guesser, so if
                                // prev had the same rank as standing, sup must be >= 1.
                                if pr == r && sup == 0 {
                                    continue;
                                }
                                let need_sup = if pr == r {
                                    (sup - 1) as usize
                                } else {
                                    sup as usize
                                };
                                // Count available bids of rank r strictly below max_prev_id.
                                let avail_r = (max_prev_fo as usize) + usize::from(r < pr);
                                if need_sup > avail_r {
                                    continue;
                                }
                                // Disjoint earlier bids needed strictly below prev.
                                if need_ones + need_sup > max_prev_id {
                                    continue;
                                }

                                for lap in 0..=1u8 {
                                    if lap == 0 {
                                        // Clockwise play starting at seat 0: if `role` has not
                                        // acted yet, guesser <= P - 1 - role (and guesser >= 1
                                        // since prev exists).
                                        let max_guesser = (rules.p - 1 - role) as usize;
                                        if max_guesser == 0 {
                                            continue;
                                        }
                                        if (sup as usize) > max_guesser {
                                            continue;
                                        }
                                        // At most `max_guesser - 1` bids occurred before prev.
                                        if need_ones + need_sup > max_guesser - 1 {
                                            continue;
                                        }
                                    } else {
                                        // Actor with `role` last bid at least `P - role` turns
                                        // before standing, i.e., at least `P - role - 1` bids
                                        // strictly before prev.
                                        let min_bids_before_prev = (rules.p - role - 1) as usize;
                                        if max_prev_id < min_bids_before_prev {
                                            continue;
                                        }
                                    }

                                    let raw = Self::raw_index(
                                        num_roles,
                                        num_pr,
                                        b,
                                        role_idx,
                                        pr as usize,
                                        wild,
                                        gap,
                                        sup,
                                        lap,
                                    );
                                    let pub_idx = decode_lut.len() as u32;
                                    encode_lut[raw] = pub_idx;
                                    decode_lut.push(PackedA1Pub::pack(
                                        bid.0, role, wild, pr, gap, sup, lap,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        Self {
            rules: *rules,
            num_hand_classes,
            num_bids,
            num_roles,
            num_pr,
            encode_lut,
            decode_lut,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    const fn raw_index(
        num_roles: usize,
        num_pr: usize,
        standing: usize,
        role_idx: usize,
        pr_idx: usize,
        wild: u8,
        gap: u8,
        sup: u8,
        lap: u8,
    ) -> usize {
        let mut idx = standing;
        idx = idx * num_roles + role_idx;
        idx = idx * num_pr + pr_idx;
        idx = idx * 2 + (wild as usize);
        idx = idx * 4 + (gap as usize);
        idx = idx * 3 + (sup as usize);
        idx * 2 + (lap as usize)
    }

    /// Rules this indexer was built for.
    #[inline]
    pub const fn rules(&self) -> Rules {
        self.rules
    }

    /// Number of hand classes per public state.
    #[inline]
    pub const fn num_hand_classes(&self) -> usize {
        self.num_hand_classes
    }

    /// Total number of valid reachable A1 public states.
    #[inline]
    pub fn num_pub_states(&self) -> usize {
        self.decode_lut.len()
    }

    /// Total number of dense A1 slots (`num_pub_states() * num_hand_classes`).
    #[inline]
    pub fn num_slots(&self) -> usize {
        self.decode_lut.len() * self.num_hand_classes
    }

    /// Maps `features` to its dense `pub_idx in 0..num_pub_states()`, or `None` if invalid/unreachable.
    #[inline]
    pub fn pub_index(&self, features: &A1Features) -> Option<usize> {
        if features.standing == BidId::NONE.0 {
            if features.role == 0
                && features.wild == 1
                && features.prev_rank == NO_LAST_RANK
                && features.gap == 0
                && features.sup == 0
                && features.lap == 0
            {
                return Some(0);
            }
            return None;
        }

        let b = features.standing as usize;
        if b >= self.num_bids {
            return None;
        }
        if features.role == 0 || (features.role as usize) > self.num_roles {
            return None;
        }
        let role_idx = (features.role - 1) as usize;

        let pr_idx = if features.prev_rank == NO_LAST_RANK {
            self.rules.faces as usize
        } else if features.prev_rank < self.rules.faces {
            features.prev_rank as usize
        } else {
            return None;
        };

        if features.wild > 1 || features.gap > 3 || features.sup > 2 || features.lap > 1 {
            return None;
        }

        let raw = Self::raw_index(
            self.num_roles,
            self.num_pr,
            b,
            role_idx,
            pr_idx,
            features.wild,
            features.gap,
            features.sup,
            features.lap,
        );
        let pub_idx = self.encode_lut[raw];
        if pub_idx == INVALID_PUB_IDX {
            None
        } else {
            Some(pub_idx as usize)
        }
    }

    /// Maps valid reachable `features` to its dense slot in `0..num_slots()` in O(1).
    ///
    /// Panics if `features` represents an unreachable A1 public state or `hand >= num_hand_classes`.
    #[inline]
    pub fn slot(&self, features: &A1Features) -> usize {
        assert!(
            (features.hand as usize) < self.num_hand_classes,
            "hand id {} out of range (num_hand_classes={})",
            features.hand,
            self.num_hand_classes
        );
        let pub_idx = self.pub_index(features).unwrap_or_else(|| {
            panic!(
                "unreachable/invalid A1Features {:?} for rules {:?}",
                features, self.rules
            )
        });
        pub_idx * self.num_hand_classes + features.hand as usize
    }

    /// Extracts A1 features from `(rules, pub_state, seat, hand)` and returns the dense slot in O(1).
    #[inline]
    pub fn slot_from_state(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        hand: HandId,
    ) -> usize {
        debug_assert_eq!(*rules, self.rules);
        let features = A1Features::extract(rules, pub_state, seat, hand);
        self.slot(&features)
    }

    /// Decodes a dense `slot in 0..num_slots()` back to its exact `A1Features` in O(1).
    #[inline]
    pub fn decode_slot(&self, slot: usize) -> A1Features {
        let total = self.num_slots();
        assert!(
            slot < total,
            "slot {} out of range (num_slots={})",
            slot,
            total
        );
        let pub_idx = slot / self.num_hand_classes;
        let hand = (slot % self.num_hand_classes) as u8;
        self.decode_lut[pub_idx].unpack(hand)
    }
}
