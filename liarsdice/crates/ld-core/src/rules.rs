use serde::{Deserialize, Serialize};

use crate::bid::{Action, BidId, CallModel, FaceRank, HandId, WildState};

/// Sentinel in `PubState::last_bid_rank_by_seat` indicating the seat has not bid yet.
pub const NO_LAST_RANK: u8 = 7;

/// Parametric rules of Liar's Dice (supports standard P=4..8 as well as tiny games T2/T3).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct Rules {
    pub p: u8,
    pub dice: u8,
    pub faces: u8,
    pub open_min: u8,
    pub call_model: CallModel,
}

impl Rules {
    /// Constructs and validates arbitrary `Rules`.
    pub fn new(p: u8, dice: u8, faces: u8, open_min: u8, call_model: CallModel) -> Self {
        let rules = Self {
            p,
            dice,
            faces,
            open_min,
            call_model,
        };
        rules.validate();
        rules
    }

    /// Validates all structural invariants of `Rules`.
    pub fn validate(&self) {
        assert!(
            (2..=8).contains(&self.p),
            "p must be in 2..=8, got {}",
            self.p
        );
        assert!(
            (1..=5).contains(&self.dice),
            "dice must be in 1..=5, got {}",
            self.dice
        );
        assert!(
            (2..=6).contains(&self.faces),
            "faces must be in 2..=6, got {}",
            self.faces
        );
        let max_freq = self.p as usize * self.dice as usize;
        assert!(
            self.open_min >= 1 && (self.open_min as usize) <= max_freq,
            "open_min must be in 1..={}, got {}",
            max_freq,
            self.open_min
        );
        let num_bids = (max_freq - self.open_min as usize + 1) * self.faces as usize;
        assert!(
            num_bids <= 254,
            "num_bids ({}) must be <= 254 so BidId::NONE (255) remains reserved",
            num_bids
        );
    }

    /// Standard Liar's Dice rules: `p in 4..=8`, `dice = 5`, `faces = 6`, `open_min = p + 1`.
    pub fn standard(p: u8, call_model: CallModel) -> Self {
        assert!(
            (4..=8).contains(&p),
            "standard Liar's Dice requires p in 4..=8, got {}",
            p
        );
        Self::new(p, 5, 6, p + 1, call_model)
    }

    /// Tiny verification game T2: `p = 2, dice = 2, faces = 3, open_min = 1, NextOnly` (12 bids).
    pub fn tiny_t2() -> Self {
        Self::new(2, 2, 3, 1, CallModel::NextOnly)
    }

    /// Tiny verification game T3: `p = 3, dice = 2, faces = 3, open_min = 4` (9 bids).
    pub fn tiny_t3(call_model: CallModel) -> Self {
        Self::new(3, 2, 3, 4, call_model)
    }

    /// Maximum legal frequency (`p * dice`).
    #[inline]
    pub const fn max_freq(&self) -> u8 {
        self.p * self.dice
    }

    /// Total number of dice across all players (`p * dice`).
    #[inline]
    pub const fn total_dice(&self) -> u8 {
        self.p * self.dice
    }

    /// Total number of dice held by opponents (`(p - 1) * dice`).
    #[inline]
    pub const fn others_dice(&self) -> u8 {
        (self.p - 1) * self.dice
    }

    /// Total number of distinct legal bids (`(p * dice - open_min + 1) * faces`).
    #[inline]
    pub const fn num_bids(&self) -> usize {
        ((self.p as usize * self.dice as usize) - self.open_min as usize + 1) * self.faces as usize
    }

    /// Canonical `FaceRank` representing face `1` (`faces - 1`).
    #[inline]
    pub const fn ones_rank(&self) -> FaceRank {
        FaceRank(self.faces - 1)
    }

    /// Returns `true` iff `rank` is the ones rank (`faces - 1`).
    #[inline]
    pub const fn is_ones_rank(&self, rank: FaceRank) -> bool {
        rank.0 == self.faces - 1
    }

    /// Returns `true` iff `bid` is a bid on face `1`.
    #[inline]
    pub const fn is_ones_bid(&self, bid: BidId) -> bool {
        self.is_ones_rank(self.bid_rank(bid))
    }

    /// Extracts the frequency `f` from a valid `BidId`.
    #[inline]
    pub const fn bid_freq(&self, bid: BidId) -> u8 {
        debug_assert!((bid.0 as usize) < self.num_bids());
        self.open_min + (bid.0 / self.faces)
    }

    /// Extracts the `FaceRank` from a valid `BidId`.
    #[inline]
    pub const fn bid_rank(&self, bid: BidId) -> FaceRank {
        debug_assert!((bid.0 as usize) < self.num_bids());
        FaceRank(bid.0 % self.faces)
    }

    /// Converts a canonical `FaceRank` (`0..faces`) into its die face label.
    ///
    /// Returns `1` for `faces - 1`, and `rank.0 + 2` otherwise.
    #[inline]
    pub const fn face_label(&self, rank: FaceRank) -> u8 {
        debug_assert!(rank.0 < self.faces);
        if rank.0 == self.faces - 1 {
            1
        } else {
            rank.0 + 2
        }
    }

    /// Converts a die face label (`1` or `2..=faces`) into its canonical `FaceRank`.
    #[inline]
    pub const fn face_rank_from_label(&self, face: u8) -> Option<FaceRank> {
        if face == 1 {
            Some(FaceRank(self.faces - 1))
        } else if face >= 2 && face <= self.faces {
            Some(FaceRank(face - 2))
        } else {
            None
        }
    }

    /// Constructs a `BidId` from `(freq, rank)` if both are within legal bounds.
    #[inline]
    pub const fn make_bid(&self, freq: u8, rank: FaceRank) -> Option<BidId> {
        if freq < self.open_min || freq > self.max_freq() || rank.0 >= self.faces {
            None
        } else {
            Some(BidId((freq - self.open_min) * self.faces + rank.0))
        }
    }

    /// Returns `true` iff `bid` is a legal opening bid.
    #[inline]
    pub const fn is_legal_open(&self, bid: BidId) -> bool {
        (bid.0 as usize) < self.num_bids()
    }

    /// Returns `true` iff `next` is a legal strict raise over `standing`.
    #[inline]
    pub const fn is_legal_raise(&self, standing: BidId, next: BidId) -> bool {
        (standing.0 as usize) < self.num_bids()
            && next.0 > standing.0
            && (next.0 as usize) < self.num_bids()
    }

    /// Returns the `WildState` after `bid` is placed from `current`.
    ///
    /// Any bid on `1` permanently transitions `Wild -> Pure`.
    #[inline]
    pub const fn next_wild_state(&self, current: WildState, bid: BidId) -> WildState {
        match current {
            WildState::Pure => WildState::Pure,
            WildState::Wild => {
                if self.is_ones_bid(bid) {
                    WildState::Pure
                } else {
                    WildState::Wild
                }
            }
        }
    }

    /// Formats a bid as `"<freq>x<face>"`, e.g. `"7x5"`.
    pub fn format_bid(&self, bid: BidId) -> String {
        if (bid.0 as usize) >= self.num_bids() {
            return "NONE".to_string();
        }
        format!(
            "{}x{}",
            self.bid_freq(bid),
            self.face_label(self.bid_rank(bid))
        )
    }
}

/// Public bidding state for a single round of Liar's Dice.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct PubState {
    pub standing: Option<BidId>,
    pub prev: Option<BidId>,
    pub prev2: Option<BidId>,
    pub wild: WildState,
    pub n_bids: u8,
    pub guesser: u8,
    /// Bitmask of seats who have bid each `FaceRank` (bit `seat` set in `face_bidders[rank]`).
    pub face_bidders: [u8; 6],
    /// Most recent `FaceRank.0` bid by each seat (`7` = seat has not bid yet).
    pub last_bid_rank_by_seat: [u8; 8],
}

impl PubState {
    /// Creates the initial public state at the start of a round (before seat 0 opens).
    #[inline]
    pub const fn new_round() -> Self {
        Self {
            standing: None,
            prev: None,
            prev2: None,
            wild: WildState::Wild,
            n_bids: 0,
            guesser: 0,
            face_bidders: [0; 6],
            last_bid_rank_by_seat: [NO_LAST_RANK; 8],
        }
    }

    /// Returns the new public state after `bidder` places legal `bid`.
    #[inline]
    pub fn apply_bid(&self, rules: &Rules, bidder: u8, bid: BidId) -> Self {
        assert!(
            bidder < rules.p,
            "bidder seat {} out of range for p={}",
            bidder,
            rules.p
        );
        match self.standing {
            None => assert!(
                rules.is_legal_open(bid),
                "illegal opening bid {:?}",
                bid
            ),
            Some(st) => assert!(
                rules.is_legal_raise(st, bid),
                "illegal raise {:?} over standing {:?}",
                bid,
                st
            ),
        }

        let mut next = *self;
        next.prev2 = self.prev;
        next.prev = self.standing;
        next.standing = Some(bid);
        next.wild = rules.next_wild_state(self.wild, bid);
        next.n_bids = self.n_bids.saturating_add(1);
        next.guesser = bidder;

        let rank = rules.bid_rank(bid).0;
        next.face_bidders[rank as usize] |= 1u8 << bidder;
        next.last_bid_rank_by_seat[bidder as usize] = rank;
        next
    }

    /// Returns `true` iff `seat` has already placed at least one bid this round.
    #[inline]
    pub const fn has_acted(&self, seat: u8) -> bool {
        debug_assert!(seat < 8);
        self.last_bid_rank_by_seat[seat as usize] != NO_LAST_RANK
    }

    /// Returns the exact number of distinct seats `!= exclude_seat` that have bid `rank`.
    #[inline]
    pub const fn support_count_other_than(&self, rank: FaceRank, exclude_seat: u8) -> u8 {
        debug_assert!(rank.0 < 6);
        debug_assert!(exclude_seat < 8);
        let mask = self.face_bidders[rank.0 as usize] & !(1u8 << exclude_seat);
        mask.count_ones() as u8
    }

    /// Returns a 6-bit mask of all `FaceRank`s that have been bid at least once this round.
    #[inline]
    pub const fn bid_faces_mask(&self) -> u8 {
        let mut mask = 0u8;
        let mut r = 0usize;
        while r < 6 {
            if self.face_bidders[r] != 0 {
                mask |= 1u8 << r;
            }
            r += 1;
        }
        mask
    }

    /// Clockwise role offset of `seat` relative to the current `guesser`.
    ///
    /// Returns `0` for seat 0 on opening (`standing.is_none()`), and otherwise
    /// `(seat + rules.p - self.guesser) % rules.p` (1 = Next, 2..P-1 = OOT).
    #[inline]
    pub const fn role_of(&self, rules: &Rules, seat: u8) -> u8 {
        debug_assert!(seat < rules.p);
        if self.standing.is_none() && seat == 0 {
            0
        } else {
            (seat + rules.p - self.guesser) % rules.p
        }
    }

    /// Seat that is next to bid (`0` if opening, otherwise `(self.guesser + 1) % rules.p`).
    #[inline]
    pub const fn next_seat(&self, rules: &Rules) -> u8 {
        if self.standing.is_none() {
            0
        } else {
            (self.guesser + 1) % rules.p
        }
    }
}

/// Thread-safe policy interface implemented by blueprints, fallbacks, human strategies, and BRs.
pub trait Policy: Sync {
    /// Writes a probability distribution over `actions` into `out_probs` (same length as `actions`).
    fn action_probs(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    );
}
