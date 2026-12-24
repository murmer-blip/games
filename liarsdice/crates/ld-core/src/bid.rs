use serde::{Deserialize, Serialize};

/// Calling model for Liar's Dice.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum CallModel {
    /// Open calling with clockwise priority (Next commits first, then OOT roles 2..P-1 clockwise).
    OpenCw,
    /// Only the player immediately following the guesser (Next) may call.
    NextOnly,
}

/// Wild state for ones in a round.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum WildState {
    /// Ones count as wild for any non-one face bid.
    Wild,
    /// Ones have been bid (wilds permanently broken for the rest of the round).
    Pure,
}

/// Canonical face rank in `0..faces`.
///
/// For standard 6-sided dice (`faces = 6`): `0 -> 2, 1 -> 3, 2 -> 4, 3 -> 5, 4 -> 6, 5 -> 1`.
/// For 3-sided dice (`faces = 3`): `0 -> 2, 1 -> 3, 2 -> 1`.
/// In general, `faces - 1` is always face `1` (the highest rank).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct FaceRank(pub u8);

/// Canonical bid identifier: `BidId = (freq - open_min) * faces + rank`.
///
/// Legal raises satisfy `next.0 > standing.0 && (next.0 as usize) < rules.num_bids()`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct BidId(pub u8);

impl BidId {
    /// Sentinel value representing the absence of a bid (e.g., opening state).
    pub const NONE: BidId = BidId(u8::MAX);

    /// Returns `true` if this `BidId` is the `NONE` sentinel.
    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == u8::MAX
    }

    /// Returns `true` if this `BidId` is not the `NONE` sentinel.
    #[inline]
    pub const fn is_some(self) -> bool {
        self.0 != u8::MAX
    }

    /// Converts an `Option<BidId>` to a raw `BidId` (mapping `None` to `BidId::NONE`).
    #[inline]
    pub const fn from_option(opt: Option<BidId>) -> BidId {
        match opt {
            Some(b) => b,
            None => BidId::NONE,
        }
    }

    /// Converts this `BidId` to `Option<BidId>` (mapping `BidId::NONE` to `None`).
    #[inline]
    pub const fn into_option(self) -> Option<BidId> {
        if self.0 == u8::MAX {
            None
        } else {
            Some(self)
        }
    }
}

/// Canonical identifier of a multiset hand class (0..251 for standard 5d6).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct HandId(pub u8);

/// Legal action at a decision node.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum Action {
    Call,
    Pass,
    Bid(BidId),
}
