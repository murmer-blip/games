use std::ops::{Deref, Index};

use ld_core::{Action, BidId, CallModel, PubState, Rules};
use serde::{Deserialize, Serialize};

/// Action set mode for Liar's Dice decision nodes.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum ActionMode {
    /// Abstracted action set for training:
    /// - Opening (standard 5d6): bids with `freq <= (2P + 2).min(max_freq)`.
    /// - Next (standard 5d6): `Call` plus bids with `b > standing` and
    ///   `freq <= (standing_freq + 2).max(2P + 2).min(max_freq)`.
    /// - OOT: `[Call, Pass]`.
    /// - Non-standard tiny rules (`dice < 5 || faces < 6`): identical to `FullLegal`.
    Abstract,
    /// Full legal action set without frequency caps.
    FullLegal,
}

/// Stack-allocated action list with zero heap allocations on the MCCFR hot path.
#[derive(Copy, Clone, Debug)]
pub struct ActionList {
    pub items: [Action; 256],
    pub len: usize,
}

impl ActionList {
    /// Creates an empty `ActionList`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            items: [Action::Pass; 256],
            len: 0,
        }
    }

    /// Appends an action to the list.
    #[inline]
    pub fn push(&mut self, action: Action) {
        debug_assert!(self.len < 256, "ActionList capacity (256) exceeded");
        self.items[self.len] = action;
        self.len += 1;
    }

    /// Returns the populated prefix as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[Action] {
        &self.items[..self.len]
    }

    /// Number of actions in the list.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the list contains no actions.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Iterator over the populated actions.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, Action> {
        self.as_slice().iter()
    }
}

impl Default for ActionList {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for ActionList {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for ActionList {}

impl Deref for ActionList {
    type Target = [Action];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl Index<usize> for ActionList {
    type Output = Action;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl<'a> IntoIterator for &'a ActionList {
    type Item = &'a Action;
    type IntoIter = std::slice::Iter<'a, Action>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[inline]
const fn is_tiny_rules(rules: &Rules) -> bool {
    rules.dice < 5 || rules.faces < 6
}

/// Returns the inclusive maximum bid index (`num_bids` limit, exclusive upper bound)
/// for bids with `freq <= freq_cap`.
#[inline]
const fn bid_end_for_freq_cap(rules: &Rules, freq_cap: u8) -> usize {
    if freq_cap < rules.open_min {
        0
    } else {
        let clamped = if freq_cap > rules.max_freq() {
            rules.max_freq()
        } else {
            freq_cap
        };
        ((clamped - rules.open_min) as usize + 1) * (rules.faces as usize)
    }
}

/// Builds the stack-allocated list of legal actions for `seat` at `pub_state` under `mode`.
///
/// Guarantees:
/// - Opening (`standing.is_none()`): bids in strictly increasing `BidId` order.
/// - OOT (`role >= 2`): `[Action::Call, Action::Pass]`.
/// - Next (`role == 1`): `Action::Call` at index 0, followed by legal raise bids in
///   strictly increasing `BidId` order. At the top bid `(max_freq, 1)`, returns `[Action::Call]`.
#[inline]
pub fn legal_actions(
    rules: &Rules,
    pub_state: &PubState,
    seat: u8,
    mode: ActionMode,
) -> ActionList {
    debug_assert!(seat < rules.p);
    let mut out = ActionList::new();
    let full = mode == ActionMode::FullLegal || is_tiny_rules(rules);

    match pub_state.standing {
        None => {
            debug_assert_eq!(seat, 0, "only seat 0 may open");
            let end = if full {
                rules.num_bids()
            } else {
                let cap = (2 * rules.p + 2).max(rules.open_min).min(rules.max_freq());
                bid_end_for_freq_cap(rules, cap)
            };
            for b in 0..end {
                out.push(Action::Bid(BidId(b as u8)));
            }
        }
        Some(standing) => {
            let role = pub_state.role_of(rules, seat);
            debug_assert!(role >= 1, "guesser (role 0) cannot act against own standing bid");

            if role >= 2 {
                debug_assert_eq!(
                    rules.call_model,
                    CallModel::OpenCw,
                    "OOT decision only exists under CallModel::OpenCw"
                );
                out.push(Action::Call);
                out.push(Action::Pass);
            } else {
                // Next (role == 1): always starts with Action::Call at index 0.
                out.push(Action::Call);
                let start = standing.0 as usize + 1;
                let end = if full {
                    rules.num_bids()
                } else {
                    let standing_freq = rules.bid_freq(standing);
                    let cap = (standing_freq.saturating_add(2))
                        .max(2 * rules.p + 2)
                        .min(rules.max_freq());
                    bid_end_for_freq_cap(rules, cap)
                };
                for b in start..end {
                    out.push(Action::Bid(BidId(b as u8)));
                }
            }
        }
    }

    out
}

/// Returns the maximum possible action list length across all reachable decision nodes
/// for `(rules, mode)`.
pub fn max_actions(rules: &Rules, mode: ActionMode) -> usize {
    let full = mode == ActionMode::FullLegal || is_tiny_rules(rules);
    let num_bids = rules.num_bids();
    let oot_width = if rules.call_model == CallModel::OpenCw && rules.p >= 3 {
        2
    } else {
        0
    };

    if full {
        // Opening has `num_bids` actions; Next at BidId(0) has `1 + (num_bids - 1) = num_bids`.
        return num_bids.max(oot_width);
    }

    let open_cap = (2 * rules.p + 2).max(rules.open_min).min(rules.max_freq());
    let mut best = bid_end_for_freq_cap(rules, open_cap).max(oot_width);

    for b in 0..num_bids {
        let standing = BidId(b as u8);
        let standing_freq = rules.bid_freq(standing);
        let cap = (standing_freq.saturating_add(2))
            .max(2 * rules.p + 2)
            .min(rules.max_freq());
        let end = bid_end_for_freq_cap(rules, cap);
        let start = b + 1;
        let width = 1 + end.saturating_sub(start);
        if width > best {
            best = width;
        }
    }

    best
}
