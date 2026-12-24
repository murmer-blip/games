//! Canonical round state machine for Liar's Dice (`OpenCw` and `NextOnly`).

use ld_core::{resolve_call, Action, BidId, CallModel, HandId, HandTable, PubState, Rules};

/// Explicit phase of a single Liar's Dice round.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Phase {
    /// Before seat 0 places the opening bid.
    Opening,
    /// Waiting for `Next` (`(guesser + 1) % p`) to either `Call` or commit to a raise.
    NextDecision,
    /// `OpenCw` out-of-turn polling after `Next` privately committed to `pending_raise`.
    ///
    /// Players with clockwise offset `next_oot_role in 2..p` are polled in order with
    /// `{Call, Pass}` without observing `pending_raise`.
    OotPolling {
        next_oot_role: u8,
        pending_raise: BidId,
    },
    /// Round has ended via a call.
    Terminal {
        loser: u8,
        caller: u8,
        guesser: u8,
        was_oot_call: bool,
    },
}

/// Complete single-round state (private hands + public bidding state + phase + exact bid mask).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LiarsDiceState {
    /// Private hand for each seat `0..rules.p` (`rules.p..8` unused).
    pub deal: [HandId; 8],
    /// Publicly visible bidding state (unmodified during `OotPolling`).
    pub pub_state: PubState,
    /// Current round phase.
    pub phase: Phase,
    /// Exact bitmask of committed bids when `rules.num_bids() <= 16` (for `FullHistoryHash`).
    pub bid_mask: u16,
}

impl LiarsDiceState {
    /// Initializes a new round at `Phase::Opening` for `deal`.
    #[inline]
    pub const fn new_round(deal: [HandId; 8]) -> Self {
        Self {
            deal,
            pub_state: PubState::new_round(),
            phase: Phase::Opening,
            bid_mask: 0,
        }
    }

    /// Returns `true` iff this state is in `Phase::Terminal`.
    #[inline]
    pub const fn is_terminal(&self) -> bool {
        matches!(self.phase, Phase::Terminal { .. })
    }

    /// Acting seat (`0..rules.p`) at a non-terminal state.
    ///
    /// - `Opening`: seat `0`
    /// - `NextDecision`: `pub_state.next_seat(rules)`
    /// - `OotPolling { next_oot_role, .. }`: `(pub_state.guesser + next_oot_role) % rules.p`
    #[inline]
    pub const fn current_seat(&self, rules: &Rules) -> u8 {
        match self.phase {
            Phase::Opening => 0,
            Phase::NextDecision => self.pub_state.next_seat(rules),
            Phase::OotPolling { next_oot_role, .. } => {
                (self.pub_state.guesser + next_oot_role) % rules.p
            }
            Phase::Terminal { .. } => panic!("current_seat called on terminal LiarsDiceState"),
        }
    }

    /// Acting clockwise role at a non-terminal state (`0` Opening, `1` Next, `2..p-1` OOT).
    #[inline]
    pub const fn current_role(&self, rules: &Rules) -> u8 {
        match self.phase {
            Phase::Opening => 0,
            Phase::NextDecision => 1,
            Phase::OotPolling { next_oot_role, .. } => {
                debug_assert!(next_oot_role >= 2 && next_oot_role < rules.p);
                next_oot_role
            }
            Phase::Terminal { .. } => panic!("current_role called on terminal LiarsDiceState"),
        }
    }

    /// Applies a legal `action` and returns the successor `LiarsDiceState`.
    #[inline]
    pub fn apply_action(&self, rules: &Rules, hands: &HandTable, action: Action) -> Self {
        step_state(self, rules, hands, action)
    }
}

/// Pure canonical transition function for a single round of Liar's Dice.
///
/// Reused directly by `LiarsDiceGame` (MCCFR traversal), self-play evaluators, and LBR
/// so all components share one exact rule implementation.
#[inline]
pub fn step_state(
    state: &LiarsDiceState,
    rules: &Rules,
    hands: &HandTable,
    action: Action,
) -> LiarsDiceState {
    match state.phase {
        Phase::Opening => match action {
            Action::Bid(bid) => {
                let next_pub = state.pub_state.apply_bid(rules, 0, bid);
                let mut next_mask = state.bid_mask;
                if bid.0 < 16 {
                    next_mask |= 1u16 << bid.0;
                }
                LiarsDiceState {
                    deal: state.deal,
                    pub_state: next_pub,
                    phase: Phase::NextDecision,
                    bid_mask: next_mask,
                }
            }
            other => panic!("illegal opening action {other:?}; expected Action::Bid"),
        },

        Phase::NextDecision => {
            let standing = state
                .pub_state
                .standing
                .expect("NextDecision requires a standing bid");
            let guesser = state.pub_state.guesser;
            let next_seat = state.pub_state.next_seat(rules);

            match action {
                Action::Call => {
                    let loser = resolve_call(
                        rules,
                        hands,
                        &state.deal,
                        standing,
                        state.pub_state.wild,
                        guesser,
                        next_seat,
                    );
                    LiarsDiceState {
                        deal: state.deal,
                        pub_state: state.pub_state,
                        phase: Phase::Terminal {
                            loser,
                            caller: next_seat,
                            guesser,
                            was_oot_call: false,
                        },
                        bid_mask: state.bid_mask,
                    }
                }
                Action::Bid(raise_bid) => {
                    assert!(
                        rules.is_legal_raise(standing, raise_bid),
                        "illegal raise {raise_bid:?} over standing {standing:?}"
                    );
                    if rules.call_model == CallModel::NextOnly || rules.p <= 2 {
                        let next_pub = state.pub_state.apply_bid(rules, next_seat, raise_bid);
                        let mut next_mask = state.bid_mask;
                        if raise_bid.0 < 16 {
                            next_mask |= 1u16 << raise_bid.0;
                        }
                        LiarsDiceState {
                            deal: state.deal,
                            pub_state: next_pub,
                            phase: Phase::NextDecision,
                            bid_mask: next_mask,
                        }
                    } else {
                        // OpenCw with P >= 3: do NOT update pub_state or bid_mask until all
                        // OOT roles 2..P-1 pass.
                        LiarsDiceState {
                            deal: state.deal,
                            pub_state: state.pub_state,
                            phase: Phase::OotPolling {
                                next_oot_role: 2,
                                pending_raise: raise_bid,
                            },
                            bid_mask: state.bid_mask,
                        }
                    }
                }
                Action::Pass => panic!("Action::Pass is illegal in Phase::NextDecision"),
            }
        }

        Phase::OotPolling {
            next_oot_role,
            pending_raise,
        } => {
            debug_assert_eq!(rules.call_model, CallModel::OpenCw);
            debug_assert!(next_oot_role >= 2 && next_oot_role < rules.p);
            let standing = state
                .pub_state
                .standing
                .expect("OotPolling requires a standing bid");
            let guesser = state.pub_state.guesser;
            let oot_seat = (guesser + next_oot_role) % rules.p;

            match action {
                Action::Call => {
                    let loser = resolve_call(
                        rules,
                        hands,
                        &state.deal,
                        standing,
                        state.pub_state.wild,
                        guesser,
                        oot_seat,
                    );
                    LiarsDiceState {
                        deal: state.deal,
                        pub_state: state.pub_state,
                        phase: Phase::Terminal {
                            loser,
                            caller: oot_seat,
                            guesser,
                            was_oot_call: true,
                        },
                        bid_mask: state.bid_mask,
                    }
                }
                Action::Pass => {
                    if next_oot_role + 1 < rules.p {
                        LiarsDiceState {
                            deal: state.deal,
                            pub_state: state.pub_state,
                            phase: Phase::OotPolling {
                                next_oot_role: next_oot_role + 1,
                                pending_raise,
                            },
                            bid_mask: state.bid_mask,
                        }
                    } else {
                        let next_seat = state.pub_state.next_seat(rules);
                        let next_pub = state.pub_state.apply_bid(rules, next_seat, pending_raise);
                        let mut next_mask = state.bid_mask;
                        if pending_raise.0 < 16 {
                            next_mask |= 1u16 << pending_raise.0;
                        }
                        LiarsDiceState {
                            deal: state.deal,
                            pub_state: next_pub,
                            phase: Phase::NextDecision,
                            bid_mask: next_mask,
                        }
                    }
                }
                Action::Bid(b) => panic!("Action::Bid({b:?}) is illegal in Phase::OotPolling"),
            }
        }

        Phase::Terminal { .. } => panic!("cannot apply action {action:?} to terminal state"),
    }
}
