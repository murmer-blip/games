//! Core Blackjack rules, hand evaluation, shoe composition tracking, and basic strategy tables.

#![forbid(unsafe_code)]

use std::fmt;

pub use game_cards::{Card, Shoe, DECK_SIZE};
use serde::{Deserialize, Serialize};

/// Number of distinct Blackjack card values (`1 = Ace`, `2..=9`, `10 = T/J/Q/K`).
pub const NUM_VALUES: usize = 10;

/// Standard casino chart column order for dealer upcards (`2..=9, T, A`).
pub const UPCARD_DISPLAY_ORDER: [u8; 10] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1];

/// Standard pair row display order (`2,2` through `T,T`, then `A,A`).
pub const PAIR_DISPLAY_ORDER: [u8; 10] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1];

/// Maps a standard playing card to its Blackjack pip value (`1 = Ace`, `2..=9`, `10 = T/J/Q/K`).
#[inline]
pub const fn card_blackjack_value(card: Card) -> u8 {
    let r = card.rank();
    if r == 12 {
        1
    } else if r >= 8 {
        10
    } else {
        r + 2
    }
}

/// Maps a Blackjack card value (`1..=10`) to array index (`0..10`).
#[inline]
pub const fn val_to_idx(val: u8) -> usize {
    debug_assert!(val >= 1 && val <= 10);
    (val - 1) as usize
}

/// Maps an array index (`0..10`) to Blackjack card value (`1..=10`).
#[inline]
pub const fn idx_to_val(idx: usize) -> u8 {
    debug_assert!(idx < NUM_VALUES);
    (idx + 1) as u8
}

/// Human-readable label for a Blackjack card value (`1..=10`).
#[inline]
pub const fn val_label(val: u8) -> &'static str {
    match val {
        1 => "A",
        2 => "2",
        3 => "3",
        4 => "4",
        5 => "5",
        6 => "6",
        7 => "7",
        8 => "8",
        9 => "9",
        10 => "T",
        _ => "?",
    }
}

/// Configurable Blackjack ruleset.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rules {
    /// Number of 52-card decks in the shoe (`0` denotes infinite-deck stationary model).
    pub num_decks: u8,
    /// If `true`, dealer hits soft 17 (H17). If `false`, dealer stands on all 17s (S17).
    pub dealer_hits_soft_17: bool,
    /// Natural Blackjack payout multiple (`1.5` for 3:2, `1.2` for 6:5).
    pub blackjack_payout: f64,
    /// Whether doubling down is permitted after splitting a pair (DAS).
    pub double_after_split: bool,
    /// Maximum total hands allowed via splitting (typically `4`, i.e., up to 3 splits).
    pub max_split_hands: u8,
    /// Whether split Aces may be resplit if another Ace is dealt.
    pub resplit_aces: bool,
    /// Whether split Aces may receive more than one card (and/or be doubled).
    pub hit_split_aces: bool,
    /// American hole-card peek: dealer checks for natural Blackjack on Ace/10 upcard before player acts.
    pub dealer_peek: bool,
    /// Whether late surrender is allowed on initial two-card hands after dealer peek.
    pub late_surrender: bool,
}

impl Rules {
    /// Standard default Blackjack ruleset:
    /// 6-deck shoe, S17, 3:2 Blackjack, double any two cards, DAS, split up to 4 hands,
    /// no resplit Aces (1 card on split Aces), dealer peeks for Blackjack, no surrender.
    pub const fn standard_6d() -> Self {
        Self {
            num_decks: 6,
            dealer_hits_soft_17: false,
            blackjack_payout: 1.5,
            double_after_split: true,
            max_split_hands: 4,
            resplit_aces: false,
            hit_split_aces: false,
            dealer_peek: true,
            late_surrender: false,
        }
    }

    pub const fn with_decks(mut self, num_decks: u8) -> Self {
        self.num_decks = num_decks;
        self
    }

    pub const fn with_h17(mut self) -> Self {
        self.dealer_hits_soft_17 = true;
        self
    }

    pub const fn with_late_surrender(mut self) -> Self {
        self.late_surrender = true;
        self
    }

    pub const fn with_no_das(mut self) -> Self {
        self.double_after_split = false;
        self
    }

    pub const fn with_6to5(mut self) -> Self {
        self.blackjack_payout = 1.2;
        self
    }

    pub const fn with_resplit_aces(mut self) -> Self {
        self.resplit_aces = true;
        self
    }

    pub const fn with_enhc(mut self) -> Self {
        self.dealer_peek = false;
        self
    }

    /// Concise single-line rules summary.
    pub fn short_label(&self) -> String {
        let decks = if self.num_decks == 0 {
            "InfD".to_string()
        } else {
            format!("{}D", self.num_decks)
        };
        let s17 = if self.dealer_hits_soft_17 {
            "H17"
        } else {
            "S17"
        };
        let das = if self.double_after_split {
            "DAS"
        } else {
            "NDAS"
        };
        let rsa = if self.resplit_aces { "RSA" } else { "NRSA" };
        let ls = if self.late_surrender { "LS" } else { "NS" };
        let peek = if self.dealer_peek { "" } else { " ENHC" };
        let bj = if (self.blackjack_payout - 1.5).abs() < 1e-9 {
            "3:2"
        } else if (self.blackjack_payout - 1.2).abs() < 1e-9 {
            "6:5"
        } else {
            "CustomBJ"
        };
        format!(
            "{decks} {s17} {bj} {das} Split{} {rsa} {ls}{peek}",
            self.max_split_hands
        )
    }
}

impl Default for Rules {
    fn default() -> Self {
        Self::standard_6d()
    }
}

/// Exact card-value counts remaining in a finite shoe (`counts[val - 1]`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct ShoeCounts {
    pub counts: [u16; NUM_VALUES],
    pub total: u32,
}

impl ShoeCounts {
    /// Initializes exact counts for a fresh `num_decks`-deck shoe (`num_decks >= 1`).
    pub fn from_decks(num_decks: u8) -> Self {
        assert!(num_decks >= 1, "ShoeCounts requires num_decks >= 1");
        let d = num_decks as u16;
        let mut counts = [4 * d; NUM_VALUES];
        counts[val_to_idx(10)] = 16 * d;
        Self {
            counts,
            total: 52 * (num_decks as u32),
        }
    }

    #[inline]
    pub fn count(&self, val: u8) -> u16 {
        self.counts[val_to_idx(val)]
    }

    #[inline]
    pub fn remove(&mut self, val: u8) {
        let idx = val_to_idx(val);
        debug_assert!(self.counts[idx] > 0 && self.total > 0);
        self.counts[idx] -= 1;
        self.total -= 1;
    }

    #[inline]
    pub fn add(&mut self, val: u8) {
        let idx = val_to_idx(val);
        self.counts[idx] += 1;
        self.total += 1;
    }

    #[inline]
    pub fn prob(&self, val: u8) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            (self.counts[val_to_idx(val)] as f64) / (self.total as f64)
        }
    }
}

/// Player decision in Blackjack.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum Action {
    Stand,
    Hit,
    Double,
    Split,
    Surrender,
}

impl Action {
    #[inline]
    pub const fn short_char(self) -> char {
        match self {
            Action::Stand => 'S',
            Action::Hit => 'H',
            Action::Double => 'D',
            Action::Split => 'P',
            Action::Surrender => 'R',
        }
    }
}

impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.short_char())
    }
}

/// Compact Blackjack hand state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Hand {
    /// Sum of card pip values with all Aces counted as 1.
    pub hard_sum: u8,
    /// Whether the hand contains at least one Ace.
    pub has_ace: bool,
    /// Number of cards currently in the hand.
    pub num_cards: u8,
    /// First card value (`1..=10`).
    pub first_card: u8,
    /// Second card value (`1..=10`, or `0` if only 1 card so far).
    pub second_card: u8,
    /// True if this hand originated from splitting a pair.
    pub is_split_hand: bool,
    /// True if this hand originated from splitting Aces.
    pub is_split_ace: bool,
}

impl Hand {
    #[inline]
    pub const fn new_single(c1: u8, is_split_hand: bool, is_split_ace: bool) -> Self {
        Self {
            hard_sum: c1,
            has_ace: c1 == 1,
            num_cards: 1,
            first_card: c1,
            second_card: 0,
            is_split_hand,
            is_split_ace,
        }
    }

    #[inline]
    pub const fn new_two(c1: u8, c2: u8, is_split_hand: bool) -> Self {
        Self {
            hard_sum: c1 + c2,
            has_ace: c1 == 1 || c2 == 1,
            num_cards: 2,
            first_card: c1,
            second_card: c2,
            is_split_hand,
            is_split_ace: false,
        }
    }

    #[inline]
    pub fn add_card(&mut self, val: u8) {
        if self.num_cards == 1 {
            self.second_card = val;
        }
        self.hard_sum += val;
        if val == 1 {
            self.has_ace = true;
        }
        self.num_cards += 1;
    }

    /// Best Blackjack total (counts one Ace as 11 if doing so does not bust).
    #[inline]
    pub const fn total(&self) -> u8 {
        if self.has_ace && self.hard_sum <= 11 {
            self.hard_sum + 10
        } else {
            self.hard_sum
        }
    }

    /// True if one Ace is currently counted as 11.
    #[inline]
    pub const fn is_soft(&self) -> bool {
        self.has_ace && self.hard_sum <= 11
    }

    #[inline]
    pub const fn is_bust(&self) -> bool {
        self.hard_sum > 21
    }

    /// True for a natural 2-card 21 on an unsplit hand (eligible for 3:2 payout).
    #[inline]
    pub const fn is_natural_blackjack(&self) -> bool {
        self.num_cards == 2 && !self.is_split_hand && self.total() == 21
    }

    /// True if the hand is an initial 2-card pair of equal Blackjack values.
    #[inline]
    pub const fn is_pair(&self) -> bool {
        self.num_cards == 2 && self.first_card == self.second_card
    }
}

/// Optimal decision and exact action EVs for a single strategy table cell.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CellDecision {
    pub best: Action,
    /// Optimal action restricted to `{Stand, Hit}` (used on 3+ card hands or when Double/Surrender/Split is disallowed).
    pub fallback: Action,
    pub ev_stand: f64,
    pub ev_hit: f64,
    pub ev_double: Option<f64>,
    pub ev_split: Option<f64>,
    pub ev_surrender: Option<f64>,
}

impl CellDecision {
    #[inline]
    pub fn best_ev(&self) -> f64 {
        match self.best {
            Action::Stand => self.ev_stand,
            Action::Hit => self.ev_hit,
            Action::Double => self.ev_double.unwrap_or(self.ev_hit.max(self.ev_stand)),
            Action::Split => self.ev_split.unwrap_or(self.ev_hit.max(self.ev_stand)),
            Action::Surrender => self.ev_surrender.unwrap_or(-0.5),
        }
    }

    #[inline]
    pub fn ev_for_action(&self, action: Action) -> f64 {
        match action {
            Action::Stand => self.ev_stand,
            Action::Hit => self.ev_hit,
            Action::Double => self.ev_double.unwrap_or(f64::NEG_INFINITY),
            Action::Split => self.ev_split.unwrap_or(f64::NEG_INFINITY),
            Action::Surrender => self.ev_surrender.unwrap_or(f64::NEG_INFINITY),
        }
    }

    /// Returns the highest-EV legal action from this cell given current legality flags.
    #[inline]
    pub fn best_legal_action(
        &self,
        can_double: bool,
        can_split: bool,
        can_surrender: bool,
    ) -> Action {
        let mut best_act = if self.ev_stand >= self.ev_hit {
            Action::Stand
        } else {
            Action::Hit
        };
        let mut best_ev = self.ev_stand.max(self.ev_hit);

        if can_double {
            if let Some(d) = self.ev_double {
                if d > best_ev {
                    best_act = Action::Double;
                    best_ev = d;
                }
            }
        }
        if can_split {
            if let Some(p) = self.ev_split {
                if p > best_ev {
                    best_act = Action::Split;
                    best_ev = p;
                }
            }
        }
        if can_surrender {
            if let Some(r) = self.ev_surrender {
                if r > best_ev {
                    best_act = Action::Surrender;
                }
            }
        }
        best_act
    }

    /// Standard concise Blackjack chart code (`S`, `H`, `Dh`, `Ds`, `P`, `Rh`, `Rs`, `Rp`).
    pub fn code(&self) -> &'static str {
        match self.best {
            Action::Stand => "S",
            Action::Hit => "H",
            Action::Double => match self.fallback {
                Action::Stand => "Ds",
                _ => "Dh",
            },
            Action::Split => "P",
            Action::Surrender => match self.fallback {
                Action::Stand => "Rs",
                Action::Split => "Rp",
                _ => "Rh",
            },
        }
    }
}

/// Complete Total-Dependent (TD) Basic Strategy table for a ruleset.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StrategyTable {
    pub rules: Rules,
    /// Hard totals `4..=20` (`hard[total - 4][val_to_idx(upcard)]`).
    pub hard: [[CellDecision; NUM_VALUES]; 17],
    /// Soft totals `12..=20` (`soft[total - 12][val_to_idx(upcard)]`).
    pub soft: [[CellDecision; NUM_VALUES]; 9],
    /// Pairs `A,A`..`T,T` (`pair[val_to_idx(rank)][val_to_idx(upcard)]`).
    pub pair: [[CellDecision; NUM_VALUES]; NUM_VALUES],
    /// Exact overall expected return per 1.0 unit initial bet (e.g., `-0.00427` = `-0.427%`).
    pub overall_ev: f64,
    /// Exact expected return per 1.0 unit Insurance bet when dealer shows Ace.
    pub insurance_ev: f64,
}

impl StrategyTable {
    /// Looks up the optimal legal action for `hand` against `dealer_upcard`.
    pub fn choose_action(
        &self,
        hand: &Hand,
        dealer_upcard: u8,
        can_double: bool,
        can_split: bool,
        can_surrender: bool,
    ) -> Action {
        let u = val_to_idx(dealer_upcard);
        let total = hand.total();
        if total >= 21 {
            return Action::Stand;
        }

        // Consult the dedicated pair cell for all 2-card pairs (respecting non-Split
        // pair decisions such as 1D 7,7 vs T = Stand as well as Split/Double/Surrender).
        if hand.is_pair() {
            let cell = self.pair[val_to_idx(hand.first_card)][u];
            return cell.best_legal_action(can_double, can_split, can_surrender);
        }

        // Otherwise consult soft or hard total table.
        let cell = if hand.is_soft() {
            let idx = (total.clamp(12, 20) - 12) as usize;
            self.soft[idx][u]
        } else {
            let idx = (total.clamp(4, 20) - 4) as usize;
            self.hard[idx][u]
        };

        cell.best_legal_action(can_double, false, can_surrender)
    }

    /// Formats Hard, Soft, and Pair charts as clean aligned Markdown tables.
    pub fn format_markdown_charts(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Rules: {} | Exact EV: {:+.4}% | Insurance EV: {:+.3}%\n\n",
            self.rules.short_label(),
            self.overall_ev * 100.0,
            self.insurance_ev * 100.0
        ));

        let header = "| Hand | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | T | A |\n|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|\n";

        out.push_str("#### Hard Totals\n");
        out.push_str(header);
        for total in (5u8..=20).rev() {
            out.push_str(&format!("| **{}** |", total));
            for &u in &UPCARD_DISPLAY_ORDER {
                let code = self.hard[(total - 4) as usize][val_to_idx(u)].code();
                out.push_str(&format!(" {} |", code));
            }
            out.push('\n');
        }

        out.push_str("\n#### Soft Totals\n");
        out.push_str(header);
        for total in (13u8..=20).rev() {
            let other = total - 11;
            out.push_str(&format!("| **A,{} ({})** |", other, total));
            for &u in &UPCARD_DISPLAY_ORDER {
                let code = self.soft[(total - 12) as usize][val_to_idx(u)].code();
                out.push_str(&format!(" {} |", code));
            }
            out.push('\n');
        }

        out.push_str("\n#### Pairs\n");
        out.push_str(header);
        for &r in PAIR_DISPLAY_ORDER.iter().rev() {
            let lbl = val_label(r);
            out.push_str(&format!("| **{},{}** |", lbl, lbl));
            for &u in &UPCARD_DISPLAY_ORDER {
                let code = self.pair[val_to_idx(r)][val_to_idx(u)].code();
                out.push_str(&format!(" {} |", code));
            }
            out.push('\n');
        }

        out
    }
}

/// Generic Blackjack policy trait used by simulators and distillation benchmarks.
pub trait BjPolicy: Sync {
    fn name(&self) -> &str;

    fn choose_action(
        &self,
        hand: &Hand,
        dealer_upcard: u8,
        can_double: bool,
        can_split: bool,
        can_surrender: bool,
    ) -> Action;
}

impl BjPolicy for StrategyTable {
    fn name(&self) -> &str {
        "ExactBasicStrategy"
    }

    fn choose_action(
        &self,
        hand: &Hand,
        dealer_upcard: u8,
        can_double: bool,
        can_split: bool,
        can_surrender: bool,
    ) -> Action {
        StrategyTable::choose_action(
            self,
            hand,
            dealer_upcard,
            can_double,
            can_split,
            can_surrender,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_scoring_hard_soft_and_natural() {
        let bj = Hand::new_two(1, 10, false);
        assert_eq!(bj.total(), 21);
        assert!(bj.is_soft());
        assert!(bj.is_natural_blackjack());

        // Split Ace + 10 is 21, NOT natural blackjack.
        let split_21 = Hand::new_two(1, 10, true);
        assert_eq!(split_21.total(), 21);
        assert!(!split_21.is_natural_blackjack());

        // Soft 18 -> hit 10 -> Hard 18 -> hit 5 -> Bust 23.
        let mut h = Hand::new_two(1, 7, false);
        assert_eq!(h.total(), 18);
        assert!(h.is_soft());
        h.add_card(10);
        assert_eq!(h.total(), 18);
        assert!(!h.is_soft());
        assert!(!h.is_bust());
        h.add_card(5);
        assert_eq!(h.total(), 23);
        assert!(h.is_bust());

        // Multiple Aces: A + A = soft 12, + A = soft 13, + 9 = hard 12.
        let mut aa = Hand::new_two(1, 1, false);
        assert!(aa.is_pair());
        assert_eq!(aa.total(), 12);
        assert!(aa.is_soft());
        aa.add_card(1);
        assert_eq!(aa.total(), 13);
        assert!(aa.is_soft());
        aa.add_card(9);
        assert_eq!(aa.total(), 12);
        assert!(!aa.is_soft());
    }

    #[test]
    fn card_blackjack_value_mapping() {
        assert_eq!(card_blackjack_value(Card::new(0, 0)), 2);
        assert_eq!(card_blackjack_value(Card::new(7, 1)), 9);
        assert_eq!(card_blackjack_value(Card::new(8, 2)), 10);
        assert_eq!(card_blackjack_value(Card::new(11, 3)), 10);
        assert_eq!(card_blackjack_value(Card::new(12, 0)), 1);
    }

    #[test]
    fn shoe_counts_add_remove_invariants() {
        let mut sc = ShoeCounts::from_decks(6);
        assert_eq!(sc.total, 312);
        assert_eq!(sc.count(1), 24);
        assert_eq!(sc.count(10), 96);
        sc.remove(10);
        assert_eq!(sc.total, 311);
        assert_eq!(sc.count(10), 95);
        sc.add(10);
        assert_eq!(sc.total, 312);
        assert_eq!(sc.count(10), 96);
    }
}
