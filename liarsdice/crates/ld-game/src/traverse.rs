//! Full Liar's Dice `game_cfr::Game` implementation, infoset key modes, and table sizing helpers.

use ld_abs::{encode_key, legal_actions as abs_legal_actions, max_actions as abs_max_actions, A1Indexer, AbstractionLevel, ActionMode};
use game_cfr::Game;
use ld_core::{Action, BidId, CallModel, HandId, HandTable, Rules, Xoshiro256PlusPlus};
use game_store::DenseTable;

use crate::state::{LiarsDiceState, Phase};

/// Infoset keying strategy used during MCCFR traversal and blueprint lookup.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum KeyMode {
    /// Dense bijective A1 slot index (`0..A1Indexer::num_slots()`) backed by `DenseTable`.
    A1Dense,
    /// Bit-packed 64-bit A2 abstraction key backed by `HashTable`.
    A2Hash,
    /// Exact full-history key `(bid_mask: u16, role: u8, hand: u8)` for tiny games (`num_bids <= 16`).
    FullHistoryHash,
}

/// Optional discounted seat-continuation payoff for loser-opens repeated-game experiments.
///
/// Terminal utility for `traverser` when `loser` loses the round becomes:
/// `-(if loser == traverser { 1.0 } else { 0.0 }) - discount * seat_values[(traverser + p - loser) % p]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ContinuationPayoff {
    pub discount: f64,
    pub seat_values: [f64; 8],
}

impl ContinuationPayoff {
    /// Constructs a `ContinuationPayoff` from `discount` and per-relative-seat values.
    #[inline]
    pub const fn new(discount: f64, seat_values: [f64; 8]) -> Self {
        Self {
            discount,
            seat_values,
        }
    }

    /// Constructs a `ContinuationPayoff` from a slice of length `<= 8` (remaining entries zeroed).
    pub fn from_slice(discount: f64, values: &[f64]) -> Self {
        assert!(
            values.len() <= 8,
            "seat_values slice length ({}) exceeds 8",
            values.len()
        );
        let mut seat_values = [0.0; 8];
        seat_values[..values.len()].copy_from_slice(values);
        Self {
            discount,
            seat_values,
        }
    }
}

/// Packs `(bid_mask, role, hand)` into a collision-free `u64` key with bit 63 guaranteed `0`
/// (never equal to `game_store::EMPTY_KEY`).
#[inline]
pub const fn encode_full_history_key(bid_mask: u16, role: u8, hand: HandId) -> u64 {
    debug_assert!(role < 8);
    (hand.0 as u64) | (((role as u64) & 0x7) << 8) | ((bid_mask as u64) << 16)
}

/// Computes the deterministic 64-bit configuration hash used for checkpoint validation.
pub fn compute_config_hash(
    rules: &Rules,
    key_mode: KeyMode,
    action_mode: ActionMode,
    continuation: Option<&ContinuationPayoff>,
) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;

    #[inline]
    fn mix_byte(h: &mut u64, b: u8) {
        *h ^= b as u64;
        *h = h.wrapping_mul(FNV_PRIME);
    }

    #[inline]
    fn mix_u64(h: &mut u64, v: u64) {
        for byte in v.to_le_bytes() {
            mix_byte(h, byte);
        }
    }

    #[inline]
    fn canonical_f64_bits(v: f64) -> u64 {
        if v == 0.0 {
            0.0f64.to_bits()
        } else {
            v.to_bits()
        }
    }

    let mut h = FNV_OFFSET;
    for &b in b"ld-game-cfg-v1" {
        mix_byte(&mut h, b);
    }

    mix_byte(&mut h, rules.p);
    mix_byte(&mut h, rules.dice);
    mix_byte(&mut h, rules.faces);
    mix_byte(&mut h, rules.open_min);
    mix_byte(
        &mut h,
        match rules.call_model {
            CallModel::OpenCw => 0,
            CallModel::NextOnly => 1,
        },
    );
    mix_byte(
        &mut h,
        match key_mode {
            KeyMode::A1Dense => 0,
            KeyMode::A2Hash => 1,
            KeyMode::FullHistoryHash => 2,
        },
    );
    mix_byte(
        &mut h,
        match action_mode {
            ActionMode::Abstract => 0,
            ActionMode::FullLegal => 1,
        },
    );

    match continuation {
        None => mix_byte(&mut h, 0),
        Some(cont) => {
            mix_byte(&mut h, 1);
            mix_u64(&mut h, canonical_f64_bits(cont.discount));
            for &val in &cont.seat_values[..rules.p as usize] {
                mix_u64(&mut h, canonical_f64_bits(val));
            }
        }
    }

    // SplitMix64 finalizer for strong avalanche across all 64 bits.
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Complete Liar's Dice game instance implementing `game_cfr::Game`.
#[derive(Clone, Debug)]
pub struct LiarsDiceGame {
    rules: Rules,
    hands: HandTable,
    key_mode: KeyMode,
    action_mode: ActionMode,
    a1_indexer: Option<A1Indexer>,
    continuation: Option<ContinuationPayoff>,
    max_actions_cached: usize,
}

impl LiarsDiceGame {
    /// Creates a new `LiarsDiceGame` for `(rules, key_mode, action_mode)`.
    ///
    /// Panics if `rules` is invalid or if `key_mode == KeyMode::FullHistoryHash` and
    /// `rules.num_bids() > 16`.
    pub fn new(rules: Rules, key_mode: KeyMode, action_mode: ActionMode) -> Self {
        rules.validate();
        if key_mode == KeyMode::FullHistoryHash {
            assert!(
                rules.num_bids() <= 16,
                "KeyMode::FullHistoryHash requires rules.num_bids() <= 16, got {}",
                rules.num_bids()
            );
        }

        let hands = HandTable::new(rules.dice, rules.faces);
        let a1_indexer = if key_mode == KeyMode::A1Dense {
            Some(A1Indexer::new(&rules, hands.num_classes()))
        } else {
            None
        };
        let max_actions_cached = abs_max_actions(&rules, action_mode);

        Self {
            rules,
            hands,
            key_mode,
            action_mode,
            a1_indexer,
            continuation: None,
            max_actions_cached,
        }
    }

    /// Attaches a discounted seat-continuation payoff (loser-opens-next-round experiment).
    pub fn with_continuation(mut self, cont: ContinuationPayoff) -> Self {
        assert!(
            cont.discount.is_finite(),
            "continuation discount must be finite, got {}",
            cont.discount
        );
        for (s, &v) in cont.seat_values[..self.rules.p as usize].iter().enumerate() {
            assert!(
                v.is_finite(),
                "continuation seat_values[{s}] must be finite, got {v}"
            );
        }
        self.continuation = Some(cont);
        self
    }

    /// Game rules.
    #[inline]
    pub const fn rules(&self) -> Rules {
        self.rules
    }

    /// Precomputed multiset hand table.
    #[inline]
    pub fn hands(&self) -> &HandTable {
        &self.hands
    }

    /// Active infoset key mode.
    #[inline]
    pub const fn key_mode(&self) -> KeyMode {
        self.key_mode
    }

    /// Active legal-action mode.
    #[inline]
    pub const fn action_mode(&self) -> ActionMode {
        self.action_mode
    }

    /// Dense A1 indexer (present iff `key_mode == KeyMode::A1Dense`).
    #[inline]
    pub fn a1_indexer(&self) -> Option<&A1Indexer> {
        self.a1_indexer.as_ref()
    }

    /// Optional seat-continuation payoff.
    #[inline]
    pub const fn continuation(&self) -> Option<ContinuationPayoff> {
        self.continuation
    }

    /// Deterministic 64-bit hash of `(rules, key_mode, action_mode, continuation)`
    /// for `ld-store` checkpoint verification.
    #[inline]
    pub fn config_hash(&self) -> u64 {
        compute_config_hash(
            &self.rules,
            self.key_mode,
            self.action_mode,
            self.continuation.as_ref(),
        )
    }

    /// Encodes the infoset key for `player` at non-terminal `state`.
    ///
    /// Strictly independent of `Phase::OotPolling::pending_raise`: reads only `state.pub_state`,
    /// `state.bid_mask` (for `FullHistoryHash`), `player`, and `state.deal[player]`.
    #[inline]
    pub fn encode_info_key(&self, state: &LiarsDiceState, player: usize) -> u64 {
        debug_assert!(!state.is_terminal());
        debug_assert!(player < self.rules.p as usize);
        let seat = player as u8;
        let hand = state.deal[player];

        match self.key_mode {
            KeyMode::A1Dense => self
                .a1_indexer
                .as_ref()
                .expect("A1Indexer must be initialized for KeyMode::A1Dense")
                .slot_from_state(&self.rules, &state.pub_state, seat, hand)
                as u64,
            KeyMode::A2Hash => encode_key(
                &self.rules,
                &state.pub_state,
                seat,
                hand,
                AbstractionLevel::A2,
            ),
            KeyMode::FullHistoryHash => {
                let role = state.pub_state.role_of(&self.rules, seat);
                encode_full_history_key(state.bid_mask, role, hand)
            }
        }
    }
}

impl Game for LiarsDiceGame {
    type State = LiarsDiceState;
    type Action = Action;

    #[inline]
    fn num_players(&self) -> usize {
        self.rules.p as usize
    }

    #[inline]
    fn max_actions(&self) -> usize {
        self.max_actions_cached
    }

    #[inline]
    fn sample_initial_state(&self, rng: &mut Xoshiro256PlusPlus) -> Self::State {
        let deal = self.hands.deal_all(self.rules.p as usize, rng);
        LiarsDiceState::new_round(deal)
    }

    #[inline]
    fn is_terminal(&self, state: &Self::State) -> bool {
        state.is_terminal()
    }

    #[inline]
    fn terminal_utility(&self, state: &Self::State, traverser: usize) -> f64 {
        match state.phase {
            Phase::Terminal { loser, .. } => {
                let base = if loser as usize == traverser {
                    -1.0
                } else {
                    0.0
                };
                match self.continuation {
                    None => base,
                    Some(cont) => {
                        let p = self.rules.p as usize;
                        let rel = (traverser + p - loser as usize) % p;
                        base - cont.discount * cont.seat_values[rel]
                    }
                }
            }
            other => panic!("terminal_utility called on non-terminal phase {other:?}"),
        }
    }

    #[inline]
    fn current_player(&self, state: &Self::State) -> usize {
        state.current_seat(&self.rules) as usize
    }

    #[inline]
    fn info_key(&self, state: &Self::State, player: usize) -> u64 {
        self.encode_info_key(state, player)
    }

    #[inline]
    fn legal_actions(&self, state: &Self::State, out: &mut Vec<Self::Action>) {
        out.clear();
        let seat = state.current_seat(&self.rules);
        let list = abs_legal_actions(&self.rules, &state.pub_state, seat, self.action_mode);
        out.extend_from_slice(list.as_slice());
    }

    #[inline]
    fn apply_action(&self, state: &Self::State, action: Self::Action) -> Self::State {
        state.apply_action(&self.rules, &self.hands, action)
    }
}

/// Allocates a `DenseTable` sized to the exact dense A1 slot space of `rules`.
pub fn create_a1_dense_table(
    rules: &Rules,
    max_rows: usize,
    capacity_floats: usize,
) -> DenseTable {
    rules.validate();
    let hands = HandTable::new(rules.dice, rules.faces);
    let indexer = A1Indexer::new(rules, hands.num_classes());
    DenseTable::new(indexer.num_slots(), max_rows, capacity_floats)
}

/// Computes exact worst-case `(max_rows, capacity_floats)` for A1 `DenseTable` training under
/// `action_mode`, including small headroom for concurrent first-touch CAS races.
pub fn recommended_a1_capacity_for_mode(rules: &Rules, action_mode: ActionMode) -> (usize, usize) {
    rules.validate();
    let hands = HandTable::new(rules.dice, rules.faces);
    let num_hands = hands.num_classes();
    let indexer = A1Indexer::new(rules, num_hands);
    let num_bids = rules.num_bids();
    let full = action_mode == ActionMode::FullLegal || rules.dice < 5 || rules.faces < 6;
    let max_act = abs_max_actions(rules, action_mode);

    let open_width = if full {
        num_bids
    } else {
        let cap = (2 * rules.p + 2).max(rules.open_min).min(rules.max_freq());
        ((cap - rules.open_min) as usize + 1) * (rules.faces as usize)
    };

    let mut allocatable_pub_states: usize = 0;
    let mut total_pub_floats: usize = 0;

    for pub_idx in 0..indexer.num_pub_states() {
        let feat = indexer.decode_slot(pub_idx * num_hands);
        let n_act = if feat.standing == BidId::NONE.0 {
            open_width
        } else if feat.role >= 2 {
            // Top bid has no legal raises, so OOT polling never occurs at the top bid.
            if (feat.standing as usize) + 1 >= num_bids {
                0
            } else {
                2
            }
        } else {
            let start = feat.standing as usize + 1;
            let end = if full {
                num_bids
            } else {
                let standing_freq = rules.bid_freq(BidId(feat.standing));
                let cap = (standing_freq.saturating_add(2))
                    .max(2 * rules.p + 2)
                    .min(rules.max_freq());
                ((cap - rules.open_min) as usize + 1) * (rules.faces as usize)
            };
            let w = 1 + end.saturating_sub(start);
            // Forced single-action nodes ([Call] at top bid) never allocate in ES-MCCFR.
            if w <= 1 {
                0
            } else {
                w
            }
        };

        if n_act > 0 {
            allocatable_pub_states += 1;
            total_pub_floats += 2 * n_act;
        }
    }

    // Small headroom for benign first-touch CAS race orphan rows across <= 21 solver threads.
    let race_headroom_rows = 4096usize.min(indexer.num_slots().max(64));
    let max_rows = allocatable_pub_states
        .saturating_mul(num_hands)
        .saturating_add(race_headroom_rows);
    let capacity_floats = total_pub_floats
        .saturating_mul(num_hands)
        .saturating_add(race_headroom_rows.saturating_mul(2 * max_act));

    (max_rows, capacity_floats)
}

/// Computes recommended `(max_rows, capacity_floats)` for A1 `DenseTable` training under
/// `ActionMode::Abstract` (which automatically equals `FullLegal` on tiny games).
pub fn recommended_a1_capacity(rules: &Rules) -> (usize, usize) {
    recommended_a1_capacity_for_mode(rules, ActionMode::Abstract)
}
