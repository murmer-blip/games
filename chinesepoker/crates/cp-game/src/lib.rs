//! Full 52-card Chinese Poker `game_cfr::Game` implementation, `BlueprintPolicy`, and config hashing.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};

use cp_abs::{
    infoset_key_a1, infoset_key_a2, legal_settings, ActionMode, FallbackPolicy,
    MAX_ABSTRACT_ACTIONS, MAX_FULL_PARETO_ACTIONS,
};
use cp_core::{
    deal_hands, score_pair, Card, Policy, ScoringConfig, Setting, Xoshiro256PlusPlus, HAND_SIZE,
};
use game_cfr::Game;
use game_store::InfoSetStore;
use serde::{Deserialize, Serialize};

/// Infoset abstraction tier.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum KeyMode {
    A1Hash,
    A2Hash,
}

impl KeyMode {
    #[inline]
    pub fn key_for(self, candidates: &[Setting]) -> u64 {
        match self {
            Self::A1Hash => infoset_key_a1(candidates),
            Self::A2Hash => infoset_key_a2(candidates),
        }
    }
}

/// Complete 52-card Chinese Poker game instance implementing `game_cfr::Game`.
#[derive(Clone, Debug)]
pub struct ChinesePokerGame {
    pub num_players: usize,
    pub scoring: ScoringConfig,
    pub key_mode: KeyMode,
    pub action_mode: ActionMode,
}

impl ChinesePokerGame {
    pub fn new(
        num_players: usize,
        scoring: ScoringConfig,
        key_mode: KeyMode,
        action_mode: ActionMode,
    ) -> Self {
        assert!(
            (2..=4).contains(&num_players),
            "Chinese Poker supports 2..=4 players, got {num_players}"
        );
        Self {
            num_players,
            scoring,
            key_mode,
            action_mode,
        }
    }

    /// Stable FNV-1a configuration hash used for atomic checkpoint validation.
    pub fn config_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, byte: u8| {
            *h ^= byte as u64;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        };
        for &b in b"CHINESEPOKER_V1" {
            mix(&mut h, b);
        }
        mix(&mut h, self.num_players as u8);
        mix(&mut h, u8::from(self.scoring.royalties));
        mix(&mut h, u8::from(self.scoring.naturals));
        mix(&mut h, match self.key_mode {
            KeyMode::A1Hash => 1,
            KeyMode::A2Hash => 2,
        });
        mix(&mut h, match self.action_mode {
            ActionMode::Abstract => 1,
            ActionMode::FullPareto => 2,
        });
        h
    }
}

/// State of a single Chinese Poker hand during ES-MCCFR traversal.
///
/// Candidates are precomputed once per dealt hand so `legal_actions` and `info_key` are O(1)
/// during traversal without re-running candidate generation.
#[derive(Clone, Debug)]
pub struct CpState {
    pub hands: [[Card; HAND_SIZE]; 4],
    pub candidates: [Vec<Setting>; 4],
    pub keys: [u64; 4],
    pub chosen: [Option<usize>; 4],
    pub next_player: usize,
}

impl Game for ChinesePokerGame {
    type State = CpState;
    type Action = usize;

    fn num_players(&self) -> usize {
        self.num_players
    }

    fn max_actions(&self) -> usize {
        match self.action_mode {
            ActionMode::Abstract => MAX_ABSTRACT_ACTIONS,
            ActionMode::FullPareto => MAX_FULL_PARETO_ACTIONS,
        }
    }

    fn sample_initial_state(&self, rng: &mut Xoshiro256PlusPlus) -> Self::State {
        let hands = deal_hands(self.num_players, rng);
        let mut candidates: [Vec<Setting>; 4] = Default::default();
        let mut keys = [0u64; 4];
        for seat in 0..self.num_players {
            legal_settings(
                &hands[seat],
                self.scoring,
                self.action_mode,
                &mut candidates[seat],
            );
            keys[seat] = self.key_mode.key_for(&candidates[seat]);
        }
        CpState {
            hands,
            candidates,
            keys,
            chosen: [None; 4],
            next_player: 0,
        }
    }

    fn is_terminal(&self, state: &Self::State) -> bool {
        state.next_player >= self.num_players
    }

    fn terminal_utility(&self, state: &Self::State, traverser: usize) -> f64 {
        let my_s = &state.candidates[traverser][state.chosen[traverser].unwrap()];
        let mut total = 0i32;
        for opp in 0..self.num_players {
            if opp == traverser {
                continue;
            }
            let opp_s = &state.candidates[opp][state.chosen[opp].unwrap()];
            total += score_pair(my_s, opp_s, self.scoring);
        }
        total as f64
    }

    fn current_player(&self, state: &Self::State) -> usize {
        state.next_player
    }

    fn info_key(&self, state: &Self::State, player: usize) -> u64 {
        state.keys[player]
    }

    fn legal_actions(&self, state: &Self::State, out: &mut Vec<Self::Action>) {
        let n = state.candidates[state.next_player].len();
        for a in 0..n {
            out.push(a);
        }
    }

    fn apply_action(&self, state: &Self::State, action: Self::Action) -> Self::State {
        let mut next = state.clone();
        next.chosen[next.next_player] = Some(action);
        next.next_player += 1;
        next
    }
}

/// Trained blueprint policy backed by any `game_store::InfoSetStore`, with `FallbackPolicy`
/// for unvisited infosets and atomic hit/fallback counters.
pub struct BlueprintPolicy<S: InfoSetStore> {
    store: S,
    key_mode: KeyMode,
    hits: AtomicU64,
    fallbacks: AtomicU64,
}

impl<S: InfoSetStore> BlueprintPolicy<S> {
    pub fn new(store: S, key_mode: KeyMode) -> Self {
        Self {
            store,
            key_mode,
            hits: AtomicU64::new(0),
            fallbacks: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn store(&self) -> &S {
        &self.store
    }

    #[inline]
    pub fn key_mode(&self) -> KeyMode {
        self.key_mode
    }

    pub fn reset_counters(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.fallbacks.store(0, Ordering::Relaxed);
    }

    pub fn counters(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.fallbacks.load(Ordering::Relaxed),
        )
    }

    pub fn fallback_rate(&self) -> f64 {
        let (h, f) = self.counters();
        let total = h + f;
        if total == 0 {
            0.0
        } else {
            (f as f64) / (total as f64)
        }
    }
}

impl<S: InfoSetStore> Policy for BlueprintPolicy<S> {
    fn action_probs(
        &self,
        hand: &[Card; HAND_SIZE],
        candidates: &[Setting],
        out_probs: &mut [f64],
    ) {
        debug_assert_eq!(candidates.len(), out_probs.len());
        if candidates.len() <= 1 {
            out_probs.fill(1.0);
            return;
        }
        let key = self.key_mode.key_for(candidates);
        if self.store.average_strategy(key, candidates.len(), out_probs) {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.fallbacks.fetch_add(1, Ordering::Relaxed);
            FallbackPolicy.action_probs(hand, candidates, out_probs);
        }
    }
}

/// Single-deviator LBR game: Seat 0 uses `dev_key_mode` + `dev_action_mode` (e.g., A2 + FullPareto),
/// while Seats `1..P` are frozen on `field_policy` using `field_action_mode`.
pub struct LbrDeviatorGame<'a> {
    pub num_players: usize,
    pub scoring: ScoringConfig,
    pub dev_key_mode: KeyMode,
    pub dev_action_mode: ActionMode,
    pub field_policy: &'a dyn Policy,
    pub field_action_mode: ActionMode,
}

#[derive(Clone, Debug)]
pub struct LbrState {
    pub dev_candidates: Vec<Setting>,
    pub dev_key: u64,
    pub dev_chosen: Option<usize>,
    pub opp_settings: [Setting; 3],
    pub num_opps: usize,
}

impl Game for LbrDeviatorGame<'_> {
    type State = LbrState;
    type Action = usize;

    fn num_players(&self) -> usize {
        1
    }

    fn max_actions(&self) -> usize {
        match self.dev_action_mode {
            ActionMode::Abstract => MAX_ABSTRACT_ACTIONS,
            ActionMode::FullPareto => MAX_FULL_PARETO_ACTIONS,
        }
    }

    fn sample_initial_state(&self, rng: &mut Xoshiro256PlusPlus) -> Self::State {
        let hands = deal_hands(self.num_players, rng);
        let mut dev_candidates = Vec::new();
        legal_settings(
            &hands[0],
            self.scoring,
            self.dev_action_mode,
            &mut dev_candidates,
        );
        let dev_key = self.dev_key_mode.key_for(&dev_candidates);

        let dummy = dev_candidates[0];
        let mut opp_settings = [dummy; 3];
        let mut opp_cands = Vec::new();
        let mut probs = Vec::new();

        for seat in 1..self.num_players {
            legal_settings(
                &hands[seat],
                self.scoring,
                self.field_action_mode,
                &mut opp_cands,
            );
            probs.resize(opp_cands.len(), 0.0);
            self.field_policy
                .action_probs(&hands[seat], &opp_cands, &mut probs);
            let chosen = rng.sample_categorical(&probs);
            opp_settings[seat - 1] = opp_cands[chosen];
        }

        LbrState {
            dev_candidates,
            dev_key,
            dev_chosen: None,
            opp_settings,
            num_opps: self.num_players - 1,
        }
    }

    fn is_terminal(&self, state: &Self::State) -> bool {
        state.dev_chosen.is_some()
    }

    fn terminal_utility(&self, state: &Self::State, _traverser: usize) -> f64 {
        let my_s = &state.dev_candidates[state.dev_chosen.unwrap()];
        let mut total = 0i32;
        for opp_s in state.opp_settings.iter().take(state.num_opps) {
            total += score_pair(my_s, opp_s, self.scoring);
        }
        total as f64
    }

    fn current_player(&self, _state: &Self::State) -> usize {
        0
    }

    fn info_key(&self, state: &Self::State, _player: usize) -> u64 {
        state.dev_key
    }

    fn legal_actions(&self, state: &Self::State, out: &mut Vec<Self::Action>) {
        for a in 0..state.dev_candidates.len() {
            out.push(a);
        }
    }

    fn apply_action(&self, state: &Self::State, action: Self::Action) -> Self::State {
        let mut next = state.clone();
        next.dev_chosen = Some(action);
        next
    }
}
