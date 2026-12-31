//! Trained blueprint policy backed by any `game_store::InfoSetStore`, with `FallbackPolicy`
//! delegation for unvisited infosets and action-set remapping.

use std::sync::Arc;

use ld_abs::{
    encode_key, legal_actions as abs_legal_actions, A1Indexer, AbstractionLevel, ActionMode,
    FallbackPolicy,
};
use ld_core::{Action, HandId, HandTable, Policy, ProbTable, PubState, Rules};
use game_store::{DenseTable, HashTable, InfoSetStore};

use crate::traverse::{encode_full_history_key, KeyMode, LiarsDiceGame};

/// Ergonomic handle to an `InfoSetStore` (`Arc<S>`, `&S`, `Box<S>`, `DenseTable`, or `HashTable`)
/// that avoids `Borrow<S>` type-inference ambiguity.
pub trait StoreRef: Sync {
    type Store: InfoSetStore;

    /// Returns a shared reference to the backing `InfoSetStore`.
    fn as_store(&self) -> &Self::Store;
}

impl<S: InfoSetStore> StoreRef for &S {
    type Store = S;

    #[inline]
    fn as_store(&self) -> &S {
        self
    }
}

impl<S: InfoSetStore + Send> StoreRef for Arc<S> {
    type Store = S;

    #[inline]
    fn as_store(&self) -> &S {
        self
    }
}

impl<S: InfoSetStore> StoreRef for Box<S> {
    type Store = S;

    #[inline]
    fn as_store(&self) -> &S {
        self
    }
}

impl StoreRef for DenseTable {
    type Store = DenseTable;

    #[inline]
    fn as_store(&self) -> &DenseTable {
        self
    }
}

impl StoreRef for HashTable {
    type Store = HashTable;

    #[inline]
    fn as_store(&self) -> &HashTable {
        self
    }
}

/// Thread-safe blueprint policy reading average strategies from an `InfoSetStore`.
///
/// Works seamlessly with `Arc<S>`, `&S`, `Box<S>`, `DenseTable`, or `HashTable` without
/// explicit type annotations.
#[derive(Clone)]
pub struct BlueprintPolicy<B: StoreRef> {
    store: B,
    rules: Rules,
    hands: HandTable,
    key_mode: KeyMode,
    train_action_mode: ActionMode,
    a1_indexer: Option<A1Indexer>,
    fallback: FallbackPolicy,
}

impl<B: StoreRef> BlueprintPolicy<B> {
    /// Builds a `BlueprintPolicy` from a trained `store` and its training configuration.
    pub fn new(
        store: B,
        rules: Rules,
        key_mode: KeyMode,
        train_action_mode: ActionMode,
    ) -> Self {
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
        let fallback = FallbackPolicy::new(ProbTable::for_rules(&rules), hands.clone());

        Self {
            store,
            rules,
            hands,
            key_mode,
            train_action_mode,
            a1_indexer,
            fallback,
        }
    }

    /// Builds a `BlueprintPolicy` reusing `HandTable` and `A1Indexer` from an existing `LiarsDiceGame`.
    pub fn from_game(store: B, game: &LiarsDiceGame) -> Self {
        let rules = game.rules();
        let hands = game.hands().clone();
        let fallback = FallbackPolicy::new(ProbTable::for_rules(&rules), hands.clone());
        Self {
            store,
            rules,
            hands,
            key_mode: game.key_mode(),
            train_action_mode: game.action_mode(),
            a1_indexer: game.a1_indexer().cloned(),
            fallback,
        }
    }

    /// Shared reference to the underlying `InfoSetStore`.
    #[inline]
    pub fn store(&self) -> &B::Store {
        self.store.as_store()
    }

    /// Game rules this policy was trained for.
    #[inline]
    pub const fn rules(&self) -> Rules {
        self.rules
    }

    /// Multiset hand table for `rules`.
    #[inline]
    pub fn hands(&self) -> &HandTable {
        &self.hands
    }

    /// Infoset key mode used by the backing store.
    #[inline]
    pub const fn key_mode(&self) -> KeyMode {
        self.key_mode
    }

    /// Action mode used during training of the backing store.
    #[inline]
    pub const fn train_action_mode(&self) -> ActionMode {
        self.train_action_mode
    }

    /// Dense A1 indexer (present iff `key_mode == KeyMode::A1Dense`).
    #[inline]
    pub fn a1_indexer(&self) -> Option<&A1Indexer> {
        self.a1_indexer.as_ref()
    }

    /// Fallback policy used for unvisited rows.
    #[inline]
    pub fn fallback(&self) -> &FallbackPolicy {
        &self.fallback
    }

    /// Writes a probability distribution over `actions` into `out_probs` and reports whether
    /// the query was served from the trained store (or a forced 1-action node).
    ///
    /// Returns:
    /// - `true` if `actions.len() == 1` or a trained row was found and mapped onto `actions`.
    /// - `false` if the row was unvisited (or disjoint from `actions`) and `FallbackPolicy` was used.
    ///
    /// When `self.key_mode == KeyMode::FullHistoryHash`, `bid_mask` must be `Some(mask)`.
    pub fn action_probs_with_hit(
        &self,
        pub_state: &PubState,
        bid_mask: Option<u16>,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) -> bool {
        assert_eq!(
            actions.len(),
            out_probs.len(),
            "actions len ({}) != out_probs len ({})",
            actions.len(),
            out_probs.len()
        );
        assert!(!actions.is_empty(), "actions must not be empty");

        if actions.len() == 1 {
            out_probs[0] = 1.0;
            return true;
        }

        let train_actions =
            abs_legal_actions(&self.rules, pub_state, seat, self.train_action_mode);
        let n_train = train_actions.len();
        if n_train == 1 {
            if let Some(idx) = actions.iter().position(|&a| a == train_actions[0]) {
                out_probs.fill(0.0);
                out_probs[idx] = 1.0;
                return true;
            }
            self.fallback
                .action_probs(&self.rules, pub_state, seat, hand, actions, out_probs);
            return false;
        }

        let key = match self.key_mode {
            KeyMode::A1Dense => self
                .a1_indexer
                .as_ref()
                .expect("A1Indexer must be initialized for KeyMode::A1Dense")
                .slot_from_state(&self.rules, pub_state, seat, hand)
                as u64,
            KeyMode::A2Hash => encode_key(
                &self.rules,
                pub_state,
                seat,
                hand,
                AbstractionLevel::A2,
            ),
            KeyMode::FullHistoryHash => {
                let mask = bid_mask.expect(
                    "BlueprintPolicy with KeyMode::FullHistoryHash requires bid_mask = Some(...)",
                );
                let role = pub_state.role_of(&self.rules, seat);
                encode_full_history_key(mask, role, hand)
            }
        };

        let mut buf = [0.0f64; 256];
        let found = self
            .store
            .as_store()
            .average_strategy(key, n_train, &mut buf[..n_train]);

        if found {
            if actions == train_actions.as_slice() {
                out_probs.copy_from_slice(&buf[..n_train]);
                return true;
            }

            out_probs.fill(0.0);
            let mut sum = 0.0;
            for (i, &ta) in train_actions.iter().enumerate() {
                let p = buf[i];
                if p > 0.0 {
                    if let Some(j) = actions.iter().position(|&a| a == ta) {
                        out_probs[j] += p;
                        sum += p;
                    }
                }
            }

            if sum > 0.0 && sum.is_finite() {
                let inv = 1.0 / sum;
                if inv.is_finite() {
                    for p in out_probs.iter_mut() {
                        *p *= inv;
                    }
                } else {
                    for p in out_probs.iter_mut() {
                        *p /= sum;
                    }
                }
                return true;
            }
        }

        self.fallback
            .action_probs(&self.rules, pub_state, seat, hand, actions, out_probs);
        false
    }
}

impl<B: StoreRef> Policy for BlueprintPolicy<B> {
    #[inline]
    fn action_probs(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) {
        debug_assert_eq!(*rules, self.rules);
        let _ = self.action_probs_with_hit(pub_state, None, seat, hand, actions, out_probs);
    }
}
