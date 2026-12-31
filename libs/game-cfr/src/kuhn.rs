//! 3-card Kuhn poker reference game, exact value/best-response evaluator, and ES-MCCFR tests.

use game_rng::Xoshiro256PlusPlus;
use game_store::InfoSetStore;

use crate::game::Game;

/// Exact Nash equilibrium expected value for Player 0 in 3-card Kuhn poker (`-1/18`).
pub const KUHN_GAME_VALUE_P0: f64 = -1.0 / 18.0;

/// Total number of information sets in 3-card Kuhn poker (6 for P0, 6 for P1).
pub const KUHN_NUM_INFOSETS: usize = 12;

/// Card in 3-card Kuhn poker.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum KuhnCard {
    Jack = 0,
    Queen = 1,
    King = 2,
}

impl KuhnCard {
    pub const ALL: [Self; 3] = [Self::Jack, Self::Queen, Self::King];

    #[inline]
    pub const fn from_index(idx: u8) -> Self {
        match idx {
            0 => Self::Jack,
            1 => Self::Queen,
            _ => Self::King,
        }
    }
}

/// Binary action at every Kuhn poker decision node.
///
/// - `Pass`: Check (when facing no bet) or Fold (when facing a bet).
/// - `Bet`: Bet (when facing no bet) or Call (when facing a bet).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KuhnAction {
    Pass = 0,
    Bet = 1,
}

/// Betting history in 3-card Kuhn poker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KuhnHistory {
    /// `""` — P0 acts (`Check`, `Bet`).
    Root,
    /// `"c"` — P1 acts (`Check`, `Bet`).
    Check,
    /// `"b"` — P1 acts (`Fold`, `Call`).
    Bet,
    /// `"cb"` — P0 acts (`Fold`, `Call`).
    CheckBet,
    /// `"cc"` — showdown for pot 2 (`±1`).
    CheckCheck,
    /// `"bf"` — P1 folds, P0 wins `+1`.
    BetFold,
    /// `"bc"` — showdown for pot 4 (`±2`).
    BetCall,
    /// `"cbf"` — P0 folds, P1 wins `+1`.
    CheckBetFold,
    /// `"cbc"` — showdown for pot 4 (`±2`).
    CheckBetCall,
}

impl KuhnHistory {
    #[inline]
    pub const fn decision_id(self) -> u64 {
        match self {
            Self::Root => 0,
            Self::Check => 1,
            Self::Bet => 2,
            Self::CheckBet => 3,
            _ => unreachable!(),
        }
    }
}

/// Complete game state for 3-card Kuhn poker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KuhnState {
    pub cards: [KuhnCard; 2],
    pub history: KuhnHistory,
}

/// 3-card Kuhn poker (J/Q/K, ante 1, bet 1, 2 players).
#[derive(Debug, Clone, Copy, Default)]
pub struct KuhnPoker;

impl KuhnPoker {
    /// Returns the compact infoset key in `0..12` for `(card, history)`.
    #[inline]
    pub const fn key(card: KuhnCard, history: KuhnHistory) -> u64 {
        (card as u64) * 4 + history.decision_id()
    }
}

const DEALS: [(KuhnCard, KuhnCard); 6] = [
    (KuhnCard::Jack, KuhnCard::Queen),
    (KuhnCard::Jack, KuhnCard::King),
    (KuhnCard::Queen, KuhnCard::Jack),
    (KuhnCard::Queen, KuhnCard::King),
    (KuhnCard::King, KuhnCard::Jack),
    (KuhnCard::King, KuhnCard::Queen),
];

impl Game for KuhnPoker {
    type State = KuhnState;
    type Action = KuhnAction;

    #[inline]
    fn num_players(&self) -> usize {
        2
    }

    #[inline]
    fn max_actions(&self) -> usize {
        2
    }

    #[inline]
    fn sample_initial_state(&self, rng: &mut Xoshiro256PlusPlus) -> Self::State {
        let (c0, c1) = DEALS[rng.gen_range_u64(6) as usize];
        KuhnState {
            cards: [c0, c1],
            history: KuhnHistory::Root,
        }
    }

    #[inline]
    fn is_terminal(&self, state: &Self::State) -> bool {
        matches!(
            state.history,
            KuhnHistory::CheckCheck
                | KuhnHistory::BetFold
                | KuhnHistory::BetCall
                | KuhnHistory::CheckBetFold
                | KuhnHistory::CheckBetCall
        )
    }

    #[inline]
    fn terminal_utility(&self, state: &Self::State, traverser: usize) -> f64 {
        let p0_util = match state.history {
            KuhnHistory::CheckCheck => {
                if state.cards[0] > state.cards[1] {
                    1.0
                } else {
                    -1.0
                }
            }
            KuhnHistory::BetFold => 1.0,
            KuhnHistory::CheckBetFold => -1.0,
            KuhnHistory::BetCall | KuhnHistory::CheckBetCall => {
                if state.cards[0] > state.cards[1] {
                    2.0
                } else {
                    -2.0
                }
            }
            _ => panic!("terminal_utility called on non-terminal KuhnState"),
        };
        if traverser == 0 {
            p0_util
        } else {
            -p0_util
        }
    }

    #[inline]
    fn current_player(&self, state: &Self::State) -> usize {
        match state.history {
            KuhnHistory::Root | KuhnHistory::CheckBet => 0,
            KuhnHistory::Check | KuhnHistory::Bet => 1,
            _ => panic!("current_player called on terminal KuhnState"),
        }
    }

    #[inline]
    fn info_key(&self, state: &Self::State, player: usize) -> u64 {
        Self::key(state.cards[player], state.history)
    }

    #[inline]
    fn legal_actions(&self, _state: &Self::State, out: &mut Vec<Self::Action>) {
        out.push(KuhnAction::Pass);
        out.push(KuhnAction::Bet);
    }

    #[inline]
    fn apply_action(&self, state: &Self::State, action: Self::Action) -> Self::State {
        let next_history = match (state.history, action) {
            (KuhnHistory::Root, KuhnAction::Pass) => KuhnHistory::Check,
            (KuhnHistory::Root, KuhnAction::Bet) => KuhnHistory::Bet,
            (KuhnHistory::Check, KuhnAction::Pass) => KuhnHistory::CheckCheck,
            (KuhnHistory::Check, KuhnAction::Bet) => KuhnHistory::CheckBet,
            (KuhnHistory::Bet, KuhnAction::Pass) => KuhnHistory::BetFold,
            (KuhnHistory::Bet, KuhnAction::Bet) => KuhnHistory::BetCall,
            (KuhnHistory::CheckBet, KuhnAction::Pass) => KuhnHistory::CheckBetFold,
            (KuhnHistory::CheckBet, KuhnAction::Bet) => KuhnHistory::CheckBetCall,
            _ => panic!("apply_action called on terminal KuhnState"),
        };
        KuhnState {
            cards: state.cards,
            history: next_history,
        }
    }
}

/// Complete strategy table for all 12 Kuhn poker infosets: `[prob_pass, prob_bet]`.
#[derive(Debug, Clone, PartialEq)]
pub struct KuhnStrategy {
    /// Indexed by `KuhnPoker::key(card, history) as usize` in `0..12`.
    pub probs: [[f64; 2]; KUHN_NUM_INFOSETS],
}

impl KuhnStrategy {
    #[inline]
    pub fn prob_pass(&self, card: KuhnCard, history: KuhnHistory) -> f64 {
        self.probs[KuhnPoker::key(card, history) as usize][0]
    }

    #[inline]
    pub fn prob_bet(&self, card: KuhnCard, history: KuhnHistory) -> f64 {
        self.probs[KuhnPoker::key(card, history) as usize][1]
    }

    /// Exact Nash equilibrium parameterized by `alpha in [0.0, 1.0 / 3.0]`.
    pub fn exact_nash(alpha: f64) -> Self {
        let mut probs = [[0.5, 0.5]; KUHN_NUM_INFOSETS];
        let set = |probs: &mut [[f64; 2]; KUHN_NUM_INFOSETS],
                   c: KuhnCard,
                   h: KuhnHistory,
                   p_bet: f64| {
            probs[KuhnPoker::key(c, h) as usize] = [1.0 - p_bet, p_bet];
        };

        // P0
        set(&mut probs, KuhnCard::Jack, KuhnHistory::Root, alpha);
        set(&mut probs, KuhnCard::Queen, KuhnHistory::Root, 0.0);
        set(&mut probs, KuhnCard::King, KuhnHistory::Root, 3.0 * alpha);
        set(&mut probs, KuhnCard::Jack, KuhnHistory::CheckBet, 0.0);
        set(
            &mut probs,
            KuhnCard::Queen,
            KuhnHistory::CheckBet,
            alpha + 1.0 / 3.0,
        );
        set(&mut probs, KuhnCard::King, KuhnHistory::CheckBet, 1.0);

        // P1
        set(&mut probs, KuhnCard::Jack, KuhnHistory::Check, 1.0 / 3.0);
        set(&mut probs, KuhnCard::Queen, KuhnHistory::Check, 0.0);
        set(&mut probs, KuhnCard::King, KuhnHistory::Check, 1.0);
        set(&mut probs, KuhnCard::Jack, KuhnHistory::Bet, 0.0);
        set(&mut probs, KuhnCard::Queen, KuhnHistory::Bet, 1.0 / 3.0);
        set(&mut probs, KuhnCard::King, KuhnHistory::Bet, 1.0);

        Self { probs }
    }
}

/// Extracts the average strategy for all 12 Kuhn poker infosets from `store`
/// (falling back to `[0.5, 0.5]` for any unvisited infoset).
pub fn extract_kuhn_strategy<S: InfoSetStore>(store: &S) -> KuhnStrategy {
    let mut probs = [[0.5, 0.5]; KUHN_NUM_INFOSETS];
    for (key, slot) in probs.iter_mut().enumerate() {
        let mut buf = [0.0; 2];
        if store.average_strategy(key as u64, 2, &mut buf) {
            *slot = buf;
        }
    }
    KuhnStrategy { probs }
}

/// Exact evaluation of a Kuhn poker strategy profile by enumerating all 6 deals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KuhnEval {
    /// Expected payoff to P0 under `(sigma_0, sigma_1)`.
    pub ev_p0: f64,
    /// Exact best-response payoff for P0 against `sigma_1`.
    pub br_p0: f64,
    /// Exact best-response payoff for P1 against `sigma_0`.
    pub br_p1: f64,
    /// `NashConv = (br_p0 - ev_p0) + (br_p1 + ev_p0) = br_p0 + br_p1`.
    pub nash_conv: f64,
    /// Standard 2-player exploitability = `nash_conv / 2.0`.
    pub exploitability: f64,
}

#[inline]
fn showdown(mine: KuhnCard, opp: KuhnCard, stakes: f64) -> f64 {
    if mine > opp {
        stakes
    } else {
        -stakes
    }
}

/// Computes exact P0 expected value, exact best-response values for both players,
/// NashConv, and exploitability by enumerating all 6 deals.
pub fn evaluate_kuhn(strategy: &KuhnStrategy) -> KuhnEval {
    // 1. Exact P0 expected value across all 6 deals.
    let mut ev_sum = 0.0;
    for &(c0, c1) in &DEALS {
        let p0_check = strategy.prob_pass(c0, KuhnHistory::Root);
        let p0_bet = strategy.prob_bet(c0, KuhnHistory::Root);

        let p1_c_check = strategy.prob_pass(c1, KuhnHistory::Check);
        let p1_c_bet = strategy.prob_bet(c1, KuhnHistory::Check);

        let p1_b_fold = strategy.prob_pass(c1, KuhnHistory::Bet);
        let p1_b_call = strategy.prob_bet(c1, KuhnHistory::Bet);

        let p0_cb_fold = strategy.prob_pass(c0, KuhnHistory::CheckBet);
        let p0_cb_call = strategy.prob_bet(c0, KuhnHistory::CheckBet);

        let s1 = showdown(c0, c1, 1.0);
        let s2 = showdown(c0, c1, 2.0);

        let val_cb = -p0_cb_fold + p0_cb_call * s2;
        let val_after_check = p1_c_check * s1 + p1_c_bet * val_cb;
        let val_after_bet = p1_b_fold * 1.0 + p1_b_call * s2;

        ev_sum += p0_check * val_after_check + p0_bet * val_after_bet;
    }
    let ev_p0 = ev_sum / 6.0;

    // 2. Exact best response for P0 against sigma_1.
    let mut br_p0_sum = 0.0;
    for &c0 in &KuhnCard::ALL {
        // Infoset (c0, CheckBet): choose best of Fold vs Call across opponent cards c1 != c0.
        let mut cb_fold = 0.0;
        let mut cb_call = 0.0;
        let mut check_immediate = 0.0;
        let mut bet_val = 0.0;

        for &c1 in &KuhnCard::ALL {
            if c1 == c0 {
                continue;
            }
            let p1_c_check = strategy.prob_pass(c1, KuhnHistory::Check);
            let p1_c_bet = strategy.prob_bet(c1, KuhnHistory::Check);
            let p1_b_fold = strategy.prob_pass(c1, KuhnHistory::Bet);
            let p1_b_call = strategy.prob_bet(c1, KuhnHistory::Bet);

            let s1 = showdown(c0, c1, 1.0);
            let s2 = showdown(c0, c1, 2.0);

            check_immediate += p1_c_check * s1;
            cb_fold -= p1_c_bet;
            cb_call += p1_c_bet * s2;

            bet_val += p1_b_fold * 1.0 + p1_b_call * s2;
        }

        let check_val = check_immediate + cb_fold.max(cb_call);
        br_p0_sum += check_val.max(bet_val);
    }
    let br_p0 = br_p0_sum / 6.0;

    // 3. Exact best response for P1 against sigma_0.
    let mut br_p1_sum = 0.0;
    for &c1 in &KuhnCard::ALL {
        let mut after_check_pass = 0.0;
        let mut after_check_bet = 0.0;
        let mut after_bet_fold = 0.0;
        let mut after_bet_call = 0.0;

        for &c0 in &KuhnCard::ALL {
            if c0 == c1 {
                continue;
            }
            let p0_check = strategy.prob_pass(c0, KuhnHistory::Root);
            let p0_bet = strategy.prob_bet(c0, KuhnHistory::Root);
            let p0_cb_fold = strategy.prob_pass(c0, KuhnHistory::CheckBet);
            let p0_cb_call = strategy.prob_bet(c0, KuhnHistory::CheckBet);

            let s1 = showdown(c1, c0, 1.0);
            let s2 = showdown(c1, c0, 2.0);

            after_check_pass += p0_check * s1;
            after_check_bet += p0_check * (p0_cb_fold * 1.0 + p0_cb_call * s2);

            after_bet_fold -= p0_bet;
            after_bet_call += p0_bet * s2;
        }

        br_p1_sum += after_check_pass.max(after_check_bet) + after_bet_fold.max(after_bet_call);
    }
    let br_p1 = br_p1_sum / 6.0;

    let nash_conv = br_p0 + br_p1;
    let exploitability = nash_conv * 0.5;

    KuhnEval {
        ev_p0,
        br_p0,
        br_p1,
        nash_conv,
        exploitability,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use game_store::{load_hash, save_hash, CheckpointHeader, HashTable, StoreKind};

    use super::*;
    use crate::es_mccfr::{run_es_mccfr, MccfrConfig};
    use crate::game::{build_capped_pool, MAX_SOLVER_THREADS};

    fn unique_temp_path(label: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        std::env::temp_dir().join(format!("ld_cfr_kuhn_{label}_{pid}_{id}.bin"))
    }

    #[test]
    fn exact_nash_has_zero_exploitability_and_minus_one_eighteenth_value() {
        for alpha in [0.0, 1.0 / 9.0, 1.0 / 6.0, 1.0 / 3.0] {
            let eval = evaluate_kuhn(&KuhnStrategy::exact_nash(alpha));
            assert!(
                (eval.ev_p0 - KUHN_GAME_VALUE_P0).abs() < 1e-12,
                "alpha={alpha}: ev_p0={}",
                eval.ev_p0
            );
            assert!(
                eval.nash_conv.abs() < 1e-12,
                "alpha={alpha}: nash_conv={}",
                eval.nash_conv
            );
            assert!(
                eval.exploitability.abs() < 1e-12,
                "alpha={alpha}: exploitability={}",
                eval.exploitability
            );
        }
    }

    #[test]
    fn es_mccfr_kuhn_converges_to_exact_value_and_low_exploitability() {
        let store = HashTable::with_max_rows(64, 64 * 4);
        let cfg = MccfrConfig {
            total_iterations: 4_000_000,
            num_epochs: 200,
            num_threads: 1,
            master_seed: 0x1234_5678_9abc_def0,
            p_tag: 2,
            ..MccfrConfig::default()
        };

        let stats = run_es_mccfr(&KuhnPoker, &store, &cfg, |_, _, _| {});
        assert_eq!(stats.iterations_done, 4_000_000);
        assert_eq!(stats.final_epoch, 200);
        assert!(!stats.stopped_by_time_limit);
        assert_eq!(store.stats().allocated_rows, KUHN_NUM_INFOSETS);

        let strat = extract_kuhn_strategy(&store);
        let eval = evaluate_kuhn(&strat);

        assert!(
            (eval.ev_p0 - KUHN_GAME_VALUE_P0).abs() < 1e-3,
            "ev_p0={} (expected {})",
            eval.ev_p0,
            KUHN_GAME_VALUE_P0
        );
        assert!(
            eval.exploitability < 1e-3,
            "exploitability={} (nash_conv={})",
            eval.exploitability,
            eval.nash_conv
        );
    }

    #[test]
    fn single_thread_is_bit_for_bit_reproducible() {
        let cfg = MccfrConfig {
            total_iterations: 200_000,
            num_epochs: 100,
            num_threads: 1,
            master_seed: 0xdead_beef_cafe_1337,
            p_tag: 2,
            ..MccfrConfig::default()
        };

        let store_a = HashTable::with_max_rows(64, 64 * 4);
        let store_b = HashTable::with_max_rows(64, 64 * 4);

        run_es_mccfr(&KuhnPoker, &store_a, &cfg, |_, _, _| {});
        run_es_mccfr(&KuhnPoker, &store_b, &cfg, |_, _, _| {});

        let strat_a = extract_kuhn_strategy(&store_a);
        let strat_b = extract_kuhn_strategy(&store_b);

        for key in 0..KUHN_NUM_INFOSETS {
            for a in 0..2 {
                assert_eq!(
                    strat_a.probs[key][a].to_bits(),
                    strat_b.probs[key][a].to_bits(),
                    "mismatch at infoset {key} action {a}"
                );
            }
        }
    }

    #[test]
    fn multi_thread_kuhn_converges_and_pool_enforces_strict_cap() {
        let capped = build_capped_pool(64).expect("build_capped_pool(64)");
        assert_eq!(capped.current_num_threads(), MAX_SOLVER_THREADS);

        let store = HashTable::with_max_rows(64, 64 * 4);
        // Kuhn has only 12 infosets total, so 4 threads contend heavily on the same
        // Hogwild atomic rows; 40M iterations gives ample effective updates (~3e-4..6e-4
        // exploitability) without flakiness.
        let cfg = MccfrConfig {
            total_iterations: 40_000_000,
            num_epochs: 200,
            num_threads: 4,
            master_seed: 0x0bad_c0de_f00d_4242,
            p_tag: 2,
            ..MccfrConfig::default()
        };

        let stats = run_es_mccfr(&KuhnPoker, &store, &cfg, |_, _, _| {});
        assert_eq!(stats.iterations_done, 40_000_000);
        assert_eq!(stats.final_epoch, 200);
        assert!(!stats.stopped_by_time_limit);

        let eval = evaluate_kuhn(&extract_kuhn_strategy(&store));
        assert!(
            (eval.ev_p0 - KUHN_GAME_VALUE_P0).abs() < 1e-3,
            "multi-thread ev_p0={} (expected {})",
            eval.ev_p0,
            KUHN_GAME_VALUE_P0
        );
        assert!(
            eval.exploitability < 1e-3,
            "multi-thread exploitability={} (nash_conv={})",
            eval.exploitability,
            eval.nash_conv
        );
    }

    #[test]
    fn checkpoint_save_reload_and_resume_converges_bit_exact() {
        let path = unique_temp_path("resume");
        let cfg_hash = 0xfeed_c0de_2026_0001;
        let master_seed = 0x7777_8888_9999_aaaa;

        // Baseline: single uninterrupted run of 4_000_000 iterations over 200 epochs.
        let baseline_store = HashTable::with_max_rows(64, 64 * 4);
        let full_cfg = MccfrConfig {
            total_iterations: 4_000_000,
            num_epochs: 200,
            num_threads: 1,
            master_seed,
            p_tag: 2,
            ..MccfrConfig::default()
        };
        run_es_mccfr(&KuhnPoker, &baseline_store, &full_cfg, |_, _, _| {});
        let baseline_strat = extract_kuhn_strategy(&baseline_store);

        // Part 1: first 50% of epochs (1..=100, 2_000_000 iterations).
        let part1_store = HashTable::with_max_rows(64, 64 * 4);
        let part1_cfg = MccfrConfig {
            total_iterations: 2_000_000,
            num_epochs: 100,
            num_threads: 1,
            master_seed,
            p_tag: 2,
            ..MccfrConfig::default()
        };
        let stats1 = run_es_mccfr(&KuhnPoker, &part1_store, &part1_cfg, |_, _, _| {});
        assert_eq!(stats1.iterations_done, 2_000_000);
        assert_eq!(stats1.final_epoch, 100);

        save_hash(
            &path,
            &part1_store,
            CheckpointHeader {
                config_hash: cfg_hash,
                iterations: stats1.iterations_done,
                epoch: stats1.final_epoch,
                store_kind: StoreKind::Hash,
            },
        )
        .expect("save_hash failed");

        // Reload and resume remaining 50% of epochs (101..=200, 2_000_000..4_000_000).
        let (resumed_store, hdr) = load_hash(&path, cfg_hash).expect("load_hash failed");
        assert_eq!(hdr.iterations, 2_000_000);
        assert_eq!(hdr.epoch, 100);

        let part2_cfg = MccfrConfig {
            total_iterations: 4_000_000,
            num_epochs: 200,
            num_threads: 1,
            master_seed,
            p_tag: 2,
            start_iteration: hdr.iterations,
            start_epoch: hdr.epoch + 1,
            ..MccfrConfig::default()
        };
        let stats2 = run_es_mccfr(&KuhnPoker, &resumed_store, &part2_cfg, |_, _, _| {});
        assert_eq!(stats2.iterations_done, 4_000_000);
        assert_eq!(stats2.final_epoch, 200);

        let resumed_strat = extract_kuhn_strategy(&resumed_store);
        let eval = evaluate_kuhn(&resumed_strat);
        assert!(
            (eval.ev_p0 - KUHN_GAME_VALUE_P0).abs() < 1e-3,
            "resumed ev_p0={}",
            eval.ev_p0
        );
        assert!(
            eval.exploitability < 1e-3,
            "resumed exploitability={} (nash_conv={})",
            eval.exploitability,
            eval.nash_conv
        );

        // Single-thread checkpoint+resume is bit-for-bit identical to the uninterrupted run.
        for key in 0..KUHN_NUM_INFOSETS {
            for a in 0..2 {
                assert_eq!(
                    baseline_strat.probs[key][a].to_bits(),
                    resumed_strat.probs[key][a].to_bits(),
                    "resume diverged from uninterrupted run at infoset {key} action {a}"
                );
            }
        }

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn dense_table_matches_hash_table_bit_for_bit_on_kuhn() {
        use game_store::DenseTable;

        let cfg = MccfrConfig {
            total_iterations: 200_000,
            num_epochs: 50,
            num_threads: 1,
            master_seed: 0x3141_5926_5358_9793,
            p_tag: 2,
            ..MccfrConfig::default()
        };

        let hash = HashTable::with_max_rows(64, 64 * 4);
        let dense = DenseTable::new(KUHN_NUM_INFOSETS, KUHN_NUM_INFOSETS, KUHN_NUM_INFOSETS * 4);

        run_es_mccfr(&KuhnPoker, &hash, &cfg, |_, _, _| {});
        run_es_mccfr(&KuhnPoker, &dense, &cfg, |_, _, _| {});

        let sh = extract_kuhn_strategy(&hash);
        let sd = extract_kuhn_strategy(&dense);
        for key in 0..KUHN_NUM_INFOSETS {
            for a in 0..2 {
                assert_eq!(sh.probs[key][a].to_bits(), sd.probs[key][a].to_bits());
            }
        }
    }

    #[test]
    fn periodic_checkpoint_callback_runs_quiescently_in_multithread_mode() {
        let path = unique_temp_path("periodic_mt");
        let cfg_hash = 0xabcd_ef01_2345_6789;
        let store = HashTable::with_max_rows(64, 64 * 4);

        let cfg = MccfrConfig {
            total_iterations: 200_000,
            num_epochs: 20,
            num_threads: 4,
            master_seed: 0x5555_6666_7777_8888,
            p_tag: 2,
            checkpoint_interval_secs: Some(0.0),
            ..MccfrConfig::default()
        };

        let mut checkpoints = 0usize;
        let stats = run_es_mccfr(&KuhnPoker, &store, &cfg, |iters, epoch, s| {
            checkpoints += 1;
            save_hash(
                &path,
                s,
                CheckpointHeader {
                    config_hash: cfg_hash,
                    iterations: iters,
                    epoch,
                    store_kind: StoreKind::Hash,
                },
            )
            .expect("quiescent checkpoint save failed");
        });

        assert_eq!(stats.iterations_done, 200_000);
        assert_eq!(checkpoints, 20);
        let (loaded, hdr) = load_hash(&path, cfg_hash).expect("reload periodic checkpoint");
        assert_eq!(hdr.iterations, 200_000);
        assert_eq!(hdr.epoch, 20);
        assert_eq!(loaded.stats().allocated_rows, KUHN_NUM_INFOSETS);

        let _ = fs::remove_file(&path);
    }
}
