//! High-speed parallel full-shoe Blackjack Monte Carlo simulator and paired CRN evaluator.

#![forbid(unsafe_code)]

use bj_core::{card_blackjack_value, Action, BjPolicy, Hand, Rules};
use game_cards::Shoe;
use game_eval::{build_capped_pool, OnlineStats, PairedCrnSummary};
use game_rng::{derive_seed, Xoshiro256PlusPlus};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Dealing mode for simulation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum DealMode {
    /// Every round is dealt from a fresh `num_decks`-deck shoe (exact basic-strategy benchmark).
    FreshShoe,
    /// Continuous multi-round shoe reshuffled when remaining cards `<= cut_card_remaining`
    /// (e.g., 75% penetration on a 6-deck shoe -> reshuffle at `<= 78` cards).
    CutCardShoe { cut_card_remaining: usize },
}

/// Summary statistics from a Monte Carlo Blackjack simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimReport {
    pub policy_name: String,
    pub rules_label: String,
    pub hands: u64,
    pub mean_ev: f64,
    pub std_error: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub std_dev: f64,
    pub win_rate: f64,
    pub push_rate: f64,
    pub loss_rate: f64,
    pub blackjack_rate: f64,
    pub double_rate: f64,
    pub split_rate: f64,
    pub surrender_rate: f64,
    pub avg_wager: f64,
}

#[derive(Default, Clone)]
struct WorkerTallies {
    stats: OnlineStats,
    wins: u64,
    pushes: u64,
    losses: u64,
    blackjacks: u64,
    doubles: u64,
    splits: u64,
    surrenders: u64,
    total_wager: f64,
}

impl WorkerTallies {
    fn merge(&mut self, other: &Self) {
        self.stats.merge(&other.stats);
        self.wins += other.wins;
        self.pushes += other.pushes;
        self.losses += other.losses;
        self.blackjacks += other.blackjacks;
        self.doubles += other.doubles;
        self.splits += other.splits;
        self.surrenders += other.surrenders;
        self.total_wager += other.total_wager;
    }
}

/// Active player hand during round resolution.
struct ActiveHand {
    hand: Hand,
    wager: f64,
    surrendered: bool,
}

#[inline]
fn draw_val(shoe: &mut Shoe, rules: &Rules, mode: DealMode, rng: &mut Xoshiro256PlusPlus) -> u8 {
    if rules.num_decks == 0 {
        // Exact stationary infinite-deck draw: 1/13 each for A, 2..9; 4/13 for 10-value.
        return ((rng.gen_range_u64(13) as u8) + 1).min(10);
    }
    match mode {
        DealMode::FreshShoe => card_blackjack_value(shoe.deal_lazy(rng)),
        DealMode::CutCardShoe { .. } => card_blackjack_value(shoe.deal(rng)),
    }
}

/// Simulates a single complete Blackjack round, returning `(net_profit, total_wager, had_bj, did_double, did_split, did_surrender)`.
pub fn play_round<P: BjPolicy + ?Sized>(
    policy: &P,
    rules: &Rules,
    shoe: &mut Shoe,
    mode: DealMode,
    rng: &mut Xoshiro256PlusPlus,
) -> (f64, f64, bool, bool, bool, bool) {
    if rules.num_decks > 0 {
        match mode {
            DealMode::FreshShoe => shoe.reset_fresh_round(),
            DealMode::CutCardShoe { cut_card_remaining } => {
                if shoe.needs_reshuffle(cut_card_remaining) {
                    shoe.shuffle(rng);
                }
            }
        }
    }

    let p1 = draw_val(shoe, rules, mode, rng);
    let d_up = draw_val(shoe, rules, mode, rng);
    let p2 = draw_val(shoe, rules, mode, rng);
    let d_hole = draw_val(shoe, rules, mode, rng);

    let player_hand = Hand::new_two(p1, p2, false);
    let dealer_bj = (d_up == 1 && d_hole == 10) || (d_up == 10 && d_hole == 1);
    let player_bj = player_hand.is_natural_blackjack();

    // American peek resolution for naturals.
    if rules.dealer_peek && (player_bj || dealer_bj) {
        let profit = if player_bj && dealer_bj {
            0.0
        } else if player_bj {
            rules.blackjack_payout
        } else {
            -1.0
        };
        return (profit, 1.0, player_bj, false, false, false);
    }

    // Under ENHC (`!dealer_peek`), a player natural still pushes against a dealer natural.
    if player_bj {
        let profit = if dealer_bj {
            0.0
        } else {
            rules.blackjack_payout
        };
        return (profit, 1.0, true, false, false, false);
    }

    // Play out player hand(s) (supporting splits up to `rules.max_split_hands`).
    let mut hands = Vec::with_capacity(rules.max_split_hands as usize);
    hands.push(ActiveHand {
        hand: player_hand,
        wager: 1.0,
        surrendered: false,
    });

    let mut did_double = false;
    let mut did_split = false;
    let mut did_surrender = false;

    let mut idx = 0usize;
    while idx < hands.len() {
        loop {
            let total_hands = hands.len() as u8;
            let h = &hands[idx].hand;
            if h.is_bust() || h.total() == 21 {
                break;
            }
            // Split Aces with `hit_split_aces == false` receive exactly 1 card.
            let split_ace_locked = h.is_split_ace && !rules.hit_split_aces;
            if split_ace_locked {
                // Only allow resplitting Aces if `resplit_aces` is enabled and another Ace arrived.
                let can_resplit_ace =
                    rules.resplit_aces && h.is_pair() && total_hands < rules.max_split_hands;
                if !can_resplit_ace {
                    break;
                }
            }

            let can_double = h.num_cards == 2
                && (!h.is_split_hand || rules.double_after_split)
                && !split_ace_locked;
            let can_split = h.is_pair()
                && total_hands < rules.max_split_hands
                && (!h.is_split_ace || rules.resplit_aces);
            let can_surrender = rules.late_surrender && !h.is_split_hand && h.num_cards == 2;

            let action = policy.choose_action(h, d_up, can_double, can_split, can_surrender);

            // On a split Ace with `hit_split_aces == false`, the only legal choice besides
            // resplitting is standing (never hitting).
            if split_ace_locked && !(action == Action::Split && can_split) {
                break;
            }

            match action {
                Action::Stand => break,
                Action::Surrender if can_surrender => {
                    hands[idx].surrendered = true;
                    did_surrender = true;
                    break;
                }
                Action::Hit | Action::Surrender => {
                    let c = draw_val(shoe, rules, mode, rng);
                    hands[idx].hand.add_card(c);
                }
                Action::Double if can_double => {
                    hands[idx].wager *= 2.0;
                    did_double = true;
                    let c = draw_val(shoe, rules, mode, rng);
                    hands[idx].hand.add_card(c);
                    break;
                }
                Action::Double => {
                    let c = draw_val(shoe, rules, mode, rng);
                    hands[idx].hand.add_card(c);
                }
                Action::Split if can_split => {
                    did_split = true;
                    let rank = hands[idx].hand.first_card;
                    let is_ace_split = rank == 1;
                    let mut h1 = Hand::new_single(rank, true, is_ace_split);
                    let mut h2 = Hand::new_single(rank, true, is_ace_split);
                    h1.add_card(draw_val(shoe, rules, mode, rng));
                    h2.add_card(draw_val(shoe, rules, mode, rng));
                    hands[idx].hand = h1;
                    hands.push(ActiveHand {
                        hand: h2,
                        wager: 1.0,
                        surrendered: false,
                    });
                }
                Action::Split => {
                    let c = draw_val(shoe, rules, mode, rng);
                    hands[idx].hand.add_card(c);
                }
            }
        }
        idx += 1;
    }

    // Dealer plays only if at least one player hand is live (neither busted nor surrendered)
    // and dealer does not already have a natural Blackjack under ENHC.
    let any_live = hands
        .iter()
        .any(|ah| !ah.surrendered && !ah.hand.is_bust());

    let mut dealer_total = 0u8;
    let mut dealer_bust = false;
    if any_live && !dealer_bj {
        let mut d_hand = Hand::new_two(d_up, d_hole, false);
        loop {
            let t = d_hand.total();
            if t > 21 {
                dealer_bust = true;
                break;
            }
            if t >= 18 || (t == 17 && (!d_hand.is_soft() || !rules.dealer_hits_soft_17)) {
                dealer_total = t;
                break;
            }
            let c = draw_val(shoe, rules, mode, rng);
            d_hand.add_card(c);
        }
    }

    let mut profit = 0.0;
    let mut total_wager = 0.0;
    for ah in &hands {
        total_wager += ah.wager;
        if dealer_bj && !rules.dealer_peek {
            // Full ENHC: dealer natural BJ beats all non-natural player hands, doubles, splits, and late surrenders.
            profit -= ah.wager;
        } else if ah.surrendered {
            profit -= 0.5 * ah.wager;
        } else if ah.hand.is_bust() {
            profit -= ah.wager;
        } else if dealer_bust || ah.hand.total() > dealer_total {
            profit += ah.wager;
        } else if ah.hand.total() < dealer_total {
            profit -= ah.wager;
        }
    }

    (
        profit,
        total_wager,
        false,
        did_double,
        did_split,
        did_surrender,
    )
}

/// Fixed chunk count for parallel Monte Carlo simulations so results are
/// bit-for-bit deterministic regardless of `--threads`.
const MC_CHUNKS: usize = 64;

/// Runs a parallel Monte Carlo simulation of `num_hands` rounds.
pub fn simulate<P: BjPolicy + ?Sized>(
    policy: &P,
    rules: &Rules,
    mode: DealMode,
    num_hands: u64,
    seed: u64,
    threads: usize,
) -> SimReport {
    let deck_count = rules.num_decks.max(1);
    let pool = build_capped_pool(threads).expect("build rayon pool");

    let combined = pool.install(|| {
        (0..MC_CHUNKS)
            .into_par_iter()
            .map(|chunk| {
                let base = num_hands / (MC_CHUNKS as u64);
                let extra = u64::from((chunk as u64) < (num_hands % (MC_CHUNKS as u64)));
                let worker_hands = base + extra;

                let mut rng =
                    Xoshiro256PlusPlus::from_seed(derive_seed(seed, deck_count, chunk as u32, 0));
                let mut shoe = Shoe::new_shuffled(deck_count, &mut rng);
                let mut t = WorkerTallies::default();

                for _ in 0..worker_hands {
                    let (profit, wager, bj, dbl, spl, surr) =
                        play_round(policy, rules, &mut shoe, mode, &mut rng);
                    t.stats.push(profit);
                    t.total_wager += wager;
                    if profit > 0.0 {
                        t.wins += 1;
                    } else if profit < 0.0 {
                        t.losses += 1;
                    } else {
                        t.pushes += 1;
                    }
                    if bj {
                        t.blackjacks += 1;
                    }
                    if dbl {
                        t.doubles += 1;
                    }
                    if spl {
                        t.splits += 1;
                    }
                    if surr {
                        t.surrenders += 1;
                    }
                }
                t
            })
            .reduce(WorkerTallies::default, |mut a, b| {
                a.merge(&b);
                a
            })
    });

    let n = combined.stats.count.max(1) as f64;
    let se = combined.stats.std_error();
    let hw = combined.stats.ci95_half_width();

    SimReport {
        policy_name: policy.name().to_string(),
        rules_label: rules.short_label(),
        hands: combined.stats.count,
        mean_ev: combined.stats.mean,
        std_error: se,
        ci95_low: combined.stats.mean - hw,
        ci95_high: combined.stats.mean + hw,
        std_dev: combined.stats.variance().sqrt(),
        win_rate: (combined.wins as f64) / n,
        push_rate: (combined.pushes as f64) / n,
        loss_rate: (combined.losses as f64) / n,
        blackjack_rate: (combined.blackjacks as f64) / n,
        double_rate: (combined.doubles as f64) / n,
        split_rate: (combined.splits as f64) / n,
        surrender_rate: (combined.surrenders as f64) / n,
        avg_wager: combined.total_wager / n,
    }
}

/// Evaluates `candidate - baseline` using Paired Common Random Numbers (identical fresh-shoe
/// RNG state per round for both policies), yielding ultra-tight confidence intervals.
pub fn evaluate_paired_crn<B: BjPolicy + ?Sized, C: BjPolicy + ?Sized>(
    baseline: &B,
    candidate: &C,
    rules: &Rules,
    num_hands: u64,
    seed: u64,
    threads: usize,
) -> PairedCrnSummary {
    let deck_count = rules.num_decks.max(1);
    let pool = build_capped_pool(threads).expect("build rayon pool");

    let diff_stats = pool.install(|| {
        (0..MC_CHUNKS)
            .into_par_iter()
            .map(|chunk| {
                let base = num_hands / (MC_CHUNKS as u64);
                let extra = u64::from((chunk as u64) < (num_hands % (MC_CHUNKS as u64)));
                let worker_hands = base + extra;

                let mut master_rng =
                    Xoshiro256PlusPlus::from_seed(derive_seed(seed, deck_count, chunk as u32, 1));
                let mut shoe_b = Shoe::new(deck_count);
                let mut shoe_c = Shoe::new(deck_count);
                let mut stats = OnlineStats::new();

                for _ in 0..worker_hands {
                    let round_seed = master_rng.next_u64();
                    let mut rng_b = Xoshiro256PlusPlus::from_seed(round_seed);
                    let mut rng_c = Xoshiro256PlusPlus::from_seed(round_seed);
                    // Synchronize both shoes' starting permutation before lazy Fisher-Yates draws
                    // so identical per-round RNG streams deal the exact same card sequence.
                    shoe_c.clone_from(&shoe_b);

                    let (p_b, _, _, _, _, _) = play_round(
                        baseline,
                        rules,
                        &mut shoe_b,
                        DealMode::FreshShoe,
                        &mut rng_b,
                    );
                    let (p_c, _, _, _, _, _) = play_round(
                        candidate,
                        rules,
                        &mut shoe_c,
                        DealMode::FreshShoe,
                        &mut rng_c,
                    );
                    stats.push(p_c - p_b);
                }
                stats
            })
            .reduce(OnlineStats::new, |mut a, b| {
                a.merge(&b);
                a
            })
    });

    PairedCrnSummary::from_stats(&diff_stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct AlwaysStand;
    impl BjPolicy for AlwaysStand {
        fn name(&self) -> &str {
            "AlwaysStand"
        }
        fn choose_action(&self, _: &Hand, _: u8, _: bool, _: bool, _: bool) -> Action {
            Action::Stand
        }
    }

    struct AlwaysSurrender;
    impl BjPolicy for AlwaysSurrender {
        fn name(&self) -> &str {
            "AlwaysSurrender"
        }
        fn choose_action(&self, _: &Hand, _: u8, _: bool, _: bool, can_surrender: bool) -> Action {
            if can_surrender {
                Action::Surrender
            } else {
                Action::Stand
            }
        }
    }

    #[test]
    fn simulate_always_surrender_with_ls_matches_exact_bound() {
        let rules = Rules::standard_6d().with_late_surrender();
        let report = simulate(
            &AlwaysSurrender,
            &rules,
            DealMode::FreshShoe,
            200_000,
            7,
            2,
        );
        // Player gets natural BJ ~4.75% of the time (+1.5 when dealer doesn't have BJ),
        // loses -1.0 to dealer BJ ~4.5%, surrenders the remaining ~90.7% for -0.5.
        // Expected EV is around -0.43.
        assert!(report.surrender_rate > 0.85 && report.surrender_rate < 0.95);
        assert!(report.mean_ev > -0.46 && report.mean_ev < -0.40);
    }

    #[test]
    fn paired_crn_identical_policy_has_zero_diff() {
        let rules = Rules::standard_6d();
        let summary = evaluate_paired_crn(&AlwaysStand, &AlwaysStand, &rules, 10_000, 99, 2);
        assert_eq!(summary.mean_diff, 0.0);
        assert_eq!(summary.std_error, 0.0);
    }

    struct SplitAcesThenHit;
    impl BjPolicy for SplitAcesThenHit {
        fn name(&self) -> &str {
            "SplitAcesThenHit"
        }
        fn choose_action(
            &self,
            hand: &Hand,
            _: u8,
            _: bool,
            can_split: bool,
            _: bool,
        ) -> Action {
            // Split initial A,A, then attempt to Hit any split Ace (even if paired again).
            if can_split && hand.is_pair() && !hand.is_split_hand && hand.first_card == 1 {
                Action::Split
            } else {
                // Verify split Ace hands with `hit_split_aces == false` never accumulate >2 cards.
                assert!(
                    !hand.is_split_ace || hand.num_cards == 2,
                    "split Ace illegally received >2 cards: {:?}",
                    hand
                );
                Action::Hit
            }
        }
    }

    #[test]
    fn rsa_without_hit_split_aces_forbids_hitting_split_ace_pair() {
        let rules = Rules::standard_6d().with_resplit_aces();
        let report = simulate(
            &SplitAcesThenHit,
            &rules,
            DealMode::FreshShoe,
            200_000,
            123,
            2,
        );
        assert!(report.split_rate > 0.0);
    }

    #[test]
    fn infinite_deck_and_enhc_simulation_respect_rules() {
        // Infinite deck (`num_decks == 0`): verify natural BJ rate is 2*(1/13)*(4/13) = 8/169 ≈ 4.7337%
        // (distinct from 1-deck's 32/663 ≈ 4.8265%).
        let inf_rules = Rules::standard_6d().with_decks(0);
        let inf_rep = simulate(&AlwaysStand, &inf_rules, DealMode::FreshShoe, 1_000_000, 77, 2);
        let expected_inf_bj = 8.0 / 169.0;
        assert!(
            (inf_rep.blackjack_rate - expected_inf_bj).abs() < 0.001,
            "infinite-deck BJ rate {} far from 8/169 ({})",
            inf_rep.blackjack_rate,
            expected_inf_bj
        );

        // ENHC (`dealer_peek == false`): AlwaysStand on initial hand must have identical EV
        // to Peek AlwaysStand (since AlwaysStand never doubles or splits, natural pushes match!).
        let peek_rules = Rules::standard_6d();
        let enhc_rules = Rules::standard_6d().with_enhc();
        let r_peek = simulate(&AlwaysStand, &peek_rules, DealMode::FreshShoe, 500_000, 88, 2);
        let r_enhc = simulate(&AlwaysStand, &enhc_rules, DealMode::FreshShoe, 500_000, 88, 2);
        assert!(
            (r_peek.mean_ev - r_enhc.mean_ev).abs() < 1e-12,
            "AlwaysStand ENHC ({}) must match Peek ({}) exactly on identical RNG stream",
            r_enhc.mean_ev,
            r_peek.mean_ev
        );

        // Thread-count invariance: 1 thread vs 4 threads must produce identical EVs.
        let r_t1 = simulate(&AlwaysStand, &peek_rules, DealMode::FreshShoe, 20_000, 314, 1);
        let r_t4 = simulate(&AlwaysStand, &peek_rules, DealMode::FreshShoe, 20_000, 314, 4);
        assert!((r_t1.mean_ev - r_t4.mean_ev).abs() < 1e-15);
    }

    #[test]
    fn solver_and_simulator_agree_across_1d_6d_infd_and_enhc() {
        // Verify 1D pair lookup respects non-Split pair decisions (7,7 vs T = Stand, Hard 14 vs T = Hit).
        let r1d = Rules::standard_6d().with_decks(1);
        let s1d = bj_solver::solve_with_threads(&r1d, 4);
        assert_eq!(
            s1d.table.choose_action(&Hand::new_two(7, 7, false), 10, true, true, false),
            Action::Stand
        );
        assert_eq!(
            s1d.table.choose_action(&Hand::new_two(10, 4, false), 10, true, false, false),
            Action::Hit
        );

        // Cross-check exact solver vs FreshShoe MC on 1D, 6D, InfD, and 6D ENHC (3M hands each).
        for (label, rules, seed) in [
            ("1D S17 DAS", r1d, 501),
            ("6D S17 DAS", Rules::standard_6d(), 502),
            ("InfD S17 DAS", Rules::standard_6d().with_decks(0), 503),
            ("6D ENHC", Rules::standard_6d().with_enhc(), 504),
        ] {
            let sol = bj_solver::solve_with_threads(&rules, 4);
            let rep = simulate(&sol.table, &rules, DealMode::FreshShoe, 3_000_000, seed, 4);
            let z = (rep.mean_ev - sol.table.overall_ev) / rep.std_error;
            assert!(
                z.abs() < 3.5,
                "{label}: solver EV {:+.5} vs MC {:+.5} ± {:.5} (z = {:+.2})",
                sol.table.overall_ev,
                rep.mean_ev,
                rep.std_error * 1.96,
                z
            );
        }
    }
}
