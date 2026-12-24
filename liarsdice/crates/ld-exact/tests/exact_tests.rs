use ld_core::{resolve_call, Action, CallModel, HandId, Policy, PubState, Rules};
use ld_exact::{
    compute_best_response_strategy, eval_call_rates, eval_exact_strategy, eval_seat_loss,
    eval_seat_losses, eval_seat_policy_against_exact, exact_strategy_from_policy, solve_cfr_plus,
    solve_cfr_plus_detailed, solve_cfr_plus_with_history, ExactGame, ExactStrategy,
};

/// Exact sequence-form LP equilibrium loss for Player 0 on Tiny T2 (38 / 81),
/// independently verified by `scripts/lp_check.py`.
const TINY_T2_LP_P0_LOSS: f64 = 38.0 / 81.0;
const TINY_T2_LP_P1_LOSS: f64 = 43.0 / 81.0;

/// Completely independent brute-force deal-by-deal evaluator using `ld_core::resolve_call`
/// without any reach factoring or convolution shortcuts.
fn brute_force_eval_strategy(game: &ExactGame, strat: &ExactStrategy) -> Vec<f64> {
    let p = game.num_players();
    let mut losses = vec![0.0f64; p];

    fn rec(
        game: &ExactGame,
        strat: &ExactStrategy,
        deal: &[HandId],
        mask: u32,
        prob: f64,
        losses: &mut [f64],
    ) {
        if prob == 0.0 {
            return;
        }
        let bid_node = &game.bid_nodes[mask as usize];
        if mask == 0 {
            let open_id = bid_node.primary_node_id;
            let probs = strat.probs_slice(game, open_id, deal[0]);
            for (b, &p_b) in probs.iter().enumerate() {
                if p_b > 0.0 {
                    rec(game, strat, deal, 1u32 << b, prob * p_b, losses);
                }
            }
            return;
        }

        let ps = &bid_node.pub_state;
        let standing = ps.standing.unwrap();
        let guesser = ps.guesser;
        let next_seat = ps.next_seat(&game.rules);
        let next_id = bid_node.primary_node_id;
        let next_probs = strat.probs_slice(game, next_id, deal[next_seat as usize]);

        // Action 0: Next calls.
        let p_call = next_probs[0];
        if p_call > 0.0 {
            let loser = resolve_call(
                &game.rules,
                &game.hand_table,
                deal,
                standing,
                ps.wild,
                guesser,
                next_seat,
            );
            losses[loser as usize] += prob * p_call;
        }

        // Actions 1..: Next commits to raise b'.
        for (j, &p_raise) in next_probs.iter().enumerate().skip(1) {
            if p_raise == 0.0 {
                continue;
            }
            let b = standing.0 as usize + j;
            let mut rem_prob = prob * p_raise;

            // Poll OOT roles sequentially clockwise.
            for &oot_id in &bid_node.oot_node_ids {
                if rem_prob == 0.0 {
                    break;
                }
                let oot_seat = game.decision_nodes[oot_id].seat;
                let oot_probs = strat.probs_slice(game, oot_id, deal[oot_seat as usize]);
                if oot_probs[0] > 0.0 {
                    let loser = resolve_call(
                        &game.rules,
                        &game.hand_table,
                        deal,
                        standing,
                        ps.wild,
                        guesser,
                        oot_seat,
                    );
                    losses[loser as usize] += rem_prob * oot_probs[0];
                }
                rem_prob *= oot_probs[1];
            }

            if rem_prob > 0.0 {
                rec(game, strat, deal, mask | (1u32 << b), rem_prob, losses);
            }
        }
    }

    for deal in &game.deals {
        rec(game, strat, &deal.hands[..p], 0, deal.prob, &mut losses);
    }
    losses
}

/// Independent brute-force deal-by-deal evaluator directly calling `Policy` traits.
fn brute_force_eval_policies(
    game: &ExactGame,
    seat: usize,
    seat_policy: &dyn Policy,
    opp_policy: &dyn Policy,
) -> Vec<f64> {
    let p = game.num_players();
    let mut losses = vec![0.0f64; p];

    let query = |node_id: usize, hand: HandId| -> Vec<f64> {
        let node = &game.decision_nodes[node_id];
        let mut probs = vec![0.0; node.actions.len()];
        let pol = if node.seat as usize == seat {
            seat_policy
        } else {
            opp_policy
        };
        pol.action_probs(&game.rules, &node.pub_state, node.seat, hand, &node.actions, &mut probs);
        let sum: f64 = probs.iter().sum();
        for v in &mut probs {
            *v /= sum;
        }
        probs
    };

    fn rec(
        game: &ExactGame,
        query: &dyn Fn(usize, HandId) -> Vec<f64>,
        deal: &[HandId],
        mask: u32,
        prob: f64,
        losses: &mut [f64],
    ) {
        if prob == 0.0 {
            return;
        }
        let bid_node = &game.bid_nodes[mask as usize];
        if mask == 0 {
            let probs = query(bid_node.primary_node_id, deal[0]);
            for (b, &p_b) in probs.iter().enumerate() {
                if p_b > 0.0 {
                    rec(game, query, deal, 1u32 << b, prob * p_b, losses);
                }
            }
            return;
        }

        let ps = &bid_node.pub_state;
        let standing = ps.standing.unwrap();
        let guesser = ps.guesser;
        let next_seat = ps.next_seat(&game.rules);
        let next_probs = query(bid_node.primary_node_id, deal[next_seat as usize]);

        if next_probs[0] > 0.0 {
            let loser = resolve_call(
                &game.rules,
                &game.hand_table,
                deal,
                standing,
                ps.wild,
                guesser,
                next_seat,
            );
            losses[loser as usize] += prob * next_probs[0];
        }

        for (j, &p_raise) in next_probs.iter().enumerate().skip(1) {
            if p_raise == 0.0 {
                continue;
            }
            let b = standing.0 as usize + j;
            let mut rem_prob = prob * p_raise;

            for &oot_id in &bid_node.oot_node_ids {
                if rem_prob == 0.0 {
                    break;
                }
                let oot_seat = game.decision_nodes[oot_id].seat;
                let oot_probs = query(oot_id, deal[oot_seat as usize]);
                if oot_probs[0] > 0.0 {
                    let loser = resolve_call(
                        &game.rules,
                        &game.hand_table,
                        deal,
                        standing,
                        ps.wild,
                        guesser,
                        oot_seat,
                    );
                    losses[loser as usize] += rem_prob * oot_probs[0];
                }
                rem_prob *= oot_probs[1];
            }

            if rem_prob > 0.0 {
                rec(game, query, deal, mask | (1u32 << b), rem_prob, losses);
            }
        }
    }

    for deal in &game.deals {
        rec(game, &query, &deal.hands[..p], 0, deal.prob, &mut losses);
    }
    losses
}

struct AlwaysCallLowestOpenPolicy;

impl Policy for AlwaysCallLowestOpenPolicy {
    fn action_probs(
        &self,
        _rules: &Rules,
        pub_state: &PubState,
        _seat: u8,
        _hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) {
        out_probs.fill(0.0);
        if pub_state.standing.is_none() {
            // Open with BidId(0).
            out_probs[0] = 1.0;
        } else if actions.contains(&Action::Pass) {
            // OOT passes.
            let idx = actions.iter().position(|&a| a == Action::Pass).unwrap();
            out_probs[idx] = 1.0;
        } else {
            // Next always calls.
            let idx = actions.iter().position(|&a| a == Action::Call).unwrap();
            out_probs[idx] = 1.0;
        }
    }
}

struct AlwaysMinRaisePolicy;

impl Policy for AlwaysMinRaisePolicy {
    fn action_probs(
        &self,
        _rules: &Rules,
        pub_state: &PubState,
        _seat: u8,
        _hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) {
        out_probs.fill(0.0);
        if pub_state.standing.is_none() {
            out_probs[0] = 1.0;
        } else if actions.contains(&Action::Pass) {
            let idx = actions.iter().position(|&a| a == Action::Pass).unwrap();
            out_probs[idx] = 1.0;
        } else if actions.len() >= 2 {
            // Minimum legal raise is index 1 (right after Call).
            out_probs[1] = 1.0;
        } else {
            // Forced Call on top bid.
            out_probs[0] = 1.0;
        }
    }
}

struct MixedDummyPolicy;

impl Policy for MixedDummyPolicy {
    fn action_probs(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        hand: HandId,
        _actions: &[Action],
        out_probs: &mut [f64],
    ) {
        // Deterministic hand- and state-dependent non-uniform mixture.
        let seed_base = (hand.0 as usize + 1) * 7
            + (seat as usize + 1) * 13
            + (pub_state.n_bids as usize + 1) * 19
            + rules.p as usize;
        let mut sum = 0.0;
        for (i, slot) in out_probs.iter_mut().enumerate() {
            let w = (((seed_base + i * 31) % 17) + 1) as f64;
            *slot = w;
            sum += w;
        }
        for slot in out_probs.iter_mut() {
            *slot /= sum;
        }
    }
}

#[test]
fn tiny_t2_tree_invariants_and_cfr_plus_matches_lp() {
    let game = ExactGame::new(Rules::tiny_t2());
    assert_eq!(game.num_players(), 2);
    assert_eq!(game.num_bids(), 12);
    assert_eq!(game.num_hands(), 6);
    assert_eq!(game.deals.len(), 36);
    assert_eq!(game.bid_nodes.len(), 4096);
    assert_eq!(game.num_decision_nodes(), 4096);
    assert_eq!(game.num_infosets(), 4096 * 6);

    // Total deal probability == 1.0.
    let deal_prob_sum: f64 = game.deals.iter().map(|d| d.prob).sum();
    assert!(
        (deal_prob_sum - 1.0).abs() < 1e-14,
        "deal prob sum = {}",
        deal_prob_sum
    );

    // Every terminal has exact payoff sum -1 (verified across all deals and all non-zero masks).
    for mask in 1..game.bid_nodes.len() {
        let ps = &game.bid_nodes[mask].pub_state;
        let standing = ps.standing.unwrap();
        let guesser = ps.guesser;
        let caller = ps.next_seat(&game.rules);
        for deal in &game.deals {
            let loser = resolve_call(
                &game.rules,
                &game.hand_table,
                &deal.hands[..2],
                standing,
                ps.wild,
                guesser,
                caller,
            );
            let mut payoff_sum = 0.0;
            for seat in 0..2u8 {
                if seat == loser {
                    payoff_sum -= 1.0;
                }
            }
            assert_eq!(payoff_sum, -1.0);
        }
    }

    // Uniform strategy matches independent brute-force evaluation.
    let uniform = ExactStrategy::uniform(&game);
    let fast_uniform = eval_seat_losses(&game, &uniform);
    let bf_uniform = brute_force_eval_strategy(&game, &uniform);
    for s in 0..2 {
        assert!((fast_uniform[s] - bf_uniform[s]).abs() < 1e-13);
    }

    // Solve with exact CFR+ and check convergence against LP ground truth.
    let (res, history) = solve_cfr_plus_with_history(&game, 800, 200);
    assert_eq!(history.len(), 4);
    assert!(
        history.last().unwrap().nash_conv < history.first().unwrap().nash_conv,
        "NashConv should decrease across CFR+ iterations"
    );

    let loss_sum: f64 = res.seat_losses.iter().sum();
    assert!(
        (loss_sum - 1.0).abs() < 1e-12,
        "T2 loss sum = {}",
        loss_sum
    );
    for &g in &res.exact_br_gains {
        assert!(g >= -1e-12, "negative BR gain {}", g);
    }

    // Cross-check CFR+ strategy loss against independent brute-force deal enumeration.
    let bf_cfr = brute_force_eval_strategy(&game, &res.strategy);
    for (s, &bf_val) in bf_cfr.iter().enumerate() {
        assert!(
            (res.seat_losses[s] - bf_val).abs() < 1e-12,
            "seat {} mismatch: fast={} bf={}",
            s,
            res.seat_losses[s],
            bf_val
        );
    }

    // Verify computed pure BR strategies achieve exact `br_losses`.
    for s in 0..2 {
        let (br_loss, br_strat) = compute_best_response_strategy(&game, &res.strategy, s);
        let direct_loss = eval_seat_loss(&game, &br_strat, s);
        assert!(
            (br_loss - direct_loss).abs() < 1e-12,
            "seat {} BR loss mismatch: {} vs {}",
            s,
            br_loss,
            direct_loss
        );
        assert!((br_loss - res.br_losses[s]).abs() < 1e-12);
    }

    println!(
        "Tiny T2 CFR+ (800 iters): p0_loss={:.8} (LP={:.8}, diff={:.2e}), p1_loss={:.8}, nash_conv={:.2e}",
        res.seat_losses[0],
        TINY_T2_LP_P0_LOSS,
        (res.seat_losses[0] - TINY_T2_LP_P0_LOSS).abs(),
        res.seat_losses[1],
        res.nash_conv
    );

    assert!(
        res.nash_conv < 1e-4,
        "Tiny T2 NashConv {} >= 1e-4",
        res.nash_conv
    );
    assert!(
        (res.seat_losses[0] - TINY_T2_LP_P0_LOSS).abs() < 1e-4,
        "T2 p0_loss {} differs from LP {} by {}",
        res.seat_losses[0],
        TINY_T2_LP_P0_LOSS,
        (res.seat_losses[0] - TINY_T2_LP_P0_LOSS).abs()
    );
    assert!(
        (res.seat_losses[1] - TINY_T2_LP_P1_LOSS).abs() < 1e-4,
        "T2 p1_loss {} differs from LP {} by {}",
        res.seat_losses[1],
        TINY_T2_LP_P1_LOSS,
        (res.seat_losses[1] - TINY_T2_LP_P1_LOSS).abs()
    );
}

#[test]
fn tiny_t3_opencw_and_nextonly_cfr_plus_convergence() {
    let game_open = ExactGame::new(Rules::tiny_t3(CallModel::OpenCw));
    let game_next = ExactGame::new(Rules::tiny_t3(CallModel::NextOnly));

    assert_eq!(game_open.num_players(), 3);
    assert_eq!(game_open.num_bids(), 9);
    assert_eq!(game_open.num_hands(), 6);
    assert_eq!(game_open.deals.len(), 216);
    assert_eq!(game_open.bid_nodes.len(), 512);
    // 1 opener + 511 next + 255 non-top OOT = 767 public decision nodes.
    assert_eq!(game_open.num_decision_nodes(), 767);
    assert_eq!(game_next.num_decision_nodes(), 512);

    let deal_sum: f64 = game_open.deals.iter().map(|d| d.prob).sum();
    assert!((deal_sum - 1.0).abs() < 1e-14);

    let res_open = solve_cfr_plus_detailed(&game_open, 1500);
    let res_next = solve_cfr_plus_detailed(&game_next, 1500);

    for (label, game, res) in [
        ("OpenCw", &game_open, &res_open),
        ("NextOnly", &game_next, &res_next),
    ] {
        let sum_l: f64 = res.seat_losses.iter().sum();
        assert!(
            (sum_l - 1.0).abs() < 1e-12,
            "T3 {} loss sum = {}",
            label,
            sum_l
        );
        for (s, &g) in res.exact_br_gains.iter().enumerate() {
            assert!(g >= -1e-12, "T3 {} seat {} negative BR gain {}", label, s, g);
        }

        // Cross-check fast factored evaluation against independent brute-force deal enumeration.
        let bf_losses = brute_force_eval_strategy(game, &res.strategy);
        for (s, &bf_val) in bf_losses.iter().enumerate() {
            assert!(
                (res.seat_losses[s] - bf_val).abs() < 1e-12,
                "T3 {} seat {} fast={} bf={}",
                label,
                s,
                res.seat_losses[s],
                bf_val
            );
            let (br_loss, br_strat) = compute_best_response_strategy(game, &res.strategy, s);
            let bf_br = brute_force_eval_strategy(game, &br_strat)[s];
            assert!(
                (br_loss - bf_br).abs() < 1e-12,
                "T3 {} seat {} BR fast={} bf={}",
                label,
                s,
                br_loss,
                bf_br
            );
        }

        let (next_rate, oot_rate) = eval_call_rates(game, &res.strategy);
        assert!(
            (next_rate + oot_rate - 1.0).abs() < 1e-12,
            "T3 {} call rates sum = {}",
            label,
            next_rate + oot_rate
        );
        if game.rules.call_model == CallModel::NextOnly {
            assert_eq!(oot_rate, 0.0);
        }

        println!(
            "Tiny T3 {} (1500 iters): losses=[{:.6}, {:.6}, {:.6}], br_gains=[{:.2e}, {:.2e}, {:.2e}], nash_conv={:.2e}, next_call={:.6}, oot_call={:.6}",
            label,
            res.seat_losses[0],
            res.seat_losses[1],
            res.seat_losses[2],
            res.exact_br_gains[0],
            res.exact_br_gains[1],
            res.exact_br_gains[2],
            res.nash_conv,
            next_rate,
            oot_rate
        );

        assert!(
            res.nash_conv < 1e-3,
            "Tiny T3 {} NashConv {} >= 1e-3",
            label,
            res.nash_conv
        );
    }

    // Verify OOT calling is genuinely exercised under OpenCw and shifts seat losses.
    let (_, oot_rate_open) = eval_call_rates(&game_open, &res_open.strategy);
    let max_seat_shift = (0..3)
        .map(|s| (res_open.seat_losses[s] - res_next.seat_losses[s]).abs())
        .fold(0.0f64, f64::max);
    println!(
        "T3 OpenCw vs NextOnly: oot_rate_open={:.6}, max_seat_shift={:.6}",
        oot_rate_open, max_seat_shift
    );
    assert!(
        oot_rate_open > 0.0 || max_seat_shift > 0.0,
        "Expected OpenCw to exhibit OOT calling or shift seat losses vs NextOnly"
    );
}

#[test]
fn exact_br_sanity_on_suboptimal_policies() {
    let t2 = ExactGame::new(Rules::tiny_t2());

    // Policy 1: Seat 0 always opens 1x2, Next always calls.
    // Analytically: 1x2 fails iff all 4 dice are 3s -> prob (1/3)^4 = 1/81.
    // So L_0 = 1/81, L_1 = 80/81.
    // Against seat 0 always calling any raise, EVERY 2d3 hand of seat 1 has a guaranteed-true raise
    // above 1x2 (2x1, 2x3, 2x2, or 1x3), so BR_1 = 0.0 and br_gains[1] = 80/81!
    let strat_call = exact_strategy_from_policy(&t2, &AlwaysCallLowestOpenPolicy);
    let eval_call = eval_exact_strategy(&t2, &strat_call);
    assert!((eval_call.seat_losses[0] - 1.0 / 81.0).abs() < 1e-13);
    assert!((eval_call.seat_losses[1] - 80.0 / 81.0).abs() < 1e-13);
    assert!(
        eval_call.br_losses[1].abs() < 1e-13,
        "Expected BR_1 == 0.0, got {}",
        eval_call.br_losses[1]
    );
    assert!((eval_call.br_gains[1] - 80.0 / 81.0).abs() < 1e-13);
    // Seat 0's BR against seat 1 always calling: with (0,2,0) (two 3s), opening 1x3 or 2x3 is
    // guaranteed true (0 loss), and with any other hand 1x2 is already guaranteed true (0 loss)!
    // So BR_0 = 0.0 and br_gains[0] = 1/81!
    assert!(
        eval_call.br_losses[0].abs() < 1e-13,
        "Expected BR_0 == 0.0, got {}",
        eval_call.br_losses[0]
    );
    assert!((eval_call.br_gains[0] - 1.0 / 81.0).abs() < 1e-13);
    assert!((eval_call.nash_conv - 1.0).abs() < 1e-13);

    // Policy 2: Always min-raise until forced call on top bid (4x1).
    let strat_raise = exact_strategy_from_policy(&t2, &AlwaysMinRaisePolicy);
    let eval_raise = eval_exact_strategy(&t2, &strat_raise);
    let bf_raise = brute_force_eval_strategy(&t2, &strat_raise);
    assert!((eval_raise.seat_losses[0] - bf_raise[0]).abs() < 1e-13);
    assert!((eval_raise.seat_losses[1] - bf_raise[1]).abs() < 1e-13);
    // 12 bids total: bid 0 (S0), 1 (S1), ..., 11 = 4x1 (S1), then S0 forced to call 4x1.
    // 4x1 is true iff all 4 dice are 1 -> prob 1/81 (S0 loses 1/81, S1 loses 80/81).
    assert!((eval_raise.seat_losses[0] - 1.0 / 81.0).abs() < 1e-13);
    assert!((eval_raise.seat_losses[1] - 80.0 / 81.0).abs() < 1e-13);
    assert!(eval_raise.br_gains[1] > 0.5);
}

#[test]
fn policy_conversion_and_seat_against_exact_agree_with_brute_force() {
    for rules in [
        Rules::tiny_t2(),
        Rules::tiny_t3(CallModel::NextOnly),
        Rules::tiny_t3(CallModel::OpenCw),
        // Also test P = 4 with 2 OOT roles (1 die, 2 faces -> 4 dice total, open_min=2 -> 6 bids).
        Rules::new(4, 1, 2, 2, CallModel::OpenCw),
    ] {
        let game = ExactGame::new(rules);
        let strat = exact_strategy_from_policy(&game, &MixedDummyPolicy);
        let fast = eval_seat_losses(&game, &strat);
        let bf = brute_force_eval_strategy(&game, &strat);

        let sum: f64 = fast.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        for s in 0..game.num_players() {
            assert!(
                (fast[s] - bf[s]).abs() < 1e-12,
                "rules={:?} seat={} fast={} bf={}",
                rules,
                s,
                fast[s],
                bf[s]
            );
        }

        // Check eval_seat_policy_against_exact with seat playing AlwaysCallLowestOpenPolicy
        // against opponents playing MixedDummyPolicy.
        for s in 0..game.num_players() {
            let fast_s = eval_seat_policy_against_exact(
                &game,
                s,
                &AlwaysCallLowestOpenPolicy,
                &MixedDummyPolicy,
            );
            let bf_s = brute_force_eval_policies(
                &game,
                s,
                &AlwaysCallLowestOpenPolicy,
                &MixedDummyPolicy,
            )[s];
            assert!(
                (fast_s - bf_s).abs() < 1e-12,
                "rules={:?} seat={} against fast={} bf={}",
                rules,
                s,
                fast_s,
                bf_s
            );
        }

        // Verify pure BR strategy matches eval_seat_best_response even with P=4 OpenCw (2 OOT roles).
        let eval = eval_exact_strategy(&game, &strat);
        for s in 0..game.num_players() {
            let (br_l, br_strat) = compute_best_response_strategy(&game, &strat, s);
            let bf_br = brute_force_eval_strategy(&game, &br_strat)[s];
            assert!((br_l - eval.br_losses[s]).abs() < 1e-12);
            assert!(
                (br_l - bf_br).abs() < 1e-12,
                "rules={:?} seat={} BR fast={} bf={}",
                rules,
                s,
                br_l,
                bf_br
            );
            assert!(eval.br_gains[s] >= -1e-12);
        }
    }

    // Verify 0-iteration CFR+ returns uniform strategy cleanly.
    let g = ExactGame::new(Rules::tiny_t3(CallModel::OpenCw));
    let s0 = solve_cfr_plus(&g, 0);
    assert_eq!(s0, ExactStrategy::uniform(&g));
}
