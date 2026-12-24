use ld_core::{HandId, Policy};
use serde::{Deserialize, Serialize};

use crate::cfr_plus::ExactStrategy;
use crate::tree::{ExactGame, MAX_EXACT_BIDS, MAX_EXACT_HANDS, MAX_EXACT_SEATS};

/// Exact evaluation result for a strategy profile on an `ExactGame`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExactEvalResult {
    /// Exact expected loss probability `L_s` for each seat `s in 0..P` (`sum == 1.0`).
    pub seat_losses: Vec<f64>,
    /// Exact expected loss probability `BR_s` when seat `s` unilaterally plays its exact best response.
    pub br_losses: Vec<f64>,
    /// Exact unilateral best-response gain `L_s - BR_s >= 0` for each seat `s in 0..P`.
    pub br_gains: Vec<f64>,
    /// Exact NashConv = `sum_s br_gains[s]`.
    pub nash_conv: f64,
}

#[inline]
fn sigma_at(game: &ExactGame, strat: &ExactStrategy, node_id: usize, hand: usize, action_idx: usize) -> f64 {
    let node = &game.decision_nodes[node_id];
    let k = node.actions.len();
    strat.raw_probs()[node.prob_offset + hand * k + action_idx]
}

#[derive(Copy, Clone)]
struct EvalCtx<'a> {
    game: &'a ExactGame,
    strat: &'a ExactStrategy,
    tr: usize,
    best_response: bool,
}

fn traverse_eval_or_br(
    ctx: EvalCtx<'_>,
    mask: u32,
    opp_reach: &mut [[f64; MAX_EXACT_HANDS]; MAX_EXACT_SEATS],
    mut br_out: Option<&mut ExactStrategy>,
    out_cfv: &mut [f64; MAX_EXACT_HANDS],
) {
    let game = ctx.game;
    let strat = ctx.strat;
    let tr = ctx.tr;
    let best_response = ctx.best_response;
    let num_hands = game.num_hands();
    let bid_node = &game.bid_nodes[mask as usize];

    if mask == 0 {
        let open_node_id = bid_node.primary_node_id;
        let num_bids = game.num_bids();
        if tr == 0 {
            let mut action_cfvs = [[0.0f64; MAX_EXACT_HANDS]; MAX_EXACT_BIDS];
            for (b, cfv_b) in action_cfvs.iter_mut().enumerate().take(num_bids) {
                traverse_eval_or_br(ctx, 1u32 << b, opp_reach, br_out.as_deref_mut(), cfv_b);
            }
            combine_tr_node(
                game,
                strat,
                open_node_id,
                best_response,
                &action_cfvs[..num_bids],
                br_out,
                out_cfv,
            );
        } else {
            out_cfv[..num_hands].fill(0.0);
            let orig_0 = opp_reach[0];
            let mut child_cfv = [0.0f64; MAX_EXACT_HANDS];
            for b in 0..num_bids {
                for (h, slot) in opp_reach[0].iter_mut().enumerate().take(num_hands) {
                    *slot = orig_0[h] * sigma_at(game, strat, open_node_id, h, b);
                }
                traverse_eval_or_br(
                    ctx,
                    1u32 << b,
                    opp_reach,
                    br_out.as_deref_mut(),
                    &mut child_cfv,
                );
                for h in 0..num_hands {
                    out_cfv[h] += child_cfv[h];
                }
            }
            opp_reach[0] = orig_0;
        }
        return;
    }

    let pub_state = &bid_node.pub_state;
    let standing = pub_state.standing.expect("non-zero mask has standing bid");
    let standing_idx = standing.0 as usize;
    let guesser = pub_state.guesser;
    let next_seat = pub_state.next_seat(&game.rules) as usize;
    let next_node_id = bid_node.primary_node_id;
    let num_raises = game.num_bids() - 1 - standing_idx;
    let oot_nodes = &bid_node.oot_node_ids;

    if tr == next_seat {
        let mut action_cfvs = [[0.0f64; MAX_EXACT_HANDS]; MAX_EXACT_BIDS + 1];
        game.terminal_cfv(pub_state, next_seat as u8, tr, opp_reach, &mut action_cfvs[0]);

        if num_raises > 0 {
            let mut saved_oot = [[0.0f64; MAX_EXACT_HANDS]; MAX_EXACT_SEATS];
            for (idx, &oot_id) in oot_nodes.iter().enumerate() {
                let s_oot = game.decision_nodes[oot_id].seat as usize;
                saved_oot[idx] = opp_reach[s_oot];
                for (h, slot) in opp_reach[s_oot].iter_mut().enumerate().take(num_hands) {
                    *slot *= sigma_at(game, strat, oot_id, h, 1);
                }
            }

            for j in 0..num_raises {
                let b = standing_idx + 1 + j;
                traverse_eval_or_br(
                    ctx,
                    mask | (1u32 << b),
                    opp_reach,
                    br_out.as_deref_mut(),
                    &mut action_cfvs[1 + j],
                );
            }

            for (idx, &oot_id) in oot_nodes.iter().enumerate() {
                let s_oot = game.decision_nodes[oot_id].seat as usize;
                opp_reach[s_oot] = saved_oot[idx];
            }
        }

        combine_tr_node(
            game,
            strat,
            next_node_id,
            best_response,
            &action_cfvs[..=num_raises],
            br_out,
            out_cfv,
        );
        return;
    }

    if let Some(oot_idx) = oot_nodes
        .iter()
        .position(|&oot_id| game.decision_nodes[oot_id].seat as usize == tr)
    {
        let oot_node_id = oot_nodes[oot_idx];
        let orig_next = opp_reach[next_seat];
        let mut saved_oot = [[0.0f64; MAX_EXACT_HANDS]; MAX_EXACT_SEATS];
        for (k, &oid) in oot_nodes.iter().enumerate() {
            if k != oot_idx {
                let s_k = game.decision_nodes[oid].seat as usize;
                saved_oot[k] = opp_reach[s_k];
            }
        }

        let mut next_any_raise = [0.0f64; MAX_EXACT_HANDS];
        for j in 0..num_raises {
            for (h, slot) in next_any_raise.iter_mut().enumerate().take(num_hands) {
                *slot += orig_next[h] * sigma_at(game, strat, next_node_id, h, 1 + j);
            }
        }

        for &oid in &oot_nodes[..oot_idx] {
            let s_k = game.decision_nodes[oid].seat as usize;
            for (h, slot) in opp_reach[s_k].iter_mut().enumerate().take(num_hands) {
                *slot *= sigma_at(game, strat, oid, h, 1);
            }
        }

        let mut action_cfvs = [[0.0f64; MAX_EXACT_HANDS]; 2];
        opp_reach[next_seat] = next_any_raise;
        game.terminal_cfv(pub_state, tr as u8, tr, opp_reach, &mut action_cfvs[0]);

        for &oid in &oot_nodes[oot_idx + 1..] {
            let s_k = game.decision_nodes[oid].seat as usize;
            for (h, slot) in opp_reach[s_k].iter_mut().enumerate().take(num_hands) {
                *slot *= sigma_at(game, strat, oid, h, 1);
            }
        }

        let mut child_cfv = [0.0f64; MAX_EXACT_HANDS];
        for j in 0..num_raises {
            let b = standing_idx + 1 + j;
            for (h, slot) in opp_reach[next_seat].iter_mut().enumerate().take(num_hands) {
                *slot = orig_next[h] * sigma_at(game, strat, next_node_id, h, 1 + j);
            }
            traverse_eval_or_br(
                ctx,
                mask | (1u32 << b),
                opp_reach,
                br_out.as_deref_mut(),
                &mut child_cfv,
            );
            for h in 0..num_hands {
                action_cfvs[1][h] += child_cfv[h];
            }
        }

        opp_reach[next_seat] = orig_next;
        for (k, &oid) in oot_nodes.iter().enumerate() {
            if k != oot_idx {
                let s_k = game.decision_nodes[oid].seat as usize;
                opp_reach[s_k] = saved_oot[k];
            }
        }

        combine_tr_node(
            game,
            strat,
            oot_node_id,
            best_response,
            &action_cfvs,
            br_out,
            out_cfv,
        );
        return;
    }

    out_cfv[..num_hands].fill(0.0);
    let orig_next = opp_reach[next_seat];
    let mut tmp_cfv = [0.0f64; MAX_EXACT_HANDS];

    if tr == guesser as usize {
        for (h, slot) in opp_reach[next_seat].iter_mut().enumerate().take(num_hands) {
            *slot = orig_next[h] * sigma_at(game, strat, next_node_id, h, 0);
        }
        game.terminal_cfv(pub_state, next_seat as u8, tr, opp_reach, &mut tmp_cfv);
        for h in 0..num_hands {
            out_cfv[h] += tmp_cfv[h];
        }
    }

    if num_raises > 0 {
        let mut saved_oot = [[0.0f64; MAX_EXACT_HANDS]; MAX_EXACT_SEATS];
        for (k, &oid) in oot_nodes.iter().enumerate() {
            let s_k = game.decision_nodes[oid].seat as usize;
            saved_oot[k] = opp_reach[s_k];
        }

        if !oot_nodes.is_empty() {
            let mut next_any_raise = [0.0f64; MAX_EXACT_HANDS];
            for j in 0..num_raises {
                for (h, slot) in next_any_raise.iter_mut().enumerate().take(num_hands) {
                    *slot += orig_next[h] * sigma_at(game, strat, next_node_id, h, 1 + j);
                }
            }
            opp_reach[next_seat] = next_any_raise;

            for (k, &oid) in oot_nodes.iter().enumerate() {
                let s_k = game.decision_nodes[oid].seat as usize;
                if tr == guesser as usize {
                    for (h, slot) in opp_reach[s_k].iter_mut().enumerate().take(num_hands) {
                        *slot = saved_oot[k][h] * sigma_at(game, strat, oid, h, 0);
                    }
                    game.terminal_cfv(pub_state, s_k as u8, tr, opp_reach, &mut tmp_cfv);
                    for h in 0..num_hands {
                        out_cfv[h] += tmp_cfv[h];
                    }
                }
                for (h, slot) in opp_reach[s_k].iter_mut().enumerate().take(num_hands) {
                    *slot = saved_oot[k][h] * sigma_at(game, strat, oid, h, 1);
                }
            }
        }

        for j in 0..num_raises {
            let b = standing_idx + 1 + j;
            for (h, slot) in opp_reach[next_seat].iter_mut().enumerate().take(num_hands) {
                *slot = orig_next[h] * sigma_at(game, strat, next_node_id, h, 1 + j);
            }
            traverse_eval_or_br(
                ctx,
                mask | (1u32 << b),
                opp_reach,
                br_out.as_deref_mut(),
                &mut tmp_cfv,
            );
            for h in 0..num_hands {
                out_cfv[h] += tmp_cfv[h];
            }
        }

        for (k, &oid) in oot_nodes.iter().enumerate() {
            let s_k = game.decision_nodes[oid].seat as usize;
            opp_reach[s_k] = saved_oot[k];
        }
    }

    opp_reach[next_seat] = orig_next;
}

#[inline]
fn combine_tr_node(
    game: &ExactGame,
    strat: &ExactStrategy,
    node_id: usize,
    best_response: bool,
    action_cfvs: &[[f64; MAX_EXACT_HANDS]],
    mut br_out: Option<&mut ExactStrategy>,
    out_cfv: &mut [f64; MAX_EXACT_HANDS],
) {
    let num_hands = game.num_hands();
    let k = action_cfvs.len();

    if best_response {
        for (h, out_h) in out_cfv.iter_mut().enumerate().take(num_hands) {
            let mut best_a = 0usize;
            let mut best_v = action_cfvs[0][h];
            for (a, cfv_a) in action_cfvs.iter().enumerate().skip(1) {
                if cfv_a[h] > best_v {
                    best_v = cfv_a[h];
                    best_a = a;
                }
            }
            *out_h = best_v;
            if let Some(ref mut br_strat) = br_out {
                let dst = br_strat.probs_slice_mut(game, node_id, HandId(h as u8));
                dst.fill(0.0);
                dst[best_a] = 1.0;
            }
        }
    } else {
        for (h, out_h) in out_cfv.iter_mut().enumerate().take(num_hands) {
            let probs = strat.probs_slice(game, node_id, HandId(h as u8));
            let mut val = 0.0;
            for a in 0..k {
                val += probs[a] * action_cfvs[a][h];
            }
            *out_h = val;
        }
    }
}

/// Computes the exact expected loss probability `L_seat` for a single `seat` under `strat`.
pub fn eval_seat_loss(game: &ExactGame, strat: &ExactStrategy, seat: usize) -> f64 {
    assert!(seat < game.num_players());
    let p = game.num_players();
    let num_hands = game.num_hands();
    let mut opp_reach = [[0.0f64; MAX_EXACT_HANDS]; MAX_EXACT_SEATS];
    for row in opp_reach.iter_mut().take(p) {
        row[..num_hands].copy_from_slice(&game.hand_probs);
    }
    let mut root_cfv = [0.0f64; MAX_EXACT_HANDS];
    let ctx = EvalCtx {
        game,
        strat,
        tr: seat,
        best_response: false,
    };
    traverse_eval_or_br(ctx, 0, &mut opp_reach, None, &mut root_cfv);

    let ev: f64 = (0..num_hands)
        .map(|h| game.hand_probs[h] * root_cfv[h])
        .sum();
    -ev
}

/// Computes the exact expected loss probability vector `L[0..P]` under `strat`.
pub fn eval_seat_losses(game: &ExactGame, strat: &ExactStrategy) -> Vec<f64> {
    (0..game.num_players())
        .map(|s| eval_seat_loss(game, strat, s))
        .collect()
}

/// Computes the exact unilateral best-response loss `BR_seat` for `seat` against `strat`.
pub fn eval_seat_best_response(game: &ExactGame, strat: &ExactStrategy, seat: usize) -> f64 {
    compute_seat_best_response(game, strat, seat, false).0
}

/// Computes the exact unilateral best-response loss `BR_seat` and returns a combined `ExactStrategy`
/// where `seat` plays its exact pure best response and all other seats play `strat`.
pub fn compute_best_response_strategy(
    game: &ExactGame,
    strat: &ExactStrategy,
    seat: usize,
) -> (f64, ExactStrategy) {
    let (br_loss, br_strat) = compute_seat_best_response(game, strat, seat, true);
    (br_loss, br_strat.expect("BR strategy requested"))
}

fn compute_seat_best_response(
    game: &ExactGame,
    strat: &ExactStrategy,
    seat: usize,
    record_strategy: bool,
) -> (f64, Option<ExactStrategy>) {
    assert!(seat < game.num_players());
    let p = game.num_players();
    let num_hands = game.num_hands();
    let mut opp_reach = [[0.0f64; MAX_EXACT_HANDS]; MAX_EXACT_SEATS];
    for row in opp_reach.iter_mut().take(p) {
        row[..num_hands].copy_from_slice(&game.hand_probs);
    }
    let mut br_strat = if record_strategy {
        Some(strat.clone())
    } else {
        None
    };
    let mut root_cfv = [0.0f64; MAX_EXACT_HANDS];
    let ctx = EvalCtx {
        game,
        strat,
        tr: seat,
        best_response: true,
    };
    traverse_eval_or_br(ctx, 0, &mut opp_reach, br_strat.as_mut(), &mut root_cfv);

    let ev: f64 = (0..num_hands)
        .map(|h| game.hand_probs[h] * root_cfv[h])
        .sum();
    (-ev, br_strat)
}

/// Computes exact seat losses, exact unilateral best-response losses, BR gains, and NashConv.
pub fn eval_exact_strategy(game: &ExactGame, strat: &ExactStrategy) -> ExactEvalResult {
    let p = game.num_players();
    let seat_losses = eval_seat_losses(game, strat);
    let mut br_losses = Vec::with_capacity(p);
    let mut br_gains = Vec::with_capacity(p);
    let mut nash_conv = 0.0;
    for (s, &loss_s) in seat_losses.iter().enumerate() {
        let br_s = eval_seat_best_response(game, strat, s);
        let gain_s = loss_s - br_s;
        br_losses.push(br_s);
        br_gains.push(gain_s);
        nash_conv += gain_s;
    }
    ExactEvalResult {
        seat_losses,
        br_losses,
        br_gains,
        nash_conv,
    }
}

/// Evaluates any `ld_core::Policy` at every exact full-history infoset of `game`.
pub fn exact_strategy_from_policy(game: &ExactGame, policy: &dyn Policy) -> ExactStrategy {
    let num_hands = game.num_hands();
    let mut probs = vec![0.0f64; game.total_strategy_entries];

    for node in &game.decision_nodes {
        let k = node.actions.len();
        for h in 0..num_hands {
            let start = node.prob_offset + h * k;
            let dst = &mut probs[start..start + k];
            policy.action_probs(
                &game.rules,
                &node.pub_state,
                node.seat,
                HandId(h as u8),
                &node.actions,
                dst,
            );
            normalize_probs(dst);
        }
    }

    ExactStrategy::from_raw(game, probs)
}

/// Computes the exact expected loss of `seat` using `seat_policy` against all other seats using `opponents_policy`.
pub fn eval_seat_policy_against_exact(
    game: &ExactGame,
    seat: usize,
    seat_policy: &dyn Policy,
    opponents_policy: &dyn Policy,
) -> f64 {
    assert!(
        seat < game.num_players(),
        "seat {} out of range for p={}",
        seat,
        game.num_players()
    );
    let num_hands = game.num_hands();
    let mut probs = vec![0.0f64; game.total_strategy_entries];

    for node in &game.decision_nodes {
        let k = node.actions.len();
        let pol: &dyn Policy = if node.seat as usize == seat {
            seat_policy
        } else {
            opponents_policy
        };
        for h in 0..num_hands {
            let start = node.prob_offset + h * k;
            let dst = &mut probs[start..start + k];
            pol.action_probs(
                &game.rules,
                &node.pub_state,
                node.seat,
                HandId(h as u8),
                &node.actions,
                dst,
            );
            normalize_probs(dst);
        }
    }

    let combined = ExactStrategy::from_raw(game, probs);
    eval_seat_loss(game, &combined, seat)
}

/// Computes the exact probabilities `(next_call_rate, oot_call_rate)` of a round ending via
/// a Next call vs an out-of-turn (OOT) call under `strat`. Their sum equals `1.0`.
pub fn eval_call_rates(game: &ExactGame, strat: &ExactStrategy) -> (f64, f64) {
    let p = game.num_players();
    let num_hands = game.num_hands();
    let mut reach = [[0.0f64; MAX_EXACT_HANDS]; MAX_EXACT_SEATS];
    for row in reach.iter_mut().take(p) {
        row[..num_hands].copy_from_slice(&game.hand_probs);
    }
    let mut next_calls = 0.0;
    let mut oot_calls = 0.0;
    accumulate_call_rates(game, strat, 0, &mut reach, &mut next_calls, &mut oot_calls);
    (next_calls, oot_calls)
}

#[inline]
fn total_reach_mass(
    p: usize,
    num_hands: usize,
    reach: &[[f64; MAX_EXACT_HANDS]; MAX_EXACT_SEATS],
) -> f64 {
    let mut prod = 1.0;
    for row in reach.iter().take(p) {
        let mut s = 0.0;
        for &v in row.iter().take(num_hands) {
            s += v;
        }
        prod *= s;
    }
    prod
}

fn accumulate_call_rates(
    game: &ExactGame,
    strat: &ExactStrategy,
    mask: u32,
    reach: &mut [[f64; MAX_EXACT_HANDS]; MAX_EXACT_SEATS],
    next_calls: &mut f64,
    oot_calls: &mut f64,
) {
    let p = game.num_players();
    let num_hands = game.num_hands();
    let bid_node = &game.bid_nodes[mask as usize];

    if mask == 0 {
        let open_node_id = bid_node.primary_node_id;
        let orig_0 = reach[0];
        for b in 0..game.num_bids() {
            for h in 0..num_hands {
                reach[0][h] = orig_0[h] * sigma_at(game, strat, open_node_id, h, b);
            }
            accumulate_call_rates(game, strat, 1u32 << b, reach, next_calls, oot_calls);
        }
        reach[0] = orig_0;
        return;
    }

    let pub_state = &bid_node.pub_state;
    let standing_idx = pub_state.standing.expect("non-zero mask has standing bid").0 as usize;
    let next_seat = pub_state.next_seat(&game.rules) as usize;
    let next_node_id = bid_node.primary_node_id;
    let num_raises = game.num_bids() - 1 - standing_idx;
    let oot_nodes = &bid_node.oot_node_ids;

    let orig_next = reach[next_seat];

    // Next calls.
    for h in 0..num_hands {
        reach[next_seat][h] = orig_next[h] * sigma_at(game, strat, next_node_id, h, 0);
    }
    *next_calls += total_reach_mass(p, num_hands, reach);

    if num_raises > 0 {
        let mut saved_oot = [[0.0f64; MAX_EXACT_HANDS]; MAX_EXACT_SEATS];
        for (k, &oid) in oot_nodes.iter().enumerate() {
            let s_k = game.decision_nodes[oid].seat as usize;
            saved_oot[k] = reach[s_k];
        }

        if !oot_nodes.is_empty() {
            let mut next_any_raise = [0.0f64; MAX_EXACT_HANDS];
            for j in 0..num_raises {
                for h in 0..num_hands {
                    next_any_raise[h] +=
                        orig_next[h] * sigma_at(game, strat, next_node_id, h, 1 + j);
                }
            }
            reach[next_seat] = next_any_raise;

            for (k, &oid) in oot_nodes.iter().enumerate() {
                let s_k = game.decision_nodes[oid].seat as usize;
                for h in 0..num_hands {
                    reach[s_k][h] = saved_oot[k][h] * sigma_at(game, strat, oid, h, 0);
                }
                *oot_calls += total_reach_mass(p, num_hands, reach);
                for h in 0..num_hands {
                    reach[s_k][h] = saved_oot[k][h] * sigma_at(game, strat, oid, h, 1);
                }
            }
        }

        for j in 0..num_raises {
            let b = standing_idx + 1 + j;
            for h in 0..num_hands {
                reach[next_seat][h] =
                    orig_next[h] * sigma_at(game, strat, next_node_id, h, 1 + j);
            }
            accumulate_call_rates(
                game,
                strat,
                mask | (1u32 << b),
                reach,
                next_calls,
                oot_calls,
            );
        }

        for (k, &oid) in oot_nodes.iter().enumerate() {
            let s_k = game.decision_nodes[oid].seat as usize;
            reach[s_k] = saved_oot[k];
        }
    }

    reach[next_seat] = orig_next;
}

fn normalize_probs(probs: &mut [f64]) {
    let mut sum = 0.0;
    for &p in probs.iter() {
        assert!(
            p.is_finite() && p >= -1e-12,
            "Policy produced invalid action probability {}",
            p
        );
        if p > 0.0 {
            sum += p;
        }
    }
    assert!(
        sum > 0.0,
        "Policy produced zero-sum probability distribution (len={})",
        probs.len()
    );
    let inv = 1.0 / sum;
    for p in probs.iter_mut() {
        *p = if *p > 0.0 { *p * inv } else { 0.0 };
    }
}
