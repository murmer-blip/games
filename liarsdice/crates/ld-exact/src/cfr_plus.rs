use ld_core::HandId;
use serde::{Deserialize, Serialize};

use crate::exact_br::eval_exact_strategy;
use crate::tree::{ExactGame, MAX_EXACT_BIDS, MAX_EXACT_HANDS, MAX_EXACT_SEATS};

/// Exact behavioral strategy over all perfect-recall infosets `(public_node_id, hand_id)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExactStrategy {
    probs: Vec<f64>,
}

impl ExactStrategy {
    /// Creates the uniform random strategy over all legal actions at every infoset.
    pub fn uniform(game: &ExactGame) -> Self {
        let mut probs = vec![0.0f64; game.total_strategy_entries];
        let num_hands = game.num_hands();
        for node in &game.decision_nodes {
            let k = node.actions.len();
            let u = 1.0 / (k as f64);
            let len = num_hands * k;
            probs[node.prob_offset..node.prob_offset + len].fill(u);
        }
        Self { probs }
    }

    /// Wraps a raw flat probability buffer after validating its length against `game`.
    pub fn from_raw(game: &ExactGame, probs: Vec<f64>) -> Self {
        assert_eq!(
            probs.len(),
            game.total_strategy_entries,
            "ExactStrategy buffer length {} does not match game total_strategy_entries {}",
            probs.len(),
            game.total_strategy_entries
        );
        Self { probs }
    }

    /// Returns the raw flat probability buffer.
    #[inline]
    pub fn raw_probs(&self) -> &[f64] {
        &self.probs
    }

    /// Returns the probability distribution over legal actions at `(node_id, hand)`.
    #[inline]
    pub fn probs_slice(&self, game: &ExactGame, node_id: usize, hand: HandId) -> &[f64] {
        let node = &game.decision_nodes[node_id];
        let k = node.actions.len();
        let start = node.prob_offset + (hand.0 as usize) * k;
        &self.probs[start..start + k]
    }

    /// Returns a mutable slice of action probabilities at `(node_id, hand)`.
    #[inline]
    pub fn probs_slice_mut(&mut self, game: &ExactGame, node_id: usize, hand: HandId) -> &mut [f64] {
        let node = &game.decision_nodes[node_id];
        let k = node.actions.len();
        let start = node.prob_offset + (hand.0 as usize) * k;
        &mut self.probs[start..start + k]
    }
}

/// Convergence checkpoint recorded during `solve_cfr_plus_with_history`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CfrPlusCheckpoint {
    pub iteration: usize,
    pub seat_losses: Vec<f64>,
    pub exact_br_gains: Vec<f64>,
    pub nash_conv: f64,
}

/// Complete output of an exact CFR+ solve, including exact evaluation metrics.
#[derive(Clone, Debug)]
pub struct CfrPlusResult {
    pub strategy: ExactStrategy,
    pub seat_losses: Vec<f64>,
    pub br_losses: Vec<f64>,
    pub exact_br_gains: Vec<f64>,
    pub nash_conv: f64,
    pub iterations: usize,
}

struct CfrPlusState {
    regret_sum: Vec<f64>,
    strategy_sum: Vec<f64>,
    current_sigma: Vec<f64>,
}

#[derive(Copy, Clone)]
struct CfrPassCtx<'a> {
    game: &'a ExactGame,
    tr: usize,
    weight: f64,
}

impl CfrPlusState {
    fn new(game: &ExactGame) -> Self {
        let n = game.total_strategy_entries;
        let current_sigma = ExactStrategy::uniform(game).probs;
        Self {
            regret_sum: vec![0.0; n],
            strategy_sum: vec![0.0; n],
            current_sigma,
        }
    }

    fn extract_average_strategy(&self, game: &ExactGame) -> ExactStrategy {
        let mut probs = vec![0.0; game.total_strategy_entries];
        let num_hands = game.num_hands();
        for node in &game.decision_nodes {
            let k = node.actions.len();
            for h in 0..num_hands {
                let start = node.prob_offset + h * k;
                let sum_slice = &self.strategy_sum[start..start + k];
                let total: f64 = sum_slice.iter().sum();
                let dst = &mut probs[start..start + k];
                if total > 0.0 {
                    for (d, &s) in dst.iter_mut().zip(sum_slice.iter()) {
                        *d = s / total;
                    }
                } else {
                    // Fallback to current regret-matched strategy on unreached infosets.
                    dst.copy_from_slice(&self.current_sigma[start..start + k]);
                }
            }
        }
        ExactStrategy::from_raw(game, probs)
    }

    #[inline]
    fn sigma_at(&self, game: &ExactGame, node_id: usize, hand: usize, action_idx: usize) -> f64 {
        let node = &game.decision_nodes[node_id];
        let k = node.actions.len();
        self.current_sigma[node.prob_offset + hand * k + action_idx]
    }

    #[inline]
    fn update_node(
        &mut self,
        game: &ExactGame,
        node_id: usize,
        weight: f64,
        tr_reach: &[f64; MAX_EXACT_HANDS],
        action_cfvs: &[[f64; MAX_EXACT_HANDS]],
        out_cfv: &mut [f64; MAX_EXACT_HANDS],
    ) {
        let node = &game.decision_nodes[node_id];
        let k = node.actions.len();
        let num_hands = game.num_hands();
        debug_assert_eq!(action_cfvs.len(), k);

        for (h, (&reach_h, out_h)) in tr_reach
            .iter()
            .zip(out_cfv.iter_mut())
            .enumerate()
            .take(num_hands)
        {
            let start = node.prob_offset + h * k;
            let sigma = &mut self.current_sigma[start..start + k];
            let regrets = &mut self.regret_sum[start..start + k];
            let strat_sum = &mut self.strategy_sum[start..start + k];

            let mut node_val = 0.0;
            for (a, &p_a) in sigma.iter().enumerate() {
                node_val += p_a * action_cfvs[a][h];
            }
            *out_h = node_val;

            let reach_w = weight * reach_h;
            let mut pos_sum = 0.0;
            for a in 0..k {
                strat_sum[a] += reach_w * sigma[a];
                let r = regrets[a] + (action_cfvs[a][h] - node_val);
                let r_pos = if r > 0.0 { r } else { 0.0 };
                regrets[a] = r_pos;
                pos_sum += r_pos;
            }

            if pos_sum > 0.0 {
                let inv = 1.0 / pos_sum;
                for a in 0..k {
                    sigma[a] = regrets[a] * inv;
                }
            } else {
                let u = 1.0 / (k as f64);
                sigma.fill(u);
            }
        }
    }

    fn traverse_cfr_plus(
        &mut self,
        ctx: CfrPassCtx<'_>,
        mask: u32,
        opp_reach: &mut [[f64; MAX_EXACT_HANDS]; MAX_EXACT_SEATS],
        tr_reach: &[f64; MAX_EXACT_HANDS],
        out_cfv: &mut [f64; MAX_EXACT_HANDS],
    ) {
        let game = ctx.game;
        let tr = ctx.tr;
        let weight = ctx.weight;
        let num_hands = game.num_hands();
        let bid_node = &game.bid_nodes[mask as usize];

        if mask == 0 {
            let open_node_id = bid_node.primary_node_id;
            let num_bids = game.num_bids();
            if tr == 0 {
                let mut action_cfvs = [[0.0f64; MAX_EXACT_HANDS]; MAX_EXACT_BIDS];
                for (b, cfv_b) in action_cfvs.iter_mut().enumerate().take(num_bids) {
                    let mut child_tr_reach = [0.0f64; MAX_EXACT_HANDS];
                    for (h, slot) in child_tr_reach.iter_mut().enumerate().take(num_hands) {
                        *slot = tr_reach[h] * self.sigma_at(game, open_node_id, h, b);
                    }
                    self.traverse_cfr_plus(ctx, 1u32 << b, opp_reach, &child_tr_reach, cfv_b);
                }
                self.update_node(
                    game,
                    open_node_id,
                    weight,
                    tr_reach,
                    &action_cfvs[..num_bids],
                    out_cfv,
                );
            } else {
                out_cfv[..num_hands].fill(0.0);
                let orig_0 = opp_reach[0];
                let mut child_cfv = [0.0f64; MAX_EXACT_HANDS];
                for b in 0..num_bids {
                    for (h, slot) in opp_reach[0].iter_mut().enumerate().take(num_hands) {
                        *slot = orig_0[h] * self.sigma_at(game, open_node_id, h, b);
                    }
                    self.traverse_cfr_plus(ctx, 1u32 << b, opp_reach, tr_reach, &mut child_cfv);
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
                        *slot *= self.sigma_at(game, oot_id, h, 1);
                    }
                }

                for j in 0..num_raises {
                    let b = standing_idx + 1 + j;
                    let mut child_tr_reach = [0.0f64; MAX_EXACT_HANDS];
                    for (h, slot) in child_tr_reach.iter_mut().enumerate().take(num_hands) {
                        *slot = tr_reach[h] * self.sigma_at(game, next_node_id, h, 1 + j);
                    }
                    self.traverse_cfr_plus(
                        ctx,
                        mask | (1u32 << b),
                        opp_reach,
                        &child_tr_reach,
                        &mut action_cfvs[1 + j],
                    );
                }

                for (idx, &oot_id) in oot_nodes.iter().enumerate() {
                    let s_oot = game.decision_nodes[oot_id].seat as usize;
                    opp_reach[s_oot] = saved_oot[idx];
                }
            }

            self.update_node(
                game,
                next_node_id,
                weight,
                tr_reach,
                &action_cfvs[..=num_raises],
                out_cfv,
            );
            return;
        }

        // Check if traverser `tr` is one of the OOT roles at this mask.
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

            // Total reach of `next` choosing any raise.
            let mut next_any_raise = [0.0f64; MAX_EXACT_HANDS];
            for j in 0..num_raises {
                for (h, slot) in next_any_raise.iter_mut().enumerate().take(num_hands) {
                    *slot += orig_next[h] * self.sigma_at(game, next_node_id, h, 1 + j);
                }
            }

            // Apply Pass probabilities for earlier OOT roles 0..oot_idx.
            for &oid in &oot_nodes[..oot_idx] {
                let s_k = game.decision_nodes[oid].seat as usize;
                for (h, slot) in opp_reach[s_k].iter_mut().enumerate().take(num_hands) {
                    *slot *= self.sigma_at(game, oid, h, 1);
                }
            }

            // Action 0: Call by `tr` at `oot_node_id`.
            let mut action_cfvs = [[0.0f64; MAX_EXACT_HANDS]; 2];
            opp_reach[next_seat] = next_any_raise;
            game.terminal_cfv(pub_state, tr as u8, tr, opp_reach, &mut action_cfvs[0]);

            // Action 1: Pass by `tr` at `oot_node_id`.
            for &oid in &oot_nodes[oot_idx + 1..] {
                let s_k = game.decision_nodes[oid].seat as usize;
                for (h, slot) in opp_reach[s_k].iter_mut().enumerate().take(num_hands) {
                    *slot *= self.sigma_at(game, oid, h, 1);
                }
            }

            let mut child_tr_reach = [0.0f64; MAX_EXACT_HANDS];
            for (h, slot) in child_tr_reach.iter_mut().enumerate().take(num_hands) {
                *slot = tr_reach[h] * self.sigma_at(game, oot_node_id, h, 1);
            }

            let mut child_cfv = [0.0f64; MAX_EXACT_HANDS];
            for j in 0..num_raises {
                let b = standing_idx + 1 + j;
                for (h, slot) in opp_reach[next_seat].iter_mut().enumerate().take(num_hands) {
                    *slot = orig_next[h] * self.sigma_at(game, next_node_id, h, 1 + j);
                }
                self.traverse_cfr_plus(
                    ctx,
                    mask | (1u32 << b),
                    opp_reach,
                    &child_tr_reach,
                    &mut child_cfv,
                );
                for h in 0..num_hands {
                    action_cfvs[1][h] += child_cfv[h];
                }
            }

            // Restore opponent reaches.
            opp_reach[next_seat] = orig_next;
            for (k, &oid) in oot_nodes.iter().enumerate() {
                if k != oot_idx {
                    let s_k = game.decision_nodes[oid].seat as usize;
                    opp_reach[s_k] = saved_oot[k];
                }
            }

            self.update_node(
                game,
                oot_node_id,
                weight,
                tr_reach,
                &action_cfvs,
                out_cfv,
            );
            return;
        }

        // Traverser `tr` does not act at this `mask` (`tr == guesser`, or non-acting seat in `NextOnly`).
        out_cfv[..num_hands].fill(0.0);
        let orig_next = opp_reach[next_seat];
        let mut tmp_cfv = [0.0f64; MAX_EXACT_HANDS];

        // Branch 1: `next` calls (only affects payoff if `tr == guesser`).
        if tr == guesser as usize {
            for (h, slot) in opp_reach[next_seat].iter_mut().enumerate().take(num_hands) {
                *slot = orig_next[h] * self.sigma_at(game, next_node_id, h, 0);
            }
            game.terminal_cfv(pub_state, next_seat as u8, tr, opp_reach, &mut tmp_cfv);
            for h in 0..num_hands {
                out_cfv[h] += tmp_cfv[h];
            }
        }

        // Branch 2: `next` raises.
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
                        *slot += orig_next[h] * self.sigma_at(game, next_node_id, h, 1 + j);
                    }
                }
                opp_reach[next_seat] = next_any_raise;

                for (k, &oid) in oot_nodes.iter().enumerate() {
                    let s_k = game.decision_nodes[oid].seat as usize;
                    if tr == guesser as usize {
                        for (h, slot) in opp_reach[s_k].iter_mut().enumerate().take(num_hands) {
                            *slot = saved_oot[k][h] * self.sigma_at(game, oid, h, 0);
                        }
                        game.terminal_cfv(pub_state, s_k as u8, tr, opp_reach, &mut tmp_cfv);
                        for h in 0..num_hands {
                            out_cfv[h] += tmp_cfv[h];
                        }
                    }
                    for (h, slot) in opp_reach[s_k].iter_mut().enumerate().take(num_hands) {
                        *slot = saved_oot[k][h] * self.sigma_at(game, oid, h, 1);
                    }
                }
            }

            for j in 0..num_raises {
                let b = standing_idx + 1 + j;
                for (h, slot) in opp_reach[next_seat].iter_mut().enumerate().take(num_hands) {
                    *slot = orig_next[h] * self.sigma_at(game, next_node_id, h, 1 + j);
                }
                self.traverse_cfr_plus(
                    ctx,
                    mask | (1u32 << b),
                    opp_reach,
                    tr_reach,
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
}

/// Runs full-tree alternating-updates CFR+ with linear averaging (`weight = t`)
/// and returns the average `ExactStrategy`.
pub fn solve_cfr_plus(game: &ExactGame, iterations: usize) -> ExactStrategy {
    if iterations == 0 {
        return ExactStrategy::uniform(game);
    }

    let mut state = CfrPlusState::new(game);
    run_cfr_plus_steps(game, &mut state, 1, iterations);
    state.extract_average_strategy(game)
}

/// Runs full-tree alternating-updates CFR+ and returns the strategy along with exact evaluation metrics.
pub fn solve_cfr_plus_detailed(game: &ExactGame, iterations: usize) -> CfrPlusResult {
    let strategy = solve_cfr_plus(game, iterations);
    let eval = eval_exact_strategy(game, &strategy);
    CfrPlusResult {
        strategy,
        seat_losses: eval.seat_losses,
        br_losses: eval.br_losses,
        exact_br_gains: eval.br_gains,
        nash_conv: eval.nash_conv,
        iterations,
    }
}

/// Runs full-tree alternating-updates CFR+ and records exact evaluation checkpoints every `eval_every` iterations.
pub fn solve_cfr_plus_with_history(
    game: &ExactGame,
    iterations: usize,
    eval_every: usize,
) -> (CfrPlusResult, Vec<CfrPlusCheckpoint>) {
    assert!(eval_every > 0, "eval_every must be > 0");
    if iterations == 0 {
        let strategy = ExactStrategy::uniform(game);
        let eval = eval_exact_strategy(game, &strategy);
        return (
            CfrPlusResult {
                strategy,
                seat_losses: eval.seat_losses,
                br_losses: eval.br_losses,
                exact_br_gains: eval.br_gains,
                nash_conv: eval.nash_conv,
                iterations: 0,
            },
            Vec::new(),
        );
    }

    let mut state = CfrPlusState::new(game);
    let mut history = Vec::new();
    let mut t = 1usize;
    while t <= iterations {
        let end = (t + eval_every - 1).min(iterations);
        run_cfr_plus_steps(game, &mut state, t, end);
        let strat = state.extract_average_strategy(game);
        let eval = eval_exact_strategy(game, &strat);
        history.push(CfrPlusCheckpoint {
            iteration: end,
            seat_losses: eval.seat_losses,
            exact_br_gains: eval.br_gains,
            nash_conv: eval.nash_conv,
        });
        t = end + 1;
    }

    let strategy = state.extract_average_strategy(game);
    let eval = eval_exact_strategy(game, &strategy);
    let result = CfrPlusResult {
        strategy,
        seat_losses: eval.seat_losses,
        br_losses: eval.br_losses,
        exact_br_gains: eval.br_gains,
        nash_conv: eval.nash_conv,
        iterations,
    };
    (result, history)
}

fn run_cfr_plus_steps(game: &ExactGame, state: &mut CfrPlusState, start_t: usize, end_t: usize) {
    let p = game.num_players();
    let num_hands = game.num_hands();

    let mut base_reach = [[0.0f64; MAX_EXACT_HANDS]; MAX_EXACT_SEATS];
    for seat_row in base_reach.iter_mut().take(p) {
        seat_row[..num_hands].copy_from_slice(&game.hand_probs);
    }
    let mut tr_reach = [0.0f64; MAX_EXACT_HANDS];
    tr_reach[..num_hands].fill(1.0);
    let mut root_cfv = [0.0f64; MAX_EXACT_HANDS];

    for t in start_t..=end_t {
        let weight = t as f64;
        for tr in 0..p {
            let mut opp_reach = base_reach;
            let ctx = CfrPassCtx { game, tr, weight };
            state.traverse_cfr_plus(ctx, 0, &mut opp_reach, &tr_reach, &mut root_cfv);
        }
    }
}
