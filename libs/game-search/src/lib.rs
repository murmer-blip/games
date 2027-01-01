//! Exact perfect-information two-player zero-sum game solver, alpha-beta verifier,
//! exact trap-maximizing policy builder, and exhaustive policy verification engine.
//!
//! Designed for finite, acyclic (DAG), deterministic, two-player zero-sum games
//! (supporting both alternating turns and pass/extra turns) with optional state
//! canonicalization (symmetry reduction).

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use serde::{Deserialize, Serialize};

/// Trait implemented by finite, acyclic, deterministic, two-player zero-sum
/// perfect-information games.
///
/// Turn order is determined dynamically by [`current_player`](Self::current_player):
/// both standard alternating-turn games and pass/extra-turn games (where a child state
/// has the same `current_player` as its parent) are supported.
pub trait PerfectInfoGame {
    type State: Copy + Eq + Hash;
    type Action: Copy + Eq;

    /// Returns the initial game state (typically player `0` to move).
    fn initial_state(&self) -> Self::State;

    /// Returns the player to move (`0` for first player, `1` for second player).
    fn current_player(&self, state: &Self::State) -> u8;

    /// Returns a canonical representative of `state` under the game's symmetry group.
    ///
    /// Implementations overriding this method must preserve:
    /// - idempotence (`canonical_state(canonical_state(s)) == canonical_state(s)`),
    /// - `current_player`,
    /// - `terminal_value`, and
    /// - the multiset of canonical successor states under `legal_actions` / `apply_action`.
    ///
    /// Default implementation is the identity (no symmetry reduction).
    #[inline]
    fn canonical_state(&self, state: &Self::State) -> Self::State {
        *state
    }

    /// Appends all legal actions in `state` to `out`.
    fn legal_actions(&self, state: &Self::State, out: &mut Vec<Self::Action>);

    /// Returns the successor state after applying `action` in `state`.
    fn apply_action(&self, state: &Self::State, action: Self::Action) -> Self::State;

    /// Returns `Some(value)` if `state` is terminal, from the perspective of
    /// `current_player(state)` (positive = win for player to move, `0` = draw,
    /// negative = loss for player to move). Returns `None` for non-terminal states.
    fn terminal_value(&self, state: &Self::State) -> Option<i32>;
}

/// Exact minimax score from the perspective of the player to move.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Score {
    /// Exact game-theoretic value for the player to move (`> 0` win, `0` draw, `< 0` loss).
    pub value: i32,
    /// Plies to terminal under optimal play (minimized when winning, maximized when losing or drawing).
    pub dtm: u16,
}

impl Score {
    /// Returns `true` if `self` is strictly better than `other` for the player to move,
    /// using depth-to-terminal (DTM) tie-breaking (fastest win, slowest loss or draw).
    #[inline]
    pub fn is_better_than(self, other: Self) -> bool {
        if self.value != other.value {
            return self.value > other.value;
        }
        if self.value > 0 {
            self.dtm < other.dtm
        } else {
            self.dtm > other.dtm
        }
    }

    /// Negates a child's score into the parent's perspective and increments ply depth
    /// (for alternating-turn transitions).
    #[inline]
    pub fn lift_from_child(child: Self) -> Self {
        Self::lift_from_child_for_turn(child, false)
    }

    /// Lifts a child's score into the parent's perspective and increments ply depth,
    /// negating `value` only when the player to move changes (`same_player == false`).
    #[inline]
    pub fn lift_from_child_for_turn(child: Self, same_player: bool) -> Self {
        Self {
            value: if same_player {
                child.value
            } else {
                -child.value
            },
            dtm: child.dtm.saturating_add(1),
        }
    }
}

/// Summary statistics for an exact game solve.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SolveStats {
    /// Exact minimax value of the initial state for Player 0.
    pub root_value: i32,
    /// Depth-to-terminal (plies) of the initial state under DTM-optimal play.
    pub root_dtm: u16,
    /// Number of unique canonical states reached during solving.
    pub canonical_states: usize,
    /// Number of canonical non-terminal decision states.
    pub canonical_decision_states: usize,
    /// Number of canonical terminal states.
    pub canonical_terminal_states: usize,
    /// Number of canonical terminal states won by Player 0.
    pub canonical_p0_wins: usize,
    /// Number of canonical terminal states drawn.
    pub canonical_draws: usize,
    /// Number of canonical terminal states won by Player 1.
    pub canonical_p1_wins: usize,
    /// Total recursive nodes expanded (including transposition hits).
    pub nodes_visited: u64,
}

/// Complete exact solution table for a `PerfectInfoGame`.
#[derive(Clone, Debug)]
pub struct ExactSolution<S: Copy + Eq + Hash> {
    pub table: HashMap<S, Score>,
    pub stats: SolveStats,
}

impl<S: Copy + Eq + Hash> ExactSolution<S> {
    /// Looks up the exact `Score` for `state` (automatically canonicalizing it).
    #[inline]
    pub fn score<G>(&self, game: &G, state: &S) -> Option<Score>
    where
        G: PerfectInfoGame<State = S>,
    {
        let canon = game.canonical_state(state);
        self.table.get(&canon).copied()
    }

    /// Returns all value-optimal legal actions in `state` (actions achieving the exact minimax value).
    pub fn optimal_actions<G>(&self, game: &G, state: &S) -> Vec<G::Action>
    where
        G: PerfectInfoGame<State = S>,
    {
        let Some(best) = self.score(game, state) else {
            return Vec::new();
        };
        let cur_player = game.current_player(state);
        let mut actions = Vec::new();
        game.legal_actions(state, &mut actions);
        let mut out = Vec::new();
        for a in actions {
            let next = game.apply_action(state, a);
            if let Some(child) = self.score(game, &next) {
                let same_player = game.current_player(&next) == cur_player;
                let lifted = Score::lift_from_child_for_turn(child, same_player);
                if lifted.value == best.value {
                    out.push(a);
                }
            }
        }
        out
    }

    /// Returns all DTM-optimal legal actions in `state` (fastest win / slowest loss or draw).
    pub fn dtm_optimal_actions<G>(&self, game: &G, state: &S) -> Vec<G::Action>
    where
        G: PerfectInfoGame<State = S>,
    {
        let Some(best) = self.score(game, state) else {
            return Vec::new();
        };
        let cur_player = game.current_player(state);
        let mut actions = Vec::new();
        game.legal_actions(state, &mut actions);
        let mut out = Vec::new();
        for a in actions {
            let next = game.apply_action(state, a);
            if let Some(child) = self.score(game, &next) {
                let same_player = game.current_player(&next) == cur_player;
                if Score::lift_from_child_for_turn(child, same_player) == best {
                    out.push(a);
                }
            }
        }
        out
    }

    /// Checks Bellman optimality consistency across all solved canonical states,
    /// including root presence and canonical-key validity.
    pub fn verify_bellman_consistency<G>(&self, game: &G) -> Result<(), String>
    where
        G: PerfectInfoGame<State = S>,
    {
        let root_canon = game.canonical_state(&game.initial_state());
        if !self.table.contains_key(&root_canon) {
            return Err("root state missing from solution table".to_string());
        }

        let mut actions = Vec::new();
        for (&state, &score) in &self.table {
            if game.canonical_state(&state) != state {
                return Err("non-canonical key stored in solution table".to_string());
            }
            if let Some(tv) = game.terminal_value(&state) {
                if score.value != tv || score.dtm != 0 {
                    return Err(format!(
                        "terminal state mismatch: stored {:?}, expected value={} dtm=0",
                        score, tv
                    ));
                }
                continue;
            }
            actions.clear();
            game.legal_actions(&state, &mut actions);
            if actions.is_empty() {
                return Err("non-terminal state has no legal actions".to_string());
            }
            let cur_player = game.current_player(&state);
            let mut best: Option<Score> = None;
            for &a in &actions {
                let next = game.apply_action(&state, a);
                let Some(child) = self.score(game, &next) else {
                    return Err("child state missing from solution table".to_string());
                };
                let same_player = game.current_player(&next) == cur_player;
                let lifted = Score::lift_from_child_for_turn(child, same_player);
                if best.is_none_or(|b| lifted.is_better_than(b)) {
                    best = Some(lifted);
                }
            }
            if best != Some(score) {
                return Err(format!(
                    "Bellman mismatch: stored {:?}, recomputed {:?}",
                    score, best
                ));
            }
        }
        Ok(())
    }
}

/// Solves `game` completely and exactly via memoized negamax with symmetry canonicalization
/// and depth-to-terminal (DTM) tie-breaking.
pub fn solve_exact<G: PerfectInfoGame>(game: &G) -> ExactSolution<G::State> {
    let mut table: HashMap<G::State, Score> = HashMap::new();
    let mut nodes_visited: u64 = 0;

    let root = game.initial_state();
    let root_score = negamax_memo(game, root, &mut table, &mut nodes_visited);

    let mut canonical_decision_states = 0usize;
    let mut canonical_terminal_states = 0usize;
    let mut canonical_p0_wins = 0usize;
    let mut canonical_draws = 0usize;
    let mut canonical_p1_wins = 0usize;

    for (&state, &score) in &table {
        if game.terminal_value(&state).is_some() {
            canonical_terminal_states += 1;
            let p0_val = if game.current_player(&state) == 0 {
                score.value
            } else {
                -score.value
            };
            if p0_val > 0 {
                canonical_p0_wins += 1;
            } else if p0_val < 0 {
                canonical_p1_wins += 1;
            } else {
                canonical_draws += 1;
            }
        } else {
            canonical_decision_states += 1;
        }
    }

    let stats = SolveStats {
        root_value: root_score.value,
        root_dtm: root_score.dtm,
        canonical_states: table.len(),
        canonical_decision_states,
        canonical_terminal_states,
        canonical_p0_wins,
        canonical_draws,
        canonical_p1_wins,
        nodes_visited,
    };

    ExactSolution { table, stats }
}

fn negamax_memo<G: PerfectInfoGame>(
    game: &G,
    state: G::State,
    table: &mut HashMap<G::State, Score>,
    nodes_visited: &mut u64,
) -> Score {
    *nodes_visited += 1;
    let canon = game.canonical_state(&state);
    if let Some(&cached) = table.get(&canon) {
        return cached;
    }

    if let Some(tv) = game.terminal_value(&canon) {
        let score = Score { value: tv, dtm: 0 };
        table.insert(canon, score);
        return score;
    }

    let mut actions = Vec::new();
    game.legal_actions(&canon, &mut actions);
    assert!(
        !actions.is_empty(),
        "non-terminal state must have at least one legal action"
    );

    let cur_player = game.current_player(&canon);
    let mut best: Option<Score> = None;
    for a in actions {
        let next = game.apply_action(&canon, a);
        let child = negamax_memo(game, next, table, nodes_visited);
        let same_player = game.current_player(&next) == cur_player;
        let lifted = Score::lift_from_child_for_turn(child, same_player);
        if best.is_none_or(|b| lifted.is_better_than(b)) {
            best = Some(lifted);
        }
    }

    let best = best.expect("at least one legal action");
    table.insert(canon, best);
    best
}

/// Independent alpha-beta negamax solver (no transposition table) for cross-checking `solve_exact`.
///
/// Returns `(value_for_mover, nodes_visited)`.
pub fn solve_alphabeta<G: PerfectInfoGame>(game: &G, state: G::State) -> (i32, u64) {
    let mut nodes = 0u64;
    let val = alphabeta_rec(game, state, i32::MIN / 2, i32::MAX / 2, &mut nodes);
    (val, nodes)
}

fn alphabeta_rec<G: PerfectInfoGame>(
    game: &G,
    state: G::State,
    mut alpha: i32,
    beta: i32,
    nodes: &mut u64,
) -> i32 {
    *nodes += 1;
    if let Some(tv) = game.terminal_value(&state) {
        return tv;
    }
    let mut actions = Vec::new();
    game.legal_actions(&state, &mut actions);
    assert!(
        !actions.is_empty(),
        "non-terminal state must have at least one legal action"
    );
    let cur_player = game.current_player(&state);
    let mut best = i32::MIN / 2;
    for a in actions {
        let next = game.apply_action(&state, a);
        let v = if game.current_player(&next) == cur_player {
            alphabeta_rec(game, next, alpha, beta, nodes)
        } else {
            -alphabeta_rec(game, next, -beta, -alpha, nodes)
        };
        if v > best {
            best = v;
        }
        if best > alpha {
            alpha = best;
        }
        if alpha >= beta {
            break;
        }
    }
    best
}

/// Counts all reachable raw (non-canonicalized) states in `game`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RawStateCounts {
    pub total_states: usize,
    pub decision_states: usize,
    pub terminal_states: usize,
    pub p0_wins: usize,
    pub draws: usize,
    pub p1_wins: usize,
}

/// Exhaustively enumerates all reachable raw (non-canonicalized) states from `initial_state`.
pub fn count_raw_states<G: PerfectInfoGame>(game: &G) -> RawStateCounts {
    let mut visited: HashSet<G::State> = HashSet::new();
    let mut stack = vec![game.initial_state()];
    let mut actions = Vec::new();

    let mut decision_states = 0usize;
    let mut terminal_states = 0usize;
    let mut p0_wins = 0usize;
    let mut draws = 0usize;
    let mut p1_wins = 0usize;

    while let Some(s) = stack.pop() {
        if !visited.insert(s) {
            continue;
        }
        if let Some(tv) = game.terminal_value(&s) {
            terminal_states += 1;
            let p0_val = if game.current_player(&s) == 0 {
                tv
            } else {
                -tv
            };
            if p0_val > 0 {
                p0_wins += 1;
            } else if p0_val < 0 {
                p1_wins += 1;
            } else {
                draws += 1;
            }
        } else {
            decision_states += 1;
            actions.clear();
            game.legal_actions(&s, &mut actions);
            for &a in &actions {
                stack.push(game.apply_action(&s, a));
            }
        }
    }

    RawStateCounts {
        total_states: visited.len(),
        decision_states,
        terminal_states,
        p0_wins,
        draws,
        p1_wins,
    }
}

/// Exact analytical outcome probabilities against a stochastic opponent.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutcomeDistribution {
    pub win_prob: f64,
    pub draw_prob: f64,
    pub loss_prob: f64,
    pub expected_value: f64,
}

/// Complete exhaustive verification report for a deterministic policy playing one side (`player`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolicyVerification {
    /// Side played by the policy (`0` = first player, `1` = second player).
    pub player: u8,
    /// Exact game-theoretic value for `player` from the initial state.
    pub optimal_root_value: i32,
    /// Exact worst-case value for `player` against an omniscient best-response adversary.
    pub worst_case_value: i32,
    /// Exact exploitability (`optimal_root_value - worst_case_value`). `0` means unexploitable.
    pub exact_exploitability: i32,
    /// Exact outcome distribution against a uniform-random opponent.
    pub vs_random: OutcomeDistribution,
    /// Exact outcome distribution against an opponent mixing uniformly over all optimal moves.
    pub vs_optimal: OutcomeDistribution,
    /// Number of distinct raw decision states for `player` reachable against any legal opponent.
    pub reachable_decision_states: usize,
    /// Number of reachable decision states where the policy chose a suboptimal (non-minimax) move.
    pub suboptimal_moves: usize,
    /// Number of reachable decision states where the policy chose a non-DTM-optimal move.
    pub non_dtm_optimal_moves: usize,
}

/// Exhaustively verifies a deterministic policy playing side `target_player` (`0` or `1`)
/// across the entire game tree.
///
/// Memoizes on raw (non-canonical) states so policies with arbitrary symmetry-breaking
/// tie-breakers are evaluated 100% accurately, and validates that every action returned by
/// `policy` is legal.
pub fn verify_policy<G, F>(
    game: &G,
    solution: &ExactSolution<G::State>,
    target_player: u8,
    policy: F,
) -> PolicyVerification
where
    G: PerfectInfoGame,
    F: Fn(&G::State) -> G::Action,
{
    assert!(
        target_player <= 1,
        "target_player must be 0 or 1, got {target_player}"
    );
    let root = game.initial_state();
    let root_score = solution
        .score(game, &root)
        .expect("solution must contain root");
    let optimal_root_value = if target_player == game.current_player(&root) {
        root_score.value
    } else {
        -root_score.value
    };

    let mut adv_memo: HashMap<G::State, i32> = HashMap::new();
    let worst_case_value = eval_vs_adversary(game, root, target_player, &policy, &mut adv_memo);

    let mut rand_memo: HashMap<G::State, OutcomeDistribution> = HashMap::new();
    let vs_random = eval_vs_random(game, root, target_player, &policy, &mut rand_memo);

    let mut opt_memo: HashMap<G::State, OutcomeDistribution> = HashMap::new();
    let vs_optimal = eval_vs_optimal(game, solution, root, target_player, &policy, &mut opt_memo);

    let (reachable_decision_states, suboptimal_moves, non_dtm_optimal_moves) =
        audit_reachable_moves(game, solution, root, target_player, &policy);

    PolicyVerification {
        player: target_player,
        optimal_root_value,
        worst_case_value,
        exact_exploitability: optimal_root_value - worst_case_value,
        vs_random,
        vs_optimal,
        reachable_decision_states,
        suboptimal_moves,
        non_dtm_optimal_moves,
    }
}

/// Verifies a unified deterministic policy playing both Player 0 and Player 1.
pub fn verify_policy_both_sides<G, F>(
    game: &G,
    solution: &ExactSolution<G::State>,
    policy: F,
) -> (PolicyVerification, PolicyVerification)
where
    G: PerfectInfoGame,
    F: Fn(&G::State) -> G::Action,
{
    let p0 = verify_policy(game, solution, 0, &policy);
    let p1 = verify_policy(game, solution, 1, &policy);
    (p0, p1)
}

fn terminal_for_player<G: PerfectInfoGame>(
    game: &G,
    state: &G::State,
    target_player: u8,
) -> Option<i32> {
    game.terminal_value(state).map(|tv| {
        if game.current_player(state) == target_player {
            tv
        } else {
            -tv
        }
    })
}

fn outcome_from_value(val: i32) -> OutcomeDistribution {
    if val > 0 {
        OutcomeDistribution {
            win_prob: 1.0,
            draw_prob: 0.0,
            loss_prob: 0.0,
            expected_value: val as f64,
        }
    } else if val < 0 {
        OutcomeDistribution {
            win_prob: 0.0,
            draw_prob: 0.0,
            loss_prob: 1.0,
            expected_value: val as f64,
        }
    } else {
        OutcomeDistribution {
            win_prob: 0.0,
            draw_prob: 1.0,
            loss_prob: 0.0,
            expected_value: 0.0,
        }
    }
}

fn choose_legal_action<G, F>(game: &G, state: &G::State, policy: &F) -> G::Action
where
    G: PerfectInfoGame,
    F: Fn(&G::State) -> G::Action,
{
    let chosen = policy(state);
    let mut legal = Vec::new();
    game.legal_actions(state, &mut legal);
    assert!(
        legal.contains(&chosen),
        "policy returned an illegal action in a reachable non-terminal state"
    );
    chosen
}

fn eval_vs_adversary<G, F>(
    game: &G,
    state: G::State,
    target_player: u8,
    policy: &F,
    memo: &mut HashMap<G::State, i32>,
) -> i32
where
    G: PerfectInfoGame,
    F: Fn(&G::State) -> G::Action,
{
    if let Some(&v) = memo.get(&state) {
        return v;
    }
    if let Some(tv) = terminal_for_player(game, &state, target_player) {
        memo.insert(state, tv);
        return tv;
    }

    let val = if game.current_player(&state) == target_player {
        let a = choose_legal_action(game, &state, policy);
        let next = game.apply_action(&state, a);
        eval_vs_adversary(game, next, target_player, policy, memo)
    } else {
        let mut actions = Vec::new();
        game.legal_actions(&state, &mut actions);
        assert!(
            !actions.is_empty(),
            "non-terminal state must have at least one legal action"
        );
        let mut worst = i32::MAX;
        for a in actions {
            let next = game.apply_action(&state, a);
            let v = eval_vs_adversary(game, next, target_player, policy, memo);
            if v < worst {
                worst = v;
            }
        }
        worst
    };

    memo.insert(state, val);
    val
}

fn eval_vs_random<G, F>(
    game: &G,
    state: G::State,
    target_player: u8,
    policy: &F,
    memo: &mut HashMap<G::State, OutcomeDistribution>,
) -> OutcomeDistribution
where
    G: PerfectInfoGame,
    F: Fn(&G::State) -> G::Action,
{
    if let Some(&d) = memo.get(&state) {
        return d;
    }
    if let Some(tv) = terminal_for_player(game, &state, target_player) {
        let d = outcome_from_value(tv);
        memo.insert(state, d);
        return d;
    }

    let dist = if game.current_player(&state) == target_player {
        let a = choose_legal_action(game, &state, policy);
        let next = game.apply_action(&state, a);
        eval_vs_random(game, next, target_player, policy, memo)
    } else {
        let mut actions = Vec::new();
        game.legal_actions(&state, &mut actions);
        assert!(
            !actions.is_empty(),
            "non-terminal state must have at least one legal action"
        );
        let inv = 1.0 / (actions.len() as f64);
        let mut win = 0.0;
        let mut draw = 0.0;
        let mut loss = 0.0;
        let mut ev = 0.0;
        for a in actions {
            let next = game.apply_action(&state, a);
            let child = eval_vs_random(game, next, target_player, policy, memo);
            win += child.win_prob * inv;
            draw += child.draw_prob * inv;
            loss += child.loss_prob * inv;
            ev += child.expected_value * inv;
        }
        OutcomeDistribution {
            win_prob: win,
            draw_prob: draw,
            loss_prob: loss,
            expected_value: ev,
        }
    };

    memo.insert(state, dist);
    dist
}

fn eval_vs_optimal<G, F>(
    game: &G,
    solution: &ExactSolution<G::State>,
    state: G::State,
    target_player: u8,
    policy: &F,
    memo: &mut HashMap<G::State, OutcomeDistribution>,
) -> OutcomeDistribution
where
    G: PerfectInfoGame,
    F: Fn(&G::State) -> G::Action,
{
    if let Some(&d) = memo.get(&state) {
        return d;
    }
    if let Some(tv) = terminal_for_player(game, &state, target_player) {
        let d = outcome_from_value(tv);
        memo.insert(state, d);
        return d;
    }

    let dist = if game.current_player(&state) == target_player {
        let a = choose_legal_action(game, &state, policy);
        let next = game.apply_action(&state, a);
        eval_vs_optimal(game, solution, next, target_player, policy, memo)
    } else {
        let opt_actions = solution.optimal_actions(game, &state);
        assert!(
            !opt_actions.is_empty(),
            "non-terminal state must have at least one optimal action"
        );
        let inv = 1.0 / (opt_actions.len() as f64);
        let mut win = 0.0;
        let mut draw = 0.0;
        let mut loss = 0.0;
        let mut ev = 0.0;
        for a in opt_actions {
            let next = game.apply_action(&state, a);
            let child = eval_vs_optimal(game, solution, next, target_player, policy, memo);
            win += child.win_prob * inv;
            draw += child.draw_prob * inv;
            loss += child.loss_prob * inv;
            ev += child.expected_value * inv;
        }
        OutcomeDistribution {
            win_prob: win,
            draw_prob: draw,
            loss_prob: loss,
            expected_value: ev,
        }
    };

    memo.insert(state, dist);
    dist
}

fn audit_reachable_moves<G, F>(
    game: &G,
    solution: &ExactSolution<G::State>,
    root: G::State,
    target_player: u8,
    policy: &F,
) -> (usize, usize, usize)
where
    G: PerfectInfoGame,
    F: Fn(&G::State) -> G::Action,
{
    let mut visited: HashSet<G::State> = HashSet::new();
    let mut stack = vec![root];
    let mut actions = Vec::new();
    let mut decision_states = 0usize;
    let mut suboptimal = 0usize;
    let mut non_dtm = 0usize;

    while let Some(s) = stack.pop() {
        if !visited.insert(s) {
            continue;
        }
        if game.terminal_value(&s).is_some() {
            continue;
        }
        if game.current_player(&s) == target_player {
            decision_states += 1;
            let chosen = choose_legal_action(game, &s, policy);
            let next = game.apply_action(&s, chosen);
            let best = solution.score(game, &s).expect("state must be in solution");
            let child = solution
                .score(game, &next)
                .expect("child state must be in solution");
            let same_player = game.current_player(&next) == target_player;
            let lifted = Score::lift_from_child_for_turn(child, same_player);
            if lifted.value != best.value {
                suboptimal += 1;
            }
            if lifted != best {
                non_dtm += 1;
            }
            stack.push(next);
        } else {
            actions.clear();
            game.legal_actions(&s, &mut actions);
            for &a in &actions {
                stack.push(game.apply_action(&s, a));
            }
        }
    }

    (decision_states, suboptimal, non_dtm)
}

/// Exact minimax-optimal policy that breaks ties among value-optimal moves to maximize
/// exact expected value against a uniform-random opponent.
///
/// Covers every reachable non-terminal decision state for `target_player` (including
/// subtrees reached after suboptimal earlier moves).
#[derive(Clone, Debug)]
pub struct ExactTrapMaximizer<S: Copy + Eq + Hash, A: Copy + Eq> {
    best_move: HashMap<S, A>,
}

impl<S: Copy + Eq + Hash, A: Copy + Eq> ExactTrapMaximizer<S, A> {
    /// Builds an `ExactTrapMaximizer` for `target_player` (`0` or `1`) across all
    /// reachable non-terminal decision states of `game`.
    pub fn build<G>(game: &G, solution: &ExactSolution<S>, target_player: u8) -> Self
    where
        G: PerfectInfoGame<State = S, Action = A>,
    {
        assert!(
            target_player <= 1,
            "target_player must be 0 or 1, got {target_player}"
        );
        let mut best_move = HashMap::new();
        let mut ev_memo = HashMap::new();

        let mut seen: HashSet<S> = HashSet::new();
        let mut stack = vec![game.initial_state()];
        let mut actions = Vec::new();
        while let Some(s) = stack.pop() {
            if !seen.insert(s) {
                continue;
            }
            if game.terminal_value(&s).is_some() {
                continue;
            }
            if game.current_player(&s) == target_player {
                Self::compute(game, solution, s, target_player, &mut best_move, &mut ev_memo);
            }
            actions.clear();
            game.legal_actions(&s, &mut actions);
            for &a in &actions {
                stack.push(game.apply_action(&s, a));
            }
        }

        Self { best_move }
    }

    fn compute<G>(
        game: &G,
        solution: &ExactSolution<S>,
        state: S,
        target_player: u8,
        best_move: &mut HashMap<S, A>,
        ev_memo: &mut HashMap<S, f64>,
    ) -> f64
    where
        G: PerfectInfoGame<State = S, Action = A>,
    {
        if let Some(&ev) = ev_memo.get(&state) {
            return ev;
        }
        if let Some(tv) = terminal_for_player(game, &state, target_player) {
            let val = tv as f64;
            ev_memo.insert(state, val);
            return val;
        }

        let ev = if game.current_player(&state) == target_player {
            let opt_actions = solution.optimal_actions(game, &state);
            assert!(
                !opt_actions.is_empty(),
                "non-terminal state must have at least one optimal action"
            );
            let mut best_a = opt_actions[0];
            let mut best_ev = f64::NEG_INFINITY;
            for &a in &opt_actions {
                let next = game.apply_action(&state, a);
                let child_ev =
                    Self::compute(game, solution, next, target_player, best_move, ev_memo);
                if child_ev > best_ev {
                    best_ev = child_ev;
                    best_a = a;
                }
            }
            best_move.insert(state, best_a);
            best_ev
        } else {
            let mut actions = Vec::new();
            game.legal_actions(&state, &mut actions);
            assert!(
                !actions.is_empty(),
                "non-terminal state must have at least one legal action"
            );
            let inv = 1.0 / (actions.len() as f64);
            let mut sum = 0.0;
            for a in actions {
                let next = game.apply_action(&state, a);
                sum += Self::compute(game, solution, next, target_player, best_move, ev_memo) * inv;
            }
            sum
        };

        ev_memo.insert(state, ev);
        ev
    }

    /// Returns the trap-maximizing optimal action for `state`.
    ///
    /// Panics if `state` is not a reachable decision state for `target_player`.
    #[inline]
    pub fn choose(&self, state: &S) -> A {
        self.best_move[state]
    }

    /// Returns the trap-maximizing optimal action for `state`, if present.
    #[inline]
    pub fn try_choose(&self, state: &S) -> Option<A> {
        self.best_move.get(state).copied()
    }

    /// Number of decision states stored in the policy table.
    #[inline]
    pub fn len(&self) -> usize {
        self.best_move.len()
    }

    /// Returns `true` if the policy table is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.best_move.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple subtraction game: start with `n` stones; players take 1 or 2 stones.
    /// Player who takes the last stone wins. Losing positions are multiples of 3.
    #[derive(Clone, Copy)]
    struct SubtractionGame {
        start: u8,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
    struct SubState {
        stones: u8,
        player: u8,
    }

    impl PerfectInfoGame for SubtractionGame {
        type State = SubState;
        type Action = u8;

        fn initial_state(&self) -> Self::State {
            SubState {
                stones: self.start,
                player: 0,
            }
        }

        fn current_player(&self, state: &Self::State) -> u8 {
            state.player
        }

        fn legal_actions(&self, state: &Self::State, out: &mut Vec<Self::Action>) {
            if state.stones >= 1 {
                out.push(1);
            }
            if state.stones >= 2 {
                out.push(2);
            }
        }

        fn apply_action(&self, state: &Self::State, action: Self::Action) -> Self::State {
            SubState {
                stones: state.stones - action,
                player: 1 - state.player,
            }
        }

        fn terminal_value(&self, state: &Self::State) -> Option<i32> {
            if state.stones == 0 {
                // Previous player took the last stone, so current player lost.
                Some(-1)
            } else {
                None
            }
        }
    }

    #[test]
    fn subtraction_game_exact_and_alphabeta_agree() {
        for n in 1..=10 {
            let game = SubtractionGame { start: n };
            let sol = solve_exact(&game);
            sol.verify_bellman_consistency(&game).unwrap();

            let expected = if n % 3 == 0 { -1 } else { 1 };
            assert_eq!(sol.stats.root_value, expected);

            let (ab_val, _) = solve_alphabeta(&game, game.initial_state());
            assert_eq!(ab_val, expected);
        }
    }

    #[test]
    fn subtraction_game_policy_verification() {
        let game = SubtractionGame { start: 7 }; // P0 wins by taking 1 -> 6
        let sol = solve_exact(&game);

        // Optimal policy: take n % 3 if non-zero, else 1
        let opt_report = verify_policy(&game, &sol, 0, |s| {
            let r = s.stones % 3;
            if r == 0 {
                1
            } else {
                r
            }
        });
        assert_eq!(opt_report.exact_exploitability, 0);
        assert_eq!(opt_report.worst_case_value, 1);
        assert_eq!(opt_report.suboptimal_moves, 0);
        assert!((opt_report.vs_random.win_prob - 1.0).abs() < 1e-12);

        // Bad policy: always take 2 (if possible) -> from 7 takes 2 -> 5, P1 takes 2 -> 3, P0 loses!
        let bad_report = verify_policy(&game, &sol, 0, |s| if s.stones >= 2 { 2 } else { 1 });
        assert_eq!(bad_report.worst_case_value, -1);
        assert_eq!(bad_report.exact_exploitability, 2);
        assert!(bad_report.suboptimal_moves > 0);
    }

    #[test]
    #[should_panic(expected = "illegal action")]
    fn verify_policy_rejects_illegal_action() {
        let game = SubtractionGame { start: 1 };
        let sol = solve_exact(&game);
        // Taking 2 stones when only 1 stone remains is illegal.
        let _ = verify_policy(&game, &sol, 0, |_| 2);
    }

    #[test]
    fn bellman_consistency_rejects_empty_tampered_and_non_canonical_tables() {
        let game = SubtractionGame { start: 4 };
        let mut sol = solve_exact(&game);
        assert!(sol.verify_bellman_consistency(&game).is_ok());

        // Tampering a stored value must fail Bellman verification.
        let root = game.initial_state();
        sol.table.get_mut(&root).unwrap().value = -1;
        assert!(sol.verify_bellman_consistency(&game).is_err());

        // Empty table must fail (root missing).
        sol.table.clear();
        assert!(sol.verify_bellman_consistency(&game).is_err());
    }

    /// Small symmetric 2-pile game with draws, DTM choices, and optional pass/extra turns.
    /// Piles `(a, b)` are symmetric (`(a, b) ~ (b, a)`).
    /// Actions:
    /// - `0`: take 1 from pile `a` (if `a > 0`)
    /// - `1`: take 1 from pile `b` (if `b > 0`)
    /// - `2`: take 2 from pile `a` (if `a >= 2`) -> grants an extra turn when `extra_turn_on_two` is true!
    /// - `3`: take 2 from pile `b` (if `b >= 2`) -> grants an extra turn when `extra_turn_on_two` is true!
    ///
    /// Terminal when `a == 0 && b == 0`: draw if `moves` is even (when `allow_draw` is true), else previous mover wins.
    #[derive(Clone, Copy)]
    struct TwoPileGame {
        start: (u8, u8),
        use_symmetry: bool,
        allow_draw: bool,
        extra_turn_on_two: bool,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
    struct TwoPileState {
        a: u8,
        b: u8,
        player: u8,
        parity: u8,
    }

    impl PerfectInfoGame for TwoPileGame {
        type State = TwoPileState;
        type Action = u8;

        fn initial_state(&self) -> Self::State {
            TwoPileState {
                a: self.start.0,
                b: self.start.1,
                player: 0,
                parity: 0,
            }
        }

        fn current_player(&self, state: &Self::State) -> u8 {
            state.player
        }

        fn canonical_state(&self, state: &Self::State) -> Self::State {
            if !self.use_symmetry || state.a <= state.b {
                *state
            } else {
                TwoPileState {
                    a: state.b,
                    b: state.a,
                    player: state.player,
                    parity: state.parity,
                }
            }
        }

        fn legal_actions(&self, state: &Self::State, out: &mut Vec<Self::Action>) {
            if state.a >= 1 {
                out.push(0);
            }
            if state.b >= 1 {
                out.push(1);
            }
            if state.a >= 2 {
                out.push(2);
            }
            if state.b >= 2 {
                out.push(3);
            }
        }

        fn apply_action(&self, state: &Self::State, action: Self::Action) -> Self::State {
            let (na, nb, is_two) = match action {
                0 => (state.a - 1, state.b, false),
                1 => (state.a, state.b - 1, false),
                2 => (state.a - 2, state.b, true),
                3 => (state.a, state.b - 2, true),
                _ => unreachable!(),
            };
            let next_player = if is_two && self.extra_turn_on_two {
                state.player
            } else {
                1 - state.player
            };
            TwoPileState {
                a: na,
                b: nb,
                player: next_player,
                parity: state.parity ^ 1,
            }
        }

        fn terminal_value(&self, state: &Self::State) -> Option<i32> {
            if state.a == 0 && state.b == 0 {
                if self.allow_draw && state.parity == 0 {
                    Some(0)
                } else {
                    Some(-1)
                }
            } else {
                None
            }
        }
    }

    #[test]
    fn symmetry_draws_extra_turns_and_trap_maximizer_all_agree() {
        for (allow_draw, extra_turn) in [(true, false), (false, true), (true, true)] {
            let sym_game = TwoPileGame {
                start: (3, 3),
                use_symmetry: true,
                allow_draw,
                extra_turn_on_two: extra_turn,
            };
            let raw_game = TwoPileGame {
                use_symmetry: false,
                ..sym_game
            };

            let sym_sol = solve_exact(&sym_game);
            let raw_sol = solve_exact(&raw_game);
            sym_sol.verify_bellman_consistency(&sym_game).unwrap();
            raw_sol.verify_bellman_consistency(&raw_game).unwrap();

            let raw_counts = count_raw_states(&raw_game);
            assert_eq!(raw_counts.total_states, raw_sol.table.len());
            assert!(sym_sol.stats.canonical_states < raw_sol.table.len());

            assert_eq!(sym_sol.stats.root_value, raw_sol.stats.root_value);
            assert_eq!(sym_sol.stats.root_dtm, raw_sol.stats.root_dtm);

            let (ab_val, _) = solve_alphabeta(&raw_game, raw_game.initial_state());
            assert_eq!(ab_val, sym_sol.stats.root_value);

            for (&state, &raw_score) in &raw_sol.table {
                assert_eq!(sym_sol.score(&sym_game, &state), Some(raw_score));
            }

            // Trap maximizer must be unexploitable on both sides and cover all reachable states.
            let tm0 = ExactTrapMaximizer::build(&sym_game, &sym_sol, 0);
            let tm1 = ExactTrapMaximizer::build(&sym_game, &sym_sol, 1);
            assert!(!tm0.is_empty());
            let r0 = verify_policy(&sym_game, &sym_sol, 0, |s| tm0.choose(s));
            let r1 = verify_policy(&sym_game, &sym_sol, 1, |s| tm1.choose(s));
            assert_eq!(r0.exact_exploitability, 0);
            assert_eq!(r0.suboptimal_moves, 0);
            assert_eq!(r1.exact_exploitability, 0);
            assert_eq!(r1.suboptimal_moves, 0);
        }

        // Non-canonical key insertion must be rejected by verify_bellman_consistency.
        let sym_game = TwoPileGame {
            start: (2, 1),
            use_symmetry: true,
            allow_draw: false,
            extra_turn_on_two: false,
        };
        let mut sym_sol = solve_exact(&sym_game);
        let non_canon = TwoPileState {
            a: 2,
            b: 1,
            player: 0,
            parity: 0,
        };
        let canon_score = sym_sol.score(&sym_game, &non_canon).unwrap();
        sym_sol.table.insert(non_canon, canon_score);
        assert!(sym_sol.verify_bellman_consistency(&sym_game).is_err());
    }
}
