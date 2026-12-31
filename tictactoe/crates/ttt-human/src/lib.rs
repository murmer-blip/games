//! Human-memorizable strategies for 3x3 Tic-Tac-Toe (standard ruleset and optional variants)
//! plus an exact trap-maximizing optimal benchmark against uniform-random opponents.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use game_search::{ExactSolution, PerfectInfoGame};
use ttt_core::{Action, Board, Mark, TicTacToeGame, CENTER, CORNERS, EDGES};

/// Picks the lowest-index square present in `mask`, if any.
#[inline]
fn first_sq_in_mask(mask: u16) -> Option<u8> {
    if mask == 0 {
        None
    } else {
        Some(mask.trailing_zeros() as u8)
    }
}

/// Picks the first empty square from `preferred`, if any.
#[inline]
fn first_empty(board: Board, preferred: &[u8]) -> Option<u8> {
    preferred.iter().copied().find(|&sq| board.is_empty(sq))
}

/// Tier 1 (`H1`): Minimal 5-rule priority list (Win, Block, Center, Corner, Edge).
///
/// Simple enough to learn in 5 seconds, optimal as X, but vulnerable to the
/// opposite-corner fork trap when playing O.
pub fn policy_h1_minimal(board: &Board) -> Action {
    let me = board.mark_to_move();
    let opp = me.other();

    // 1. Win immediately
    if let Some(sq) = first_sq_in_mask(board.immediate_winning_squares(me)) {
        return Action::new(sq, me);
    }
    // 2. Block immediate loss
    if let Some(sq) = first_sq_in_mask(board.immediate_winning_squares(opp)) {
        return Action::new(sq, me);
    }
    // 3. Center
    if board.is_empty(CENTER) {
        return Action::new(CENTER, me);
    }
    // 4. Empty corner
    if let Some(sq) = first_empty(*board, &CORNERS) {
        return Action::new(sq, me);
    }
    // 5. Empty edge
    let sq = first_empty(*board, &EDGES).expect("non-terminal board has an empty square");
    Action::new(sq, me)
}

/// Tier 2 (`H2`): Complete 8-rule Newell & Simon (1972) priority list.
///
/// 1. Win
/// 2. Block
/// 3. Fork
/// 4. Block opponent's fork (direct block if 1 fork; else safe forcing 2-in-a-row threat)
/// 5. Center
/// 6. Opposite corner
/// 7. Empty corner
/// 8. Empty edge
pub fn policy_h2_newell_simon(board: &Board) -> Action {
    let me = board.mark_to_move();
    let opp = me.other();

    // 1. Win
    if let Some(sq) = first_sq_in_mask(board.immediate_winning_squares(me)) {
        return Action::new(sq, me);
    }
    // 2. Block
    if let Some(sq) = first_sq_in_mask(board.immediate_winning_squares(opp)) {
        return Action::new(sq, me);
    }
    // 3. Fork
    if let Some(sq) = first_sq_in_mask(board.fork_squares(me)) {
        return Action::new(sq, me);
    }
    // 4. Block opponent's fork
    let opp_forks = board.fork_squares(opp);
    if opp_forks != 0 {
        if opp_forks.count_ones() == 1 {
            return Action::new(first_sq_in_mask(opp_forks).unwrap(), me);
        }
        // Multiple opponent forks (e.g. opposite-corner trap): force a block on a non-fork square.
        if let Some(sq) = first_sq_in_mask(board.safe_forcing_squares(me, opp_forks)) {
            return Action::new(sq, me);
        }
        return Action::new(first_sq_in_mask(opp_forks).unwrap(), me);
    }
    // 5. Center
    if board.is_empty(CENTER) {
        return Action::new(CENTER, me);
    }
    // 6. Opposite corner
    for &c in &CORNERS {
        let opp_c = Board::opposite_sq(c);
        if board.cell(c) == Some(opp) && board.is_empty(opp_c) {
            return Action::new(opp_c, me);
        }
    }
    // 7. Empty corner
    if let Some(sq) = first_empty(*board, &CORNERS) {
        return Action::new(sq, me);
    }
    // 8. Empty edge
    let sq = first_empty(*board, &EDGES).expect("non-terminal board has an empty square");
    Action::new(sq, me)
}

/// Compact 6-rule variant (`H2-compact`): drops "Opposite corner" and merges Corner/Edge fallback.
///
/// 1. Win
/// 2. Block
/// 3. Fork
/// 4. Block opponent's fork (1 fork -> take it; >=2 forks -> safe forcing 2-in-a-row)
/// 5. Center
/// 6. Empty corner, else empty edge
pub fn policy_h2_compact(board: &Board) -> Action {
    let me = board.mark_to_move();
    let opp = me.other();

    if let Some(sq) = first_sq_in_mask(board.immediate_winning_squares(me)) {
        return Action::new(sq, me);
    }
    if let Some(sq) = first_sq_in_mask(board.immediate_winning_squares(opp)) {
        return Action::new(sq, me);
    }
    if let Some(sq) = first_sq_in_mask(board.fork_squares(me)) {
        return Action::new(sq, me);
    }
    let opp_forks = board.fork_squares(opp);
    if opp_forks != 0 {
        if opp_forks.count_ones() == 1 {
            return Action::new(first_sq_in_mask(opp_forks).unwrap(), me);
        }
        if let Some(sq) = first_sq_in_mask(board.safe_forcing_squares(me, opp_forks)) {
            return Action::new(sq, me);
        }
        return Action::new(first_sq_in_mask(opp_forks).unwrap(), me);
    }
    if board.is_empty(CENTER) {
        return Action::new(CENTER, me);
    }
    if let Some(sq) = first_empty(*board, &CORNERS) {
        return Action::new(sq, me);
    }
    let sq = first_empty(*board, &EDGES).expect("non-terminal board has an empty square");
    Action::new(sq, me)
}

/// Tier 3 (`H3-corner`): Trap-maximizing optimal human strategy.
///
/// Same zero-loss rules as `H2-compact`, except as X:
/// - Ply 0: Open in a **Corner** (`0`).
/// - Ply 2: If O replied in **Center** (`4`), take the **Opposite Corner** (`8`) to set the
///   opposite-corner fork trap; if O replied in any **Corner**, take another empty **Corner**
///   (forcing a win, whereas Center would only draw against the opposite corner); if O replied
///   on an **Edge**, take **Center** (`4`).
/// - Thereafter: follow `H2-compact`.
pub fn policy_h3_corner_trap(board: &Board) -> Action {
    if board.ply() == 0 {
        return Action::new(0, Mark::X);
    }
    if board.ply() == 2 && board.cell(0) == Some(Mark::X) {
        if board.cell(CENTER) == Some(Mark::O) {
            return Action::new(8, Mark::X);
        }
        if CORNERS.iter().any(|&c| board.cell(c) == Some(Mark::O)) {
            let sq = if board.is_empty(8) { 8 } else { 2 };
            return Action::new(sq, Mark::X);
        }
        return Action::new(CENTER, Mark::X);
    }
    policy_h2_compact(board)
}

/// Exact minimax-optimal policy that breaks ties among value-optimal moves to maximize
/// exact win probability (EV) against a uniform-random opponent.
#[derive(Clone, Debug)]
pub struct ExactTrapMaximizer {
    best_move: HashMap<Board, Action>,
}

impl ExactTrapMaximizer {
    pub fn build(
        game: &TicTacToeGame,
        solution: &ExactSolution<Board>,
        target_player: u8,
    ) -> Self {
        let mut best_move = HashMap::new();
        let mut ev_memo = HashMap::new();
        Self::compute(
            game,
            solution,
            game.initial_state(),
            target_player,
            &mut best_move,
            &mut ev_memo,
        );
        Self { best_move }
    }

    fn compute(
        game: &TicTacToeGame,
        solution: &ExactSolution<Board>,
        state: Board,
        target_player: u8,
        best_move: &mut HashMap<Board, Action>,
        ev_memo: &mut HashMap<Board, f64>,
    ) -> f64 {
        if let Some(&ev) = ev_memo.get(&state) {
            return ev;
        }
        if let Some(tv) = game.terminal_value(&state) {
            let val = if game.current_player(&state) == target_player {
                tv as f64
            } else {
                (-tv) as f64
            };
            ev_memo.insert(state, val);
            return val;
        }

        let ev = if game.current_player(&state) == target_player {
            let opt_actions = solution.optimal_actions(game, &state);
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

    pub fn choose(&self, board: &Board) -> Action {
        self.best_move[board]
    }
}

/// Optional Misère 3x3 human strategy for X (Player 0):
/// 1. Open in the Center (`4`).
/// 2. Thereafter, mirror O's move across the center (`8 - sq`).
///
/// Guarantees a draw (0 losses) against every possible opponent!
pub fn policy_misere_mirror_x(board: &Board) -> Action {
    let me = board.mark_to_move();
    if board.is_empty(CENTER) {
        return Action::new(CENTER, me);
    }
    let opp = me.other();
    for sq in 0..9u8 {
        if sq != CENTER && board.cell(sq) == Some(opp) {
            let mirror = Board::opposite_sq(sq);
            if board.is_empty(mirror) {
                return Action::new(mirror, me);
            }
        }
    }
    // Fallback: pick any safe (non-losing) empty square.
    let losing = board.immediate_winning_squares(me);
    let safe = board.empty_mask() & !losing;
    if let Some(sq) = first_sq_in_mask(safe) {
        return Action::new(sq, me);
    }
    let sq = first_sq_in_mask(board.empty_mask()).expect("non-terminal board");
    Action::new(sq, me)
}

/// Optional Wild 3x3 human strategy for Player 0 (guaranteed forced win):
/// 1. If any `(sq, mark)` immediately completes 3-in-a-row, play it to win.
/// 2. Open in the Center (`4`) with `X`.
/// 3. Otherwise, mirror any unmatched non-center mark across the center (`8 - sq`)
///    using the **same** mark.
pub fn policy_wild_center_mirror_p0(board: &Board) -> Action {
    // 1. Immediate win with either X or O
    for mark in [Mark::X, Mark::O] {
        if let Some(sq) = first_sq_in_mask(board.immediate_winning_squares(mark)) {
            return Action::new(sq, mark);
        }
    }
    // 2. Open center with X
    if board.is_empty(CENTER) {
        return Action::new(CENTER, Mark::X);
    }
    // 3. Mirror any unmatched non-center mark with the same mark
    for sq in 0..9u8 {
        if sq != CENTER {
            if let Some(m) = board.cell(sq) {
                let mirror = Board::opposite_sq(sq);
                if board.is_empty(mirror) {
                    return Action::new(mirror, m);
                }
            }
        }
    }
    // Fallback
    let sq = first_sq_in_mask(board.empty_mask()).expect("non-terminal board");
    Action::new(sq, Mark::X)
}

#[cfg(test)]
mod tests {
    use super::*;
    use game_search::{solve_exact, verify_policy, verify_policy_both_sides};
    use ttt_core::Variant;

    #[test]
    fn h2_and_h3_are_zero_loss_both_sides() {
        let game = TicTacToeGame::standard();
        let sol = solve_exact(&game);

        let (h2c_x, h2c_o) = verify_policy_both_sides(&game, &sol, policy_h2_compact);
        assert_eq!(h2c_x.exact_exploitability, 0);
        assert_eq!(h2c_o.exact_exploitability, 0);
        assert_eq!(h2c_x.suboptimal_moves, 0);
        assert_eq!(h2c_o.suboptimal_moves, 0);

        let (h2_x, h2_o) = verify_policy_both_sides(&game, &sol, policy_h2_newell_simon);
        assert_eq!(h2_x.exact_exploitability, 0);
        assert_eq!(h2_o.exact_exploitability, 0);
        assert_eq!(h2_x.worst_case_value, 0);
        assert_eq!(h2_o.worst_case_value, 0);
        assert_eq!(h2_x.suboptimal_moves, 0);
        assert_eq!(h2_o.suboptimal_moves, 0);

        let (h3_x, h3_o) = verify_policy_both_sides(&game, &sol, policy_h3_corner_trap);
        assert_eq!(h3_x.exact_exploitability, 0);
        assert_eq!(h3_o.exact_exploitability, 0);
        assert_eq!(h3_x.suboptimal_moves, 0);
        assert_eq!(h3_o.suboptimal_moves, 0);
    }

    #[test]
    fn h1_is_safe_as_x_but_exploitable_as_o() {
        let game = TicTacToeGame::standard();
        let sol = solve_exact(&game);
        let (h1_x, h1_o) = verify_policy_both_sides(&game, &sol, policy_h1_minimal);
        assert_eq!(h1_x.exact_exploitability, 0);
        assert_eq!(h1_o.worst_case_value, -1);
        assert_eq!(h1_o.exact_exploitability, 1);
    }

    #[test]
    fn misere_mirror_x_and_wild_center_mirror_p0_are_optimal() {
        let misere = TicTacToeGame::new(Variant::Misere);
        let m_sol = solve_exact(&misere);
        let m_rep = verify_policy(&misere, &m_sol, 0, policy_misere_mirror_x);
        assert_eq!(m_rep.exact_exploitability, 0);
        assert_eq!(m_rep.worst_case_value, 0);

        let wild = TicTacToeGame::new(Variant::Wild);
        let w_sol = solve_exact(&wild);
        let w_rep = verify_policy(&wild, &w_sol, 0, policy_wild_center_mirror_p0);
        assert_eq!(w_rep.exact_exploitability, 0);
        assert_eq!(w_rep.worst_case_value, 1);
    }
}
