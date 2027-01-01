//! Core 3x3 Tic-Tac-Toe rules, bitboard representation, D4 symmetry reduction,
//! tactical board queries, and optional non-default variants (`misere`, `wild`).

#![forbid(unsafe_code)]

use std::fmt;

use game_search::PerfectInfoGame;
use serde::{Deserialize, Serialize};

/// The 8 winning 3-in-a-row bitmasks on a 3x3 board (squares `0..9`, row-major).
///
/// ```text
/// 0 | 1 | 2
/// ---------
/// 3 | 4 | 5
/// ---------
/// 6 | 7 | 8
/// ```
pub const WIN_LINES: [u16; 8] = [
    0b000_000_111, // Row 0: 0, 1, 2
    0b000_111_000, // Row 1: 3, 4, 5
    0b111_000_000, // Row 2: 6, 7, 8
    0b001_001_001, // Col 0: 0, 3, 6
    0b010_010_010, // Col 1: 1, 4, 7
    0b100_100_100, // Col 2: 2, 5, 8
    0b100_010_001, // Main diag: 0, 4, 8
    0b001_010_100, // Anti-diag: 2, 4, 6
];

pub const ALL_SQUARES_MASK: u16 = 0b111_111_111;
pub const CORNERS: [u8; 4] = [0, 2, 6, 8];
pub const EDGES: [u8; 4] = [1, 3, 5, 7];
pub const CENTER: u8 = 4;

/// All 8 elements of the dihedral symmetry group D4 acting on squares `0..9`.
///
/// Each entry `D4_PERMS[sym][sq]` gives the destination square of `sq` under symmetry `sym`.
pub const D4_PERMS: [[u8; 9]; 8] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8], // Identity
    [2, 5, 8, 1, 4, 7, 0, 3, 6], // Rotate 90 deg CW
    [8, 7, 6, 5, 4, 3, 2, 1, 0], // Rotate 180 deg
    [6, 3, 0, 7, 4, 1, 8, 5, 2], // Rotate 270 deg CW
    [2, 1, 0, 5, 4, 3, 8, 7, 6], // Flip horizontally (left <-> right)
    [6, 7, 8, 3, 4, 5, 0, 1, 2], // Flip vertically (top <-> bottom)
    [0, 3, 6, 1, 4, 7, 2, 5, 8], // Transpose (main diagonal)
    [8, 5, 2, 7, 4, 1, 6, 3, 0], // Anti-transpose (anti-diagonal)
];

/// Mark placed on a square (`X` or `O`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub enum Mark {
    X,
    O,
}

impl Mark {
    #[inline]
    pub const fn other(self) -> Self {
        match self {
            Self::X => Self::O,
            Self::O => Self::X,
        }
    }

    #[inline]
    pub const fn from_player(player: u8) -> Self {
        if player == 0 {
            Self::X
        } else {
            Self::O
        }
    }
}

/// Supported 3x3 Tic-Tac-Toe rulesets.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Variant {
    /// Standard 3x3 Tic-Tac-Toe (default): X moves first, first to complete 3-in-a-row wins.
    #[default]
    Standard,
    /// Misère 3x3 Tic-Tac-Toe (optional): completing 3-in-a-row loses; full board without 3-in-a-row draws.
    Misere,
    /// Wild 3x3 Tic-Tac-Toe (optional): on each turn the mover may place either X or O;
    /// completing 3-in-a-row of either mark wins.
    Wild,
}

impl Variant {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Misere => "misere",
            Self::Wild => "wild",
        }
    }
}

/// A legal move on a 3x3 board: square `0..9` and mark placed (`X` or `O`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct Action {
    pub sq: u8,
    pub mark: Mark,
}

impl Action {
    #[inline]
    pub const fn new(sq: u8, mark: Mark) -> Self {
        Self { sq, mark }
    }
}

/// Compact bitboard representation of a 3x3 Tic-Tac-Toe position.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct Board {
    pub x_mask: u16,
    pub o_mask: u16,
}

impl Board {
    pub const EMPTY: Self = Self {
        x_mask: 0,
        o_mask: 0,
    };

    /// Bitmask of all occupied squares.
    #[inline]
    pub const fn occupied(self) -> u16 {
        self.x_mask | self.o_mask
    }

    /// Bitmask of all empty squares.
    #[inline]
    pub const fn empty_mask(self) -> u16 {
        (!self.occupied()) & ALL_SQUARES_MASK
    }

    /// Number of marks placed so far (`0..=9`).
    #[inline]
    pub const fn ply(self) -> u8 {
        self.occupied().count_ones() as u8
    }

    /// Player index to move (`0` = first player / X, `1` = second player / O).
    #[inline]
    pub const fn current_player(self) -> u8 {
        self.ply() & 1
    }

    /// Standard mark of the player to move (`X` on even plies, `O` on odd plies).
    #[inline]
    pub const fn mark_to_move(self) -> Mark {
        Mark::from_player(self.current_player())
    }

    /// Returns the bitmask for `mark`.
    #[inline]
    pub const fn mask_of(self, mark: Mark) -> u16 {
        match mark {
            Mark::X => self.x_mask,
            Mark::O => self.o_mask,
        }
    }

    /// Returns `true` if `sq` is empty.
    #[inline]
    pub const fn is_empty(self, sq: u8) -> bool {
        debug_assert!(sq < 9, "square index out of range");
        (self.occupied() & (1u16 << sq)) == 0
    }

    /// Returns the mark at `sq`, if any.
    #[inline]
    pub const fn cell(self, sq: u8) -> Option<Mark> {
        debug_assert!(sq < 9, "square index out of range");
        let bit = 1u16 << sq;
        if (self.x_mask & bit) != 0 {
            Some(Mark::X)
        } else if (self.o_mask & bit) != 0 {
            Some(Mark::O)
        } else {
            None
        }
    }

    /// Places `action.mark` at `action.sq`.
    #[inline]
    pub const fn apply(self, action: Action) -> Self {
        debug_assert!(action.sq < 9, "square index out of range");
        let bit = 1u16 << action.sq;
        match action.mark {
            Mark::X => Self {
                x_mask: self.x_mask | bit,
                o_mask: self.o_mask,
            },
            Mark::O => Self {
                x_mask: self.x_mask,
                o_mask: self.o_mask | bit,
            },
        }
    }

    /// Returns `true` if `mask` contains any 3-in-a-row.
    #[inline]
    pub const fn mask_has_three(mask: u16) -> bool {
        let mut i = 0;
        while i < WIN_LINES.len() {
            if (mask & WIN_LINES[i]) == WIN_LINES[i] {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Returns `true` if `mark` has completed 3-in-a-row on this board.
    #[inline]
    pub const fn has_three(self, mark: Mark) -> bool {
        Self::mask_has_three(self.mask_of(mark))
    }

    /// Returns `true` if either `X` or `O` has completed 3-in-a-row.
    #[inline]
    pub const fn any_three(self) -> bool {
        self.has_three(Mark::X) || self.has_three(Mark::O)
    }

    /// Applies D4 symmetry `sym` (`0..8`) to a bitmask.
    #[inline]
    pub const fn transform_mask(mask: u16, sym: usize) -> u16 {
        let perm = D4_PERMS[sym];
        let mut out = 0u16;
        let mut sq = 0usize;
        while sq < 9 {
            if (mask & (1u16 << sq)) != 0 {
                out |= 1u16 << perm[sq];
            }
            sq += 1;
        }
        out
    }

    /// Applies D4 symmetry `sym` (`0..8`) to this board.
    #[inline]
    pub const fn transform(self, sym: usize) -> Self {
        Self {
            x_mask: Self::transform_mask(self.x_mask, sym),
            o_mask: Self::transform_mask(self.o_mask, sym),
        }
    }

    /// Swaps `X` and `O` masks (an additional symmetry in `Variant::Wild`).
    #[inline]
    pub const fn swap_marks(self) -> Self {
        Self {
            x_mask: self.o_mask,
            o_mask: self.x_mask,
        }
    }

    /// Packs `(x_mask, o_mask)` into a sortable `u32` key.
    #[inline]
    pub const fn pack(self) -> u32 {
        ((self.x_mask as u32) << 9) | (self.o_mask as u32)
    }

    /// Returns the lexicographically minimal D4-equivalent board.
    #[inline]
    pub fn canonical_d4(self) -> Self {
        let mut best = self;
        let mut best_key = self.pack();
        for sym in 1..8 {
            let cand = self.transform(sym);
            let key = cand.pack();
            if key < best_key {
                best = cand;
                best_key = key;
            }
        }
        best
    }

    /// Returns the lexicographically minimal board under D4 × Z2 (spatial + X/O mark swap),
    /// valid for `Variant::Wild`.
    #[inline]
    pub fn canonical_wild(self) -> Self {
        let a = self.canonical_d4();
        let b = self.swap_marks().canonical_d4();
        if a.pack() <= b.pack() {
            a
        } else {
            b
        }
    }

    /// Opposite square across the center (`0<->8`, `1<->7`, `2<->6`, `3<->5`, `4<->4`).
    #[inline]
    pub const fn opposite_sq(sq: u8) -> u8 {
        debug_assert!(sq < 9, "square index out of range");
        8 - sq
    }

    /// Bitmask of empty squares where placing `mark` immediately completes 3-in-a-row.
    pub fn immediate_winning_squares(self, mark: Mark) -> u16 {
        let my_mask = self.mask_of(mark);
        let empty = self.empty_mask();
        let mut wins = 0u16;
        for &line in &WIN_LINES {
            let my_on_line = my_mask & line;
            if my_on_line.count_ones() == 2 {
                let missing = line & !my_on_line;
                if (empty & missing) != 0 {
                    wins |= missing;
                }
            }
        }
        wins
    }

    /// Bitmask of empty squares where placing `mark` creates a fork (at least 2 simultaneous
    /// immediate winning threats on the next turn).
    pub fn fork_squares(self, mark: Mark) -> u16 {
        let mut forks = 0u16;
        let empty = self.empty_mask();
        for sq in 0..9u8 {
            let bit = 1u16 << sq;
            if (empty & bit) != 0 {
                let next = self.apply(Action::new(sq, mark));
                if !next.has_three(mark) && next.immediate_winning_squares(mark).count_ones() >= 2 {
                    forks |= bit;
                }
            }
        }
        forks
    }

    /// Bitmask of empty squares where placing `mark` creates at least one immediate 2-in-a-row
    /// threat (forcing the opponent to respond at the single missing square) whose forced
    /// reply square is NOT in `forbidden_reply_mask`.
    pub fn safe_forcing_squares(self, mark: Mark, forbidden_reply_mask: u16) -> u16 {
        let mut forcing = 0u16;
        let empty = self.empty_mask();
        for sq in 0..9u8 {
            let bit = 1u16 << sq;
            if (empty & bit) != 0 {
                let next = self.apply(Action::new(sq, mark));
                if !next.has_three(mark) {
                    let threats = next.immediate_winning_squares(mark);
                    if threats != 0 && (threats & forbidden_reply_mask) == 0 {
                        forcing |= bit;
                    }
                }
            }
        }
        forcing
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for r in 0..3 {
            for c in 0..3 {
                let sq = r * 3 + c;
                let ch = match self.cell(sq) {
                    Some(Mark::X) => 'X',
                    Some(Mark::O) => 'O',
                    None => '.',
                };
                write!(f, "{ch}")?;
                if c < 2 {
                    write!(f, "|")?;
                }
            }
            if r < 2 {
                writeln!(f)?;
            }
        }
        Ok(())
    }
}

/// Game definition implementing `game_search::PerfectInfoGame` for 3x3 Tic-Tac-Toe.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TicTacToeGame {
    pub variant: Variant,
    pub use_symmetry: bool,
}

impl TicTacToeGame {
    pub const fn new(variant: Variant) -> Self {
        Self {
            variant,
            use_symmetry: true,
        }
    }

    pub const fn standard() -> Self {
        Self::new(Variant::Standard)
    }

    pub const fn with_symmetry(mut self, use_symmetry: bool) -> Self {
        self.use_symmetry = use_symmetry;
        self
    }
}

impl Default for TicTacToeGame {
    fn default() -> Self {
        Self::standard()
    }
}

impl PerfectInfoGame for TicTacToeGame {
    type State = Board;
    type Action = Action;

    #[inline]
    fn initial_state(&self) -> Self::State {
        Board::EMPTY
    }

    #[inline]
    fn current_player(&self, state: &Self::State) -> u8 {
        state.current_player()
    }

    #[inline]
    fn canonical_state(&self, state: &Self::State) -> Self::State {
        if !self.use_symmetry {
            return *state;
        }
        match self.variant {
            Variant::Standard | Variant::Misere => state.canonical_d4(),
            Variant::Wild => state.canonical_wild(),
        }
    }

    fn legal_actions(&self, state: &Self::State, out: &mut Vec<Self::Action>) {
        let empty = state.empty_mask();
        match self.variant {
            Variant::Standard | Variant::Misere => {
                let mark = state.mark_to_move();
                for sq in 0..9u8 {
                    if (empty & (1u16 << sq)) != 0 {
                        out.push(Action::new(sq, mark));
                    }
                }
            }
            Variant::Wild => {
                for sq in 0..9u8 {
                    if (empty & (1u16 << sq)) != 0 {
                        out.push(Action::new(sq, Mark::X));
                        out.push(Action::new(sq, Mark::O));
                    }
                }
            }
        }
    }

    #[inline]
    fn apply_action(&self, state: &Self::State, action: Self::Action) -> Self::State {
        debug_assert!(action.sq < 9, "square index out of range");
        debug_assert!(state.is_empty(action.sq), "square already occupied");
        debug_assert!(
            self.variant == Variant::Wild || action.mark == state.mark_to_move(),
            "wrong mark for current player"
        );
        state.apply(action)
    }

    #[inline]
    fn terminal_value(&self, state: &Self::State) -> Option<i32> {
        if state.any_three() {
            // In all variants, the player who *just moved* created the 3-in-a-row.
            // In Standard and Wild, the player who just moved wins -> current_player loses (-1).
            // In Misere, the player who just moved loses -> current_player wins (+1).
            return match self.variant {
                Variant::Standard | Variant::Wild => Some(-1),
                Variant::Misere => Some(1),
            };
        }
        if state.ply() == 9 {
            return Some(0);
        }
        None
    }
}

/// Opening square class on a 3x3 board.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SquareClass {
    Corner,
    Center,
    Edge,
}

impl SquareClass {
    #[inline]
    pub const fn of(sq: u8) -> Self {
        if sq == CENTER {
            Self::Center
        } else if sq == 0 || sq == 2 || sq == 6 || sq == 8 {
            Self::Corner
        } else {
            Self::Edge
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use game_search::{count_raw_states, solve_alphabeta, solve_exact};
    use std::collections::HashSet;

    #[test]
    fn d4_group_has_8_distinct_permutations_preserving_win_lines() {
        let mut perms = HashSet::new();
        for (sym, &p) in D4_PERMS.iter().enumerate() {
            assert!(perms.insert(p), "duplicate symmetry {sym}");
            let mut seen = [false; 9];
            for &dst in &p {
                assert!((dst as usize) < 9);
                assert!(!seen[dst as usize], "non-bijective perm {sym}");
                seen[dst as usize] = true;
            }
            for &line in &WIN_LINES {
                let mapped = Board::transform_mask(line, sym);
                assert!(
                    WIN_LINES.contains(&mapped),
                    "sym {sym} broke win line {line:#011b} -> {mapped:#011b}"
                );
            }
        }
        assert_eq!(perms.len(), 8);
    }

    #[test]
    fn standard_state_counts_and_draw_value() {
        let game = TicTacToeGame::standard();
        let sol = solve_exact(&game);
        sol.verify_bellman_consistency(&game).unwrap();

        // Well-known exact counts for standard 3x3 Tic-Tac-Toe:
        // 5,478 reachable raw states (4,520 non-terminal, 958 terminal: 626 X wins, 316 O wins, 16 draws).
        // 765 canonical D4 states (627 non-terminal, 138 terminal: 91 X wins, 44 O wins, 3 draws).
        let raw = count_raw_states(&game);
        assert_eq!(raw.total_states, 5478);
        assert_eq!(raw.decision_states, 4520);
        assert_eq!(raw.terminal_states, 958);
        assert_eq!(raw.p0_wins, 626);
        assert_eq!(raw.p1_wins, 316);
        assert_eq!(raw.draws, 16);

        assert_eq!(sol.stats.root_value, 0);
        assert_eq!(sol.stats.canonical_states, 765);
        assert_eq!(sol.stats.canonical_decision_states, 627);
        assert_eq!(sol.stats.canonical_terminal_states, 138);
        assert_eq!(sol.stats.canonical_p0_wins, 91);
        assert_eq!(sol.stats.canonical_p1_wins, 44);
        assert_eq!(sol.stats.canonical_draws, 3);

        let (ab_val, _) = solve_alphabeta(&game, Board::EMPTY);
        assert_eq!(ab_val, 0);
    }

    #[test]
    fn raw_and_canonical_solutions_agree_on_all_variants() {
        for variant in [Variant::Standard, Variant::Misere, Variant::Wild] {
            let sym_game = TicTacToeGame::new(variant).with_symmetry(true);
            let raw_game = TicTacToeGame::new(variant).with_symmetry(false);

            let sym_sol = solve_exact(&sym_game);
            let raw_sol = solve_exact(&raw_game);

            sym_sol.verify_bellman_consistency(&sym_game).unwrap();
            raw_sol.verify_bellman_consistency(&raw_game).unwrap();

            assert_eq!(sym_sol.stats.root_value, raw_sol.stats.root_value);
            assert_eq!(sym_sol.stats.root_dtm, raw_sol.stats.root_dtm);

            for (&state, &raw_score) in &raw_sol.table {
                let sym_score = sym_sol
                    .score(&sym_game, &state)
                    .expect("canonical table must cover every raw state");
                assert_eq!(sym_score, raw_score, "mismatch on {variant:?} state {state:?}");
            }
        }
    }

    #[test]
    fn misere_and_wild_exact_values() {
        let misere = TicTacToeGame::new(Variant::Misere);
        let m_sol = solve_exact(&misere);
        assert_eq!(m_sol.stats.root_value, 0);
        // In Misere 3x3, ONLY center opening (sq 4) draws for X!
        let m_opt = m_sol.optimal_actions(&misere, &Board::EMPTY);
        assert_eq!(m_opt, vec![Action::new(CENTER, Mark::X)]);

        let wild = TicTacToeGame::new(Variant::Wild);
        let w_sol = solve_exact(&wild);
        // In Wild 3x3, Player 0 has a forced win in 7 plies by opening Center with either mark.
        assert_eq!(w_sol.stats.root_value, 1);
        assert_eq!(w_sol.stats.root_dtm, 7);
        let w_opt = w_sol.optimal_actions(&wild, &Board::EMPTY);
        assert_eq!(
            w_opt,
            vec![Action::new(CENTER, Mark::X), Action::new(CENTER, Mark::O)]
        );
    }

    #[test]
    fn standard_opening_reply_sets_match_theory() {
        let game = TicTacToeGame::standard();
        let sol = solve_exact(&game);

        // Corner opening (sq 0): only Center (4) draws.
        let after_corner = Board::EMPTY.apply(Action::new(0, Mark::X));
        let corner_opt: Vec<u8> = sol
            .optimal_actions(&game, &after_corner)
            .into_iter()
            .map(|a| a.sq)
            .collect();
        assert_eq!(corner_opt, vec![4]);

        // Center opening (sq 4): all 4 corners draw.
        let after_center = Board::EMPTY.apply(Action::new(4, Mark::X));
        let center_opt: Vec<u8> = sol
            .optimal_actions(&game, &after_center)
            .into_iter()
            .map(|a| a.sq)
            .collect();
        assert_eq!(center_opt, vec![0, 2, 6, 8]);

        // Edge opening (sq 1): 2 adjacent corners (0, 2), center (4), and opposite edge (7) draw.
        let after_edge = Board::EMPTY.apply(Action::new(1, Mark::X));
        let edge_opt: Vec<u8> = sol
            .optimal_actions(&game, &after_edge)
            .into_iter()
            .map(|a| a.sq)
            .collect();
        assert_eq!(edge_opt, vec![0, 2, 4, 7]);
    }

    #[test]
    fn tactical_helpers_detect_wins_forks_and_safe_forcing_moves() {
        // Opposite-corner trap: X at 0 and 8, O at 4.
        let trap = Board::EMPTY
            .apply(Action::new(0, Mark::X))
            .apply(Action::new(4, Mark::O))
            .apply(Action::new(8, Mark::X));
        assert_eq!(trap.immediate_winning_squares(Mark::X), 0);
        assert_eq!(trap.immediate_winning_squares(Mark::O), 0);
        // X threatens forks at both remaining corners (2 and 6).
        assert_eq!(trap.fork_squares(Mark::X), (1 << 2) | (1 << 6));
        // O's safe forcing moves are the 4 edges (1, 3, 5, 7), forcing X to block the opposite edge.
        assert_eq!(
            trap.safe_forcing_squares(Mark::O, trap.fork_squares(Mark::X)),
            (1 << 1) | (1 << 3) | (1 << 5) | (1 << 7)
        );
    }
}
