# Tic-Tac-Toe

## Overview & Goal

Played by **2 players** (`X` and `O`) on an empty **3×3 grid** (9 squares) with complete, perfect information and no randomness.

The goal is to be the **first player to place three of your marks in a straight line** — horizontally, vertically, or diagonally. If all 9 squares are filled with no 3-in-a-row, the game ends in a **draw**.

## How to Play

1. **Alternating turns:** `X` always moves first. Players alternate placing one of their marks (`X` or `O`) on any empty square of the 3×3 grid.
2. **No overwriting or passing:** Once a mark is placed, it cannot be moved or overwritten, and players may not pass.
3. **Win / Draw resolution:**
   - The first player to complete **3 of their own marks in a row** (any of the 3 rows, 3 columns, or 2 diagonals) immediately **wins** (`+1` to the winner, `−1` to the loser).
   - If all 9 squares are filled and neither player has 3-in-a-row, the game is a **draw** (`0` to both players).
   - The game is strictly **two-player, finite, deterministic, perfect-information, and zero-sum**.

*(Optional variants — **Misère** and **Wild** Tic-Tac-Toe — are **off by default** and covered in their own section below.)*

---

## Optimal Strategy

Solved **completely and exactly** via memoized negamax with full dihedral ($D_4$) symmetry reduction (`5,478` reachable raw states reduced to `765` canonical states, solved in `~1.1 ms`), cross-verified against an independent raw-state solver, Bellman optimality check across all `5,478` states, and an independent alpha-beta negamax solver (`18,297` nodes).

**Exact Game Value:** **Draw (`0`)** under optimal play (depth-to-terminal = `9` plies). Neither player can force a win against an optimal opponent, and **every** opening square (corner, center, or edge) preserves a draw.

### Quick-Reference Human-Memorizable Strategy (3-Second Priority List)

At every turn, scan down the list and play the **first rule that applies**:

#### Tier 1 — Minimal 5-Rule Casual Play (`H1`, Dropping Fork Rules)

Most casual players use a 5-rule list (`Win → Block → Center → Corner → Edge`) without fork detection. Exhaustive verification shows:
- **As `X`:** Still **0 losses** (`expl = 0`), missing only `1/67` forced-win opportunity after an `O` blunder.
- **As `O`:** **Loses (`expl = 1`, worst-case `−1`)**! Against `X: corner → O: center → X: opposite corner`, `H1` takes a corner instead of an edge, walking straight into `X`'s fork.

#### Tier 2 — Compact 6-Rule Zero-Loss Strategy (`H2-compact`, Recommended)

1. **Win:** If you have 2-in-a-row with an empty third square, take it to win immediately.
2. **Block:** If your opponent has 2-in-a-row with an empty third square, block it.
3. **Fork:** If a square creates **two simultaneous 2-in-a-row threats**, take it (guarantees a win next turn).
4. **Block opponent's fork:**
   - If your opponent has **1** fork square, take it directly.
   - If your opponent has **2 or more** fork squares *(e.g. X holds opposite corners while O holds center)*, play a square that creates a **2-in-a-row threat** whose forced blocking square is **not** one of your opponent's fork squares *(in the opposite-corner trap, play any **edge** — never a corner!)*.
5. **Center:** Take the center square if it is empty.
6. **Corner, then Edge:** Take any empty corner; otherwise take any empty edge.

**Exhaustive guarantee:** Across the entire game tree, `H2-compact` achieves **0 losses (`exact_exploitability = 0`)** and **0 suboptimal moves** (`0/70` reachable decision states as `X`, `0/292` as `O`) against **every** possible opponent — meaning it never loses to an optimal adversary *and* always punishes every opponent mistake with a forced win when one exists.

*(Note: The classic 8-rule Newell & Simon (1972) list `H2` inserts "Opposite corner" between Center and Empty Corner; our exhaustive check shows dropping it in `H2-compact` keeps 0 losses and 0 blunders while actually **improving** `X`'s win rate vs. a uniform-random opponent from `95.83%` to `97.40%`.)*

#### Tier 3 — Trap-Maximizing Human Play vs. Fallible Opponents (`H3`)

Against a fallible opponent, **opening in a Corner** is strictly more punishing than opening in the Center: only **`1/8`** of `O`'s replies (Center) draws against a Corner opening, whereas **`4/8`** replies (any corner) draw against a Center opening.

To play `H3` (zero losses + near-maximum win rate against fallible opponents), follow `H2-compact` with one opening adjustment as `X`:
- **Move 1 (Ply 0):** Open in a **Corner** (instead of Center).
- **Move 2 (Ply 2):**
  - If `O` replied in **Center**, take the **Opposite Corner** (setting the classic opposite-corner fork trap).
  - If `O` replied in **any Corner**, take **another empty Corner** (forces a win — note that taking Center after `O` takes the opposite corner would let `O` draw!).
  - If `O` replied on **any Edge**, take **Center** (forces a win).
- **Move 3+:** Follow `H2-compact`.

#### Exhaustive Human Strategy Verification (Exact Full-Tree Evaluation, Zero Monte Carlo Noise)

| Policy | As `X`: Exploitability | As `X`: Suboptimal Moves | As `X`: vs. Random (`W / D / L`) | As `O`: Exploitability | As `O`: Suboptimal Moves | As `O`: vs. Random (`W / D / L`) |
|---|---:|---:|---|---:|---:|---|
| **`H1`** *(5-rule casual)* | `0` | `1 / 67` | `96.35% / 3.65% / 0.00%` | **`1`** *(loses)* | `6 / 244` | `85.29% / 13.44% / 1.27%` |
| **`H2-compact`** *(6-rule optimal)* | **`0`** | **`0 / 70`** | `97.40% / 2.60% / 0.00%` | **`0`** | **`0 / 292`** | **`88.25% / 11.75% / 0.00%`** |
| **`H2`** *(8-rule Newell-Simon)* | **`0`** | **`0 / 143`** | `95.83% / 4.17% / 0.00%` | **`0`** | **`0 / 292`** | **`88.25% / 11.75% / 0.00%`** |
| **`H3`** *(Corner trap + `H2-compact`)* | **`0`** | **`0 / 100`** | **`98.96% / 1.04% / 0.00%`** | **`0`** | **`0 / 292`** | **`88.25% / 11.75% / 0.00%`** |
| `ExactTrapMax` *(exact full-tree ceiling)* | `0` | `0 / 108` | `99.48% / 0.52% / 0.00%` | `0` | `0 / 333` | `91.64% / 8.36% / 0.00%` |

*(Against an optimal opponent, `H2-compact`, `H2`, `H3`, and `ExactTrapMax` all draw `100.00%` of games as both `X` and `O`.)*

---

### Full Optimal Strategy Summary

#### Exact State Space & $D_4$ Symmetry Reduction

| Metric | Raw Reachable States | Canonical ($D_4$) States | Reduction |
|---|---:|---:|---:|
| **Total reachable states** | `5,478` | `765` | **`7.16×`** |
| Non-terminal decision states | `4,520` | `627` | `7.21×` |
| Terminal states | `958` | `138` | `6.94×` |
| — `X` wins | `626` | `91` | `6.88×` |
| — `O` wins | `316` | `44` | `7.18×` |
| — Draws | `16` | `3` | `5.33×` |

#### Exact Opening Move Analysis (All 3 Symmetry Classes)

| `X` Opening | Exact Value | Optimal `O` Replies | Losing `O` Replies | `O`'s Drawing Squares | Ceiling vs. Random `O` (`W / D / L`) |
|---|---:|---:|---:|---|---|
| **Corner** *(4 squares)* | **Draw (`0`)** | **`1 / 8`** | **`7 / 8`** | **Center only** | **`99.48% / 0.52% / 0.00%`** |
| **Center** *(1 square)* | **Draw (`0`)** | `4 / 8` | `4 / 8` | Any of the **4 corners** | `98.96% / 1.04% / 0.00%` |
| **Edge** *(4 squares)* | **Draw (`0`)** | `4 / 8` | `4 / 8` | Center, 2 adjacent corners, or opposite edge | `98.70% / 1.30% / 0.00%` |

---

### Single Isolated Game vs. Repeated Play

- **No mixing required for security:** Because Tic-Tac-Toe is a finite two-player zero-sum **perfect-information** game, it has a pure-strategy saddle point (Zermelo's theorem). A deterministic optimal policy (`H2-compact`, `H2`, or `H3`) is **completely unexploitable** (`exact_exploitability = 0`) even if your opponent knows your exact algorithm in advance over infinitely many repeated games.
- **Practical repeated play against humans:** Against fallible human opponents who memorize one specific defense, varying between **Corner** (`H3`) and **Center** (`H2-compact`) openings keeps zero risk of losing while testing whether they know both the center defense and the opposite-corner edge defense.

---

### Verification & Exploitability Summary

All verification checks pass with **zero approximations** (`ttt-cli verify`):
- **Bellman optimality consistency:** Verified across all `765` canonical states and all `5,478` raw states (`PASS`).
- **Raw vs. $D_4$-canonical exact equivalence:** Every single one of the `5,478` reachable raw states has the exact same `(value, dtm)` as its $D_4$-canonical lookup (`5,478 / 5,478` exact match, `PASS`).
- **Independent alpha-beta cross-check:** Unmemoized alpha-beta negamax independently confirms root value `0` (`18,297` nodes visited, `PASS`).
- **Exhaustive human policy verification:** Evaluated over raw (non-canonical) states so fixed square-index tie-breaking is verified without symmetry assumptions (`H2-compact`, `H2`, `H3` all achieve `exact_exploitability = 0` and `0` suboptimal moves as both `X` and `O`).

---

### Optional Variants (Off by Default)

The CLI exposes two optional non-default variants via `--variant`: **`misere`** and **`wild`** (default is always **`standard`**). Both are solved completely and exactly, and cross-verified with Bellman, raw-vs-symmetry, and independent alpha-beta checks:

| Variant | Exact Value (`P0`) | DTM | Raw States | Canonical States | Reduction | Optimal `P0` Openings | Compact Human `P0` Strategy (Verified Optimal) |
|---|---:|---:|---:|---:|---:|---|---|
| **`standard`** *(default)* | **Draw (`0`)** | `9` | `5,478` | `765` | `7.16×` | All 9 squares | `H2-compact` / `H3` (`0` loss, `0` blunders) |
| **`misere`** *(optional)* | **Draw (`0`)** | `9` | `5,478` | `765` | `7.16×` | **Center only (`[4]`)** | **`MisereMirror`** (`0` loss, `50% W / 50% D` vs. random) |
| **`wild`** *(optional)* | **`P0` Win (`+1`)** | `7` | `18,753` | `1,359` | `13.80×` | **Center only (`[4]`)** | **`WildCenterMirror`** (`100%` forced win vs. ALL opponents) |

#### How Strategy Changes in Optional Variants

1. **Misère Tic-Tac-Toe (`--variant misere` — 3-in-a-row *loses*):**
   - **Dramatic opening shift:** While standard 3×3 allows `X` to open anywhere, in Misère 3×3 **opening in any corner or edge is a forced loss** against optimal `O`! `X` **must** open in the **Center** (`4`).
   - **2-rule optimal human strategy for `X` (`MisereMirror`):**
     1. Open in the **Center** (`4`).
     2. On every subsequent turn, **mirror `O`'s move across the center** (`8 − sq`).
     - Because `X` holds the center and always answers `O`'s move at `sq` by playing `8 − sq`, `X` never places marks on opposite sides of the center (ruling out every line through the center) and every outer row/column is blocked by at least one `O` before `X` can place three in a row. Exhaustive verification confirms `MisereMirror` achieves **`exact_exploitability = 0`** (`0.00%` loss against every possible `O`, `50.00%` win / `50.00%` draw against a random `O`; pure mirroring settles for a safe draw in `8/173` reachable states where `O` blundered into a forced loss).

2. **Wild Tic-Tac-Toe (`--variant wild` — either player may place `X` or `O`; 3-in-a-row of either wins):**
   - **Game value flips from Draw (`0`) to Forced First-Player Win (`+1`):** Because `P0` can use *either* mark to complete a line, `P0` wins in at most `7` plies (`DTM = 7`). The state space grows to `18,753` raw states (`1,359` canonical states under $D_4 \times \mathbb{Z}_2$ spatial + mark-swap symmetry, `13.80×` reduction), and **Center (`4`)** (with either `X` or `O`) is the unique winning opening.
   - **3-rule optimal human strategy for `P0` (`WildCenterMirror` — 100% win rate):**
     1. If any `(square, mark)` immediately completes 3-in-a-row of `X` or `O`, play it to **win immediately**.
     2. Open in the **Center** (`4`) with `X`.
     3. Otherwise, **mirror `P1`'s move across the center (`8 − sq`) using the *same* mark** `P1` just placed.
     - Exhaustive verification confirms `WildCenterMirror` achieves **`worst_case_value = +1`, `exact_exploitability = 0`, `100.00%` win rate** against every possible opponent (including optimal play)!

---

## Tooling

This directory contains a 3-crate Rust workspace (`crates/`), reusing shared libraries from [`../libs/`](../libs/), plus an end-to-end runner script (`scripts/`):

- `../libs/game-search` — Generic `PerfectInfoGame` trait, exact memoized negamax solver with symmetry canonicalization & DTM tie-breaking, independent alpha-beta verifier, `ExactTrapMaximizer`, and exhaustive raw-state policy verification engine.
- `../libs/game-eval` — Atomic JSON/file writers and evaluation statistics.
- `crates/ttt-core` — Bitboard `Board`, `WIN_LINES`, $D_4$ (and $D_4 \times \mathbb{Z}_2$) symmetries, tactical helpers (immediate wins, forks, safe forcing moves), and `TicTacToeGame` (`standard`, `misere`, `wild`).
- `crates/ttt-human` — Tiered human-memorizable strategies (`H1`, `H2-compact`, `H2`, `H3`, `MisereMirror`, `WildCenterMirror`) and the `ExactTrapMaximizer` benchmark.
- `crates/ttt-cli` — Unified CLI (`solve`, `verify`, `human`, `variants`).
- `scripts/run_all.sh` — Runs the complete exact solve, verification, human-strategy audit, and variant comparison pipeline (artifacts written to gitignored `out/`).

### Quick Commands

```bash
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
./scripts/run_all.sh
```
