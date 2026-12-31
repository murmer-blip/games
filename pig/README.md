# Pig

## Overview & Goal

Played with **2 players** using a **single fair 6-sided die**. Players alternate turns trying to be the **first to reach 100 or more points** (`target = 100`).

The goal is to **maximize your probability of winning the game** (zero-sum win/loss payoff: `1` for win, `0` for loss).

## How to Play

1. **Turn Structure:** On your turn, you start with a **turn total of `0`** and **must roll the die at least once**.
2. **Rolling:**
   - **Roll a `1` (Pig Out):** Your turn ends immediately, you lose all unbanked points accumulated during this turn, and play passes to your opponent. Your previously banked score is unchanged.
   - **Roll `2–6`:** Add the rolled face value to your **turn total**. If `banked_score + turn_total >= 100`, you immediately bank and **win the game**.
3. **Roll or Hold:** After any non-`1` roll that does not yet reach `100`, choose one of two actions:
   - **Roll** again to try to build a larger turn total (risking a `1`).
   - **Hold** to permanently add your `turn_total` to your `banked_score`, ending your turn and passing the die to your opponent.
4. **Information & Symmetry:** Pig is a **2-player perfect-information stochastic game** (both banked scores and the current turn total are public). Because Player 0 rolls first, there is a slight structural **first-mover advantage** (`+3.059` percentage points under optimal play).

*(Optional non-default variants — **Configurable Target Score** (`--target N`) and **Two-Dice Pig** (`--variant two-dice`) — are off by default and documented in their own section below.)*

---

## Optimal Strategy

Derived via **exact Dynamic Programming** (reverse score-sum `i + j` layered Gauss-Seidel value iteration over all **`505,000` non-terminal states** `(my_score, opp_score, turn_total)`), solving standard 2-player Pig (`target = 100`) to a global `L∞` Bellman residual of **`1.67 × 10⁻¹⁴`** in **`0.29 s`** (`exact exploitability = 7.52 × 10⁻¹³`). Verified independently against exact dense Gaussian elimination on scaled-down instances and **`400,000` Monte Carlo self-play games** + **`100,000` paired CRN matches**.

### Quick-Reference Human-Memorizable Strategy (3-Second Table Rule)

Because Pig is a race to `100` rather than a points-per-turn maximization problem, your ideal hold threshold depends on **how far ahead or behind you are** and **whether either player is within striking distance of `100`**.

#### Tier 1 — Single-Number Core Rule (`H1`)

- **Hold at `25`** (or hold immediately if `my_score + turn_total >= 100`).
- **Why `25` beats the popular "Hold at `20`" rule:** `Hold at 20` maximizes expected points per turn in 1-player Pig (`8.14` pts/turn), but in 2-player race-to-100 Pig it plays too passively when trailing and in the endgame. Switching from fixed `20` to fixed `25` gains **`+1.89` percentage points** against Optimal (`47.89%` vs. `46.01%`) and cuts exact exploitability from `5.49 pp` to `3.14 pp`.

#### Tier 2 — "21 / 8 / 71" Pace & Endgame Race Rule (`H2`, Recommended)

Memorize **three numbers: `21`, `8`, `71`**:

1. **Endgame Race (`71`):** If **either player** has **`71` or more points**, **never hold — roll until you reach `100`** (or pig out).
2. **Pace Adjustment (`21` and `8`):** Otherwise, hold at:
   $$\text{Hold Threshold} = 21 + \text{round}\!\left(\frac{\text{opp\_score} - \text{my\_score}}{8}\right)$$
   - Tied (`0–0`, `40–40`): hold at **`21`**.
   - Behind by `24` points: hold at `21 + 3 =` **`24`** (take more risk to catch up).
   - Ahead by `24` points: hold at `21 − 3 =` **`18`** (play safer to protect your lead).

Our exact zero-noise grid search independently rediscovered `(21, 8, 71)` — the classic Neller & Presser (2004) "Score-Difference" rule. It agrees with exact optimal play on **`93.03%`** of all decision states and loses only **`0.461` percentage points** against the exact optimal solver (`49.54%` symmetric win rate)!

#### Tier 3 — Asymmetric Sprint Rule (`H3`, For Maximum Tabletop Precision)

Memorize **five numbers (`21`, `8/9`, `69/73`)**:

1. **Asymmetric Endgame Race:** Roll to win if **your score `≥ 69`** (≤ 31 to go) **or opponent's score `≥ 73`**.
2. **Asymmetric Pace:** Base **`21`**, add **`+(opp − my) / 8`** when trailing, subtract **`−(my − opp) / 9`** when leading.

Separating your own sprint (`69`) from opponent danger (`73`) and tightening slightly less aggressively when leading cuts win-rate loss to **`0.414 pp`** and slashes exact exploitability by **24%** (from `1.356 pp` down to **`1.027 pp`**).

#### Memorizable Strategy & Baseline Performance (Exact DP, Standard `T = 100`)

| Policy | Rule | Exact Win vs. Optimal *(P0 / P1 / Avg)* | Loss vs. Optimal | Exact Win vs. Best Response *(Avg)* | Exact Exploitability | Action Agreement |
|---|---|---:|---:|---:|---:|---:|
| **Exact Optimal** | 505,000-state DP | `53.06% / 46.94% / 50.00%` | `0.000 pp` | `50.000%` | `0.000 pp` | `100.00%` |
| **`H3` (Refined 5-Number)** | `21`, `+Δ/8`, `−Δ/9`, race `69/73` | `52.63% / 46.54% / 49.59%` | **`0.414 pp`** | **`48.973%`** | **`1.027 pp`** | `93.33%` |
| **`H2` ("21 / 8 / 71")** | `21 + Δ/8`, race `71/71` | `52.58% / 46.49% / 49.54%` | **`0.461 pp`** | `48.644%` | `1.356 pp` | `93.03%` |
| **`H1` (Optimal Fixed)** | Hold at `25` | `50.91% / 44.87% / 47.89%` | `2.107 pp` | `46.857%` | `3.143 pp` | `78.23%` |
| `HoldAt20` *(classic)* | Hold at `20` | `49.17% / 42.85% / 46.01%` | `3.992 pp` | `44.513%` | `5.487 pp` | `76.55%` |
| `HoldAt30` *(aggressive)* | Hold at `30` | `45.33% / 39.95% / 42.64%` | `7.361 pp` | `41.359%` | `8.641 pp` | — |
| `HoldAt15` *(passive)* | Hold at `15` | `44.47% / 37.96% / 41.22%` | `8.785 pp` | `38.888%` | `11.112 pp` | — |
| `RollToWin` *(all-in)* | Never hold until `100` | `12.09% / 11.19% / 11.64%` | `38.359 pp` | `11.525%` | `38.475 pp` | — |
| `AlwaysHold1` *(ultra-safe)* | Hold after 1 non-`1` roll | `1.09% / 0.78% / 0.93%` | `49.065 pp` | `0.062%` | `49.938 pp` | — |

*(Paired CRN Monte Carlo check over `100,000` paired matches confirms `H2` beats `HoldAt20` against Optimal by **`+3.406 ± 0.255 pp`**, matching the exact DP difference of `+3.531 pp` within sampling error.)*

---

### Full Optimal Strategy Summary (Standard 1-Die, `target = 100`)

- **Exact Game Value:** Player 0 (first mover) wins **`53.0593%`** (`0.53059273`), Player 1 wins **`46.9407%`** (`0.46940727`) — a **`+3.059 pp`** first-mover advantage.
- **Game Dynamics (`400,000` Optimal Self-Play Games):**
  - Average game length: **`19.26` turns** (`77.89` total die rolls).
  - Average pig-outs per game: **`12.99`** (**`67.44%`** of turns end by rolling a `1`!).
- **Exact Optimal Hold-Threshold Grid `H*(my_score, opp_score)`** *(smallest `turn_total` where `Hold` is optimal; `WIN` = roll until `100`)*:

| My \ Opp | `0` | `10` | `20` | `30` | `40` | `50` | `60` | `70` | `80` | `90` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0`** | `21` | `22` | `23` | `24` | `26` | `29` | `32` | `40` | `49` | `WIN` |
| **`10`** | `20` | `21` | `22` | `23` | `25` | `26` | `31` | `33` | `44` | `WIN` |
| **`20`** | `19` | `20` | `21` | `23` | `24` | `26` | `30` | `25` | `39` | `WIN` |
| **`30`** | `17` | `19` | `20` | `21` | `22` | `25` | `27` | `31` | `35` | `WIN` |
| **`40`** | `18` | `18` | `19` | `19` | `21` | `22` | `24` | `28` | `WIN` | `WIN` |
| **`50`** | `15` | `15` | `19` | `18` | `23` | `21` | `20` | `24` | `WIN` | `WIN` |
| **`60`** | `16` | `18` | `18` | `18` | `16` | `15` | `18` | `WIN` | `WIN` | `WIN` |
| **`70`** | `12` | `12` | `11` | `10` | `11` | `WIN` | `WIN` | `WIN` | `WIN` | `WIN` |
| **`80`** | `WIN` | `WIN` | `WIN` | `WIN` | `WIN` | `WIN` | `WIN` | `WIN` | `WIN` | `WIN` |
| **`90`** | `WIN` | `WIN` | `WIN` | `WIN` | `WIN` | `WIN` | `WIN` | `WIN` | `WIN` | `WIN` |

**Notable Structural Features of Exact Optimal Play:**
1. **Endgame Dominance (`4,437 / 10,000` score pairs):** Nearly half of all `(my_score, opp_score)` pairs are pure `WIN` sprints — most notably whenever `my_score >= 76` or `opp_score >= 82`.
2. **Subtle Non-Monotonicity ("Turn-Count Parity"):** In **`2,503 / 10,000`** score pairs, the optimal decision boundary is slightly non-monotone (e.g., at `my_score = 70`, `opp_score = 0..40`, holding early at `10–12` banks you into the `80–82` range where you need only ~18–20 next turn, whereas if you happen to roll past that band, rolling all the way to `100` can briefly dominate holding at `24`). These parity ripples are tiny in win probability — which is why smooth `H2`/`H3` rules capture >99.5% of optimal win rate.

---

### Single Isolated Game vs. Repeated Match Play

- **No Mixed Strategy Needed:** Because Pig is a **2-player perfect-information zero-sum Markov game**, it admits a **pure (deterministic) subgame-perfect Nash equilibrium**. Even if an opponent knows your exact deterministic optimal policy, they cannot gain a single basis point above `46.9407%` (as P1) or `53.0593%` (as P0).
- **Repeated Matches & First-Mover Fairness:** Because Player 0 enjoys a **`+3.059 pp`** edge in a single game, fair repeated matches should **alternate who rolls first** (or play even-length series / coin-flip for a deciding game). Note also that suboptimal deterministic rules *are* more exploitable over repeated play if an opponent adapts specifically to them (e.g., `HoldAt20` loses `3.99 pp` vs. Optimal, but **`5.49 pp`** vs. an exact Best Response; `H3` keeps worst-case exploitability down to **`1.03 pp`**).

---

### Verification & Exploitability Summary

- **Independent Exact Linear-System Oracle (`pig-cli verify`, all PASS):**
  - 1-Die `T = 6` (`126` states): `max_abs_diff = 1.14 × 10⁻¹⁴`, `bellman_residual = 1.07 × 10⁻¹⁴`.
  - 1-Die `T = 10` (`550` states): `max_abs_diff = 2.66 × 10⁻¹⁴`, `bellman_residual = 1.60 × 10⁻¹⁴`.
  - 1-Die `T = 12` (`936` states): `max_abs_diff = 2.66 × 10⁻¹⁴`, `bellman_residual = 1.60 × 10⁻¹⁴`.
  - 2-Dice `T = 6` (`126` states): `max_abs_diff = 9.21 × 10⁻¹⁵`, `bellman_residual = 1.12 × 10⁻¹⁴`.
  - 2-Dice `T = 10` (`550` states): `max_abs_diff = 2.50 × 10⁻¹⁴`, `bellman_residual = 2.40 × 10⁻¹⁴`.
- **Standard `T = 100` Exact Certification:**
  - Global `L∞` Bellman residual across all `505,000` states: **`1.67 × 10⁻¹⁴`**.
  - Exact Best-Response exploitability of optimal policy: **`7.52 × 10⁻¹³`** (`0.000 pp`).
- **Monte Carlo Self-Play Cross-Check (`400,000` games = `200,000` per seat):**
  - Empirical P0 win rate: **`52.845%`** (`95% Wilson CI: [52.626%, 53.063%]`, containing exact `53.059%`).
  - Empirical P1 win rate: **`47.028%`** (`95% Wilson CI: [46.809%, 47.246%]`, containing exact `46.941%`).

---

### Optional Variants (Off by Default)

The CLI supports two optional non-default rule variants via `--target <N>` and `--variant two-dice`:

#### 1. Configurable Target Score (`--target N`, 1-Die)

| Target `T` | Exact `P0` Win | Opening `H*(0, 0)` | Best Fixed `H1` *(loss vs. Opt)* | Tuned/Scaled `H2` `(base / div / race)` | `H2` Loss vs. Opt | `H2` Exploitability |
|---:|---:|---:|---|---|---:|---:|
| **`25`** | `58.811%` | `25` *(WIN)* | `Hold at 25` (`0.000 pp`, `100%` exact!) | *(Entire game is `RollToWin`)* | — | — |
| **`50`** | `54.615%` | `21` | `Hold at 25` (`0.674 pp`) | `25 / 11 / race 30` | `1.217 pp` | `1.548 pp` |
| **`100`** *(default)* | `53.059%` | `21` | `Hold at 25` (`2.107 pp`) | `21 / 8 / race 71` | `0.461 pp` | `1.356 pp` |
| **`150`** | `52.487%` | `21` | `Hold at 24` (`2.461 pp`) | `21 / 12 / race 121` | `0.727 pp` | `1.366 pp` |
| **`200`** | `52.153%` | `21` | `Hold at 24` (`2.688 pp`) | `21 / 16 / race 171` | `0.762 pp` | `1.297 pp` |

**How Target Score Changes Strategy:**
- **Short games (`T ≤ 29`, e.g., `T = 25`):** The entire game lies inside the endgame race zone — **never holding (`RollToWin`) is `100%` optimal**!
- **Longer games (`T ≥ 100`):** First-mover advantage shrinks steadily (`+8.81 pp` at `T = 25` → `+2.15 pp` at `T = 200`). The opening threshold stays pinned at **`21`**, the endgame race trigger stays pinned at **`target − 29`** (`71`, `121`, `171`), and the pace divisor scales roughly linearly with target (`div ≈ 8 × T / 100`) because a 20-point lead matters half as much in a 200-point game as in a 100-point game.

#### 2. Two-Dice Pig (`--variant two-dice`, `target = 100`)

Roll **two** 6-sided dice per roll:
- **Snake eyes `(1, 1)`** (`1/36`): turn ends, turn total is lost, **and your entire banked score resets to `0`**.
- **Single `1`** (`10/36`): turn ends and turn total is lost (banked score unchanged).
- **No `1`s** (`25/36`): add `d1 + d2` (`4–12`) to your turn total.

**How Two-Dice Pig Changes Strategy** *(exact global Gauss-Seidel solve: `residual = 2.75 × 10⁻¹⁴`, `1.57 s`, `200,000` MC games)*:
- **Smaller first-mover edge & longer games:** `P0` win probability drops from `53.059%` to **`51.956%`** (`+1.956 pp`), games average **`23.68` turns**, and **`1.43` snake-eyes resets** occur per game.
- **Banked-Score Risk Aversion (The Big Reversal):** Unlike 1-die Pig (where holding threshold depends mostly on the score *difference*), in Two-Dice Pig **your optimal hold threshold drops steeply as your own banked score rises** — from **`21`** at `(0, 0)` down to **`15`** at `(40, 0)`, **`12`** at `(60, 0)`, and **`7`** at `(80, 0)`! Every extra roll when sitting on `70+` banked points risks a `1/36` wipeout back to `0`.
- **Tabletop Adjustment:** Fixed `Hold at 23` (`H1`) loses `2.532 pp` vs. Optimal (`3.325 pp` exploitability); `H2` (`Hold at 19 + round((opp − my) / 10)`, race at `72`) cuts loss to **`0.872 pp`** (`1.219 pp` exploitability). To play even closer to optimal mentally, subtract ~`1` point from your hold threshold for every `10` banked points you have (unless your opponent is at `70+`, where you must still sprint to win).

---

## Tooling

This directory contains a 5-crate Rust workspace (`crates/`), reusing shared libraries from [`../libs/`](../libs/), plus a pipeline script (`scripts/run_all.sh`):

- `../libs/game-dp` — Generic Value Iteration (Gauss-Seidel / Jacobi), independent `L∞` Bellman residual verification, and dense Gaussian elimination linear-system oracle.
- `../libs/game-rng` — Deterministic `SplitMix64` / `Xoshiro256PlusPlus` PRNG & worker seed derivation.
- `../libs/game-eval` — Online/paired CRN statistics, `WinRateSummary` (binomial + Wilson 95% CI), atomic JSON I/O, and Linux RSS reporting.
- `../libs/game-cfr` — Strictly capped Rayon thread-pool builder (`build_capped_pool`).
- `crates/pig-core` — `PigRules` (`OneDie`, `TwoDice`, configurable `target`), bijective `StateIndexer`, `PigPolicy` trait, and fast game simulator.
- `crates/pig-solver` — Exact layered 1-die & global 2-dice Markov-game solver, exact policy-pair evaluator, exact Best-Response exploitability solver, linear-system oracle verifier, and threshold-surface telemetry.
- `crates/pig-eval` — Parallel Monte Carlo self-play, paired CRN head-to-head verifier, and classic baseline cross-play.
- `crates/pig-human` — Tiered `H1`/`H2`/`H3` human-memorizable rules and parallel exact zero-noise optimizer.
- `crates/pig-cli` — Unified CLI (`verify`, `solve`, `eval`, `human`, `variants`).
- `scripts/run_all.sh` — End-to-end verification, solve, eval, distillation, and variants pipeline (artifacts saved under gitignored `out/`).

### Quick Commands

```bash
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
cargo run --release -p pig-cli -- verify
./scripts/run_all.sh
```
