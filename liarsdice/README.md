# Liar's Dice

## Overview & Goal

Played with **4, 5, 6, 7, or 8 players** (`P`). Every player has **5 standard six-sided dice** (faces `1–6`), rolled privately at the start of each round so you can only see your own dice. All dice are rerolled fresh every round.

The goal is simply to **lose as few rounds as possible** — there is no extra reward for winning a round or calling a bluff, only avoiding being the loser.

## How to Play

1. **Opening guess:** Starting with one player and moving clockwise, players take turns making a guess of the form **`frequency × face`** (for example, `10 × 6s`). This claims that across **all players' dice combined**, at least that many dice match that face (subject to the wild-`1`s rule below).
2. **Minimum opening bid:** The first guess of each round must have a frequency of at least **`P + 1`** (e.g., at least `6` in a 5-player game).
3. **Strict progression:** Each subsequent guess must either:
   - Increase the **frequency** (with any face), **or**
   - Keep the **same frequency** with a strictly higher **face** under the order **`2 < 3 < 4 < 5 < 6 < 1`** (`1` is treated as higher than `6`).
   - *Example:* After `7 × 5s`, legal guesses are `7 × 6s`, `7 × 1s`, or `8+` of any face (`2, 3, 4, 5, 6, 1`); `7 × 4s` is not legal.
4. **Wild `1`s (breakable):** Normally, `1`s are **wild** and count toward any guessed face `2–6` (so `10 × 6s` counts all `6`s **plus** all `1`s).
   - **Exception:** If at *any* point during the round someone guesses face `1`, `1`s **permanently stop counting as wild** for the rest of that round (even if later guesses switch back to `2–6`).
   - Whenever the final guess is `1`s, only `1`s are counted.
5. **Calling a bluff:** At any point, any player may call the standing guess's bluff. The round ends immediately, everyone reveals their dice, and the matching dice are counted:
   - If `actual count ≥ guessed frequency`: the **caller** loses the round.
   - If `actual count < guessed frequency`: the **guesser** loses the round.

## Optimal Strategy

Derived via **4.6 billion** primary External-Sampling MCCFR traversals across `P = 4..8` (`200`-epoch Linear-CFR weighting per solve) under both **open calling with clockwise priority** (`OpenCw`, primary — matching *"at any point, any player may call"*) and **next-player-only calling** (`NextOnly`, comparison), plus an extended `+0.4B` (`400M → 800M`, `400`-epoch) `P = 4 OpenCw` convergence check (`5.0B` total traversals), evaluated over **100M self-play rounds** and **10M cross-play rounds** per configuration and certified with per-seat **A2 + FullLegal Learned Best Response (LBR)**.

### Quick-Reference Human-Memorizable Strategy (2-Second Mental Math)

#### Tier 1 — Universal 3-Number Rule (`H1`, works for all `P = 4..8`)

Memorize one row of 5 numbers for the other `P − 1` players' expected matching count `B` (`≈ 5(P − 1)/3` when wilds are active, halved when `1`s are broken):

| Players `P` | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|
| **`B_wild`** *(wild `1`s active)* | **5** | **6.5** | **8.5** | **10** | **11.5** |
| **`B_pure`** *(wild `1`s broken)* | **2.5** | **3.5** | **4** | **5** | **6** |

For any face `x`, compute your table estimate `S(x) = B + mine(x)` (where `mine(x) = c_x + c_1` in Wild, or `c_x` in Pure), and the standing bid's **surplus** `d = f − S(x)`:

1. **Call in turn** if `d ≥ +3` (the standing bid is 3 or more above `B + mine(x)` in Wild or Pure).
2. **Otherwise raise** to the **lowest legal bid on your best face** (highest `S(x)`, ties broken to the higher face `6 > 5 > 4 > 3 > 2`).
3. **Open** on your best face at `max(P + 1, floor(S(best) − 1.5))` — or use the **Hot-Potato Opening** in Tier 2 below.

#### Tier 2 — Tabletop Refinements (Closes Most of the Remaining Gap)

1. **Hot-Potato Opening (replaces Rule 3):** Do **not** open at `P + 1` (that lets the auction wrap back around to you on Lap 2 at a lethal frequency). Jump straight to **`7` (`P=4`), `9` (`P=5`), `11` (`P=6`), `12` (`P=7, 8`)** on a high face (`6`s or `5`s preferred on ties; at `P = 8` opening `12 × 6` unconditionally is near-optimal).
2. **Face-Rank Ladder Adjustment (`2 < 3 < 4 < 5 < 6`):** At the call bubble (`d ≈ +2.5` to `+3`), call **0.5–1 notch sooner against a `6`** (it blocks same-frequency Wild raises), and **switch faces at the same frequency** instead of calling against a `2` or `3` until `d ≥ +3.5`.
3. **Role-2 Out-of-Turn Snipe (`OpenCw`):** When sitting **two seats clockwise from the guesser** (right after Next), call out of turn if `d ≥ +3.5` (especially holding `0` matching dice on a high face). Never call OOT if you expect Next to raise the same face (passing weakly dominates), and almost never call OOT from Roles `4+`.
4. **Almost Never Break Wilds (`1`s):** Only open `1`s at `P = 4` with 4–5 natural `1`s (and no `6` — with four `1`s + one `6`, opening `7 × 6` dominates `5 × 1`). At `P ≥ 5`, ignore `1`-bids except as a desperation escape holding 4–5 natural `1`s.

#### Tier 3 — Repeated-Play Mixing Upgrade

When playing many rounds with the same table:
- **Boundary mixing:** At `d = +2.5` or `+3.0`, flip a **50/50** mental coin between calling and min-raising.
- **Controlled bluffing:** On ~15%–25% of weak hands, play a face you hold `0` of (preferring `5`s or `6`s) as if you held `2` of it.
- **Use an external randomizer** (watch second hand, coin, phone clock digit) — **never** use your own "non-matching dice" as a randomizer, because all dice are revealed at showdown and every die is payoff-relevant to later face switches.

#### Memorizable Strategy Performance vs. Full Solver Blueprint (`OpenCw`, 2M Paired CRN Rounds)

| `P` | Uniform (`1/P`) | Universal `H1` EV Loss | Per-`P` `H1` EV Loss | Per-`P` `H2` EV Loss | Per-`P` `H2` Tuned Cutoffs (`B_w, T_cw, T_cp, T_o, T_j`) | Per-`P` `H1`/`H2` Max LBR | Universal `H1`/`H2` Max LBR |
|---:|---:|---:|---:|---:|---|---:|---:|
| **4** | 25.00% | **+1.82 pp** | +1.66 pp | **+1.57 pp** | `5.0, 2.5, 2.5, -0.5, -2.0` | **+9.2 / +10.3 pp** | **+18.5 / +18.5 pp** |
| **5** | 20.00% | **+1.83 pp** | +1.85 pp | **+1.82 pp** | `6.5, 3.0, 2.0, -1.5, -1.5` | **+20.9 / +12.1 pp** | **+20.9 / +20.9 pp** |
| **6** | 16.67% | **+2.40 pp** | +2.31 pp | **+2.18 pp** | `8.5, 3.0, 3.0,  0.0, -2.0` | **+5.1 / +5.8 pp** | **+13.4 / +19.9 pp** |
| **7** | 14.29% | **+1.91 pp** | +1.88 pp | **+1.85 pp** | `9.5, 3.0, 1.5, -5.0, -2.0` | **+11.4 / +15.4 pp** | **+11.5 / +15.7 pp** |
| **8** | 12.50% | **+2.06 pp** | +1.77 pp | **+1.74 pp** | `11.5, 3.5, 1.0, -5.0, off` | **+0.6 / −0.7 pp** *(sparse)* | **+4.3 / +8.4 pp** *(sparse)* |

---

### Full Optimal (Mixed) Strategy Summary (`P = 4..8`)

#### Equilibrium Metrics (`OpenCw` vs. `NextOnly`, 100M Self-Play Rounds Each)

| `P` | Model | Mean Bids | OOT Call Rate | Wild-Break Rate | All Bids False | Called Bid False | Seat Loss Rates `%` (Seat `0 → P−1`) |
|---:|---|---:|---:|---:|---:|---:|---|
| **4** | `OpenCw` | 3.50 | **14.19%** | 0.72% | 46.8% | 69.7% | **23.18**, 26.37, 25.13, 25.32 |
| **4** | `NextOnly` | 3.62 | 0.00% | 0.35% | 48.4% | 68.7% | **22.34**, 26.11, 26.67, 24.87 |
| **5** | `OpenCw` | 3.51 | **20.41%** | 0.04% | 50.0% | 70.3% | **15.27**, 20.06, 22.64, 24.09, 17.94 |
| **5** | `NextOnly` | 3.80 | 0.00% | 0.02% | 51.2% | 67.8% | **11.91**, 15.96, 26.79, 25.56, 19.78 |
| **6** | `OpenCw` | 3.58 | **17.82%** | 0.11% | 51.4% | 69.9% | **8.43**, 17.75, 23.18, 24.20, 16.45, 9.99 |
| **6** | `NextOnly` | 3.70 | 0.00% | 0.07% | 54.6% | 68.8% | **4.55**, 14.67, 28.89, 25.78, 16.42, 9.68 |
| **7** | `OpenCw` | 4.82 | **18.04%** | 0.03% | 51.1% | 68.4% | **5.74**, **2.90**, 13.30, 20.56, 25.55, 19.49, 12.47 |
| **7** | `NextOnly` | 3.79 | 0.00% | 0.21% | 57.0% | 69.2% | **2.00**, 12.02, 27.88, 26.32, 17.45, 9.59, 4.74 |
| **8** | `OpenCw` | 5.19 | **20.90%** | 0.015% | 48.1% | 68.3% | **3.47**, **1.03**, 7.89, 18.07, **24.89**, **23.02**, 13.69, 7.93 |
| **8** | `NextOnly` | 3.68 | 0.00% | 0.58% | 58.3% | 70.0% | **2.19**, 16.33, 26.60, 23.39, 15.99, 8.99, 4.37, 2.15 |

*(An extended `800M`-iteration `P = 4 OpenCw` run gave virtually identical behavior: seat losses `[23.25%, 26.71%, 25.18%, 24.85%]`, OOT `14.92%`, wild-break `0.63%`, `called_false = 69.4%`.)*

#### Core Behavioral Findings
- **Openings:** Under `OpenCw`, Seat 0 opens right around the Wild total mean `5P/3`: `82.7%` at `f = 7` (`P=4`: `7×6` `46.7%`, `7×5` `18.7%`, `7×4` `10.8%`), `85.3%` at `f = 9` (`P=5`), `98.3%` at `f = 11` (`P=6`), `95.4%` at `f = 12` (`P=7`: `12×5` `91.3%`), and `98.9%` at `f = 12` (`P=8`: `12×6` `98.8%`). Under `NextOnly` (no OOT skeptics), openers jump even higher (`25.2%` `f=8` at `P=4`, `13×4` at `P=7`, `15×3/15×4` at `P=8`).
- **Calling & Face-Rank Effect (`sup = 0`):** With integer median `M(P) = round(5(P−1)/3) = 5, 7, 8, 10, 12` (Wild), excess `e = f − m − M(P)`, and no prior opponent bids on the standing face (`sup = 0`), Next calls `~0%` (`≤ 0.04%` for pooled `e ≤ +1`), transitions steeply at `e = +2/+3` for `P = 4, 5` (`28.5% / 87.1%` at `P=4`, `10.6% / 88.5%` at `P=5`) and at `e = +3/+4` for `P = 6..8` (`22.5% / 94.5%` at `P=6`, `32.4% / 93.1%` at `P=7`, `39.6% / 90.3%` at `P=8`; `≤ 1.02%` at `e = +2`), and exceeds `90%` across all `P = 4..8` at `e = +4` (`90.3%–97.9%`; sparse higher-excess cells such as `P=5, e=+5` dip to `84.6%`). At fixed `(e, sup = 0)`, calling climbs sharply with face rank (e.g., `P=4, e=+2, sup=0`: `2 → 0.15%`, `4 → 7.0%`, `5 → 26.7%`, `6 → 81.9%`; `P=7, e=+3, sup=0`: `2 → 18.0%`, `5 → 73.7%`, `6 → 85.1%`).
- **Out-of-Turn Calling (`OpenCw`):** `14.2%–20.9%` of all rounds end via OOT call — `86%–90%` by **Role 2** (`12.7%–18.4%` of rounds), `1.5%–2.8%` by Role 3, and `≤ 0.26%` by Roles `4+` (`0.26%` at `P=7`). With `sup = 0`, Role 2's OOT call rate hits `51.5%` (`P=4`), `67.4%` (`P=5`), `27.3%` (`P=6`), `37.3%` (`P=7`), and `62.2%` (`P=8`) at `e = +3`, and `61.7%–76.0%` at `e = +4`.
- **Raising & Bluffing:** In Wild mode, `55.3%–69.4%` of raises switch faces (`30.6%–44.7%` same-face). Jump sizes split by table size: for `P = 4..7`, `29.3%–35.9%` are same-frequency `+0` switches, `63.9%–70.0%` are minimal `+1` raises, and `+2` jumps are `<1.8%`; at `P = 8`, `+0` is `23.6%`, `+1` is `56.4%`, and `+2` jumps reach `20.0%`. Across all `P`, `46.8%–51.4%` of bids made are false and `68.3%–70.3%` of *called* bids are false.
- **Wild-Breaking (`1`s):** Ultra-rare (`0.72%` at `P=4`, `0.015%–0.11%` at `P=5..8`) because `(P+1, 1)` sits `~+1σ` above the pure mean (`~21%–23%` true a priori) and has zero subset-dominance protection against OOT callers.

---

### Single Isolated Round vs. Many Repeated Rounds

Repeating the stage equilibrium every round is a subgame-perfect Nash equilibrium whenever the opener rotates independently, but optimal practical play diverges in **four ways** over repeated rounds:

1. **Observability & Mixing:** Because all dice are revealed at every showdown, opponents observe `(hand, action)` pairs every round. In **one isolated round** against strangers, deterministic `H1`/`H2` works well (`+1.6–2.4 pp` vs. blueprint). Over **50+ repeated rounds**, pure `H1`/`H2` is heavily exploitable by an adapting opponent — across `P = 4..7`, measured A2 LBR lower bounds reach **`+5.1 to +20.9 pp`** for Per-`P` `H1`/`H2` and **`+11.5 to +20.9 pp`** for Universal `H1`/`H2` (`+18.5 to +20.9 pp` at `P = 4, 5`; at `P = 8`, sparse 30s A2 LBR still finds `+4.3 to +8.4 pp` against Universal `H1`/`H2`) — making Tier-3 external mixing essential.
2. **"Loser Opens Next Round" Continuation (`δ = 0.99`):** Under discounted/finite repeated play where the round loser opens next round (`W = (I − δC)⁻¹L`), `P = 4` shifts only modestly (`max_loss_shift = 1.06 pp`, `calling_L1 = 0.022`, `V(0) = −0.018`). At **`P = 6`** (and stronger at `P = 7, 8`), Seat 0's huge single-round advantage (`8.4%` loss vs. `24.2%` at Seat 3) makes losing buy the opener slot (`V(0) = −0.072`), shifting equilibrium seat losses by **`10.15 pp`** (`open_L1 = 1.97`, `calling_L1 = 0.167`).
3. **Neighbor Spillover vs. Off-Equilibrium Opponents (10M Cross-Play Rounds):** Replacing Seat 0 with an **HonestOnly** over-caller (`q < 0.50`) hurts Seat 0 across all `P = 4..8` (`+7.2` to `+10.5 pp`). For **`P = 4..6`**, it **devastates the upstream neighbor Seat `P − 1`** (`+7.8 pp` at `P=4`, `+14.7 pp` at `P=5`, `+14.9 pp` at `P=6`) while gifting Seat 1 (`−10.6` to `−12.8 pp`); at `P = 7`, the spillover nearly vanishes (Seat 1 `−0.13 pp`, upstream `−0.94 pp`), and at `P = 8`, Seat 1 is actually hurt by `+4.73 pp` (upstream `+2.52 pp`). Against a **Maniac** over-bidder (`+17.6` to `+27.4 pp` self-loss), non-adjacent seats profit heavily (`−6.0` to `−9.1 pp` mean). Tighten bluffs immediately upstream of frequent callers.
4. **Folk Theorem & Coalitions (`P ≥ 4`):** Multiplayer Nash equilibrium protects only against unilateral deviations, not informal coalitions or retaliation rings.

---

### Verification & Exploitability Summary

- **Exact small-game verification (`ld-cli tiny`, all PASS):**
  - Kuhn poker ES-MCCFR: value `−0.0555558` vs. exact `−1/18` (`err = 2.0e-7`), exact exploitability `7.63e-4 < 1e-3`.
  - Tiny T2 (`P=2, 2d3, 12 bids`): independent `scipy` HiGHS sequence-form LP (`scripts/lp_check.py`) gives `p0_loss = 38/81 = 0.46913580` (`duality_gap = 1.11e-16`); exact CFR+ matches within `5.0e-6`; ES-MCCFR exploitability `1.75e-3 < 2e-3`.
  - Tiny T3 (`P=3, 2d3, 9 bids`, `OpenCw` & `NextOnly`): ES-MCCFR exact NashConv `3.20e-3` (`OpenCw`) and `3.92e-4` (`NextOnly`), both `< 0.01`; LBR recovers **`99.59%–100.00%`** of exact best-response gain across all seats.
- **Full-game (`P = 4..8`) LBR certification & caveats:**
  - A2 + `FullLegal` LBR is strictly a **lower bound** on true exact exploitability.
  - Across `P = 5..8` (`OpenCw`), `450M–800M`-iter A1 blueprints passed the `0.4 pp` LBR target (`max_seat_gain`: `+0.39 pp` at `P=5`, `≤ 0` at `P=6, 7, 8`), with the caveat that late seats (`Seat 2..P−1`) had sparse A2 visit counts at `6M–8M` LBR iters.
  - At `P = 4` (`OpenCw`), extending A1 from `400M → 800M` iters halved Seat 0's LBR gain (`+1.43 pp → +0.67 pp`), while deeper `16M–20M`-iter A2 LBR measured `+1.43 pp` on Seat 1 and `+0.71 pp` on Seat 2 (positive-part `NashConv_LBR ≈ 2.82 pp`, `~0.70 pp`/seat average; raw unclamped sum `2.48 pp` with Seat 3 at `−0.34 pp`), reflecting the A1-vs-A2 Turn-5 wrap-around memory gap (tabular A2 itself has `>10⁹` states and exhausts 32M rows in seconds).
  - All 10 primary production solves (`4.6B` traversals) completed `200` Linear-CFR epochs (`max_visits ≤ 2.21M`), and the extended `P = 4` `400M → 800M` check (`+0.4B` traversals, `5.0B` total) completed `400` Linear-CFR epochs (`max_visits = 4.08M`); every solve had `rows_over_24bit = 0` (`<< 2²⁴`).

## Tooling

This directory contains a 7-crate Rust workspace (`crates/`), shared solver/storage/RNG/eval libraries in [`../libs/`](../libs/), and helper scripts (`scripts/`):

- `../libs/game-rng` — Deterministic `SplitMix64` / `Xoshiro256PlusPlus` PRNG and seed derivation.
- `../libs/game-store` — Lock-free atomic float arena (`f32` / `f64-store`), dense & open-addressing tables, single-winner CAS lazy Linear-CFR epoch scaling, atomic checkpoints.
- `../libs/game-cfr` — Generic External-Sampling MCCFR engine, strict `≤ 21`-thread Rayon pool cap, Kuhn poker verification.
- `../libs/game-eval` — Online/paired CRN statistics, atomic file/JSON writers, Linux RSS reporting.
- `crates/ld-core` — Game rules, `BidId`/`FaceRank`/`WildState`/`PubState`, exact 252-hand combinatorics, binomial survival tables.
- `crates/ld-abs` — Bit-packed A1/A2 infoset keys, lossless bijective A1 dense indexer, stack-allocated action lists, naive-`q` fallback policy.
- `crates/ld-exact` — Exact extensive-form tree, full-tree CFR+, and exact best-response / NashConv oracle for tiny verification games.
- `crates/ld-game` — Canonical `OpenCw` / `NextOnly` round state machine, Liar's Dice MCCFR traversal, seat-continuation payoffs, `BlueprintPolicy`.
- `crates/ld-eval` — Parallel self-play telemetry, paired CRN evaluator, A2 `FullLegal` LBR certifier, off-equilibrium cross-play, CSV/JSON exporters.
- `crates/ld-human` — Tiered human policy family `H(θ)` (`H1`/`H2`/`H3`), blueprint seeding, CRN successive-halving coordinate search (per-`P` & universal).
- `crates/ld-cli` — Unified CLI (`tiny`, `calibrate`, `solve`, `lbr`, `eval`, `compare-models`, `human`, `continuation`).
- `scripts/lp_check.py` — Independent `scipy` HiGHS sequence-form LP verification for Tiny T2.
- `scripts/run_all.sh` / `scripts/run_production.sh` — End-to-end resumable solve, LBR, evaluation, distillation, and continuation pipeline drivers (large outputs stay gitignored under `out/`).

### Quick Commands

```bash
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
cargo run --release -p ld-cli -- tiny --threads 20
uv run --with scipy --with numpy python3 scripts/lp_check.py
```
