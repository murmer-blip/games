# Chinese Poker

## Overview & Goal

Played with **4 players** (`P = 4`, primary; solver also supports `P = 2..4`). Every player is dealt **13 cards** privately from a standard 52-card deck (no wilds, no draws; in a 4-player game all 52 cards are dealt).

The goal is to **maximize your expected unit score** across pairwise showdowns against all `P − 1` opponents under **1–6 scoring**.

## How to Play

1. **Simultaneous Hand Setting:** Looking only at your own 13 cards, partition them simultaneously into three poker hands:
   - **Front (Top):** **3 cards** — ranked only as **High Card**, **One Pair**, or **Three of a Kind** *(straights and flushes do not count in the 3-card Front hand)*.
   - **Middle:** **5 cards** — standard 5-card poker ranking.
   - **Back (Bottom):** **5 cards** — standard 5-card poker ranking.
2. **No-Foul Rule (`Back ≥ Middle ≥ Front`):** Your Back hand must rank at least as strong as your Middle hand, and your Middle hand must rank at least as strong as your Front hand (for comparing 3-card Front against 5-card Middle, Front is treated as having two virtual kickers below `2`, e.g., `A-A-K` in Front is weaker than `A-A-K-3-2` in Middle, and `2-2-2` Trips in Front beats `A-A-K-K-Q` Two Pair in Middle and would foul).
   - If you violate `Back ≥ Middle ≥ Front`, your hand is **fouled (mis-set)** and automatically loses **−6 units** to every non-fouled opponent (`0` against another fouled hand). Every 13-card hand has at least one legal non-fouling setting, so fouling is strictly dominated.
3. **Showdown & 1–6 Scoring (Default):** All players reveal their three hands simultaneously and compare pairwise against every opponent (`P − 1` matchups per round):
   - **+1 unit** for each line won (`Front`, `Middle`, `Back`), **−1 unit** for each line lost, **0** for ties.
   - **+3 bonus units (Scoop / Sweep):** Winning **all 3 lines** (`+1, +1, +1`, with no ties) against an opponent awards a `+3` sweep bonus for **+6 units total** (opponent loses **−6 units**).
   - Pairwise payoffs between two non-fouling hands lie in `{−6, −2, −1, 0, +1, +2, +6}`. The game is strictly **zero-sum** and **completely symmetric** across all seats.

*(Optional variants — **Royalties** and **Naturals** — are **off by default** and covered in their own section below.)*

---

## Optimal Strategy

Derived via **1.5 million** primary 4-player External-Sampling MCCFR traversals (`200` Linear-CFR epochs, `10,306` active A1 infosets, `0.036%` fallback rate) plus a `500K`-iteration `P = 2` equivalence check, evaluated over **200,000 self-play rounds** (`800,000` hands) and **100,000 paired CRN cross-play rounds**, and certified with **A2 + FullPareto Learned Best Response (LBR)** and an **unabstracted per-hand card-removal Best-Response oracle**.

### Quick-Reference Human-Memorizable Strategy (5-Second Table Rule)

Because every 13-card hand has a small set of meaningful valid settings (typically 2–6), the cleanest way to play near-optimal Chinese Poker mentally is a **point-score table**: add `Front + Middle + Back` points for each candidate setting and pick the highest total (breaking ties by higher kickers).

#### Tier 1 — Universal 3-Number Core Rule (`H1`)

Memorize **three anchor numbers: `3 / 4 / 4`** (`Front Pair = 3`, `Middle Two Pair = 4`, `Back Flush = 4`), with `+1 / +2` steps around them:

- **Front:** `A-high = 1`, **Low Pair (`22–66`) = `3`**, Mid Pair (`77–JJ`) = `4`, High Pair (`QQ–AA`) = `5`, Trips = `7`.
- **Middle:** One Pair = `1`, **Two Pair = `4`**, Trips = `6`, Straight+ = `7`.
- **Back:** Two Pair = `1`, Trips = `2`, Straight = `3`, **Flush = `4`**, Full House+ = `6`.

Pick the valid (`Back ≥ Middle ≥ Front`) setting with the highest total score.

#### Tier 2 — Tuned 3-Row Point Table (`H2`, Recommended for Serious Play)

CRN coordinate search against the equilibrium blueprint refines `H1` into this compact 3-row table (all values in clean `0.5`-point steps):

| Line | High Card | One Pair | Two Pair | Trips | Straight | Flush | Full House+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Front** *(3 cards)* | `≤K`: **0** · **`A`-hi: 2.5** | `22–66`: **3.5** · `77–JJ`: **4.5** · `QQ–AA`: **6.0** | — | **6.0** | — | — | — |
| **Middle** *(5 cards)* | **0** | `22–99`: **1.0** · `TT–AA`: **2.0** | **4.5** | **6.0** | **7.0** | **7.5** | **7.5** |
| **Back** *(5 cards)* | **0** | **0** | **1.5** | **3.0** | **3.0** | **5.0** | **8.5** |

*(Break equal totals by higher primary kicker, favoring Front > Middle > Back.)*

**Key Tabletop Takeaways Encoded by `H2`:**
1. **Never punt Front below Ace-high if it's cheap:** Jumping Front from `≤K-high` (`0`) to `A-high` (`2.5`) or a Pair (`3.5–6.0`) is worth more than upgrading Back from Two Pair (`1.5`) to Straight (`3.0`).
2. **Two Pair in the Middle (`4.5`) is the workhorse:** It beats ~65% of equilibrium Middle hands (`+2.5` points over High Pair in Middle). Frequently split a weak Back Straight (`3.0`) or weak Two Pair if it upgrades Middle to Two Pair (`4.5`) and Front to a Pair (`3.5+`).
3. **Straight in Back (`3.0`) is fragile, Full House in Back (`8.5`) is sacred:** Over 62% of equilibrium Back hands are Flush or better, so a Back Straight loses more often than it wins. Conversely, a Full House (`8.5`) wins ~85%+ of Back matchups and should almost never be broken unless doing so creates massive upgrades on *both* Front and Middle.
4. **Give up MaxBack over half the time:** On hands with multiple valid Pareto settings, equilibrium chooses a non-MaxBack setting **`51.1%`** of the time — blindly maximizing Back loses **`−3.83 units/hand`**!

#### Tier 3 — Repeated-Play Tabletop Notes (`H3`)

Unlike sequential bluffing games (such as Liar's Dice), Chinese Poker is a **simultaneous-move Bayesian game** with `6.35 × 10¹¹` hands. Because opponents must lock in their own setting before seeing yours, deterministic optimal setting rules cannot be "read" mid-hand; **pure `H2` is already near-unexploitable** (`A2 LBR ≤ 0`). Optional boundary mixing (`H3`: mix 70/30 when top-2 settings are within `0.5` points) is only useful against opponents actively tracking your exact split tendencies over hundreds of hands, and costs ~`0.28` units/hand relative to pure `H2` because most `0.5`-point gaps are real EV differences rather than true indifferences.

#### Memorizable Strategy Performance (`P = 4`, 80K–100K Paired CRN Rounds)

| Policy | Action Space | EV vs. A1 Blueprint (`units/hand`) | All-Human A2 LBR Gain (`units/hand`) | Notes |
|---|---|---:|---:|---|
| **`H1`** *(3-number `3/4/4` rule)* | Full Pareto | **`+0.201 ± 0.016`** | `−0.262 ± 0.019` *(≤ 0)* | Beats coarse A1 blueprint by using full Pareto frontier |
| **`H2`** *(3-row point table)* | Full Pareto | **`+0.289 ± 0.017`** | `−0.309 ± 0.020` *(≤ 0)* | Captures ~67% of unabstracted card-removal BR gap |
| **`H3`** *(`H2` + `0.5`-pt boundary mix)* | Full Pareto | **`+0.009 ± 0.015`** | `−0.019 ± 0.021` *(≤ 0)* | Mixing hurts EV slightly because pure setting dominates |
| `MaxBackOnly` *(off-eq archetype)* | Full Pareto | `−3.827 ± 0.031` | — | Severely punished on Front & Middle |
| `MaxFrontOnly` *(off-eq archetype)* | Full Pareto | `−2.884 ± 0.032` | — | Severely punished on Back & Middle |

*(Note: `H1` and `H2` score positive EV against the 8-action tabular A1 blueprint because `H1`/`H2` evaluate the complete unabstracted Pareto frontier of up to 24 settings with exact hand categories and kickers, avoiding A1's bucket-averaging loss. Negative A2 LBR values indicate the 200K-iter A2 LBR learner could not find a profitable deviation over pure `H1`/`H2`.)*

---

### Full Optimal Strategy Summary (`P = 4`, 200K Self-Play Rounds = 800,000 Hands)

#### Equilibrium Hand Distributions by Line

| Hand Category | Front *(3 cards)* | Middle *(5 cards)* | Back *(5 cards)* |
|---|---:|---:|---:|
| **High Card** | **46.53%** *(A: 22.3%, K: 11.9%, Q: 6.3%, ≤J: 6.0%)* | 1.84% | 0.00% |
| **One Pair** | **52.77%** *(QQ–AA: 22.9%, 77–JJ: 21.8%, 22–66: 8.0%)* | **32.90%** | 1.93% |
| **Two Pair** | — | **31.73%** | 11.71% |
| **Three of a Kind** | 0.69% | 11.88% | 1.08% |
| **Straight** | — | 14.59% | **23.26%** |
| **Flush** | — | 6.58% | **30.49%** |
| **Full House** | — | 0.47% | **28.37%** |
| **Four of a Kind** | — | 0.01% | 2.31% |
| **Straight Flush** | — | <0.001% | 0.86% |

- **Line win / tie rates (symmetric self-play):** Front `49.79%` win (`0.42%` tie), Middle `49.90%` win (`0.21%` tie), Back `49.73%` win (`0.54%` tie).
- **Pairwise scoop rate:** **`11.27%`** of pairwise matchups end in a 6-unit sweep (roughly 1 in 9 matchups).
- **Foul rate:** **`0.00%`**.
- **Seat symmetry (`P = 4`):** All four seats have EV statistically indistinguishable from `0.00` (`[+0.008, −0.015, −0.008, +0.014] ± 0.015`).

#### Exact `P = 2, 3, 4` Equivalence Theorem

Under standard 1–6 scoring (without a 4-player-only "home run / scoop all 3 opponents" bonus), player `i`'s expected payoff against `P − 1` symmetric opponents is:

$$\mathbb{E}[u_i(a_i, \sigma_{-i}) \mid h_i] = (P - 1) \cdot \mathbb{E}_{h_{\text{opp}} \mid h_i}[\text{payoff}(a_i, \sigma(h_{\text{opp}}))]$$

Because every opponent's marginal 13-card hand conditioned on `h_i` is identically distributed (uniformly 13 cards from the remaining 39), **any symmetric Nash equilibrium of 2-player Chinese Poker is simultaneously a symmetric Nash equilibrium of 3-player and 4-player Chinese Poker**, with all EVs scaling linearly by `(P − 1)`. Our independent `P = 2` solve (`500K` iterations) confirms this empirically:
- Front One Pair: `52.74%` (`P = 2`) vs `52.77%` (`P = 4`)
- Non-MaxBack rate: `51.31%` (`P = 2`) vs `51.09%` (`P = 4`)
- `MaxBackOnly` EV loss: `−1.256` (`P = 2`) × `3 = −3.768` vs `−3.827` (`P = 4`).

---

### Single Isolated Round vs. Repeated Play

- **No seat-order or continuation asymmetry:** Unlike turn-based games where first-mover or loser-opens-next effects shift equilibrium, Chinese Poker is completely symmetric across seats and independent across rounds.
- **Purification (near-pure equilibrium):** Because all settings are revealed simultaneously with no intermediate betting actions, opponents cannot react to your setting on the current hand. Over repeated sessions, the only way an opponent can exploit you is if your aggregate setting distribution is systematically mis-calibrated (e.g., over-setting Back or under-setting Front). A well-calibrated deterministic rule like **`H2`** remains strong in both single-round and repeated play.
- **Card removal (blockers):** The main source of remaining EV beyond `H2` (the gap up to the `+0.431`-unit unabstracted card-removal BR oracle) is **card-removal / kicker awareness** — e.g., holding three Aces slightly lowers the chance an opponent has Aces in Front, and holding 6+ cards of one suit slightly reduces opponent Back Flush frequency.

---

### Verification & Exploitability Summary

- **Tiny-game exact oracle (`cp-cli tiny`, all PASS):**
  - Kuhn poker (`libs/game-cfr`): `ev_p0 = −0.055550` vs exact `−1/18 = −0.055556`, exact exploitability `1.37e-3 < 2e-3`.
  - Tiny Chinese Poker `T2` (`P = 2`, 10-card deck, 45 canonical hands): exact CFR+ BR `5.45e-6 < 1e-4`; ES-MCCFR exact BR `3.72e-4 < 5e-3`.
  - Tiny Chinese Poker `T3` (`P = 3`, 12-card deck, 31 canonical hands): exact CFR+ BR `4.17e-7 < 1e-4`; ES-MCCFR exact BR `6.87e-6 < 5e-3`; LBR recovers **`99.999%`** of exact BR gain against uniform.
- **Full-game (`P = 4`) LBR & Card-Removal BR (`1.5M`-iter A1 blueprint, 200 Linear-CFR epochs, `max_visits = 21,110`, `rows_over_24bit = 0`):**
  - **A2 + FullPareto LBR (`500K` train iters, `100K` paired CRN rounds):** **`+0.011 ± 0.015 units`** (`95% CI: [−0.004, +0.026]`, i.e., **`+0.0036 units/opponent`** — statistically indistinguishable from 0).
  - **Unabstracted per-hand card-removal BR oracle (`2,000` hands × `400` split-sample opponent draws):** **`+0.431 ± 0.031 units`** (`+0.144 units/opponent`), measuring the exact ceiling available from full 13-card kicker & card-removal precision beyond the 8-action A1 abstraction (of which `H2` already recovers `+0.289` units!).

---

### Optional Variants (Off by Default)

The CLI exposes two optional variant flags — **`--royalties`** and **`--naturals`** — both **disabled by default** in standard 1–6 play:

1. **Royalties (`--royalties`):** Awards extra units on top of 1–6 line scores for non-fouled monster hands (Classic schedule: Front Trips `+3`; Middle Full House `+2`, Quads `+8`, Straight Flush `+10`, Royal Flush `+20`; Back Quads `+4`, Straight Flush `+5`, Royal Flush `+10`).
   - **How strategy shifts (measured via `500K`-iter `P = 4 --royalties` solve & `100K`-round eval):**
     - **Middle Full House triples** (`0.47% → 1.44%`, `3.06×`): players aggressively build Full Houses in Middle whenever Back can hold a stronger Full House or Quads/SF.
     - **Back Quads (`2.31% → 2.90%`, `+26%`) and Back Straight Flushes (`0.86% → 1.09%`, `+28%`)** are almost never broken to bolster Front/Middle, because keeping `+4` to `+10` royalty units dominates a 1-unit line upgrade.
     - **Front One Pair drops (`52.77% → 50.85%`)** while **Front Trips rises (`0.69% → 0.72%`)**, and the non-MaxBack rate falls (`51.09% → 48.19%`).
     - In `H2` point terms, add roughly `+3` to Front Trips, `+2` to Middle Full House, and `+4/+6` to Back Quads/SF.
2. **Naturals (`--naturals`):** Allows declaring qualifying 13-card hands before showdown — **Dragon** (`A–2`, `+13`/opp), **Three Flushes** (`+3`/opp), **Six Pairs** (`+3`/opp) — collecting an automatic bonus without playing the three lines.
   - **How strategy shifts:** When dealt a Natural, declaring it is almost always optimal except with an ultra-monster Six Pairs or Three Flushes that has a high probability of scooping (`+6`) or collecting large royalties (`--royalties` + `--naturals` combined).

---

## Tooling

This directory contains a 7-crate Rust workspace (`crates/`), reusing shared libraries from [`../libs/`](../libs/), plus helper scripts (`scripts/`):

- `../libs/game-rng` — Deterministic `SplitMix64` / `Xoshiro256PlusPlus` PRNG & Fisher-Yates shuffle.
- `../libs/game-store` — Lock-free atomic float arena, `DenseTable` / `HashTable`, lazy Linear-CFR epoch scaling, atomic checkpoints.
- `../libs/game-cfr` — Generic External-Sampling MCCFR engine, strict thread-pool cap, Kuhn poker reference.
- `../libs/game-eval` — Online/paired CRN statistics, atomic file/JSON writers, Linux RSS reporting.
- `crates/cp-core` — 52-card deck, exact 3-card & 5-card monotonic poker evaluators, 1–6 scoring (+ optional royalties/naturals), fast Pareto-undominated candidate generator.
- `crates/cp-abs` — Canonical 8-action `Abstract` & 24-action `FullPareto` selectors, A1/A2 bit-packed infoset keys, fallback heuristic.
- `crates/cp-exact` — Tiny Chinese Poker (`T2`, `T3`) exact CFR+, exact BR / NashConv oracle, and ES-MCCFR/LBR verification.
- `crates/cp-game` — Full 52-card `ChinesePokerGame` (`P = 2..4`), `BlueprintPolicy<S>`, and `LbrDeviatorGame`.
- `crates/cp-eval` — Parallel self-play telemetry, paired CRN evaluator, A2 + `FullPareto` LBR certifier, split-sample card-removal BR oracle, off-equilibrium cross-play.
- `crates/cp-human` — Tiered `H1`/`H2`/`H3` human-memorizable policies and CRN coordinate-search optimizer.
- `crates/cp-cli` — Unified CLI (`tiny`, `calibrate`, `solve`, `lbr`, `eval`, `human`).
- `scripts/lp_check.py` — Independent `scipy` HiGHS LP oracle for Tiny Chinese Poker `T2`.
- `scripts/run_all.sh` — End-to-end resumable solve, LBR, eval, and distillation pipeline (large outputs stay gitignored under `out/`).

### Quick Commands

```bash
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
cargo run --release -p cp-cli -- tiny --threads 4
./scripts/run_all.sh
```
