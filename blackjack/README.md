# Blackjack

## Overview & Goal

Played by **1 player against a fixed-policy dealer** using a standard **6-deck shoe** (`312` cards, no jokers). Cards `2–10` count at face value, `J/Q/K` count as `10`, and `A` counts as `1` or `11` (whichever yields the highest total `≤ 21`; a hand counting an Ace as `11` is **soft**, otherwise **hard**).

The goal is to **maximize your expected net return per unit wagered** by beating the dealer's final total without exceeding `21` (**busting**).

## How to Play (Standard Default Ruleset)

1. **Deal & Natural Blackjack:** You wager `1` unit and receive two cards; the dealer receives one face-up card (**upcard**) and one face-down **hole card**.
   - A two-card `21` (`A + 10/J/Q/K`) on an unsplit hand is a **Natural Blackjack** and pays **3:2** (`+1.5` units), unless the dealer also has Natural Blackjack (**push**, `0`).
   - **Dealer Peeks for Blackjack (American hole-card rule):** When the dealer's upcard is `A` or `10`-value, the dealer checks the hole card immediately. If the dealer has Natural Blackjack, the round ends immediately (`−1` unit, or `0` if you also have Natural Blackjack) — you never risk extra double or split bets against a dealer natural.
   - **Insurance:** When the dealer shows an Ace, you may optionally place a side bet up to `0.5` units paying `2:1` if the dealer's hole card is a `10`-value.
2. **Player Decisions (if neither side has Natural Blackjack):**
   - **Stand (`S`):** Keep your current total and end your turn on this hand.
   - **Hit (`H`):** Draw one additional card (repeatable until you Stand or bust `> 21`).
   - **Double Down (`D`):** Available on **any two-card hand** (including after splitting — **DAS**). Double your wager on that hand, draw **exactly one** card, and automatically Stand.
   - **Split (`P`):** Available when your two cards have equal Blackjack value (e.g., `8,8` or `K,Q`). Place an equal wager to split into two separate hands, drawing a second card to each.
     - **Split up to 4 hands** total (up to 3 splits).
     - **Double After Split (DAS)** is allowed on non-Ace split hands.
     - **No Resplit Aces / 1 Card on Split Aces:** Splitting `A,A` deals exactly one card to each Ace (no hitting, no doubling, no resplitting); a `10`-value on a split Ace counts as a regular `21` paying `1:1`, not a `3:2` Natural Blackjack.
   - **No Surrender** in the default ruleset.
3. **Dealer Play & Settlement:** If you have at least one non-busted hand, the dealer reveals the hole card and must **Hit on `≤ 16`** and **Stand on all `17`s (`S17`, including soft `17`)**.
   - Each live hand wins `+wager` if the dealer busts or your total exceeds the dealer's, pushes (`0`) on a tie, and loses `−wager` if the dealer's total is higher.

*(Optional rule variants — **H17**, **Late Surrender**, **1/2/8-deck shoes**, **No-DAS**, **Resplit Aces**, **No-Peek / ENHC**, and **6:5 Blackjack** — are **off by default** and analyzed in their own section below.)*

---

## Optimal Strategy

Derived via a **finite-shoe combinatorial Dynamic Programming (DP) solver** (`bj-solver`) that builds the exact per-upcard player hand multiset DAG with exact dealer non-BJ hole-card conditioning and full shoe card removal for every Stand, Hit, Double, and Surrender draw (plus finite-shoe card-removal split/resplit evaluation tracking exact remaining split-rank counts across up to 4 hands — exact for split Aces NRSA and using the standard single-hand exact-removal split model for multi-card non-Ace splits). Independently verified over **200,000,000 fresh-shoe hands** and **200,000,000 cut-card (75% penetration) shoe hands** on 6-deck (plus **100,000,000 hands** per mode on 1-deck), and **20,000,000 paired CRN hands** per human-memorizable strategy.

Under standard 6-deck S17 DAS 3:2 rules, optimal Total-Dependent Basic Strategy achieves an **exact fresh-shoe EV of `−0.4057%`** (a **house edge of `0.4057%`**, or ~`41¢` per `$100` wagered; full Composition-Dependent EV is `−0.4027%`, a `+0.0031%` gain led by hitting `10,2 vs 4`). Under a realistic **75%-penetration cut-card shoe**, the Blackjack **Cut-Card Effect** adds ~`0.02%–0.03%` to the house edge (`−0.4364% ± 0.0160%`, matching the classic `~0.43%` casino house edge). **Never take Insurance** — its exact EV is **`−7.3955%`** (`−23/311`).

### Quick-Reference Human-Memorizable Strategies

#### Tier 1 — Minimal 5-Line Core (`H1`, Memorizable in 30 Seconds)

- **Hard:** Stand on `17+`. Stand on `13–16` vs dealer `2–6`; otherwise Hit.
- **Double:** Double `10` vs `2–9`, and `11` vs `2–T`.
- **Soft:** Stand on `Soft 18+`; Hit `Soft 17` and below.
- **Pairs:** Always split `A,A` and `8,8` (never split anything else).
- **Insurance:** Never.

*Performance:* **`−0.4591%`** EV loss vs. exact optimal (total fresh-shoe house edge `~0.86%`), already saving **`~4.8%–5.2%`** over naive intuition (`MimicDealer` / `NeverBust`).

#### Tier 2 — Compact Tabletop Rule (`H2`, Recommended Effort/EV Sweet Spot)

Uses clean, quirk-free ranges and captures **`>96%`** of the remaining gap to perfection (**only `−0.0165%`** EV loss, ~`1.7¢` per `$100` wagered):

- **Hard:** Stand `17+`; Stand `13–16` vs `2–6`; Stand `12` vs `4–6`; otherwise Hit.
- **Hard Double:** `9` vs `3–6`; `10` vs `2–9`; `11` vs `2–T`.
- **Soft:** Stand `19+`; on `Soft 18`, Double vs `3–6`, Stand vs `2/7/8`, Hit vs `9/T/A`; on `Soft 13–17`, Double vs `4–6`, otherwise Hit.
- **Pairs:** Always split `A,A` and `8,8`; split `9,9` vs `2–6, 8–9`; split `2,2 / 3,3 / 6,6 / 7,7` vs `2–6` (plus `7,7` vs `7`); never split `5,5` or `T,T`.
- **Insurance:** Never.

#### Tier 3 — Complete 6D S17 DAS Mnemonic (`H3`, **Exact Optimal — `0.0000%` EV Loss**)

Adjusts just **7 cells** from `H2` to match the full exact 6-deck S17 DAS basic strategy table with **zero mistakes**:

1. **Soft doubles step down by 1 upcard as your hand weakens:** `A,7` & `A,6` double vs `3–6`; `A,5` & `A,4` double vs `4–6`; `A,3` & `A,2` double vs `5–6`.
2. **Low DAS pair splits:** Split `2,2` and `3,3` up through `7` (`2–7`), and split `4,4` vs `5–6`.

#### Memorizable Strategy Performance (6D S17 DAS, 20M Paired CRN Hands Each)

| Policy | Chart Mismatches | Paired CRN vs. Optimal | Total Fresh-Shoe House Edge | Most Expensive Mistakes (Single-Cell EV Loss) |
|---|---:|---:|---:|---|
| **`H3`** *(Complete 6D S17 Mnemonic)* | **0** | **`+0.0000% ± 0.0000%`** | **`0.4057%`** | None (exact optimal TD basic strategy) |
| **`H2`** *(Compact Tabletop)* | 7 | **`−0.0165% ± 0.0056%`** | **`0.4222%`** | `3,3 vs 7` (`−10.28%`), `2,2 vs 7` (`−9.74%`), `4,4 vs 6` (`−4.36%`) |
| **`H1`** *(Minimal 5-Line Core)* | 60 | **`−0.4591% ± 0.0193%`** | **`0.8648%`** | `7,7 vs 6` (`−40.50%`), `6,6 vs 6` (`−33.23%`), `7,7 vs 5` (`−32.52%`) |
| `MimicDealer` *(naive baseline)* | 131 | `−5.2810% ± 0.0378%` | `5.6867%` | Never doubles/splits; hits `12–16` vs `2–6` |
| `NeverBust` *(naive baseline)* | 138 | `−5.6098% ± 0.0379%` | `6.0155%` | Stands `12–16` vs `7–A`; never doubles/splits |

---

### Full Optimal Basic Strategy Charts (6D S17 3:2 DAS Split4 NRSA Peek)

Legend: **`S`** = Stand, **`H`** = Hit, **`Dh`** = Double if allowed else Hit, **`Ds`** = Double if allowed else Stand, **`P`** = Split.

#### Hard Totals

| Hand | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | T | A |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **17–20** | S | S | S | S | S | S | S | S | S | S |
| **16** | S | S | S | S | S | H | H | H | H | H |
| **15** | S | S | S | S | S | H | H | H | H | H |
| **14** | S | S | S | S | S | H | H | H | H | H |
| **13** | S | S | S | S | S | H | H | H | H | H |
| **12** | H | H | S | S | S | H | H | H | H | H |
| **11** | Dh | Dh | Dh | Dh | Dh | Dh | Dh | Dh | Dh | H |
| **10** | Dh | Dh | Dh | Dh | Dh | Dh | Dh | Dh | H | H |
| **9** | H | Dh | Dh | Dh | Dh | H | H | H | H | H |
| **5–8** | H | H | H | H | H | H | H | H | H | H |

#### Soft Totals

| Hand | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | T | A |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **A,8–A,9 (19–20)** | S | S | S | S | S | S | S | S | S | S |
| **A,7 (18)** | S | Ds | Ds | Ds | Ds | S | S | H | H | H |
| **A,6 (17)** | H | Dh | Dh | Dh | Dh | H | H | H | H | H |
| **A,5 (16)** | H | H | Dh | Dh | Dh | H | H | H | H | H |
| **A,4 (15)** | H | H | Dh | Dh | Dh | H | H | H | H | H |
| **A,3 (14)** | H | H | H | Dh | Dh | H | H | H | H | H |
| **A,2 (13)** | H | H | H | Dh | Dh | H | H | H | H | H |

#### Pairs

| Hand | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | T | A |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **A,A** | P | P | P | P | P | P | P | P | P | P |
| **T,T** | S | S | S | S | S | S | S | S | S | S |
| **9,9** | P | P | P | P | P | S | P | P | S | S |
| **8,8** | P | P | P | P | P | P | P | P | P | P |
| **7,7** | P | P | P | P | P | P | H | H | H | H |
| **6,6** | P | P | P | P | P | H | H | H | H | H |
| **5,5** | Dh | Dh | Dh | Dh | Dh | Dh | Dh | Dh | H | H |
| **4,4** | H | H | H | P | P | H | H | H | H | H |
| **3,3** | P | P | P | P | P | P | H | H | H | H |
| **2,2** | P | P | P | P | P | P | H | H | H | H |

---

### Why Basic Strategy Works: Exact Dealer Terminal Outcomes (6D S17)

Conditioned on no dealer natural blackjack, the exact finite-shoe dealer outcome probabilities explain the entire structure of Basic Strategy — dealer `2–6` bust **`35.4%–42.3%`** of the time (so you stand on stiff `12–16` and double aggressively), while `7–A` bust only **`16.7%–26.2%`** (forcing you to hit stiff hands and accept busting):

| Dealer Upcard | 17 | 18 | 19 | 20 | 21 | **Bust** |
|:---:|---:|---:|---:|---:|---:|---:|
| **2** | 13.97% | 13.44% | 13.00% | 12.40% | 11.84% | **35.35%** |
| **3** | 13.43% | 13.05% | 12.52% | 12.08% | 11.49% | **37.42%** |
| **4** | 13.06% | 12.41% | 12.13% | 11.64% | 11.19% | **39.58%** |
| **5** | 12.18% | 12.24% | 11.76% | 11.18% | 10.79% | **41.84%** |
| **6** | 16.57% | 10.62% | 10.64% | 10.16% | 9.73% | **42.28%** |
| **7** | 36.92% | 13.79% | 7.84% | 7.87% | 7.38% | **26.19%** |
| **8** | 12.89% | 36.00% | 12.87% | 6.92% | 6.95% | **24.37%** |
| **9** | 12.03% | 11.73% | 35.19% | 12.04% | 6.09% | **22.92%** |
| **T** | 12.13% | 12.10% | 12.13% | 36.84% | 3.77% | **23.02%** |
| **A** | 18.81% | 18.92% | 18.89% | 18.94% | 7.74% | **16.70%** |

### Single-Round vs. Repeated-Shoe Play, Cut-Card Effect & Verification

- **Exact solver vs. 200M-hand Monte Carlo (`bj-cli verify --hands 200000000`):**
  - Exact 6D S17 DAS fresh-shoe TD EV: **`−0.4057%`** (full Composition-Dependent EV is **`−0.4027%`**, `+0.0031%` gain, with top 2-card exception `10,2 vs 4: S → H` worth `+0.0751%` on that hand; infinite-deck limit is `−0.5117%`).
  - **200,000,000 fresh-shoe hands (6D):** **`−0.4097% ± 0.0160%`** (`95% CI: [−0.4257%, −0.3937%]`, **`z = −0.48`** — exact agreement).
  - **200,000,000 cut-card shoe hands (6D, 75% penetration):** **`−0.4364% ± 0.0160%`** (`95% CI: [−0.4524%, −0.4204%]`, **`z = −3.76`** vs. fresh-shoe exact).
  - **100,000,000 hands per mode on Single-Deck (`bj-cli verify --decks 1 --hands 100000000 --seed 2027`):**
    - Exact 1D S17 DAS fresh-shoe TD EV: **`+0.1445%`**.
    - Fresh-shoe MC: **`+0.1436% ± 0.0228%`** (`95% CI: [+0.1208%, +0.1663%]`, **`z = −0.08`** — exact agreement).
    - Cut-card 75% MC: **`+0.0269% ± 0.0228%`** (`95% CI: [+0.0041%, +0.0497%]`, **`z = −10.11`** — **`−0.117%` cut-card penalty**).
  - **Outcome rates (6D fresh shoe):** Win `43.35%`, Push `8.77%`, Loss `47.87%`, Natural BJ `4.75%`, Double `10.25%`, Split `2.48%`, Avg Wager `1.1316` units/hand, SD `1.1539` units/hand.
- **No mixing needed:** Against a fixed-policy dealer, optimal play is strictly deterministic (pure).
- **The Blackjack Cut-Card Effect (Repeated-Shoe Play):** Under flat betting without card counting, dealing a **fixed number of rounds** per shoe has the exact same EV as fresh-shoe deals (by card-position exchangeability), **but a card-depth cut card (e.g., 75% penetration) strictly hurts a basic-strategy player**:
  - When high cards (`10`/Ace) come out early, rounds consume fewer cards, allowing **extra rounds** to be dealt out of the depleted, low-card-rich (negative-count) tail before hitting the cut card. Conversely, when low cards come out early, rounds consume more cards and hit the cut card sooner, cutting short high-card-rich (positive-count) shoes.
  - This **Cut-Card Effect** costs a flat-betting player **`~0.02%–0.03%`** in a 6-deck 75%-penetration shoe (`−0.4097% → −0.4364%`) and **`~0.12%`** in a 1-deck 75%-penetration game (`+0.1436% → +0.0269%`), matching published casino benchmarks.
  - Overcoming the house edge in repeated shoe play requires **card counting** (tracking remaining high-vs-low card composition across rounds and varying bet size + count-dependent index plays, including Insurance when tens exceed `1/3` of remaining cards).

---

### Optional Variants (Off by Default)

The CLI supports non-default rule flags (`--h17`, `--late-surrender`, `--decks <N>`, `--no-das`, `--resplit-aces`, `--enhc`, `--bj-payout-6to5`). Below is the exact fresh-shoe EV shift and every Basic Strategy cell change relative to standard **6D S17 3:2 DAS Split4 NRSA NS Peek (`−0.4057%`)**:

| Variant | CLI Flag(s) | Exact Fresh-Shoe EV | Delta vs. Standard | Changed Cells | Exact Strategy Shifts |
|---|---|---:|---:|---:|---|
| **H17** *(dealer hits soft 17)* | `--h17` | `−0.6180%` | **`−0.2122%`** | 3 | `11 vs A`: `H → Dh`; `A,7 vs 2`: `S → Ds`; `A,8 vs 6`: `S → Ds` |
| **Late Surrender (LS)** | `--late-surrender` | `−0.3330%` | **`+0.0727%`** | 4 | `15 vs T`: `H → Rh`; `16 vs 9, T, A`: `H → Rh` |
| **H17 + Late Surrender** | `--h17 --late-surrender` | `−0.5297%` | **`−0.1239%`** | 10 | H17 shifts + `15 vs T, A`, `16 vs 9, T, A`, `17 vs A (Rs)`, `8,8 vs A (Rp)` |
| **Single-Deck (1D)** | `--decks 1` | **`+0.1445%`** | **`+0.5503%`** | 14 | Double `8 vs 5–6`, `9 vs 2`, `11 vs A`, `A,2 vs 4`, `A,3 vs 4`, `A,6 vs 2`, `A,8 vs 6`; Stand `A,7 vs A`, `7,7 vs T`; Split `3,3 vs 8`, `4,4 vs 4`, `6,6 vs 7`, `7,7 vs 8` |
| **Double-Deck (2D)** | `--decks 2` | `−0.1924%` | **`+0.2133%`** | 4 | Double `9 vs 2`, `11 vs A`; Split `6,6 vs 7`, `7,7 vs 8` |
| **Eight-Deck (8D)** | `--decks 8` | `−0.4323%` | **`−0.0266%`** | 0 | None (identical Basic Strategy chart to 6D S17 DAS) |
| **Infinite-Deck** | `--decks 0` | `−0.5117%` | **`−0.1060%`** | 2 | `A,2 vs 5`: `Dh → H`; `A,4 vs 4`: `Dh → H` |
| **No-DAS** | `--no-das` | `−0.5475%` | **`−0.1418%`** | 7 | Stop splitting `2,2 vs 2–3`, `3,3 vs 2–3`, `4,4 vs 5–6`, `6,6 vs 2` (`P → H`) |
| **Resplit Aces (RSA)** | `--resplit-aces` | `−0.3369%` | **`+0.0689%`** | 0 | None (always split `A,A`, now resplit additional Aces too) |
| **No-Peek / ENHC** | `--enhc` | `−0.5175%` | **`−0.1117%`** | 4 | `11 vs T`: `Dh → H`; stop splitting `A,A vs A`, `8,8 vs T, A` (`P → H`) |
| **6:5 Blackjack** | `--bj-payout-6to5` | **`−1.7654%`** | **`−1.3597%`** | 0 | None — **more than 4× the house edge** (avoid 6:5 tables!) |

---

## Tooling

This directory contains a 5-crate Rust workspace (`crates/`), reusing shared libraries from [`../libs/`](../libs/), plus an end-to-end pipeline script (`scripts/run_all.sh`):

- `../libs/game-rng` — Deterministic `SplitMix64` / `Xoshiro256PlusPlus` PRNG & worker seed derivation.
- `../libs/game-cards` — Shared 52-card `Card` representation and multi-deck `Shoe` (full shuffle + O(cards dealt) lazy fresh-round sampling).
- `../libs/game-eval` — Online/paired CRN statistics (`Z_95`), strictly capped Rayon thread-pool builder, atomic JSON writers.
- `crates/bj-core` — Configurable `Rules`, `Hand`, `ShoeCounts`, `Action`, `StrategyTable`, `card_blackjack_value`, and `BjPolicy` trait.
- `crates/bj-solver` — Exact infinite-deck DP solver and finite-shoe combinatorial multiset-DAG DP solver (exact finite-shoe dealer recursion, Peek & ENHC support, exact hole-card conditioning, TD policy iteration, CD exception extraction, finite-shoe card-removal split evaluation, and rule-variant diff engine).
- `crates/bj-sim` — Thread-count-invariant parallel Monte Carlo simulator (`FreshShoe`, `CutCardShoe`, and stationary `InfD`) and Paired CRN evaluator.
- `crates/bj-human` — Tiered `H1` / `H2` / `H3` human-memorizable strategies, naive baselines (`MimicDealer`, `NeverBust`), and per-cell mistake analysis.
- `crates/bj-cli` — Unified CLI (`solve`, `verify`, `variants`, `human`, `all`).
- `scripts/run_all.sh` — Runs tests, clippy, and the full solver/verification (6D 200M + 1D 100M)/variant/human pipeline (JSON artifacts saved under gitignored `out/`).

### Quick Commands

```bash
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
cargo run --release -p bj-cli -- solve
cargo run --release -p bj-cli -- solve --h17 --late-surrender
cargo run --release -p bj-cli -- solve --enhc
./scripts/run_all.sh
```
