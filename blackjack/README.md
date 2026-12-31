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

*(Optional rule variants — **H17**, **Late Surrender**, **1/2/8-deck shoes**, **No-DAS**, **Resplit Aces**, and **6:5 Blackjack** — are **off by default** and analyzed in their own section below.)*

---

## Optimal Strategy

Derived via an **exact finite-shoe combinatorial Dynamic Programming (DP) solver** (`bj-solver`) across all `550` initial `(card1, card2, dealer upcard)` deals with exact finite-shoe dealer outcome distributions and multi-hand resplit recursion, independently verified over **50,000,000 fresh-shoe hands** and **50,000,000 cut-card (75% penetration) shoe hands**, plus **20,000,000 paired CRN hands** per human-memorizable strategy.

Under standard 6-deck S17 DAS 3:2 rules, optimal Basic Strategy achieves an **exact EV of `−0.4026%`** (a **house edge of `0.4026%`**, or ~`40¢` per `$100` wagered). **Never take Insurance** — its exact EV is **`−7.3955%`** (`−23/311`).

### Quick-Reference Human-Memorizable Strategies

#### Tier 1 — Minimal 5-Line Core (`H1`, Memorizable in 30 Seconds)

- **Hard:** Stand on `17+`. Stand on `13–16` vs dealer `2–6`; otherwise Hit.
- **Double:** Double `10` vs `2–9`, and `11` vs `2–T`.
- **Soft:** Stand on `Soft 18+`; Hit `Soft 17` and below.
- **Pairs:** Always split `A,A` and `8,8` (never split anything else).
- **Insurance:** Never.

*Performance:* **`−0.4875%`** EV loss vs. exact optimal (total house edge `~0.89%`), already saving **`~4.8%–5.1%`** over naive intuition (`MimicDealer` / `NeverBust`).

#### Tier 2 — Compact Tabletop Rule (`H2`, Recommended Effort/EV Sweet Spot)

Uses clean, quirk-free ranges and captures **`>95%`** of the remaining gap to perfection (**only `−0.0207%`** EV loss, ~`2¢` per `$100` wagered):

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

| Policy | Chart Mismatches | Paired CRN vs. Optimal | Total House Edge | Most Expensive Mistakes (Single-Cell EV Loss) |
|---|---:|---:|---:|---|
| **`H3`** *(Complete 6D S17 Mnemonic)* | **0** | **`+0.0000% ± 0.0000%`** | **`0.4026%`** | None (exact optimal TD basic strategy) |
| **`H2`** *(Compact Tabletop)* | 7 | **`−0.0207% ± 0.0056%`** | **`0.4233%`** | `3,3 vs 7` (`−10.2%`), `2,2 vs 7` (`−9.8%`), `4,4 vs 6` (`−4.0%`) |
| **`H1`** *(Minimal 5-Line Core)* | 60 | **`−0.4875% ± 0.0194%`** | **`0.8901%`** | `7,7 vs 6` (`−40.3%`), `6,6 vs 6` (`−33.1%`), `7,7 vs 5` (`−32.3%`) |
| `MimicDealer` *(naive baseline)* | 131 | `−5.2999% ± 0.0378%` | `5.7025%` | Never doubles/splits; hits `12–16` vs `2–6` |
| `NeverBust` *(naive baseline)* | 138 | `−5.6293% ± 0.0379%` | `6.0319%` | Stands `12–16` vs `7–A`; never doubles/splits |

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

### Single-Round vs. Repeated-Shoe Play & Verification

- **Exact vs. 50M-hand Monte Carlo (`bj-cli verify --hands 50000000`):**
  - Exact 6D S17 DAS TD EV: **`−0.4026%`** (2-card Composition-Dependent EV is identical to `0.0001%` in a 6-deck shoe; infinite-deck limit is `−0.5117%`).
  - **50,000,000 fresh-shoe hands:** **`−0.4231% ± 0.0320%`** (`95% CI: [−0.4551%, −0.3911%]`, `z = −1.26`).
  - **50,000,000 cut-card shoe hands (75% penetration):** **`−0.4274% ± 0.0320%`** (`95% CI: [−0.4594%, −0.3954%]`, `z = −1.52`).
  - **Outcome rates (fresh shoe):** Win `43.35%`, Push `8.77%`, Loss `47.88%`, Natural BJ `4.75%`, Double `10.26%`, Split `2.48%`, Avg Wager `1.1317` units/hand, SD `1.1541` units/hand.
- **No mixing needed:** Against a fixed-policy dealer, optimal play is strictly deterministic (pure).
- **Repeated-shoe note:** Under flat betting without tracking dealt cards, a 75%-penetration cut-card shoe has the exact same expected value as independent fresh-shoe deals (confirmed above). Only **card counting** (tracking remaining high-vs-low card composition across rounds and varying bet size + count-dependent index plays, including Insurance when tens exceed `1/3` of remaining cards) can overcome the `0.40%` house edge.

---

### Optional Variants (Off by Default)

The CLI supports non-default rule flags (`--h17`, `--late-surrender`, `--decks <N>`, `--no-das`, `--resplit-aces`, `--bj-payout-6to5`). Below is the exact EV shift and every Basic Strategy cell change relative to standard **6D S17 3:2 DAS Split4 NRSA NS (`−0.4026%`)**:

| Variant | CLI Flag(s) | Exact EV | Delta vs. Standard | Changed Cells | Exact Strategy Shifts |
|---|---|---:|---:|---:|---|
| **H17** *(dealer hits soft 17)* | `--h17` | `−0.6162%` | **`−0.2136%`** | 3 | `11 vs A`: `H → Dh`; `A,7 vs 2`: `S → Ds`; `A,8 vs 6`: `S → Ds` |
| **Late Surrender (LS)** | `--late-surrender` | `−0.3313%` | **`+0.0713%`** | 4 | `15 vs T`: `H → Rh`; `16 vs 9, T, A`: `H → Rh` |
| **H17 + Late Surrender** | `--h17 --late-surrender` | `−0.5294%` | **`−0.1268%`** | 10 | H17 shifts + `15 vs T, A`, `16 vs 9, T, A`, `17 vs A (Rs)`, `8,8 vs A (Rp)` |
| **Single-Deck (1D)** | `--decks 1` | **`+0.1707%`** | **`+0.5732%`** | 12 | Double `8 vs 5–6`, `9 vs 2`, `11 vs A`, `A,3 vs 4`, `A,6 vs 2`; Stand `A,7 vs A`, `7,7 vs T`; Split `3,3 vs 8`, `4,4 vs 4`, `6,6 vs 7`, `7,7 vs 8` |
| **Double-Deck (2D)** | `--decks 2` | `−0.1805%` | **`+0.2221%`** | 1 | `9 vs 2`: `H → Dh` |
| **Eight-Deck (8D)** | `--decks 8` | `−0.4301%` | **`−0.0275%`** | 1 | `A,2 vs 5`: `Dh → H` |
| **Infinite-Deck** | `--decks 0` | `−0.5117%` | **`−0.1092%`** | 2 | `A,2 vs 5`: `Dh → H`; `A,4 vs 4`: `Dh → H` |
| **No-DAS** | `--no-das` | `−0.5416%` | **`−0.1390%`** | 7 | Stop splitting `2,2 vs 2–3`, `3,3 vs 2–3`, `4,4 vs 5–6`, `6,6 vs 2` (`P → H`) |
| **Resplit Aces (RSA)** | `--resplit-aces` | `−0.3339%` | **`+0.0687%`** | 0 | None (always split `A,A`, now resplit additional Aces too) |
| **6:5 Blackjack** | `--bj-payout-6to5` | **`−1.7623%`** | **`−1.3597%`** | 0 | None — **more than 4× the house edge** (avoid 6:5 tables!) |

---

## Tooling

This directory contains a 5-crate Rust workspace (`crates/`), reusing shared libraries from [`../libs/`](../libs/), plus an end-to-end pipeline script (`scripts/run_all.sh`):

- `../libs/game-rng` — Deterministic `SplitMix64` / `Xoshiro256PlusPlus` PRNG & worker seed derivation.
- `../libs/game-cards` — Shared 52-card `Card` representation and multi-deck `Shoe` (full shuffle + O(cards dealt) lazy fresh-round sampling).
- `../libs/game-eval` — Online/paired CRN statistics, capped Rayon thread-pool builder, atomic JSON writers.
- `crates/bj-core` — Configurable `Rules`, `Hand`, `ShoeCounts`, `Action`, `StrategyTable`, and `BjPolicy` trait.
- `crates/bj-solver` — Exact infinite-deck DP solver, exact finite-shoe combinatorial DP solver (exact finite-shoe dealer recursion, TD/CD extraction, resplit recursion), and rule-variant diff engine.
- `crates/bj-sim` — Parallel full-shoe Monte Carlo simulator (`FreshShoe` & `CutCardShoe`) and zero-allocation Paired CRN evaluator.
- `crates/bj-human` — Tiered `H1` / `H2` / `H3` human-memorizable strategies, naive baselines (`MimicDealer`, `NeverBust`), and per-cell mistake analysis.
- `crates/bj-cli` — Unified CLI (`solve`, `verify`, `variants`, `human`, `all`).
- `scripts/run_all.sh` — Runs tests, clippy, and the full solver/verification/variant/human pipeline (JSON artifacts saved under gitignored `out/`).

### Quick Commands

```bash
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
cargo run --release -p bj-cli -- solve
cargo run --release -p bj-cli -- solve --h17 --late-surrender
./scripts/run_all.sh
```
