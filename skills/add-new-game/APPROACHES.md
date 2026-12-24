# Candidate Solving & Distillation Approaches

Choose the methodology that best fits the game's player count, information structure, and tree size. Do not force a heavy simulation method when an exact closed-form or LP solution exists, and do not assume a closed form exists when the state space explodes.

## 1. Exact & Analytical Methods (Prefer When Feasible)

- **Closed-form / Backward Induction / Dynamic Programming:** Best for small perfect-information games, single-agent stochastic optimization, or isolated endgame subgames.
- **Sequence-Form Linear Programming (LP):** Exact polynomial-time Nash equilibrium for **2-player zero-sum / constant-sum** imperfect-information games up to ~tens of thousands of infosets (e.g., via `scipy.optimize.linprog` / HiGHS). Always useful as an independent ground-truth oracle on a scaled-down 2-player instance even when the full game is larger.
- **Full-Tree CFR+ (with linear averaging):** Fast exact solver for small-to-medium extensive-form games (including 3+ players) where all deals/histories can be enumerated in memory.
- **Parallel Analytical Sub-Track:** Even when the full game requires simulation, derive closed-form sub-results alongside the solver:
  - Exact tail/outcome probability tables conditioned on private information.
  - Dominance lemmas (e.g., when passing/waiting weakly dominates acting immediately, or when out-of-turn interrupts are strictly rational).
  - Scaling laws across player counts (`P`) via central-limit approximations to predict compact threshold structure.
  - Theoretical repeated-game effects (e.g., stationary seat-rotation Markov chains or discounted continuation fixed points).

## 2. Large Imperfect-Information Games (Simulation / Self-Play)

When exact enumeration is infeasible (large private hand space, deep action histories, or `P ≥ 3` players):

- **External-Sampling MCCFR with Linear-CFR Weighting:**
  - Strong default for tabular imperfect-information games. Traverse all actions for the active traverser and sample one action at non-traverser/chance nodes; apply Linear-CFR epoch discounting (e.g., 100–200 epochs with lazy per-row scaling).
  - Avoid CFR+ under Monte Carlo sampling (variance degrades convergence).
  - For symmetric roles across `P` seats, share a single table keyed by **relative role/offset** to multiply sample efficiency.
  - Use lock-free atomic float arenas (`f32` with visit-count monitoring against `2²⁴`, or `f64` if hot rows exceed `2²⁴` visits) and periodic quiescent atomic checkpoints.
- **State & Action Abstraction:**
  - Preserve private information losslessly whenever compact; be cautious with symmetry reductions if action ordering breaks permutation invariance.
  - Design a compact primary training abstraction (**A1**) capturing the standing state, relative role, key mode flags, recent action transitions, and opponent claim counts, plus a richer verification abstraction (**A2**) with deeper history.
  - Prune dominated extreme actions during training if needed, while keeping a naive probability-based fallback for unvisited states.
- **Alternative Self-Play Families (When Tabular Abstraction Doesn't Fit):**
  - **Deep CFR / Neural Fictitious Self-Play (NFSP) / Policy-Space Response Oracles (PSRO):** Consider when continuous states or huge private spaces cannot be indexed tabularly.
  - **MCTS / Determinized Search:** Consider for large perfect-information games or as a baseline benchmark (note that naive determinization fails in bluffing/hidden-information games due to strategy fusion).

## 3. Verification & Exploitability Certification

In multiplayer (`P ≥ 3`) games, CFR/MCCFR has no theoretical guarantee of converging to a Nash equilibrium (only coarse correlated equilibrium in general). Rigor comes from **a-posteriori verification**:

1. **Unit & Property Tests:** Brute-force check rules, state transitions, probabilities, and payoff conservation (`sum of payoffs`).
2. **Tiny-Game Exact Oracle:** Scale the exact same engine down to tiny 2- and 3-player variants; verify CFR+ matches an independent LP within `1e-4`, MCCFR hits tight exact exploitability/NashConv, and the approximate best-response evaluator recovers `≥ 90%` of exact best-response gain without exceeding it beyond its confidence interval.
3. **Phase-0 Throughput Calibration:** Run short timed probes at the smallest and largest `P` before committing hours of compute, verifying memory footprint, visit counts, and epoch schedule.
4. **Learned Best Response (LBR) Certification:** Freeze `P − 1` seats on the trained blueprint and train a single deviating seat using a **finer abstraction (A2)** and the **full legal action set**. Evaluate each seat with paired **Common Random Numbers (CRN)** to get tight confidence intervals. Note explicitly that LBR is a lower bound on true exact exploitability; escalate to finer training abstraction if any seat exceeds the exploitability gate.
5. **Cross-Play & Robustness:** Benchmark the blueprint against off-equilibrium archetypes (over-aggressive, overly passive/honest, deterministic minimum-step) to quantify who absorbs variance in multiplayer tables.

## 4. Single-Round vs. Repeated-Round Analysis

Explicitly check and report whether optimal play changes between one isolated round and repeated play:

- **Observability & Mixing:** If private state is revealed at round end, deterministic policies leak quickly over repeated rounds; quantify the exploitability gap between pure and mixed strategies, and note why external randomness beats hand-correlated pseudo-randomization.
- **Continuation / Seat-Order Effects:** Measure exact seat-by-seat EV asymmetry; if the loser or winner determines next round's starting seat, evaluate the discounted fixed-point continuation shift.
- **Multiplayer Deterrence & Coalitions:** For `P ≥ 3`, note that Nash equilibrium does not guarantee worst-case security against coalitions or persistent targeting.

## 5. Human-Memorizable Policy Distillation

Distill the full solver strategy into a tiered, compact family playable mentally in a few seconds per turn:

- **Tier 1 (Minimal / Core Rule):** 2–4 memorized numbers (e.g., base expectation + own count vs. call/open cutoffs).
- **Tier 2 (Full Deterministic):** Adds key state adjustments (opponent claims, jump rules, special mode triggers, out-of-turn thresholds).
- **Tier 3 (Mixed Tabletop):** Adds simple boundary mixing and controlled bluff frequency for repeated play.
- **Optimization:** Seed parameters from millions of blueprint decisions, then refine via coordinate search with successive halving and Common Random Numbers (both per-`P` and one universal parameter set across all `P`). Select among top EV candidates by lowest LBR exploitability on an all-human table, and report both EV loss vs. the blueprint field and the pure-vs-mixed exploitability gap.
