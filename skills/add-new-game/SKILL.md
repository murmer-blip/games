---
name: add-new-game
description: Onboard a new turn-based strategic game, clarify edge cases, design and run a game-theoretic or simulation solver, distill human-memorizable strategies, and document the game and results in its folder README. Use when adding a new game to this repository or deriving an optimal strategy for a new game.
---

# Add New Game

End-to-end workflow for specifying a new game, deriving its optimal (often mixed) strategy, distilling human-memorizable versions, and documenting the result.

## Workflow

### 1. Gather Rules & Interrogate Edge Cases
1. Ask the user to describe the game and how it is played.
2. **Before designing or coding anything**, interrogate the user for ambiguities, omissions, and edge cases until the rules are 100% unambiguous. Check:
   - **Players & turn structure:** Supported player counts (`P`), turn order, starting-player rule, and whether players can act out of turn or simultaneously (plus priority/tie-breaking if multiple players act).
   - **Information & randomness:** Private vs. public state, random draws/deals, whether hidden state is revealed at round end.
   - **Action constraints:** Minimum/maximum legal moves, strict progression rules, forced terminal moves, and special state-changing actions or exceptions.
   - **Resolution & payoffs:** Exact win/loss/tie conditions, scoring (zero-sum, constant-sum, general-sum), and whether there is any bonus beyond avoiding loss.
   - **Multi-round structure:** Independent single rounds vs. carryover state (elimination, scores, loser-starts-next-round), and whether the user cares about one isolated round vs. repeated play.
3. Confirm the finalized ruleset with the user.

### 2. Create Game Folder & Rules README
1. Create `<game>/` at the repository root (lowercase, short slug).
2. Write `<game>/README.md` with:
   - A concise, plain-English summary of how the game is played, all rules/constraints, and the goal.
   - An empty `## Optimal Strategy` section (placeholder until solving finishes).
3. Update the games index in the root `README.md`.

### 3. Design Solving Approach & Summarize Plan
1. Analyze the game structure (state/infoset count, player count, hidden information, symmetries, exact solvability vs. simulation) and choose the strongest solving methodology. See [APPROACHES.md](APPROACHES.md) for proven candidate approaches and verification patterns worth considering.
2. Briefly tell the user:
   - **What** approach you chose (and why it fits this game).
   - **How** you will implement, verify (including small-game sanity checks and exploitability measurement), and distill it into human-memorizable rules.
   - **How long** the simulations/solves are expected to take (and what core/memory limits you will use).

### 4. Implement, Verify, Simulate & Distill
1. Implement the game rules and solver in `<game>/` (prefer a fast compiled language such as Rust for heavy simulation; keep heavy artifacts in `<game>/out/`).
2. Verify rules with unit/property tests and cross-check the solver on a scaled-down exact instance (e.g., exact LP or full-tree solver) before launching long runs.
3. Calibrate throughput on a short probe, run the solver to convergence with atomic checkpointing, and certify exploitability (exact or learned best response).
4. If the game is played repeatedly, evaluate any divergence between single-round and repeated-round optimal play (mixing requirements, opponent observability, seat-continuation effects, or coalition/off-equilibrium dynamics).
5. Fit and benchmark one or more compact **human-memorizable strategies** (from a bare-bones few-number rule up to a mixed tabletop heuristic), quantifying their EV loss and exploitability gap against the full solver strategy.

### 5. Report Results & Update README
1. Present the user with:
   - The full optimal (mixed) strategy and key behavioral frequencies/thresholds.
   - The human-memorizable version(s), how to memorize/apply them at the table, and their measured performance gap vs. optimal.
   - Any notable differences between single-round and repeated-round play, plus exploitability/verification metrics.
2. Write the human-memorizable version(s) and a concise summary of the full optimal strategy into the `## Optimal Strategy` section of `<game>/README.md`.
