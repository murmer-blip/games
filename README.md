# Games

Optimal and human-memorizable strategies for turn-based strategic games, derived via exact dynamic programming, game-theoretic analysis, and large-scale simulation.

## Scope

This approach works best for **finite, turn-based games with discrete actions** — including **imperfect-information stochastic games** (hidden hands, private rolls, bluffing, bidding, or sequential challenges), **single-player stochastic decision games** (such as Blackjack), and **small-to-medium perfect-information / stochastic Markov games** where optimal/equilibrium play, mixed strategies, and exploitability can be computed or closely approximated.

## Repository Structure

Each game lives in its own top-level folder (`<game>/`) containing:

- `README.md` — concise rules, goal, and the derived optimal & human-memorizable strategy.
- Solver, simulation, verification, and strategy-distillation tooling for that game.

Shared, game-agnostic libraries live in [`libs/`](libs/): RNG (`game-rng`), playing cards/shoes (`game-cards`), lock-free infoset storage/checkpointing (`game-store`), External-Sampling MCCFR (`game-cfr`), exact Dynamic Programming / value iteration (`game-dp`), exact perfect-information minimax & policy verification (`game-search`), and evaluation/threading/I/O utilities (`game-eval`).

### Games

| Folder | Status |
|---|---|
| [`liarsdice/`](liarsdice/README.md) | Solved (`P = 4..8`, `OpenCw` & `NextOnly`); optimal & memorizable strategies documented |
| [`chinesepoker/`](chinesepoker/README.md) | Solved (`P = 4` primary, `P = 2..4` supported, standard 1–6 scoring + optional royalties/naturals); optimal & memorizable strategies documented |
| [`blackjack/`](blackjack/README.md) | Solved (6-deck S17 3:2 DAS standard + optional H17/LS/ENHC/1D/2D/8D/NDAS/RSA/6:5 variants); exact optimal & memorizable strategies documented |
| [`pig/`](pig/README.md) | Solved (exact 2-player 1-die to `100` primary + configurable target & Two-Dice variants); optimal & memorizable strategies documented |
| [`tictactoe/`](tictactoe/README.md) | Solved completely & exactly (`3×3` standard + optional `misere` & `wild` variants); exact optimal & zero-loss memorizable strategies documented |

## Adding a New Game

See [`AGENTS.md`](AGENTS.md) and the [`add-new-game`](skills/add-new-game/SKILL.md) repo skill for the end-to-end workflow to specify, model, solve, and document a new game.
