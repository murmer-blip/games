# Games

Optimal and human-memorizable strategies for turn-based strategic games, derived via game-theoretic analysis and large-scale simulation.

## Scope

This approach works best for **finite, turn-based games with discrete actions** — especially **imperfect-information stochastic games** (hidden hands, private rolls, bluffing, bidding, or sequential challenges) as well as small-to-medium perfect-information games where equilibrium play, mixed strategies, and exploitability can be computed or closely approximated.

## Repository Structure

Each game lives in its own top-level folder (`<game>/`) containing:

- `README.md` — concise rules, goal, and the derived optimal & human-memorizable strategy.
- Solver, simulation, verification, and strategy-distillation tooling for that game.

Shared, game-agnostic RNG, lock-free infoset storage/checkpointing, External-Sampling MCCFR, exact perfect-information minimax/policy verification, and evaluation/I/O utilities live in [`libs/`](libs/).

### Games

| Folder | Status |
|---|---|
| [`liarsdice/`](liarsdice/README.md) | Solved (`P = 4..8`, `OpenCw` & `NextOnly`); optimal & memorizable strategies documented |
| [`chinesepoker/`](chinesepoker/README.md) | Solved (`P = 4` primary, `P = 2..4` supported, standard 1–6 scoring + optional royalties/naturals); optimal & memorizable strategies documented |
| [`tictactoe/`](tictactoe/README.md) | Solved completely & exactly (`3×3` standard + optional `misere` & `wild` variants); exact optimal & zero-loss memorizable strategies documented |

## Adding a New Game

See [`AGENTS.md`](AGENTS.md) and the [`add-new-game`](skills/add-new-game/SKILL.md) repo skill for the end-to-end workflow to specify, model, solve, and document a new game.
