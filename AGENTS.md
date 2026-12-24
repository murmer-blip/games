# Repository Agent Instructions

This repository derives optimal and human-memorizable strategies for turn-based strategic games, with one top-level folder per game.

## Adding a New Game

Whenever asked to add a new game or derive an optimal strategy for a new game, **use the repo skill [`add-new-game`](skills/add-new-game/SKILL.md)** (also linked under `.agents/skills/`, `.claude/skills/`, and `.gemini/skills/`).

## Conventions

- **One folder per game:** Create `<game>/` at the repo root containing `<game>/README.md` and all game-specific solver/simulation tooling.
- **No cross-game imports (`libs/` for shared code):** Never import code or tooling directly from one `<game>/` folder into another. When functionality is reusable across games, extract it into a top-level `libs/` folder that each game imports instead.
- **README structure:** Every `<game>/README.md` must include a concise plain-English rules and goal section, followed by an `## Optimal Strategy` section updated with the human-memorizable version and summary of the full strategy once solving finishes.
- **Keep large artifacts untracked:** Place binary checkpoints, large simulation outputs, and logs under `<game>/out/` (gitignored) and compiled build outputs under `<game>/target/` (gitignored).
- **No working handoffs in-repo:** Do not commit temporary scratch notes or agent handoff/plan documents into the repository.
