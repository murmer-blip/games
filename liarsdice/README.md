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

<!-- Pending completion of solver runs. -->

## Tooling

This directory contains the Rust workspace (`crates/`) and scripts (`scripts/`) used to verify rules, solve equilibrium strategies across `P = 4..8`, certify exploitability, and distill human-memorizable approximations.
