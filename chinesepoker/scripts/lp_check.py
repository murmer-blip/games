#!/usr/bin/env python3
"""Independent exact LP oracle for Tiny Chinese Poker T2 (P=2, 10-card deck, 4 cards each).

Rules (matching cp-exact TinySpec::T2):
  - 5 ranks {1..5} x 2 suits = 10 cards; each player dealt 4 cards without replacement.
  - Simultaneous setting into Front (1 card), Middle (1 card), Back (2 cards: Pair > HighCard)
    with Back >= Middle >= Front.
  - Exact 1-6 scoring (+1/-1/0 per line, +3/-3 sweep bonus). Zero-sum symmetric game (value = 0).

Run with:
  uv run --with scipy --with numpy python3 scripts/lp_check.py
"""

from __future__ import annotations

import itertools
import json
import sys
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

NUM_RANKS = 5
NUM_SUITS = 2
DECK = [r for r in range(1, NUM_RANKS + 1) for _ in range(NUM_SUITS)]


def eval_2card(r0: int, r1: int) -> int:
    hi, lo = (r0, r1) if r0 >= r1 else (r1, r0)
    if hi == lo:
        return (1 << 8) | (hi << 4)
    return (hi << 4) | lo


def valid_settings(hand: Tuple[int, int, int, int]) -> List[Tuple[int, int, int]]:
    out = set()
    for i in range(4):
        for j in range(i + 1, 4):
            b = eval_2card(hand[i], hand[j])
            rem = [hand[k] for k in range(4) if k != i and k != j]
            for f_r, m_r in ((rem[0], rem[1]), (rem[1], rem[0])):
                f = f_r << 4
                m = m_r << 4
                if b >= m >= f:
                    out.add((f, m, b))
    return sorted(out)


def score_pair(a: Tuple[int, int, int], b: Tuple[int, int, int]) -> int:
    diffs = [(1 if x > y else (-1 if x < y else 0)) for x, y in zip(a, b)]
    s = sum(diffs)
    if s == 3:
        return 6
    if s == -3:
        return -6
    return s


def solve_tiny_cp_lp() -> Dict[str, float]:
    hands: List[Tuple[int, int, int, int]] = []
    hand_idx: Dict[Tuple[int, int, int, int], int] = {}
    for h in itertools.combinations_with_replacement(range(1, NUM_RANKS + 1), 4):
        if all(h.count(r) <= NUM_SUITS for r in range(1, NUM_RANKS + 1)):
            hand_idx[h] = len(hands)
            hands.append(h)

    actions = [valid_settings(h) for h in hands]
    n_hands = len(hands)

    # Exact deal pair probabilities
    pair_counts = np.zeros((n_hands, n_hands), dtype=np.float64)
    total = 0
    for c0 in itertools.combinations(range(len(DECK)), 4):
        h0 = tuple(sorted(DECK[i] for i in c0))
        i0 = hand_idx[h0]
        rem = [DECK[k] for k in range(len(DECK)) if k not in c0]
        for c1 in itertools.combinations(rem, 4):
            h1 = tuple(sorted(c1))
            i1 = hand_idx[h1]
            pair_counts[i0, i1] += 1.0
            total += 1
    pair_prob = pair_counts / total

    # Build Bayesian game payoff matrix M where variable x[h, a] = P(choose a | hand h),
    # constrained by sum_a x[h, a] = 1 for each h.
    offsets = [0]
    for acts in actions:
        offsets.append(offsets[-1] + len(acts))
    n_vars = offsets[-1]

    rows, cols, vals = [], [], []
    for h0 in range(n_hands):
        for h1 in range(n_hands):
            p = pair_prob[h0, h1]
            if p == 0.0:
                continue
            for a0, s0 in enumerate(actions[h0]):
                for a1, s1 in enumerate(actions[h1]):
                    sc = score_pair(s0, s1)
                    if sc != 0:
                        rows.append(offsets[h0] + a0)
                        cols.append(offsets[h1] + a1)
                        vals.append(p * sc)

    M = sparse.csc_matrix((vals, (rows, cols)), shape=(n_vars, n_vars))

    # Constraints: E x = 1 (one simplex constraint per hand)
    e_rows, e_cols, e_vals = [], [], []
    for h in range(n_hands):
        for a in range(len(actions[h])):
            e_rows.append(h)
            e_cols.append(offsets[h] + a)
            e_vals.append(1.0)
    E = sparse.csc_matrix((e_vals, (e_rows, e_cols)), shape=(n_hands, n_vars))
    ones = np.ones(n_hands, dtype=np.float64)

    # Maxmin LP: max sum_h v_h  s.t.  E x = 1, x >= 0,  -M^T x + E^T v <= 0
    c = np.concatenate([np.zeros(n_vars), -ones])
    A_eq = sparse.hstack([E, sparse.csc_matrix((n_hands, n_hands))], format="csc")
    A_ub = sparse.hstack([-M.T, E.T], format="csc")
    b_ub = np.zeros(n_vars, dtype=np.float64)
    bounds = [(0.0, None)] * n_vars + [(None, None)] * n_hands

    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=ones, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")

    val = -float(res.fun)
    x_star = res.x[:n_vars]
    # Exact BR gain against x_star (should be ~0)
    payoff_vs_x = M @ x_star
    br_gain = sum(
        float(np.max(payoff_vs_x[offsets[h] : offsets[h + 1]])) for h in range(n_hands)
    )

    return {
        "num_hands": n_hands,
        "num_vars": n_vars,
        "game_value": val,
        "exact_br_gain": br_gain,
    }


if __name__ == "__main__":
    print(json.dumps(solve_tiny_cp_lp(), indent=2))
    sys.exit(0)
