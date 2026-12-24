#!/usr/bin/env python3
"""Independent Koller-Megiddo-von Stengel sequence-form LP solver for Tiny T2.

Tiny T2 rules:
  - P = 2 players, 2 dice per player, 3 faces {2, 3, 1}
  - Face rank order: 2 -> 0, 3 -> 1, 1 -> 2 (ones are wild until bid, then pure permanently)
  - Opening minimum frequency: 1; maximum frequency: 4 -> 12 bids total
  - Calling model: NextOnly (also identical to OpenCw for P = 2)
  - Payoffs: -1 to loser, 0 to winner (constant-sum -1)

Run with:
  uv run --with scipy --with numpy python3 scripts/lp_check.py
"""

from __future__ import annotations

import json
import sys
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

FACES = 3  # rank 0 -> face 2, rank 1 -> face 3, rank 2 -> face 1 (wild)
ONES_RANK = 2
DICE = 2
OPEN_MIN = 1
MAX_FREQ = 2 * DICE  # 4
NUM_BIDS = (MAX_FREQ - OPEN_MIN + 1) * FACES  # 12


def build_hands() -> List[Tuple[Tuple[int, int, int], float]]:
    """Enumerate all 6 multiset hand classes for 2d3 with exact probabilities."""
    total_weight = FACES**DICE  # 9
    fact = [1, 1, 2]
    hands: List[Tuple[Tuple[int, int, int], float]] = []
    for c0 in range(DICE + 1):
        for c1 in range(DICE - c0 + 1):
            c2 = DICE - c0 - c1
            weight = fact[DICE] // (fact[c0] * fact[c1] * fact[c2])
            hands.append(((c0, c1, c2), weight / total_weight))
    assert len(hands) == 6
    assert abs(sum(p for _, p in hands) - 1.0) < 1e-15
    return hands


def bid_freq(bid_id: int) -> int:
    return OPEN_MIN + bid_id // FACES


def bid_rank(bid_id: int) -> int:
    return bid_id % FACES


def mask_is_pure(mask: int) -> bool:
    """True iff any bid in mask is on face 1 (rank == 2)."""
    # Bids with rank 2 are bits 2, 5, 8, 11.
    ones_mask = sum(1 << b for b in range(NUM_BIDS) if bid_rank(b) == ONES_RANK)
    return (mask & ones_mask) != 0


def highest_bit(mask: int) -> int:
    return mask.bit_length() - 1


def match_count(counts: Tuple[int, int, int], rank: int, is_pure: bool) -> int:
    if not is_pure and rank != ONES_RANK:
        return counts[rank] + counts[ONES_RANK]
    return counts[rank]


def solve_tiny_t2_lp() -> Dict[str, float]:
    hands = build_hands()
    num_hands = len(hands)

    # Sequence numbering per player:
    # seq 0 = empty sequence (root), constrained to x[0] = 1 (or y[0] = 1).
    # Each decision infoset (mask, h) has a unique parent sequence and one sequence per legal action.
    seq_count = [1, 1]
    # Constraint rows for E x = e (player 0) and F y = f (player 1).
    # Row 0: x[0] = 1 (or y[0] = 1).
    # For each infoset I: -x[parent_seq(I)] + sum_a x[seq(I, a)] = 0.
    eq_rows: List[List[int]] = [[0], [0]]
    eq_cols: List[List[int]] = [[0], [0]]
    eq_vals: List[List[float]] = [[1.0], [1.0]]
    num_eq = [1, 1]

    # Map (player, mask, h, action_code) -> seq_id
    # action_code: -1 for Call, or bid_id in 0..NUM_BIDS-1 for Bid(bid_id).
    seq_map: List[Dict[Tuple[int, int, int], int]] = [{}, {}]

    # Traverse masks in increasing popcount (so parents always exist before children).
    masks_by_len: List[List[int]] = [[] for _ in range(NUM_BIDS + 1)]
    for mask in range(1 << NUM_BIDS):
        masks_by_len[mask.bit_count()].append(mask)

    for length in range(NUM_BIDS + 1):
        actor = length % 2  # len 0 -> P0 opens, len 1 -> P1 responds, ...
        for mask in masks_by_len[length]:
            if length == 0:
                actions = list(range(NUM_BIDS))
            else:
                top = highest_bit(mask)
                actions = [-1] + list(range(top + 1, NUM_BIDS))

            # Determine parent sequence for this actor at this mask:
            # If length < 2, actor has not acted yet -> parent sequence is 0 (empty).
            # Otherwise, highest bit was opponent's last bid, second-highest was actor's last bid.
            if length < 2:
                parent_mask = None
                parent_bid = None
            else:
                b_opp = highest_bit(mask)
                mask_before_opp = mask ^ (1 << b_opp)
                b_self = highest_bit(mask_before_opp)
                parent_mask = mask_before_opp ^ (1 << b_self)
                parent_bid = b_self

            for h in range(num_hands):
                if parent_mask is None:
                    p_seq = 0
                else:
                    p_seq = seq_map[actor][(parent_mask, h, parent_bid)]

                row_idx = num_eq[actor]
                num_eq[actor] += 1
                eq_rows[actor].append(row_idx)
                eq_cols[actor].append(p_seq)
                eq_vals[actor].append(-1.0)

                for act in actions:
                    s_id = seq_count[actor]
                    seq_count[actor] += 1
                    seq_map[actor][(mask, h, act)] = s_id
                    eq_rows[actor].append(row_idx)
                    eq_cols[actor].append(s_id)
                    eq_vals[actor].append(1.0)

    n0, n1 = seq_count[0], seq_count[1]
    m0, m1 = num_eq[0], num_eq[1]

    E = sparse.csc_matrix((eq_vals[0], (eq_rows[0], eq_cols[0])), shape=(m0, n0))
    F = sparse.csc_matrix((eq_vals[1], (eq_rows[1], eq_cols[1])), shape=(m1, n1))
    e = np.zeros(m0, dtype=np.float64)
    e[0] = 1.0
    f = np.zeros(m1, dtype=np.float64)
    f[0] = 1.0

    # Build payoff matrices A (player 0 payoff) and B (player 1 payoff) of shape (n0, n1).
    # Terminals occur at every mask != 0 when caller = (popcount(mask) % 2) chooses Call (-1).
    a_rows: List[int] = []
    a_cols: List[int] = []
    a_vals: List[float] = []
    b_rows: List[int] = []
    b_cols: List[int] = []
    b_vals: List[float] = []

    for mask in range(1, 1 << NUM_BIDS):
        length = mask.bit_count()
        caller = length % 2
        guesser = 1 - caller
        standing = highest_bit(mask)
        freq = bid_freq(standing)
        rank = bid_rank(standing)
        is_pure = mask_is_pure(mask)
        prev_mask = mask ^ (1 << standing)

        for h0, (c0, p0) in enumerate(hands):
            mc0 = match_count(c0, rank, is_pure)
            for h1, (c1, p1) in enumerate(hands):
                mc1 = match_count(c1, rank, is_pure)
                p_deal = p0 * p1
                loser = caller if (mc0 + mc1) >= freq else guesser

                if caller == 0:
                    s0 = seq_map[0][(mask, h0, -1)]
                    s1 = seq_map[1][(prev_mask, h1, standing)]
                else:
                    s0 = seq_map[0][(prev_mask, h0, standing)]
                    s1 = seq_map[1][(mask, h1, -1)]

                if loser == 0:
                    a_rows.append(s0)
                    a_cols.append(s1)
                    a_vals.append(-p_deal)
                else:
                    b_rows.append(s0)
                    b_cols.append(s1)
                    b_vals.append(-p_deal)

    A = sparse.csc_matrix((a_vals, (a_rows, a_cols)), shape=(n0, n1))
    B = sparse.csc_matrix((b_vals, (b_rows, b_cols)), shape=(n0, n1))

    # Sanity check: (A + B) should give constant-sum -1 on any valid profile.
    # LP 1: Player 0 maxmin value v0 = max_x min_y x^T A y
    #   variables: z = [x (n0, >= 0), q (m1, free)]
    #   minimize: -f^T q
    #   s.t.: E x = e
    #         -A^T x + F^T q <= 0
    c_p0 = np.concatenate([np.zeros(n0), -f])
    A_eq_p0 = sparse.hstack([E, sparse.csc_matrix((m0, m1))], format="csc")
    A_ub_p0 = sparse.hstack([-A.T, F.T], format="csc")
    b_ub_p0 = np.zeros(n1, dtype=np.float64)
    bounds_p0 = [(0.0, None)] * n0 + [(None, None)] * m1

    res0 = linprog(
        c=c_p0,
        A_ub=A_ub_p0,
        b_ub=b_ub_p0,
        A_eq=A_eq_p0,
        b_eq=e,
        bounds=bounds_p0,
        method="highs",
    )
    if not res0.success:
        raise RuntimeError(f"Player 0 LP failed: {res0.message}")
    v0 = -float(res0.fun)

    # LP 2: Player 1 maxmin value v1 = max_y min_x x^T B y
    #   variables: w = [y (n1, >= 0), p (m0, free)]
    #   minimize: -e^T p
    #   s.t.: F y = f
    #         -B y + E^T p <= 0
    c_p1 = np.concatenate([np.zeros(n1), -e])
    A_eq_p1 = sparse.hstack([F, sparse.csc_matrix((m1, m0))], format="csc")
    A_ub_p1 = sparse.hstack([-B, E.T], format="csc")
    b_ub_p1 = np.zeros(n0, dtype=np.float64)
    bounds_p1 = [(0.0, None)] * n1 + [(None, None)] * m0

    res1 = linprog(
        c=c_p1,
        A_ub=A_ub_p1,
        b_ub=b_ub_p1,
        A_eq=A_eq_p1,
        b_eq=f,
        bounds=bounds_p1,
        method="highs",
    )
    if not res1.success:
        raise RuntimeError(f"Player 1 LP failed: {res1.message}")
    v1 = -float(res1.fun)

    # Verify strong duality: constant-sum -1 implies v0 + v1 == -1.0
    duality_gap = abs(v0 + v1 + 1.0)
    assert duality_gap < 1e-9, f"Strong duality violated: v0={v0}, v1={v1}, gap={duality_gap}"

    # Also cross-check x*^T A y* and x*^T B y* directly!
    x_star = res0.x[:n0]
    y_star = res1.x[:n1]
    ev0 = float(x_star @ (A @ y_star))
    ev1 = float(x_star @ (B @ y_star))
    assert abs(ev0 - v0) < 1e-7, f"EV0 mismatch: {ev0} vs {v0}"
    assert abs(ev1 - v1) < 1e-7, f"EV1 mismatch: {ev1} vs {v1}"
    assert abs(ev0 + ev1 + 1.0) < 1e-9, f"Constant sum mismatch: {ev0 + ev1}"

    return {
        "p0_loss": -v0,
        "p1_loss": -v1,
        "duality_gap": duality_gap,
    }


def main() -> int:
    result = solve_tiny_t2_lp()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
