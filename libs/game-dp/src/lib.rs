//! Shared exact Dynamic Programming, Value Iteration, Bellman residual verification,
//! and dense linear system solver utilities for finite-state stochastic games and MDPs.

#![forbid(unsafe_code)]

use std::time::Instant;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// Configuration for iterative dynamic programming / value iteration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ValueIterationConfig {
    /// Stopping tolerance on the `L_inf` Bellman update delta (`max_s |V_new(s) - V_old(s)|`).
    pub tol: f64,
    /// Hard cap on full sweeps over the state space.
    pub max_iters: usize,
    /// If `true`, update `values[s]` in-place (Gauss-Seidel); if `false`, use synchronous Jacobi.
    pub gauss_seidel: bool,
    /// Optional relaxation weight `omega in (0, 1]` (`1.0` = undamped standard update).
    pub damping: f64,
}

impl Default for ValueIterationConfig {
    fn default() -> Self {
        Self {
            tol: 1e-12,
            max_iters: 10_000,
            gauss_seidel: true,
            damping: 1.0,
        }
    }
}

/// Convergence telemetry returned by value iteration solvers.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolveStats {
    pub iterations: usize,
    pub max_delta: f64,
    pub converged: bool,
    pub elapsed_secs: f64,
}

/// Runs value iteration on a dense state vector `values` until `max_delta <= config.tol`
/// or `config.max_iters` sweeps are completed.
///
/// The closure `backup(state_idx, values)` computes the Bellman backup value for `state_idx`
/// given the current value vector. States are visited in `0..values.len()` order (or in
/// reverse order via `solve_value_iteration_ordered`).
pub fn solve_value_iteration<F>(
    values: &mut [f64],
    config: ValueIterationConfig,
    mut backup: F,
) -> SolveStats
where
    F: FnMut(usize, &[f64]) -> f64,
{
    let n = values.len();
    let order: Vec<usize> = (0..n).collect();
    solve_value_iteration_ordered(values, &order, config, |idx, vals| backup(idx, vals))
}

/// Runs value iteration visiting state indices in the caller-specified `order`.
///
/// Specifying a reverse-topological order with `gauss_seidel = true` dramatically accelerates
/// convergence on acyclic or mostly-acyclic stochastic games.
pub fn solve_value_iteration_ordered<F>(
    values: &mut [f64],
    order: &[usize],
    config: ValueIterationConfig,
    mut backup: F,
) -> SolveStats
where
    F: FnMut(usize, &[f64]) -> f64,
{
    assert!(
        config.damping > 0.0 && config.damping <= 1.0,
        "damping must be in (0.0, 1.0]"
    );
    let start = Instant::now();
    let mut scratch = if config.gauss_seidel {
        Vec::new()
    } else {
        values.to_vec()
    };

    let mut iterations = 0usize;
    let mut max_delta = f64::INFINITY;
    let mut converged = false;

    for iter in 1..=config.max_iters {
        iterations = iter;
        max_delta = 0.0;

        if config.gauss_seidel {
            for &idx in order {
                let old = values[idx];
                let target = backup(idx, values);
                let updated = if (config.damping - 1.0).abs() < f64::EPSILON {
                    target
                } else {
                    old + config.damping * (target - old)
                };
                let delta = (updated - old).abs();
                if delta > max_delta {
                    max_delta = delta;
                }
                values[idx] = updated;
            }
        } else {
            scratch.copy_from_slice(values);
            for &idx in order {
                let old = values[idx];
                let target = backup(idx, values);
                let updated = if (config.damping - 1.0).abs() < f64::EPSILON {
                    target
                } else {
                    old + config.damping * (target - old)
                };
                let delta = (updated - old).abs();
                if delta > max_delta {
                    max_delta = delta;
                }
                scratch[idx] = updated;
            }
            values.copy_from_slice(&scratch);
        }

        if max_delta <= config.tol {
            converged = true;
            break;
        }
    }

    SolveStats {
        iterations,
        max_delta,
        converged,
        elapsed_secs: start.elapsed().as_secs_f64(),
    }
}

/// Computes the exact `L_inf` Bellman residual `max_s |V(s) - backup(s, V)|` without mutating `values`.
pub fn verify_bellman_residual<F>(values: &[f64], mut backup: F) -> f64
where
    F: FnMut(usize, &[f64]) -> f64,
{
    let mut max_res = 0.0f64;
    for idx in 0..values.len() {
        let target = backup(idx, values);
        let res = (values[idx] - target).abs();
        if res > max_res {
            max_res = res;
        }
    }
    max_res
}

/// Solves a dense square linear system `A x = b` (`n x n`) via Gaussian elimination
/// with partial pivoting.
///
/// Intended as an independent exact ground-truth oracle for verifying value iteration
/// and policy evaluation on scaled-down stochastic games (`n <= ~1000`).
pub fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>> {
    let n = b.len();
    if a.len() != n || a.iter().any(|row| row.len() != n) {
        bail!("matrix dimensions must be {n}x{n}");
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().skip(col + 1) {
            let v = r_vals[col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }
        if pivot_abs < 1e-14 {
            bail!("linear system is singular or near-singular at column {col}");
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }

        let pivot = a[col][col];
        for row in (col + 1)..n {
            let factor = a[row][col] / pivot;
            if factor == 0.0 {
                continue;
            }
            a[row][col] = 0.0;
            let (top, bottom) = a.split_at_mut(row);
            let pivot_row_vals = &top[col];
            let cur_row_vals = &mut bottom[0];
            for (cur, &piv) in cur_row_vals[(col + 1)..n]
                .iter_mut()
                .zip(&pivot_row_vals[(col + 1)..n])
            {
                *cur -= factor * piv;
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for k in (row + 1)..n {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_iteration_matches_exact_linear_system_on_markov_chain() {
        // 3-state absorbing Markov chain:
        // v0 = 0.5 * v1 + 0.5 * v2
        // v1 = 0.25 * v0 + 0.75 * 1.0
        // v2 = 0.5 * v0 + 0.5 * 0.0
        let mut values = vec![0.5; 3];
        let stats = solve_value_iteration(
            &mut values,
            ValueIterationConfig {
                tol: 1e-14,
                max_iters: 1000,
                gauss_seidel: true,
                damping: 1.0,
            },
            |s, v| match s {
                0 => 0.5 * v[1] + 0.5 * v[2],
                1 => 0.25 * v[0] + 0.75,
                2 => 0.5 * v[0],
                _ => unreachable!(),
            },
        );
        assert!(stats.converged);
        let res = verify_bellman_residual(&values, |s, v| match s {
            0 => 0.5 * v[1] + 0.5 * v[2],
            1 => 0.25 * v[0] + 0.75,
            2 => 0.5 * v[0],
            _ => unreachable!(),
        });
        assert!(res < 1e-13, "residual too large: {res}");

        // Exact system (I - P) v = r
        let a = vec![
            vec![1.0, -0.5, -0.5],
            vec![-0.25, 1.0, 0.0],
            vec![-0.5, 0.0, 1.0],
        ];
        let b = vec![0.0, 0.75, 0.0];
        let exact = solve_linear_system(a, b).expect("linear system");
        for i in 0..3 {
            assert!(
                (values[i] - exact[i]).abs() < 1e-12,
                "state {i}: vi={} exact={}",
                values[i],
                exact[i]
            );
        }
    }

    #[test]
    fn linear_system_rejects_singular_matrix() {
        let a = vec![vec![1.0, 2.0], vec![2.0, 4.0]];
        let b = vec![3.0, 6.0];
        assert!(solve_linear_system(a, b).is_err());
    }
}
