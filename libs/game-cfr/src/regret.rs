//! Regret-matching, probability normalization, and Linear-CFR scaling helpers.

/// Fills `out` with a uniform probability distribution (`1.0 / out.len()`).
#[inline]
pub fn fill_uniform(out: &mut [f64]) {
    let n = out.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        out[0] = 1.0;
        return;
    }
    let u = 1.0 / (n as f64);
    for p in out {
        *p = u;
    }
}

/// Computes the regret-matching strategy from `regrets` into `out[..regrets.len()]`.
///
/// Positive regrets are normalized proportionally; if no regret is strictly positive
/// (or the positive sum is non-finite), falls back to a uniform distribution.
#[inline]
pub fn regret_matching(regrets: &[f64], out: &mut [f64]) {
    let n = regrets.len();
    assert!(
        out.len() >= n,
        "out length ({}) < regrets length ({n})",
        out.len()
    );
    if n == 0 {
        return;
    }
    if n == 1 {
        out[0] = 1.0;
        return;
    }

    let mut pos_sum = 0.0f64;
    for a in 0..n {
        let r = regrets[a];
        let pos = if r > 0.0 { r } else { 0.0 };
        out[a] = pos;
        pos_sum += pos;
    }

    if pos_sum > 0.0 && pos_sum.is_finite() {
        let inv = 1.0 / pos_sum;
        if inv.is_finite() {
            for p in &mut out[..n] {
                *p *= inv;
            }
        } else {
            for p in &mut out[..n] {
                *p /= pos_sum;
            }
        }
    } else {
        fill_uniform(&mut out[..n]);
    }
}

/// Normalizes positive entries of `weights` into `out[..weights.len()]`.
///
/// Returns `true` if the sum of positive weights is strictly greater than zero and finite;
/// returns `false` otherwise without writing a uniform fallback.
#[inline]
pub fn normalize_strategy(weights: &[f64], out: &mut [f64]) -> bool {
    let n = weights.len();
    assert!(
        out.len() >= n,
        "out length ({}) < weights length ({n})",
        out.len()
    );
    if n == 0 {
        return false;
    }

    let mut sum = 0.0f64;
    for a in 0..n {
        let w = weights[a];
        let pos = if w > 0.0 { w } else { 0.0 };
        out[a] = pos;
        sum += pos;
    }

    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        if inv.is_finite() {
            for p in &mut out[..n] {
                *p *= inv;
            }
        } else {
            for p in &mut out[..n] {
                *p /= sum;
            }
        }
        true
    } else {
        false
    }
}

/// Normalizes positive entries of `weights` into `out[..weights.len()]`,
/// falling back to a uniform distribution if the positive sum is zero or non-finite.
#[inline]
pub fn normalize_or_uniform(weights: &[f64], out: &mut [f64]) {
    let n = weights.len();
    if !normalize_strategy(weights, out) {
        fill_uniform(&mut out[..n]);
    }
}

/// Returns the multiplicative Linear-CFR epoch scaling factor for advancing a row
/// from `from_epoch` to `to_epoch` (`from_epoch / to_epoch` when `0 < from_epoch < to_epoch`).
///
/// Across epochs `1..=E`, an update made in epoch `k` is multiplied by
/// `(k/(k+1)) * ((k+1)/(k+2)) * ... * ((E-1)/E) = k / E`, producing exact Linear-CFR weighting.
#[inline]
pub fn linear_cfr_scale_factor(from_epoch: u32, to_epoch: u32) -> f64 {
    if from_epoch == 0 || from_epoch >= to_epoch {
        1.0
    } else {
        (from_epoch as f64) / (to_epoch as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regret_matching_cases() {
        let mut out = [0.0; 4];

        regret_matching(&[-1.0, 2.0, 6.0, 0.0], &mut out);
        assert!((out[0] - 0.0).abs() < 1e-12);
        assert!((out[1] - 0.25).abs() < 1e-12);
        assert!((out[2] - 0.75).abs() < 1e-12);
        assert!((out[3] - 0.0).abs() < 1e-12);

        regret_matching(&[-5.0, -2.0, 0.0, -1.0], &mut out);
        for &p in &out {
            assert!((p - 0.25).abs() < 1e-12);
        }

        let mut single = [0.0; 1];
        regret_matching(&[-3.0], &mut single);
        assert_eq!(single[0], 1.0);
    }

    #[test]
    fn linear_cfr_telescoping_product() {
        let total_epochs = 200u32;
        for k in [1u32, 2, 17, 100, 199, 200] {
            let mut weight = 1.0f64;
            for e in k..total_epochs {
                weight *= linear_cfr_scale_factor(e, e + 1);
            }
            let expected = (k as f64) / (total_epochs as f64);
            assert!(
                (weight - expected).abs() < 1e-12,
                "k={k}: weight={weight}, expected={expected}"
            );
        }
    }
}
