use crate::bid::{BidId, WildState};
use crate::rules::Rules;

/// Maximum `n` precomputed in `ProbTable` (supports up to 8 players × 5 dice = 40).
pub const MAX_BINOM_N: usize = 40;

/// Exact `f64` binomial survival probability `Pr(Bin(n, p) >= k)`.
pub fn binomial_tail(n: usize, k: usize, p: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if k > n {
        return 0.0;
    }
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }

    let q = 1.0 - p;
    if n <= 52 {
        // Binomial coefficients up to C(52, 26) (~4.96e14 < 2^53) are exact in f64.
        let mut choose = vec![0.0f64; n + 1];
        choose[0] = 1.0;
        for i in 1..=n {
            choose[i] = 1.0;
            for j in (1..i).rev() {
                choose[j] += choose[j - 1];
            }
        }

        let pmf = |j: usize| -> f64 { choose[j] * p.powi(j as i32) * q.powi((n - j) as i32) };

        if (k as f64) >= (n as f64) * p {
            // Sum upper tail from smallest terms up for maximum precision near 0.
            let mut sum = 0.0;
            for j in (k..=n).rev() {
                sum += pmf(j);
            }
            sum.clamp(0.0, 1.0)
        } else {
            // Complement of lower tail for maximum precision near 1.
            let mut lower = 0.0;
            for j in 0..k {
                lower += pmf(j);
            }
            (1.0 - lower).clamp(0.0, 1.0)
        }
    } else {
        // Log-factorial computation for arbitrary n > 52.
        let mut ln_fact = vec![0.0f64; n + 1];
        for i in 2..=n {
            ln_fact[i] = ln_fact[i - 1] + (i as f64).ln();
        }
        let ln_p = p.ln();
        let ln_q = q.ln();
        let pmf = |j: usize| -> f64 {
            let log_v = ln_fact[n] - ln_fact[j] - ln_fact[n - j]
                + (j as f64) * ln_p
                + ((n - j) as f64) * ln_q;
            log_v.exp()
        };

        if (k as f64) >= (n as f64) * p {
            let mut sum = 0.0;
            for j in (k..=n).rev() {
                sum += pmf(j);
            }
            sum.clamp(0.0, 1.0)
        } else {
            let mut lower = 0.0;
            for j in 0..k {
                lower += pmf(j);
            }
            (1.0 - lower).clamp(0.0, 1.0)
        }
    }
}

/// Precomputed exact binomial survival probability tables for `n in 0..=40`.
#[derive(Clone, Debug)]
pub struct ProbTable {
    faces: u8,
    wild_tail: Vec<[f64; MAX_BINOM_N + 1]>,
    pure_tail: Vec<[f64; MAX_BINOM_N + 1]>,
}

impl ProbTable {
    /// Precomputes `Pr(Bin(n, p) >= k)` for `n in 0..=40` under both
    /// `p_wild = 2.0 / faces` and `p_pure = 1.0 / faces`.
    pub fn new(faces: u8) -> Self {
        assert!(
            (2..=6).contains(&faces),
            "faces must be in 2..=6, got {}",
            faces
        );
        let p_wild = 2.0 / (faces as f64);
        let p_pure = 1.0 / (faces as f64);

        let mut wild_tail = vec![[0.0f64; MAX_BINOM_N + 1]; MAX_BINOM_N + 1];
        let mut pure_tail = vec![[0.0f64; MAX_BINOM_N + 1]; MAX_BINOM_N + 1];

        for n in 0..=MAX_BINOM_N {
            for k in 0..=n {
                wild_tail[n][k] = binomial_tail(n, k, p_wild);
                pure_tail[n][k] = binomial_tail(n, k, p_pure);
            }
        }

        Self {
            faces,
            wild_tail,
            pure_tail,
        }
    }

    /// Convenience constructor from `Rules`.
    pub fn for_rules(rules: &Rules) -> Self {
        Self::new(rules.faces)
    }

    /// Number of die faces this table was built for.
    #[inline]
    pub const fn faces(&self) -> u8 {
        self.faces
    }

    /// Precomputed survival probability `Pr(Bin(n, p) >= k)`.
    #[inline]
    pub fn tail(&self, n: usize, k: usize, wild_active: bool) -> f64 {
        if k == 0 {
            return 1.0;
        }
        if k > n {
            return 0.0;
        }
        assert!(
            n <= MAX_BINOM_N,
            "n ({}) exceeds ProbTable::MAX_BINOM_N ({})",
            n,
            MAX_BINOM_N
        );
        if wild_active {
            self.wild_tail[n][k]
        } else {
            self.pure_tail[n][k]
        }
    }

    /// Exact prior probability that `bid` is true given `own_match` matching dice in one's hand.
    ///
    /// Returns `1.0` if `own_match >= freq`, `0.0` if `freq - own_match > others_dice`,
    /// and otherwise `Pr(Bin((P - 1) * dice, p) >= freq - own_match)` where `p = 2/faces`
    /// iff `wild == WildState::Wild && !rules.is_ones_bid(bid)` else `1/faces`.
    #[inline]
    pub fn prob_bid_true(
        &self,
        rules: &Rules,
        bid: BidId,
        wild: WildState,
        own_match: u8,
    ) -> f64 {
        debug_assert_eq!(rules.faces, self.faces);
        let freq = rules.bid_freq(bid);
        if own_match >= freq {
            return 1.0;
        }
        let needed = (freq - own_match) as usize;
        let others_dice = rules.others_dice() as usize;
        if needed > others_dice {
            return 0.0;
        }
        let wild_active = wild == WildState::Wild && !rules.is_ones_bid(bid);
        self.tail(others_dice, needed, wild_active)
    }
}
