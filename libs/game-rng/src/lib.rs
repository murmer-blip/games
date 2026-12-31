//! Deterministic PRNGs (`SplitMix64`, `Xoshiro256PlusPlus`) and worker/epoch seed derivation.

#![forbid(unsafe_code)]

/// Deterministic SplitMix64 generator (Sebastiano Vigna).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.state)
    }
}

#[inline]
const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Derives an independent 64-bit worker/epoch seed from `(master_seed, p, worker, epoch)`.
#[inline]
pub fn derive_seed(master_seed: u64, p: u8, worker: u32, epoch: u32) -> u64 {
    let mut h = mix64(master_seed ^ 0x243f_6a88_85a3_08d3);
    h = mix64(h.wrapping_add(p as u64) ^ 0x1319_8a2e_0370_7344);
    h = mix64(h.wrapping_add(worker as u64) ^ 0xa409_3822_299f_31d0);
    h = mix64(h.wrapping_add(epoch as u64) ^ 0x082e_fa98_ec4e_6c89);
    h
}

/// Deterministic Xoshiro256++ PRNG (Blackman & Vigna).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    /// Seeds Xoshiro256++ using `SplitMix64`.
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self { s }
    }

    /// Convenience constructor seeded from `derive_seed(master_seed, p, worker, epoch)`.
    pub fn from_derived(master_seed: u64, p: u8, worker: u32, epoch: u32) -> Self {
        Self::from_seed(derive_seed(master_seed, p, worker, epoch))
    }

    /// Returns the next uniformly distributed `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Returns a uniform `f64` in `[0.0, 1.0)` with full 53-bit mantissa precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // 2^-53 is exact in IEEE-754 binary64.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Returns an unbiased uniform `u64` in `0..bound` (Lemire's method).
    #[inline]
    pub fn gen_range_u64(&mut self, bound: u64) -> u64 {
        assert!(bound > 0, "gen_range_u64 requires bound > 0");
        if bound == 1 {
            return 0;
        }
        let mut x = self.next_u64();
        let mut m = (x as u128) * (bound as u128);
        let mut l = m as u64;
        if l < bound {
            let t = bound.wrapping_neg() % bound;
            while l < t {
                x = self.next_u64();
                m = (x as u128) * (bound as u128);
                l = m as u64;
            }
        }
        (m >> 64) as u64
    }

    /// In-place unbiased Fisher-Yates shuffle.
    #[inline]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range_u64((i + 1) as u64) as usize;
            slice.swap(i, j);
        }
    }

    /// Samples an index from a categorical distribution `probs` (must be non-empty).
    ///
    /// Tolerates minor floating-point sum drift around 1.0 and never returns an index
    /// whose probability is `<= 0.0` (falling back to uniform if all weights are `<= 0.0`).
    #[inline]
    pub fn sample_categorical(&mut self, probs: &[f64]) -> usize {
        assert!(
            !probs.is_empty(),
            "sample_categorical requires non-empty probs"
        );
        let mut total = 0.0;
        for &p in probs {
            if p > 0.0 {
                total += p;
            }
        }
        if total <= 0.0 {
            return self.gen_range_u64(probs.len() as u64) as usize;
        }
        let threshold = self.next_f64() * total;
        let mut acc = 0.0;
        let mut last_pos = 0;
        for (i, &p) in probs.iter().enumerate() {
            if p > 0.0 {
                last_pos = i;
                acc += p;
                if threshold < acc {
                    return i;
                }
            }
        }
        last_pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuffle_preserves_elements_and_is_deterministic() {
        let mut a: Vec<u8> = (0..52).collect();
        let mut b = a.clone();
        let mut rng1 = Xoshiro256PlusPlus::from_seed(12345);
        let mut rng2 = Xoshiro256PlusPlus::from_seed(12345);
        rng1.shuffle(&mut a);
        rng2.shuffle(&mut b);
        assert_eq!(a, b);
        assert_ne!(a, (0..52).collect::<Vec<u8>>());
        a.sort_unstable();
        assert_eq!(a, (0..52).collect::<Vec<u8>>());
    }
}
