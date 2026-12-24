use serde::{Deserialize, Serialize};

use crate::bid::{FaceRank, HandId, WildState};
use crate::rng::Xoshiro256PlusPlus;
use crate::rules::Rules;

/// One canonical multiset hand class for a single player.
///
/// `counts[rank]` stores the number of dice showing `FaceRank(rank)`.
/// In particular, `counts[faces - 1]` is the count of `1`s.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HandClass {
    pub id: HandId,
    pub counts: [u8; 6],
    pub weight: u32,
    pub prob: f64,
}

/// Precomputed table of all canonical multiset hand classes for `(dice, faces)`.
#[derive(Clone, Debug)]
pub struct HandTable {
    dice: u8,
    faces: u8,
    total_weight: u32,
    classes: Vec<HandClass>,
    cum_weights: Vec<u32>,
    /// Direct O(1) lookup from base-(dice+1) encoding of `counts[0..faces-1]` to `HandId.0`.
    counts_lut: Vec<u8>,
    /// Direct O(1) exact weighted sampling table of length `total_weight`.
    sample_lut: Vec<HandId>,
}

const FACT: [u32; 6] = [1, 1, 2, 6, 24, 120];

impl HandTable {
    /// Builds the deterministic `HandTable` for `dice in 1..=5` and `faces in 2..=6`.
    pub fn new(dice: u8, faces: u8) -> Self {
        assert!(
            (1..=5).contains(&dice),
            "dice must be in 1..=5, got {}",
            dice
        );
        assert!(
            (2..=6).contains(&faces),
            "faces must be in 2..=6, got {}",
            faces
        );

        let total_weight = (faces as u32).pow(dice as u32);
        let mut raw_counts: Vec<[u8; 6]> = Vec::new();
        let mut cur = [0u8; 6];
        Self::enumerate_compositions(0, faces as usize, dice, &mut cur, &mut raw_counts);

        assert!(
            raw_counts.len() <= u8::MAX as usize,
            "number of hand classes ({}) exceeds HandId(u8) capacity",
            raw_counts.len()
        );

        let base = dice as usize + 1;
        let lut_len = base.pow((faces - 1) as u32);
        let mut counts_lut = vec![u8::MAX; lut_len];

        let mut classes = Vec::with_capacity(raw_counts.len());
        let mut cum_weights = Vec::with_capacity(raw_counts.len());
        let mut sample_lut = Vec::with_capacity(total_weight as usize);

        let mut running_weight: u32 = 0;
        let num_fact = FACT[dice as usize];

        for (idx, counts) in raw_counts.into_iter().enumerate() {
            let id = HandId(idx as u8);
            let mut denom: u32 = 1;
            for &c in counts.iter().take(faces as usize) {
                denom *= FACT[c as usize];
            }
            let weight = num_fact / denom;
            let prob = weight as f64 / total_weight as f64;
            running_weight += weight;

            classes.push(HandClass {
                id,
                counts,
                weight,
                prob,
            });
            cum_weights.push(running_weight);

            let lut_idx = Self::encode_counts_index(&counts, dice, faces);
            counts_lut[lut_idx] = id.0;

            for _ in 0..weight {
                sample_lut.push(id);
            }
        }

        assert_eq!(
            running_weight, total_weight,
            "multinomial weights sum ({}) must equal faces^dice ({})",
            running_weight, total_weight
        );
        assert_eq!(sample_lut.len(), total_weight as usize);

        Self {
            dice,
            faces,
            total_weight,
            classes,
            cum_weights,
            counts_lut,
            sample_lut,
        }
    }

    fn enumerate_compositions(
        pos: usize,
        faces: usize,
        remaining: u8,
        cur: &mut [u8; 6],
        out: &mut Vec<[u8; 6]>,
    ) {
        if pos == faces - 1 {
            cur[pos] = remaining;
            out.push(*cur);
            cur[pos] = 0;
            return;
        }
        for c in 0..=remaining {
            cur[pos] = c;
            Self::enumerate_compositions(pos + 1, faces, remaining - c, cur, out);
        }
        cur[pos] = 0;
    }

    #[inline]
    fn encode_counts_index(counts: &[u8; 6], dice: u8, faces: u8) -> usize {
        let base = dice as usize + 1;
        let mut idx = 0usize;
        for &c in counts.iter().take(faces as usize - 1) {
            idx = idx * base + c as usize;
        }
        idx
    }

    /// Number of dice per hand.
    #[inline]
    pub const fn dice(&self) -> u8 {
        self.dice
    }

    /// Number of faces per die.
    #[inline]
    pub const fn faces(&self) -> u8 {
        self.faces
    }

    /// Total multinomial weight (`faces^dice`).
    #[inline]
    pub const fn total_weight(&self) -> u32 {
        self.total_weight
    }

    /// Number of distinct multiset hand classes (`C(dice + faces - 1, faces - 1)`).
    #[inline]
    pub fn num_classes(&self) -> usize {
        self.classes.len()
    }

    /// Slice of all canonical `HandClass` entries indexed by `HandId.0`.
    #[inline]
    pub fn classes(&self) -> &[HandClass] {
        &self.classes
    }

    /// Cumulative integer weights of length `num_classes()`, ending at `total_weight()`.
    #[inline]
    pub fn cum_weights(&self) -> &[u32] {
        &self.cum_weights
    }

    /// Returns the `HandClass` for `id`.
    #[inline]
    pub fn class(&self, id: HandId) -> &HandClass {
        &self.classes[id.0 as usize]
    }

    /// Returns the rank-indexed count vector for `id`.
    #[inline]
    pub fn counts(&self, id: HandId) -> &[u8; 6] {
        &self.classes[id.0 as usize].counts
    }

    /// Maps a canonical rank-indexed count array `[u8; 6]` to its `HandId` in O(1).
    #[inline]
    pub fn counts_to_id(&self, counts: &[u8; 6]) -> HandId {
        let mut sum: u8 = 0;
        for &c in &counts[..self.faces as usize] {
            sum = sum.saturating_add(c);
        }
        assert_eq!(
            sum, self.dice,
            "hand counts {:?} sum to {}, expected {}",
            counts, sum, self.dice
        );
        for &c in &counts[self.faces as usize..] {
            assert_eq!(
                c, 0,
                "unused face ranks >= {} must have count 0, got {:?}",
                self.faces, counts
            );
        }

        let lut_idx = Self::encode_counts_index(counts, self.dice, self.faces);
        let id = self.counts_lut[lut_idx];
        debug_assert_ne!(id, u8::MAX);
        HandId(id)
    }

    /// Converts raw die face labels (e.g. `[2, 5, 1, 6, 1]`) into a `HandId`.
    pub fn dice_to_id(&self, rules: &Rules, dice: &[u8]) -> HandId {
        assert_eq!(dice.len(), self.dice as usize);
        debug_assert_eq!(rules.faces, self.faces);
        let mut counts = [0u8; 6];
        for &face in dice {
            let rank = rules
                .face_rank_from_label(face)
                .unwrap_or_else(|| panic!("invalid die face {} for faces={}", face, rules.faces));
            counts[rank.0 as usize] += 1;
        }
        self.counts_to_id(&counts)
    }

    /// Samples a single `HandId` with exact multinomial probabilities.
    #[inline]
    pub fn sample(&self, rng: &mut Xoshiro256PlusPlus) -> HandId {
        let r = rng.gen_range_u64(self.total_weight as u64) as usize;
        self.sample_lut[r]
    }

    /// Deals independent hands to `p` seats (`p <= 8`); entries `p..8` are zero-initialized.
    #[inline]
    pub fn deal_all(&self, p: usize, rng: &mut Xoshiro256PlusPlus) -> [HandId; 8] {
        assert!(p <= 8, "deal_all requires p <= 8, got {}", p);
        let mut deal = [HandId(0); 8];
        for slot in &mut deal[..p] {
            *slot = self.sample(rng);
        }
        deal
    }

    /// Number of dice in `hand` matching `rank` under `wild` state.
    ///
    /// When `wild == WildState::Wild` and `rank != rules.ones_rank()`, counts both `rank` and `1`s.
    /// Otherwise counts only `rank` (in particular, a bid on `1` always counts only `1`s).
    #[inline]
    pub fn own_match_count(
        &self,
        rules: &Rules,
        hand: HandId,
        rank: FaceRank,
        wild: WildState,
    ) -> u8 {
        debug_assert_eq!(rules.faces, self.faces);
        debug_assert_eq!(rules.dice, self.dice);
        debug_assert!(rank.0 < self.faces);
        let counts = &self.classes[hand.0 as usize].counts;
        let ones = rules.ones_rank();
        if wild == WildState::Wild && rank != ones {
            counts[rank.0 as usize] + counts[ones.0 as usize]
        } else {
            counts[rank.0 as usize]
        }
    }
}
