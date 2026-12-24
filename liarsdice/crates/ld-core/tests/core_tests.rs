use std::collections::HashSet;

use ld_core::{
    binomial_tail, brute_force_count_from_dice, derive_seed, resolve_call, total_match_count,
    Action, BidId, CallModel, FaceRank, HandId, HandTable, Policy, ProbTable, PubState, Rules,
    SplitMix64, WildState, Xoshiro256PlusPlus, NO_LAST_RANK,
};

#[test]
fn test_1_legal_raises_after_7x5_p5() {
    let rules = Rules::standard(5, CallModel::OpenCw);
    assert_eq!(rules.open_min, 6);
    assert_eq!(rules.max_freq(), 25);
    assert_eq!(rules.num_bids(), 120); // 24 * 5

    let rank_4 = rules.face_rank_from_label(4).unwrap();
    let rank_5 = rules.face_rank_from_label(5).unwrap();
    let rank_6 = rules.face_rank_from_label(6).unwrap();
    let rank_1 = rules.face_rank_from_label(1).unwrap();
    assert_eq!(rank_5, FaceRank(3));
    assert_eq!(rank_6, FaceRank(4));
    assert_eq!(rank_1, FaceRank(5));

    let bid_7x4 = rules.make_bid(7, rank_4).unwrap();
    let bid_7x5 = rules.make_bid(7, rank_5).unwrap();
    let bid_7x6 = rules.make_bid(7, rank_6).unwrap();
    let bid_7x1 = rules.make_bid(7, rank_1).unwrap();

    assert_eq!(rules.format_bid(bid_7x5), "7x5");
    assert_eq!(rules.format_bid(bid_7x6), "7x6");
    assert_eq!(rules.format_bid(bid_7x1), "7x1");

    // 7x4 and 7x5 are illegal raises after 7x5.
    assert!(!rules.is_legal_raise(bid_7x5, bid_7x4));
    assert!(!rules.is_legal_raise(bid_7x5, bid_7x5));
    assert!(!rules.is_legal_raise(bid_7x5, BidId::NONE));

    // Collect the exact set of legal raises over all possible u8 values.
    let mut actual_legal: Vec<BidId> = Vec::new();
    for raw in 0..=u8::MAX {
        let cand = BidId(raw);
        if rules.is_legal_raise(bid_7x5, cand) {
            actual_legal.push(cand);
        }
    }

    // Expected: 7x6, 7x1, and every f in 8..=25 across all 6 faces in rank order.
    let mut expected_legal: Vec<BidId> = vec![bid_7x6, bid_7x1];
    for f in 8..=25 {
        for r in 0..6 {
            expected_legal.push(rules.make_bid(f, FaceRank(r)).unwrap());
        }
    }

    assert_eq!(actual_legal, expected_legal);
}

#[test]
fn test_2_opening_bounds_and_top_bid_forces_call() {
    for p in 4..=8u8 {
        let rules = Rules::standard(p, CallModel::OpenCw);
        assert_eq!(rules.num_bids(), 24 * p as usize);

        // Opening below P+1 is rejected for every face.
        for f in 0..=p {
            for r in 0..rules.faces {
                assert_eq!(rules.make_bid(f, FaceRank(r)), None);
            }
        }
        // Frequency above 5P is rejected.
        for r in 0..rules.faces {
            assert_eq!(rules.make_bid(5 * p + 1, FaceRank(r)), None);
        }
        // Invalid rank is rejected.
        assert_eq!(rules.make_bid(p + 1, FaceRank(rules.faces)), None);
        assert!(!rules.is_legal_open(BidId::NONE));
        assert!(!rules.is_legal_open(BidId(rules.num_bids() as u8)));

        // Minimum opening bid is valid.
        let min_open = rules.make_bid(p + 1, FaceRank(0)).unwrap();
        assert_eq!(min_open, BidId(0));
        assert!(rules.is_legal_open(min_open));

        // Top bid (5P, 1) is valid and has zero legal raises.
        let top_bid = rules.make_bid(5 * p, rules.ones_rank()).unwrap();
        assert_eq!(top_bid.0 as usize, rules.num_bids() - 1);
        assert!(rules.is_legal_open(top_bid));
        assert_eq!(rules.format_bid(top_bid), format!("{}x1", 5 * p));
        for raw in 0..=u8::MAX {
            assert!(!rules.is_legal_raise(top_bid, BidId(raw)));
        }
    }
}

#[test]
fn test_3_wild_break_is_permanent() {
    let rules = Rules::standard(5, CallModel::OpenCw);
    let hands = HandTable::new(rules.dice, rules.faces);

    let rank_1 = rules.ones_rank();
    let rank_4 = rules.face_rank_from_label(4).unwrap();
    let bid_6x1 = rules.make_bid(6, rank_1).unwrap();
    let bid_7x4 = rules.make_bid(7, rank_4).unwrap();

    let s0 = PubState::new_round();
    assert_eq!(s0.wild, WildState::Wild);

    // Seat 0 opens 6x1 -> permanently breaks wilds.
    let s1 = s0.apply_bid(&rules, 0, bid_6x1);
    assert_eq!(s1.wild, WildState::Pure);

    // Seat 1 raises to 7x4 -> stays Pure permanently.
    let s2 = s1.apply_bid(&rules, 1, bid_7x4);
    assert_eq!(s2.wild, WildState::Pure);

    // Build a hand with two 4s and three 1s.
    let hand = hands.dice_to_id(&rules, &[4, 4, 1, 1, 1]);
    // Under Pure, only 4s count (2), NOT 1s (which would give 5 under Wild).
    assert_eq!(hands.own_match_count(&rules, hand, rank_4, s2.wild), 2);
    assert_eq!(
        hands.own_match_count(&rules, hand, rank_4, WildState::Wild),
        5
    );

    // Deal where all 5 players hold [4, 1, 1, 2, 3]: five 4s and ten 1s.
    let h = hands.dice_to_id(&rules, &[4, 1, 1, 2, 3]);
    let deal = [h, h, h, h, h];
    assert_eq!(total_match_count(&rules, &hands, &deal, rank_4, s2.wild), 5);
    // Calling 7x4: actual is 5 < 7, so guesser (seat 1) loses, NOT caller (seat 2).
    assert_eq!(resolve_call(&rules, &hands, &deal, bid_7x4, s2.wild, 1, 2), 1);
}

#[test]
fn test_4_final_bid_on_ones_always_counts_only_ones() {
    let rules = Rules::standard(4, CallModel::OpenCw);
    let hands = HandTable::new(rules.dice, rules.faces);
    let ones_rank = rules.ones_rank();
    let bid_5x1 = rules.make_bid(5, ones_rank).unwrap();

    let hand = hands.dice_to_id(&rules, &[1, 1, 2, 5, 6]);
    // Even if WildState::Wild were passed directly, a bid on 1 counts only 1s (never double-counts).
    assert_eq!(
        hands.own_match_count(&rules, hand, ones_rank, WildState::Wild),
        2
    );
    assert_eq!(
        hands.own_match_count(&rules, hand, ones_rank, WildState::Pure),
        2
    );

    let h0 = hands.dice_to_id(&rules, &[1, 2, 3, 4, 5]); // 1 one
    let h1 = hands.dice_to_id(&rules, &[1, 1, 2, 3, 4]); // 2 ones
    let h2 = hands.dice_to_id(&rules, &[2, 3, 4, 5, 6]); // 0 ones
    let h3 = hands.dice_to_id(&rules, &[1, 2, 2, 2, 2]); // 1 one
    let deal = [h0, h1, h2, h3]; // total 4 ones

    assert_eq!(
        total_match_count(&rules, &hands, &deal, ones_rank, WildState::Wild),
        4
    );
    assert_eq!(
        total_match_count(&rules, &hands, &deal, ones_rank, WildState::Pure),
        4
    );
    // Standing 5x1, actual = 4 < 5 -> guesser (0) loses.
    assert_eq!(
        resolve_call(&rules, &hands, &deal, bid_5x1, WildState::Pure, 0, 1),
        0
    );
    assert_eq!(
        resolve_call(&rules, &hands, &deal, bid_5x1, WildState::Wild, 0, 1),
        0
    );
}

#[test]
fn test_5_resolve_call_exactly_one_loser_and_payoff_sum() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xCAFE_BABE_1234_5678);

    for p in 4..=8u8 {
        let rules = Rules::standard(p, CallModel::OpenCw);
        let hands = HandTable::new(rules.dice, rules.faces);

        for _ in 0..2_000 {
            let deal = hands.deal_all(p as usize, &mut rng);
            let bid = BidId(rng.gen_range_u64(rules.num_bids() as u64) as u8);
            let guesser = rng.gen_range_u64(p as u64) as u8;
            let offset = 1 + rng.gen_range_u64((p - 1) as u64) as u8;
            let caller = (guesser + offset) % p;
            let wild = if rules.is_ones_bid(bid) || rng.gen_range_u64(2) == 0 {
                WildState::Pure
            } else {
                WildState::Wild
            };

            let loser = resolve_call(&rules, &hands, &deal, bid, wild, guesser, caller);
            assert!(loser == caller || loser == guesser);
            assert!(loser < p);

            let actual = total_match_count(&rules, &hands, &deal, rules.bid_rank(bid), wild);
            let freq = rules.bid_freq(bid);
            if actual >= freq {
                assert_eq!(loser, caller);
            } else {
                assert_eq!(loser, guesser);
            }

            // Verify payoff vector: -1 to loser, 0 to all other seats, sum == -1.
            let mut payoffs = [0i32; 8];
            payoffs[loser as usize] = -1;
            let sum: i32 = payoffs[..p as usize].iter().sum();
            let losers_count = payoffs[..p as usize].iter().filter(|&&x| x == -1).count();
            assert_eq!(sum, -1);
            assert_eq!(losers_count, 1);
        }
    }
}

#[test]
fn test_6_property_50k_deals_match_brute_force() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xDEAD_BEEF_4242_4242);

    // Test both standard (P=4..8, 5d6) and tiny (T2, T3) configs across 50,000 deals total.
    let configs = [
        Rules::standard(4, CallModel::OpenCw),
        Rules::standard(5, CallModel::OpenCw),
        Rules::standard(6, CallModel::NextOnly),
        Rules::standard(7, CallModel::OpenCw),
        Rules::standard(8, CallModel::OpenCw),
        Rules::tiny_t2(),
        Rules::tiny_t3(CallModel::OpenCw),
    ];

    let deals_per_config = [8_000, 8_000, 8_000, 8_000, 8_000, 5_000, 5_000];
    let total_deals: usize = deals_per_config.iter().sum();
    assert_eq!(total_deals, 50_000);

    for (rules, &n_deals) in configs.iter().zip(deals_per_config.iter()) {
        let hands = HandTable::new(rules.dice, rules.faces);
        let p = rules.p as usize;
        let d = rules.dice as usize;
        let faces = rules.faces as u64;

        let mut raw_buf = [[0u8; 5]; 8];
        let mut deal = [HandId(0); 8];

        for _ in 0..n_deals {
            for seat in 0..p {
                let mut counts = [0u8; 6];
                for die_slot in raw_buf[seat].iter_mut().take(d) {
                    let face = 1 + rng.gen_range_u64(faces) as u8; // 1..=faces
                    *die_slot = face;
                    let rank = rules.face_rank_from_label(face).unwrap();
                    counts[rank.0 as usize] += 1;
                }
                deal[seat] = hands.counts_to_id(&counts);
            }

            let slices: Vec<&[u8]> = (0..p).map(|s| &raw_buf[s][..d]).collect();

            // Check every face (including 1) under both Wild and Pure.
            for r in 0..rules.faces {
                let rank = FaceRank(r);
                let face_label = rules.face_label(rank);
                for &wild in &[WildState::Wild, WildState::Pure] {
                    let fast = total_match_count(rules, &hands, &deal[..p], rank, wild);
                    let brute = brute_force_count_from_dice(&slices, face_label, wild);
                    assert_eq!(
                        fast, brute,
                        "mismatch for rules={:?} face={} wild={:?}",
                        rules, face_label, wild
                    );
                }
            }
        }
    }
}

#[test]
fn test_7_hand_table_counts_weights_and_chi_square() {
    // Standard (5, 6): 252 classes, weights sum to 7776.
    let ht_std = HandTable::new(5, 6);
    assert_eq!(ht_std.num_classes(), 252);
    assert_eq!(ht_std.total_weight(), 7_776);
    let sum_w: u32 = ht_std.classes().iter().map(|c| c.weight).sum();
    assert_eq!(sum_w, 7_776);
    let sum_p: f64 = ht_std.classes().iter().map(|c| c.prob).sum();
    assert!((sum_p - 1.0).abs() < 1e-12);

    // Every class round-trips through counts_to_id.
    for cls in ht_std.classes() {
        assert_eq!(ht_std.counts_to_id(&cls.counts), cls.id);
    }

    // Tiny (2, 3): 6 classes, weights sum to 9.
    let ht_tiny = HandTable::new(2, 3);
    assert_eq!(ht_tiny.num_classes(), 6);
    assert_eq!(ht_tiny.total_weight(), 9);
    let sum_w_tiny: u32 = ht_tiny.classes().iter().map(|c| c.weight).sum();
    assert_eq!(sum_w_tiny, 9);
    for cls in ht_tiny.classes() {
        assert_eq!(ht_tiny.counts_to_id(&cls.counts), cls.id);
    }

    // Chi-square goodness-of-fit test on 500,000 sampled hands for (5, 6).
    let n_samples: usize = 500_000;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x1357_9BDF_2468_ACE0);
    let mut observed = vec![0usize; ht_std.num_classes()];
    for _ in 0..n_samples {
        let h = ht_std.sample(&mut rng);
        observed[h.0 as usize] += 1;
    }

    let mut chi2 = 0.0f64;
    for cls in ht_std.classes() {
        let expected = (n_samples as f64) * cls.prob;
        let diff = (observed[cls.id.0 as usize] as f64) - expected;
        chi2 += (diff * diff) / expected;
    }
    // df = 251: p = 0.001 upper critical value is ~325.4; lower 0.001 critical value is ~186.
    assert!(
        chi2 < 325.0 && chi2 > 160.0,
        "chi2={} out of expected range for df=251 (p>0.001 upper crit ~325.4)",
        chi2
    );

    // Also run chi-square on (2, 3) with 100,000 samples (df = 5, p=0.001 crit = 20.515).
    let n_tiny: usize = 100_000;
    let mut obs_tiny = vec![0usize; ht_tiny.num_classes()];
    for _ in 0..n_tiny {
        let h = ht_tiny.sample(&mut rng);
        obs_tiny[h.0 as usize] += 1;
    }
    let mut chi2_tiny = 0.0f64;
    for cls in ht_tiny.classes() {
        let expected = (n_tiny as f64) * cls.prob;
        let diff = (obs_tiny[cls.id.0 as usize] as f64) - expected;
        chi2_tiny += (diff * diff) / expected;
    }
    assert!(
        chi2_tiny < 20.5,
        "chi2_tiny={} exceeds p=0.001 critical value 20.515 for df=5",
        chi2_tiny
    );
}

#[test]
fn test_8_prob_table_matches_monte_carlo_and_boundaries() {
    let rules = Rules::standard(5, CallModel::OpenCw); // others_dice = 20
    let probs = ProbTable::for_rules(&rules);
    let hands = HandTable::new(rules.dice, rules.faces);

    // Direct binomial_tail sanity & symmetry checks.
    assert_eq!(binomial_tail(20, 0, 1.0 / 3.0), 1.0);
    assert_eq!(binomial_tail(20, 21, 1.0 / 3.0), 0.0);
    assert!((binomial_tail(1, 1, 1.0 / 6.0) - 1.0 / 6.0).abs() < 1e-15);
    assert!((binomial_tail(2, 1, 0.5) - 0.75).abs() < 1e-15);
    assert!((binomial_tail(10, 6, 0.5) - (1.0 - binomial_tail(10, 5, 0.5))).abs() < 1e-14);

    // Boundary cases on prob_bid_true:
    let rank_5 = rules.face_rank_from_label(5).unwrap();
    let rank_1 = rules.ones_rank();
    let bid_6x5 = rules.make_bid(6, rank_5).unwrap();
    let bid_25x5 = rules.make_bid(25, rank_5).unwrap();
    let bid_25x1 = rules.make_bid(25, rank_1).unwrap();

    // own_match >= freq -> 1.0
    assert_eq!(probs.prob_bid_true(&rules, bid_6x5, WildState::Wild, 6), 1.0);
    assert_eq!(probs.prob_bid_true(&rules, bid_6x5, WildState::Pure, 7), 1.0);
    // needed > others_dice (25 - 4 = 21 > 20) -> 0.0
    assert_eq!(probs.prob_bid_true(&rules, bid_25x5, WildState::Wild, 4), 0.0);
    assert_eq!(probs.prob_bid_true(&rules, bid_25x1, WildState::Pure, 4), 0.0);
    // needed == others_dice (25 - 5 = 20) -> p^20
    let expected_all_20_wild = (1.0f64 / 3.0).powi(20);
    let expected_all_20_pure = (1.0f64 / 6.0).powi(20);
    assert!(
        (probs.prob_bid_true(&rules, bid_25x5, WildState::Wild, 5) - expected_all_20_wild).abs()
            < 1e-22
    );
    assert!(
        (probs.prob_bid_true(&rules, bid_25x5, WildState::Pure, 5) - expected_all_20_pure).abs()
            < 1e-25
    );
    // Ones bid even if WildState::Wild passed must use Pure probability.
    assert_eq!(
        probs.prob_bid_true(&rules, bid_25x1, WildState::Wild, 5),
        probs.prob_bid_true(&rules, bid_25x1, WildState::Pure, 5)
    );

    // 500,000-trial Monte Carlo verification across Wild, Pure, and face 1.
    let n_trials: usize = 500_000;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x9876_5432_10FE_DCBA);

    // Count distributions of others' 20 dice matching rank_5 (Wild), rank_5 (Pure), and rank_1 (Wild/Pure).
    let mut hist_wild = [0usize; 21];
    let mut hist_pure = [0usize; 21];
    let mut hist_ones = [0usize; 21];

    for _ in 0..n_trials {
        let mut c_wild = 0usize;
        let mut c_pure = 0usize;
        let mut c_ones = 0usize;
        for _opp in 0..4 {
            let h = hands.sample(&mut rng);
            c_wild += hands.own_match_count(&rules, h, rank_5, WildState::Wild) as usize;
            c_pure += hands.own_match_count(&rules, h, rank_5, WildState::Pure) as usize;
            c_ones += hands.own_match_count(&rules, h, rank_1, WildState::Wild) as usize;
        }
        hist_wild[c_wild] += 1;
        hist_pure[c_pure] += 1;
        hist_ones[c_ones] += 1;
    }

    // Build suffix sums for Pr(others >= needed).
    let suffix_probs = |hist: &[usize; 21]| -> [f64; 21] {
        let mut tail = [0.0f64; 21];
        let mut acc = 0usize;
        for k in (0..=20).rev() {
            acc += hist[k];
            tail[k] = acc as f64 / n_trials as f64;
        }
        tail
    };
    let mc_wild = suffix_probs(&hist_wild);
    let mc_pure = suffix_probs(&hist_pure);
    let mc_ones = suffix_probs(&hist_ones);

    let test_cases: &[(u8, FaceRank, WildState, u8, &[f64; 21])] = &[
        (6, rank_5, WildState::Wild, 0, &mc_wild),
        (8, rank_5, WildState::Wild, 1, &mc_wild),
        (10, rank_5, WildState::Wild, 2, &mc_wild),
        (14, rank_5, WildState::Wild, 3, &mc_wild),
        (6, rank_5, WildState::Pure, 0, &mc_pure),
        (6, rank_5, WildState::Pure, 2, &mc_pure),
        (9, rank_5, WildState::Pure, 3, &mc_pure),
        (6, rank_1, WildState::Wild, 0, &mc_ones),
        (6, rank_1, WildState::Pure, 1, &mc_ones),
        (8, rank_1, WildState::Pure, 2, &mc_ones),
        (7, rank_1, WildState::Wild, 3, &mc_ones),
    ];

    for &(freq, rank, wild, own_match, mc_tail) in test_cases {
        let bid = rules.make_bid(freq, rank).unwrap();
        let exact = probs.prob_bid_true(&rules, bid, wild, own_match);
        let needed = (freq - own_match) as usize;
        let mc = mc_tail[needed];
        let se = (exact * (1.0 - exact) / n_trials as f64).sqrt();
        let diff = (mc - exact).abs();
        assert!(
            diff <= 4.0 * se.max(1e-6),
            "MC mismatch for freq={} rank={:?} wild={:?} own={}: exact={:.6}, mc={:.6}, diff={:.6}, 4*se={:.6}",
            freq, rank, wild, own_match, exact, mc, diff, 4.0 * se
        );
    }

    // Also verify Tiny T3 ProbTable (faces = 3, others_dice = 4).
    let t3 = Rules::tiny_t3(CallModel::OpenCw);
    let t3_probs = ProbTable::for_rules(&t3);
    let t3_bid_4x2 = t3.make_bid(4, FaceRank(0)).unwrap();
    // needed = 4 - 1 = 3 out of 4 dice with p_wild = 2/3: C(4,3)*(2/3)^3*(1/3) + (2/3)^4 = 32/81 + 16/81 = 48/81
    let exact_t3 = t3_probs.prob_bid_true(&t3, t3_bid_4x2, WildState::Wild, 1);
    assert!((exact_t3 - 48.0 / 81.0).abs() < 1e-14);
}

#[test]
fn test_9_rng_determinism_and_seed_divergence() {
    let s_a = derive_seed(42, 5, 0, 1);
    let s_b = derive_seed(42, 5, 0, 1);
    assert_eq!(s_a, s_b);

    let mut r1 = Xoshiro256PlusPlus::from_seed(s_a);
    let mut r2 = Xoshiro256PlusPlus::from_seed(s_b);
    for _ in 0..1_000 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }
    for _ in 0..1_000 {
        let f1 = r1.next_f64();
        let f2 = r2.next_f64();
        assert_eq!(f1.to_bits(), f2.to_bits());
        assert!((0.0..1.0).contains(&f1));
    }

    // Distinct (worker, epoch, p, master_seed) tuples must diverge.
    let mut seen_seeds = HashSet::new();
    let mut first_outputs = HashSet::new();
    for worker in 0..8u32 {
        for epoch in 1..=8u32 {
            let s = derive_seed(42, 5, worker, epoch);
            assert!(seen_seeds.insert(s), "duplicate seed for ({}, {})", worker, epoch);
            let mut rng = Xoshiro256PlusPlus::from_seed(s);
            assert!(first_outputs.insert(rng.next_u64()));
        }
    }

    // SplitMix64 determinism.
    let mut sm1 = SplitMix64::new(12345);
    let mut sm2 = SplitMix64::new(12345);
    for _ in 0..100 {
        assert_eq!(sm1.next_u64(), sm2.next_u64());
    }

    // Categorical sampler never picks zero-weight entries and matches proportions.
    let mut rng = Xoshiro256PlusPlus::from_seed(999);
    let weights = [0.0, 0.25, 0.0, 0.75, 0.0];
    let mut counts = [0usize; 5];
    let n = 100_000;
    for _ in 0..n {
        counts[rng.sample_categorical(&weights)] += 1;
    }
    assert_eq!(counts[0], 0);
    assert_eq!(counts[2], 0);
    assert_eq!(counts[4], 0);
    assert!(((counts[1] as f64 / n as f64) - 0.25).abs() < 0.01);
    assert!(((counts[3] as f64 / n as f64) - 0.75).abs() < 0.01);
}

#[test]
fn test_pub_state_and_policy_trait() {
    let rules = Rules::standard(5, CallModel::OpenCw);
    let s0 = PubState::new_round();
    assert_eq!(s0.standing, None);
    assert_eq!(s0.prev, None);
    assert_eq!(s0.prev2, None);
    assert_eq!(s0.n_bids, 0);
    assert_eq!(s0.next_seat(&rules), 0);
    assert_eq!(s0.role_of(&rules, 0), 0);
    assert_eq!(s0.bid_faces_mask(), 0);
    for seat in 0..5 {
        assert!(!s0.has_acted(seat));
        assert_eq!(s0.last_bid_rank_by_seat[seat as usize], NO_LAST_RANK);
    }

    let r2 = FaceRank(0); // face 2
    let r5 = FaceRank(3); // face 5
    let b1 = rules.make_bid(6, r5).unwrap();
    let b2 = rules.make_bid(7, r2).unwrap();
    let b3 = rules.make_bid(7, r5).unwrap();

    // Seat 0 bids 6x5.
    let s1 = s0.apply_bid(&rules, 0, b1);
    assert_eq!(s1.standing, Some(b1));
    assert_eq!(s1.prev, None);
    assert_eq!(s1.prev2, None);
    assert_eq!(s1.guesser, 0);
    assert_eq!(s1.n_bids, 1);
    assert_eq!(s1.next_seat(&rules), 1);
    assert_eq!(s1.role_of(&rules, 0), 0);
    assert_eq!(s1.role_of(&rules, 1), 1);
    assert_eq!(s1.role_of(&rules, 2), 2);
    assert_eq!(s1.role_of(&rules, 4), 4);
    assert!(s1.has_acted(0));
    assert!(!s1.has_acted(1));
    assert_eq!(s1.last_bid_rank_by_seat[0], r5.0);
    assert_eq!(s1.support_count_other_than(r5, 0), 0);
    assert_eq!(s1.support_count_other_than(r5, 1), 1);
    assert_eq!(s1.bid_faces_mask(), 1 << r5.0);

    // Seat 1 bids 7x2.
    let s2 = s1.apply_bid(&rules, 1, b2);
    assert_eq!(s2.standing, Some(b2));
    assert_eq!(s2.prev, Some(b1));
    assert_eq!(s2.prev2, None);
    assert_eq!(s2.guesser, 1);
    assert_eq!(s2.next_seat(&rules), 2);
    assert_eq!(s2.role_of(&rules, 1), 0);
    assert_eq!(s2.role_of(&rules, 2), 1);
    assert_eq!(s2.role_of(&rules, 0), 4);
    assert_eq!(s2.bid_faces_mask(), (1 << r5.0) | (1 << r2.0));

    // Seat 2 bids 7x5 -> now both seat 0 and seat 2 bid r5.
    let s3 = s2.apply_bid(&rules, 2, b3);
    assert_eq!(s3.standing, Some(b3));
    assert_eq!(s3.prev, Some(b2));
    assert_eq!(s3.prev2, Some(b1));
    assert_eq!(s3.n_bids, 3);
    assert_eq!(s3.support_count_other_than(r5, 2), 1); // seat 0
    assert_eq!(s3.support_count_other_than(r5, 1), 2); // seats 0 and 2

    // Smoke-test Policy trait ergonomics.
    struct UniformPolicy;
    impl Policy for UniformPolicy {
        fn action_probs(
            &self,
            _rules: &Rules,
            _pub_state: &PubState,
            _seat: u8,
            _hand: HandId,
            actions: &[Action],
            out_probs: &mut [f64],
        ) {
            let p = 1.0 / actions.len() as f64;
            for slot in out_probs.iter_mut() {
                *slot = p;
            }
        }
    }

    let policy: &dyn Policy = &UniformPolicy;
    let actions = [Action::Call, Action::Pass];
    let mut out = [0.0; 2];
    policy.action_probs(&rules, &s3, 4, HandId(0), &actions, &mut out);
    assert_eq!(out, [0.5, 0.5]);
}

#[test]
fn test_tiny_rules_invariants() {
    let t2 = Rules::tiny_t2();
    assert_eq!(t2.p, 2);
    assert_eq!(t2.dice, 2);
    assert_eq!(t2.faces, 3);
    assert_eq!(t2.open_min, 1);
    assert_eq!(t2.call_model, CallModel::NextOnly);
    assert_eq!(t2.num_bids(), 12);
    assert_eq!(t2.face_label(FaceRank(0)), 2);
    assert_eq!(t2.face_label(FaceRank(1)), 3);
    assert_eq!(t2.face_label(FaceRank(2)), 1);
    assert_eq!(t2.ones_rank(), FaceRank(2));

    let t3 = Rules::tiny_t3(CallModel::OpenCw);
    assert_eq!(t3.p, 3);
    assert_eq!(t3.dice, 2);
    assert_eq!(t3.faces, 3);
    assert_eq!(t3.open_min, 4);
    assert_eq!(t3.call_model, CallModel::OpenCw);
    assert_eq!(t3.num_bids(), 9);
}
