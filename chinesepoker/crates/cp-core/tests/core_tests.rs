use cp_core::{
    deal_hands, detect_natural, eval_3card, eval_5card, generate_pareto_candidates, hand_mask,
    is_royal_flush, score_pair, score_pair_detailed, score_table, setting_royalty_units, Card,
    HandCategory, NaturalHand, ScoringConfig, Setting, Xoshiro256PlusPlus,
};

fn c(rank_char: char, suit_char: char) -> Card {
    let r = match rank_char {
        '2' => 0,
        '3' => 1,
        '4' => 2,
        '5' => 3,
        '6' => 4,
        '7' => 5,
        '8' => 6,
        '9' => 7,
        'T' => 8,
        'J' => 9,
        'Q' => 10,
        'K' => 11,
        'A' => 12,
        _ => panic!("bad rank {rank_char}"),
    };
    let s = match suit_char {
        'c' => 0,
        'd' => 1,
        'h' => 2,
        's' => 3,
        _ => panic!("bad suit {suit_char}"),
    };
    Card::new(r, s)
}

#[test]
fn eval_5card_ordering_across_all_categories() {
    let hands = [
        // High card
        [c('A', 's'), c('K', 'h'), c('9', 'd'), c('5', 'c'), c('2', 's')],
        // One pair
        [c('2', 's'), c('2', 'h'), c('5', 'd'), c('4', 'c'), c('3', 's')],
        [c('A', 's'), c('A', 'h'), c('K', 'd'), c('Q', 'c'), c('J', 's')],
        // Two pair
        [c('3', 's'), c('3', 'h'), c('2', 'd'), c('2', 'c'), c('4', 's')],
        [c('A', 's'), c('A', 'h'), c('K', 'd'), c('K', 'c'), c('2', 's')],
        // Trips
        [c('2', 's'), c('2', 'h'), c('2', 'd'), c('4', 'c'), c('3', 's')],
        [c('A', 's'), c('A', 'h'), c('A', 'd'), c('K', 'c'), c('Q', 's')],
        // Straight (wheel < 6-high < broadway)
        [c('A', 's'), c('2', 'h'), c('3', 'd'), c('4', 'c'), c('5', 's')],
        [c('6', 's'), c('5', 'h'), c('4', 'd'), c('3', 'c'), c('2', 's')],
        [c('A', 's'), c('K', 'h'), c('Q', 'd'), c('J', 'c'), c('T', 's')],
        // Flush
        [c('7', 's'), c('5', 's'), c('4', 's'), c('3', 's'), c('2', 's')],
        [c('A', 'h'), c('K', 'h'), c('Q', 'h'), c('J', 'h'), c('9', 'h')],
        // Full house
        [c('2', 's'), c('2', 'h'), c('2', 'd'), c('3', 'c'), c('3', 's')],
        [c('A', 's'), c('A', 'h'), c('A', 'd'), c('K', 'c'), c('K', 's')],
        // Quads
        [c('2', 's'), c('2', 'h'), c('2', 'd'), c('2', 'c'), c('3', 's')],
        [c('A', 's'), c('A', 'h'), c('A', 'd'), c('A', 'c'), c('K', 's')],
        // Straight flush (wheel < royal)
        [c('A', 'c'), c('2', 'c'), c('3', 'c'), c('4', 'c'), c('5', 'c')],
        [c('A', 's'), c('K', 's'), c('Q', 's'), c('J', 's'), c('T', 's')],
    ];

    let keys: Vec<u32> = hands.iter().map(|&h| eval_5card(h)).collect();
    for i in 0..keys.len() - 1 {
        assert!(
            keys[i] < keys[i + 1],
            "expected hand {i} ({:#x}) < hand {} ({:#x})",
            keys[i],
            i + 1,
            keys[i + 1]
        );
    }
    assert!(is_royal_flush(*keys.last().unwrap()));
    assert!(!is_royal_flush(keys[keys.len() - 2]));
}

#[test]
fn eval_3card_front_vs_5card_middle_foul_boundaries() {
    // 3-card Front has NO straights or flushes: A-K-Q suited is just A-high.
    let f_akq = eval_3card([c('A', 's'), c('K', 's'), c('Q', 's')]);
    assert_eq!(HandCategory::from_rank_key(f_akq), HandCategory::HighCard);

    // A-A-K in Front < A-A-K-3-2 in Middle (virtual kickers 0,0 < 3,2).
    let f_aak = eval_3card([c('A', 's'), c('A', 'h'), c('K', 'd')]);
    let m_aak32 = eval_5card([c('A', 'c'), c('A', 'd'), c('K', 's'), c('3', 'c'), c('2', 'h')]);
    assert!(f_aak < m_aak32);

    // A-A-K in Front > A-A-Q-J-T in Middle (fouled if set that way).
    let m_aaqjt = eval_5card([c('A', 'c'), c('A', 'd'), c('Q', 's'), c('J', 'c'), c('T', 'h')]);
    assert!(f_aak > m_aaqjt);

    // 2-2-2 Trips in Front > A-A-K-K-Q Two Pair in Middle (fouled!).
    let f_222 = eval_3card([c('2', 's'), c('2', 'h'), c('2', 'd')]);
    let m_aakkq = eval_5card([c('A', 'c'), c('A', 'd'), c('K', 's'), c('K', 'c'), c('Q', 'h')]);
    assert!(f_222 > m_aakkq);
}

#[test]
fn scoring_1_to_6_and_zero_sum_conservation() {
    let cfg = ScoringConfig::default();
    assert!(!cfg.royalties);
    assert!(!cfg.naturals);

    let strong = Setting::new(
        [c('A', 's'), c('A', 'h'), c('K', 'd')],
        [c('K', 's'), c('K', 'h'), c('Q', 'd'), c('Q', 'c'), c('9', 's')],
        [c('J', 's'), c('J', 'h'), c('J', 'd'), c('4', 'c'), c('4', 's')],
    );
    assert!(!strong.fouled);

    let weak = Setting::new(
        [c('9', 'h'), c('8', 'd'), c('7', 'c')],
        [c('5', 's'), c('5', 'h'), c('T', 'd'), c('6', 'c'), c('3', 's')],
        [c('8', 's'), c('8', 'h'), c('6', 'd'), c('6', 'h'), c('2', 's')],
    );
    assert!(!weak.fouled);

    let mid_win = Setting::new(
        [c('A', 'c'), c('A', 'd'), c('K', 'c')], // ties strong Front!
        [c('A', 'h'), c('K', 'd'), c('Q', 's'), c('J', 'c'), c('T', 'h')], // Straight beats strong Middle
        [c('9', 's'), c('7', 's'), c('5', 's'), c('3', 's'), c('2', 's')], // Flush beats Middle Straight, loses to strong Back Full House
    );
    assert!(!mid_win.fouled);

    // Scoop: strong beats weak on all 3 lines -> +6
    let out = score_pair_detailed(&strong, &weak, cfg);
    assert!(out.scooped_by_a);
    assert_eq!(out.total_units, 6);
    assert_eq!(score_pair(&weak, &strong, cfg), -6);

    // Tie Front (0), lose Middle (-1), win Back (+1) -> 0
    assert_eq!(score_pair(&strong, &mid_win, cfg), 0);

    // Foul vs Valid -> -6; Foul vs Foul -> 0
    let fouled = Setting::new(
        [c('A', 's'), c('A', 'h'), c('A', 'd')],
        [c('K', 's'), c('K', 'h'), c('Q', 'd'), c('Q', 'c'), c('9', 's')],
        [c('J', 's'), c('J', 'h'), c('5', 'd'), c('4', 'c'), c('3', 's')],
    );
    assert!(fouled.fouled);
    assert_eq!(score_pair(&fouled, &weak, cfg), -6);
    assert_eq!(score_pair(&weak, &fouled, cfg), 6);
    assert_eq!(score_pair(&fouled, &fouled, cfg), 0);

    // 4-player table zero-sum conservation
    let totals = score_table(&[strong, weak, mid_win, fouled], cfg);
    assert_eq!(totals.iter().sum::<i32>(), 0);

    // Optional royalties check
    let roy_cfg = ScoringConfig {
        royalties: true,
        naturals: false,
    };
    let roy_hand = Setting::new(
        [c('2', 's'), c('2', 'h'), c('2', 'd')], // Front Trips (+3)
        [c('5', 's'), c('5', 'h'), c('5', 'd'), c('4', 'c'), c('4', 's')], // Middle FH (+2)
        [c('A', 's'), c('K', 's'), c('Q', 's'), c('J', 's'), c('T', 's')], // Back Royal (+10)
    );
    assert!(!roy_hand.fouled);
    assert_eq!(setting_royalty_units(&roy_hand), 15);
    assert_eq!(score_pair(&roy_hand, &weak, roy_cfg), 6 + 15);
}

#[test]
fn detect_natural_hands() {
    // Dragon: A-K-Q-J-T-9-8-7-6-5-4-3-2
    let dragon = [
        c('A', 's'), c('K', 'h'), c('Q', 'd'), c('J', 'c'), c('T', 's'),
        c('9', 'h'), c('8', 'd'), c('7', 'c'), c('6', 's'), c('5', 'h'),
        c('4', 'd'), c('3', 'c'), c('2', 's'),
    ];
    assert_eq!(detect_natural(&dragon), NaturalHand::Dragon);

    // Six pairs
    let six_pairs = [
        c('A', 's'), c('A', 'h'), c('K', 'd'), c('K', 'c'), c('Q', 's'),
        c('Q', 'h'), c('J', 'd'), c('J', 'c'), c('9', 's'), c('9', 'h'),
        c('4', 'd'), c('4', 'c'), c('2', 's'),
    ];
    assert_eq!(detect_natural(&six_pairs), NaturalHand::SixPairs);

    // Three flushes (5 spades, 5 hearts, 3 clubs)
    let three_flushes = [
        c('A', 's'), c('K', 's'), c('9', 's'), c('5', 's'), c('2', 's'),
        c('Q', 'h'), c('J', 'h'), c('8', 'h'), c('4', 'h'), c('3', 'h'),
        c('A', 'c'), c('7', 'c'), c('2', 'c'),
    ];
    assert_eq!(detect_natural(&three_flushes), NaturalHand::ThreeFlushes);

    // Three straights: (2-3-4-5-6), (5-6-7-8-9), (J-Q-K) with mixed suits
    let three_straights = [
        c('2', 's'), c('3', 'h'), c('4', 'd'), c('5', 'c'), c('6', 's'),
        c('5', 'h'), c('6', 'd'), c('7', 'c'), c('8', 's'), c('9', 'h'),
        c('J', 'd'), c('Q', 'c'), c('K', 's'),
    ];
    assert_eq!(detect_natural(&three_straights), NaturalHand::ThreeStraights);

    // When naturals are enabled, candidates must offer BOTH normal play-out settings AND a declare-natural option.
    let nat_cfg = ScoringConfig {
        royalties: false,
        naturals: true,
    };
    let cands = generate_pareto_candidates(&six_pairs, nat_cfg);
    let nat_count = cands.iter().filter(|s| s.natural == NaturalHand::SixPairs).count();
    let normal_count = cands.iter().filter(|s| s.natural == NaturalHand::None).count();
    assert_eq!(nat_count, 1);
    assert!(normal_count >= 1);
}

#[test]
fn pareto_candidate_generator_invariants_over_2000_random_hands() {
    let mut rng = Xoshiro256PlusPlus::from_seed(2026);
    let cfg = ScoringConfig::default();
    let mut total_cands = 0usize;

    for _ in 0..500 {
        let hands = deal_hands(4, &mut rng);
        // Verify all 4 hands are disjoint and cover the 52-card deck.
        let mut deck_mask = 0u64;
        for h in &hands {
            let hm = hand_mask(h);
            assert_eq!(hm.count_ones(), 13);
            assert_eq!(deck_mask & hm, 0);
            deck_mask |= hm;
        }
        assert_eq!(deck_mask, (1u64 << 52) - 1);

        for h in &hands {
            let hm = hand_mask(h);
            let cands = generate_pareto_candidates(h, cfg);
            assert!(!cands.is_empty(), "hand must have >= 1 valid setting");
            total_cands += cands.len();

            for (i, s) in cands.iter().enumerate() {
                assert!(!s.fouled);
                assert!(s.back_rank >= s.mid_rank && s.mid_rank >= s.front_rank);
                // Verify exact card conservation.
                let mut sm = 0u64;
                for &card in s.front.iter().chain(&s.middle).chain(&s.back) {
                    assert_eq!(sm & card.bit(), 0, "duplicate card in setting");
                    sm |= card.bit();
                }
                assert_eq!(sm, hm, "setting cards must exactly match dealt hand");

                // Verify Pareto undominated.
                for (j, other) in cands.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let dominated = other.front_rank >= s.front_rank
                        && other.mid_rank >= s.mid_rank
                        && other.back_rank >= s.back_rank;
                    assert!(!dominated, "candidate {i} dominated by {j}");
                }
            }
        }
    }

    let avg = (total_cands as f64) / 2000.0;
    assert!((2.0..=80.0).contains(&avg), "unexpected avg Pareto size: {avg}");
}
