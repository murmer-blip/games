use ld_abs::{
    encode_key, extract_a1, extract_a2, legal_actions, max_actions, pack_a1, pack_a2,
    project_a2_to_a1, unpack_a1, unpack_a2, unpack_meta, A1Features, A1Indexer, A2Features,
    AbstractionLevel, ActionList, ActionMode, FallbackPolicy, NEXT_CALL_THRESHOLD,
    OOT_CALL_THRESHOLD,
};
use ld_core::{
    Action, BidId, CallModel, FaceRank, HandId, HandTable, Policy, ProbTable, PubState, Rules,
    WildState, Xoshiro256PlusPlus, NO_LAST_RANK,
};

/// Generates a random legal bidding trajectory under `mode` and visits every reachable
/// `(pub_state, acting_seat)` along the way.
fn run_random_playout<F: FnMut(&PubState, u8, &mut Xoshiro256PlusPlus)>(
    rules: &Rules,
    mode: ActionMode,
    rng: &mut Xoshiro256PlusPlus,
    mut visit: F,
) {
    let mut state = PubState::new_round();
    visit(&state, 0, rng);

    loop {
        let bidder = state.next_seat(rules);
        let actions = legal_actions(rules, &state, bidder, mode);
        // Pick a random Bid action if any exist; otherwise round must end.
        let bid_start = usize::from(state.standing.is_some()); // index 0 is Call when standing.is_some()
        if actions.len() <= bid_start {
            break;
        }
        // Randomly stop early ~10% of the time after at least one bid to cover varied depths.
        if state.standing.is_some() && rng.gen_range_u64(10) == 0 {
            break;
        }
        let chosen_idx = bid_start + rng.gen_range_u64((actions.len() - bid_start) as u64) as usize;
        let bid = match actions[chosen_idx] {
            Action::Bid(b) => b,
            other => panic!("expected Bid at index {}, got {:?}", chosen_idx, other),
        };
        state = state.apply_bid(rules, bidder, bid);

        // Visit Next and (if OpenCw) all OOT seats.
        let next_seat = state.next_seat(rules);
        visit(&state, next_seat, rng);
        if rules.call_model == CallModel::OpenCw {
            for role in 2..rules.p {
                let oot_seat = (state.guesser + role) % rules.p;
                visit(&state, oot_seat, rng);
            }
        }
    }
}

/// Exhaustively enumerates every legal bidding history for small games (T2/T3).
fn enumerate_all_histories<F: FnMut(&PubState, u8)>(rules: &Rules, state: &PubState, visit: &mut F) {
    match state.standing {
        None => {
            visit(state, 0);
            for b in 0..rules.num_bids() {
                let next = state.apply_bid(rules, 0, BidId(b as u8));
                enumerate_all_histories(rules, &next, visit);
            }
        }
        Some(st) => {
            let next_seat = state.next_seat(rules);
            visit(state, next_seat);
            if rules.call_model == CallModel::OpenCw {
                for role in 2..rules.p {
                    let oot_seat = (state.guesser + role) % rules.p;
                    visit(state, oot_seat);
                }
            }
            for b in (st.0 as usize + 1)..rules.num_bids() {
                let next = state.apply_bid(rules, next_seat, BidId(b as u8));
                enumerate_all_histories(rules, &next, visit);
            }
        }
    }
}

#[test]
fn pack_unpack_round_trip_and_projection() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xA1A2_0001);
    let mut total_checked = 0usize;

    let configs = [
        Rules::tiny_t2(),
        Rules::tiny_t3(CallModel::OpenCw),
        Rules::tiny_t3(CallModel::NextOnly),
        Rules::standard(4, CallModel::OpenCw),
        Rules::standard(4, CallModel::NextOnly),
        Rules::standard(6, CallModel::OpenCw),
        Rules::standard(8, CallModel::OpenCw),
        Rules::standard(8, CallModel::NextOnly),
    ];

    for rules in configs {
        let hands = HandTable::new(rules.dice, rules.faces);
        let num_hands = hands.num_classes();
        for mode in [ActionMode::Abstract, ActionMode::FullLegal] {
            for _ in 0..400 {
                run_random_playout(&rules, mode, &mut rng, |pub_state, seat, rng| {
                    let hand = HandId(rng.gen_range_u64(num_hands as u64) as u8);
                    let f1 = extract_a1(&rules, pub_state, seat, hand);
                    let f2 = extract_a2(&rules, pub_state, seat, hand);
                    assert_eq!(f2.to_a1(), f1);

                    let k1 = pack_a1(&rules, &f1);
                    let k2 = pack_a2(&rules, &f2);
                    assert_eq!(k1, encode_key(&rules, pub_state, seat, hand, AbstractionLevel::A1));
                    assert_eq!(k2, encode_key(&rules, pub_state, seat, hand, AbstractionLevel::A2));

                    // Bit 63 must ALWAYS be 0 so keys never equal u64::MAX.
                    assert_eq!(k1 >> 63, 0);
                    assert_eq!(k2 >> 63, 0);
                    assert_ne!(k1, u64::MAX);
                    assert_ne!(k2, u64::MAX);

                    // Exact round-trips.
                    assert_eq!(unpack_a1(k1), f1);
                    assert_eq!(unpack_a1(k2), f1);
                    assert_eq!(unpack_a2(k2), f2);

                    // Metadata round-trip.
                    let m1 = unpack_meta(k1);
                    assert_eq!(m1.p, rules.p);
                    assert_eq!(m1.call_model, rules.call_model);
                    assert_eq!(m1.level, AbstractionLevel::A1);
                    let m2 = unpack_meta(k2);
                    assert_eq!(m2.p, rules.p);
                    assert_eq!(m2.call_model, rules.call_model);
                    assert_eq!(m2.level, AbstractionLevel::A2);

                    // Projection A2 -> A1 equals A1 key bit-for-bit and is idempotent.
                    assert_eq!(project_a2_to_a1(k2), k1);
                    assert_eq!(project_a2_to_a1(k1), k1);

                    total_checked += 1;
                });
            }
        }
    }

    // Explicit max-value boundary round-trip.
    let rules_max = Rules::standard(8, CallModel::NextOnly);
    let max_a1 = A1Features {
        hand: 251,
        standing: 0xFF,
        role: 7,
        wild: 1,
        prev_rank: 7,
        gap: 3,
        sup: 2,
        lap: 1,
    };
    let max_a2 = A2Features {
        hand: 251,
        standing: 0xFF,
        role: 7,
        wild: 1,
        prev_rank: 7,
        gap: 3,
        sup: 2,
        lap: 1,
        faces_mask: 0x3F,
        prev2_rank: 7,
        gap2: 3,
        n_bids: 15,
        own_last_rank: 7,
    };
    let k1_max = pack_a1(&rules_max, &max_a1);
    let k2_max = pack_a2(&rules_max, &max_a2);
    assert_eq!(k1_max >> 63, 0);
    assert_eq!(k2_max >> 63, 0);
    assert_ne!(k1_max, u64::MAX);
    assert_ne!(k2_max, u64::MAX);
    assert_eq!(unpack_a1(k1_max), max_a1);
    assert_eq!(unpack_a2(k2_max), max_a2);
    assert_eq!(project_a2_to_a1(k2_max), k1_max);

    assert!(total_checked > 50_000, "checked only {} states", total_checked);
}

#[test]
fn a1_indexer_exact_bijection_small_games() {
    for rules in [
        Rules::tiny_t2(),
        Rules::tiny_t3(CallModel::OpenCw),
        Rules::tiny_t3(CallModel::NextOnly),
    ] {
        let hands = HandTable::new(rules.dice, rules.faces);
        let indexer = A1Indexer::new(&rules, hands.num_classes());

        // 1) Exhaustive bijection over EVERY slot in 0..num_slots.
        let mut seen = vec![false; indexer.num_slots()];
        for s in 0..indexer.num_slots() {
            let feats = indexer.decode_slot(s);
            let s2 = indexer.slot(&feats);
            assert_eq!(s2, s, "bijection failed at slot {} for {:?}", s, rules);
            seen[s2] = true;
        }
        assert!(seen.iter().all(|&v| v));

        // 2) Exhaustive legal history traversal: EVERY reachable legal state must map cleanly.
        let mut visited_states = 0usize;
        let init = PubState::new_round();
        enumerate_all_histories(&rules, &init, &mut |pub_state, seat| {
            let hand = HandId((visited_states % hands.num_classes()) as u8);
            let feats = extract_a1(&rules, pub_state, seat, hand);
            let slot = indexer.slot_from_state(&rules, pub_state, seat, hand);
            assert_eq!(slot, indexer.slot(&feats));
            assert_eq!(indexer.decode_slot(slot), feats);
            visited_states += 1;
        });
        assert!(visited_states > 0);
    }
}

#[test]
fn a1_indexer_standard_p4_to_p8_counts_and_playouts() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xBEEF_CAFE_1234);

    for call_model in [CallModel::OpenCw, CallModel::NextOnly] {
        for p in 4..=8u8 {
            let rules = Rules::standard(p, call_model);
            let indexer = A1Indexer::new(&rules, 252);
            let num_pub = indexer.num_pub_states();
            let num_slots = indexer.num_slots();
            eprintln!(
                "A1Indexer {:?} P={}: pub_states={}, slots={} ({:.2}M)",
                call_model,
                p,
                num_pub,
                num_slots,
                num_slots as f64 / 1e6
            );

            assert_eq!(num_slots, num_pub * 252);
            if call_model == CallModel::OpenCw && p == 8 {
                assert!(
                    num_slots <= 55_000_000,
                    "P=8 OpenCw num_slots {} exceeded 55M bound",
                    num_slots
                );
            }
            if call_model == CallModel::NextOnly && p == 8 {
                assert!(
                    num_slots <= 10_000_000,
                    "P=8 NextOnly num_slots {} exceeded 10M bound",
                    num_slots
                );
            }

            // Boundary slots: first 512 and last 512.
            for s in 0..512.min(num_slots) {
                let f = indexer.decode_slot(s);
                assert_eq!(indexer.slot(&f), s);
            }
            for s in num_slots.saturating_sub(512)..num_slots {
                let f = indexer.decode_slot(s);
                assert_eq!(indexer.slot(&f), s);
            }

            // Sampled slots across the entire range.
            for _ in 0..4_000 {
                let s = rng.gen_range_u64(num_slots as u64) as usize;
                let f = indexer.decode_slot(s);
                assert_eq!(indexer.slot(&f), s);
            }

            // 2,000 playouts per (call_model, P) = 20,000 total playouts across P=4..8 x 2 models!
            for idx in 0..2_000 {
                let mode = if idx % 2 == 0 {
                    ActionMode::FullLegal
                } else {
                    ActionMode::Abstract
                };
                run_random_playout(&rules, mode, &mut rng, |pub_state, seat, rng| {
                    let hand = HandId(rng.gen_range_u64(252) as u8);
                    let feats = extract_a1(&rules, pub_state, seat, hand);
                    let s = indexer.slot_from_state(&rules, pub_state, seat, hand);
                    assert_eq!(indexer.decode_slot(s), feats);
                });
            }
        }
    }
}

#[test]
fn a1_indexer_rejects_unreachable_states() {
    let rules_open = Rules::standard(4, CallModel::OpenCw);
    let idx_open = A1Indexer::new(&rules_open, 252);
    let rules_next = Rules::standard(4, CallModel::NextOnly);
    let idx_next = A1Indexer::new(&rules_next, 252);

    // Ones bid cannot be Wild.
    let ones_bid = rules_open.make_bid(5, rules_open.ones_rank()).unwrap();
    let bad_ones_wild = A1Features {
        hand: 0,
        standing: ones_bid.0,
        role: 1,
        wild: 1,
        prev_rank: NO_LAST_RANK,
        gap: 0,
        sup: 0,
        lap: 0,
    };
    assert_eq!(idx_open.pub_index(&bad_ones_wild), None);

    // First bid (prev_rank == 7) cannot have sup > 0 or lap > 0.
    let bad_first_sup = A1Features {
        hand: 0,
        standing: 0,
        role: 1,
        wild: 1,
        prev_rank: NO_LAST_RANK,
        gap: 0,
        sup: 1,
        lap: 0,
    };
    assert_eq!(idx_open.pub_index(&bad_first_sup), None);

    // NextOnly rejects OOT role >= 2.
    let oot_in_next_only = A1Features {
        hand: 0,
        standing: 0,
        role: 2,
        wild: 1,
        prev_rank: NO_LAST_RANK,
        gap: 0,
        sup: 0,
        lap: 0,
    };
    assert_eq!(idx_next.pub_index(&oot_in_next_only), None);
    assert!(idx_open.pub_index(&oot_in_next_only).is_some());
}

#[test]
fn legal_actions_standard_and_tiny_rules() {
    for p in 4..=8u8 {
        let rules = Rules::standard(p, CallModel::OpenCw);
        let init = PubState::new_round();

        // 1) Opening count for Abstract is 6P + 12.
        let open_abs = legal_actions(&rules, &init, 0, ActionMode::Abstract);
        assert_eq!(open_abs.len(), 6 * (p as usize) + 12);
        for (i, &act) in open_abs.iter().enumerate() {
            assert_eq!(act, Action::Bid(BidId(i as u8)));
        }

        // Opening count for FullLegal is all num_bids.
        let open_full = legal_actions(&rules, &init, 0, ActionMode::FullLegal);
        assert_eq!(open_full.len(), rules.num_bids());

        // 2) Next max width <= 6P + 12 (36 for P=4 .. 60 for P=8), and top bid forces [Call].
        let mut observed_max_abs = open_abs.len();
        let mut observed_max_full = open_full.len();

        for b in 0..rules.num_bids() {
            let bid = BidId(b as u8);
            let st = init.apply_bid(&rules, 0, bid);

            // Next = seat 1 (role 1).
            let next_abs = legal_actions(&rules, &st, 1, ActionMode::Abstract);
            assert_eq!(next_abs[0], Action::Call);
            observed_max_abs = observed_max_abs.max(next_abs.len());

            let next_full = legal_actions(&rules, &st, 1, ActionMode::FullLegal);
            assert_eq!(next_full[0], Action::Call);
            assert_eq!(next_full.len(), 1 + (rules.num_bids() - 1 - b));
            for (k, &act) in next_full.iter().skip(1).enumerate() {
                assert_eq!(act, Action::Bid(BidId((b + 1 + k) as u8)));
            }
            observed_max_full = observed_max_full.max(next_full.len());

            // Top bid forces [Action::Call] only.
            if b == rules.num_bids() - 1 {
                assert_eq!(next_abs.as_slice(), &[Action::Call]);
                assert_eq!(next_full.as_slice(), &[Action::Call]);
            }

            // OOT (role >= 2) always returns [Action::Call, Action::Pass].
            for role in 2..p {
                let oot_abs = legal_actions(&rules, &st, role, ActionMode::Abstract);
                let oot_full = legal_actions(&rules, &st, role, ActionMode::FullLegal);
                assert_eq!(oot_abs.as_slice(), &[Action::Call, Action::Pass]);
                assert_eq!(oot_full.as_slice(), &[Action::Call, Action::Pass]);
            }
        }

        assert!(observed_max_abs <= 6 * (p as usize) + 12);
        assert_eq!(max_actions(&rules, ActionMode::Abstract), observed_max_abs);
        assert_eq!(max_actions(&rules, ActionMode::FullLegal), observed_max_full);
        if p == 4 {
            assert!(observed_max_abs <= 36);
        }
        if p == 8 {
            assert!(observed_max_abs <= 60);
        }
    }

    // Tiny games T2 and T3: Abstract equals FullLegal.
    for rules in [
        Rules::tiny_t2(),
        Rules::tiny_t3(CallModel::OpenCw),
        Rules::tiny_t3(CallModel::NextOnly),
    ] {
        let init = PubState::new_round();
        assert_eq!(
            legal_actions(&rules, &init, 0, ActionMode::Abstract),
            legal_actions(&rules, &init, 0, ActionMode::FullLegal)
        );
        assert_eq!(
            max_actions(&rules, ActionMode::Abstract),
            rules.num_bids()
        );
        let st = init.apply_bid(&rules, 0, BidId(0));
        assert_eq!(
            legal_actions(&rules, &st, 1, ActionMode::Abstract),
            legal_actions(&rules, &st, 1, ActionMode::FullLegal)
        );
    }

    // ActionList PartialEq compares only active prefix.
    let mut a = ActionList::new();
    let mut b = ActionList::new();
    a.push(Action::Call);
    b.items[1] = Action::Bid(BidId(42));
    b.push(Action::Call);
    assert_eq!(a, b);
}

#[test]
fn fallback_policy_decisions_and_invariants() {
    let rules = Rules::standard(4, CallModel::OpenCw);
    let policy = FallbackPolicy::for_rules(&rules);
    let probs_table = ProbTable::for_rules(&rules);
    let hands = HandTable::new(rules.dice, rules.faces);

    // 1) Opening decisions over all 252 hands.
    let init = PubState::new_round();
    let open_actions = legal_actions(&rules, &init, 0, ActionMode::Abstract);
    let mut out = vec![0.0; open_actions.len()];

    for h in 0..hands.num_classes() {
        let hand = HandId(h as u8);
        policy.action_probs(&rules, &init, 0, hand, open_actions.as_slice(), &mut out);
        let sum: f64 = out.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(out.iter().all(|&v| v == 0.0 || v == 1.0));

        // Verify chosen bid is (open_min, best non-1 rank with ties to higher rank).
        let chosen_idx = out.iter().position(|&v| v == 1.0).unwrap();
        let chosen_bid = match open_actions[chosen_idx] {
            Action::Bid(b) => b,
            other => panic!("expected opening bid, got {:?}", other),
        };
        assert_eq!(rules.bid_freq(chosen_bid), rules.open_min);
        let chosen_rank = rules.bid_rank(chosen_bid);
        assert!(!rules.is_ones_rank(chosen_rank));
        let chosen_count = hands.own_match_count(&rules, hand, chosen_rank, WildState::Wild);
        for r in 0..(rules.faces - 1) {
            let c = hands.own_match_count(&rules, hand, FaceRank(r), WildState::Wild);
            assert!(chosen_count >= c);
            if c == chosen_count {
                assert!(chosen_rank.0 >= r);
            }
        }
    }

    // Specific hand checks: five 1s -> ties across 2..6 at count 5 -> picks 6 (rank 4).
    let five_ones = hands.dice_to_id(&rules, &[1, 1, 1, 1, 1]);
    assert_eq!(policy.best_opening_rank(&rules, five_ones), FaceRank(4));
    // Two 3s, two 5s, one 2 -> ties at 2 between 3 (rank 1) and 5 (rank 3) -> picks 5 (rank 3).
    let tie_hand = hands.dice_to_id(&rules, &[3, 3, 5, 5, 2]);
    assert_eq!(policy.best_opening_rank(&rules, tie_hand), FaceRank(3));

    // 2) Next & OOT decisions over all bids and diverse hands.
    let test_hands = [
        hands.dice_to_id(&rules, &[2, 3, 4, 5, 6]),
        hands.dice_to_id(&rules, &[1, 1, 1, 1, 1]),
        hands.dice_to_id(&rules, &[4, 4, 4, 1, 2]),
        hands.dice_to_id(&rules, &[6, 6, 6, 6, 6]),
    ];

    for b in 0..rules.num_bids() {
        let standing = BidId(b as u8);
        let st = init.apply_bid(&rules, 0, standing);
        let next_actions = legal_actions(&rules, &st, 1, ActionMode::Abstract);
        let oot_actions = legal_actions(&rules, &st, 2, ActionMode::Abstract);
        let mut next_out = vec![0.0; next_actions.len()];
        let mut oot_out = vec![0.0; oot_actions.len()];

        for &hand in &test_hands {
            let own = hands.own_match_count(&rules, hand, rules.bid_rank(standing), st.wild);
            let q = probs_table.prob_bid_true(&rules, standing, st.wild, own);

            // Next check
            policy.action_probs(&rules, &st, 1, hand, next_actions.as_slice(), &mut next_out);
            assert!((next_out.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            let next_chosen = next_actions[next_out.iter().position(|&v| v == 1.0).unwrap()];
            if q < NEXT_CALL_THRESHOLD || next_actions.len() == 1 {
                assert_eq!(next_chosen, Action::Call);
            } else {
                // Minimum raise is standing + 1.
                assert_eq!(next_chosen, Action::Bid(BidId(standing.0 + 1)));
            }

            // OOT check
            policy.action_probs(&rules, &st, 2, hand, oot_actions.as_slice(), &mut oot_out);
            assert!((oot_out.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            let oot_chosen = oot_actions[oot_out.iter().position(|&v| v == 1.0).unwrap()];
            if q < OOT_CALL_THRESHOLD {
                assert_eq!(oot_chosen, Action::Call);
            } else {
                assert_eq!(oot_chosen, Action::Pass);
            }
        }
    }

    // 3) Pure state after a 1s bid followed by a non-1 raise: verify Pure probability is used.
    let bid_ones = rules.make_bid(5, rules.ones_rank()).unwrap();
    let bid_sixes = rules.make_bid(6, FaceRank(4)).unwrap(); // 6x6 in Pure state
    let st_pure = init
        .apply_bid(&rules, 0, bid_ones)
        .apply_bid(&rules, 1, bid_sixes);
    assert_eq!(st_pure.wild, WildState::Pure);

    // Hand with five 1s has 0 matching 6s in Pure state!
    let next_actions = legal_actions(&rules, &st_pure, 2, ActionMode::Abstract);
    let mut next_out = vec![0.0; next_actions.len()];
    policy.action_probs(&rules, &st_pure, 2, five_ones, next_actions.as_slice(), &mut next_out);
    let own_pure = hands.own_match_count(&rules, five_ones, FaceRank(4), WildState::Pure);
    assert_eq!(own_pure, 0);
    let q_pure = probs_table.prob_bid_true(&rules, bid_sixes, WildState::Pure, own_pure);
    assert!(q_pure < NEXT_CALL_THRESHOLD);
    let chosen = next_actions[next_out.iter().position(|&v| v == 1.0).unwrap()];
    assert_eq!(chosen, Action::Call);
}

#[test]
fn key_exact_bit_layout() {
    // Verify every field lands at its exact specified bit offset.
    let rules = Rules::standard(6, CallModel::NextOnly);
    let f = A2Features {
        hand: 0xAB,
        standing: 0x5C,
        role: 5,
        wild: 1,
        prev_rank: 4,
        gap: 2,
        sup: 2,
        lap: 1,
        faces_mask: 0b10_1101,
        prev2_rank: 3,
        gap2: 3,
        n_bids: 11,
        own_last_rank: 6,
    };
    let k2 = pack_a2(&rules, &f);
    assert_eq!(k2 & 0xFF, 0xAB); // [0..8) hand
    assert_eq!((k2 >> 8) & 0xFF, 0x5C); // [8..16) standing
    assert_eq!((k2 >> 16) & 0x7, 5); // [16..19) role
    assert_eq!((k2 >> 19) & 0x1, 1); // [19] wild
    assert_eq!((k2 >> 20) & 0x7, 4); // [20..23) prev_rank
    assert_eq!((k2 >> 23) & 0x3, 2); // [23..25) gap
    assert_eq!((k2 >> 25) & 0x3, 2); // [25..27) sup
    assert_eq!((k2 >> 27) & 0x1, 1); // [27] lap
    assert_eq!((k2 >> 28) & 0x3F, 0b10_1101); // [28..34) faces_mask
    assert_eq!((k2 >> 34) & 0x7, 3); // [34..37) prev2_rank
    assert_eq!((k2 >> 37) & 0x3, 3); // [37..39) gap2
    assert_eq!((k2 >> 39) & 0xF, 11); // [39..43) n_bids
    assert_eq!((k2 >> 43) & 0x7, 6); // [43..46) own_last_rank
    assert_eq!((k2 >> 46) & 0x3FF, 0); // [46..56) unused
    // [56..64): p=6 (0b0110) | call_model_bit=1 (<<4) | abs_level=1 (<<5) = 0b0011_0110
    assert_eq!(k2 >> 56, 6 | (1 << 4) | (1 << 5));

    let k1 = project_a2_to_a1(k2);
    assert_eq!(k1, pack_a1(&rules, &f.to_a1()));
    assert_eq!((k1 >> 28) & 0x0FFF_FFFF, 0); // [28..56) zero in A1
    assert_eq!(k1 >> 56, 6 | (1 << 4)); // abs_level = 0 in A1
}

#[test]
fn a1_indexer_multi_lap_slow_stepping_playouts() {
    // Stress-test long multi-lap rounds (small increments +1..+4) that heavily exercise
    // lap=1, sup=2, gap=0, prev_rank==rank, and Pure-after-ones states.
    let mut rng = Xoshiro256PlusPlus::from_seed(0x510B_57E9);
    for p in 4..=8u8 {
        let rules = Rules::standard(p, CallModel::OpenCw);
        let indexer = A1Indexer::new(&rules, 252);
        let mut saw_lap1 = false;
        let mut saw_sup2 = false;
        let mut saw_pure_non_ones = false;
        let mut saw_gap0 = false;

        for _ in 0..1_000 {
            let mut state = PubState::new_round();
            let open_bid = BidId(rng.gen_range_u64(6) as u8);
            state = state.apply_bid(&rules, 0, open_bid);

            while let Some(st) = state.standing {
                for role in 1..p {
                    let seat = (state.guesser + role) % p;
                    let hand = HandId(rng.gen_range_u64(252) as u8);
                    let feats = extract_a1(&rules, &state, seat, hand);
                    if feats.lap == 1 {
                        saw_lap1 = true;
                    }
                    if feats.sup == 2 {
                        saw_sup2 = true;
                    }
                    if feats.wild == 0 && !rules.is_ones_bid(st) {
                        saw_pure_non_ones = true;
                    }
                    if feats.gap == 0 && feats.prev_rank != NO_LAST_RANK {
                        saw_gap0 = true;
                    }
                    let slot = indexer.slot(&feats);
                    assert_eq!(indexer.decode_slot(slot), feats);
                }

                let step = 1 + rng.gen_range_u64(4) as usize;
                let next_b = st.0 as usize + step;
                if next_b >= rules.num_bids() {
                    break;
                }
                let bidder = state.next_seat(&rules);
                state = state.apply_bid(&rules, bidder, BidId(next_b as u8));
            }
        }

        assert!(saw_lap1 && saw_sup2 && saw_pure_non_ones && saw_gap0);
    }
}
