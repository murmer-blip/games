use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use ld_abs::{legal_actions, ActionMode, FallbackPolicy};
use ld_cfr::{run_es_mccfr, Game, MccfrConfig};
use ld_core::{
    resolve_call, Action, BidId, CallModel, FaceRank, HandId, HandTable, Policy, PubState, Rules,
    WildState,
};
use ld_exact::{eval_exact_strategy, ExactGame, ExactStrategy};
use ld_game::{
    compute_config_hash, create_a1_dense_table, encode_full_history_key, recommended_a1_capacity,
    step_state, BlueprintPolicy, ContinuationPayoff, KeyMode, LiarsDiceGame, LiarsDiceState, Phase,
    StoreRef,
};
use ld_store::{
    load_dense, save_dense, CheckpointHeader, HashTable, InfoSetStore, StoreKind, EMPTY_KEY,
    FLOAT_WIDTH_BYTES,
};

fn exact_strategy_from_blueprint<B: StoreRef>(
    exact_game: &ExactGame,
    policy: &BlueprintPolicy<B>,
) -> ExactStrategy {
    let num_hands = exact_game.num_hands();
    let mut probs = vec![0.0f64; exact_game.total_strategy_entries];

    for node in &exact_game.decision_nodes {
        let k = node.actions.len();
        for h in 0..num_hands {
            let start = node.prob_offset + h * k;
            let dst = &mut probs[start..start + k];
            policy.action_probs_with_hit(
                &node.pub_state,
                Some(node.bid_mask as u16),
                node.seat,
                HandId(h as u8),
                &node.actions,
                dst,
            );
        }
    }

    ExactStrategy::from_raw(exact_game, probs)
}

fn unique_temp_path(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("ld_game_test_{label}_{pid}_{id}.bin"))
}

#[test]
fn state_machine_opencw_and_nextonly_transitions_and_oot_invariance() {
    // 1. OpenCw with P = 4: opening -> raise -> OOT polling -> OOT Call / all-OOT Pass.
    let rules_open = Rules::standard(4, CallModel::OpenCw);
    let hands = HandTable::new(rules_open.dice, rules_open.faces);
    let deal = [
        hands.dice_to_id(&rules_open, &[2, 2, 2, 1, 3]), // seat 0: 4 matching 2s (wild)
        hands.dice_to_id(&rules_open, &[4, 4, 5, 5, 6]), // seat 1: 0 matching 2s
        hands.dice_to_id(&rules_open, &[3, 3, 4, 5, 6]), // seat 2: 0 matching 2s
        hands.dice_to_id(&rules_open, &[2, 6, 6, 6, 6]), // seat 3: 1 matching 2
        HandId(0),
        HandId(0),
        HandId(0),
        HandId(0),
    ];
    // Total 2s (wild) = 4 + 0 + 0 + 1 = 5.

    let s0 = LiarsDiceState::new_round(deal);
    assert!(!s0.is_terminal());
    assert_eq!(s0.phase, Phase::Opening);
    assert_eq!(s0.current_seat(&rules_open), 0);
    assert_eq!(s0.current_role(&rules_open), 0);
    assert_eq!(s0.bid_mask, 0);

    // Seat 0 opens 5x2 (BidId(0)).
    let open_bid = rules_open.make_bid(5, FaceRank(0)).unwrap();
    assert_eq!(open_bid, BidId(0));
    let s1 = step_state(&s0, &rules_open, &hands, Action::Bid(open_bid));
    assert_eq!(s1.phase, Phase::NextDecision);
    assert_eq!(s1.current_seat(&rules_open), 1);
    assert_eq!(s1.current_role(&rules_open), 1);
    assert_eq!(s1.pub_state.standing, Some(open_bid));
    assert_eq!(s1.pub_state.guesser, 0);
    assert_eq!(s1.bid_mask, 1u16 << 0);

    // Seat 1 (Next) calls -> actual 5 >= 5, so caller (seat 1) loses, was_oot_call == false.
    let s1_call = s1.apply_action(&rules_open, &hands, Action::Call);
    assert!(s1_call.is_terminal());
    assert_eq!(
        s1_call.phase,
        Phase::Terminal {
            loser: 1,
            caller: 1,
            guesser: 0,
            was_oot_call: false,
        }
    );

    // Seat 1 raises to two different pending bids: 5x3 (BidId(1)) vs 6x4 (BidId(8)).
    let raise_a = rules_open.make_bid(5, FaceRank(1)).unwrap();
    let raise_b = rules_open.make_bid(6, FaceRank(2)).unwrap();
    let s2_a = s1.apply_action(&rules_open, &hands, Action::Bid(raise_a));
    let s2_b = s1.apply_action(&rules_open, &hands, Action::Bid(raise_b));

    // Must enter OotPolling at role 2 WITHOUT modifying pub_state or bid_mask.
    assert_eq!(
        s2_a.phase,
        Phase::OotPolling {
            next_oot_role: 2,
            pending_raise: raise_a,
        }
    );
    assert_eq!(s2_a.pub_state, s1.pub_state);
    assert_eq!(s2_a.bid_mask, s1.bid_mask);
    assert_eq!(s2_a.current_seat(&rules_open), 2);
    assert_eq!(s2_a.current_role(&rules_open), 2);

    // Check strict invariance of encode_info_key and legal_actions to pending_raise
    // across A1Dense and A2Hash (P=4 standard) and FullHistoryHash (Tiny T3 OpenCw).
    let game_a1 = LiarsDiceGame::new(rules_open, KeyMode::A1Dense, ActionMode::Abstract);
    let game_a2 = LiarsDiceGame::new(rules_open, KeyMode::A2Hash, ActionMode::FullLegal);

    assert_eq!(
        game_a1.encode_info_key(&s2_a, 2),
        game_a1.encode_info_key(&s2_b, 2),
        "A1Dense OOT key must not depend on pending_raise"
    );
    assert_eq!(
        game_a2.encode_info_key(&s2_a, 2),
        game_a2.encode_info_key(&s2_b, 2),
        "A2Hash OOT key must not depend on pending_raise"
    );
    let mut act_a = Vec::new();
    let mut act_b = Vec::new();
    game_a1.legal_actions(&s2_a, &mut act_a);
    game_a1.legal_actions(&s2_b, &mut act_b);
    assert_eq!(act_a, vec![Action::Call, Action::Pass]);
    assert_eq!(act_a, act_b);

    // Role 2 (seat 2) calls OOT -> immediately terminates with was_oot_call == true.
    let s2_oot_call = s2_a.apply_action(&rules_open, &hands, Action::Call);
    assert!(s2_oot_call.is_terminal());
    let expected_loser = resolve_call(
        &rules_open,
        &hands,
        &deal,
        open_bid,
        WildState::Wild,
        0,
        2,
    );
    assert_eq!(expected_loser, 2);
    assert_eq!(
        s2_oot_call.phase,
        Phase::Terminal {
            loser: 2,
            caller: 2,
            guesser: 0,
            was_oot_call: true,
        }
    );

    // Role 2 passes -> advances to role 3 (seat 3), still invariant to pending_raise.
    let s3_a = s2_a.apply_action(&rules_open, &hands, Action::Pass);
    let s3_b = s2_b.apply_action(&rules_open, &hands, Action::Pass);
    assert_eq!(
        s3_a.phase,
        Phase::OotPolling {
            next_oot_role: 3,
            pending_raise: raise_a,
        }
    );
    assert_eq!(s3_a.current_seat(&rules_open), 3);
    assert_eq!(s3_a.current_role(&rules_open), 3);
    assert_eq!(s3_a.pub_state, s1.pub_state);
    assert_eq!(
        game_a1.encode_info_key(&s3_a, 3),
        game_a1.encode_info_key(&s3_b, 3),
        "A1Dense role-3 OOT key must not depend on pending_raise"
    );
    assert_eq!(
        game_a2.encode_info_key(&s3_a, 3),
        game_a2.encode_info_key(&s3_b, 3),
        "A2Hash role-3 OOT key must not depend on pending_raise"
    );

    // Role 3 passes -> ALL OOT players passed -> pending_raise applied for seat 1!
    let s4 = s3_a.apply_action(&rules_open, &hands, Action::Pass);
    assert_eq!(s4.phase, Phase::NextDecision);
    assert_eq!(s4.pub_state.standing, Some(raise_a));
    assert_eq!(s4.pub_state.guesser, 1);
    assert_eq!(s4.current_seat(&rules_open), 2);
    assert_eq!(s4.current_role(&rules_open), 1);
    assert_eq!(s4.bid_mask, (1u16 << open_bid.0) | (1u16 << raise_a.0));

    // Verify FullHistoryHash OOT invariance on Tiny T3 OpenCw.
    let rules_t3 = Rules::tiny_t3(CallModel::OpenCw);
    let hands_t3 = HandTable::new(rules_t3.dice, rules_t3.faces);
    let game_t3_fh = LiarsDiceGame::new(rules_t3, KeyMode::FullHistoryHash, ActionMode::FullLegal);
    let game_t3_a1 = LiarsDiceGame::new(rules_t3, KeyMode::A1Dense, ActionMode::FullLegal);
    let game_t3_a2 = LiarsDiceGame::new(rules_t3, KeyMode::A2Hash, ActionMode::FullLegal);
    let deal_t3 = [HandId(0), HandId(1), HandId(2), HandId(0), HandId(0), HandId(0), HandId(0), HandId(0)];
    let t3_s0 = LiarsDiceState::new_round(deal_t3);
    let t3_s1 = t3_s0.apply_action(&rules_t3, &hands_t3, Action::Bid(BidId(0)));
    let t3_oot_a = t3_s1.apply_action(&rules_t3, &hands_t3, Action::Bid(BidId(1)));
    let t3_oot_b = t3_s1.apply_action(&rules_t3, &hands_t3, Action::Bid(BidId(7)));
    assert_eq!(
        game_t3_fh.encode_info_key(&t3_oot_a, 2),
        game_t3_fh.encode_info_key(&t3_oot_b, 2),
        "FullHistoryHash OOT key must not depend on pending_raise"
    );
    assert_eq!(
        game_t3_a1.encode_info_key(&t3_oot_a, 2),
        game_t3_a1.encode_info_key(&t3_oot_b, 2)
    );
    assert_eq!(
        game_t3_a2.encode_info_key(&t3_oot_a, 2),
        game_t3_a2.encode_info_key(&t3_oot_b, 2)
    );
    let fh_key = game_t3_fh.encode_info_key(&t3_oot_a, 2);
    assert_eq!(fh_key >> 63, 0, "FullHistoryHash bit 63 must be 0");
    assert_ne!(fh_key, EMPTY_KEY);
    assert_eq!(fh_key, encode_full_history_key(1u16 << 0, 2, HandId(2)));

    // 2. Top bid (max_freq, 1) forces [Call] without OOT polling.
    let top_bid = BidId((rules_open.num_bids() - 1) as u8);
    assert_eq!(rules_open.bid_freq(top_bid), rules_open.max_freq());
    assert!(rules_open.is_ones_bid(top_bid));
    let s_top = s0.apply_action(&rules_open, &hands, Action::Bid(top_bid));
    assert_eq!(s_top.phase, Phase::NextDecision);
    let mut top_actions = Vec::new();
    game_a1.legal_actions(&s_top, &mut top_actions);
    assert_eq!(top_actions, vec![Action::Call]);
    let s_top_term = s_top.apply_action(&rules_open, &hands, Action::Call);
    assert!(matches!(
        s_top_term.phase,
        Phase::Terminal {
            loser: 0, // actual 1s = 1 < 20 -> guesser (seat 0) loses
            caller: 1,
            guesser: 0,
            was_oot_call: false,
        }
    ));

    // 3. NextOnly with P = 4: raise immediately applies and skips OotPolling.
    let rules_next = Rules::standard(4, CallModel::NextOnly);
    let n1 = LiarsDiceState::new_round(deal).apply_action(&rules_next, &hands, Action::Bid(open_bid));
    let n2 = n1.apply_action(&rules_next, &hands, Action::Bid(raise_a));
    assert_eq!(n2.phase, Phase::NextDecision);
    assert_eq!(n2.pub_state.standing, Some(raise_a));
    assert_eq!(n2.pub_state.guesser, 1);
    assert_eq!(n2.current_seat(&rules_next), 2);
    assert_eq!(n2.bid_mask, (1u16 << open_bid.0) | (1u16 << raise_a.0));

    // 4. P = 2 even with OpenCw never enters OotPolling.
    let rules_p2_open = Rules::new(2, 2, 3, 1, CallModel::OpenCw);
    let hands_p2 = HandTable::new(2, 3);
    let p2_s1 = LiarsDiceState::new_round(deal_t3)
        .apply_action(&rules_p2_open, &hands_p2, Action::Bid(BidId(0)));
    let p2_s2 = p2_s1.apply_action(&rules_p2_open, &hands_p2, Action::Bid(BidId(1)));
    assert_eq!(p2_s2.phase, Phase::NextDecision);
    assert_eq!(p2_s2.pub_state.standing, Some(BidId(1)));
    assert_eq!(p2_s2.pub_state.guesser, 1);
    assert_eq!(p2_s2.current_seat(&rules_p2_open), 0);
}

#[test]
fn tiny_t2_es_mccfr_converges_to_exact_equilibrium() {
    let rules = Rules::tiny_t2();
    let game = LiarsDiceGame::new(rules, KeyMode::FullHistoryHash, ActionMode::FullLegal);
    let exact_game = ExactGame::new(rules);

    let max_rows = exact_game.num_infosets() + 64;
    let store = Arc::new(HashTable::with_max_rows(
        max_rows,
        max_rows * game.max_actions() * 2,
    ));

    let cfg = MccfrConfig {
        total_iterations: 2_000_000,
        num_epochs: 200,
        num_threads: 8,
        master_seed: 202_602,
        p_tag: 2,
        ..MccfrConfig::default()
    };

    let stats = run_es_mccfr(&game, store.as_ref(), &cfg, |_, _, _| {});
    assert_eq!(stats.iterations_done, cfg.total_iterations);

    let policy = BlueprintPolicy::from_game(Arc::clone(&store), &game);
    let exact_strat = exact_strategy_from_blueprint(&exact_game, &policy);
    let eval = eval_exact_strategy(&exact_game, &exact_strat);

    let exploitability = eval.nash_conv / 2.0;
    let exact_p0_loss = 38.0 / 81.0;
    eprintln!(
        "Tiny T2 ES-MCCFR ({} iters, {:.1} it/s): p0_loss={:.6} (exact={:.6}), exploitability={:.6}, nash_conv={:.6}",
        stats.iterations_done,
        stats.iters_per_sec,
        eval.seat_losses[0],
        exact_p0_loss,
        exploitability,
        eval.nash_conv,
    );

    assert!(
        exploitability < 2e-3,
        "Tiny T2 exploitability {exploitability:.6} >= 2e-3 (nash_conv={:.6})",
        eval.nash_conv
    );
    assert!(
        (eval.seat_losses[0] - exact_p0_loss).abs() < 2e-3,
        "Tiny T2 P0 loss {:.6} differs from 38/81 ({:.6}) by more than 2e-3",
        eval.seat_losses[0],
        exact_p0_loss
    );
}

#[test]
fn tiny_t3_es_mccfr_converges_both_call_models() {
    for (call_model, label, seed) in [
        (CallModel::OpenCw, "OpenCw", 2_026_031_u64),
        (CallModel::NextOnly, "NextOnly", 2_026_032_u64),
    ] {
        let rules = Rules::tiny_t3(call_model);
        let game = LiarsDiceGame::new(rules, KeyMode::FullHistoryHash, ActionMode::FullLegal);
        let exact_game = ExactGame::new(rules);

        let max_rows = exact_game.num_infosets() + 64;
        let store = Arc::new(HashTable::with_max_rows(
            max_rows,
            max_rows * game.max_actions() * 2,
        ));

        let cfg = MccfrConfig {
            total_iterations: 600_000,
            num_epochs: 150,
            num_threads: 8,
            master_seed: seed,
            p_tag: 3,
            ..MccfrConfig::default()
        };

        let stats = run_es_mccfr(&game, store.as_ref(), &cfg, |_, _, _| {});
        assert_eq!(stats.iterations_done, cfg.total_iterations);

        let policy = BlueprintPolicy::from_game(Arc::clone(&store), &game);
        let exact_strat = exact_strategy_from_blueprint(&exact_game, &policy);
        let eval = eval_exact_strategy(&exact_game, &exact_strat);

        let loss_sum: f64 = eval.seat_losses.iter().sum();
        assert!((loss_sum - 1.0).abs() < 1e-10);

        eprintln!(
            "Tiny T3 {label} ES-MCCFR ({} iters, {:.1} it/s): seat_losses={:?}, br_gains={:?}, nash_conv={:.6}",
            stats.iterations_done,
            stats.iters_per_sec,
            eval.seat_losses,
            eval.br_gains,
            eval.nash_conv,
        );

        assert!(
            eval.nash_conv < 0.01,
            "Tiny T3 {label} nash_conv {:.6} >= 0.01 (br_gains={:?})",
            eval.nash_conv,
            eval.br_gains
        );
    }
}

#[test]
fn standard_p4_opencw_a1_smoke_and_checkpoint_roundtrip() {
    let rules = Rules::standard(4, CallModel::OpenCw);
    let game = LiarsDiceGame::new(rules, KeyMode::A1Dense, ActionMode::Abstract);

    // Verify recommended_a1_capacity stays within Fable's RAM budget for P=4..8.
    let ram_budgets_gb = [1.0, 1.5, 2.0, 2.5, 3.0];
    for (idx, p) in (4u8..=8u8).enumerate() {
        let r = Rules::standard(p, CallModel::OpenCw);
        let (max_rows, cap_floats) = recommended_a1_capacity(&r);
        let num_slots = ld_abs::A1Indexer::new(&r, 252).num_slots();
        let bytes = num_slots * 4 + max_rows * 16 + cap_floats * (FLOAT_WIDTH_BYTES as usize);
        let gb = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "A1 P={p} OpenCw: num_slots={num_slots}, max_rows={max_rows}, cap_floats={cap_floats}, est_ram={gb:.3} GB"
        );
        assert!(
            gb < ram_budgets_gb[idx],
            "A1 P={p} OpenCw RAM {gb:.3} GB exceeds budget {:.1} GB",
            ram_budgets_gb[idx]
        );
    }

    let (p4_rows, p4_floats) = recommended_a1_capacity(&rules);
    let table = Arc::new(create_a1_dense_table(&rules, p4_rows, p4_floats));
    let cfg = MccfrConfig {
        total_iterations: 50_000,
        num_epochs: 20,
        num_threads: 4,
        master_seed: 4444,
        p_tag: 4,
        ..MccfrConfig::default()
    };

    let stats = run_es_mccfr(&game, table.as_ref(), &cfg, |_, _, _| {});
    assert_eq!(stats.iterations_done, 50_000);
    let store_stats = table.stats();
    eprintln!(
        "P=4 OpenCw A1 smoke (50k iters, 4 threads): {:.1} it/s, allocated_rows={}, floats_used={}",
        stats.iters_per_sec, store_stats.allocated_rows, store_stats.floats_used
    );
    assert!(store_stats.allocated_rows > 100);

    let policy = BlueprintPolicy::from_game(Arc::clone(&table), &game);

    // 1. Check trained opening rows produce valid distributions summing to 1.0 under both
    //    Abstract and FullLegal action sets, and report hit == true.
    let open_pub = PubState::new_round();
    let open_abs = legal_actions(&rules, &open_pub, 0, ActionMode::Abstract);
    let open_full = legal_actions(&rules, &open_pub, 0, ActionMode::FullLegal);
    assert!(open_full.len() > open_abs.len());

    let mut trained_hits = 0usize;
    let mut probs_abs = vec![0.0; open_abs.len()];
    let mut probs_full = vec![0.0; open_full.len()];
    for h in 0..game.hands().num_classes() {
        let hand = HandId(h as u8);
        let hit_abs = policy.action_probs_with_hit(
            &open_pub,
            None,
            0,
            hand,
            open_abs.as_slice(),
            &mut probs_abs,
        );
        let hit_full = policy.action_probs_with_hit(
            &open_pub,
            None,
            0,
            hand,
            open_full.as_slice(),
            &mut probs_full,
        );
        assert_eq!(hit_abs, hit_full);
        if hit_abs {
            trained_hits += 1;
        }

        let sum_abs: f64 = probs_abs.iter().sum();
        let sum_full: f64 = probs_full.iter().sum();
        assert!((sum_abs - 1.0).abs() < 1e-9, "sum_abs={sum_abs}");
        assert!((sum_full - 1.0).abs() < 1e-9, "sum_full={sum_full}");
        assert!(probs_abs.iter().all(|&p| p.is_finite() && p >= 0.0));
        assert!(probs_full.iter().all(|&p| p.is_finite() && p >= 0.0));

        // Non-abstract actions must have 0 probability when remapped from a trained row.
        if hit_full {
            for &p in &probs_full[open_abs.len()..] {
                assert_eq!(p, 0.0);
            }
        }
    }
    assert!(
        trained_hits > 100,
        "expected most opening hands trained after 50k iters, got {trained_hits}"
    );

    // 2. Check an unvisited deep state falls back cleanly (hit == false) and matches FallbackPolicy.
    let high_bid = rules.make_bid(19, FaceRank(4)).unwrap(); // 19x6
    let unvisited_pub = PubState::new_round().apply_bid(&rules, 0, high_bid);
    let next_acts = legal_actions(&rules, &unvisited_pub, 1, ActionMode::Abstract);
    let mut bp_probs = vec![0.0; next_acts.len()];
    let mut fb_probs = vec![0.0; next_acts.len()];
    let fallback = FallbackPolicy::for_rules(&rules);

    let hit = policy.action_probs_with_hit(
        &unvisited_pub,
        None,
        1,
        HandId(0),
        next_acts.as_slice(),
        &mut bp_probs,
    );
    assert!(!hit, "expected unvisited 19x6 state to trigger fallback");
    fallback.action_probs(
        &rules,
        &unvisited_pub,
        1,
        HandId(0),
        next_acts.as_slice(),
        &mut fb_probs,
    );
    assert_eq!(bp_probs, fb_probs);

    // Also verify Policy trait implementation on BlueprintPolicy (both Arc<S> and &S).
    let mut trait_probs = vec![0.0; open_abs.len()];
    policy.action_probs(
        &rules,
        &open_pub,
        0,
        HandId(0),
        open_abs.as_slice(),
        &mut trait_probs,
    );
    let borrowed_policy = BlueprintPolicy::from_game(table.as_ref(), &game);
    let mut borrowed_probs = vec![0.0; open_abs.len()];
    borrowed_policy.action_probs(
        &rules,
        &open_pub,
        0,
        HandId(0),
        open_abs.as_slice(),
        &mut borrowed_probs,
    );
    assert_eq!(trait_probs, borrowed_probs);

    // 3. Forced top-bid 1-action node returns hit == true with [1.0].
    let top_bid = BidId((rules.num_bids() - 1) as u8);
    let top_pub = PubState::new_round().apply_bid(&rules, 0, top_bid);
    let top_acts = legal_actions(&rules, &top_pub, 1, ActionMode::Abstract);
    assert_eq!(top_acts.as_slice(), &[Action::Call]);
    let mut top_probs = [0.0];
    assert!(policy.action_probs_with_hit(
        &top_pub,
        None,
        1,
        HandId(0),
        top_acts.as_slice(),
        &mut top_probs
    ));
    assert_eq!(top_probs, [1.0]);

    // 4. Checkpoint save & reload produces bit-identical BlueprintPolicy probabilities.
    let ckpt_path = unique_temp_path("p4_a1_smoke");
    let cfg_hash = game.config_hash();
    let header = CheckpointHeader {
        config_hash: cfg_hash,
        iterations: stats.iterations_done,
        epoch: stats.final_epoch,
        store_kind: StoreKind::Dense,
    };
    save_dense(&ckpt_path, table.as_ref(), header).expect("save_dense failed");

    // Wrong config hash must be rejected.
    assert!(load_dense(&ckpt_path, cfg_hash ^ 1).is_err());

    let (reloaded_table, reloaded_hdr) =
        load_dense(&ckpt_path, cfg_hash).expect("load_dense failed");
    assert_eq!(reloaded_hdr, header);
    let reloaded_policy = BlueprintPolicy::from_game(Arc::new(reloaded_table), &game);

    let mut orig_p = vec![0.0; open_abs.len()];
    let mut load_p = vec![0.0; open_abs.len()];
    for h in 0..game.hands().num_classes() {
        let hand = HandId(h as u8);
        let h1 = policy.action_probs_with_hit(&open_pub, None, 0, hand, open_abs.as_slice(), &mut orig_p);
        let h2 = reloaded_policy.action_probs_with_hit(&open_pub, None, 0, hand, open_abs.as_slice(), &mut load_p);
        assert_eq!(h1, h2);
        for (a, b) in orig_p.iter().zip(load_p.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "checkpoint probability mismatch for hand {h}");
        }
    }

    // Also verify a mid-round state after opening 5x2.
    let after_open = open_pub.apply_bid(&rules, 0, BidId(0));
    let next_abs = legal_actions(&rules, &after_open, 1, ActionMode::Abstract);
    let mut orig_n = vec![0.0; next_abs.len()];
    let mut load_n = vec![0.0; next_abs.len()];
    for h in (0..game.hands().num_classes()).step_by(7) {
        let hand = HandId(h as u8);
        let h1 = policy.action_probs_with_hit(&after_open, None, 1, hand, next_abs.as_slice(), &mut orig_n);
        let h2 = reloaded_policy.action_probs_with_hit(&after_open, None, 1, hand, next_abs.as_slice(), &mut load_n);
        assert_eq!(h1, h2);
        for (a, b) in orig_n.iter().zip(load_n.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    let _ = fs::remove_file(&ckpt_path);
}

#[test]
fn seat_continuation_payoff_and_config_hash() {
    let rules = Rules::standard(4, CallModel::OpenCw);
    let cont = ContinuationPayoff::from_slice(0.85, &[0.27, 0.24, 0.25, 0.24]);
    let base_game = LiarsDiceGame::new(rules, KeyMode::A1Dense, ActionMode::Abstract);
    let cont_game = LiarsDiceGame::new(rules, KeyMode::A1Dense, ActionMode::Abstract)
        .with_continuation(cont);

    // Config hash must reflect continuation and ignore unused tail seats [p..8] and -0.0.
    assert_ne!(base_game.config_hash(), cont_game.config_hash());
    let mut cont_tail = cont;
    cont_tail.seat_values[4] = 999.0;
    cont_tail.seat_values[7] = -123.0;
    let cont_tail_game = LiarsDiceGame::new(rules, KeyMode::A1Dense, ActionMode::Abstract)
        .with_continuation(cont_tail);
    assert_eq!(cont_game.config_hash(), cont_tail_game.config_hash());

    let cont_neg_zero = ContinuationPayoff::from_slice(-0.0, &[0.0, -0.0, 0.0, -0.0]);
    let cont_pos_zero = ContinuationPayoff::from_slice(0.0, &[0.0, 0.0, 0.0, 0.0]);
    assert_eq!(
        compute_config_hash(&rules, KeyMode::A1Dense, ActionMode::Abstract, Some(&cont_neg_zero)),
        compute_config_hash(&rules, KeyMode::A1Dense, ActionMode::Abstract, Some(&cont_pos_zero)),
    );

    // Verify exact formula -(1[loser == tr] + discount * seat_values[(tr + p - loser) % p])
    // for every (loser, traverser) pair.
    let p = rules.p as usize;
    for loser in 0..p {
        let term = LiarsDiceState {
            deal: [HandId(0); 8],
            pub_state: PubState::new_round(),
            phase: Phase::Terminal {
                loser: loser as u8,
                caller: ((loser + 1) % p) as u8,
                guesser: loser as u8,
                was_oot_call: false,
            },
            bid_mask: 1,
        };

        for tr in 0..p {
            let base_u = base_game.terminal_utility(&term, tr);
            let expected_base = if loser == tr { -1.0 } else { 0.0 };
            assert_eq!(base_u, expected_base);

            let cont_u = cont_game.terminal_utility(&term, tr);
            let rel = (tr + p - loser) % p;
            let expected_cont = expected_base - cont.discount * cont.seat_values[rel];
            assert!(
                (cont_u - expected_cont).abs() < 1e-15,
                "loser={loser}, tr={tr}, rel={rel}: got {cont_u}, expected {expected_cont}"
            );
        }
    }
}

#[test]
fn a2_hash_smoke_and_blueprint_policy() {
    let rules = Rules::tiny_t3(CallModel::OpenCw);
    let game = LiarsDiceGame::new(rules, KeyMode::A2Hash, ActionMode::FullLegal);
    let store = HashTable::with_max_rows(8192, 8192 * game.max_actions() * 2);

    let cfg = MccfrConfig {
        total_iterations: 20_000,
        num_epochs: 20,
        num_threads: 2,
        master_seed: 777,
        p_tag: 3,
        ..MccfrConfig::default()
    };
    let stats = run_es_mccfr(&game, &store, &cfg, |_, _, _| {});
    assert_eq!(stats.iterations_done, 20_000);
    assert!(store.stats().allocated_rows > 0);

    // Owned HashTable works directly via StoreRef.
    let policy = BlueprintPolicy::from_game(store, &game);
    let open_pub = PubState::new_round();
    let open_acts = legal_actions(&rules, &open_pub, 0, ActionMode::FullLegal);
    let mut probs = vec![0.0; open_acts.len()];
    assert!(policy.action_probs_with_hit(
        &open_pub,
        None,
        0,
        HandId(0),
        open_acts.as_slice(),
        &mut probs
    ));
    let sum: f64 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-9);
}

#[test]
#[should_panic(expected = "FullHistoryHash requires rules.num_bids() <= 16")]
fn full_history_hash_rejects_large_game() {
    let rules = Rules::standard(4, CallModel::OpenCw);
    let _ = LiarsDiceGame::new(rules, KeyMode::FullHistoryHash, ActionMode::Abstract);
}

#[test]
#[should_panic(expected = "illegal raise")]
fn state_machine_rejects_illegal_raise_in_opencw() {
    let rules = Rules::standard(4, CallModel::OpenCw);
    let hands = HandTable::new(rules.dice, rules.faces);
    let s0 = LiarsDiceState::new_round([HandId(0); 8]);
    let s1 = step_state(&s0, &rules, &hands, Action::Bid(BidId(5)));
    // Non-increasing raise must panic immediately even under OpenCw before OOT polling.
    let _ = step_state(&s1, &rules, &hands, Action::Bid(BidId(5)));
}
