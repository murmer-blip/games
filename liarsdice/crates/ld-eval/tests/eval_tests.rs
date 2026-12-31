use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use ld_abs::{legal_actions, ActionMode, FallbackPolicy};
use game_cfr::{run_es_mccfr, MccfrConfig};
use ld_core::{Action, BidId, CallModel, FaceRank, HandTable, Policy, PubState, Rules, WildState};
use ld_eval::{
    certify_policy_lbr, certify_policy_lbr_hit_aware, evaluate_candidate_vs_field_crn_fast,
    evaluate_one_vs_field_all_seats_crn, evaluate_seat_crn, run_crossplay,
    simulate_blueprint_selfplay, simulate_selfplay, simulate_selfplay_with_telemetry,
    train_lbr_seat, train_lbr_seat_hit_aware, write_call_curve_csv, write_crossplay_json,
    write_open_vs_next_json, write_opening_csv, write_raise_csv, write_summary_json,
    AlwaysMinRaisePolicy, CrossPlayReport, HonestOnlyPolicy, LbrConfig, ManiacPolicy,
    OpenVsNextComparison, SummaryExport,
};
use ld_exact::{
    eval_call_rates, eval_exact_strategy, eval_seat_policy_against_exact,
    exact_strategy_from_policy, ExactGame,
};
use ld_game::{
    create_a1_dense_table, recommended_a1_capacity, BlueprintPolicy, KeyMode, LiarsDiceGame,
};
use game_store::HashTable;

fn unique_temp_dir(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("ld_eval_test_{label}_{pid}_{id}"))
}

#[test]
fn tiny_t3_exact_vs_monte_carlo_selfplay() {
    for call_model in [CallModel::OpenCw, CallModel::NextOnly] {
        let rules = Rules::tiny_t3(call_model);
        let fallback = FallbackPolicy::for_rules(&rules);
        let exact_game = ExactGame::new(rules);
        let exact_strat = exact_strategy_from_policy(&exact_game, &fallback);
        let exact_eval = eval_exact_strategy(&exact_game, &exact_strat);
        let (exact_next_call, exact_oot_call) = eval_call_rates(&exact_game, &exact_strat);

        let policies: [&dyn Policy; 3] = [&fallback, &fallback, &fallback];
        let modes = [ActionMode::FullLegal; 3];
        let rounds = 400_000u64;
        let stats = simulate_selfplay(&rules, &policies, &modes, rounds, 4, 0x1234_5678);

        assert_eq!(stats.p, 3);
        assert_eq!(stats.call_model, call_model);
        assert_eq!(stats.rounds, rounds);
        assert_eq!(stats.fallback_decision_rate, 0.0);

        let loss_sum: f64 = stats.seat_losses.iter().sum();
        assert!(
            (loss_sum - 1.0).abs() < 1e-12,
            "{call_model:?}: seat_losses sum = {loss_sum}"
        );
        let call_sum: f64 = stats.call_rate_by_role[1..].iter().sum();
        assert!(
            (call_sum - 1.0).abs() < 1e-12,
            "{call_model:?}: call_rate_by_role sum = {call_sum}"
        );
        assert_eq!(stats.call_rate_by_role[0], 0.0);

        for s in 0..3 {
            let diff = (stats.seat_losses[s] - exact_eval.seat_losses[s]).abs();
            let bound = 4.0 * stats.seat_loss_se[s].max(1e-9);
            assert!(
                diff <= bound,
                "{call_model:?} seat {s}: mc={} exact={} diff={diff} > 4*se={bound}",
                stats.seat_losses[s],
                exact_eval.seat_losses[s]
            );
        }

        let next_se = ((exact_next_call * (1.0 - exact_next_call)) / (rounds as f64)).sqrt();
        assert!(
            (stats.call_rate_by_role[1] - exact_next_call).abs() <= 4.0 * next_se + 1e-9,
            "{call_model:?}: next call rate mc={} exact={}",
            stats.call_rate_by_role[1],
            exact_next_call
        );
        let oot_se = ((exact_oot_call * (1.0 - exact_oot_call)) / (rounds as f64)).sqrt();
        assert!(
            (stats.oot_call_rate - exact_oot_call).abs() <= 4.0 * oot_se + 1e-9,
            "{call_model:?}: oot call rate mc={} exact={}",
            stats.oot_call_rate,
            exact_oot_call
        );
        if call_model == CallModel::NextOnly {
            assert_eq!(stats.oot_call_rate, 0.0);
        }
    }
}

#[test]
fn paired_crn_sanity_and_exact_agreement() {
    for call_model in [CallModel::OpenCw, CallModel::NextOnly] {
        let rules = Rules::tiny_t3(call_model);
        let fallback = FallbackPolicy::for_rules(&rules);
        let min_raise = AlwaysMinRaisePolicy::for_rules(&rules);

        // 1. Identical policies -> gain == 0.0 and gain_se == 0.0 bit-for-bit.
        let same = evaluate_seat_crn(
            &rules,
            0,
            &fallback,
            ActionMode::FullLegal,
            &fallback,
            ActionMode::FullLegal,
            50_000,
            4,
            0xBEEF,
        );
        assert_eq!(same.gain.to_bits(), 0.0f64.to_bits());
        assert_eq!(same.gain_se.to_bits(), 0.0f64.to_bits());
        assert_eq!(same.gain_ci95.to_bits(), 0.0f64.to_bits());
        assert_eq!(same.baseline_loss, same.candidate_loss);

        let same_all = evaluate_one_vs_field_all_seats_crn(
            &rules,
            &fallback,
            ActionMode::FullLegal,
            &fallback,
            ActionMode::FullLegal,
            20_000,
            4,
            0xBEEF,
        );
        assert_eq!(same_all.ev_loss_vs_uniform.to_bits(), 0.0f64.to_bits());
        assert_eq!(same_all.mean_gain.to_bits(), 0.0f64.to_bits());
        assert_eq!(same_all.se.to_bits(), 0.0f64.to_bits());
        assert_eq!(same_all.gain_se.to_bits(), 0.0f64.to_bits());

        let same_fast = evaluate_candidate_vs_field_crn_fast(
            &rules,
            &fallback,
            ActionMode::FullLegal,
            &fallback,
            ActionMode::FullLegal,
            30_000,
            4,
            0xBEEF,
        );
        assert_eq!(same_fast.ev_loss_vs_uniform.to_bits(), 0.0f64.to_bits());
        assert_eq!(same_fast.mean_gain.to_bits(), 0.0f64.to_bits());
        assert_eq!(same_fast.se.to_bits(), 0.0f64.to_bits());

        // 2. FallbackPolicy vs AlwaysMinRaisePolicy agrees with exact eval within 4 SE.
        let exact_game = ExactGame::new(rules);
        let exact_base = eval_exact_strategy(
            &exact_game,
            &exact_strategy_from_policy(&exact_game, &fallback),
        );

        let rounds = 200_000u64;
        for (seat, &base_loss) in exact_base.seat_losses.iter().enumerate().take(3) {
            let exact_cand_loss =
                eval_seat_policy_against_exact(&exact_game, seat, &min_raise, &fallback);
            let exact_gain = base_loss - exact_cand_loss;

            let cmp = evaluate_seat_crn(
                &rules,
                seat,
                &fallback,
                ActionMode::FullLegal,
                &min_raise,
                ActionMode::FullLegal,
                rounds,
                4,
                0xCAFE + seat as u64,
            );
            let diff = (cmp.gain - exact_gain).abs();
            let bound = 4.0 * cmp.gain_se.max(1e-9);
            assert!(
                diff <= bound,
                "{call_model:?} seat {seat}: crn_gain={} exact_gain={} diff={diff} > 4*se={bound}",
                cmp.gain,
                exact_gain
            );
        }

        // 3. All-seats CRN agrees with seat-averaged exact loss of AlwaysMinRaise vs Fallback.
        let exact_cand_mean: f64 = (0..3)
            .map(|s| eval_seat_policy_against_exact(&exact_game, s, &min_raise, &fallback))
            .sum::<f64>()
            / 3.0;
        let all_res = evaluate_one_vs_field_all_seats_crn(
            &rules,
            &fallback,
            ActionMode::FullLegal,
            &min_raise,
            ActionMode::FullLegal,
            100_000,
            4,
            0xD00D,
        );
        let diff_mean = (all_res.mean_candidate_loss - exact_cand_mean).abs();
        let bound_mean = 4.0 * all_res.se.max(1e-9);
        assert!(
            diff_mean <= bound_mean,
            "{call_model:?}: all-seats mean_cand={} exact={} diff={diff_mean} > 4*se={bound_mean}",
            all_res.mean_candidate_loss,
            exact_cand_mean
        );
    }
}

#[test]
fn tiny_t3_lbr_vs_exact_br_validation() {
    for call_model in [CallModel::OpenCw, CallModel::NextOnly] {
        let rules = Rules::tiny_t3(call_model);
        let fallback = FallbackPolicy::for_rules(&rules);
        let exact_game = ExactGame::new(rules);
        let exact_strat = exact_strategy_from_policy(&exact_game, &fallback);
        let exact_eval = eval_exact_strategy(&exact_game, &exact_strat);

        let cfg = LbrConfig {
            key_mode: KeyMode::FullHistoryHash,
            deviator_action_mode: ActionMode::FullLegal,
            opponent_action_mode: ActionMode::FullLegal,
            train_iterations: 200_000,
            time_limit_secs: None,
            num_epochs: 100,
            eval_rounds: 300_000,
            num_threads: 4,
            master_seed: 0x7777_0001 + u64::from(call_model == CallModel::NextOnly),
            hash_buckets: 1 << 16,
            max_rows: 32_768,
            capacity_floats: 1_000_000,
        };

        for seat in 0..3 {
            let exact_br_gain = exact_eval.br_gains[seat];
            assert!(
                exact_br_gain > 0.005,
                "{call_model:?} seat {seat}: expected non-trivial exact BR gain for FallbackPolicy, got {exact_br_gain}"
            );

            let (lbr_policy, lbr_res) = train_lbr_seat(&rules, seat as u8, &fallback, &cfg);

            // Evaluate the trained LbrPolicy exactly via ld_exact::eval_seat_policy_against_exact!
            let lbr_exact_loss =
                eval_seat_policy_against_exact(&exact_game, seat, &lbr_policy, &fallback);
            let lbr_exact_gain = exact_eval.seat_losses[seat] - lbr_exact_loss;
            let recovery = lbr_exact_gain / exact_br_gain;

            eprintln!(
                "Tiny T3 {call_model:?} seat {seat}: exact_br_gain={exact_br_gain:.6}, lbr_exact_gain={lbr_exact_gain:.6} (recovery={:.2}%), crn_gain={:.6} ± {:.6} (ci95), fb={:.4}",
                recovery * 100.0,
                lbr_res.gain,
                lbr_res.gain_ci95,
                lbr_res.deviator_fallback_rate
            );

            assert!(
                lbr_exact_gain <= exact_br_gain + 1e-9,
                "{call_model:?} seat {seat}: LBR exact gain ({lbr_exact_gain}) exceeded exact BR ({exact_br_gain})"
            );
            assert!(
                lbr_exact_gain >= 0.90 * exact_br_gain,
                "{call_model:?} seat {seat}: LBR recovery ({:.2}%) < 90% (lbr_exact={lbr_exact_gain}, exact_br={exact_br_gain})",
                recovery * 100.0
            );

            // CRN LBR gain agrees with LBR exact gain within 4 SE and never exceeds exact BR beyond 4 SE.
            let crn_diff = (lbr_res.gain - lbr_exact_gain).abs();
            let bound = 4.0 * lbr_res.gain_se.max(1e-9);
            assert!(
                crn_diff <= bound,
                "{call_model:?} seat {seat}: CRN gain ({}) disagrees with LBR exact gain ({lbr_exact_gain}) by {crn_diff} > 4*se ({bound})",
                lbr_res.gain
            );
            assert!(
                lbr_res.gain <= exact_br_gain + bound,
                "{call_model:?} seat {seat}: CRN gain ({}) exceeded exact BR ({exact_br_gain}) beyond 4*se ({bound})",
                lbr_res.gain
            );
        }
    }
}

#[test]
fn standard_p4_smoke_telemetry_crossplay_lbr_and_exports() {
    let rules_open = Rules::standard(4, CallModel::OpenCw);
    let rules_next = Rules::standard(4, CallModel::NextOnly);
    let fb_open = FallbackPolicy::for_rules(&rules_open);
    let fb_next = FallbackPolicy::for_rules(&rules_next);

    // 1. Self-play with telemetry + throughput check.
    let policies_open: [&dyn Policy; 4] = [&fb_open; 4];
    let policies_next: [&dyn Policy; 4] = [&fb_next; 4];
    let modes = [ActionMode::Abstract; 4];

    let t0 = Instant::now();
    let (sp_open, telemetry_open) =
        simulate_selfplay_with_telemetry(&rules_open, &policies_open, &modes, 100_000, 8, 42);
    let sp_secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "P=4 OpenCw self-play+telemetry: 100,000 rounds in {:.3}s ({:.0} rounds/s), mean_bids={:.2}, oot_call={:.4}, wild_break={:.4}",
        sp_secs,
        100_000.0 / sp_secs.max(1e-9),
        sp_open.mean_bids_per_round,
        sp_open.oot_call_rate,
        sp_open.wild_break_rate
    );

    let (sp_next, _telemetry_next) =
        simulate_selfplay_with_telemetry(&rules_next, &policies_next, &modes, 50_000, 8, 43);
    assert_eq!(sp_next.oot_call_rate, 0.0);
    assert!((sp_open.seat_losses.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(!sp_open.final_bid_freq_dist.is_empty());

    // 2. BlueprintPolicy fallback tracking check (empty table -> 100% fallback on non-forced nodes).
    let (max_rows, cap_floats) = recommended_a1_capacity(&rules_open);
    // Use tiny empty DenseTable just to verify fallback tracking without huge allocation:
    let empty_table = create_a1_dense_table(&rules_open, max_rows.min(16), cap_floats.min(128));
    let empty_bp = BlueprintPolicy::new(empty_table, rules_open, KeyMode::A1Dense, ActionMode::Abstract);
    let bp_stats = simulate_blueprint_selfplay(&empty_bp, ActionMode::Abstract, 2_000, 2, 99);
    assert!(
        bp_stats.fallback_decision_rate > 0.99,
        "empty BlueprintPolicy should hit fallback on ~100% of decisions, got {}",
        bp_stats.fallback_decision_rate
    );

    // 3. Cross-play report.
    let crossplay = run_crossplay(&rules_open, &fb_open, ActionMode::Abstract, 20_000, 4, 123);
    assert_eq!(crossplay.p, 4);
    assert_eq!(crossplay.scenarios.len(), 3);
    assert_eq!(crossplay.scenarios[0].opponent_name, "Maniac");
    assert_eq!(crossplay.scenarios[1].opponent_name, "HonestOnly");
    assert_eq!(crossplay.scenarios[2].opponent_name, "AlwaysMinRaise");
    for sc in &crossplay.scenarios {
        assert_eq!(sc.seat_losses.len(), 4);
        assert_eq!(sc.upstream_seat, 3);
        assert!((sc.seat_losses.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    // 4. Short A2 LBR run on P=4 OpenCw + certify_policy_lbr report check.
    let lbr_cfg = LbrConfig {
        key_mode: KeyMode::A2Hash,
        deviator_action_mode: ActionMode::FullLegal,
        opponent_action_mode: ActionMode::Abstract,
        train_iterations: 4_000,
        time_limit_secs: Some(2.0),
        num_epochs: 10,
        eval_rounds: 20_000,
        num_threads: 8,
        master_seed: 2026,
        hash_buckets: 1 << 18,
        max_rows: 100_000,
        capacity_floats: 12_000_000,
    };
    let lbr_report = certify_policy_lbr(&rules_open, &fb_open, &lbr_cfg);
    assert_eq!(lbr_report.p, 4);
    assert_eq!(lbr_report.seats.len(), 4);
    assert!(
        lbr_report.note.to_lowercase().contains("lower bound"),
        "LbrReport.note must explicitly state LBR is a lower bound: {}",
        lbr_report.note
    );
    let total_lbr_iters: u64 = lbr_report.seats.iter().map(|s| s.train_iterations).sum();
    let total_lbr_secs: f64 = lbr_report.seats.iter().map(|s| s.train_secs).sum();
    eprintln!(
        "P=4 OpenCw A2 FullLegal LBR smoke: {total_lbr_iters} iters across 4 seats in {:.3}s ({:.0} iters/s), max_seat_gain={:.4}, nash_conv={:.4}",
        total_lbr_secs,
        (total_lbr_iters as f64) / total_lbr_secs.max(1e-9),
        lbr_report.max_seat_gain,
        lbr_report.nash_conv
    );

    // 5. Write and validate all 6 export files.
    let out_dir = unique_temp_dir("p4_exports");
    fs::create_dir_all(&out_dir).expect("create temp dir");

    let summary_open = SummaryExport {
        p: 4,
        call_model: CallModel::OpenCw,
        selfplay: sp_open,
        lbr: Some(lbr_report),
    };
    let summary_next = SummaryExport {
        p: 4,
        call_model: CallModel::NextOnly,
        selfplay: sp_next,
        lbr: None,
    };

    let summary_path = out_dir.join("summary_P4.json");
    let opening_path = out_dir.join("opening_P4.csv");
    let call_curve_path = out_dir.join("call_curve_P4.csv");
    let raise_path = out_dir.join("raise_P4.csv");
    let open_vs_next_path = out_dir.join("open_vs_next_P4.json");
    let crossplay_path = out_dir.join("crossplay_P4.json");

    write_summary_json(&summary_path, &summary_open).expect("write_summary_json");
    write_opening_csv(&opening_path, &rules_open, &fb_open, ActionMode::Abstract)
        .expect("write_opening_csv");
    write_call_curve_csv(&call_curve_path, &telemetry_open).expect("write_call_curve_csv");
    write_raise_csv(&raise_path, &telemetry_open).expect("write_raise_csv");
    write_open_vs_next_json(&open_vs_next_path, &summary_open, &summary_next)
        .expect("write_open_vs_next_json");
    write_crossplay_json(&crossplay_path, &crossplay).expect("write_crossplay_json");

    // Parse JSON files back to verify valid schema & round-trip.
    let parsed_summary: SummaryExport =
        serde_json::from_str(&fs::read_to_string(&summary_path).unwrap()).unwrap();
    assert_eq!(parsed_summary.p, 4);
    assert!(parsed_summary.lbr.is_some());

    let parsed_ovn: OpenVsNextComparison =
        serde_json::from_str(&fs::read_to_string(&open_vs_next_path).unwrap()).unwrap();
    assert_eq!(parsed_ovn.p, 4);
    assert_eq!(parsed_ovn.seat_loss_diff_open_minus_next.len(), 4);

    let parsed_cp: CrossPlayReport =
        serde_json::from_str(&fs::read_to_string(&crossplay_path).unwrap()).unwrap();
    assert_eq!(parsed_cp.scenarios.len(), 3);

    // Validate CSV row counts & headers.
    let opening_csv = fs::read_to_string(&opening_path).unwrap();
    let opening_lines: Vec<&str> = opening_csv.lines().collect();
    assert_eq!(
        opening_lines.len(),
        253,
        "opening CSV must have header + 252 hand rows, got {}",
        opening_lines.len()
    );
    assert!(opening_lines[0].starts_with(
        "hand_id,c2,c3,c4,c5,c6,c1,weight,prob,top1_bid,top1_prob,top2_bid,top2_prob,top3_bid,top3_prob,p_open_ones,mean_open_freq,entropy"
    ));

    let call_csv = fs::read_to_string(&call_curve_path).unwrap();
    let call_lines: Vec<&str> = call_csv.lines().collect();
    assert!(call_lines.len() > 20, "expected populated call_curve.csv");
    assert_eq!(
        call_lines[0],
        "freq,face,own_support,sup,wild_state,role,count,call_prob"
    );

    let raise_csv = fs::read_to_string(&raise_path).unwrap();
    let raise_lines: Vec<&str> = raise_csv.lines().collect();
    assert!(raise_lines.len() > 5, "expected populated raise.csv");
    assert_eq!(
        raise_lines[0],
        "freq,wild_state,own_support,role,count,same_face_rate,switch_face_rate,jump0_rate,jump1_rate,jump2_rate,jump3plus_rate,ones_break_rate,ones_bid_rate"
    );
    for (_, wild, _, _, entry) in telemetry_open.iter_raises() {
        assert!(entry.ones_bid >= entry.ones_break);
        match wild {
            WildState::Wild => assert_eq!(entry.ones_bid, entry.ones_break),
            WildState::Pure => assert_eq!(entry.ones_break, 0),
        }
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn off_equilibrium_policies_and_edge_cases() {
    let rules = Rules::standard(4, CallModel::OpenCw);
    let hands = HandTable::new(rules.dice, rules.faces);
    let maniac = ManiacPolicy::for_rules(&rules);
    let honest = HonestOnlyPolicy::for_rules(&rules);
    let min_raise = AlwaysMinRaisePolicy::for_rules(&rules);

    let hand = hands.dice_to_id(&rules, &[5, 5, 1, 2, 3]); // three 5s (wild)

    // 1. Opening behavior.
    let open_state = PubState::new_round();
    let open_actions = legal_actions(&rules, &open_state, 0, ActionMode::FullLegal);
    let mut probs = vec![0.0; open_actions.len()];

    maniac.action_probs(&rules, &open_state, 0, hand, &open_actions, &mut probs);
    let m_idx = probs.iter().position(|&p| p == 1.0).expect("maniac one-hot");
    assert_eq!(
        open_actions[m_idx],
        Action::Bid(rules.make_bid(7, FaceRank(3)).unwrap()), // open_min(5) + 2 = 7 on face 5 (rank 3)
        "Maniac must open at open_min + 2 on best face"
    );

    min_raise.action_probs(&rules, &open_state, 0, hand, &open_actions, &mut probs);
    let mr_idx = probs.iter().position(|&p| p == 1.0).expect("min_raise one-hot");
    assert_eq!(
        open_actions[mr_idx],
        Action::Bid(rules.make_bid(5, FaceRank(3)).unwrap()),
        "AlwaysMinRaise must open at open_min on best face"
    );

    honest.action_probs(&rules, &open_state, 0, hand, &open_actions, &mut probs);
    assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    // 2. OOT behavior on an impossible bid (20x6 -> q = 0.0): Maniac & AlwaysMinRaise pass, HonestOnly calls.
    let impossible_bid = rules.make_bid(20, FaceRank(4)).unwrap();
    let pub_imp = open_state.apply_bid(&rules, 0, impossible_bid);
    let oot_actions = legal_actions(&rules, &pub_imp, 2, ActionMode::FullLegal);
    let mut oot_probs = vec![0.0; oot_actions.len()];

    maniac.action_probs(&rules, &pub_imp, 2, hand, &oot_actions, &mut oot_probs);
    assert_eq!(oot_probs, vec![0.0, 1.0], "Maniac never calls OOT");

    min_raise.action_probs(&rules, &pub_imp, 2, hand, &oot_actions, &mut oot_probs);
    assert_eq!(oot_probs, vec![0.0, 1.0], "AlwaysMinRaise never calls OOT");

    honest.action_probs(&rules, &pub_imp, 2, hand, &oot_actions, &mut oot_probs);
    assert_eq!(oot_probs, vec![1.0, 0.0], "HonestOnly calls OOT when q < 0.15");

    // 3. Forced top bid (20x1): every policy must call.
    let top_bid = BidId((rules.num_bids() - 1) as u8);
    let pub_top = open_state.apply_bid(&rules, 0, top_bid);
    let top_actions = legal_actions(&rules, &pub_top, 1, ActionMode::FullLegal);
    assert_eq!(top_actions.as_slice(), &[Action::Call]);
    let mut top_probs = [0.0; 1];
    for pol in [&maniac as &dyn Policy, &honest, &min_raise] {
        pol.action_probs(&rules, &pub_top, 1, hand, &top_actions, &mut top_probs);
        assert_eq!(top_probs, [1.0]);
    }

    // 4. Zero-round edge cases must not panic or produce NaN.
    let fb = FallbackPolicy::for_rules(&rules);
    let fb_policies: [&dyn Policy; 4] = [&fb; 4];
    let sp0 = simulate_selfplay(&rules, &fb_policies, &[ActionMode::Abstract; 4], 0, 2, 1);
    assert_eq!(sp0.rounds, 0);
    assert!(sp0.seat_losses.iter().all(|x| x.is_finite() && *x == 0.0));
    let crn0 = evaluate_seat_crn(
        &rules,
        0,
        &fb,
        ActionMode::Abstract,
        &fb,
        ActionMode::Abstract,
        0,
        2,
        1,
    );
    assert_eq!(crn0.rounds, 0);
    assert_eq!(crn0.gain, 0.0);
    let all0 = evaluate_candidate_vs_field_crn_fast(
        &rules,
        &fb,
        ActionMode::Abstract,
        &fb,
        ActionMode::Abstract,
        0,
        2,
        1,
    );
    assert_eq!(all0.total_rounds, 0);
    assert_eq!(all0.ev_loss_vs_uniform, 0.0);

    // 5. Single-thread determinism & default_for_standard config checks.
    let r1 = simulate_selfplay(&rules, &fb_policies, &[ActionMode::Abstract; 4], 2_000, 1, 777);
    let r2 = simulate_selfplay(&rules, &fb_policies, &[ActionMode::Abstract; 4], 2_000, 1, 777);
    assert_eq!(r1, r2);

    let std4 = LbrConfig::default_for_standard(4, 300.0);
    assert_eq!(std4.key_mode, KeyMode::A2Hash);
    assert_eq!(std4.deviator_action_mode, ActionMode::FullLegal);
    assert_eq!(std4.eval_rounds, 4_000_000);
    assert!(std4.hash_buckets >= (1 << 25));
    assert!(std4.max_rows >= 16_000_000);
    assert!(std4.capacity_floats >= 640_000_000);
    let std8 = LbrConfig::default_for_standard(8, 300.0);
    assert!(std8.hash_buckets >= (1 << 26));
    assert!(std8.max_rows >= 32_000_000);
    assert!(std8.capacity_floats >= 1_200_000_000);
}

#[test]
fn lbr_tiny_arena_multithreaded_saturation_never_panics() {
    let rules_p4 = Rules::standard(4, CallModel::OpenCw);
    let fb_p4 = FallbackPolicy::for_rules(&rules_p4);

    // 1. Float-bound saturation with 20 threads on P=4 FullLegal (max_n_act=96 -> 192 floats/row,
    //    float_headroom = 20 * 192 = 3,840; capacity_floats = 10,000 allows allocations then slams cap).
    let cfg_floats = LbrConfig {
        key_mode: KeyMode::A2Hash,
        deviator_action_mode: ActionMode::FullLegal,
        opponent_action_mode: ActionMode::Abstract,
        train_iterations: 2_000,
        time_limit_secs: Some(0.20),
        num_epochs: 4,
        eval_rounds: 500,
        num_threads: 20,
        master_seed: 0x1111_2222,
        hash_buckets: 1 << 14,
        max_rows: 8_192,
        capacity_floats: 10_000,
    };
    let (pol_f, res_f) = train_lbr_seat(&rules_p4, 0, &fb_p4, &cfg_floats);
    assert!(res_f.allocated_rows > 0);
    assert!(pol_f.store().arena().floats_used() <= cfg_floats.capacity_floats);
    assert!(pol_f.store().arena().allocated_rows() <= cfg_floats.max_rows);

    // 2. Row-bound saturation with 20 threads on P=4 FullLegal (row_headroom = 64; max_rows = 96).
    let cfg_rows = LbrConfig {
        hash_buckets: 1 << 14,
        max_rows: 96,
        capacity_floats: 1_000_000,
        master_seed: 0x3333_4444,
        ..cfg_floats.clone()
    };
    let (pol_r, res_r) = train_lbr_seat(&rules_p4, 1, &fb_p4, &cfg_rows);
    assert!(res_r.allocated_rows > 0);
    assert!(pol_r.store().arena().allocated_rows() <= cfg_rows.max_rows);

    // 3. Bucket-bound saturation with 20 threads on P=4 FullLegal (num_buckets = 128 -> max_load = 64).
    let cfg_buckets = LbrConfig {
        hash_buckets: 128,
        max_rows: 128,
        capacity_floats: 1_000_000,
        master_seed: 0x5555_6666,
        ..cfg_floats.clone()
    };
    let (pol_b, res_b) = train_lbr_seat(&rules_p4, 2, &fb_p4, &cfg_buckets);
    assert!(res_b.allocated_rows > 0);
    assert!(pol_b.store().arena().allocated_rows() < 128);

    // 4. P=8 FullLegal (max_n_act=192 -> 384 floats/row): 21 threads hammering tiny float cap
    //    (float_headroom = 21 * 384 = 8,064; capacity_floats = 12,000) and sub-headroom cap.
    let rules_p8 = Rules::standard(8, CallModel::OpenCw);
    let fb_p8 = FallbackPolicy::for_rules(&rules_p8);
    let cfg_p8_floats = LbrConfig {
        key_mode: KeyMode::A2Hash,
        deviator_action_mode: ActionMode::FullLegal,
        opponent_action_mode: ActionMode::Abstract,
        train_iterations: 400,
        time_limit_secs: Some(0.25),
        num_epochs: 4,
        eval_rounds: 200,
        num_threads: 21,
        master_seed: 0x7777_8888,
        hash_buckets: 1 << 12,
        max_rows: 2_048,
        capacity_floats: 12_000,
    };
    let (pol_p8, res_p8) = train_lbr_seat(&rules_p8, 0, &fb_p8, &cfg_p8_floats);
    assert!(res_p8.allocated_rows > 0);
    assert!(pol_p8.store().arena().floats_used() <= cfg_p8_floats.capacity_floats);

    let cfg_p8_sub = LbrConfig {
        hash_buckets: 32,
        max_rows: 32,
        capacity_floats: 4_096,
        train_iterations: 100,
        time_limit_secs: Some(0.10),
        num_threads: 20,
        master_seed: 0x9999_AAAA,
        ..cfg_p8_floats
    };
    let (_pol_sub, res_sub) = train_lbr_seat(&rules_p8, 0, &fb_p8, &cfg_p8_sub);
    assert_eq!(res_sub.allocated_rows, 0);
}

#[test]
fn tiny_t3_certify_full_history_blueprint_hit_aware() {
    for call_model in [CallModel::OpenCw, CallModel::NextOnly] {
        let rules = Rules::tiny_t3(call_model);
        let game = LiarsDiceGame::new(rules, KeyMode::FullHistoryHash, ActionMode::FullLegal);
        let store = HashTable::new(1 << 15, 16_384, 500_000);
        let mccfr_cfg = MccfrConfig {
            total_iterations: 30_000,
            num_epochs: 20,
            num_threads: 4,
            master_seed: 0xF011_0001 + u64::from(call_model == CallModel::NextOnly),
            p_tag: rules.p,
            ..MccfrConfig::default()
        };
        let _ = run_es_mccfr(&game, &store, &mccfr_cfg, |_, _, _| {});
        let blueprint =
            BlueprintPolicy::new(store, rules, KeyMode::FullHistoryHash, ActionMode::FullLegal);

        // Full certification via certify_policy_lbr_hit_aware must pass without panicking.
        let cfg = LbrConfig {
            key_mode: KeyMode::FullHistoryHash,
            deviator_action_mode: ActionMode::FullLegal,
            opponent_action_mode: ActionMode::FullLegal,
            train_iterations: 30_000,
            time_limit_secs: None,
            num_epochs: 20,
            eval_rounds: 30_000,
            num_threads: 4,
            master_seed: 0xF011_0100 + u64::from(call_model == CallModel::NextOnly),
            hash_buckets: 1 << 15,
            max_rows: 16_384,
            capacity_floats: 500_000,
        };
        let report = certify_policy_lbr_hit_aware(&rules, &blueprint, &cfg);
        assert_eq!(report.p, 3);
        assert_eq!(report.call_model, call_model);
        assert_eq!(report.seats.len(), 3);
        assert!(report.max_seat_gain.is_finite());
        assert!(report.nash_conv.is_finite());
        assert!(report.nash_conv_se.is_finite());
        assert!(report.note.to_lowercase().contains("lower bound"));

        // Zero-iteration training forces 100% LbrWithOpponentFallback delegation to the
        // FullHistoryHash BlueprintPolicy during CRN evaluation -> exact 0.0 gain & SE, no panic.
        let cfg_zero = LbrConfig {
            train_iterations: 0,
            eval_rounds: 5_000,
            ..cfg
        };
        let (_pol0, res0) = train_lbr_seat_hit_aware(&rules, 0, &blueprint, &cfg_zero);
        assert_eq!(res0.gain.to_bits(), 0.0f64.to_bits());
        assert_eq!(res0.gain_se.to_bits(), 0.0f64.to_bits());
    }
}

#[test]
#[should_panic(expected = "open_summary must have CallModel::OpenCw")]
fn write_open_vs_next_json_rejects_mismatched_call_models() {
    let rules_open = Rules::standard(4, CallModel::OpenCw);
    let rules_next = Rules::standard(4, CallModel::NextOnly);
    let fb_open = FallbackPolicy::for_rules(&rules_open);
    let fb_next = FallbackPolicy::for_rules(&rules_next);
    let policies_open: [&dyn Policy; 4] = [&fb_open; 4];
    let policies_next: [&dyn Policy; 4] = [&fb_next; 4];
    let sp_open = simulate_selfplay(
        &rules_open,
        &policies_open,
        &[ActionMode::Abstract; 4],
        100,
        1,
        1,
    );
    let sp_next = simulate_selfplay(
        &rules_next,
        &policies_next,
        &[ActionMode::Abstract; 4],
        100,
        1,
        2,
    );

    let summary_open = SummaryExport {
        p: 4,
        call_model: CallModel::OpenCw,
        selfplay: sp_open,
        lbr: None,
    };
    let summary_next = SummaryExport {
        p: 4,
        call_model: CallModel::NextOnly,
        selfplay: sp_next,
        lbr: None,
    };
    let path = unique_temp_dir("bad_ovn").join("bad.json");
    // Intentionally pass swapped order to trigger assertion.
    let _ = write_open_vs_next_json(&path, &summary_next, &summary_open);
}
