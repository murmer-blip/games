use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use clap::Parser;
use ld_cli::io::LoadedBlueprint;
use ld_cli::{
    run, solve_continuation_values, AbstractionArg, CalibrationReport, CallModelArg, Cli, Command,
    ContinuationReport, TinyVerificationReport, UniversalHumanReport,
};
use ld_core::{CallModel, Rules};
use ld_eval::{CrossPlayReport, LbrReport, OpenVsNextComparison, SummaryExport};
use ld_human::HumanReport;

fn unique_temp_dir(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("ld_cli_test_{label}_{pid}_{id}"))
}

#[test]
fn cli_parsing_all_subcommands_and_validation() {
    // 1. tiny defaults
    let cli = Cli::try_parse_from(["ld-cli", "tiny"]).expect("parse tiny");
    match cli.command {
        Command::Tiny(args) => {
            assert_eq!(args.threads, 8);
            assert!(args.out.is_none());
        }
        other => panic!("expected Tiny, got {other:?}"),
    }

    // 2. calibrate defaults
    let cli = Cli::try_parse_from(["ld-cli", "calibrate"]).expect("parse calibrate");
    match cli.command {
        Command::Calibrate(args) => {
            assert_eq!(args.secs, 120.0);
            assert_eq!(args.threads, 20);
            assert_eq!(args.seed, 42);
            assert_eq!(args.lbr_secs, 20.0);
            assert!(args.out.is_none());
        }
        other => panic!("expected Calibrate, got {other:?}"),
    }

    // 3. solve defaults and overrides
    let cli = Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "6",
        "--call-model",
        "open",
        "--out",
        "out/bp_p6.bin",
    ])
    .expect("parse solve");
    match cli.command {
        Command::Solve(args) => {
            assert_eq!(args.p, 6);
            assert_eq!(args.call_model, CallModelArg::Open);
            assert_eq!(args.abstraction, AbstractionArg::A1);
            assert_eq!(args.iterations, 400_000_000);
            assert_eq!(args.epochs, 200);
            assert_eq!(args.threads, 20);
            assert_eq!(args.seed, 20_261_224);
            assert_eq!(args.checkpoint_secs, 900.0);
            assert!(args.resume.is_none());
        }
        other => panic!("expected Solve, got {other:?}"),
    }

    // Reject out-of-range --p
    assert!(Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "3",
        "--call-model",
        "open",
        "--out",
        "x.bin"
    ])
    .is_err());
    assert!(Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "9",
        "--call-model",
        "open",
        "--out",
        "x.bin"
    ])
    .is_err());

    // 4. lbr defaults
    let cli = Cli::try_parse_from([
        "ld-cli",
        "lbr",
        "--p",
        "4",
        "--call-model",
        "next",
        "--blueprint",
        "bp.bin",
        "--out",
        "lbr.json",
    ])
    .expect("parse lbr");
    match cli.command {
        Command::Lbr(args) => {
            assert_eq!(args.p, 4);
            assert_eq!(args.call_model, CallModelArg::Next);
            assert_eq!(args.abstraction, AbstractionArg::A1);
            assert_eq!(args.secs_per_seat, 300.0);
            assert_eq!(args.iters_per_seat, 500_000_000);
            assert_eq!(args.eval_rounds, 4_000_000);
            assert_eq!(args.threads, 20);
            assert_eq!(args.seed, 9001);
        }
        other => panic!("expected Lbr, got {other:?}"),
    }

    // 5. eval defaults
    let cli = Cli::try_parse_from([
        "ld-cli",
        "eval",
        "--p",
        "5",
        "--call-model",
        "open",
        "--blueprint",
        "bp.bin",
        "--out-dir",
        "out/eval",
    ])
    .expect("parse eval");
    match cli.command {
        Command::Eval(args) => {
            assert_eq!(args.p, 5);
            assert_eq!(args.rounds, 100_000_000);
            assert_eq!(args.crossplay_rounds, 10_000_000);
            assert_eq!(args.threads, 20);
            assert_eq!(args.seed, 7001);
            assert_eq!(args.suffix, "");
        }
        other => panic!("expected Eval, got {other:?}"),
    }

    // 6. compare-models
    let cli = Cli::try_parse_from([
        "ld-cli",
        "compare-models",
        "--open-summary",
        "open.json",
        "--next-summary",
        "next.json",
        "--out",
        "cmp.json",
    ])
    .expect("parse compare-models");
    assert!(matches!(cli.command, Command::CompareModels(_)));

    // 7. human defaults
    let cli = Cli::try_parse_from([
        "ld-cli",
        "human",
        "--blueprint-dir",
        "out/bp",
        "--out-dir",
        "out/human",
    ])
    .expect("parse human");
    match cli.command {
        Command::Human(args) => {
            assert_eq!(args.call_model, CallModelArg::Open);
            assert_eq!(args.abstraction, AbstractionArg::A1);
            assert_eq!(args.blueprint_pattern, "blueprint_P{P}.bin");
            assert_eq!(args.p_list, "4,5,6,7,8");
            assert_eq!(args.seed_rounds, 1_000_000);
            assert_eq!(args.screen_rounds, 200_000);
            assert_eq!(args.confirm_rounds, 2_000_000);
            assert_eq!(args.all_human_rounds, 1_000_000);
            assert_eq!(args.lbr_secs_per_seat, 20.0);
            assert_eq!(args.lbr_eval_rounds, 2_000_000);
            assert_eq!(args.top_k, 5);
            assert_eq!(args.threads, 20);
            assert_eq!(args.seed, 5001);
        }
        other => panic!("expected Human, got {other:?}"),
    }

    // 8. continuation defaults
    let cli = Cli::try_parse_from([
        "ld-cli",
        "continuation",
        "--p",
        "4",
        "--baseline-blueprint",
        "bp.bin",
        "--baseline-summary",
        "sum.json",
        "--out",
        "cont.json",
    ])
    .expect("parse continuation");
    match cli.command {
        Command::Continuation(args) => {
            assert_eq!(args.p, 4);
            assert_eq!(args.call_model, CallModelArg::Open);
            assert_eq!(args.discount, 0.99);
            assert_eq!(args.fp_iters, 2);
            assert_eq!(args.solve_secs, 600.0);
            assert_eq!(args.eval_rounds, 20_000_000);
            assert_eq!(args.threads, 20);
            assert_eq!(args.seed, 8001);
        }
        other => panic!("expected Continuation, got {other:?}"),
    }
}

#[test]
fn continuation_circulant_solver_matches_analytical_worked_example() {
    let losses = [0.31, 0.27, 0.22, 0.20];
    let delta = 0.999_999;
    let expected = [0.0622, 0.0261, -0.0303, -0.0580];

    let v = solve_continuation_values(&losses, delta).expect("circulant solver failed");
    assert_eq!(v.len(), 4);

    // Zero-sum invariant within 1e-10.
    let v_sum: f64 = v.iter().sum();
    assert!(
        v_sum.abs() < 1e-10,
        "expected |sum(V)| < 1e-10, got {v_sum:.3e} (V={v:?})"
    );

    // Matches analytical worked example to < 1e-4.
    for (s, (&got, &exp)) in v.iter().zip(&expected).enumerate() {
        assert!(
            (got - exp).abs() < 1e-4,
            "seat {s}: got {got:.6}, expected {exp:.4} (diff={:.6})",
            (got - exp).abs()
        );
    }

    // Verify exact linear residual ||(I - delta * C) V - (L - 1/P)||_inf < 1e-12.
    let p = losses.len();
    for s in 0..p {
        let mut lhs = v[s];
        for r in 0..p {
            lhs -= delta * losses[(s + p - r) % p] * v[r];
        }
        let rhs = losses[s] - 1.0 / (p as f64);
        assert!(
            (lhs - rhs).abs() < 1e-12,
            "seat {s}: residual {:.3e} >= 1e-12",
            (lhs - rhs).abs()
        );
    }

    // Uniform seat losses yield exact zero continuation values across P=4..=8.
    for p_u8 in 4..=8 {
        let unif = vec![1.0 / (p_u8 as f64); p_u8];
        let v_zero = solve_continuation_values(&unif, 0.99).expect("uniform failed");
        for val in v_zero {
            assert!(val.abs() < 1e-14);
        }
    }

    // Error handling on invalid inputs.
    assert!(solve_continuation_values(&losses, 1.0).is_err());
    assert!(solve_continuation_values(&losses, -0.1).is_err());
    assert!(solve_continuation_values(&[1.0], 0.99).is_err());
    assert!(solve_continuation_values(&[0.5, -0.1, 0.3, 0.3], 0.99).is_err());
}

#[test]
fn end_to_end_pipeline_solve_lbr_eval_compare_human_continuation() {
    let dir = unique_temp_dir("pipeline");
    fs::create_dir_all(&dir).expect("create temp dir");

    let bp_open = dir.join("blueprint_P4.bin");
    let bp_next = dir.join("blueprint_P4_next.bin");
    let bp_a2 = dir.join("blueprint_P4_a2.bin");
    let lbr_open = dir.join("lbr_P4.json");
    let eval_dir = dir.join("eval");
    let cmp_json = dir.join("open_vs_next_P4.json");
    let human_dir = dir.join("human");
    let cont_json = dir.join("continuation_P4.json");

    // 1. Solve OpenCw (A1 Dense), then resume it to double iterations.
    let cli = Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "4",
        "--call-model",
        "open",
        "--abstraction",
        "a1",
        "--iterations",
        "2000",
        "--epochs",
        "10",
        "--threads",
        "4",
        "--checkpoint-secs",
        "0",
        "--out",
        bp_open.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("solve open A1 failed");
    assert!(bp_open.exists());

    // Resume OpenCw proportionally from 2000 @ 10 epochs -> 4000 @ 20 epochs.
    let cli = Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "4",
        "--call-model",
        "open",
        "--abstraction",
        "a1",
        "--iterations",
        "4000",
        "--epochs",
        "20",
        "--threads",
        "4",
        "--checkpoint-secs",
        "0",
        "--resume",
        bp_open.to_str().unwrap(),
        "--out",
        bp_open.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("resume open A1 failed");
    let open_hdr = LoadedBlueprint::load(
        &bp_open,
        Rules::standard(4, CallModel::OpenCw),
        AbstractionArg::A1,
    )
    .expect("load resumed A1")
    .header();
    assert_eq!(open_hdr.iterations, 4000);
    assert_eq!(open_hdr.epoch, 20);

    // Resuming an OpenCw checkpoint with --call-model next must fail config_hash check!
    let bad_resume = Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "4",
        "--call-model",
        "next",
        "--abstraction",
        "a1",
        "--iterations",
        "5000",
        "--epochs",
        "10",
        "--threads",
        "2",
        "--checkpoint-secs",
        "0",
        "--resume",
        bp_open.to_str().unwrap(),
        "--out",
        bp_next.to_str().unwrap(),
    ])
    .unwrap();
    assert!(
        run(bad_resume).is_err(),
        "resuming with mismatched call_model must fail config_hash check"
    );

    // 2. Solve + Resume A2 HashTable on small capacity to verify A2 code path too.
    let cli = Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "4",
        "--call-model",
        "open",
        "--abstraction",
        "a2",
        "--iterations",
        "300",
        "--epochs",
        "5",
        "--threads",
        "2",
        "--checkpoint-secs",
        "0",
        "--hash-buckets",
        "524288",
        "--max-rows",
        "262144",
        "--capacity-floats",
        "8000000",
        "--out",
        bp_a2.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("solve open A2 failed");

    // Resume A2 proportionally from 300 @ 5 epochs -> 600 @ 10 epochs.
    let cli = Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "4",
        "--call-model",
        "open",
        "--abstraction",
        "a2",
        "--iterations",
        "600",
        "--epochs",
        "10",
        "--threads",
        "2",
        "--checkpoint-secs",
        "0",
        "--resume",
        bp_a2.to_str().unwrap(),
        "--out",
        bp_a2.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("resume open A2 failed");
    let a2_hdr = LoadedBlueprint::load(
        &bp_a2,
        Rules::standard(4, CallModel::OpenCw),
        AbstractionArg::A2,
    )
    .expect("load resumed A2")
    .header();
    assert_eq!(a2_hdr.iterations, 600);
    assert_eq!(a2_hdr.epoch, 10);

    // 3. Solve NextOnly (A1 Dense).
    let cli = Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "4",
        "--call-model",
        "next",
        "--abstraction",
        "a1",
        "--iterations",
        "2000",
        "--epochs",
        "10",
        "--threads",
        "4",
        "--checkpoint-secs",
        "0",
        "--out",
        bp_next.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("solve next A1 failed");

    // 4. LBR on OpenCw blueprint (fast small settings).
    let cli = Cli::try_parse_from([
        "ld-cli",
        "lbr",
        "--p",
        "4",
        "--call-model",
        "open",
        "--abstraction",
        "a1",
        "--blueprint",
        bp_open.to_str().unwrap(),
        "--secs-per-seat",
        "0.2",
        "--iters-per-seat",
        "1000",
        "--eval-rounds",
        "2000",
        "--threads",
        "4",
        "--hash-buckets",
        "65536",
        "--max-rows",
        "32768",
        "--capacity-floats",
        "2000000",
        "--epochs",
        "10",
        "--out",
        lbr_open.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("lbr open failed");
    let lbr_rep: LbrReport =
        serde_json::from_str(&fs::read_to_string(&lbr_open).unwrap()).expect("parse lbr json");
    assert_eq!(lbr_rep.p, 4);
    assert_eq!(lbr_rep.call_model, CallModel::OpenCw);
    assert_eq!(lbr_rep.seats.len(), 4);

    // 5. Eval OpenCw (with --lbr-json) and NextOnly (with --suffix _next).
    let cli = Cli::try_parse_from([
        "ld-cli",
        "eval",
        "--p",
        "4",
        "--call-model",
        "open",
        "--blueprint",
        bp_open.to_str().unwrap(),
        "--lbr-json",
        lbr_open.to_str().unwrap(),
        "--rounds",
        "5000",
        "--crossplay-rounds",
        "2000",
        "--threads",
        "4",
        "--out-dir",
        eval_dir.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("eval open failed");

    let cli = Cli::try_parse_from([
        "ld-cli",
        "eval",
        "--p",
        "4",
        "--call-model",
        "next",
        "--blueprint",
        bp_next.to_str().unwrap(),
        "--rounds",
        "5000",
        "--crossplay-rounds",
        "2000",
        "--threads",
        "4",
        "--out-dir",
        eval_dir.to_str().unwrap(),
        "--suffix",
        "_next",
    ])
    .unwrap();
    run(cli).expect("eval next failed");

    let open_sum_path = eval_dir.join("summary_P4.json");
    let next_sum_path = eval_dir.join("summary_P4_next.json");
    for f in [
        "summary_P4.json",
        "opening_P4.csv",
        "call_curve_P4.csv",
        "raise_P4.csv",
        "crossplay_P4.json",
        "summary_P4_next.json",
        "opening_P4_next.csv",
        "call_curve_P4_next.csv",
        "raise_P4_next.csv",
        "crossplay_P4_next.json",
    ] {
        assert!(eval_dir.join(f).exists(), "missing eval output {f}");
    }

    let open_sum: SummaryExport =
        serde_json::from_str(&fs::read_to_string(&open_sum_path).unwrap()).unwrap();
    assert!(open_sum.lbr.is_some());
    let cp: CrossPlayReport =
        serde_json::from_str(&fs::read_to_string(eval_dir.join("crossplay_P4.json")).unwrap())
            .unwrap();
    assert_eq!(cp.scenarios.len(), 3);

    // 6. compare-models
    let cli = Cli::try_parse_from([
        "ld-cli",
        "compare-models",
        "--open-summary",
        open_sum_path.to_str().unwrap(),
        "--next-summary",
        next_sum_path.to_str().unwrap(),
        "--out",
        cmp_json.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("compare-models failed");
    let cmp: OpenVsNextComparison =
        serde_json::from_str(&fs::read_to_string(&cmp_json).unwrap()).unwrap();
    assert_eq!(cmp.p, 4);
    assert_eq!(cmp.seat_loss_diff_open_minus_next.len(), 4);

    // 7. human (fast settings on P=4)
    let cli = Cli::try_parse_from([
        "ld-cli",
        "human",
        "--call-model",
        "open",
        "--blueprint-dir",
        dir.to_str().unwrap(),
        "--blueprint-pattern",
        "blueprint_P{P}.bin",
        "--p-list",
        "4",
        "--out-dir",
        human_dir.to_str().unwrap(),
        "--seed-rounds",
        "2000",
        "--screen-rounds",
        "1000",
        "--confirm-rounds",
        "2000",
        "--all-human-rounds",
        "1000",
        "--lbr-secs-per-seat",
        "0.1",
        "--lbr-iters-per-seat",
        "500",
        "--lbr-eval-rounds",
        "1000",
        "--top-k",
        "1",
        "--max-coord-passes",
        "1",
        "--threads",
        "4",
    ])
    .unwrap();
    run(cli).expect("human failed");

    let human_p4: HumanReport =
        serde_json::from_str(&fs::read_to_string(human_dir.join("human_P4.json")).unwrap())
            .expect("parse human_P4.json");
    assert_eq!(human_p4.p, 4);
    assert_eq!(human_p4.levels.len(), 3);
    assert_eq!(human_p4.universal_levels.len(), 3);

    let human_uni: UniversalHumanReport = serde_json::from_str(
        &fs::read_to_string(human_dir.join("human_universal.json")).unwrap(),
    )
    .expect("parse human_universal.json");
    assert_eq!(human_uni.p_list, vec![4]);
    assert_eq!(human_uni.universal_params.len(), 3);
    assert_eq!(human_uni.per_p_evaluations.len(), 1);

    // 8. continuation (2 fixed-point iterations, fast settings)
    let cli = Cli::try_parse_from([
        "ld-cli",
        "continuation",
        "--p",
        "4",
        "--call-model",
        "open",
        "--baseline-blueprint",
        bp_open.to_str().unwrap(),
        "--baseline-summary",
        open_sum_path.to_str().unwrap(),
        "--discount",
        "0.99",
        "--fp-iters",
        "2",
        "--solve-secs",
        "0.2",
        "--solve-iterations",
        "2000",
        "--epochs",
        "10",
        "--eval-rounds",
        "2000",
        "--threads",
        "4",
        "--out",
        cont_json.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("continuation failed");

    let cont_rep: ContinuationReport =
        serde_json::from_str(&fs::read_to_string(&cont_json).unwrap())
            .expect("parse continuation JSON");
    assert_eq!(cont_rep.p, 4);
    assert_eq!(cont_rep.iterations.len(), 2);
    for it in &cont_rep.iterations {
        assert!(it.seat_values_sum.abs() < 1e-10);
        assert_eq!(it.updated_seat_losses.len(), 4);
        assert!(it.strategy_shift.opening_l1_shift.is_finite());
        assert!(it.strategy_shift.calling_l1_shift.is_finite());
        assert!(it.strategy_shift.opening_l1_shift >= 0.0);
        assert!(it.strategy_shift.calling_l1_shift >= 0.0);
    }

    // Verify atomic writes left no stray `.tmp` files behind.
    for entry in fs::read_dir(&eval_dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.ends_with(".tmp"), "stray temp file in eval_dir: {name}");
    }
    assert!(
        !cmp_json.with_extension("json.tmp").exists(),
        "stray temp file for compare-models output"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn end_to_end_tiny_subcommand_passes_all_verification_bars() {
    let dir = unique_temp_dir("tiny");
    let out_json = dir.join("tiny.json");
    let cli = Cli::try_parse_from([
        "ld-cli",
        "tiny",
        "--threads",
        "8",
        "--out",
        out_json.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("tiny subcommand must pass all verification acceptance bars");

    let rep: TinyVerificationReport =
        serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).expect("parse tiny json");
    assert!(rep.all_passed);
    assert!(rep.kuhn.passed);
    assert!(rep.kuhn.exploitability < 1e-3);
    assert!(rep.kuhn.ev_p0_abs_err < 1e-3);
    assert!(rep.tiny_t2.passed);
    assert!(rep.tiny_t3_open.passed);
    assert!(rep.tiny_t3_next.passed);
    assert!(rep.tiny_t2.cfr_plus_exploitability < 1e-4);
    assert!((rep.tiny_t2.cfr_plus_p0_loss - 38.0 / 81.0).abs() < 1e-4);
    assert!(rep.tiny_t2.mccfr_exploitability < 2e-3);
    assert!(rep.tiny_t3_open.cfr_plus_nash_conv < 0.01);
    assert!(rep.tiny_t3_open.mccfr_nash_conv < 0.01);
    assert!(rep.tiny_t3_open.min_lbr_recovery_fraction >= 0.90);
    assert!(rep.tiny_t3_next.cfr_plus_nash_conv < 0.01);
    assert!(rep.tiny_t3_next.mccfr_nash_conv < 0.01);
    assert!(rep.tiny_t3_next.min_lbr_recovery_fraction >= 0.90);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn end_to_end_calibrate_smoke() {
    let dir = unique_temp_dir("calibrate");
    let out_json = dir.join("cal.json");
    let cli = Cli::try_parse_from([
        "ld-cli",
        "calibrate",
        "--secs",
        "0.05",
        "--lbr-secs",
        "0.05",
        "--threads",
        "4",
        "--out",
        out_json.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("calibrate smoke failed");

    let rep: CalibrationReport =
        serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).expect("parse cal json");
    assert_eq!(rep.solve_probes.len(), 4);
    assert_eq!(rep.lbr_probes.len(), 2);
    assert_eq!(rep.projection.per_p.len(), 5);
    assert!(rep.projection.fits_12h_target);
    assert!(rep.projection.fits_15h_soft_cap);
    for sp in &rep.solve_probes {
        assert!(sp.iterations_done > 0);
        assert!(sp.iters_per_sec > 0.0);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn solve_resume_schedule_validation_and_midrun_resume() {
    let dir = unique_temp_dir("resume_sched");
    fs::create_dir_all(&dir).expect("create temp dir");
    let rules = Rules::standard(4, CallModel::OpenCw);

    // 1. Fresh solve with --epochs 0 or > (1<<31)-1 must bail cleanly (never panic).
    let bp_zero = dir.join("bp_zero.bin");
    for bad_epochs in ["0", "2147483648"] {
        let cli = Cli::try_parse_from([
            "ld-cli",
            "solve",
            "--p",
            "4",
            "--call-model",
            "open",
            "--iterations",
            "1000",
            "--epochs",
            bad_epochs,
            "--threads",
            "2",
            "--checkpoint-secs",
            "0",
            "--out",
            bp_zero.to_str().unwrap(),
        ])
        .unwrap();
        assert!(
            run(cli).is_err(),
            "solve with --epochs {bad_epochs} must fail cleanly"
        );
    }

    // 2. Mid-run resume: checkpoint at (900 iters, epoch 5) falls strictly inside epoch 5
    //    ([800, 1000)) of a (2000 iters, 10 epochs) schedule. Resuming finishes epochs 5..=10.
    let bp_mid = dir.join("bp_mid.bin");
    let cli = Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "4",
        "--call-model",
        "open",
        "--iterations",
        "900",
        "--epochs",
        "5",
        "--threads",
        "2",
        "--checkpoint-secs",
        "0",
        "--out",
        bp_mid.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("initial mid-run checkpoint solve failed");
    let mid_hdr = LoadedBlueprint::load(&bp_mid, rules, AbstractionArg::A1)
        .expect("load mid checkpoint")
        .header();
    assert_eq!(mid_hdr.iterations, 900);
    assert_eq!(mid_hdr.epoch, 5);

    let cli = Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "4",
        "--call-model",
        "open",
        "--iterations",
        "2000",
        "--epochs",
        "10",
        "--threads",
        "2",
        "--checkpoint-secs",
        "0",
        "--resume",
        bp_mid.to_str().unwrap(),
        "--out",
        bp_mid.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("mid-run resume to 2000 @ 10 failed");
    let hdr_2k = LoadedBlueprint::load(&bp_mid, rules, AbstractionArg::A1)
        .expect("load 2k checkpoint")
        .header();
    assert_eq!(hdr_2k.iterations, 2000);
    assert_eq!(hdr_2k.epoch, 10);

    // 3. Proportional extension: 2000 @ 10 -> 4000 @ 20 succeeds without skipping iterations.
    let cli = Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "4",
        "--call-model",
        "open",
        "--iterations",
        "4000",
        "--epochs",
        "20",
        "--threads",
        "2",
        "--checkpoint-secs",
        "0",
        "--resume",
        bp_mid.to_str().unwrap(),
        "--out",
        bp_mid.to_str().unwrap(),
    ])
    .unwrap();
    run(cli).expect("proportional extension 2000 @ 10 -> 4000 @ 20 failed");
    let hdr_4k = LoadedBlueprint::load(&bp_mid, rules, AbstractionArg::A1)
        .expect("load 4k checkpoint")
        .header();
    assert_eq!(hdr_4k.iterations, 4000);
    assert_eq!(hdr_4k.epoch, 20);

    // 4. Invalid resume: extending iterations without scaling epochs would skip iterations.
    let cli = Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "4",
        "--call-model",
        "open",
        "--iterations",
        "8000",
        "--epochs",
        "20",
        "--threads",
        "2",
        "--checkpoint-secs",
        "0",
        "--resume",
        bp_mid.to_str().unwrap(),
        "--out",
        bp_mid.to_str().unwrap(),
    ])
    .unwrap();
    let err = run(cli).expect_err("non-proportional resume skipping iterations must fail");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("skip") && msg.contains("--epochs"),
        "unexpected error message for skipped iterations: {msg}"
    );

    // 5. Invalid resume: epoch downgrade (epochs 10 < checkpoint epoch 20) must fail.
    let cli = Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "4",
        "--call-model",
        "open",
        "--iterations",
        "4000",
        "--epochs",
        "10",
        "--threads",
        "2",
        "--checkpoint-secs",
        "0",
        "--resume",
        bp_mid.to_str().unwrap(),
        "--out",
        bp_mid.to_str().unwrap(),
    ])
    .unwrap();
    let err = run(cli).expect_err("epoch downgrade resume must fail");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("--epochs") && msg.contains("20"),
        "unexpected error message for epoch downgrade: {msg}"
    );

    // 6. Invalid resume: --epochs 0 must fail cleanly without panicking.
    let cli = Cli::try_parse_from([
        "ld-cli",
        "solve",
        "--p",
        "4",
        "--call-model",
        "open",
        "--iterations",
        "4000",
        "--epochs",
        "0",
        "--threads",
        "2",
        "--checkpoint-secs",
        "0",
        "--resume",
        bp_mid.to_str().unwrap(),
        "--out",
        bp_mid.to_str().unwrap(),
    ])
    .unwrap();
    assert!(run(cli).is_err(), "resume with --epochs 0 must fail cleanly");

    // Verify checkpoint header remained completely intact after rejected resumes.
    let hdr_after = LoadedBlueprint::load(&bp_mid, rules, AbstractionArg::A1)
        .expect("checkpoint should remain intact after rejected resumes")
        .header();
    assert_eq!(hdr_after.iterations, 4000);
    assert_eq!(hdr_after.epoch, 20);

    // 7. Invalid --epochs in `continuation` must also fail cleanly before loading anything.
    for bad_epochs in ["0", "2147483648"] {
        let cli = Cli::try_parse_from([
            "ld-cli",
            "continuation",
            "--p",
            "4",
            "--baseline-blueprint",
            bp_mid.to_str().unwrap(),
            "--baseline-summary",
            dir.join("missing.json").to_str().unwrap(),
            "--epochs",
            bad_epochs,
            "--out",
            dir.join("cont_bad.json").to_str().unwrap(),
        ])
        .unwrap();
        assert!(
            run(cli).is_err(),
            "continuation with --epochs {bad_epochs} must fail cleanly"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
