//! Off-equilibrium opponent policies, cross-play robustness evaluator, and JSON/CSV exporters.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::Result;
use ld_abs::{legal_actions, ActionMode};
use ld_core::{
    derive_seed, Action, BidId, CallModel, FaceRank, HandId, HandTable, Policy, ProbTable,
    PubState, Rules, WildState,
};
use serde::{Deserialize, Serialize};

use crate::lbr::LbrReport;
use crate::selfplay::{simulate_selfplay, SelfPlayStats, TelemetryTables};

#[inline]
fn best_face_rank(rules: &Rules, hands: &HandTable, hand: HandId, wild: WildState) -> FaceRank {
    let limit = if wild == WildState::Wild {
        // Under Wild, c_x + c_1 >= c_1 for any non-1 face x.
        rules.faces - 1
    } else {
        rules.faces
    };
    let mut best_rank = FaceRank(0);
    let mut best_count = 0u8;
    for r in 0..limit {
        let rank = FaceRank(r);
        let c = hands.own_match_count(rules, hand, rank, wild);
        if c >= best_count {
            best_count = c;
            best_rank = rank;
        }
    }
    best_rank
}

#[inline]
fn min_bid_index(actions: &[Action]) -> Option<usize> {
    let mut best: Option<(usize, BidId)> = None;
    for (i, &a) in actions.iter().enumerate() {
        if let Action::Bid(b) = a {
            match best {
                None => best = Some((i, b)),
                Some((_, cur)) if b < cur => best = Some((i, b)),
                _ => {}
            }
        }
    }
    best.map(|(i, _)| i)
}

#[inline]
fn max_bid_index_up_to_freq(rules: &Rules, actions: &[Action], max_freq: u8) -> Option<usize> {
    let mut best: Option<(usize, BidId)> = None;
    for (i, &a) in actions.iter().enumerate() {
        if let Action::Bid(b) = a {
            if rules.bid_freq(b) <= max_freq {
                match best {
                    None => best = Some((i, b)),
                    Some((_, cur)) if b > cur => best = Some((i, b)),
                    _ => {}
                }
            }
        }
    }
    best.map(|(i, _)| i)
}

#[inline]
fn set_one_hot(actions: &[Action], out_probs: &mut [f64], target: Action) {
    out_probs.fill(0.0);
    let idx = actions.iter().position(|&a| a == target).unwrap_or(0);
    out_probs[idx] = 1.0;
}

/// Aggressive over-bidder off-equilibrium opponent:
/// - Opens `+2` above `open_min` on best face.
/// - Jumps `+2` when raising; calls in turn only if `q < 0.05`.
/// - Never calls out of turn.
#[derive(Clone, Debug)]
pub struct ManiacPolicy {
    pub probs: ProbTable,
    pub hands: HandTable,
}

impl ManiacPolicy {
    pub fn new(probs: ProbTable, hands: HandTable) -> Self {
        assert_eq!(probs.faces(), hands.faces());
        Self { probs, hands }
    }

    pub fn for_rules(rules: &Rules) -> Self {
        Self::new(
            ProbTable::for_rules(rules),
            HandTable::new(rules.dice, rules.faces),
        )
    }
}

impl Policy for ManiacPolicy {
    fn action_probs(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) {
        assert_eq!(actions.len(), out_probs.len());
        assert!(!actions.is_empty());
        out_probs.fill(0.0);

        match pub_state.standing {
            None => {
                let target_freq = rules.open_min.saturating_add(2).min(rules.max_freq());
                let rank = best_face_rank(rules, &self.hands, hand, WildState::Wild);
                if let Some(target_bid) = rules.make_bid(target_freq, rank) {
                    if let Some(idx) = actions.iter().position(|&a| a == Action::Bid(target_bid)) {
                        out_probs[idx] = 1.0;
                        return;
                    }
                }
                let idx = max_bid_index_up_to_freq(rules, actions, target_freq)
                    .or_else(|| min_bid_index(actions))
                    .unwrap_or(0);
                out_probs[idx] = 1.0;
            }
            Some(standing) => {
                let role = pub_state.role_of(rules, seat);
                if role >= 2 {
                    set_one_hot(actions, out_probs, Action::Pass);
                    return;
                }

                let st_rank = rules.bid_rank(standing);
                let own_match =
                    self.hands
                        .own_match_count(rules, hand, st_rank, pub_state.wild);
                let q = self
                    .probs
                    .prob_bid_true(rules, standing, pub_state.wild, own_match);

                if q < 0.05 || min_bid_index(actions).is_none() {
                    set_one_hot(actions, out_probs, Action::Call);
                    return;
                }

                let target_freq = rules
                    .bid_freq(standing)
                    .saturating_add(2)
                    .min(rules.max_freq());
                let best_rank = best_face_rank(rules, &self.hands, hand, pub_state.wild);
                if let Some(target_bid) = rules.make_bid(target_freq, best_rank) {
                    if rules.is_legal_raise(standing, target_bid) {
                        if let Some(idx) =
                            actions.iter().position(|&a| a == Action::Bid(target_bid))
                        {
                            out_probs[idx] = 1.0;
                            return;
                        }
                    }
                }

                let idx = max_bid_index_up_to_freq(rules, actions, target_freq)
                    .or_else(|| min_bid_index(actions))
                    .unwrap_or(0);
                out_probs[idx] = 1.0;
            }
        }
    }
}

/// Non-bluffing honest off-equilibrium opponent:
/// - Opens at `max(open_min, expected + own_match - 1)` on best face if `q >= 0.50`, else `open_min`.
/// - Calls in turn whenever `q < 0.50`; otherwise raises minimally on the highest-`q` face.
/// - Calls out of turn if `q < 0.15`.
#[derive(Clone, Debug)]
pub struct HonestOnlyPolicy {
    pub probs: ProbTable,
    pub hands: HandTable,
}

impl HonestOnlyPolicy {
    pub fn new(probs: ProbTable, hands: HandTable) -> Self {
        assert_eq!(probs.faces(), hands.faces());
        Self { probs, hands }
    }

    pub fn for_rules(rules: &Rules) -> Self {
        Self::new(
            ProbTable::for_rules(rules),
            HandTable::new(rules.dice, rules.faces),
        )
    }
}

impl Policy for HonestOnlyPolicy {
    fn action_probs(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) {
        assert_eq!(actions.len(), out_probs.len());
        assert!(!actions.is_empty());
        out_probs.fill(0.0);

        match pub_state.standing {
            None => {
                let best_rank = best_face_rank(rules, &self.hands, hand, WildState::Wild);
                let own_match =
                    self.hands
                        .own_match_count(rules, hand, best_rank, WildState::Wild);
                let expected =
                    ((rules.others_dice() as f64) * (2.0 / (rules.faces as f64))).floor() as u8;
                let cand_freq = expected
                    .saturating_add(own_match)
                    .saturating_sub(1)
                    .max(rules.open_min)
                    .min(rules.max_freq());

                let chosen_freq = if let Some(cand_bid) = rules.make_bid(cand_freq, best_rank) {
                    let q = self.probs.prob_bid_true(
                        rules,
                        cand_bid,
                        WildState::Wild,
                        own_match,
                    );
                    if q >= 0.50 {
                        cand_freq
                    } else {
                        rules.open_min
                    }
                } else {
                    rules.open_min
                };

                if let Some(target_bid) = rules.make_bid(chosen_freq, best_rank) {
                    if let Some(idx) = actions.iter().position(|&a| a == Action::Bid(target_bid)) {
                        out_probs[idx] = 1.0;
                        return;
                    }
                }
                let idx = min_bid_index(actions).unwrap_or(0);
                out_probs[idx] = 1.0;
            }
            Some(standing) => {
                let role = pub_state.role_of(rules, seat);
                let st_rank = rules.bid_rank(standing);
                let own_match =
                    self.hands
                        .own_match_count(rules, hand, st_rank, pub_state.wild);
                let q = self
                    .probs
                    .prob_bid_true(rules, standing, pub_state.wild, own_match);

                if role >= 2 {
                    let want = if q < 0.15 {
                        Action::Call
                    } else {
                        Action::Pass
                    };
                    set_one_hot(actions, out_probs, want);
                    return;
                }

                if q < 0.50 || min_bid_index(actions).is_none() {
                    set_one_hot(actions, out_probs, Action::Call);
                    return;
                }

                // Minimal legal raise per face rank, picking the face with highest true probability q.
                let mut min_per_rank: [Option<(usize, BidId)>; 6] = [None; 6];
                for (i, &a) in actions.iter().enumerate() {
                    if let Action::Bid(b) = a {
                        let r = rules.bid_rank(b).0 as usize;
                        match min_per_rank[r] {
                            None => min_per_rank[r] = Some((i, b)),
                            Some((_, cur)) if b < cur => min_per_rank[r] = Some((i, b)),
                            _ => {}
                        }
                    }
                }

                let mut best_choice: Option<(usize, BidId, f64)> = None;
                for slot in min_per_rank.iter().take(rules.faces as usize).flatten() {
                    let &(idx, bid) = slot;
                    let r = rules.bid_rank(bid);
                    let next_wild = rules.next_wild_state(pub_state.wild, bid);
                    let own = self.hands.own_match_count(rules, hand, r, next_wild);
                    let q_bid = self.probs.prob_bid_true(rules, bid, next_wild, own);
                    let better = match best_choice {
                        None => true,
                        Some((_, cur_bid, cur_q)) => {
                            q_bid > cur_q + 1e-15
                                || ((q_bid - cur_q).abs() <= 1e-15 && bid < cur_bid)
                        }
                    };
                    if better {
                        best_choice = Some((idx, bid, q_bid));
                    }
                }

                if let Some((idx, _, _)) = best_choice {
                    out_probs[idx] = 1.0;
                } else {
                    set_one_hot(actions, out_probs, Action::Call);
                }
            }
        }
    }
}

/// Passive minimum-raising off-equilibrium opponent:
/// - Opens at `(open_min, best_face)`.
/// - Always makes the minimum legal raise whenever any raise is legal.
/// - Only calls when forced at the top bid; never calls out of turn.
#[derive(Clone, Debug)]
pub struct AlwaysMinRaisePolicy {
    pub hands: HandTable,
}

impl AlwaysMinRaisePolicy {
    pub fn new(hands: HandTable) -> Self {
        Self { hands }
    }

    pub fn for_rules(rules: &Rules) -> Self {
        Self::new(HandTable::new(rules.dice, rules.faces))
    }
}

impl Policy for AlwaysMinRaisePolicy {
    fn action_probs(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) {
        assert_eq!(actions.len(), out_probs.len());
        assert!(!actions.is_empty());
        out_probs.fill(0.0);

        match pub_state.standing {
            None => {
                let best_rank = best_face_rank(rules, &self.hands, hand, WildState::Wild);
                if let Some(target_bid) = rules.make_bid(rules.open_min, best_rank) {
                    if let Some(idx) = actions.iter().position(|&a| a == Action::Bid(target_bid)) {
                        out_probs[idx] = 1.0;
                        return;
                    }
                }
                let idx = min_bid_index(actions).unwrap_or(0);
                out_probs[idx] = 1.0;
            }
            Some(_) => {
                let role = pub_state.role_of(rules, seat);
                if role >= 2 {
                    set_one_hot(actions, out_probs, Action::Pass);
                } else if let Some(idx) = min_bid_index(actions) {
                    out_probs[idx] = 1.0;
                } else {
                    set_one_hot(actions, out_probs, Action::Call);
                }
            }
        }
    }
}

/// Single off-equilibrium cross-play scenario (Seat 0 = off-equilibrium opponent, Seats `1..P-1` = blueprint).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossPlayScenario {
    pub opponent_name: String,
    pub opponent_seat: u8,
    pub rounds: u64,
    pub seat_losses: Vec<f64>,
    pub seat_loss_se: Vec<f64>,
    pub seat_loss_delta_vs_baseline: Vec<f64>,
    pub opponent_loss: f64,
    pub opponent_delta: f64,
    pub seat1_next_loss: f64,
    pub seat1_next_delta: f64,
    pub upstream_seat: u8,
    pub upstream_loss: f64,
    pub upstream_delta: f64,
    pub far_seats_mean_loss: f64,
    pub far_seats_mean_delta: f64,
}

/// Cross-play robustness report comparing all-blueprint baseline against 3 off-equilibrium Seat 0 opponents.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossPlayReport {
    pub p: u8,
    pub call_model: CallModel,
    pub rounds_per_scenario: u64,
    pub baseline_seat_losses: Vec<f64>,
    pub baseline_seat_loss_se: Vec<f64>,
    pub scenarios: Vec<CrossPlayScenario>,
}

/// Runs baseline all-blueprint self-play plus 3 off-equilibrium Seat 0 scenarios
/// (`Maniac`, `HonestOnly`, `AlwaysMinRaise`) against `P - 1` copies of `blueprint`.
pub fn run_crossplay(
    rules: &Rules,
    blueprint: &dyn Policy,
    blueprint_mode: ActionMode,
    rounds: u64,
    num_threads: usize,
    seed: u64,
) -> CrossPlayReport {
    rules.validate();
    let p = rules.p as usize;

    let base_policies: Vec<&dyn Policy> = vec![blueprint; p];
    let base_modes = vec![blueprint_mode; p];
    let baseline = simulate_selfplay(
        rules,
        &base_policies,
        &base_modes,
        rounds,
        num_threads,
        derive_seed(seed, rules.p, 0, 0xC205),
    );

    let maniac = ManiacPolicy::for_rules(rules);
    let honest = HonestOnlyPolicy::for_rules(rules);
    let min_raise = AlwaysMinRaisePolicy::for_rules(rules);

    let opponents: [(&str, &dyn Policy); 3] = [
        ("Maniac", &maniac),
        ("HonestOnly", &honest),
        ("AlwaysMinRaise", &min_raise),
    ];

    let mut scenarios = Vec::with_capacity(opponents.len());
    let upstream = p - 1;

    for (idx, (name, opp)) in opponents.into_iter().enumerate() {
        let mut policies: Vec<&dyn Policy> = vec![blueprint; p];
        let mut modes = vec![blueprint_mode; p];
        policies[0] = opp;
        modes[0] = ActionMode::FullLegal;

        let stats = simulate_selfplay(
            rules,
            &policies,
            &modes,
            rounds,
            num_threads,
            derive_seed(seed, rules.p, (idx + 1) as u32, 0xC205),
        );

        let deltas: Vec<f64> = stats
            .seat_losses
            .iter()
            .zip(&baseline.seat_losses)
            .map(|(&s, &b)| s - b)
            .collect();

        let (far_seats_mean_loss, far_seats_mean_delta) = if p > 3 {
            let count = (p - 3) as f64;
            let loss_sum: f64 = stats.seat_losses[2..upstream].iter().sum();
            let delta_sum: f64 = deltas[2..upstream].iter().sum();
            (loss_sum / count, delta_sum / count)
        } else {
            (0.0, 0.0)
        };

        scenarios.push(CrossPlayScenario {
            opponent_name: name.to_string(),
            opponent_seat: 0,
            rounds: stats.rounds,
            opponent_loss: stats.seat_losses[0],
            opponent_delta: deltas[0],
            seat1_next_loss: stats.seat_losses[1],
            seat1_next_delta: deltas[1],
            upstream_seat: upstream as u8,
            upstream_loss: stats.seat_losses[upstream],
            upstream_delta: deltas[upstream],
            far_seats_mean_loss,
            far_seats_mean_delta,
            seat_losses: stats.seat_losses,
            seat_loss_se: stats.seat_loss_se,
            seat_loss_delta_vs_baseline: deltas,
        });
    }

    CrossPlayReport {
        p: rules.p,
        call_model: rules.call_model,
        rounds_per_scenario: rounds,
        baseline_seat_losses: baseline.seat_losses,
        baseline_seat_loss_se: baseline.seat_loss_se,
        scenarios,
    }
}

/// Top-level JSON export combining self-play statistics and optional LBR certification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SummaryExport {
    pub p: u8,
    pub call_model: CallModel,
    pub selfplay: SelfPlayStats,
    pub lbr: Option<LbrReport>,
}

/// Comparison JSON export contrasting `OpenCw` vs `NextOnly` summaries for the same `P`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpenVsNextComparison {
    pub p: u8,
    pub open_cw: SummaryExport,
    pub next_only: SummaryExport,
    pub seat_loss_diff_open_minus_next: Vec<f64>,
    pub mean_bids_diff_open_minus_next: f64,
    pub wild_break_rate_diff_open_minus_next: f64,
    pub all_bids_false_rate_diff_open_minus_next: f64,
    pub called_bid_false_rate_diff_open_minus_next: f64,
    pub open_cw_oot_call_rate: f64,
    pub open_cw_call_rate_by_role: Vec<f64>,
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

/// Writes `SummaryExport` as pretty-printed JSON to `path`.
pub fn write_summary_json(path: &Path, summary: &SummaryExport) -> Result<()> {
    ensure_parent_dir(path)?;
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, summary)?;
    writeln!(writer)?;
    writer.flush()?;
    Ok(())
}

/// Writes the full opening strategy table for all canonical multiset hand classes
/// (`252` hands for standard 5d6) to `path` as CSV.
pub fn write_opening_csv(
    path: &Path,
    rules: &Rules,
    blueprint: &dyn Policy,
    action_mode: ActionMode,
) -> Result<()> {
    rules.validate();
    ensure_parent_dir(path)?;

    let hands = HandTable::new(rules.dice, rules.faces);
    let pub_state = PubState::new_round();
    let actions = legal_actions(rules, &pub_state, 0, action_mode);
    let n_act = actions.len();

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    write!(
        w,
        "hand_id,c2,c3,c4,c5,c6,c1,weight,prob,top1_bid,top1_prob,top2_bid,top2_prob,top3_bid,top3_prob,p_open_ones,mean_open_freq,entropy"
    )?;
    for &action in actions.iter() {
        if let Action::Bid(b) = action {
            write!(w, ",p_{}", rules.format_bid(b))?;
        }
    }
    writeln!(w)?;

    let mut probs = vec![0.0f64; n_act];
    let mut ranked: Vec<(BidId, f64)> = Vec::with_capacity(n_act);

    for hc in hands.classes() {
        blueprint.action_probs(rules, &pub_state, 0, hc.id, actions.as_slice(), &mut probs);

        // Normalize defensively in case of tiny floating drift.
        let sum: f64 = probs.iter().copied().filter(|&x| x > 0.0).sum();
        if sum > 0.0 && sum.is_finite() {
            let inv = 1.0 / sum;
            for p in &mut probs {
                *p = if *p > 0.0 { *p * inv } else { 0.0 };
            }
        }

        ranked.clear();
        let mut p_open_ones = 0.0;
        let mut mean_open_freq = 0.0;
        let mut entropy = 0.0;

        for (&action, &p) in actions.iter().zip(&probs) {
            if let Action::Bid(b) = action {
                ranked.push((b, p));
                if rules.is_ones_bid(b) {
                    p_open_ones += p;
                }
                mean_open_freq += p * (rules.bid_freq(b) as f64);
                if p > 0.0 {
                    entropy -= p * p.ln();
                }
            }
        }

        ranked.sort_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });

        let face_count = |face: u8| -> u8 {
            rules
                .face_rank_from_label(face)
                .map(|r| hc.counts[r.0 as usize])
                .unwrap_or(0)
        };

        let top_fmt = |idx: usize| -> (String, f64) {
            ranked
                .get(idx)
                .map(|&(b, p)| (rules.format_bid(b), p))
                .unwrap_or_else(|| (String::new(), 0.0))
        };
        let (t1_bid, t1_p) = top_fmt(0);
        let (t2_bid, t2_p) = top_fmt(1);
        let (t3_bid, t3_p) = top_fmt(2);

        write!(
            w,
            "{},{},{},{},{},{},{},{},{:.8},{},{:.6},{},{:.6},{},{:.6},{:.6},{:.6},{:.6}",
            hc.id.0,
            face_count(2),
            face_count(3),
            face_count(4),
            face_count(5),
            face_count(6),
            face_count(1),
            hc.weight,
            hc.prob,
            t1_bid,
            t1_p,
            t2_bid,
            t2_p,
            t3_bid,
            t3_p,
            p_open_ones,
            mean_open_freq,
            entropy.max(0.0),
        )?;

        for &p in &probs {
            write!(w, ",{:.6}", p)?;
        }
        writeln!(w)?;
    }

    w.flush()?;
    Ok(())
}

/// Writes empirical call-curve telemetry grouped by
/// `(freq, face, own_support, sup, wild_state, role, count, call_prob)` to `path`.
pub fn write_call_curve_csv(path: &Path, telemetry: &TelemetryTables) -> Result<()> {
    ensure_parent_dir(path)?;
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    writeln!(w, "freq,face,own_support,sup,wild_state,role,count,call_prob")?;
    for (freq, face, own_sup, sup, wild, role, entry) in telemetry.iter_call_curve() {
        let wild_str = match wild {
            WildState::Wild => "Wild",
            WildState::Pure => "Pure",
        };
        writeln!(
            w,
            "{freq},{face},{own_sup},{sup},{wild_str},{role},{},{:.6}",
            entry.count,
            entry.call_prob()
        )?;
    }
    w.flush()?;
    Ok(())
}

/// Writes empirical raise-behavior telemetry grouped by
/// `(freq, wild_state, own_support, role, count, same_face_rate, switch_face_rate,
///   jump0_rate, jump1_rate, jump2_rate, jump3plus_rate, ones_break_rate, ones_bid_rate)` to `path`.
pub fn write_raise_csv(path: &Path, telemetry: &TelemetryTables) -> Result<()> {
    ensure_parent_dir(path)?;
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    writeln!(
        w,
        "freq,wild_state,own_support,role,count,same_face_rate,switch_face_rate,jump0_rate,jump1_rate,jump2_rate,jump3plus_rate,ones_break_rate,ones_bid_rate"
    )?;
    for (freq, wild, own_sup, role, entry) in telemetry.iter_raises() {
        let wild_str = match wild {
            WildState::Wild => "Wild",
            WildState::Pure => "Pure",
        };
        let n = entry.count as f64;
        writeln!(
            w,
            "{freq},{wild_str},{own_sup},{role},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
            entry.count,
            (entry.same_face as f64) / n,
            (entry.switch_face as f64) / n,
            (entry.jump0 as f64) / n,
            (entry.jump1 as f64) / n,
            (entry.jump2 as f64) / n,
            (entry.jump3plus as f64) / n,
            (entry.ones_break as f64) / n,
            (entry.ones_bid as f64) / n,
        )?;
    }
    w.flush()?;
    Ok(())
}

/// Writes an `OpenCw` vs `NextOnly` comparison JSON file to `path`.
pub fn write_open_vs_next_json(
    path: &Path,
    open_summary: &SummaryExport,
    next_summary: &SummaryExport,
) -> Result<()> {
    assert_eq!(
        open_summary.p, next_summary.p,
        "OpenCw and NextOnly summaries must share the same P ({} != {})",
        open_summary.p, next_summary.p
    );
    assert_eq!(
        open_summary.call_model,
        CallModel::OpenCw,
        "open_summary must have CallModel::OpenCw, got {:?}",
        open_summary.call_model
    );
    assert_eq!(
        next_summary.call_model,
        CallModel::NextOnly,
        "next_summary must have CallModel::NextOnly, got {:?}",
        next_summary.call_model
    );
    ensure_parent_dir(path)?;

    let seat_loss_diff_open_minus_next: Vec<f64> = open_summary
        .selfplay
        .seat_losses
        .iter()
        .zip(&next_summary.selfplay.seat_losses)
        .map(|(&o, &n)| o - n)
        .collect();

    let cmp = OpenVsNextComparison {
        p: open_summary.p,
        open_cw: open_summary.clone(),
        next_only: next_summary.clone(),
        seat_loss_diff_open_minus_next,
        mean_bids_diff_open_minus_next: open_summary.selfplay.mean_bids_per_round
            - next_summary.selfplay.mean_bids_per_round,
        wild_break_rate_diff_open_minus_next: open_summary.selfplay.wild_break_rate
            - next_summary.selfplay.wild_break_rate,
        all_bids_false_rate_diff_open_minus_next: open_summary.selfplay.all_bids_false_rate
            - next_summary.selfplay.all_bids_false_rate,
        called_bid_false_rate_diff_open_minus_next: open_summary.selfplay.called_bid_false_rate
            - next_summary.selfplay.called_bid_false_rate,
        open_cw_oot_call_rate: open_summary.selfplay.oot_call_rate,
        open_cw_call_rate_by_role: open_summary.selfplay.call_rate_by_role.clone(),
    };

    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, &cmp)?;
    writeln!(writer)?;
    writer.flush()?;
    Ok(())
}

/// Writes `CrossPlayReport` as pretty-printed JSON to `path`.
pub fn write_crossplay_json(path: &Path, report: &CrossPlayReport) -> Result<()> {
    ensure_parent_dir(path)?;
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, report)?;
    writeln!(writer)?;
    writer.flush()?;
    Ok(())
}
