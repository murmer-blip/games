//! Fast Pareto-undominated candidate setting generator for 13-card Chinese Poker hands.
//!
//! Strategy:
//! 1. Identify all structurally strong/distinct 5-card Back hand candidates (Straight Flushes,
//!    Quads, Full Houses, Flushes, Straights, Trips, Two Pairs, One Pairs, High Cards).
//! 2. For each Back candidate, exhaustively check all `C(8, 3) = 56` `(Front, Middle)` splits
//!    of the remaining 8 cards, keeping only valid (`Back >= Middle >= Front`) settings.
//! 3. Filter the resulting valid settings down to the **Pareto-undominated** frontier over
//!    `(front_rank, mid_rank, back_rank)` (plus any distinct royalty-bearing settings when
//!    royalties are enabled).

use crate::card::{Card, HAND_SIZE};
use crate::eval::{eval_3card, eval_5card};
use crate::scoring::{detect_natural, ScoringConfig, Setting};

/// Precomputed list of all `C(8, 3) = 56` index triples for splitting 8 remaining cards into `(3, 5)`.
const SPLIT_8_3: [([usize; 3], [usize; 5]); 56] = build_splits_8_3();

const fn build_splits_8_3() -> [([usize; 3], [usize; 5]); 56] {
    let mut out = [([0usize; 3], [0usize; 5]); 56];
    let mut idx = 0;
    let mut a = 0;
    while a < 8 {
        let mut b = a + 1;
        while b < 8 {
            let mut c = b + 1;
            while c < 8 {
                let mut mid = [0usize; 5];
                let mut mi = 0;
                let mut k = 0;
                while k < 8 {
                    if k != a && k != b && k != c {
                        mid[mi] = k;
                        mi += 1;
                    }
                    k += 1;
                }
                out[idx] = ([a, b, c], mid);
                idx += 1;
                c += 1;
            }
            b += 1;
        }
        a += 1;
    }
    out
}

/// Generates a compact list of distinct 5-card Back hand index masks (13-bit masks with popcount 5).
fn generate_back_masks(hand: &[Card; HAND_SIZE]) -> Vec<u16> {
    let mut masks: Vec<u16> = Vec::with_capacity(48);
    let mut push_mask = |m: u16| {
        debug_assert_eq!(m.count_ones(), 5);
        if !masks.contains(&m) {
            masks.push(m);
        }
    };

    // Group card indices (0..13) by rank (0..13) and by suit (0..4).
    // Note: hand is typically sorted descending, so lower index = higher rank.
    let mut by_rank: [([usize; 4], usize); 13] = [([0; 4], 0); 13];
    let mut by_suit: [([usize; 13], usize); 4] = [([0; 13], 0); 4];
    let mut rank_mask = 0u16;

    for (idx, &c) in hand.iter().enumerate() {
        let r = c.rank() as usize;
        let s = c.suit() as usize;
        let rc = &mut by_rank[r];
        rc.0[rc.1] = idx;
        rc.1 += 1;
        let sc = &mut by_suit[s];
        sc.0[sc.1] = idx;
        sc.1 += 1;
        rank_mask |= 1u16 << r;
    }

    // Helper: pick `k` lowest-rank non-paired (or lowest-rank) kickers not in `used_mask`,
    // optionally preferring cards outside `avoid_suit` (to preserve a Middle Flush).
    let pick_low_kickers = |used_mask: u16, k: usize, avoid_suit: Option<u8>| -> u16 {
        let mut m = used_mask;
        let mut added = 0;
        // Pass 1: singletons outside avoid_suit from lowest rank upward.
        if let Some(av) = avoid_suit {
            for &(ref idxs, cnt) in by_rank.iter() {
                if cnt == 1 && hand[idxs[0]].suit() != av {
                    let bit = 1u16 << idxs[0];
                    if (m & bit) == 0 {
                        m |= bit;
                        added += 1;
                        if added == k {
                            return m;
                        }
                    }
                }
            }
        }
        // Pass 2: any singletons from lowest rank upward.
        for &(ref idxs, cnt) in by_rank.iter() {
            if cnt == 1 {
                let bit = 1u16 << idxs[0];
                if (m & bit) == 0 {
                    m |= bit;
                    added += 1;
                    if added == k {
                        return m;
                    }
                }
            }
        }
        // Pass 3: any remaining unused card from lowest rank upward.
        for &(ref idxs, cnt) in by_rank.iter() {
            for &i in idxs.iter().take(cnt) {
                let bit = 1u16 << i;
                if (m & bit) == 0 {
                    m |= bit;
                    added += 1;
                    if added == k {
                        return m;
                    }
                }
            }
        }
        m
    };

    let flush_suit = by_suit
        .iter()
        .enumerate()
        .find(|(_, &(_, c))| c >= 5)
        .map(|(s, _)| s as u8);

    // 1. Straight Flushes & Flushes (suits with >= 5 cards).
    for &(ref s_idxs, s_cnt) in &by_suit {
        if s_cnt < 5 {
            continue;
        }
        // Build rank->index lookup within this suit.
        let mut suit_rank_mask = 0u16;
        let mut suit_idx_by_rank = [255usize; 13];
        for &idx in s_idxs.iter().take(s_cnt) {
            let r = hand[idx].rank() as usize;
            suit_rank_mask |= 1u16 << r;
            suit_idx_by_rank[r] = idx;
        }
        // Straight flushes (highest down to wheel).
        for hi in (4..=12).rev() {
            let pat = 0b1_1111u16 << (hi - 4);
            if (suit_rank_mask & pat) == pat {
                let mut m = 0u16;
                for &idx in &suit_idx_by_rank[(hi - 4)..=hi] {
                    m |= 1u16 << idx;
                }
                push_mask(m);
            }
        }
        if (suit_rank_mask & 0x100F) == 0x100F {
            let m = (1u16 << suit_idx_by_rank[12])
                | (1u16 << suit_idx_by_rank[0])
                | (1u16 << suit_idx_by_rank[1])
                | (1u16 << suit_idx_by_rank[2])
                | (1u16 << suit_idx_by_rank[3]);
            push_mask(m);
        }

        // Top 5 cards of the suit (strongest flush).
        let mut sorted_s: Vec<usize> = s_idxs[..s_cnt].to_vec();
        sorted_s.sort_unstable_by(|&a, &b| hand[b].rank().cmp(&hand[a].rank()));
        let mut top5 = 0u16;
        for &i in &sorted_s[..5] {
            top5 |= 1u16 << i;
        }
        push_mask(top5);

        // If 6+ cards in suit, also try:
        // (a) bottom 5 cards of the suit (preserving high card/pair for Front/Middle)
        // (b) avoiding cards whose rank is paired in the hand!
        if s_cnt >= 6 {
            let mut bot5 = 0u16;
            for &i in &sorted_s[s_cnt - 5..] {
                bot5 |= 1u16 << i;
            }
            push_mask(bot5);

            // Flush preferring non-paired cards, keeping highest non-paired flush card.
            let mut non_paired: Vec<usize> = sorted_s
                .iter()
                .copied()
                .filter(|&i| by_rank[hand[i].rank() as usize].1 == 1)
                .collect();
            if non_paired.len() >= 5 {
                let mut np5 = 0u16;
                for &i in &non_paired[..5] {
                    np5 |= 1u16 << i;
                }
                push_mask(np5);
            } else {
                // Mix non-paired + lowest-rank paired cards
                let mut paired: Vec<usize> = sorted_s
                    .iter()
                    .copied()
                    .filter(|&i| by_rank[hand[i].rank() as usize].1 > 1)
                    .collect();
                paired.reverse();
                non_paired.extend(paired);
                let mut mix5 = 0u16;
                for &i in &non_paired[..5] {
                    mix5 |= 1u16 << i;
                }
                push_mask(mix5);
            }

            // Also try dropping just the top card (e.g., Ace) to save it for Front/Middle.
            let mut skip_top = 0u16;
            for &i in &sorted_s[1..6] {
                skip_top |= 1u16 << i;
            }
            push_mask(skip_top);
        }
    }

    // 2. Four of a Kind.
    for &(ref idxs, cnt) in &by_rank {
        if cnt == 4 {
            let quad_mask = (1u16 << idxs[0])
                | (1u16 << idxs[1])
                | (1u16 << idxs[2])
                | (1u16 << idxs[3]);
            push_mask(pick_low_kickers(quad_mask, 1, flush_suit));
        }
    }

    // 3. Full Houses (every trip rank x every other pair/trip rank, preferring non-flush-suit cards).
    let mut trips = Vec::new();
    let mut pairs = Vec::new();
    for (r, &(_, cnt)) in by_rank.iter().enumerate().rev() {
        if cnt >= 3 {
            trips.push(r);
        }
        if cnt >= 2 {
            pairs.push(r);
        }
    }
    let pick_rank_subset = |r: usize, take: usize| -> u16 {
        let (idxs, cnt) = by_rank[r];
        let mut m = 0u16;
        let mut taken = 0;
        if let Some(fs) = flush_suit {
            for &i in idxs.iter().take(cnt) {
                if hand[i].suit() != fs {
                    m |= 1u16 << i;
                    taken += 1;
                    if taken == take {
                        return m;
                    }
                }
            }
        }
        for &i in idxs.iter().take(cnt) {
            let bit = 1u16 << i;
            if (m & bit) == 0 {
                m |= bit;
                taken += 1;
                if taken == take {
                    return m;
                }
            }
        }
        m
    };
    for &tr in &trips {
        let t_mask = pick_rank_subset(tr, 3);
        for &pr in &pairs {
            if pr == tr {
                continue;
            }
            let p_mask = pick_rank_subset(pr, 2);
            push_mask(t_mask | p_mask);
        }
    }

    // 4. Straights (all 10 straight patterns; for each rank, pick a card preferring non-flush-suit).
    let pick_straight_card = |r: usize| -> usize {
        let (idxs, cnt) = by_rank[r];
        if cnt == 1 {
            return idxs[0];
        }
        if let Some(fs) = flush_suit {
            for &i in idxs.iter().take(cnt) {
                if hand[i].suit() != fs {
                    return i;
                }
            }
        }
        idxs[0]
    };

    for hi in (4..=12).rev() {
        let pat = 0b1_1111u16 << (hi - 4);
        if (rank_mask & pat) == pat {
            let mut m = 0u16;
            for r in (hi - 4)..=hi {
                m |= 1u16 << pick_straight_card(r);
            }
            push_mask(m);
        }
    }
    if (rank_mask & 0x100F) == 0x100F {
        let m = (1u16 << pick_straight_card(12))
            | (1u16 << pick_straight_card(0))
            | (1u16 << pick_straight_card(1))
            | (1u16 << pick_straight_card(2))
            | (1u16 << pick_straight_card(3));
        push_mask(m);
    }

    // 5. Three of a Kind (each trip rank + 2 low kickers).
    for &tr in &trips {
        let t_mask = pick_rank_subset(tr, 3);
        push_mask(pick_low_kickers(t_mask, 2, None));
    }

    // 6. Two Pair (top pair combinations + 1 low kicker).
    for i in 0..pairs.len() {
        let r1 = pairs[i];
        let p1 = (1u16 << by_rank[r1].0[0]) | (1u16 << by_rank[r1].0[1]);
        for &r2 in pairs.iter().skip(i + 1) {
            let p2 = (1u16 << by_rank[r2].0[0]) | (1u16 << by_rank[r2].0[1]);
            push_mask(pick_low_kickers(p1 | p2, 1, None));
        }
    }

    // 7. One Pair (each pair rank + 3 low kickers).
    for &pr in &pairs {
        let p_mask = (1u16 << by_rank[pr].0[0]) | (1u16 << by_rank[pr].0[1]);
        push_mask(pick_low_kickers(p_mask, 3, None));
    }

    // 8. High Card fallback (top 5 cards by rank, ensuring we ALWAYS have valid non-fouling settings).
    let mut all_idx: [usize; HAND_SIZE] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    all_idx.sort_unstable_by(|&a, &b| hand[b].rank().cmp(&hand[a].rank()));
    let top5_hc = (1u16 << all_idx[0])
        | (1u16 << all_idx[1])
        | (1u16 << all_idx[2])
        | (1u16 << all_idx[3])
        | (1u16 << all_idx[4]);
    push_mask(top5_hc);

    // Also include top card + 4 lowest cards (allows putting 2nd-highest card in Middle/Front if needed).
    let hi_plus_low4 = (1u16 << all_idx[0])
        | (1u16 << all_idx[9])
        | (1u16 << all_idx[10])
        | (1u16 << all_idx[11])
        | (1u16 << all_idx[12]);
    push_mask(hi_plus_low4);

    masks
}

/// Returns `true` if `a` weakly dominates `b` on all three lines (`>=` on F, M, B)
/// with the same natural-declaration status.
#[inline]
const fn weakly_dominates(a: &Setting, b: &Setting) -> bool {
    (a.natural as u8) == (b.natural as u8)
        && a.front_rank >= b.front_rank
        && a.mid_rank >= b.mid_rank
        && a.back_rank >= b.back_rank
}

/// Generates the Pareto-undominated valid settings for a 13-card hand.
///
/// Always returns at least 1 valid (non-fouling) setting for any 13-card hand.
/// When `cfg.naturals` is enabled and the hand qualifies for a Natural, returns both the
/// normal Pareto settings (`natural == NaturalHand::None`) and one explicit declare-natural
/// option (`natural == detected`), so players/solvers can choose whether to declare or play out.
pub fn generate_pareto_candidates(hand: &[Card; HAND_SIZE], cfg: ScoringConfig) -> Vec<Setting> {
    let natural = if cfg.naturals {
        detect_natural(hand)
    } else {
        crate::scoring::NaturalHand::None
    };

    let back_masks = generate_back_masks(hand);
    let mut raw: Vec<Setting> = Vec::with_capacity(64);
    let mut rem = [Card(0); 8];

    for &bmask in &back_masks {
        let mut back = [Card(0); 5];
        let mut bi = 0;
        let mut ri = 0;
        for (i, &c) in hand.iter().enumerate() {
            if (bmask & (1u16 << i)) != 0 {
                back[bi] = c;
                bi += 1;
            } else {
                rem[ri] = c;
                ri += 1;
            }
        }
        let back_rank = eval_5card(back);

        // Exhaustively check all C(8, 3) = 56 splits of the remaining 8 cards.
        for &(f_idx, m_idx) in &SPLIT_8_3 {
            let front = [rem[f_idx[0]], rem[f_idx[1]], rem[f_idx[2]]];
            let front_rank = eval_3card(front);
            if front_rank > back_rank {
                continue;
            }
            let middle = [
                rem[m_idx[0]],
                rem[m_idx[1]],
                rem[m_idx[2]],
                rem[m_idx[3]],
                rem[m_idx[4]],
            ];
            let mid_rank = eval_5card(middle);
            if back_rank < mid_rank || mid_rank < front_rank {
                continue;
            }
            raw.push(Setting::from_parts(
                front, middle, back, front_rank, mid_rank, back_rank,
            ));
        }
    }

    // Sort by (back_rank desc, mid_rank desc, front_rank desc) and deduplicate exact rank triples.
    raw.sort_unstable_by(|a, b| {
        b.back_rank
            .cmp(&a.back_rank)
            .then_with(|| b.mid_rank.cmp(&a.mid_rank))
            .then_with(|| b.front_rank.cmp(&a.front_rank))
    });
    raw.dedup_by(|a, b| {
        a.front_rank == b.front_rank && a.mid_rank == b.mid_rank && a.back_rank == b.back_rank
    });

    // Filter to Pareto-undominated settings!
    // Because `raw` is sorted descending by back_rank (then mid_rank, then front_rank),
    // a candidate can ONLY be dominated by an earlier candidate in `pareto`.
    let mut pareto: Vec<Setting> = Vec::with_capacity(24);
    'outer: for cand in raw {
        for existing in &pareto {
            if weakly_dominates(existing, &cand) {
                continue 'outer;
            }
        }
        pareto.push(cand);
    }

    // If naturals are enabled and this hand qualifies, append an explicit declare-natural action
    // alongside the regular play-out settings.
    if natural != crate::scoring::NaturalHand::None {
        let mut nat_setting = pareto[0];
        nat_setting.natural = natural;
        pareto.push(nat_setting);
    }

    debug_assert!(
        !pareto.is_empty(),
        "every 13-card hand must have at least one valid setting"
    );
    pareto
}
