use crate::bid::{BidId, FaceRank, HandId, WildState};
use crate::hand::HandTable;
use crate::rules::Rules;

/// Total number of matching dice across all `rules.p` players in `deal`.
///
/// `deal` must contain at least `rules.p` entries (passing either `&deal[..p]` or `&[HandId; 8]`
/// from `HandTable::deal_all` works cleanly).
#[inline]
pub fn total_match_count(
    rules: &Rules,
    hands: &HandTable,
    deal: &[HandId],
    rank: FaceRank,
    wild: WildState,
) -> u8 {
    let p = rules.p as usize;
    assert!(
        deal.len() >= p,
        "deal slice length ({}) is less than rules.p ({})",
        deal.len(),
        p
    );
    let mut total = 0u8;
    for &hand in &deal[..p] {
        total += hands.own_match_count(rules, hand, rank, wild);
    }
    total
}

/// Resolves a call on `standing` and returns the losing seat (`caller` or `guesser`).
///
/// The caller loses iff `actual_count >= freq`; otherwise the guesser loses.
#[inline]
pub fn resolve_call(
    rules: &Rules,
    hands: &HandTable,
    deal: &[HandId],
    standing: BidId,
    wild: WildState,
    guesser: u8,
    caller: u8,
) -> u8 {
    assert!(
        guesser < rules.p && caller < rules.p && guesser != caller,
        "invalid call seats: guesser={}, caller={}, p={}",
        guesser,
        caller,
        rules.p
    );
    assert!(
        (standing.0 as usize) < rules.num_bids(),
        "invalid standing bid {:?}",
        standing
    );
    let freq = rules.bid_freq(standing);
    let rank = rules.bid_rank(standing);
    let actual = total_match_count(rules, hands, deal, rank, wild);
    if actual >= freq {
        caller
    } else {
        guesser
    }
}

/// Independent brute-force dice counter operating directly on raw face labels (`1..=faces`).
///
/// Used as an oracle for property-testing `HandTable` and `total_match_count`.
pub fn brute_force_count_from_dice(
    dice_by_player: &[&[u8]],
    target_face: u8,
    wild: WildState,
) -> u8 {
    let mut count: u8 = 0;
    for player_dice in dice_by_player {
        for &die in *player_dice {
            if die == target_face || (wild == WildState::Wild && target_face != 1 && die == 1) {
                count += 1;
            }
        }
    }
    count
}
