use ld_core::{CallModel, HandId, PubState, Rules};

use crate::features::{A1Features, A2Features, AbstractionLevel};

/// Decoded metadata stored in bits `[56..64)` of a packed infoset key.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct KeyMeta {
    pub p: u8,
    pub call_model: CallModel,
    pub level: AbstractionLevel,
}

#[inline]
const fn call_model_bit(model: CallModel) -> u64 {
    match model {
        CallModel::OpenCw => 0,
        CallModel::NextOnly => 1,
    }
}

#[inline]
const fn call_model_from_bit(bit: u64) -> CallModel {
    if bit == 0 {
        CallModel::OpenCw
    } else {
        CallModel::NextOnly
    }
}

#[inline]
const fn pack_meta(p: u8, call_model: CallModel, level: AbstractionLevel) -> u64 {
    let p_bits = (p as u64) & 0xF;
    let cm_bit = call_model_bit(call_model) & 1;
    let lvl_bits = (level as u64) & 3;
    // Bit 63 is guaranteed to be 0 (p_bits in [0..4), cm_bit at 4, lvl_bits in [5..7)).
    (p_bits | (cm_bit << 4) | (lvl_bits << 5)) << 56
}

#[inline]
const fn pack_a1_payload(f: &A1Features) -> u64 {
    (f.hand as u64)
        | ((f.standing as u64) << 8)
        | (((f.role as u64) & 0x7) << 16)
        | (((f.wild as u64) & 0x1) << 19)
        | (((f.prev_rank as u64) & 0x7) << 20)
        | (((f.gap as u64) & 0x3) << 23)
        | (((f.sup as u64) & 0x3) << 25)
        | (((f.lap as u64) & 0x1) << 27)
}

/// Packs `A1Features` and game metadata into a bit-packed `u64` infoset key.
///
/// Bit layout:
/// - `[0..8)`   `hand`
/// - `[8..16)`  `standing` (`0xFF` opening)
/// - `[16..19)` `role`
/// - `[19]`     `wild`
/// - `[20..23)` `prev_rank`
/// - `[23..25)` `gap`
/// - `[25..27)` `sup`
/// - `[27]`     `lap`
/// - `[28..56)` `0`
/// - `[56..64)` `(p & 0xF) | ((call_model_bit & 1) << 4) | ((abs_level_bits & 3) << 5)` (bit 63 always 0)
#[inline]
pub fn pack_a1(rules: &Rules, features: &A1Features) -> u64 {
    debug_assert!(rules.p <= 15);
    debug_assert!(features.role < 8);
    debug_assert!(features.wild <= 1);
    debug_assert!(features.prev_rank < 8);
    debug_assert!(features.gap <= 3);
    debug_assert!(features.sup <= 3);
    debug_assert!(features.lap <= 1);

    pack_a1_payload(features) | pack_meta(rules.p, rules.call_model, AbstractionLevel::A1)
}

/// Unpacks the A1 feature fields from any A1 or A2 bit-packed infoset key.
#[inline]
pub const fn unpack_a1(key: u64) -> A1Features {
    A1Features {
        hand: (key & 0xFF) as u8,
        standing: ((key >> 8) & 0xFF) as u8,
        role: ((key >> 16) & 0x7) as u8,
        wild: ((key >> 19) & 0x1) as u8,
        prev_rank: ((key >> 20) & 0x7) as u8,
        gap: ((key >> 23) & 0x3) as u8,
        sup: ((key >> 25) & 0x3) as u8,
        lap: ((key >> 27) & 0x1) as u8,
    }
}

/// Packs `A2Features` and game metadata into a bit-packed `u64` infoset key.
///
/// Bit layout extends A1 with:
/// - `[28..34)` `faces_mask`
/// - `[34..37)` `prev2_rank`
/// - `[37..39)` `gap2`
/// - `[39..43)` `n_bids`
/// - `[43..46)` `own_last_rank`
/// - `[46..56)` `0`
/// - `[56..64)` metadata tag with `AbstractionLevel::A2` (bit 63 always 0)
#[inline]
pub fn pack_a2(rules: &Rules, features: &A2Features) -> u64 {
    debug_assert!(rules.p <= 15);
    debug_assert!(features.role < 8);
    debug_assert!(features.wild <= 1);
    debug_assert!(features.prev_rank < 8);
    debug_assert!(features.gap <= 3);
    debug_assert!(features.sup <= 3);
    debug_assert!(features.lap <= 1);
    debug_assert!(features.faces_mask < 64);
    debug_assert!(features.prev2_rank < 8);
    debug_assert!(features.gap2 <= 3);
    debug_assert!(features.n_bids < 16);
    debug_assert!(features.own_last_rank < 8);

    let a1 = features.to_a1();
    pack_a1_payload(&a1)
        | (((features.faces_mask as u64) & 0x3F) << 28)
        | (((features.prev2_rank as u64) & 0x7) << 34)
        | (((features.gap2 as u64) & 0x3) << 37)
        | (((features.n_bids as u64) & 0xF) << 39)
        | (((features.own_last_rank as u64) & 0x7) << 43)
        | pack_meta(rules.p, rules.call_model, AbstractionLevel::A2)
}

/// Unpacks `A2Features` from a bit-packed `u64` infoset key.
#[inline]
pub const fn unpack_a2(key: u64) -> A2Features {
    let a1 = unpack_a1(key);
    A2Features {
        hand: a1.hand,
        standing: a1.standing,
        role: a1.role,
        wild: a1.wild,
        prev_rank: a1.prev_rank,
        gap: a1.gap,
        sup: a1.sup,
        lap: a1.lap,
        faces_mask: ((key >> 28) & 0x3F) as u8,
        prev2_rank: ((key >> 34) & 0x7) as u8,
        gap2: ((key >> 37) & 0x3) as u8,
        n_bids: ((key >> 39) & 0xF) as u8,
        own_last_rank: ((key >> 43) & 0x7) as u8,
    }
}

/// Unpacks the metadata tag stored in bits `[56..64)` of a packed infoset key.
#[inline]
pub const fn unpack_meta(key: u64) -> KeyMeta {
    let meta = key >> 56;
    let p = (meta & 0xF) as u8;
    let call_model = call_model_from_bit((meta >> 4) & 0x1);
    let level = match AbstractionLevel::from_bits(((meta >> 5) & 0x3) as u8) {
        Some(l) => l,
        None => AbstractionLevel::A1,
    };
    KeyMeta {
        p,
        call_model,
        level,
    }
}

/// Projects an A2 infoset key down to its exact corresponding A1 infoset key.
///
/// Zeroes A2-only feature bits `[28..56)` and sets the abstraction level tag to `A1 (0)`,
/// preserving bits `[0..28)` (`A1Features`) and `[56..61)` (`p` and `call_model`).
#[inline]
pub const fn project_a2_to_a1(key: u64) -> u64 {
    // Keep [0..28) and [56..61); clear [28..56) and [61..64) (sets level = A1 = 0, bit 63 = 0).
    key & 0x1F00_0000_0FFF_FFFFu64
}

/// Extracts and bit-packs the infoset key at `level` directly from game state.
#[inline]
pub fn encode_key(
    rules: &Rules,
    pub_state: &PubState,
    seat: u8,
    hand: HandId,
    level: AbstractionLevel,
) -> u64 {
    match level {
        AbstractionLevel::A1 => pack_a1(rules, &A1Features::extract(rules, pub_state, seat, hand)),
        AbstractionLevel::A2 => pack_a2(rules, &A2Features::extract(rules, pub_state, seat, hand)),
    }
}
