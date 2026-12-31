//! Atomic binary checkpointing for `DenseTable` and `HashTable`.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use anyhow::{bail, Context, Result};

use crate::arena::{
    unpack_offset_and_actions, Arena, FLOAT_WIDTH_BYTES, OFFSET_MASK, SCALING_BIT,
};
use crate::hashtable::{HashTable, EMPTY_KEY};
use crate::table::DenseTable;

/// Magic header identifying `ld-store` checkpoint format version 1.
pub const CHECKPOINT_MAGIC: &[u8; 8] = b"LDCP0001";

/// Discriminant for the table structure encoded in a checkpoint file.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreKind {
    Dense = 1,
    Hash = 2,
}

impl StoreKind {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::Dense),
            2 => Ok(Self::Hash),
            other => bail!("unknown checkpoint store_kind byte: {other}"),
        }
    }
}

/// Metadata persisted at the start of every checkpoint file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointHeader {
    pub config_hash: u64,
    pub iterations: u64,
    pub epoch: u32,
    pub store_kind: StoreKind,
}

fn tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

fn write_u8<W: Write>(w: &mut W, v: u8) -> Result<()> {
    w.write_all(&[v])?;
    Ok(())
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_u64<W: Write>(w: &mut W, v: u64) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn write_header<W: Write>(w: &mut W, header: CheckpointHeader) -> Result<()> {
    w.write_all(CHECKPOINT_MAGIC)?;
    write_u8(w, FLOAT_WIDTH_BYTES)?;
    write_u8(w, header.store_kind as u8)?;
    w.write_all(&[0u8; 2])?; // reserved padding
    write_u32(w, header.epoch)?;
    write_u64(w, header.config_hash)?;
    write_u64(w, header.iterations)?;
    Ok(())
}

fn read_and_validate_header<R: Read>(
    r: &mut R,
    expected_kind: StoreKind,
    expected_config_hash: u64,
) -> Result<CheckpointHeader> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .context("failed to read checkpoint magic")?;
    if &magic != CHECKPOINT_MAGIC {
        bail!(
            "invalid checkpoint magic: expected {:?}, found {:?}",
            CHECKPOINT_MAGIC,
            magic
        );
    }

    let float_width = read_u8(r).context("failed to read checkpoint float width")?;
    if float_width != FLOAT_WIDTH_BYTES {
        bail!(
            "checkpoint float width mismatch: file has {float_width} bytes, binary expects {FLOAT_WIDTH_BYTES} bytes"
        );
    }

    let store_kind = StoreKind::from_u8(read_u8(r).context("failed to read store kind")?)?;
    if store_kind != expected_kind {
        bail!(
            "checkpoint store kind mismatch: expected {expected_kind:?}, found {store_kind:?}"
        );
    }

    let mut reserved = [0u8; 2];
    r.read_exact(&mut reserved)
        .context("failed to read reserved bytes")?;

    let epoch = read_u32(r).context("failed to read epoch")?;
    let config_hash = read_u64(r).context("failed to read config_hash")?;
    let iterations = read_u64(r).context("failed to read iterations")?;

    if config_hash != expected_config_hash {
        bail!(
            "checkpoint config_hash mismatch: expected {expected_config_hash:#018x}, found {config_hash:#018x}"
        );
    }

    Ok(CheckpointHeader {
        config_hash,
        iterations,
        epoch,
        store_kind,
    })
}

fn write_arena<W: Write>(w: &mut W, arena: &Arena) -> Result<usize> {
    let max_rows = arena.max_rows() as u64;
    let allocated_rows = arena.allocated_rows().min(arena.max_rows());
    let capacity_floats = arena.floats_capacity() as u64;
    let floats_used = arena.floats_used().min(arena.floats_capacity());

    write_u64(w, max_rows)?;
    write_u64(w, allocated_rows as u64)?;
    write_u64(w, capacity_floats)?;
    write_u64(w, floats_used as u64)?;

    for (i, header) in arena.headers[..allocated_rows].iter().enumerate() {
        let packed = header.offset_and_actions.load(Ordering::Relaxed);
        let epoch_stamp = header.epoch_stamp.load(Ordering::Acquire);
        let visits = header.visits.load(Ordering::Relaxed);

        let (offset, num_actions) = unpack_offset_and_actions(packed);
        if num_actions == 0 {
            bail!(
                "cannot save non-quiescent arena: row {i} has uninitialized num_actions (0)"
            );
        }
        let end = offset
            .checked_add(num_actions.saturating_mul(2))
            .context("row float range overflow during save")?;
        if end > floats_used {
            bail!(
                "cannot save non-quiescent arena: row {i} range {offset}..{end} exceeds floats_used ({floats_used})"
            );
        }
        if (epoch_stamp & SCALING_BIT) != 0 {
            bail!(
                "cannot save non-quiescent arena: row {i} has SCALING_BIT set in epoch_stamp ({epoch_stamp:#010x})"
            );
        }

        write_u64(w, packed)?;
        write_u32(w, epoch_stamp)?;
        write_u32(w, visits)?;
    }

    for cell in &arena.data[..floats_used] {
        cell.write_le_bytes(w)?;
    }

    Ok(allocated_rows)
}

fn read_arena<R: Read>(r: &mut R) -> Result<Arena> {
    let max_rows = usize::try_from(read_u64(r)?).context("max_rows overflow")?;
    let allocated_rows = usize::try_from(read_u64(r)?).context("allocated_rows overflow")?;
    let capacity_floats = usize::try_from(read_u64(r)?).context("capacity_floats overflow")?;
    let floats_used = usize::try_from(read_u64(r)?).context("floats_used overflow")?;

    if max_rows >= u32::MAX as usize {
        bail!("corrupt checkpoint: max_rows ({max_rows}) >= u32::MAX");
    }
    if (capacity_floats as u64) > OFFSET_MASK {
        bail!(
            "corrupt checkpoint: capacity_floats ({capacity_floats}) exceeds 48-bit offset limit ({OFFSET_MASK})"
        );
    }
    if allocated_rows > max_rows {
        bail!("corrupt checkpoint: allocated_rows ({allocated_rows}) > max_rows ({max_rows})");
    }
    if floats_used > capacity_floats {
        bail!(
            "corrupt checkpoint: floats_used ({floats_used}) > capacity_floats ({capacity_floats})"
        );
    }

    let arena = Arena::new(max_rows, capacity_floats);
    arena
        .next_row
        .store(u32::try_from(allocated_rows)?, Ordering::Relaxed);
    arena
        .next_float
        .store(floats_used as u64, Ordering::Relaxed);

    for i in 0..allocated_rows {
        let packed = read_u64(r)?;
        let epoch_stamp = read_u32(r)?;
        let visits = read_u32(r)?;

        if (epoch_stamp & SCALING_BIT) != 0 {
            bail!(
                "corrupt checkpoint: row {i} has SCALING_BIT set in epoch_stamp ({epoch_stamp:#010x})"
            );
        }

        let (offset, num_actions) = unpack_offset_and_actions(packed);
        if num_actions == 0 {
            bail!("corrupt checkpoint: row {i} has num_actions == 0");
        }
        let end = offset
            .checked_add(num_actions.saturating_mul(2))
            .context("row float range overflow")?;
        if end > floats_used {
            bail!(
                "corrupt checkpoint: row {i} range {offset}..{end} exceeds floats_used ({floats_used})"
            );
        }

        arena.headers[i]
            .offset_and_actions
            .store(packed, Ordering::Relaxed);
        arena.headers[i]
            .epoch_stamp
            .store(epoch_stamp, Ordering::Relaxed);
        arena.headers[i].visits.store(visits, Ordering::Relaxed);
    }

    for cell in &arena.data[..floats_used] {
        cell.read_le_bytes(r)?;
    }

    Ok(arena)
}

fn write_atomic<F>(path: &Path, write_fn: F) -> Result<()>
where
    F: FnOnce(&mut BufWriter<File>) -> Result<()>,
{
    let tmp_path = tmp_path_for(path);
    let file = File::create(&tmp_path)
        .with_context(|| format!("failed to create temporary checkpoint {}", tmp_path.display()))?;
    let mut writer = BufWriter::new(file);

    if let Err(err) = write_fn(&mut writer) {
        drop(writer);
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = writer.flush() {
        drop(writer);
        let _ = fs::remove_file(&tmp_path);
        return Err(err).context("failed to flush temporary checkpoint");
    }

    let file = match writer.into_inner() {
        Ok(f) => f,
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(e.into_error()).context("failed to unwrap checkpoint writer");
        }
    };

    if let Err(err) = file.sync_all() {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(err).context("failed to sync temporary checkpoint");
    }
    drop(file);

    fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "failed to atomically rename {} to {}",
            tmp_path.display(),
            path.display()
        )
    })?;

    Ok(())
}

/// Atomically saves a `DenseTable` checkpoint to `path` via `<path>.tmp` + `sync_all` + `rename`.
///
/// The table must be quiescent (no concurrent writers, allocators, or epoch scaling)
/// for the duration of this call; returns an error if any inconsistent state is detected.
pub fn save_dense(
    path: impl AsRef<Path>,
    table: &DenseTable,
    header: CheckpointHeader,
) -> Result<()> {
    if header.store_kind != StoreKind::Dense {
        bail!(
            "save_dense requires StoreKind::Dense, got {:?}",
            header.store_kind
        );
    }
    let path = path.as_ref();
    write_atomic(path, |w| {
        write_header(w, header)?;
        let allocated_rows = write_arena(w, &table.arena)?;
        write_u64(w, table.slots.len() as u64)?;
        for (idx, slot) in table.slots.iter().enumerate() {
            let val = slot.load(Ordering::Acquire);
            if val != 0 && ((val - 1) as usize) >= allocated_rows {
                bail!(
                    "cannot save non-quiescent DenseTable: slot {idx} references row {} >= allocated_rows ({allocated_rows})",
                    val - 1
                );
            }
            write_u32(w, val)?;
        }
        Ok(())
    })
}

/// Loads and validates a `DenseTable` checkpoint from `path`.
pub fn load_dense(
    path: impl AsRef<Path>,
    expected_config_hash: u64,
) -> Result<(DenseTable, CheckpointHeader)> {
    let path = path.as_ref();
    let file =
        File::open(path).with_context(|| format!("failed to open checkpoint {}", path.display()))?;
    let mut reader = BufReader::new(file);

    let header = read_and_validate_header(&mut reader, StoreKind::Dense, expected_config_hash)?;
    let arena = read_arena(&mut reader)?;
    let allocated_rows = arena.allocated_rows();

    let num_slots = usize::try_from(read_u64(&mut reader)?).context("num_slots overflow")?;
    let mut slots = Vec::with_capacity(num_slots);
    for idx in 0..num_slots {
        let val = read_u32(&mut reader)?;
        if val != 0 && ((val - 1) as usize) >= allocated_rows {
            bail!(
                "corrupt checkpoint: dense slot {idx} references row {} >= allocated_rows ({allocated_rows})",
                val - 1
            );
        }
        slots.push(std::sync::atomic::AtomicU32::new(val));
    }

    let table = DenseTable {
        slots: slots.into_boxed_slice(),
        arena,
    };
    Ok((table, header))
}

/// Atomically saves a `HashTable` checkpoint to `path` via `<path>.tmp` + `sync_all` + `rename`.
///
/// The table must be quiescent (no concurrent writers, allocators, or epoch scaling)
/// for the duration of this call; returns an error if any claimed bucket is unpublished
/// or references a row `>= allocated_rows`.
pub fn save_hash(
    path: impl AsRef<Path>,
    table: &HashTable,
    header: CheckpointHeader,
) -> Result<()> {
    if header.store_kind != StoreKind::Hash {
        bail!(
            "save_hash requires StoreKind::Hash, got {:?}",
            header.store_kind
        );
    }
    let path = path.as_ref();
    write_atomic(path, |w| {
        write_header(w, header)?;
        let allocated_rows = write_arena(w, &table.arena)?;

        let num_buckets = table.keys.len();
        write_u64(w, num_buckets as u64)?;

        let mut entries: Vec<(u64, u64, u32)> = Vec::new();
        for idx in 0..num_buckets {
            let key = table.keys[idx].load(Ordering::Acquire);
            if key == EMPTY_KEY {
                continue;
            }
            let row = table.rows[idx].load(Ordering::Acquire);
            if row == 0 {
                bail!(
                    "cannot save non-quiescent HashTable: bucket {idx} has claimed key {key:#018x} with unpublished row (0)"
                );
            }
            if ((row - 1) as usize) >= allocated_rows {
                bail!(
                    "cannot save non-quiescent HashTable: bucket {idx} references row {} >= allocated_rows ({allocated_rows})",
                    row - 1
                );
            }
            entries.push((idx as u64, key, row));
        }

        write_u64(w, entries.len() as u64)?;
        for (bucket_idx, key, row_plus_one) in entries {
            write_u64(w, bucket_idx)?;
            write_u64(w, key)?;
            write_u32(w, row_plus_one)?;
        }
        Ok(())
    })
}

/// Loads and validates a `HashTable` checkpoint from `path`.
pub fn load_hash(
    path: impl AsRef<Path>,
    expected_config_hash: u64,
) -> Result<(HashTable, CheckpointHeader)> {
    let path = path.as_ref();
    let file =
        File::open(path).with_context(|| format!("failed to open checkpoint {}", path.display()))?;
    let mut reader = BufReader::new(file);

    let header = read_and_validate_header(&mut reader, StoreKind::Hash, expected_config_hash)?;
    let arena = read_arena(&mut reader)?;
    let allocated_rows = arena.allocated_rows();

    let num_buckets = usize::try_from(read_u64(&mut reader)?).context("num_buckets overflow")?;
    if !num_buckets.is_power_of_two() || num_buckets < 2 {
        bail!("corrupt checkpoint: num_buckets ({num_buckets}) must be a power of two >= 2");
    }

    let num_entries = usize::try_from(read_u64(&mut reader)?).context("num_entries overflow")?;
    if num_entries > num_buckets {
        bail!("corrupt checkpoint: num_entries ({num_entries}) > num_buckets ({num_buckets})");
    }

    let mut keys = Vec::with_capacity(num_buckets);
    keys.resize_with(num_buckets, || std::sync::atomic::AtomicU64::new(EMPTY_KEY));
    let mut rows = Vec::with_capacity(num_buckets);
    rows.resize_with(num_buckets, || std::sync::atomic::AtomicU32::new(0));

    for _ in 0..num_entries {
        let bucket_idx = usize::try_from(read_u64(&mut reader)?).context("bucket_idx overflow")?;
        let key = read_u64(&mut reader)?;
        let row_plus_one = read_u32(&mut reader)?;

        if bucket_idx >= num_buckets {
            bail!(
                "corrupt checkpoint: bucket_idx ({bucket_idx}) >= num_buckets ({num_buckets})"
            );
        }
        if key == EMPTY_KEY {
            bail!("corrupt checkpoint: entry has EMPTY_KEY");
        }
        if row_plus_one == 0 || ((row_plus_one - 1) as usize) >= allocated_rows {
            bail!(
                "corrupt checkpoint: hash bucket {bucket_idx} references invalid row_plus_one {row_plus_one} (allocated_rows={allocated_rows})"
            );
        }
        if keys[bucket_idx].load(Ordering::Relaxed) != EMPTY_KEY {
            bail!("corrupt checkpoint: duplicate hash bucket_idx {bucket_idx}");
        }

        keys[bucket_idx].store(key, Ordering::Relaxed);
        rows[bucket_idx].store(row_plus_one, Ordering::Relaxed);
    }

    let table = HashTable {
        keys: keys.into_boxed_slice(),
        rows: rows.into_boxed_slice(),
        mask: num_buckets - 1,
        arena,
    };
    Ok((table, header))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    use super::*;
    use crate::arena::InfoSetStore;

    fn unique_temp_path(label: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let pid = std::process::id();
        std::env::temp_dir().join(format!("ld_store_test_{label}_{pid}_{id}.bin"))
    }

    #[test]
    fn dense_checkpoint_bit_exact_roundtrip_and_config_hash_check() {
        let table = DenseTable::new(64, 32, 512);
        let keys_and_actions = [(0usize, 3usize), (5, 4), (17, 2), (63, 6)];

        for &(slot, actions) in &keys_and_actions {
            let deltas: Vec<f64> = (0..actions).map(|a| (a as f64) * 1.25 - 1.5).collect();
            let probs: Vec<f64> = (0..actions)
                .map(|a| ((a + 1) as f64) / ((actions * (actions + 1) / 2) as f64))
                .collect();
            table.add_regrets(slot as u64, actions, 3, &deltas);
            table.add_regrets(slot as u64, actions, 7, &deltas);
            table.add_strategy_sum(slot as u64, actions, 7, 2.5, &probs);
        }

        let path = unique_temp_path("dense");
        let cfg_hash = 0xfeed_face_dead_beef;
        let hdr = CheckpointHeader {
            config_hash: cfg_hash,
            iterations: 123_456,
            epoch: 7,
            store_kind: StoreKind::Dense,
        };

        save_dense(&path, &table, hdr).expect("save_dense failed");
        assert!(!tmp_path_for(&path).exists(), ".tmp file must be renamed away");

        // Wrong config hash must fail.
        let err = load_dense(&path, cfg_hash ^ 1);
        assert!(err.is_err(), "expected config_hash mismatch error");

        // Wrong store kind must fail.
        let err_kind = load_hash(&path, cfg_hash);
        assert!(err_kind.is_err(), "expected store_kind mismatch error");

        // Valid load must match bit-for-bit.
        let (loaded, loaded_hdr) = load_dense(&path, cfg_hash).expect("load_dense failed");
        assert_eq!(loaded_hdr, hdr);
        assert_eq!(loaded.num_slots(), table.num_slots());
        assert_eq!(loaded.stats(), table.stats());

        for &(slot, actions) in &keys_and_actions {
            let r_orig = table.get(slot).expect("orig slot");
            let r_load = loaded.get(slot).expect("loaded slot");
            assert_eq!(r_orig, r_load);
            assert_eq!(table.arena().row_epoch(r_orig), loaded.arena().row_epoch(r_load));
            assert_eq!(table.arena().row_visits(r_orig), loaded.arena().row_visits(r_load));
            assert_eq!(
                table.arena().row_raw_bits(r_orig),
                loaded.arena().row_raw_bits(r_load)
            );

            let mut avg_orig = vec![0.0; actions];
            let mut avg_load = vec![0.0; actions];
            assert!(table.average_strategy(slot as u64, actions, &mut avg_orig));
            assert!(loaded.average_strategy(slot as u64, actions, &mut avg_load));
            for a in 0..actions {
                assert_eq!(avg_orig[a].to_bits(), avg_load[a].to_bits());
            }
        }

        // Verify resumed allocation works after reload.
        loaded.add_regrets(20, 3, 8, &[1.0, 2.0, 3.0]);
        assert!(loaded.contains(20));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn hash_checkpoint_bit_exact_roundtrip_and_config_hash_check() {
        let table = HashTable::new(128, 64, 1024);
        let keys_and_actions = [
            (0u64, 2usize),
            (42, 5),
            (0x0123_4567_89ab_cdef, 3),
            (u64::MAX - 1, 4),
        ];

        for &(key, actions) in &keys_and_actions {
            let deltas: Vec<f64> = (0..actions).map(|a| (a as f64) * 0.75 - 0.5).collect();
            let probs: Vec<f64> = (0..actions)
                .map(|a| ((a + 1) as f64) / ((actions * (actions + 1) / 2) as f64))
                .collect();
            table.add_regrets(key, actions, 2, &deltas);
            table.add_regrets(key, actions, 5, &deltas);
            table.add_strategy_sum(key, actions, 5, 3.0, &probs);
        }

        let path = unique_temp_path("hash");
        let cfg_hash = 0xcafe_babe_1234_5678;
        let hdr = CheckpointHeader {
            config_hash: cfg_hash,
            iterations: 987_654,
            epoch: 5,
            store_kind: StoreKind::Hash,
        };

        save_hash(&path, &table, hdr).expect("save_hash failed");
        assert!(!tmp_path_for(&path).exists(), ".tmp file must be renamed away");

        // Wrong config hash must fail.
        assert!(load_hash(&path, cfg_hash + 1).is_err());

        // Wrong store kind must fail.
        assert!(load_dense(&path, cfg_hash).is_err());

        let (loaded, loaded_hdr) = load_hash(&path, cfg_hash).expect("load_hash failed");
        assert_eq!(loaded_hdr, hdr);
        assert_eq!(loaded.num_buckets(), table.num_buckets());
        assert_eq!(loaded.stats(), table.stats());

        for &(key, actions) in &keys_and_actions {
            let r_orig = table.get(key).expect("orig key");
            let r_load = loaded.get(key).expect("loaded key");
            assert_eq!(r_orig, r_load);
            assert_eq!(table.arena().row_epoch(r_orig), loaded.arena().row_epoch(r_load));
            assert_eq!(table.arena().row_visits(r_orig), loaded.arena().row_visits(r_load));
            assert_eq!(
                table.arena().row_raw_bits(r_orig),
                loaded.arena().row_raw_bits(r_load)
            );

            let mut avg_orig = vec![0.0; actions];
            let mut avg_load = vec![0.0; actions];
            assert!(table.average_strategy(key, actions, &mut avg_orig));
            assert!(loaded.average_strategy(key, actions, &mut avg_load));
            for a in 0..actions {
                assert_eq!(avg_orig[a].to_bits(), avg_load[a].to_bits());
            }
        }

        // Verify resumed insertion works after reload.
        loaded.add_regrets(999_999, 3, 6, &[1.0, 2.0, 3.0]);
        assert!(loaded.contains(999_999));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn checkpoint_rejects_bad_magic_and_float_width() {
        let path = unique_temp_path("bad_magic");
        fs::write(&path, b"BADMAGICxxxxxxxxxxxxxxxxxxxxxxxx").unwrap();
        assert!(load_dense(&path, 0).is_err());

        // Valid magic, wrong float width (16 bytes).
        let mut bad_width = Vec::new();
        bad_width.extend_from_slice(CHECKPOINT_MAGIC);
        bad_width.push(16); // invalid float width
        bad_width.push(StoreKind::Dense as u8);
        bad_width.extend_from_slice(&[0u8; 22]);
        fs::write(&path, &bad_width).unwrap();
        assert!(load_dense(&path, 0).is_err());

        let _ = fs::remove_file(&path);
    }

    fn build_raw_header(store_kind: StoreKind, cfg_hash: u64) -> Vec<u8> {
        let mut buf = Vec::new();
        write_header(
            &mut buf,
            CheckpointHeader {
                config_hash: cfg_hash,
                iterations: 10,
                epoch: 2,
                store_kind,
            },
        )
        .unwrap();
        buf
    }

    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn checkpoint_rejects_truncated_files() {
        let cfg_hash = 0x1122_3344_5566_7788;

        // Dense checkpoint truncated at every key boundary.
        let dense = DenseTable::new(8, 8, 64);
        dense.add_regrets(2, 3, 1, &[1.0, 2.0, 3.0]);
        let dense_path = unique_temp_path("trunc_dense");
        save_dense(
            &dense_path,
            &dense,
            CheckpointHeader {
                config_hash: cfg_hash,
                iterations: 1,
                epoch: 1,
                store_kind: StoreKind::Dense,
            },
        )
        .unwrap();
        let dense_bytes = fs::read(&dense_path).unwrap();
        let trunc_path = unique_temp_path("trunc_dense_cut");
        for cut in [
            0,
            4,
            16,
            31,
            32,
            48,
            63,
            64,
            79,
            dense_bytes.len() - 1,
        ] {
            if cut < dense_bytes.len() {
                fs::write(&trunc_path, &dense_bytes[..cut]).unwrap();
                assert!(
                    load_dense(&trunc_path, cfg_hash).is_err(),
                    "expected error for dense checkpoint truncated at {cut}/{}",
                    dense_bytes.len()
                );
            }
        }
        let _ = fs::remove_file(&dense_path);
        let _ = fs::remove_file(&trunc_path);

        // Hash checkpoint truncated at every key boundary.
        let hash = HashTable::new(16, 8, 64);
        hash.add_regrets(99, 3, 1, &[1.0, 2.0, 3.0]);
        let hash_path = unique_temp_path("trunc_hash");
        save_hash(
            &hash_path,
            &hash,
            CheckpointHeader {
                config_hash: cfg_hash,
                iterations: 1,
                epoch: 1,
                store_kind: StoreKind::Hash,
            },
        )
        .unwrap();
        let hash_bytes = fs::read(&hash_path).unwrap();
        let trunc_hash_path = unique_temp_path("trunc_hash_cut");
        for cut in [
            0,
            7,
            32,
            64,
            hash_bytes.len() - 10,
            hash_bytes.len() - 1,
        ] {
            if cut < hash_bytes.len() {
                fs::write(&trunc_hash_path, &hash_bytes[..cut]).unwrap();
                assert!(
                    load_hash(&trunc_hash_path, cfg_hash).is_err(),
                    "expected error for hash checkpoint truncated at {cut}/{}",
                    hash_bytes.len()
                );
            }
        }
        let _ = fs::remove_file(&hash_path);
        let _ = fs::remove_file(&trunc_hash_path);
    }

    #[test]
    fn checkpoint_rejects_corrupt_arena_dimensions_and_row_headers() {
        use crate::arena::pack_offset_and_actions;

        let cfg_hash = 0xabcd;
        let path = unique_temp_path("corrupt_arena");

        // 1. max_rows >= u32::MAX (must return Err, never panic).
        let mut buf = build_raw_header(StoreKind::Dense, cfg_hash);
        push_u64(&mut buf, u32::MAX as u64); // max_rows
        push_u64(&mut buf, 0); // allocated_rows
        push_u64(&mut buf, 16); // capacity_floats
        push_u64(&mut buf, 0); // floats_used
        fs::write(&path, &buf).unwrap();
        assert!(load_dense(&path, cfg_hash).is_err());

        // 2. capacity_floats > OFFSET_MASK (must return Err, never panic).
        let mut buf = build_raw_header(StoreKind::Dense, cfg_hash);
        push_u64(&mut buf, 4); // max_rows
        push_u64(&mut buf, 0); // allocated_rows
        push_u64(&mut buf, OFFSET_MASK + 1); // capacity_floats
        push_u64(&mut buf, 0); // floats_used
        fs::write(&path, &buf).unwrap();
        assert!(load_dense(&path, cfg_hash).is_err());

        // 3. num_actions == 0 in a row header.
        let mut buf = build_raw_header(StoreKind::Dense, cfg_hash);
        push_u64(&mut buf, 4); // max_rows
        push_u64(&mut buf, 1); // allocated_rows
        push_u64(&mut buf, 16); // capacity_floats
        push_u64(&mut buf, 4); // floats_used
        push_u64(&mut buf, pack_offset_and_actions(0, 0)); // num_actions == 0
        push_u32(&mut buf, 1); // epoch_stamp
        push_u32(&mut buf, 0); // visits
        buf.extend(std::iter::repeat_n(0u8, 4 * (FLOAT_WIDTH_BYTES as usize)));
        push_u64(&mut buf, 1); // num_slots
        push_u32(&mut buf, 1); // slot 0 -> row 0
        fs::write(&path, &buf).unwrap();
        assert!(load_dense(&path, cfg_hash).is_err());

        // 4. Out-of-bounds row float range (offset + 2 * num_actions > floats_used).
        let mut buf = build_raw_header(StoreKind::Dense, cfg_hash);
        push_u64(&mut buf, 4); // max_rows
        push_u64(&mut buf, 1); // allocated_rows
        push_u64(&mut buf, 16); // capacity_floats
        push_u64(&mut buf, 4); // floats_used
        push_u64(&mut buf, pack_offset_and_actions(2, 2)); // needs 2..6 > 4
        push_u32(&mut buf, 1); // epoch_stamp
        push_u32(&mut buf, 0); // visits
        buf.extend(std::iter::repeat_n(0u8, 4 * (FLOAT_WIDTH_BYTES as usize)));
        push_u64(&mut buf, 1);
        push_u32(&mut buf, 1);
        fs::write(&path, &buf).unwrap();
        assert!(load_dense(&path, cfg_hash).is_err());

        // 5. Stray SCALING_BIT in epoch_stamp.
        let mut buf = build_raw_header(StoreKind::Dense, cfg_hash);
        push_u64(&mut buf, 4);
        push_u64(&mut buf, 1);
        push_u64(&mut buf, 16);
        push_u64(&mut buf, 4);
        push_u64(&mut buf, pack_offset_and_actions(0, 2));
        push_u32(&mut buf, 2 | SCALING_BIT);
        push_u32(&mut buf, 0);
        buf.extend(std::iter::repeat_n(0u8, 4 * (FLOAT_WIDTH_BYTES as usize)));
        push_u64(&mut buf, 1);
        push_u32(&mut buf, 1);
        fs::write(&path, &buf).unwrap();
        assert!(load_dense(&path, cfg_hash).is_err());

        // 6. Out-of-bounds dense slot row ID (>= allocated_rows).
        let mut buf = build_raw_header(StoreKind::Dense, cfg_hash);
        push_u64(&mut buf, 4);
        push_u64(&mut buf, 1);
        push_u64(&mut buf, 16);
        push_u64(&mut buf, 4);
        push_u64(&mut buf, pack_offset_and_actions(0, 2));
        push_u32(&mut buf, 1);
        push_u32(&mut buf, 0);
        buf.extend(std::iter::repeat_n(0u8, 4 * (FLOAT_WIDTH_BYTES as usize)));
        push_u64(&mut buf, 2); // num_slots
        push_u32(&mut buf, 1); // valid row 0
        push_u32(&mut buf, 2); // invalid row 1 >= allocated_rows(1)
        fs::write(&path, &buf).unwrap();
        assert!(load_dense(&path, cfg_hash).is_err());

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn checkpoint_rejects_duplicate_and_oob_hash_entries() {
        use crate::arena::pack_offset_and_actions;

        let cfg_hash = 0x5566;
        let path = unique_temp_path("corrupt_hash");

        let make_hash_prefix = || {
            let mut buf = build_raw_header(StoreKind::Hash, cfg_hash);
            push_u64(&mut buf, 4); // max_rows
            push_u64(&mut buf, 2); // allocated_rows
            push_u64(&mut buf, 16); // capacity_floats
            push_u64(&mut buf, 8); // floats_used
            // row 0
            push_u64(&mut buf, pack_offset_and_actions(0, 2));
            push_u32(&mut buf, 1);
            push_u32(&mut buf, 0);
            // row 1
            push_u64(&mut buf, pack_offset_and_actions(4, 2));
            push_u32(&mut buf, 1);
            push_u32(&mut buf, 0);
            buf.extend(std::iter::repeat_n(0u8, 8 * (FLOAT_WIDTH_BYTES as usize)));
            push_u64(&mut buf, 8); // num_buckets
            buf
        };

        // Duplicate bucket_idx.
        let mut buf = make_hash_prefix();
        push_u64(&mut buf, 2); // num_entries
        push_u64(&mut buf, 3); // bucket_idx 3
        push_u64(&mut buf, 100); // key
        push_u32(&mut buf, 1); // row 0
        push_u64(&mut buf, 3); // duplicate bucket_idx 3
        push_u64(&mut buf, 200); // key
        push_u32(&mut buf, 2); // row 1
        fs::write(&path, &buf).unwrap();
        assert!(load_hash(&path, cfg_hash).is_err());

        // Out-of-bounds row_plus_one (>= allocated_rows).
        let mut buf = make_hash_prefix();
        push_u64(&mut buf, 1);
        push_u64(&mut buf, 1);
        push_u64(&mut buf, 100);
        push_u32(&mut buf, 3); // row 2 >= allocated_rows(2)
        fs::write(&path, &buf).unwrap();
        assert!(load_hash(&path, cfg_hash).is_err());

        // Out-of-bounds bucket_idx (>= num_buckets).
        let mut buf = make_hash_prefix();
        push_u64(&mut buf, 1);
        push_u64(&mut buf, 8); // >= num_buckets(8)
        push_u64(&mut buf, 100);
        push_u32(&mut buf, 1);
        fs::write(&path, &buf).unwrap();
        assert!(load_hash(&path, cfg_hash).is_err());

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn save_rejects_non_quiescent_tables_and_cleans_tmp() {
        let cfg_hash = 0x9988;
        let dense_path = unique_temp_path("non_quiescent_dense");
        let dense = DenseTable::new(4, 4, 16);
        // Simulate a slot referencing a row_id >= allocated_rows (0).
        dense.slots[1].store(1, Ordering::Relaxed);
        let err = save_dense(
            &dense_path,
            &dense,
            CheckpointHeader {
                config_hash: cfg_hash,
                iterations: 0,
                epoch: 1,
                store_kind: StoreKind::Dense,
            },
        );
        assert!(err.is_err());
        assert!(!dense_path.exists());
        assert!(!tmp_path_for(&dense_path).exists());

        let hash_path = unique_temp_path("non_quiescent_hash");
        let hash = HashTable::new(8, 4, 16);
        // Simulate a claimed bucket whose row has not yet been published (rows[idx] == 0).
        hash.keys[2].store(42, Ordering::Relaxed);
        let err_unpub = save_hash(
            &hash_path,
            &hash,
            CheckpointHeader {
                config_hash: cfg_hash,
                iterations: 0,
                epoch: 1,
                store_kind: StoreKind::Hash,
            },
        );
        assert!(err_unpub.is_err());
        assert!(!hash_path.exists());
        assert!(!tmp_path_for(&hash_path).exists());

        // Simulate a bucket referencing a row_id >= allocated_rows (0).
        hash.rows[2].store(1, Ordering::Relaxed);
        let err_oob = save_hash(
            &hash_path,
            &hash,
            CheckpointHeader {
                config_hash: cfg_hash,
                iterations: 0,
                epoch: 1,
                store_kind: StoreKind::Hash,
            },
        );
        assert!(err_oob.is_err());
        assert!(!hash_path.exists());
        assert!(!tmp_path_for(&hash_path).exists());
    }
}
