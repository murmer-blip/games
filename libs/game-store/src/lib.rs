//! Lock-free infoset storage, lazy Linear-CFR epoch scaling, and atomic checkpointing.

#![forbid(unsafe_code)]

pub mod arena;
pub mod checkpoint;
pub mod hashtable;
pub mod table;

pub use arena::{
    Arena, ArenaCapacityError, InfoSetStore, RowHeader, RowSnapshot, StoreFloat, StoreStats,
    FLOAT_WIDTH_BYTES, VISITS_24BIT_THRESHOLD,
};
pub use checkpoint::{
    load_dense, load_hash, save_dense, save_hash, CheckpointHeader, StoreKind, CHECKPOINT_MAGIC,
};
pub use hashtable::{HashTable, EMPTY_KEY};
pub use table::DenseTable;

/// Computes `(allocated_capacity_bytes, used_bytes)` for a `DenseTable`.
pub fn dense_table_memory_bytes(table: &DenseTable) -> (usize, usize) {
    let stats = table.stats();
    let slot_bytes = table.num_slots().saturating_mul(4);
    let cap_bytes = slot_bytes
        .saturating_add(stats.max_rows.saturating_mul(16))
        .saturating_add(
            stats
                .floats_capacity
                .saturating_mul(FLOAT_WIDTH_BYTES as usize),
        );
    let used_bytes = slot_bytes
        .saturating_add(stats.allocated_rows.saturating_mul(16))
        .saturating_add(stats.floats_used.saturating_mul(FLOAT_WIDTH_BYTES as usize));
    (cap_bytes, used_bytes)
}

/// Computes `(allocated_capacity_bytes, used_bytes)` for a `HashTable`.
pub fn hash_table_memory_bytes(table: &HashTable) -> (usize, usize) {
    let stats = table.stats();
    let bucket_bytes = table.num_buckets().saturating_mul(12); // 8B key + 4B row
    let cap_bytes = bucket_bytes
        .saturating_add(stats.max_rows.saturating_mul(16))
        .saturating_add(
            stats
                .floats_capacity
                .saturating_mul(FLOAT_WIDTH_BYTES as usize),
        );
    let used_bytes = bucket_bytes
        .saturating_add(stats.allocated_rows.saturating_mul(16))
        .saturating_add(stats.floats_used.saturating_mul(FLOAT_WIDTH_BYTES as usize));
    (cap_bytes, used_bytes)
}
