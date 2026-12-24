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
