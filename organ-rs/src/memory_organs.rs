//! Shared memory-organ re-exports.
//!
//! The bi-temporal claim ledger is a production organ in [`crate::validity`];
//! it is re-exported here so the event index and its call sites keep one
//! import path: an append-only, owner-scoped ledger with `valid_from`/
//! `valid_to` valid time plus `observed_at`, where a newer value for the same
//! key closes the older claim instead of deleting it.

#![allow(dead_code)]

pub use crate::validity::{Asserted, Claim, Edge, TemporalLedger, Ts};
