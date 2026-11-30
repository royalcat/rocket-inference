//! Host glue and values-level helpers for a driver-level inference plan.
//!
//! These are the pieces of a transformer block that run on the host around the
//! NPU ops: the fused elementwise / norm / RoPE kernels ([`host`]) and their
//! chunked one-shot forms over plain slices ([`exec`]). They carry no Burn types,
//! so a plan can be assembled and replayed inside the driver crate.
//!
//! The math is unchanged from the Burn crate's CPU glue it was moved from: same
//! formulas, same rayon chunking, unit tested on any host.

pub mod exec;
pub mod host;
