//! Host glue and the block plan of a driver-level inference plan.
//!
//! These are the pieces of a transformer block that run on the host around the
//! NPU ops: the fused elementwise / norm / RoPE kernels ([`host`]) and their
//! chunked one-shot forms over plain slices ([`exec`]). They carry no Burn types,
//! so a plan can be assembled and replayed inside the driver crate.
//!
//! [`block`] is that plan: one pre-norm decoder block (attention sub-block, dense
//! MLP, adapter residual, output scale), its attention schedule, and a [`block::Backend`]
//! trait for the two device primitives. `burn-rocket`'s plan ops and Clef's expert
//! engine are both backends of it.
//!
//! The math is unchanged from the Burn crate's CPU glue it was moved from: same
//! formulas, same rayon chunking, unit tested on any host.

pub mod block;
pub mod exec;
pub mod host;

pub use block::{
    Adapter, AttnCall, AttnChunk, AttnMask, Backend, BlockPlan, DenseSpec, Mlp, PlanInputs,
    PlanOutput, PlanRecord, Prefix, Qkv, RopeSpec, WeightSlot, chunk_plan, chunk_plan_at,
};
