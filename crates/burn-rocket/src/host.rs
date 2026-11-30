//! Fused host-side elementwise kernels for the NPU build's CPU glue.
//!
//! The math (and its unit tests) lives in the driver, `rocket_npu::plan::host`,
//! so a driver-level block plan can use the same kernels without Burn. This
//! module is the thin delegation layer the Burn extension keeps: the slice-level
//! kernels its tensor ops call, unchanged.
//!
//! The chunked one-shot forms the plan executor uses are `rocket_npu::plan::exec`.

// The per-op tensor routines use the chunked `exec` forms for the gated products;
// these slice kernels stay re-exported as the crate's delegation layer (the
// extension's `host` module is public-in-crate, and the tests pin them to the
// driver's).
#[cfg(feature = "npu")]
#[allow(unused_imports)]
pub(crate) use rocket_npu::plan::host::{gelu_mul, quantize_row_groups};

#[cfg(all(test, feature = "npu"))]
mod tests {
    use super::*;

    /// The re-exports point at the driver's kernels: the fused GELU gate is the
    /// documented formula and the group quantizer still hits the block max.
    #[test]
    fn the_delegated_kernels_are_the_drivers() {
        let gate = [0.0f32, 1.0, -1.0, 3.7, -12.5];
        let up = [2.0f32, -1.0, 0.5, 0.25, 8.0];
        let mut out = [0f32; 5];
        gelu_mul(&gate, &up, &mut out);
        for i in 0..5 {
            assert_eq!(out[i], rocket_npu::plan::host::gelu_tanh(gate[i]) * up[i]);
        }

        let x = [1.0f32, -9.0];
        let mut q = [0i8; 2];
        let mut s = [0f32; 1];
        quantize_row_groups(&x, &mut q, &mut s, 2);
        assert_eq!(q, [14, -127]);
    }
}
