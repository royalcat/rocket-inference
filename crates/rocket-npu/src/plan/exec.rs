//! Chunked values-level forms of the [`super::host`] kernels.
//!
//! A plan executor works on plain `&[f32]` slices rather than Burn tensors, so
//! these one-shot helpers allocate the output and fan the row kernels out over
//! the same rayon `CHUNK` boundaries the per-op tensor routines use. Keeping the
//! chunk size and the fan-out identical is what makes a plan replay produce
//! exactly the values the individual ops do.

/// Fused `gelu_approximate(a) * b` over equal-length f32 slices, one rayon pass
/// (the same `gelu_mul` kernel the tensor op runs; the Gemma MLP/PLE gate).
pub fn gelu_mul_values(gate: &[f32], up: &[f32]) -> Vec<f32> {
    use rayon::prelude::*;
    const CHUNK: usize = 8192;

    debug_assert_eq!(gate.len(), up.len());
    let mut out = vec![0f32; gate.len()];
    out.par_chunks_mut(CHUNK)
        .zip(gate.par_chunks(CHUNK))
        .zip(up.par_chunks(CHUNK))
        .for_each(|((o, g), u)| super::host::gelu_mul(g, u, o));
    out
}

/// Fused `silu(a) * b` (`a * sigmoid(a) * b`) over equal-length f32 slices, one
/// rayon pass (the same `silu_mul` kernel the tensor op runs).
pub fn silu_mul_values(gate: &[f32], up: &[f32]) -> Vec<f32> {
    use rayon::prelude::*;
    const CHUNK: usize = 8192;

    debug_assert_eq!(gate.len(), up.len());
    let mut out = vec![0f32; gate.len()];
    out.par_chunks_mut(CHUNK)
        .zip(gate.par_chunks(CHUNK))
        .zip(up.par_chunks(CHUNK))
        .for_each(|((o, g), u)| super::host::silu_mul(g, u, o));
    out
}

/// Weighted RMSNorm over rows of width `d` of an f32 slice, one pass per row in
/// one rayon fan-out (the same `rms_norm_row` kernel the tensor op runs). An
/// empty `weight` is the scale-free form.
pub fn rms_norm_values(x: &[f32], weight: &[f32], d: usize, eps: f32) -> Vec<f32> {
    use rayon::prelude::*;

    debug_assert!(weight.is_empty() || weight.len() == d);
    let mut out = vec![0f32; x.len()];
    out.par_chunks_mut(d)
        .zip(x.par_chunks(d))
        .for_each(|(o, row)| super::host::rms_norm_row(row, weight, eps, o));
    out
}

/// Rotate-half RoPE over `x` `[S, H, D]` in place, with the per-position
/// `cos`/`sin` `[S, D/2]` rows (the same `rope_row` kernel the tensor op runs).
pub fn rope_values(x: &mut [f32], cos: &[f32], sin: &[f32], s: usize, h: usize, d: usize) {
    use rayon::prelude::*;

    assert_eq!(d % 2, 0, "rope: the head dim must be even");
    let half = d / 2;
    x.par_chunks_mut(d)
        .enumerate()
        .for_each_init(Vec::new, |src, (row, xrow)| {
            let si = (row / h) % s;
            src.clear();
            src.extend_from_slice(xrow);
            super::host::rope_row(
                src,
                &cos[si * half..(si + 1) * half],
                &sin[si * half..(si + 1) * half],
                half,
                xrow,
            );
        });
}
