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

/// Axial 2-D RoPE over `x` `[S, H, D]` in place with the per-patch
/// `[S, D/4]` quarter tables (the vision tower's `AxialRope::apply`; the same
/// `axial_rope_row` kernel the plan's axial arm runs).
///
/// `cos_x`/`sin_x`/`cos_y`/`sin_y` are four separate `[s, d/4]` tables, in that
/// order within the caller's buffer.
#[allow(clippy::too_many_arguments)]
pub fn axial_rope_values(
    x: &mut [f32],
    cos_x: &[f32],
    sin_x: &[f32],
    cos_y: &[f32],
    sin_y: &[f32],
    s: usize,
    h: usize,
    d: usize,
) {
    use rayon::prelude::*;

    assert_eq!(d % 4, 0, "axial rope: the head dim must be a multiple of 4");
    assert_eq!(x.len(), s * h * d, "axial rope: x must be [S, H, D]");
    let n = d / 4;
    debug_assert_eq!(cos_x.len(), s * n);
    debug_assert_eq!(sin_x.len(), s * n);
    debug_assert_eq!(cos_y.len(), s * n);
    debug_assert_eq!(sin_y.len(), s * n);
    x.par_chunks_mut(d)
        .enumerate()
        .for_each_init(Vec::new, |src, (row, xrow)| {
            let si = row / h;
            let t = si * n..(si + 1) * n;
            src.clear();
            src.extend_from_slice(xrow);
            super::host::axial_rope_row(
                src,
                &cos_x[t.clone()],
                &sin_x[t.clone()],
                &cos_y[t.clone()],
                &sin_y[t],
                d,
                xrow,
            );
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random f32 in [-1, 1] (xorshift, no deps).
    fn rand_unit(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    /// The axial arm is the row kernel over the head-major rows, with the
    /// tables indexed by patch (`row / heads`, not by head row).
    #[test]
    fn axial_rope_values_indexes_tables_by_patch() {
        let (s, h, d) = (3usize, 2usize, 8usize); // quarter = 2
        let n = d / 4;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut x: Vec<f32> = (0..s * h * d).map(|_| rand_unit(&mut seed)).collect();
        let t = |seed: &mut u64| (0..s * n).map(|_| rand_unit(seed)).collect::<Vec<f32>>();
        let cx = t(&mut seed);
        let sx = t(&mut seed);
        let cy = t(&mut seed);
        let sy = t(&mut seed);

        let pre = x.clone();
        let mut want = vec![0f32; s * h * d];
        for row in 0..s * h {
            let patch = row / h;
            let t = patch * n..(patch + 1) * n;
            super::super::host::axial_rope_row(
                &pre[row * d..(row + 1) * d],
                &cx[t.clone()],
                &sx[t.clone()],
                &cy[t.clone()],
                &sy[t],
                d,
                &mut want[row * d..(row + 1) * d],
            );
        }
        axial_rope_values(&mut x, &cx, &sx, &cy, &sy, s, h, d);
        assert_eq!(x, want);
    }
}
