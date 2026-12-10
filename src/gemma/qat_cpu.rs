//! CPU GEMM/GEMV over the packed weights of a QAT Gemma checkpoint.
//!
//! A pre-quantized (QAT) checkpoint stores every linear as INT2/INT4/INT8 codes
//! plus one scale per output channel. The NPU path widens those codes into a
//! resident per-channel int8 weight and discards the file; the CPU path keeps
//! the codes as a read-only view of the memory-mapped checkpoint and computes
//! with them directly. That is what makes the model *fully mmap-able*: the
//! process holds no weight copy, only the page cache the kernel can reclaim,
//! and a load is a header parse plus the (small) scale tables.
//!
//! The arithmetic mirrors `rocket_inference::rocket::matmul_qat_values` exactly:
//! the activation is rounded to the calibrated int8 grid (`in_scale`, or a
//! dynamic per-row `max|x|/127` when the checkpoint left the linear
//! uncalibrated), the integer dot product is exact, and the epilogue applies
//! `row_scale * weight_scale[n]` (then rounds to the calibrated output grid
//! when there is one). Integer accumulation order is irrelevant, so the CPU
//! output is bit-identical to the NPU's int8 matmul with the same codes.
//!
//! The inner kernels have an aarch64 `dotprod` (SDOT) path and a scalar
//! fallback. Decode (M = 1) is a GEMV, parallel over output rows; prefill tiles
//! the M axis so a weight row is reused by a block of activation rows, which
//! keeps the whole model's packed bytes read once per block.

use burn::prelude::*;
use burn::tensor::DType;

use crate::gemma::qat::{ModuleScales, PackedTable, TableBytes, values_per_byte};

/// One linear's packed weight, as a view of the checkpoint mapping.
#[derive(Debug, Clone)]
pub struct PackedLinear {
    pub bits: u8,
    /// Output rows (`N`).
    pub n: usize,
    /// Input columns (`K`).
    pub k: usize,
    /// Row-major packed codes, `[N, K / values_per_byte(bits)]`.
    pub data: TableBytes,
    /// One dequant scale per output channel.
    pub w_scale: Vec<f32>,
    /// Calibrated static activation scale (`0` = dynamic per row).
    pub in_scale: f32,
    /// Calibrated output-grid scale (`0` = leave the output unrounded).
    pub out_scale: f32,
}

impl PackedLinear {
    pub fn from_parts(
        bits: u8,
        n: usize,
        k: usize,
        data: TableBytes,
        scales: &ModuleScales,
    ) -> Option<Self> {
        let packed_k = k.div_ceil(values_per_byte(bits));
        if !matches!(bits, 2 | 4 | 8)
            || scales.blocks != 1
            || scales.weight_scale.len() != n
            || data.len() != n * packed_k
        {
            return None;
        }
        Some(Self {
            bits,
            n,
            k,
            data,
            w_scale: scales.weight_scale.clone(),
            in_scale: scales.in_scale,
            out_scale: scales.out_scale,
        })
    }

    /// Packed bytes held by the weight (the mapping itself is shared).
    pub fn packed_bytes(&self) -> usize {
        self.data.len()
    }

    /// `[M, K]` f32 activations -> `[M, N]` f32, with the QAT/SRQ numerics.
    pub fn linear(&self, x: &[f32], m: usize) -> Vec<f32> {
        assert_eq!(x.len(), m * self.k, "packed linear input shape");
        let (q, row_scale) = quantize_rows(x, m, self.k, self.in_scale);
        let mut acc = vec![0i32; m * self.n];
        accumulate(
            self.data.as_slice(),
            self.bits,
            self.n,
            self.k,
            &q,
            m,
            &mut acc,
        );
        let mut out = vec![0f32; m * self.n];
        epilogue(
            &acc,
            &row_scale,
            &self.w_scale,
            self.out_scale,
            m,
            self.n,
            &mut out,
        );
        out
    }
}

/// Tensor wrapper for [`PackedLinear::linear`]: `[.., M, K]` activations in the
/// model's dtype, `[.., M, N]` out. The packed body is f32; a 16-bit input is
/// widened for the quantizer and the result is cast back like the NPU op does.
pub fn linear<const D: usize>(x: Tensor<D>, w: &PackedLinear) -> Tensor<D> {
    let mut dims: Vec<usize> = x.shape().dims::<D>().to_vec();
    let k = *dims.last().expect("at least one dim");
    assert_eq!(k, w.k, "packed linear K mismatch");
    let m: usize = dims[..dims.len() - 1].iter().product();
    let dt = x.dtype();
    let device = x.device();
    let values = read_floats_f32(x);
    let out = w.linear(&values, m);
    *dims.last_mut().unwrap() = w.n;
    let data = TensorData::new(out, burn::tensor::Shape::from(dims));
    let data = if dt == DType::F32 {
        data
    } else {
        data.convert_dtype(dt)
    };
    Tensor::<D>::from_data(data, &device)
}

fn read_floats_f32<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    match t.dtype() {
        DType::F32 => t.into_data().try_to_vec().expect("f32 activations"),
        DType::F16 => {
            let v: Vec<burn::tensor::f16> = t.into_data().try_to_vec().expect("f16 activations");
            v.into_iter().map(|x| x.to_f32()).collect()
        }
        DType::BF16 => {
            let v: Vec<burn::tensor::bf16> = t.into_data().try_to_vec().expect("bf16 activations");
            v.into_iter().map(|x| x.to_f32()).collect()
        }
        other => panic!("packed QAT linear: unsupported activation dtype {other:?}"),
    }
}

/// Logits over a packed token table used as the tied LM head: `[M, k]` f32 ->
/// `[M, rows]` f32. The checkpoint leaves the head's activation scales at zero,
/// so each row gets a dynamic `max|x|/127`; `embed_tokens` has one scale per
/// row (`blocks == 1`). Returns `None` for a block-scaled table, which the
/// caller must handle with the dense head.
pub fn table_linear(table: &PackedTable, x: &[f32], m: usize) -> Option<Vec<f32>> {
    if table.blocks != 1 || table.scales.len() != table.rows {
        return None;
    }
    assert_eq!(x.len(), m * table.k, "packed table input shape");
    let (q, row_scale) = quantize_rows(x, m, table.k, 0.0);
    let mut acc = vec![0i32; m * table.rows];
    accumulate(
        table.data.as_slice(),
        table.bits,
        table.rows,
        table.k,
        &q,
        m,
        &mut acc,
    );
    let mut out = vec![0f32; m * table.rows];
    epilogue(
        &acc,
        &row_scale,
        &table.scales,
        0.0,
        m,
        table.rows,
        &mut out,
    );
    Some(out)
}

/// `clamp(round_ties_even(v / scale), -128, 127)` as an int8 code (the SRQ grid).
#[inline]
pub(crate) fn static_code(v: f32, inv: f32) -> i8 {
    (v * inv).round_ties_even().clamp(-128.0, 127.0) as i8
}

/// Row-wise activation quantization. `in_scale == 0` picks the dynamic per-row
/// scale, exactly like the NPU QAT entry: `max|x| / 127`, floored at 1e-12.
pub(crate) fn quantize_rows(x: &[f32], m: usize, k: usize, in_scale: f32) -> (Vec<i8>, Vec<f32>) {
    use rayon::prelude::*;
    let mut q = vec![0i8; m * k];
    let mut row_scale = vec![in_scale; m];
    q.par_chunks_mut(k)
        .zip(row_scale.par_iter_mut())
        .zip(x.par_chunks(k))
        .for_each(|((qrow, rs), xrow)| {
            if in_scale == 0.0 {
                let amax = xrow.iter().fold(0f32, |a, &v| a.max(v.abs()));
                *rs = (amax / 127.0).max(1e-12);
            }
            let inv = 1.0 / *rs;
            for (d, &v) in qrow.iter_mut().zip(xrow) {
                *d = static_code(v, inv);
            }
        });
    (q, row_scale)
}

/// `acc * row_scale[m] * w_scale[n]`, rounded to the output grid when the
/// checkpoint calibrated one. Mirrors the NPU epilogue's float order.
fn epilogue(
    acc: &[i32],
    row_scale: &[f32],
    w_scale: &[f32],
    out_scale: f32,
    m: usize,
    n: usize,
    out: &mut [f32],
) {
    use rayon::prelude::*;
    let out_inv = if out_scale != 0.0 {
        1.0 / out_scale
    } else {
        0.0
    };
    out.par_chunks_mut(n)
        .zip(acc.par_chunks(n))
        .zip(row_scale.par_iter())
        .for_each(|((orow, arow), &row_in)| {
            for ((o, &a), &s) in orow.iter_mut().zip(arow).zip(w_scale) {
                let y = a as f32 * (row_in * s);
                *o = if out_scale != 0.0 {
                    static_code(y, out_inv) as f32 * out_scale
                } else {
                    y
                };
            }
        });
    debug_assert_eq!(out.len(), m * n);
}

// ---------------------------------------------------------------------------------------
// integer accumulation
// ---------------------------------------------------------------------------------------

/// M rows of an `i8` activation against `N` packed weight rows.
fn accumulate(data: &[u8], bits: u8, n: usize, k: usize, q: &[i8], m: usize, out: &mut [i32]) {
    use rayon::prelude::*;
    debug_assert_eq!(data.len(), n * k.div_ceil(values_per_byte(bits)));
    debug_assert_eq!(q.len(), m * k);
    debug_assert_eq!(out.len(), m * n);
    if m == 0 || n == 0 {
        return;
    }
    let packed_k = k.div_ceil(values_per_byte(bits));
    // Each task owns an N range and writes only those columns for every row.
    // Weight rows are read once per task; the activation block stays in cache
    // across the task's N range. `MB` rows share one weight load in prefill.
    const MB: usize = MB8;
    let nchunk = if m == 1 { 64 } else { 128 };
    let tasks = n.div_ceil(nchunk);
    let out_ptr = SendPtr(out.as_mut_ptr());
    (0..tasks).into_par_iter().for_each(move |t| {
        let n0 = t * nchunk;
        let n1 = (n0 + nchunk).min(n);
        for mb in (0..m).step_by(MB) {
            let rows = (MB).min(m - mb);
            let qblock = &q[mb * k..(mb + rows) * k];
            for r in n0..n1 {
                let row = &data[r * packed_k..(r + 1) * packed_k];
                let mut acc = [0i32; MB];
                dot_multi(row, qblock, rows, k, bits, &mut acc);
                for (rr, &a) in acc[..rows].iter().enumerate() {
                    // SAFETY: task `t` writes only columns `[n0, n1)`, and the
                    // `(mb, r)` pairs are unique inside the task.
                    unsafe {
                        out_ptr.write((mb + rr) * n + r, a);
                    }
                }
            }
        }
    });
}

#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T: Send> Send for SendPtr<T> {}
unsafe impl<T: Send> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    /// Write one element. Callers guarantee disjoint indices across threads.
    unsafe fn write(&self, i: usize, v: T) {
        unsafe { *self.0.add(i) = v };
    }
}

#[inline]
fn dot_multi(row: &[u8], q: &[i8], rows: usize, k: usize, bits: u8, acc: &mut [i32]) {
    #[cfg(target_arch = "aarch64")]
    if neon_dotprod() {
        // SAFETY: the feature check above guards the SDOT instructions.
        unsafe {
            match bits {
                8 => dot_multi_neon::<8, MB8>(row, q, rows, k, acc),
                4 => dot_multi_neon::<4, MB8>(row, q, rows, k, acc),
                _ => dot_multi_neon::<2, MB8>(row, q, rows, k, acc),
            }
        }
        return;
    }
    dot_multi_scalar(row, q, rows, k, bits, acc);
}

/// The block size `accumulate` uses (a const so the NEON kernel can keep one
/// accumulator register per row).
const MB8: usize = 8;

#[cfg(target_arch = "aarch64")]
fn neon_dotprod() -> bool {
    use std::sync::OnceLock;
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

fn dot_multi_scalar(row: &[u8], q: &[i8], rows: usize, k: usize, bits: u8, acc: &mut [i32]) {
    let vpb = values_per_byte(bits);
    let mut c = 0usize;
    while c < k {
        let byte = row[c / vpb];
        for rr in 0..rows {
            let v = match bits {
                2 => ((byte >> (2 * (c % 4))) & 0x03) as i32 - 2,
                4 => {
                    let nib = if c.is_multiple_of(2) {
                        byte & 0x0F
                    } else {
                        byte >> 4
                    };
                    nib as i32 - 8
                }
                _ => byte as i8 as i32,
            };
            acc[rr] += v * q[rr * k + c] as i32;
        }
        c += 1;
    }
}

// ---------------------------------------------------------------------------------------
// NEON dotprod kernel
// ---------------------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// One SDOT into `acc`. The intrinsic is still unstable, but the instruction is
/// exactly what it maps to; the `dotprod` feature is checked at run time.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let out: int32x4_t;
    unsafe {
        std::arch::asm!(
            "sdot {out:v}.4s, {a:v}.16b, {b:v}.16b",
            out = inout(vreg) acc => out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_multi_neon<const BITS: usize, const MB: usize>(
    row: &[u8],
    q: &[i8],
    rows: usize,
    k: usize,
    acc: &mut [i32],
) {
    unsafe {
        debug_assert!(rows <= MB);
        let mut accs = [vdupq_n_s32(0); MB];
        let mask = vdupq_n_u8(0x0f);
        let off = match BITS {
            2 => vdupq_n_s8(2),
            4 => vdupq_n_s8(8),
            _ => vdupq_n_s8(0),
        };
        let atom = 16 * 8 / BITS; // codes handled by one 16-byte weight load
        let mut p = row.as_ptr();
        let mut c = 0usize;
        while c + atom <= k {
            let bytes = vld1q_u8(p);
            let a = q.as_ptr().add(c);
            match BITS {
                8 => {
                    let w = vsubq_s8(vreinterpretq_s8_u8(bytes), off);
                    for (rr, acc) in accs.iter_mut().take(rows).enumerate() {
                        let qv = vld1q_s8(a.add(rr * k));
                        *acc = sdot(*acc, w, qv);
                    }
                }
                4 => {
                    let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, mask)), off);
                    let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes, 4)), off);
                    for (rr, acc) in accs.iter_mut().take(rows).enumerate() {
                        let qa = vld1q_s8(a.add(rr * k));
                        let qb = vld1q_s8(a.add(rr * k + 16));
                        let (qe, qo) = (vuzp1q_s8(qa, qb), vuzp2q_s8(qa, qb));
                        *acc = sdot(*acc, lo, qe);
                        *acc = sdot(*acc, hi, qo);
                    }
                }
                _ => {
                    let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, vdupq_n_u8(0x03))), off);
                    let w1 = vsubq_s8(
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bytes, 2), vdupq_n_u8(0x03))),
                        off,
                    );
                    let w2 = vsubq_s8(
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bytes, 4), vdupq_n_u8(0x03))),
                        off,
                    );
                    let w3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes, 6)), off);
                    for (rr, acc) in accs.iter_mut().take(rows).enumerate() {
                        let qv = vld4q_s8(a.add(rr * k));
                        *acc = sdot(*acc, w0, qv.0);
                        *acc = sdot(*acc, w1, qv.1);
                        *acc = sdot(*acc, w2, qv.2);
                        *acc = sdot(*acc, w3, qv.3);
                    }
                }
            }
            c += atom;
            p = p.add(16);
        }
        for rr in 0..rows {
            acc[rr] = vaddvq_s32(accs[rr]);
        }
        // Tail codes (K is a multiple of 32 for the shipped checkpoints, so
        // this normally does not run).
        if c < k {
            let vpb = 8 / BITS;
            let mut p = row.as_ptr().add(c / vpb);
            while c < k {
                let byte = *p;
                for (rr, o) in acc.iter_mut().take(rows).enumerate() {
                    let v = match BITS {
                        2 => ((byte >> (2 * (c % 4))) & 0x03) as i32 - 2,
                        4 => {
                            let nib = if c.is_multiple_of(2) {
                                byte & 0x0F
                            } else {
                                byte >> 4
                            };
                            nib as i32 - 8
                        }
                        _ => byte as i8 as i32,
                    };
                    *o += v * *q.as_ptr().add(rr * k + c) as i32;
                }
                c += 1;
                if c.is_multiple_of(vpb) {
                    p = p.add(1);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codes(bits: u8, rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let vpb = values_per_byte(bits);
        let mut s = seed;
        let mut out = vec![0u8; rows * k.div_ceil(vpb)];
        for b in out.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        out
    }

    fn unpack(row: &[u8], bits: u8, c: usize) -> i32 {
        match bits {
            2 => {
                let b = row[c / 4];
                (((b >> (2 * (c % 4))) & 0x03) as i32) - 2
            }
            4 => {
                let b = row[c / 2];
                let v = if c.is_multiple_of(2) {
                    b & 0x0F
                } else {
                    b >> 4
                };
                v as i32 - 8
            }
            _ => row[c] as i8 as i32,
        }
    }

    fn scalar_reference(
        data: &[u8],
        bits: u8,
        n: usize,
        k: usize,
        x: &[f32],
        m: usize,
    ) -> Vec<f32> {
        let vpb = values_per_byte(bits);
        let pk = k.div_ceil(vpb);
        let mut out = vec![0f32; m * n];
        for r in 0..m {
            let amax = x[r * k..(r + 1) * k]
                .iter()
                .fold(0f32, |a, &v| a.max(v.abs()));
            let rs = (amax / 127.0).max(1e-12);
            for c in 0..n {
                let mut s = 0i64;
                for j in 0..k {
                    s += unpack(&data[c * pk..(c + 1) * pk], bits, j) as i64
                        * static_code(x[r * k + j], 1.0 / rs) as i64;
                }
                out[r * n + c] = s as f32 * rs;
            }
        }
        out
    }

    #[test]
    fn packed_linear_matches_the_scalar_reference() {
        for bits in [2u8, 4, 8] {
            for (m, n, k) in [(1usize, 5usize, 32usize), (3, 7, 96), (17, 9, 64)] {
                let data = codes(bits, n, k, 0x1234 + bits as u64 * 31 + m as u64);
                let x: Vec<f32> = (0..m * k)
                    .map(|i| ((i as f32 * 0.017).sin() * 3.0) + (i % 7) as f32 * 0.01)
                    .collect();
                let (q, rs) = quantize_rows(&x, m, k, 0.0);
                let mut acc = vec![0i32; m * n];
                accumulate(&data, bits, n, k, &q, m, &mut acc);
                let mut got = vec![0f32; m * n];
                epilogue(&acc, &rs, &vec![1.0f32; n], 0.0, m, n, &mut got);
                let want = scalar_reference(&data, bits, n, k, &x, m);
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(*g, *w, "bits {bits} m {m} n {n} k {k} value {i}");
                }
            }
        }
    }

    #[test]
    fn the_epilogue_applies_both_scales_and_the_output_grid() {
        // acc = 10, row scale 0.5, weight scale 2 -> 10; out grid 0.3 rounds 10
        // to 9.9 (ties-to-even on 100/3).
        let acc = vec![10i32];
        let mut out = vec![0f32];
        epilogue(&acc, &[0.5], &[2.0], 0.0, 1, 1, &mut out);
        assert_eq!(out[0], 10.0);
        epilogue(&acc, &[0.5], &[2.0], 0.3, 1, 1, &mut out);
        assert!((out[0] - 9.9).abs() < 1e-5, "{}", out[0]);
    }

    #[test]
    fn a_dynamic_scale_is_per_row() {
        let data = codes(4, 3, 32, 7);
        let x = vec![1.0f32; 32];
        let w = PackedLinear {
            bits: 4,
            n: 3,
            k: 32,
            data: TableBytes::Owned(data.clone()),
            w_scale: vec![1.0; 3],
            in_scale: 0.0,
            out_scale: 0.0,
        };
        let got = w.linear(&x, 1);
        let want = scalar_reference(&data, 4, 3, 32, &x, 1);
        assert_eq!(got, want);
    }
}
