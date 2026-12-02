//! Requantizing the int8 experts (and the resident attention linears) to a different
//! K-group.
//!
//! The runtime cost of a group-wise int8 matmul is dominated by the readback of one
//! int32 partial per K-tile per output element, so the number of groups is the lever
//! (`4·max(ng, nkt)` bytes; see `docs/experiments/clef-phase0.md` and the pass-2 notes in
//! `docs/experiments/clef-omni.md`). A group that already matches is copied verbatim,
//! so a plain repack stays bit-identical; a wider one is an approximation.
//!
//! The scale of a wider group must cover more weights, so the error grows; a small
//! per-group scale search (a few multipliers around `max|w|/127`, picked by squared
//! error) recovers part of it. This is the fallback/comparison quantizer — the primary
//! path is AutoRound on the BF16 checkpoint.

use anyhow::{Result, bail};
use half::f16;

/// Multipliers of `max|w|/127` the scale search tries. `1.0` is plain round-to-nearest;
/// a smaller scale clips the outliers but represents the body more finely, which often
/// wins once the group is wide.
const CANDIDATES: [f32; 6] = [1.0, 0.95, 0.9, 0.85, 1.05, 1.1];

/// `f16` bits of `v` as little-endian bytes.
fn put_scale(out: &mut [u8], v: f32) {
    out[..2].copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
}

fn get_scale(b: &[u8]) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()
}

/// Requantize `[n, k]` symmetric int8 codes from `src_group` to `dst_group`.
///
/// `src_scales` / `dst_scales` are f16 little-endian, `[n, k/src_group]` /
/// `[n, k/dst_group]`. The source may be a checkpoint's GPTQ unpack or a pack's codes;
/// only the dequantized values are used.
#[allow(clippy::too_many_arguments)]
pub fn requant_matrix(
    src_codes: &[i8],
    src_scales: &[u8],
    n: usize,
    k: usize,
    src_group: usize,
    dst_group: usize,
    dst_codes: &mut [i8],
    dst_scales: &mut [u8],
) -> Result<()> {
    if src_group == 0 || dst_group == 0 {
        bail!("requant: zero group");
    }
    if !k.is_multiple_of(src_group) || !k.is_multiple_of(dst_group) {
        bail!("requant: group {src_group}->{dst_group} does not divide K={k}");
    }
    let (ngs, ngd) = (k / src_group, k / dst_group);
    if src_codes.len() != n * k
        || dst_codes.len() != n * k
        || src_scales.len() != n * ngs * 2
        || dst_scales.len() != n * ngd * 2
    {
        bail!("requant: buffer lengths disagree with [{n}, {k}]");
    }
    if src_group == dst_group {
        dst_codes.copy_from_slice(src_codes);
        dst_scales.copy_from_slice(src_scales);
        return Ok(());
    }
    let mut w = vec![0f32; dst_group];
    for row in 0..n {
        let sr = &src_codes[row * k..(row + 1) * k];
        let ss = &src_scales[row * ngs * 2..(row + 1) * ngs * 2];
        let dr = &mut dst_codes[row * k..(row + 1) * k];
        let ds = &mut dst_scales[row * ngd * 2..(row + 1) * ngd * 2];
        for g in 0..ngd {
            let k0 = g * dst_group;
            // Dequantize this target group from the source groups it overlaps.
            let mut amax = 0f32;
            for (j, wj) in w.iter_mut().enumerate() {
                let kk = k0 + j;
                let sg = kk / src_group;
                let s = get_scale(&ss[sg * 2..sg * 2 + 2]);
                let v = f32::from(sr[kk]) * s;
                *wj = v;
                amax = amax.max(v.abs());
            }
            if amax == 0.0 {
                for d in &mut dr[k0..k0 + dst_group] {
                    *d = 0;
                }
                put_scale(&mut ds[g * 2..g * 2 + 2], 0.0);
                continue;
            }
            let base = (amax / 127.0).max(1e-12);
            let mut best = (f32::INFINITY, 1.0f32);
            for a in CANDIDATES {
                // Quantize with the f16-rounded scale, which is what the reader sees.
                let s = f16::from_f32(base * a).to_f32();
                if s == 0.0 {
                    continue;
                }
                let inv = 1.0 / s;
                let mut err = 0f32;
                for &v in &w {
                    let q = (v * inv).round().clamp(-127.0, 127.0);
                    let e = v - q * s;
                    err += e * e;
                }
                if err < best.0 {
                    best = (err, s);
                }
            }
            let s = best.1;
            let inv = 1.0 / s;
            for (j, &v) in w.iter().enumerate() {
                dr[k0 + j] = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
            put_scale(&mut ds[g * 2..g * 2 + 2], s);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(n: usize, k: usize, g: usize, seed: u64) -> (Vec<i8>, Vec<u8>) {
        let mut s = seed;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        let mut codes = vec![0i8; n * k];
        let mut scales = vec![0u8; n * (k / g) * 2];
        for row in 0..n {
            for gi in 0..k / g {
                let scale = 0.01 + row as f32 * 0.001 + gi as f32 * 0.0005;
                let sb = &mut scales[(row * (k / g) + gi) * 2..][..2];
                put_scale(sb, scale);
                for j in 0..g {
                    let v = (rnd() * 300.0).round().clamp(-127.0, 127.0);
                    codes[row * k + gi * g + j] = v as i8;
                }
            }
        }
        (codes, scales)
    }

    fn dequant(codes: &[i8], scales: &[u8], n: usize, k: usize, g: usize) -> Vec<f32> {
        let mut out = vec![0f32; n * k];
        for row in 0..n {
            for gi in 0..k / g {
                let s = get_scale(&scales[(row * (k / g) + gi) * 2..]);
                for j in 0..g {
                    out[row * k + gi * g + j] = f32::from(codes[row * k + gi * g + j]) * s;
                }
            }
        }
        out
    }

    #[test]
    fn the_same_group_is_copied_verbatim() {
        let (c, s) = source(2, 256, 128, 7);
        let mut dc = vec![0i8; c.len()];
        let mut ds = vec![0u8; s.len()];
        requant_matrix(&c, &s, 2, 256, 128, 128, &mut dc, &mut ds).unwrap();
        assert_eq!(dc, c);
        assert_eq!(ds, s);
    }

    #[test]
    fn a_wider_group_stays_close_to_the_source() {
        let (n, k) = (4usize, 768usize);
        let (c, s) = source(n, k, 128, 11);
        let want = dequant(&c, &s, n, k, 128);
        for (dst, src) in [(256usize, 128usize), (384, 128)] {
            let mut dc = vec![0i8; n * k];
            let mut ds = vec![0u8; n * (k / dst) * 2];
            requant_matrix(&c, &s, n, k, src, dst, &mut dc, &mut ds).unwrap();
            let got = dequant(&dc, &ds, n, k, dst);
            let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
            let mut max = 0f64;
            for (&g, &w) in got.iter().zip(&want) {
                let (g, w) = (g as f64, w as f64);
                dot += g * w;
                na += g * g;
                nb += w * w;
                max = max.max((g - w).abs());
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(cos > 0.999, "g{dst}: cosine {cos}");
            assert!(max < 0.05, "g{dst}: max abs {max}");
        }
    }

    #[test]
    fn a_bad_group_is_refused() {
        let (c, s) = source(1, 128, 128, 3);
        let mut dc = vec![0i8; 128];
        let mut ds = vec![0u8; 4];
        assert!(requant_matrix(&c, &s, 1, 128, 0, 256, &mut dc, &mut ds).is_err());
        assert!(requant_matrix(&c, &s, 1, 128, 128, 96, &mut dc, &mut ds).is_err());
    }
}
