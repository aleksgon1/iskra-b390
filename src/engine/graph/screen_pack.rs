//! Temporary ranking copy of the output projection. The original Q6_K
//! matrix remains available for rescoring candidates and for NextN.
use anyhow::{Context, Result, ensure};
use ocak_gguf::{GgmlType, quant::dequantize_row};
use rayon::prelude::*;

const COLS: usize = 2048;
const BLOCK: usize = 256;
const BLOCKS: usize = COLS / BLOCK;
const RAW_ROW: usize = BLOCKS * 210;
const CODE_ROW: usize = COLS / 4;
const SCALE_ROW: usize = BLOCKS * 4;

/// Fit {-3,-1,1,3} * scale. Starting with scale = RMS/2 makes the first
/// boundary RMS. Alternate nearest levels and least squares, retaining
/// the boundary that produced the final fit even at the iteration limit.
#[inline]
fn encode(x: &[f32], codes: &mut [u8]) -> Result<f32> {
    debug_assert_eq!(x.len(), BLOCK);
    debug_assert_eq!(codes.len(), BLOCK / 4);
    // Independent sums let LLVM vectorize without reassociating FP32 adds.
    let mut squares = [0.0; 16];
    for chunk in x.chunks_exact(16) {
        for j in 0..16 {
            squares[j] += chunk[j] * chunk[j];
        }
    }
    let energy = squares.iter().sum::<f32>();
    ensure!(energy.is_finite(), "non-finite Q6_K block");
    if energy == 0.0 {
        codes.fill(0);
        return Ok(0.0);
    }

    let mut boundary = (energy / BLOCK as f32).sqrt();
    let mut scale = 0.5 * boundary;
    let mut previous = 0.0;
    for _ in 0..4 {
        boundary = 2.0 * scale;
        let mut dot = [0.0; 16];
        let mut norm = [0.0; 16];
        for chunk in x.chunks_exact(16) {
            for j in 0..16 {
                let a = chunk[j].abs();
                let q = if a > boundary { 3.0 } else { 1.0 };
                dot[j] += q * a;
                norm[j] += q * q;
            }
        }
        // The norm determines the number of outer levels. With a single
        // threshold, an unchanged count implies identical assignments.
        let denominator = norm.iter().sum::<f32>();
        if denominator == previous {
            break;
        }
        scale = dot.iter().sum::<f32>() / denominator;
        previous = denominator;
    }

    let level = |v: f32| {
        let outer = u8::from(v.abs() > boundary);
        if v.is_sign_negative() {
            1 - outer
        } else {
            2 + outer
        }
    };
    // Little-endian word for lane l starts at byte 4*l. Each of its four
    // bytes carries the same column from four consecutive 64-value tiles.
    for j in 0..64 {
        codes[j] = level(x[j])
            | (level(x[j + 64]) << 2)
            | (level(x[j + 128]) << 4)
            | (level(x[j + 192]) << 6);
    }
    Ok(scale)
}

pub(in crate::engine) fn pack(raw: &[u8], rows: usize) -> Result<Vec<u8>> {
    pack_rows(raw, rows, None)
}

pub(in crate::engine) fn pack_rows(
    raw: &[u8],
    rows: usize,
    subset: Option<&[u32]>,
) -> Result<Vec<u8>> {
    ensure!(
        rows != 0 && rows.checked_mul(RAW_ROW) == Some(raw.len()),
        "expected {rows} full Q6_K rows of {COLS} columns"
    );
    if let Some(ids) = subset {
        ensure!(
            !ids.is_empty() && ids.len() <= rows && ids.iter().all(|&id| (id as usize) < rows),
            "invalid rank rows"
        );
    }
    let rows = subset.map_or(rows, |ids| ids.len());
    // Both output strides together are smaller than the checked input
    // stride. The only floating-point workspace is one row per worker.
    let size = rows * (CODE_ROW + SCALE_ROW);
    let mut packed = Vec::new();
    packed
        .try_reserve_exact(size)
        .context("allocating ranking copy")?;
    packed.resize(size, 0);
    let (codes, scales) = packed.split_at_mut(rows * CODE_ROW);
    codes
        .par_chunks_exact_mut(CODE_ROW)
        .zip_eq(scales.par_chunks_exact_mut(SCALE_ROW))
        .enumerate()
        .try_for_each(|(row, (dst, scale))| -> Result<()> {
            let i = subset.map_or(row, |ids| ids[row] as usize);
            let src = &raw[i * RAW_ROW..(i + 1) * RAW_ROW];
            let mut x = [0.0; COLS];
            dequantize_row(GgmlType::Q6K, src, &mut x, COLS);
            for (b, (values, out)) in x
                .chunks_exact(BLOCK)
                .zip(dst.chunks_exact_mut(64))
                .enumerate()
            {
                let d =
                    encode(values, out).with_context(|| format!("ranking row {row}, block {b}"))?;
                scale[b * 4..b * 4 + 4].copy_from_slice(&d.to_le_bytes());
            }
            Ok(())
        })?;
    Ok(packed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[test]
    fn rank_from_original_rows_matches_copy() {
        let mut w = vec![0u8; 5 * RAW_ROW];
        for (i, b) in w.chunks_exact_mut(210).enumerate() {
            for (j, x) in b[..208].iter_mut().enumerate() {
                *x = ((j * 13 + i * 29) % 253) as u8;
            }
            b[208..].copy_from_slice(&f16::from_f32(0.01).to_bits().to_le_bytes());
        }
        let ids = [0u32, 3, 4];
        let dense = ids
            .iter()
            .flat_map(|&r| {
                w[r as usize * RAW_ROW..(r as usize + 1) * RAW_ROW]
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>();
        assert_eq!(
            pack_rows(&w, 5, Some(&ids)).unwrap(),
            pack(&dense, 3).unwrap()
        );
        assert!(pack_rows(&w, 5, Some(&[5])).is_err());
        assert!(pack_rows(&w, 5, Some(&[])).is_err());
    }

    #[test]
    fn q6_to_simd16_planes() {
        const ROWS: usize = 3;
        let mut raw = vec![0u8; ROWS * RAW_ROW];
        // All four levels in each byte, varied across bytes, lanes and rows.
        let code = |b: usize, i: usize| ((b + b / BLOCKS + i + i / 4 + i / 64) & 3) as u8;
        for (b, block) in raw.chunks_exact_mut(210).enumerate() {
            let d = (b + 1) as f32 / 256.0;
            block[192..208].fill(1);
            block[208..].copy_from_slice(&f16::from_f32(d).to_le_bytes());
            for i in 0..BLOCK {
                let q = 29 + 2 * code(b, i); // biased Q6 values for -3, -1, 1, 3
                let half = i / 128;
                block[64 * half + i % 64] |= (q & 15) << (4 * (i / 64 % 2));
                block[128 + 32 * half + i % 32] |= (q >> 4) << (2 * (i / 32 % 4));
            }
        }
        let packed = pack(&raw, ROWS).unwrap();
        assert_eq!(packed.len(), ROWS * 544);
        let (words, scales) = packed.split_at(ROWS * 512);
        for b in 0..ROWS * BLOCKS {
            let scale = f32::from_le_bytes(scales[b * 4..b * 4 + 4].try_into().unwrap());
            assert_eq!(scale, (b + 1) as f32 / 256.0);
            for lane in 0..16 {
                let pos = (16 * b + lane) * 4;
                let word = u32::from_le_bytes(words[pos..pos + 4].try_into().unwrap());
                for byte in 0..4 {
                    for k in 0..4 {
                        let got = (word >> (8 * byte + 2 * k)) & 3;
                        assert_eq!(got as u8, code(b, 4 * lane + byte + 64 * k));
                    }
                }
            }
        }
    }

    #[test]
    fn fitted_scale_matches_emitted_levels() {
        let x: [f32; BLOCK] = std::array::from_fn(|i| ((i * 17 % 61) as f32 - 30.0) / 32.0);
        let mut codes = [0; 64];
        let scale = encode(&x, &mut codes).unwrap();
        let initial = 0.5 * (x.iter().map(|v| v * v).sum::<f32>() / BLOCK as f32).sqrt();
        let (mut dot, mut norm, mut before, mut after) = (0.0, 0.0, 0.0, 0.0);
        for (i, &v) in x.iter().enumerate() {
            let q = ((codes[i % 64] >> (2 * (i / 64))) & 3) as f32 * 2.0 - 3.0;
            let near = if v.abs() > 2.0 * initial { 3.0 } else { 1.0 };
            dot += q * v;
            norm += q * q;
            before += (v.abs() - initial * near).powi(2);
            after += (v - q * scale).powi(2);
        }
        assert!((scale - dot / norm).abs() < 1e-6);
        assert!(after < before);
    }

    #[test]
    fn zero_nonfinite_and_malformed() {
        let mut raw = vec![0; 2 * RAW_ROW];
        assert_eq!(pack(&raw, 2).unwrap(), vec![0; 2 * 544]);
        assert!(pack(&[], 0).is_err());
        assert!(pack(&[], usize::MAX).is_err());
        assert!(pack(&raw, 1).is_err());
        assert!(pack(&raw[..raw.len() - 1], 2).is_err());
        for d in [f16::NAN, f16::INFINITY, f16::NEG_INFINITY] {
            raw[2 * RAW_ROW - 2..].copy_from_slice(&d.to_le_bytes());
            assert!(pack(&raw, 2).is_err());
        }
    }
}
