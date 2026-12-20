//! Qwen4 IQ4_XS expert rows. Keep every raw GGUF bit, move the eight
//! headers to a 64-byte prefix so each SIMD16 payload starts on a line.
use super::{Format, Matrix};
use anyhow::{Context, Result, ensure};
use std::sync::Arc;

const BLOCKS: usize = 8;
const HEADER: usize = 8;
const DATA: usize = 128;
const ROW: usize = BLOCKS * (HEADER + DATA);

pub(super) fn pack(src: &[u8], dst: &mut [u8]) -> Result<()> {
    ensure!(
        !src.is_empty() && src.len() == dst.len() && src.len().is_multiple_of(ROW),
        "invalid IQ4_XS rows"
    );
    for (raw, out) in src.chunks_exact(ROW).zip(dst.chunks_exact_mut(ROW)) {
        // Keep writes sequential even on a write-combined UMA mapping.
        for b in 0..BLOCKS {
            let from = b * (HEADER + DATA);
            out[b * HEADER..][..HEADER].copy_from_slice(&raw[from..][..HEADER]);
        }
        for b in 0..BLOCKS {
            let from = b * (HEADER + DATA) + HEADER;
            let to = BLOCKS * HEADER + b * DATA;
            out[to..][..DATA].copy_from_slice(&raw[from..][..DATA]);
        }
    }
    Ok(())
}

impl Matrix {
    pub(crate) fn is_iq_aligned(&self) -> bool {
        self.format == Format::AlignedIq4Xs
    }

    /// A live upload may stop before layer 40. Before any graph or queue
    /// references these matrices, restore the ordinary layout from GGUF.
    pub(crate) fn restore_iq(&mut self, src: &[u8]) -> Result<()> {
        ensure!(
            self.is_iq_aligned()
                && self.cols == 2048
                && src.len() == self.format.bytes(self.rows, self.cols)?
                && src.len() == self.weights.bytes,
            "invalid IQ4_XS rollback"
        );
        let dst = Arc::get_mut(&mut self.weights).context("shared IQ4_XS upload")?;
        // SAFETY: exclusive allocation, no work in flight. Its full mapped
        // size equals the read-only GGUF slice length, checked above.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.mapped, src.len()) };
        self.format = Format::Iq4Xs;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_offsets_recover_every_word_across_experts() -> Result<()> {
        let rows = 2 * 512 + 3;
        let len = Format::Iq4Xs.bytes(rows, 2048)?;
        assert_eq!(len, Format::AlignedIq4Xs.bytes(rows, 2048)?);
        let src: Vec<u8> = (0..(len / 4) as u32).flat_map(u32::to_le_bytes).collect();
        let mut dst = vec![0xaa; len + 2];
        pack(&src, &mut dst[1..=len])?;
        assert_eq!((dst[0], dst[len + 1]), (0xaa, 0xaa));
        let packed = &dst[1..=len];
        for row in 0..rows {
            let start = row * 272;
            for block in 0..8 {
                let original = (start + block * 34) * 4;
                let header = (start + block * 2) * 4;
                let payload = (start + 16 + block * 32) * 4;
                assert_eq!(payload % 64, 0);
                assert_eq!(packed[header..][..8], src[original..][..8]);
                assert_eq!(packed[payload..][..128], src[original + 8..][..128]);
            }
        }
        Ok(())
    }

    #[test]
    fn invalid_lengths_leave_the_destination_untouched() {
        let src = [1; ROW];
        let mut dst = [2; ROW];
        assert!(pack(&[], &mut []).is_err());
        assert!(pack(&src[..ROW - 1], &mut dst[..ROW - 1]).is_err());
        assert!(pack(&src, &mut dst[..ROW - 1]).is_err());
        assert_eq!(dst, [2; ROW]);
    }

    #[test]
    #[ignore = "requires Arc B390 and the aligned Rust shaders"]
    fn aligned_single_pair_and_rollback_match_gguf() -> Result<()> {
        use super::super::{Gpu, fixture};
        let gpu = Gpu::new(16)?;
        let rows = 8 * 512;
        let (g, x) = fixture(Format::Iq4Xs, rows, 2048)?;
        let mut u = g.clone();
        u.rotate_left(136 * 11);
        let (d, _) = fixture(Format::Q4K, 8 * 2048, 512)?;
        let down = gpu.upload(&d, 8 * 2048, 512, Format::Q4K)?;
        let gate = gpu.upload(&g, rows, 2048, Format::Iq4Xs)?;
        let up = gpu.upload(&u, rows, 2048, Format::Iq4Xs)?;
        let mut a = gpu.upload(&g, rows, 2048, Format::AlignedIq4Xs)?;
        let mut b = gpu.upload(&u, rows, 2048, Format::AlignedIq4Xs)?;
        let x: Vec<_> = x.iter().chain(x.iter().rev()).map(|v| v * 0.007).collect();
        let ids: Vec<usize> = (0..8).chain((0..8).rev()).collect();
        let compute = |g: &Matrix, u: &Matrix, n: usize| -> Result<Vec<u32>> {
            let mut y = vec![f32::NAN; n * 2048];
            let len = y.len();
            gpu.moe(
                g,
                u,
                &down,
                &x[..len],
                &ids[..n * 8],
                &[0.125; 16][..n * 8],
                &mut y,
            )?;
            ensure!(y.iter().all(|v| v.is_finite()));
            Ok(y.into_iter().map(f32::to_bits).collect())
        };
        assert!(compute(&gate, &b, 1).is_err());
        assert!(compute(&a, &up, 2).is_err());
        for n in [1, 2] {
            assert_eq!(compute(&gate, &up, n)?, compute(&a, &b, n)?);
        }
        assert!(a.restore_iq(&g[..g.len() - 1]).is_err());
        a.restore_iq(&g)?;
        b.restore_iq(&u)?;
        assert!(!a.is_iq_aligned() && !b.is_iq_aligned());
        assert_eq!(compute(&gate, &up, 2)?, compute(&a, &b, 2)?);
        Ok(())
    }
}
