//! Ordinary prefill for a streamed prefix. Keep the CPU router and the
//! resident Vulkan MoE arithmetic, changing only the physical weight slots.
use super::{Format, GgufFile, Gpu, Matrix, Offload, Relaxed, TensorInfo};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

const HIDDEN: usize = 2048;
const INNER: usize = 512;
const EXPERTS: usize = 256;
const TOP: usize = 8;
const ROWS: usize = 4;

// Assign consecutive slots in order of first use. The second vector keeps
// every original (token, rank) position, including cross-token duplicates.
fn compact(ids: &[usize]) -> Result<(Vec<usize>, Vec<usize>)> {
    ensure!((TOP..=ROWS * TOP).contains(&ids.len()) && ids.len().is_multiple_of(TOP));
    let mut slots = [usize::MAX; EXPERTS];
    let mut selected = Vec::with_capacity(ids.len());
    let mut routes = Vec::with_capacity(ids.len());
    for &id in ids {
        let slot = slots.get_mut(id).context("invalid streamed expert id")?;
        if *slot == usize::MAX {
            *slot = selected.len();
            selected.push(id);
        }
        routes.push(*slot);
    }
    ensure!(selected.len() >= TOP, "invalid top-8 selection");
    Ok((selected, routes))
}

fn gather(src: &[u8], selected: &[usize], dst: &mut [u8]) -> Result<()> {
    let stride = src.len() / EXPERTS;
    ensure!(
        stride > 0
            && src.len() == EXPERTS * stride
            && selected.len() <= ROWS * TOP
            && selected.iter().all(|&id| id < EXPERTS)
            && dst.len() == selected.len() * stride
    );
    dst.par_chunks_exact_mut(stride)
        .zip(selected.par_iter())
        .for_each(|(to, &id)| to.copy_from_slice(&src[id * stride..(id + 1) * stride]));
    Ok(())
}

impl Offload {
    pub(super) fn stream_prompt_experts(
        &self,
        file: &GgufFile,
        il: usize,
        x: &[f32],
        ids: &[usize],
        coeffs: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let paired = Gpu::moe_paired(ids)?;
        ensure!(
            x.len() == ids.len() / TOP * HIDDEN
                && out.len() == x.len()
                && coeffs.len() == ids.len()
                && coeffs.iter().all(|v| v.is_finite()),
            "invalid streamed MoE batch"
        );
        let tensor = |part: &str| {
            file.tensor(&format!("blk.{il}.ffn_{part}_exps.weight"))
                .context("missing streamed expert weights")
        };
        let (gate, up, down) = (tensor("gate")?, tensor("up")?, tensor("down")?);
        // IQ4_XS gate + up = 34 MiB, Q4_K down = 18 MiB at 32 unique
        // experts. Reuse one 18 MiB staging allocation, upload serially.
        let mut staging = Vec::with_capacity(ROWS * TOP * HIDDEN * INNER / 256 * 144);
        for (j, chunk) in ids.chunks(ROWS * TOP).enumerate() {
            let (selected, routes) = compact(chunk)?;
            let mut upload = |t: &TensorInfo, cols, rows, format| -> Result<Matrix> {
                ensure!(
                    t.n_dims == 3
                        && t.ne[2] == EXPERTS as u64
                        && t.n_cols() == cols
                        && t.n_rows() == EXPERTS * rows
                        && Format::try_from(t.ty)? == format,
                    "unexpected streamed MoE tensor {}",
                    t.name
                );
                let stride = t.ty.row_bytes(cols).context("invalid expert row")? * rows;
                let data = file.tensor_data(t);
                ensure!(data.len() == stride * EXPERTS);
                staging.resize(selected.len() * stride, 0);
                gather(data, &selected, &mut staging)?;
                #[cfg(windows)]
                super::release_file_pages(data);
                self.device
                    .upload(&staging, selected.len() * rows, cols, format)
            };
            let g = upload(gate, HIDDEN, INNER, Format::Iq4Xs)?;
            let u = upload(up, HIDDEN, INNER, Format::Iq4Xs)?;
            let d = upload(down, INNER, HIDDEN, Format::Q4K)?;
            let base = j * ROWS;
            let range = base * HIDDEN..(base + chunk.len() / TOP) * HIDDEN;
            self.device.moe_dispatch(
                &g,
                &u,
                &d,
                &x[range.clone()],
                &routes,
                &coeffs[base * TOP..base * TOP + chunk.len()],
                &mut out[range],
                Some(paired),
            )?;
            self.dispatched[2].fetch_add(1, Relaxed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_preserves_ranks_repeated_experts_and_short_tail() {
        let ids = [255, 2, 3, 4, 5, 6, 7, 8, 2, 11, 12, 6, 4, 9, 8, 5];
        let (selected, routes) = compact(&ids).unwrap();
        assert_eq!(selected, [255, 2, 3, 4, 5, 6, 7, 8, 11, 12, 9]);
        assert_eq!(routes, [0, 1, 2, 3, 4, 5, 6, 7, 1, 8, 9, 5, 3, 10, 7, 4]);
        let src: Vec<_> = (0..=255u8).flat_map(|v| [v, !v, v]).collect();
        let mut dst = vec![0; selected.len() * 3];
        gather(&src, &selected, &mut dst).unwrap();
        for (&slot, id) in routes.iter().zip(ids) {
            assert_eq!(&dst[3 * slot..3 * slot + 3], &src[3 * id..3 * id + 3]);
        }
        let full: Vec<_> = (0..5 * TOP).collect();
        let mut chunks = full.chunks(ROWS * TOP);
        assert_eq!(compact(chunks.next().unwrap()).unwrap().0.len(), 32);
        assert_eq!(compact(chunks.next().unwrap()).unwrap().0.len(), 8);
    }

    #[test]
    fn invalid_routes_and_truncated_weights_are_rejected() {
        assert!(compact(&[]).is_err());
        assert!(compact(&[0; TOP]).is_err());
        assert!(compact(&[0, 1, 2, 3, 4, 5, 6, 256]).is_err());
        assert!(compact(&(0..33).collect::<Vec<_>>()).is_err());
        assert!(gather(&[0; 255], &[0], &mut [0]).is_err());
        assert!(gather(&[0; 256], &[256], &mut [0]).is_err());
        assert!(gather(&[0; 256], &[255], &mut []).is_err());
    }
}
