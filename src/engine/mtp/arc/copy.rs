//! Direct copies from the GGUF mapping into the streamed NextN cache.
//! At most 24 disjoint ranges, no staging allocation or extra thread pool.
use super::{CACHE_SIZES, EXPERTS, Routes, SELECTED, state_bytes};
use anyhow::{Context, Result, ensure};

const MAX_COPIES: usize = 3 * SELECTED;

pub(super) fn threads(value: Option<&str>) -> Result<usize> {
    let Some(value) = value else { return Ok(1) };
    let requested: usize = value
        .parse()
        .context("ISKRA_DRAFT_COPY_THREADS: требуется целое число")?;
    ensure!(
        requested <= MAX_COPIES,
        "ISKRA_DRAFT_COPY_THREADS: ожидается 0..={MAX_COPIES}"
    );
    Ok(if requested <= 1 {
        1
    } else {
        requested.min(rayon::current_num_threads())
    })
}

// Jobs are sorted by destination byte offset. Split only on boundaries
// between complete Q5_K experts. Each leaf owns its destination sub-slice;
// join waits for every write before the next Vulkan submission.
fn copy_jobs(dst: &mut [u8], base: usize, jobs: &[(usize, &[u8])], workers: usize) {
    if workers <= 1 {
        for &(offset, src) in jobs {
            let start = offset - base;
            dst[start..start + src.len()].copy_from_slice(src);
        }
        return;
    }
    let left = workers / 2;
    let cut = jobs.len() * left / workers;
    let split = jobs[cut].0;
    let (a, b) = dst.split_at_mut(split - base);
    rayon::join(
        || copy_jobs(a, base, &jobs[..cut], left),
        || copy_jobs(b, split, &jobs[cut..], workers - left),
    );
}

pub(super) fn fill<const BYTES: usize>(
    src: [&[u8]; 3],
    dst: &mut [f32],
    routes: &Routes,
    threads: usize,
) -> Result<()> {
    let mut order: [usize; SELECTED] = std::array::from_fn(|i| i);
    order.sort_unstable_by_key(|&i| routes.local[i]);
    ensure!(
        BYTES > 0
            && BYTES.is_multiple_of(4)
            && CACHE_SIZES.contains(&routes.capacity)
            && (1..=MAX_COPIES).contains(&threads)
            && src
                .iter()
                .all(|s| BYTES.checked_mul(EXPERTS) == Some(s.len()))
            && BYTES.checked_mul(3 * routes.capacity) == Some(size_of_val(dst))
            && routes.ids.iter().all(|&id| id < EXPERTS)
            && routes.local[order[SELECTED - 1]] < routes.capacity
            && order
                .windows(2)
                .all(|p| routes.local[p[0]] < routes.local[p[1]]),
        "MTP: invalid parallel expert ranges"
    );
    let mut jobs: [(usize, &[u8]); MAX_COPIES] = [(0, &[]); MAX_COPIES];
    let mut n = 0;
    for (matrix, source) in src.into_iter().enumerate() {
        for i in order {
            if routes.upload[i] {
                let start = routes.ids[i] * BYTES;
                let out = (matrix * routes.capacity + routes.local[i]) * BYTES;
                jobs[n] = (out, &source[start..start + BYTES]);
                n += 1;
            }
        }
    }
    copy_jobs(state_bytes(dst), 0, &jobs[..n], threads.min(n));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::mtp::arc::{EXPERT_BYTES, SLOT_BYTES, fill_experts};

    #[test]
    fn bounded_by_existing_pool_and_live_cache() -> Result<()> {
        for value in [None, Some("0"), Some("1")] {
            assert_eq!(threads(value)?, 1);
        }
        assert_eq!(threads(Some("24"))?, rayon::current_num_threads().min(24));
        for value in ["25", "-1", "auto"] {
            assert!(threads(Some(value)).is_err());
        }
        for capacity in CACHE_SIZES {
            let plane = capacity * EXPERT_BYTES;
            assert!(plane.is_multiple_of(256));
            assert_eq!((3 * plane) as u64, capacity as u64 * SLOT_BYTES);
        }
        Ok(())
    }

    #[test]
    fn matches_serial_bytes_including_hits_and_sparse_slots() -> Result<()> {
        let sources: [Vec<u8>; 3] = std::array::from_fn(|m| {
            (0..EXPERTS as u32)
                .flat_map(|id| [id, m as u32, 0x7f80_0001 + id, 0x8000_0000 + m as u32])
                .flat_map(u32::to_ne_bytes)
                .collect()
        });
        let src = sources.each_ref().map(Vec::as_slice);
        for capacity in CACHE_SIZES {
            for misses in 0..=SELECTED {
                let routes = Routes {
                    ids: std::array::from_fn(|i| (255 + 73 * i) % EXPERTS),
                    local: std::array::from_fn(|i| (capacity - 1 - i) * 3 % capacity),
                    upload: std::array::from_fn(|i| i < misses),
                    capacity,
                };
                let initial = vec![f32::from_bits(0xffff_abcd); capacity * 3 * 4];
                let mut expected = initial.clone();
                for (dst, source) in expected.chunks_exact_mut(capacity * 4).zip(src) {
                    fill_experts::<16>(source, dst, &routes)?;
                }
                for workers in [1, 2, 3, 5, 8, MAX_COPIES] {
                    let mut actual = initial.clone();
                    fill::<16>(src, &mut actual, &routes, workers)?;
                    assert_eq!(state_bytes(&mut actual), state_bytes(&mut expected));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn preflight_rejects_overlap_or_bad_tensor_before_any_write() {
        let mut row = Routes {
            ids: std::array::from_fn(|i| i),
            local: std::array::from_fn(|i| i),
            upload: [true; SELECTED],
            capacity: SELECTED,
        };
        let data = [0; 4 * EXPERTS];
        let src = [data.as_slice(); 3];
        let mut dst = [1.0; 3 * SELECTED];
        assert!(fill::<4>([&data, &data, &data[1..]], &mut dst, &row, 4).is_err());
        assert!(fill::<4>(src, &mut dst[1..], &row, 4).is_err());
        row.local[7] = row.local[0];
        row.upload[0] = false;
        assert!(fill::<4>(src, &mut dst, &row, 4).is_err());
        row.local[7] = SELECTED;
        assert!(fill::<4>(src, &mut dst, &row, 4).is_err());
        row.local[7] = 7;
        row.ids[7] = EXPERTS;
        assert!(fill::<4>(src, &mut dst, &row, 4).is_err());
        assert_eq!(dst, [1.0; 3 * SELECTED]);
    }
}
