//! Exact top-512 for the AVX2 sparse indexer. Sample a pivot from the completed
//! scores, compact the better lanes, then partition only the survivors. The
//! pivot affects work, never correctness: fall back to the full selection
//! whenever at most TOP entries beat the pivot.
use super::*;

pub(super) fn selected() -> bool {
    std::env::var_os("ISKRA_SELECT228").is_some_and(|s| s == "1")
}

pub(super) fn one(q: &[f32], pools: &[f32], len: usize) -> Vec<usize> {
    assert!(is_x86_feature_detected!("avx2"));
    let q: &Query = q.try_into().unwrap();
    let keys = pools[..len / 4 * WIDTH].as_chunks::<WIDTH>().0;
    thread_local! { static SCRATCH: std::cell::Cell<Vec<u64>> = const {std::cell::Cell::new(Vec::new())}; }
    // Nested rayon tasks may re-enter on this same worker. Take ownership
    // until the parallel score loop joins, never borrow TLS across a join.
    // The 262144-position limit bounds retained space at 512 KiB per thread.
    assert!(keys.len() <= 65536);
    let mut ranks = SCRATCH.take();
    if ranks.len() < keys.len() {
        ranks.resize(keys.len().next_power_of_two(), 0u64);
    }
    let scratch = &mut ranks[..keys.len()];
    scratch
        .par_chunks_mut(256)
        .enumerate()
        .for_each(|(j, dst)| {
            let base = j * 256;
            // SAFETY: AVX2 checked above; each destination has one visible key.
            unsafe { score_range(q, &keys[base..base + dst.len()], base, dst) };
        });
    let out = narrow(scratch, len);
    SCRATCH.set(ranks);
    out
}

pub(super) fn narrow(ranks: &mut [u64], len: usize) -> Vec<usize> {
    assert!(is_x86_feature_detected!("avx2"));
    const SAMPLE: usize = 512;
    if ranks.len() >= 8192 {
        let step = ranks.len() / SAMPLE;
        // A target of roughly 930 survivors leaves room for sampling noise.
        // Even adversarially ordered scores retain the same total ordering.
        let mut sample: [u64; SAMPLE] = std::array::from_fn(|i| ranks[i * step]);
        let (_, pivot, _) = sample.select_nth_unstable(930 / step + 1);
        let mut survivors = Vec::with_capacity(2048);
        // SAFETY: guarded at entry to one (tests guard their own calls).
        unsafe {
            compact(ranks, *pivot, &mut survivors);
        }
        if survivors.len() > TOP {
            return best_ids(&mut survivors, len);
        }
    }
    best_ids(ranks, len)
}

#[target_feature(enable = "avx2")]
unsafe fn compact(ranks: &[u64], pivot: u64, dst: &mut Vec<u64>) {
    let sign = _mm256_set1_epi64x(i64::MIN);
    let limit = _mm256_xor_si256(sign, _mm256_set1_epi64x(pivot as i64));
    let (chunks, tail) = ranks.as_chunks::<16>();
    for row in chunks {
        let mut mask = 0u32;
        for j in 0..4 {
            // SAFETY: j=0..3, four u64s starting at 4*j fit exactly.
            let x = unsafe { _mm256_loadu_si256(row.as_ptr().add(4 * j).cast()) };
            let lt = _mm256_cmpgt_epi64(limit, _mm256_xor_si256(x, sign));
            mask |= (_mm256_movemask_pd(_mm256_castsi256_pd(lt)) as u32) << (4 * j);
        }
        while mask != 0 {
            dst.push(row[mask.trailing_zeros() as usize]);
            mask &= mask - 1;
        }
    }
    for &v in tail {
        if v < pivot {
            dst.push(v);
        }
    }
}

#[cfg(test)]
mod tests228 {
    use super::*;
    #[test]
    fn qsa228_exact_cutoff_and_fallback() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        for n in [513, 8191, 8192, 16383, 16384, 65535, 65536] {
            let step = n / 512;
            for kind in 0..5 {
                let mut ranks: Vec<_> = (0..n)
                    .map(|i| {
                        let score = match kind {
                            0 => 0.,
                            1 => (i % 7) as f32,
                            // Undershoot and overshoot with deliberately biased samples.
                            2 => {
                                if i % step == 0 {
                                    1.
                                } else {
                                    0.
                                }
                            }
                            3 => {
                                if i % step == 0 {
                                    0.
                                } else {
                                    1.
                                }
                            }
                            _ => f32::from_bits((i as u32).wrapping_mul(0x9e3779b9)),
                        };
                        rank(score, i)
                    })
                    .collect();
                let len = 4 * n + 3;
                let expected = finish(ranks.clone(), len);
                assert_eq!(narrow(&mut ranks, len), expected);
            }
        }
    }

    #[test]
    fn qsa228_scratch_reuse_and_causal_rows() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let key: Vec<_> = (0..65536 * WIDTH)
            .map(|i| ((i * 59 % 137) as f32 - 68.) / 19.)
            .collect();
        let q: Query = std::array::from_fn(|i| ((i * 37 % 61) as f32 - 28.) / 14.);
        let lengths = [262144, 2052, 65537, 65538, 65539, 65540, 32771, 262143];
        for len in lengths {
            assert_eq!(one(&q, &key, len), super::super::one224(&q, &key, len));
        }
    }

    #[test]
    #[ignore = "CPU only, alternating AVX2 selection on one synthetic QSA layer"]
    fn qsa228_bench() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        use std::{hint::black_box, time::Instant};
        let mut seed = 13u32;
        let mut value = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as i32) as f32 / (1u64 << 31) as f32
        };
        let q: Vec<Query> = (0..16).map(|_| std::array::from_fn(|_| value())).collect();
        let keys: Vec<_> = (0..65536 * 128).map(|_| value()).collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(12)
            .build()
            .unwrap();
        pool.install(|| {
            for end in [65536, 262144] {
                for n in [1, 3, 16] {
                    let run = |mode| {
                        q[..n]
                            .par_iter()
                            .enumerate()
                            .map(|(i, x)| {
                                let len = end + i + 1 - n;
                                if mode == 0 {
                                    super::super::one224(&x[..], &keys, len)
                                } else {
                                    one(&x[..], &keys, len)
                                }
                            })
                            .collect::<Vec<_>>()
                    };
                    let expect = run(0);
                    assert_eq!(expect, run(1));
                    let mut samples = [[0.; 55]; 2];
                    for j in 0..55 {
                        for k in 0..2 {
                            let m = (j + k) % 2;
                            let start = Instant::now();
                            let r = black_box(run(m));
                            samples[m][j] = start.elapsed().as_secs_f64() * 1e6;
                            assert_eq!(r, expect);
                        }
                    }
                    let [a, b] = samples.map(|mut s| {
                        s.sort_by(f64::total_cmp);
                        s[27]
                    });
                    eprintln!(
                        "QSA228 threads=12 end={end} rows={n} median_us g224={a:.1} g228={b:.1}, {:.3}x",
                        a / b
                    );
                }
            }
        });
    }
}
