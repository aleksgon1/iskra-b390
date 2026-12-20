//! Exact QSA selection for four 128-wide heads and pools of four tokens.
//! Scoring reuses each query vector for two adjacent keys. Sorting keys are
//! unsigned integers encoding descending total_cmp(score), then ascending id.
use rayon::prelude::*;
use std::arch::x86_64::*;

#[cfg(all(test, feature = "vulkan"))]
#[path = "gpu231.rs"]
mod gpu231;
#[path = "select228.rs"]
mod select228;

const TOP: usize = 512;
const WIDTH: usize = 128;
type Query = [f32; 4 * WIDTH];
type Key = [f32; WIDTH];

pub(super) fn enabled() -> bool {
    std::env::var_os("ISKRA_QSA224").is_some_and(|v| v == "1") && is_x86_feature_detected!("avx2")
}

#[inline]
fn rank(score: f32, id: usize) -> u64 {
    // Invert the ordering of positive floats. Negative encodings are
    // already in descending order. This also distinguishes +/-0 exactly.
    let bits = score.to_bits();
    let mask = ((bits as i32 >> 31) as u32) | 0x8000_0000;
    (u64::from(!(bits ^ mask)) << 32) | id as u64
}

fn finish(mut ranks: Vec<u64>, len: usize) -> Vec<usize> {
    debug_assert_eq!(ranks.len(), len / 4);
    debug_assert!(ranks.len() > TOP);
    best_ids(&mut ranks, len)
}

#[cfg(feature = "vulkan")]
pub(super) fn scores231(visible: &[f32], len: usize) -> Vec<usize> {
    thread_local! { static RANKS: std::cell::Cell<Vec<u64>> = const {std::cell::Cell::new(Vec::new())}; }
    let mut ranks = RANKS.take();
    ranks.clear();
    ranks.extend(visible.iter().enumerate().map(|(id, &x)| rank(x, id)));
    let selected = select228::narrow(&mut ranks, len);
    RANKS.set(ranks);
    selected
}

fn best_ids(ranks: &mut [u64], len: usize) -> Vec<usize> {
    debug_assert!(ranks.len() > TOP);
    // Unique keys allow the integer partition loop to compare a single
    // machine word, without any float conversions or a tie branch.
    let (best, _, _) = ranks.select_nth_unstable(TOP);
    let mut ids = [0u32; TOP];
    for (id, &key) in ids.iter_mut().zip(best.iter()) {
        *id = key as u32;
    }
    ids.sort_unstable();
    let mut out = Vec::with_capacity(4 * TOP + len % 4);
    for id in ids {
        let first = id as usize * 4;
        out.extend_from_slice(&[first, first + 1, first + 2, first + 3]);
    }
    out.extend(len / 4 * 4..len);
    out
}

pub(super) fn one(q: &[f32], pools: &[f32], len: usize) -> Vec<usize> {
    if len / 4 <= 65536 && select228::selected() {
        return select228::one(q, pools, len);
    }
    one224(q, pools, len)
}

fn one224(q: &[f32], pools: &[f32], len: usize) -> Vec<usize> {
    assert!(is_x86_feature_detected!("avx2"));
    let q: &Query = q.try_into().unwrap();
    let keys = pools[..len / 4 * WIDTH].as_chunks::<WIDTH>().0;
    let mut ranks = vec![0u64; keys.len()];
    const CHUNK: usize = 256;
    ranks
        .par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(j, dst)| {
            let base = j * CHUNK;
            // SAFETY: checked AVX2 above, the slices end at the row's cursor.
            unsafe { score_range(q, &keys[base..base + dst.len()], base, dst) };
        });
    finish(ranks, len)
}

/// Only rows with >512 visible complete pools arrive here. Every stripe
/// visits the same key range for all queries before moving to the next.
pub(super) fn batch(queries: &[&[f32]], pools: &[f32], first: usize) -> Vec<Vec<usize>> {
    assert!(is_x86_feature_detected!("avx2"));
    let qs: Vec<&Query> = queries.iter().map(|&q| q.try_into().unwrap()).collect();
    let blocks = (first + qs.len() - 1) / 4;
    let keys = pools[..blocks * WIDTH].as_chunks::<WIDTH>().0;
    let mut ranks: Vec<Vec<u64>> = (0..qs.len()).map(|j| vec![0u64; (first + j) / 4]).collect();
    const CHUNK: usize = 256;
    let mut stripes: Vec<Vec<&mut [u64]>> = (0..blocks.div_ceil(CHUNK))
        .map(|_| Vec::with_capacity(qs.len()))
        .collect();
    // A future partial stripe may be absent entirely on earlier rows.
    // Only the prefix of complete pools in that row gets a destination.
    for row in &mut ranks {
        let mut pieces = row.chunks_mut(CHUNK);
        for stripe in &mut stripes {
            stripe.push(pieces.next().unwrap_or(&mut []));
        }
    }
    stripes.into_par_iter().enumerate().for_each(|(i, stripe)| {
        let base = i * CHUNK;
        for (&q, dst) in qs.iter().zip(stripe) {
            // SAFETY: checked AVX2 above, the key slice has exactly
            // dst.len() entries, with no access to future rows' pools.
            unsafe { score_range(q, &keys[base..base + dst.len()], base, dst) };
        }
    });
    ranks
        .into_par_iter()
        .enumerate()
        .map(|(j, row)| finish(row, first + j))
        .collect()
}

#[inline]
#[target_feature(enable = "avx2")]
fn columns([a, b, c, d]: [__m256; 4]) -> [__m256; 4] {
    let lo0 = _mm256_unpacklo_ps(a, b);
    let hi0 = _mm256_unpackhi_ps(a, b);
    let lo1 = _mm256_unpacklo_ps(c, d);
    let hi1 = _mm256_unpackhi_ps(c, d);
    [
        _mm256_shuffle_ps::<0x44>(lo0, lo1),
        _mm256_shuffle_ps::<0xee>(lo0, lo1),
        _mm256_shuffle_ps::<0x44>(hi0, hi1),
        _mm256_shuffle_ps::<0xee>(hi0, hi1),
    ]
}

#[target_feature(enable = "avx2")]
fn score_range(q: &Query, keys: &[Key], base: usize, dst: &mut [u64]) {
    assert_eq!(keys.len(), dst.len());
    let scale = (WIDTH as f32).sqrt().recip();
    for (j, ([x, y], out)) in keys
        .as_chunks::<2>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<2>().0)
        .enumerate()
    {
        let mut a = [_mm256_setzero_ps(); 4];
        let mut b = [_mm256_setzero_ps(); 4];
        for i in (0..WIDTH).step_by(8) {
            // SAFETY: each unaligned vector is inside its fixed-size
            // array. Max offsets are 120 and 504 for 8-float loads.
            unsafe {
                let k0 = _mm256_loadu_ps(x.as_ptr().add(i));
                let k1 = _mm256_loadu_ps(y.as_ptr().add(i));
                for h in 0..4 {
                    let v = _mm256_loadu_ps(q.as_ptr().add(h * WIDTH + i));
                    // index_dot has separate multiply and add. Do not fuse.
                    a[h] = _mm256_add_ps(a[h], _mm256_mul_ps(k0, v));
                    b[h] = _mm256_add_ps(b[h], _mm256_mul_ps(k1, v));
                }
            }
        }
        // Each lane holds one key/head pair, so the exact summation
        // order of index_dot (0..7) is preserved for all eight dots.
        let a = columns(a);
        let b = columns(b);
        let mut acc = _mm256_set1_ps(-0.0);
        for h in 0..4 {
            acc = _mm256_add_ps(acc, _mm256_permute2f128_ps::<0x20>(a[h], b[h]));
        }
        for h in 0..4 {
            acc = _mm256_add_ps(acc, _mm256_permute2f128_ps::<0x31>(a[h], b[h]));
        }
        let mut sums = [0f32; 8];
        // SAFETY: sums has space for exactly eight f32 values.
        unsafe { _mm256_storeu_ps(sums.as_mut_ptr(), acc) };
        for (h, value) in out.iter_mut().enumerate() {
            let score = sums[4 * h..4 * h + 4]
                .iter()
                .map(|&x| x.max(0.) * scale)
                .sum::<f32>();
            *value = rank(score, base + 2 * j + h);
        }
    }
    if keys.len() % 2 != 0 {
        let i = keys.len() - 1;
        let score = q
            .chunks_exact(WIDTH)
            .map(|h| super::index_dot(h, &keys[i]).max(0.) * scale)
            .sum();
        dst[i] = rank(score, base + i);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{index_dot, select_control};
    use super::*;

    fn fixture(n: usize, pools: usize, tied: bool) -> (Vec<Query>, Vec<f32>) {
        let mut state = 0x6e18_753bu32;
        let mut value = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as i32 as f32) * (1. / 2147483648.0)
        };
        let qs = (0..n).map(|_| std::array::from_fn(|_| value())).collect();
        let mut keys = Vec::with_capacity(WIDTH * pools);
        for i in 0..pools {
            if tied && i >= 7 {
                let begin = (i % 7) * WIDTH;
                keys.extend_from_within(begin..begin + WIDTH);
            } else {
                keys.extend((0..WIDTH).map(|_| value()));
            }
        }
        (qs, keys)
    }

    fn rows(qs: &[&[f32]], keys: &[f32], first: usize, fast: bool) -> Vec<Vec<usize>> {
        qs.par_iter()
            .enumerate()
            .map(|(j, q)| {
                let len = first + j;
                let visible = &keys[..len / 4 * WIDTH];
                if fast {
                    one(q, visible, len)
                } else {
                    select_control(q, visible, WIDTH, 4, TOP, len)
                }
            })
            .collect()
    }

    #[test]
    fn qsa224_total_order_and_ties() {
        let scores = [
            f32::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            0.0,
            f32::from_bits(1),
            4.0,
            4.0,
            1e30,
            f32::INFINITY,
            f32::from_bits(0x7fc00001),
            f32::from_bits(0xffc00001),
        ];
        for (i, x) in scores.iter().enumerate() {
            for (j, y) in scores.iter().enumerate() {
                assert_eq!(
                    rank(*x, i).cmp(&rank(*y, j)),
                    y.total_cmp(x).then(i.cmp(&j))
                );
            }
        }
        let ranks = (0..65536).map(|i| rank(0., i)).collect();
        let expected: Vec<_> = (0..2048).chain(262144..262147).collect();
        assert_eq!(finish(ranks, 262147), expected);
    }

    #[test]
    fn qsa224_score_bits_and_causal_ids() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        for tied in [false, true] {
            let (q, k) = fixture(16, 16384, tied);
            let refs: Vec<_> = q.iter().map(|x| &x[..]).collect();
            let keys = k[..1025 * WIDTH].as_chunks::<WIDTH>().0;
            for row in &q[..3] {
                let mut ranks = vec![0u64; keys.len()];
                // SAFETY: all AVX2 calls in this test are guarded above.
                unsafe { score_range(row, keys, 8191, &mut ranks) };
                let scale = (WIDTH as f32).sqrt().recip();
                for (i, key) in keys.iter().enumerate() {
                    let score = row
                        .chunks_exact(WIDTH)
                        .map(|h| index_dot(h, key).max(0.) * scale)
                        .sum();
                    assert_eq!(ranks[i], rank(score, 8191 + i), "block {i}");
                }
            }
            for (first, n) in [
                (2052, 1),
                (2053, 2),
                (3069, 16),
                (4091, 8),
                (65491, 3),
                (65521, 16),
            ] {
                let qs = &refs[..n];
                let expected = rows(qs, &k, first, false);
                assert_eq!(rows(qs, &k, first, true), expected);
                assert_eq!(batch(qs, &k, first), expected);
            }
        }
    }

    #[test]
    #[ignore = "CPU only, synthetic index selection, one layer per measurement"]
    fn qsa224_bench() {
        use std::{hint::black_box, time::Instant};
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        for tied in [false, true] {
            let (q, k) = fixture(16, 65536, tied);
            let refs: Vec<_> = q.iter().map(|x| &x[..]).collect();
            for end in [65536, 262144] {
                let keys = &k[..end / 4 * WIDTH];
                for n in [1, 3, 16] {
                    let first = end + 1 - n;
                    let qs = &refs[..n];
                    let run = |mode| match mode {
                        0 => rows(qs, keys, first, false),
                        1 => rows(qs, keys, first, true),
                        _ => batch(qs, keys, first),
                    };
                    let expected = run(0);
                    for mode in 1..3 {
                        assert_eq!(run(mode), expected);
                    }
                    let mut samples = [[0f64; 9]; 3];
                    for round in 0..9 {
                        for offset in 0..3 {
                            let mode = (round + offset) % 3;
                            let start = Instant::now();
                            let result = black_box(run(mode));
                            samples[mode][round] = start.elapsed().as_secs_f64() * 1e3;
                            assert_eq!(result, expected);
                        }
                    }
                    let [control, fast, shared] = samples.map(|mut v| {
                        v.sort_unstable_by(f64::total_cmp);
                        v[4]
                    });
                    eprintln!(
                        "QSA224 one_layer threads={} end={end} n={n} tied={tied} median_ms control={control:.3} rows={fast:.3} shared={shared:.3} rows_speedup={:.3} shared_speedup={:.3}",
                        rayon::current_num_threads(),
                        control / fast,
                        control / shared
                    );
                }
            }
        }
    }
}
