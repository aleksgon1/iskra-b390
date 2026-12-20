//! AVX2 QSA scoring. The query and pooled-key layouts are unchanged.
use rayon::prelude::*;
use std::arch::x86_64::*;

type Query = [f32; 4 * 128];
type Key = [f32; 128];
type Score = (f32, u32);

/// The caller has removed all rows where select would return the full prefix.
pub(super) fn select(
    queries: &[&[f32]],
    pools: &[f32],
    pool: usize,
    top: usize,
    first_len: usize,
) -> Vec<Vec<usize>> {
    assert!(is_x86_feature_detected!("avx2"));
    let qs: Vec<&Query> = queries.iter().map(|&q| q.try_into().unwrap()).collect();
    let blocks = (first_len + qs.len() - 1) / pool;
    assert!(blocks <= u32::MAX as usize);
    let keys = pools[..blocks * 128].as_chunks::<128>().0;
    let scale = 128f32.sqrt().recip();
    // Use one contiguous allocation per row for the final partition. Each
    // worker gets a disjoint stripe of every row, so all pairs of queries
    // reuse the same <=128 KiB window of keys before the worker moves on.
    let mut scores: Vec<Vec<Score>> = (0..qs.len())
        .map(|j| vec![(0.0, 0); (first_len + j) / pool])
        .collect();
    let width = blocks.div_ceil(32).clamp(16, 256).next_power_of_two();
    let mut jobs: Vec<Vec<&mut [Score]>> = (0..blocks.div_ceil(width))
        .map(|_| Vec::with_capacity(qs.len()))
        .collect();
    for row in &mut scores {
        let mut chunks = row.chunks_mut(width);
        for job in &mut jobs {
            job.push(chunks.next().unwrap_or(&mut []));
        }
    }
    jobs.into_par_iter().enumerate().for_each(|(i, mut rows)| {
        let start = i * width;
        // SAFETY: AVX2 checked above. Only complete visible pools have
        // storage in each row. A future key is never passed to that dot.
        unsafe { stripe(&qs, &keys[start..], &mut rows, start, scale) };
    });

    scores
        .into_par_iter()
        .enumerate()
        .map(|(j, mut row)| {
            let len = first_len + j;
            row.select_nth_unstable_by(top, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            row.truncate(top);
            row.sort_unstable_by_key(|s| s.1);
            let mut tokens = Vec::with_capacity(top * pool + len % pool);
            for (_, index) in row {
                let start = index as usize * pool;
                tokens.extend(start..start + pool);
            }
            tokens.extend(len / pool * pool..len);
            tokens
        })
        .collect()
}

#[target_feature(enable = "avx2")]
fn stripe(qs: &[&Query], keys: &[Key], rows: &mut [&mut [Score]], start: usize, scale: f32) {
    let mut row = 0;
    while row + 1 < rows.len() {
        let [a, b] = rows[row..].first_chunk_mut::<2>().unwrap();
        let common = a.len();
        for (i, (sa, sb)) in a.iter_mut().zip(b.iter_mut()).enumerate() {
            let k = &keys[i];
            let [x, y] = pair(qs[row], qs[row + 1], k, k, scale);
            *sa = (x, (start + i) as u32);
            *sb = (y, (start + i) as u32);
        }
        // Only the later row may have just completed another pool.
        if common < b.len() {
            let k = &keys[common];
            let q = qs[row + 1];
            b[common] = (pair(q, q, k, k, scale)[0], (start + common) as u32);
        }
        row += 2;
    }
    if row < rows.len() {
        // For an odd final query reuse Q across two successive keys.
        let q = qs[row];
        let out = &mut *rows[row];
        let mut i = 0;
        while i + 1 < out.len() {
            let [x, y] = pair(q, q, &keys[i], &keys[i + 1], scale);
            out[i] = (x, (start + i) as u32);
            out[i + 1] = (y, (start + i + 1) as u32);
            i += 2;
        }
        if i < out.len() {
            out[i] = (pair(q, q, &keys[i], &keys[i], scale)[0], (start + i) as u32);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn transpose(a: __m256, b: __m256, c: __m256, d: __m256) -> [__m256; 4] {
    let x = _mm256_unpacklo_ps(a, b);
    let y = _mm256_unpackhi_ps(a, b);
    let z = _mm256_unpacklo_ps(c, d);
    let w = _mm256_unpackhi_ps(c, d);
    [
        _mm256_shuffle_ps::<0x44>(x, z),
        _mm256_shuffle_ps::<0xee>(x, z),
        _mm256_shuffle_ps::<0x44>(y, w),
        _mm256_shuffle_ps::<0xee>(y, w),
    ]
}

/// Common case: ka and kb are the same key. Eight independent dot products
/// keep the original index_dot lane order, including separate mul and add.
#[inline]
#[target_feature(enable = "avx2")]
fn pair(a: &Query, b: &Query, ka: &Key, kb: &Key, scale: f32) -> [f32; 2] {
    let mut acc = [_mm256_setzero_ps(); 8];
    for i in (0..128).step_by(8) {
        // SAFETY: all loads contain exactly eight floats. The last offset
        // is 120 for the key and 3*128+120 for a query, alignment arbitrary.
        unsafe {
            let x = _mm256_loadu_ps(ka.as_ptr().add(i));
            let y = _mm256_loadu_ps(kb.as_ptr().add(i));
            for h in 0..4 {
                let qa = _mm256_loadu_ps(a.as_ptr().add(h * 128 + i));
                let qb = _mm256_loadu_ps(b.as_ptr().add(h * 128 + i));
                acc[h] = _mm256_add_ps(acc[h], _mm256_mul_ps(qa, x));
                acc[h + 4] = _mm256_add_ps(acc[h + 4], _mm256_mul_ps(qb, y));
            }
        }
    }
    // Transpose so additions run in lane order 0..7 for all heads.
    let lo = transpose(acc[0], acc[1], acc[2], acc[3]);
    let hi = transpose(acc[4], acc[5], acc[6], acc[7]);
    let mut sum = _mm256_set1_ps(-0.0);
    for i in 0..4 {
        sum = _mm256_add_ps(sum, _mm256_permute2f128_ps::<0x20>(lo[i], hi[i]));
    }
    for i in 0..4 {
        sum = _mm256_add_ps(sum, _mm256_permute2f128_ps::<0x31>(lo[i], hi[i]));
    }
    let mut dots = [0.0; 8];
    // SAFETY: dots has space for all eight floats.
    unsafe { _mm256_storeu_ps(dots.as_mut_ptr(), sum) };
    let finish = |s: &[f32]| s.iter().map(|&v| v.max(0.0) * scale).sum::<f32>();
    [finish(&dots[..4]), finish(&dots[4..])]
}

#[cfg(test)]
mod tests {
    use super::super::index_dot;
    use super::*;

    #[test]
    fn qsa_batch_score_bits_match_index_dot() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let scale = 128f32.sqrt().recip();
        let old = |q: &Query, k: &Key| {
            q.chunks_exact(128)
                .map(|h| index_dot(h, k).max(0.) * scale)
                .sum::<f32>()
                .to_bits()
        };
        let mut state = 0x91b4_7235u32;
        let mut sample = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let exp = 119 + (state >> 25) % 16;
            f32::from_bits((state & 0x807f_ffff) | (exp << 23))
        };
        for _ in 0..257 {
            let a: Query = std::array::from_fn(|_| sample());
            let b: Query = std::array::from_fn(|_| sample());
            let x: Key = std::array::from_fn(|_| sample());
            let y: Key = std::array::from_fn(|_| sample());
            // SAFETY: AVX2 checked above. Test both shared K and shared Q.
            let same_k = unsafe { pair(&a, &b, &x, &x, scale) };
            let same_q = unsafe { pair(&a, &a, &x, &y, scale) };
            assert_eq!(same_k.map(f32::to_bits), [old(&a, &x), old(&b, &x)]);
            assert_eq!(same_q.map(f32::to_bits), [old(&a, &x), old(&a, &y)]);
        }
    }
}
