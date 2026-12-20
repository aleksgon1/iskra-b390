//! QSA selection and a stress check with fully allocated synthetic history.
//! This is deliberately separate from a language or long-document benchmark.
use super::*;
use anyhow::{Result, ensure};
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
mod fast224;
#[cfg(target_arch = "x86_64")]
mod paired;

#[cfg(feature = "vulkan")]
pub(super) fn scores231(scores: &[f32], len: usize) -> Vec<usize> {
    assert!(len / 4 > 512 && len / 4 <= scores.len());
    let visible = &scores[..len / 4];
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return fast224::scores231(visible, len);
    }
    let mut ids: Vec<_> = (0..visible.len()).collect();
    let (top, _, _) = ids.select_nth_unstable_by(512, |&a, &b| {
        visible[b].total_cmp(&visible[a]).then(a.cmp(&b))
    });
    top.sort_unstable();
    top.iter()
        .flat_map(|i| 4 * i..4 * i + 4)
        .chain(visible.len() * 4..len)
        .collect()
}

#[inline]
fn index_dot(q: &[f32], k: &[f32]) -> f32 {
    if q.len() == 128 {
        let a: &[f32; 128] = q.try_into().unwrap();
        let b: &[f32; 128] = k.try_into().unwrap();
        let mut acc = [0f32; 8];
        for i in (0..128).step_by(8) {
            for j in 0..8 {
                acc[j] += a[i + j] * b[i + j];
            }
        }
        acc.into_iter().sum()
    } else {
        q.iter().zip(k).map(|(&x, &y)| x * y).sum()
    }
}

/// Each complete block gets one score. The partial last block is always
/// visible. Break score ties by position before enumerating tokens in order.
pub(super) fn select(
    q: &[f32],
    pools: &[f32],
    dim: usize,
    pool: usize,
    top: usize,
    len: usize,
) -> Vec<usize> {
    let blocks = len / pool;
    if blocks <= top {
        return (0..len).collect();
    }
    #[cfg(target_arch = "x86_64")]
    if dim == 128
        && pool == 4
        && top == 512
        && q.len() == 512
        && blocks <= u32::MAX as usize
        && fast224::enabled()
    {
        return fast224::one(q, pools, len);
    }
    select_control(q, pools, dim, pool, top, len)
}

fn select_control(
    q: &[f32],
    pools: &[f32],
    dim: usize,
    pool: usize,
    top: usize,
    len: usize,
) -> Vec<usize> {
    let blocks = len / pool;
    if blocks <= top {
        return (0..len).collect();
    }
    let scale = (dim as f32).sqrt().recip();
    let mut scores: Vec<_> = pools[..blocks * dim]
        .par_chunks_exact(dim)
        .with_min_len(256)
        .enumerate()
        .map(|(i, k)| {
            let s: f32 = q
                .chunks_exact(dim)
                .map(|h| index_dot(h, k).max(0.) * scale)
                .sum();
            (s, i)
        })
        .collect();
    scores.select_nth_unstable_by(top, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scores.truncate(top);
    scores.sort_unstable_by_key(|s| s.1);
    let mut tokens = Vec::with_capacity(top * pool + len % pool);
    for (_, i) in scores {
        tokens.extend(i * pool..(i + 1) * pool);
    }
    tokens.extend(blocks * pool..len);
    tokens
}

/// Batched equivalent of select. Row j can see exactly first_len+j positions,
/// even if the serial index update has already completed additional pools.
/// A query may be omitted (empty) only for rows that can see every position.
pub(super) fn select_batch(
    queries: &[&[f32]],
    pools: &[f32],
    dim: usize,
    pool: usize,
    top: usize,
    first_len: usize,
) -> Vec<Vec<usize>> {
    #[cfg(target_arch = "x86_64")]
    if dim == 128 && queries.len() >= 2 && is_x86_feature_detected!("avx2") {
        let skip = (0..queries.len())
            .take_while(|&j| (first_len + j) / pool <= top)
            .count();
        let active = &queries[skip..];
        if active.len() >= 2 && active.iter().all(|q| q.len() == 512) {
            let mut result = Vec::with_capacity(queries.len());
            result.extend((0..skip).map(|j| (0..first_len + j).collect::<Vec<_>>()));
            if pool == 4
                && top == 512
                && (first_len + queries.len() - 1) / pool <= u32::MAX as usize
                && fast224::enabled()
            {
                result.extend(fast224::batch(active, pools, first_len + skip));
                return result;
            }
            result.extend(paired::select(active, pools, pool, top, first_len + skip));
            return result;
        }
    }
    queries
        .iter()
        .enumerate()
        .map(|(j, q)| select(q, pools, dim, pool, top, first_len + j))
        .collect()
}

impl Qwen4Exec {
    pub fn check_context(&mut self) -> Result<serde_json::Value> {
        let len = self.max_ctx;
        #[cfg(feature = "vulkan")]
        self.prepare_draft_memory(len);
        let (d, p, top) = (self.idx_dim, self.kpool, self.idx_top_k);
        ensure!(
            p > 0
                && d > 0
                && top > 0
                && self.idx_heads > 0
                && len >= 2 * top + 2 * p
                && len <= 524288,
            "Для этой проверки нужны индексатор и окно от {} до 524288",
            2 * top + 2 * p
        );
        let layers: Vec<_> = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| matches!(l.mixer, Mixer::Full { idx: Some(_), .. }).then_some(i))
            .collect();
        ensure!(layers.len() == 10, "Ожидались 10 слоёв QSA");
        let start = Instant::now();
        let prefix = len - 1;
        let marker = (prefix / p - 3) * p + 1;
        let block = marker / p;
        self.reset();
        self.st.toks.resize(prefix, 42);
        self.st.rope_pos = (0..prefix).map(|i| [i as i32; 3]).collect();
        for &i in &layers {
            self.st.kv_k[i].synthetic_prefix(prefix, marker, 127.);
            self.st.kv_v[i].synthetic_prefix(prefix, marker, 63.5);
            self.st.idx_k[i].resize((prefix % p) * d, 0.);
            self.st.idx_p[i].resize((prefix / p) * d, 0.);
            self.st.idx_p[i][block * d] = 1.;
        }
        let fill = start.elapsed().as_secs_f64();
        let mut q = vec![0.; d * self.idx_heads];
        q[0] = 1.;
        let i = layers[0];
        let t = Instant::now();
        let selected = select(&q, &self.st.idx_p[i], d, p, top / p, prefix);
        let search = t.elapsed().as_secs_f64();
        ensure!(
            selected.len() == top / p * p + prefix % p
                && selected.contains(&marker)
                && selected.windows(2).all(|w| w[0] < w[1])
                && selected.last().copied().unwrap() < prefix,
            "Ошибочный выбор QSA"
        );
        let probe = crate::kv::attention(
            &[1.; 4096],
            &selected,
            &self.st.kv_k[i],
            &self.st.kv_v[i],
            2,
            256,
        );
        ensure!(
            probe.iter().all(|&v| v == 63.5),
            "Потеря контрольного значения KV"
        );
        let t = Instant::now();
        self.eval(42, true)?;
        let step = t.elapsed().as_secs_f64();
        ensure!(
            self.history().len() == len && self.logits.iter().all(|x| x.is_finite()),
            "Ошибка на последней позиции"
        );
        ensure!(
            self.eval(42, true).is_err() && self.history().len() == len,
            "Окно не ограничено"
        );
        Ok(
            serde_json::json!({"test":"synthetic_kv_full_model_final_step","ctx":len,"synthetic_positions":prefix,
            "layers":self.layers.len(),"kv_layers":layers.len(),"kv_payload_mib":len*1088*layers.len()/1048576,
            "index_payload_mib":len/p*d*4*layers.len()/1048576,"index_heads":self.idx_heads,"index_dim":d,"pool":p,
            "top_k":top,"selected":selected.len(),"marker":marker,"probe_ok":true,"finite_logits":self.logits.len(),
            "fill_s":fill,"selection_s":search,"one_step_s":step,"gpu":self.gpu_metrics(),"threads":rayon::current_num_threads()}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic(n: usize, max_len: usize) -> (Vec<[f32; 512]>, Vec<f32>) {
        let mut state = 0x5291_68fdu32;
        let mut sample = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as i32 as f32 / 2147483648.0
        };
        let q = (0..n).map(|_| std::array::from_fn(|_| sample())).collect();
        let k = (0..max_len / 4 * 128).map(|_| sample()).collect();
        (q, k)
    }

    #[test]
    fn qsa_batch_causal_lengths_ties_and_shapes() {
        let (queries, mut keys) = synthetic(16, 2184);
        let check = |keys: &[f32], first_len: usize, n: usize| {
            let qs: Vec<_> = queries[..n]
                .iter()
                .enumerate()
                .map(|(j, q)| {
                    if (first_len + j) / 4 <= 512 {
                        &[][..]
                    } else {
                        &q[..]
                    }
                })
                .collect();
            let selected = select_batch(&qs, keys, 128, 4, 512, first_len);
            assert_eq!(selected.len(), n);
            for (j, row) in selected.iter().enumerate() {
                let len = first_len + j;
                // The reference has no physical access to future pools.
                let old = select(qs[j], &keys[..len / 4 * 128], 128, 4, 512, len);
                assert_eq!(row, &old, "first={first_len} n={n} row={j}");
            }
        };
        for (first, n) in [
            (2017, 16),
            (2042, 11),
            (2047, 16),
            (2048, 7),
            (2049, 16),
            (2050, 16),
            (2051, 3),
            (2052, 1),
            (2053, 2),
            (2067, 5),
            (2097, 16),
            (2179, 3), // pool 545 starts a fresh stripe in the second row
        ] {
            check(&keys, first, n);
        }
        keys.fill(0.0);
        check(&keys, 2052, 15);
        // A newly completed high-scoring key must not displace the oldest
        // tied keys in rows that ended before that pool was complete.
        for b in 513..528 {
            keys[b * 128] = if b % 2 == 0 { 1e6 } else { -1e6 };
        }
        check(&keys, 2052, 16);
        let qs: [&[f32]; 3] = [&[1., 2.], &[3., -2.], &[2., 1.]];
        let got = select_batch(&qs, &keys, 2, 3, 2, 11);
        for j in 0..3 {
            assert_eq!(got[j], select(qs[j], &keys, 2, 3, 2, 11 + j));
        }
    }

    #[test]
    #[ignore = "CPU-only synthetic scoring timings, run in release mode"]
    fn qsa_batch_bench() {
        use std::hint::black_box;
        let (queries, keys) = synthetic(16, 262144);
        for end in [4096, 65536, 262144] {
            let keys = &keys[..end / 4 * 128];
            for n in [3, 16] {
                let first = end + 1 - n;
                let qs: Vec<_> = queries[..n].iter().map(|q| &q[..]).collect();
                let run = |mode: usize| -> Vec<Vec<usize>> {
                    let old = |(j, &q): (usize, &&[f32])| select(q, keys, 128, 4, 512, first + j);
                    match mode {
                        0 => qs.iter().enumerate().map(old).collect(),
                        1 => qs.par_iter().enumerate().map(old).collect(),
                        _ => select_batch(&qs, keys, 128, 4, 512, first),
                    }
                };
                let reference = run(0);
                assert_eq!(run(1), reference);
                assert_eq!(run(2), reference);
                let mut times = [Vec::new(), Vec::new(), Vec::new()];
                for round in 0..9 {
                    for offset in 0..3 {
                        let mode = (round + offset) % 3;
                        let t = Instant::now();
                        let result = black_box(run(mode));
                        times[mode].push(t.elapsed().as_secs_f64() * 1e3);
                        assert_eq!(result, reference);
                    }
                }
                for t in &mut times {
                    t.sort_unstable_by(f64::total_cmp);
                }
                eprintln!(
                    "QSA select threads={} end={end} n={n} median_ms serial={:.3} rows={:.3} batch={:.3} vs_serial={:.3}x vs_rows={:.3}x",
                    rayon::current_num_threads(),
                    times[0][4],
                    times[1][4],
                    times[2][4],
                    times[0][4] / times[2][4],
                    times[1][4] / times[2][4]
                );
            }
        }
    }

    #[test]
    fn selection_boundaries_ties_and_future() {
        let q = [1., 0., 0., 1.];
        let k = [1., 0., 1., 1., 0., 1., 0., 3., 1e9, 1e9];
        assert_eq!(select(&q, &k, 2, 4, 2, 8), (0..8).collect::<Vec<_>>());
        assert_eq!(
            select(&q, &k, 2, 4, 2, 15),
            [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14]
        );
        assert_eq!(select(&q, &k, 2, 4, 2, 16), [4, 5, 6, 7, 12, 13, 14, 15]);
        assert_eq!(
            select(&q, &k, 2, 4, 2, 19),
            [4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18]
        );
    }
    #[test]
    fn long_offsets_and_sparse_ranking_match_reference() {
        let dim = 128;
        let n = 65536;
        let mut pools = vec![0.; n * dim];
        let mut q = vec![0.; dim * 2];
        q[4] = 1.;
        q[dim + 31] = -2.;
        for i in 0..n {
            pools[i * dim + 4] = (i % 4096) as f32;
            pools[i * dim + 31] = -(i as f32);
        }
        let sel = select(&q, &pools, dim, 4, 512, n * 4 + 2);
        let mut b: Vec<_> = (0..n).collect();
        b.sort_by_key(|&i| std::cmp::Reverse(i % 4096 + 2 * i));
        b.truncate(512);
        b.sort_unstable();
        let expected: Vec<_> = b
            .iter()
            .flat_map(|i| i * 4..(i + 1) * 4)
            .chain(n * 4..n * 4 + 2)
            .collect();
        assert_eq!(sel, expected);
    }
}
