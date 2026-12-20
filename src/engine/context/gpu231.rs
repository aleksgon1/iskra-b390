//! Opt-in B390 benchmark of real QSA pool scoring and causal top-512.
//! One layer keeps a mapped copy of its pooled keys between calls.
use super::*;
use crate::gpu::{
    Gpu,
    sequence::{Op, Resource, Sequence, Slot},
};
use anyhow::{Result, ensure};
use std::{hint::black_box, time::Instant};

const KEYS: Slot = Slot(0);
const QUERIES: Slot = Slot(1);
const SCORES: Slot = Slot(2);
const TRIALS: usize = 31;

fn median(mut us: [f64; TRIALS]) -> f64 {
    us.sort_by(f64::total_cmp);
    us[TRIALS / 2]
}

fn run(gpu: &Gpu, end: usize, rows: usize, tied: bool) -> Result<()> {
    ensure!(end > 2064 && end <= 262144 && end.is_multiple_of(64) && (1..=16).contains(&rows));
    let first = end + 1 - rows;
    let stride = end / 4;
    let mut seed = 0x6e18_753bu32;
    let mut sample = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as i32 as f32 * (1. / 2147483648.)
    };
    let mut keys: Vec<f32> = (0..stride * WIDTH).map(|_| sample()).collect();
    if tied {
        for i in 7 * WIDTH..keys.len() {
            keys[i] = keys[i % (7 * WIDTH)];
        }
    }
    let q: Vec<Query> = (0..rows)
        .map(|_| std::array::from_fn(|_| sample()))
        .collect();
    let cpu = || {
        q.par_iter()
            .enumerate()
            .map(|(j, row)| select228::one(row, &keys, first + j))
            .collect::<Vec<_>>()
    };
    let reference = cpu();
    let mut seq = Sequence::record(
        gpu,
        vec![
            Resource::State(keys.len()),
            Resource::State(rows * 512),
            Resource::State(rows * stride),
        ],
        &[Op {
            kernel: "qsa_score231",
            groups: [(stride / 16) as u32, rows as u32, 1],
            inputs: vec![KEYS, QUERIES, SCORES],
            push: vec![stride as u32, (WIDTH as f32).sqrt().recip().to_bits()],
        }],
        &[0],
    )?;
    let then = Instant::now();
    seq.state(KEYS).copy_from_slice(&keys);
    let copy_us = then.elapsed().as_secs_f64() * 1e6;
    let mut scratch = vec![0u64; rows * stride];
    let dispatch = |seq: &mut Sequence| -> Result<()> {
        // Refresh newly completed blocks even on a warm pass. Older blocks
        // are append-only and therefore don't have to be re-uploaded.
        let base = (first - 1) / 4 * WIDTH;
        seq.state(KEYS)[base..].copy_from_slice(&keys[base..]);
        seq.state(QUERIES).copy_from_slice(q.as_flattened());
        seq.run(gpu)
    };
    dispatch(&mut seq)?;
    // Check every result, including temporarily invisible pools. The
    // top-512 agreement alone would not catch silent contraction to FMA.
    let k = keys.as_chunks::<WIDTH>().0;
    for (j, (r, out)) in q
        .iter()
        .zip(seq.state(SCORES).chunks_exact(stride))
        .enumerate()
    {
        let mut expected = vec![0u64; stride];
        // SAFETY: guarded by qsa_gpu231_b390 before calling run.
        unsafe { score_range(r, k, 0, &mut expected) };
        let errors = out
            .iter()
            .enumerate()
            .filter(|&(i, &x)| rank(x, i) != expected[i])
            .count();
        ensure!(
            errors == 0,
            "QSA score mismatch end={end} row={j}: {errors}/{stride}"
        );
    }
    let mut cpu_us = [0.; TRIALS];
    let mut gpu_us = [0.; TRIALS];
    let mut wait_us = [0.; TRIALS];
    for j in 0..TRIALS {
        for mode in [j % 2, 1 - j % 2] {
            let start = Instant::now();
            let ids = if mode == 0 {
                let ids = black_box(cpu());
                cpu_us[j] = start.elapsed().as_secs_f64() * 1e6;
                ids
            } else {
                dispatch(&mut seq)?;
                wait_us[j] = start.elapsed().as_secs_f64() * 1e6;
                let ids = seq
                    .state(SCORES)
                    .par_chunks_exact(stride)
                    .zip_eq(scratch.par_chunks_exact_mut(stride))
                    .enumerate()
                    .map(|(r, (scores, tmp))| {
                        // Each query sees its own complete pools only.
                        let len = first + r;
                        let dst = &mut tmp[..len / 4];
                        for (i, d) in dst.iter_mut().enumerate() {
                            *d = rank(scores[i], i);
                        }
                        select228::narrow(dst, len)
                    })
                    .collect::<Vec<_>>();
                gpu_us[j] = start.elapsed().as_secs_f64() * 1e6;
                ids
            };
            ensure!(
                ids == reference,
                "QSA ids mismatch at end={end} row count={rows}"
            );
        }
    }
    eprintln!(
        "QSA231 end={end} rows={rows} tied={tied} exact=true staging_us={copy_us:.1} cpu_us={:.1} gpu_submit_wait_us={:.1} gpu_total_us={:.1} speedup={:.3}",
        median(cpu_us),
        median(wait_us),
        median(gpu_us),
        median(cpu_us) / median(gpu_us)
    );
    Ok(())
}

#[test]
#[ignore = "requires Arc B390 and separately compiled Rust QSA module"]
fn qsa_gpu231_b390() -> Result<()> {
    ensure!(std::env::var_os("ISKRA_GPU231").is_some_and(|v| v == "1"));
    ensure!(is_x86_feature_detected!("avx2"));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    pool.install(|| -> Result<()> {
        let gpu = Gpu::new(16)?;
        run(&gpu, 65536, 3, true)?;
        for end in [65536, 262144] {
            for n in [1, 3, 16] {
                run(&gpu, end, n, false)?;
            }
        }
        Ok(())
    })
}
