//! Interleaved SIMD16 Q2 score comparisons without a GGUF or a model graph.
use super::{
    Gpu,
    sequence::{Op, Resource, Sequence, Slot},
};
use anyhow::{Result, ensure};

const VOCAB: usize = 248_320;
const BLOCKS: usize = 8;
const OUTPUT: Slot = Slot(3);
const POISON: u32 = 0x7fc0_1203;
const KERNELS: [[&str; 3]; 3] = [
    ["screen_score", "screen_fixed2", "screen_loop2"],
    ["screen_score", "screen_fixed3", "screen_loop3"],
    ["screen_score", "screen_fixed4", "screen_loop4"],
];
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
    [1, 0, 2],
    [0, 2, 1],
];
const RUNS: usize = ORDERS.len() * 4;

fn record(gpu: &Gpu) -> Result<Sequence> {
    // All 2-bit codes are legal. Use non-dyadic scale ratios and signed
    // activation bytes to exercise cancellation and FP32 contraction.
    let mut seed = 0x39b3_90dfu32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut weights = vec![0u8; VOCAB * (512 + BLOCKS * 4)];
    assert_eq!(weights.len(), 135_086_080);
    let (codes, scales) = weights.split_at_mut(VOCAB * 512);
    for bytes in codes.chunks_exact_mut(4) {
        bytes.copy_from_slice(&next().to_le_bytes());
    }
    for bytes in scales.chunks_exact_mut(4) {
        let s = (1 + next() % 1023) as f32 / 39_101.;
        bytes.copy_from_slice(&s.to_le_bytes());
    }
    let x: Vec<u8> = (0..4 * 2048)
        .map(|_| ((next() % 255) as i32 - 127) as u8)
        .collect();
    let sx: Vec<f32> = (0..4 * BLOCKS)
        .map(|_| (1 + next() % 127) as f32 / 3_079.)
        .collect();

    let mut ops = Vec::new();
    for (width, kernels) in KERNELS.iter().enumerate() {
        for (variant, &kernel) in kernels.iter().enumerate() {
            ops.push(Op {
                kernel,
                groups: [31_040, 1, 1],
                inputs: vec![Slot(0), Slot(1), Slot(2), OUTPUT],
                push: match variant {
                    0 => vec![width as u32 + 2],
                    1 => vec![],
                    _ => vec![BLOCKS as u32],
                },
            });
        }
    }
    Sequence::record(
        gpu,
        vec![
            Resource::Bytes(&weights),
            Resource::Bytes(&x),
            Resource::Floats(&sx),
            Resource::State(4 * VOCAB + 64),
        ],
        &ops,
        &(0..ops.len()).collect::<Vec<_>>(),
    )
}

fn ordered(v: f32) -> u32 {
    let bits = v.to_bits();
    if v.is_sign_negative() {
        !bits
    } else {
        bits ^ (1 << 31)
    }
}

fn compare(n: usize, kernel: &str, reference: &[f32], result: &[f32]) {
    let mut count = 0;
    let mut peak = 0f32;
    let mut ulp = 0;
    let mut first = None;
    for (i, (&a, &b)) in reference.iter().zip(result).enumerate() {
        if a.to_bits() != b.to_bits() {
            count += 1;
            peak = peak.max((a - b).abs());
            ulp = ulp.max(ordered(a).abs_diff(ordered(b)));
            first
                .get_or_insert_with(|| format!("t={} row={} {a:e} vs {b:e}", i / VOCAB, i % VOCAB));
        }
    }
    eprintln!(
        "screen n={n} {kernel} vs screen_score diff={count}/{} max_abs={peak:e} max_ulp={ulp} first={}",
        reference.len(),
        first.as_deref().unwrap_or("none")
    );
}

#[test]
#[ignore = "requires Arc SIMD16 and kernel.spv containing the screen variants"]
fn screen_score_b390() -> Result<()> {
    let gpu = Gpu::new(16)?;
    let mut seq = record(&gpu)?;
    for (width, kernels) in KERNELS.iter().enumerate() {
        let n = width + 2;
        let base = width * kernels.len();
        let mut reference = Vec::new();
        for (k, &kernel) in kernels.iter().enumerate() {
            seq.state(OUTPUT).fill(f32::from_bits(POISON));
            seq.run_at(&gpu, base + k)?;
            let (scores, tail) = seq.state(OUTPUT).split_at(n * VOCAB);
            ensure!(
                tail.iter().all(|x| x.to_bits() == POISON),
                "{kernel} n={n} overwrote tail"
            );
            ensure!(
                scores.iter().all(|x| x.is_finite()),
                "{kernel} n={n} invalid or unwritten score"
            );
            if k == 0 {
                reference.extend_from_slice(scores);
            } else {
                // Numerical drift is diagnostic. Keep measuring all widths.
                compare(n, kernel, &reference, scores);
            }
        }

        // Warm again after the CPU reads. Each kernel occupies each position
        // equally often in the timed passes. Time one submit + fence per sample.
        for k in [2, 1, 0] {
            seq.run_at(&gpu, base + k)?;
        }
        let mut ms = [[0.; RUNS]; 3];
        for run in 0..RUNS {
            for k in ORDERS[run % ORDERS.len()] {
                let start = seq.seconds;
                seq.run_at(&gpu, base + k)?;
                ms[k][run] = (seq.seconds - start) * 1000.;
            }
        }
        let mut control = 0.;
        for (k, &kernel) in kernels.iter().enumerate() {
            let samples = &mut ms[k];
            samples.sort_unstable_by(f64::total_cmp);
            let median = (samples[RUNS / 2 - 1] + samples[RUNS / 2]) * 0.5;
            let p90 = samples[(9 * RUNS).div_ceil(10) - 1];
            let mean = samples.iter().sum::<f64>() / RUNS as f64;
            if k == 0 {
                control = median;
            }
            let delta = (median / control - 1.) * 100.;
            eprintln!(
                "screen n={n} {kernel} runs={RUNS} median_ms={median:.4} p90_ms={p90:.4} mean_ms={mean:.4} median_delta_pct={delta:+.2}"
            );
        }
    }
    Ok(())
}
