//! Isolate HC rounding on the actual device, without loading a model.
use super::*;

const KERNELS: [&str; 3] = ["block_hc_mix_multi", "short_hc_mix", "short_hc_mix_q6"];
const K: usize = 256;
const LO: usize = 320;
const OUT: usize = 2048;
const ROWS: usize = 4 * OUT;
const X: Slot = Slot(1);
const NORM: Slot = Slot(2);
const Y: Slot = Slot(3);
const UNWRITTEN: u32 = 0x7fc0_0137;
type Outputs = [Vec<f32>; 3];

fn ordered(v: f32) -> u32 {
    let b = v.to_bits();
    if v.is_sign_negative() {
        !b
    } else {
        b ^ (1 << 31)
    }
}

fn differences(n: usize, case: &str, y: &Outputs) -> usize {
    let mut total = 0;
    for (left, right) in [(0, 1), (0, 2), (1, 2)] {
        let mut by_token = [0; 4];
        let mut parity = [0; 2];
        let mut max_abs = 0f32;
        let mut max_ulp = 0;
        let mut first = None;
        for (i, (&a, &b)) in y[left].iter().zip(&y[right]).enumerate() {
            if a.to_bits() == b.to_bits() {
                continue;
            }
            by_token[i / OUT] += 1;
            parity[i % 2] += 1;
            max_abs = max_abs.max((a - b).abs());
            max_ulp = max_ulp.max(ordered(a).abs_diff(ordered(b)));
            first.get_or_insert_with(|| {
                format!(
                    "t={} row={} {a:e}[{:08x}] {b:e}[{:08x}]",
                    i / OUT,
                    i % OUT,
                    a.to_bits(),
                    b.to_bits()
                )
            });
        }
        let count = parity[0] + parity[1];
        if count > 0 || case == "full" {
            eprintln!(
                "HC n={n} {case} {} vs {} diff={count}/{} tokens={by_token:?} even_odd={parity:?} max_abs={max_abs:e} max_ulp={max_ulp} first={}",
                KERNELS[left],
                KERNELS[right],
                n * OUT,
                first.as_deref().unwrap_or("none")
            );
        }
        if left == 0 {
            total += count;
        }
    }
    total
}

// A unit norm in one stream returns sigmoid(gate)/4. Undo the power of
// two to replay the final sum with each possible FMA contraction pattern.
// Bits 0, 1, 2 of the mask select contraction in streams 1, 2, 3.
fn contraction(n: usize, y: &Outputs, isolated: &[Outputs], norm: &[f32]) {
    for (k, kernel) in KERNELS.iter().enumerate() {
        let mut misses = [0; 8];
        for (i, &actual) in y[k].iter().enumerate() {
            let base = (i / OUT) * ROWS + i % OUT;
            let mut sums = [norm[base] * (isolated[0][k][i] * 4.); 8];
            for s in 1..4 {
                let a = norm[base + s * OUT];
                let b = isolated[s][k][i] * 4.;
                for (mask, sum) in sums.iter_mut().enumerate() {
                    *sum = if mask & (1 << (s - 1)) != 0 {
                        a.mul_add(b, *sum)
                    } else {
                        *sum + a * b
                    };
                }
            }
            for (mask, sum) in sums.into_iter().enumerate() {
                misses[mask] += usize::from((sum * 0.25).to_bits() != actual.to_bits());
            }
        }
        eprintln!("HC n={n} {kernel} sum_misses_by_fma_mask_0_to_7={misses:?}");
    }
}

#[test]
#[ignore = "requires Arc B390 and kernel.spv with both short HC kernels"]
fn hc_mix_b390_bits() -> Result<()> {
    let gpu = Gpu::new(16)?;
    let (data, raw) = fixture(Format::Q6K, ROWS, K)?;
    let up = gpu.upload(&data, ROWS, K, Format::Q6K)?;
    let mut ops = Vec::new();
    for n in 2..=4 {
        for kernel in KERNELS {
            ops.push(Op {
                kernel,
                groups: [256, 1, 1],
                inputs: vec![Slot(0), X, NORM, Y],
                push: vec![n],
            });
        }
    }
    let mut seq = Sequence::record(
        &gpu,
        vec![
            Resource::Matrix(&up),
            Resource::State(4 * LO),
            Resource::State(4 * ROWS),
            Resource::State(4 * OUT + 64),
        ],
        &ops,
        &(0..ops.len()).collect::<Vec<_>>(),
    )?;
    let mut seed = 0xc001_dead_u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32) as f32 / 2_147_483_648.
    };
    let mut lo = vec![f32::NAN; 4 * LO];
    let mut norm = vec![0.; 4 * ROWS];
    for t in 0..4 {
        // Signed, independent SiLU inputs. Leave the 64-value gaps poisoned.
        for j in 0..K {
            let a = (raw[(j + t * 37) % K] + random()) * (0.25 + t as f32 * 0.21);
            lo[t * LO + j] = a / (1. + (-a).exp());
        }
        for stream in norm[t * ROWS..][..ROWS].chunks_exact_mut(OUT) {
            for v in stream.iter_mut() {
                *v = random();
            }
            let rms = (stream.iter().map(|v| v * v).sum::<f32>() / OUT as f32 + 1e-6).sqrt();
            for v in stream {
                *v /= rms;
            }
        }
    }
    let mut errors = 0;
    for n in 2usize..=4 {
        let mut run = |x: &[f32], norms: &[f32]| -> Result<Outputs> {
            seq.state(X).fill(f32::NAN);
            seq.state(X)[..n * LO].copy_from_slice(&x[..n * LO]);
            seq.state(NORM).fill(f32::NAN);
            seq.state(NORM)[..n * ROWS].copy_from_slice(&norms[..n * ROWS]);
            let mut out = Outputs::default();
            for (k, &kernel) in KERNELS.iter().enumerate() {
                seq.state(Y).fill(f32::from_bits(UNWRITTEN));
                seq.run_at(&gpu, (n - 2) * KERNELS.len() + k)?;
                let (valid, tail) = seq.state(Y).split_at(n * OUT);
                ensure!(
                    valid.iter().all(|v| v.is_finite()),
                    "{kernel} n={n} missing or non-finite result"
                );
                ensure!(
                    tail.iter().all(|v| v.to_bits() == UNWRITTEN),
                    "{kernel} n={n} overrun"
                );
                out[k] = valid.to_vec();
            }
            Ok(out)
        };
        let full = run(&lo, &norm)?;
        errors += differences(n, "full", &full);
        let repeated = run(&lo, &norm)?;
        for (k, &kernel) in KERNELS.iter().enumerate() {
            ensure!(
                full[k]
                    .iter()
                    .zip(&repeated[k])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{kernel} n={n} not reproducible"
            );
        }
        let mut isolated = vec![];
        for s in 0..4 {
            let mut unit = vec![0.; n * ROWS];
            for token in unit.chunks_exact_mut(ROWS) {
                token[s * OUT..][..OUT].fill(1.);
            }
            let y = run(&lo, &unit)?;
            errors += differences(n, &format!("stream{s}"), &y);
            isolated.push(y);
        }
        contraction(n, &full, &isolated, &norm);
        for side in 0..2 {
            let mut half = lo.clone();
            for token in half.chunks_exact_mut(LO) {
                token[(1 - side) * 128..][..128].fill(0.);
            }
            errors += differences(n, &format!("side{side}"), &run(&half, &norm)?);
        }
        errors += differences(n, "zero", &run(&vec![0.; n * LO], &norm)?);
    }
    ensure!(
        errors == 0,
        "HC bitwise probe: {errors} differing coordinates across all controls"
    );
    Ok(())
}
