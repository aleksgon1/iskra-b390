//! Synthetic B390 check for the compact DeltaNet state and all output rows.
//! Single-layer bit tests precede timing 30 distinct states in one submit.
use super::{Gpu, Op, Resource, Sequence, Slot};
use anyhow::{Result, ensure};

const KERNELS: [&str; 4] = [
    "gdn_step_compact",
    "gdn_step_compact256",
    "gdn_step_compact512",
    "gdn_step_compact1024",
];
const WIDTHS: [u32; 16] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 0];
const MAX_N: usize = 16;
const QKV: usize = 8192 + 2 * 32;
const ROWS: usize = 4096;
const SNAPSHOT: usize = ROWS * 128;
const PAD: usize = 64;
const POISON: u32 = 0x7fc0_1301;
const LAYERS: usize = 30;
const TX: Slot = Slot(0);
const CORE: Slot = Slot(1);
const STATE: Slot = Slot(3);

fn program(timed: bool, width: usize, variant: usize) -> usize {
    (usize::from(timed) * WIDTHS.len() + width) * KERNELS.len() + variant
}

fn record(gpu: &Gpu) -> Result<Sequence> {
    let mut resources = vec![
        Resource::State(64 * MAX_N),
        Resource::State(MAX_N * ROWS + PAD),
    ];
    for _ in 0..LAYERS {
        resources.push(Resource::State(MAX_N * QKV));
        resources.push(Resource::State(2 * SNAPSHOT + PAD));
    }
    let mut ops = vec![];
    let mut starts = vec![];
    for timed in [false, true] {
        for (width, &n) in WIDTHS.iter().enumerate() {
            for (variant, &kernel) in KERNELS.iter().enumerate() {
                assert_eq!(program(timed, width, variant), starts.len());
                starts.push(ops.len());
                let layers = if timed { LAYERS } else { 1 };
                for il in 0..layers {
                    let qkv = Slot(2 + il * 2);
                    let state = Slot(3 + il * 2);
                    ops.push(Op {
                        kernel,
                        groups: [512 >> variant, 1, 1],
                        inputs: vec![qkv, qkv, state, CORE, TX],
                        push: vec![n],
                    });
                }
            }
        }
    }
    Sequence::record(gpu, resources, &ops, &starts)
}

fn fixture(seq: &mut Sequence) -> Vec<f32> {
    let mut seed = 0x9b39_0130u32;
    let mut signed = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as i32) as f32 / 2_147_483_648.
    };
    let initial: Vec<_> = (0..2 * SNAPSHOT).map(|_| signed() * 0.17).collect();
    for il in 0..LAYERS {
        let state = seq.state(Slot(3 + il * 2));
        state[..2 * SNAPSHOT].copy_from_slice(&initial);
        state[2 * SNAPSHOT..].fill(f32::from_bits(POISON));
        for row in seq.state(Slot(2 + il * 2)).chunks_exact_mut(QKV) {
            // Queries and keys share two value heads. Values have both
            // signs, and the per-head decay and beta stay strictly in (0,1).
            for v in &mut row[..2048] {
                *v = signed() * 0.0127;
            }
            for v in &mut row[2048..4096] {
                *v = signed() * 0.129;
            }
            for v in &mut row[4096..8192] {
                *v = signed() * 1.73;
            }
            for v in &mut row[8192..8224] {
                *v = 0.65 + signed() * 0.31;
            }
            for v in &mut row[8224..] {
                *v = 0.5 + signed() * 0.47;
            }
        }
    }
    initial
}

fn compare(name: &str, expected: &[f32], found: &[f32]) -> Result<()> {
    ensure!(expected.len() == found.len());
    if let Some(i) = expected
        .iter()
        .zip(found)
        .position(|(a, b)| a.to_bits() != b.to_bits())
    {
        let count = expected
            .iter()
            .zip(found)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        anyhow::bail!(
            "{name} differs in {count} floats, first [{i}] {:08x} vs {:08x}",
            expected[i].to_bits(),
            found[i].to_bits()
        );
    }
    Ok(())
}

// Replaying an accepted prefix reads snapshot 0 and starts at token 1.
// Poison the untouched core rows to catch accidental extra writes.
fn check(
    gpu: &Gpu,
    seq: &mut Sequence,
    initial: &[f32],
    width: usize,
    previous: u32,
    best: u32,
) -> Result<Vec<f32>> {
    let n = WIDTHS[width];
    let first = usize::from(n == 0) * ROWS;
    let end = (if n == 0 { best + 1 } else { n }) as usize * ROWS;
    seq.state(TX)[0] = f32::from_bits(previous);
    seq.state(TX)[1] = f32::from_bits(best);
    let mut reference = vec![];
    let mut output = vec![];
    for (variant, kernel) in KERNELS.iter().enumerate() {
        let case = format!("{kernel} n={n} previous={previous} best={best}");
        let state = seq.state(STATE);
        state[..2 * SNAPSHOT].copy_from_slice(initial);
        state[2 * SNAPSHOT..].fill(f32::from_bits(POISON));
        seq.state(CORE).fill(f32::from_bits(POISON));
        seq.run_at(gpu, program(false, width, variant))?;
        let state = seq.state(STATE);
        ensure!(
            state[..2 * SNAPSHOT].iter().all(|x| x.is_finite()),
            "{case} state"
        );
        ensure!(
            state[2 * SNAPSHOT..].iter().all(|x| x.to_bits() == POISON),
            "{case} state overrun"
        );
        if n == 0 {
            compare(
                &format!("{case} replay snapshot 0"),
                &initial[..SNAPSHOT],
                &state[..SNAPSHOT],
            )?;
        }
        if variant == 0 {
            reference.extend_from_slice(&state[..2 * SNAPSHOT]);
        } else {
            compare(&format!("{case} state"), &reference, &state[..2 * SNAPSHOT])?;
        }
        let core = seq.state(CORE);
        ensure!(
            core[first..end].iter().all(|x| x.is_finite()),
            "{case} core"
        );
        ensure!(
            core[..first]
                .iter()
                .chain(&core[end..])
                .all(|x| x.to_bits() == POISON),
            "{case} wrote outside active core rows"
        );
        if variant == 0 {
            output.extend_from_slice(&core[first..end]);
        } else {
            compare(&format!("{case} core"), &output, &core[first..end])?;
        }
    }
    Ok(reference)
}

fn time(gpu: &Gpu, seq: &mut Sequence, width: usize) -> Result<()> {
    const ORDERS: [[usize; 4]; 4] = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
    const RUNS: usize = 16;
    let n = WIDTHS[width];
    seq.state(TX)[0] = f32::from_bits(1);
    seq.state(TX)[1] = f32::from_bits(if n == 0 { 2 } else { 0 });
    for variant in 0..KERNELS.len() {
        seq.run_at(gpu, program(true, width, variant))?;
    }
    let mut samples = [[0.; RUNS]; KERNELS.len()];
    for r in 0..RUNS {
        for variant in ORDERS[r % ORDERS.len()] {
            let before = seq.seconds;
            seq.run_at(gpu, program(true, width, variant))?;
            samples[variant][r] = (seq.seconds - before) * 1000.;
        }
    }
    let mut baseline = 0.;
    for (variant, times) in samples.iter_mut().enumerate() {
        times.sort_by(f64::total_cmp);
        let median = (times[RUNS / 2 - 1] + times[RUNS / 2]) * 0.5;
        if variant == 0 {
            baseline = median;
        }
        let mean = times.iter().sum::<f64>() / RUNS as f64;
        eprintln!(
            "GDN n={n} layers={LAYERS} kernel={} runs={RUNS} median_ms={median:.6} mean_ms={mean:.6} delta_pct={:+.3}",
            KERNELS[variant],
            (median / baseline - 1.) * 100.
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires Arc B390 and kernel.spv with the larger compact GDN entries"]
fn gdn_compact_b390_bits() -> Result<()> {
    let gpu = Gpu::new(16)?;
    ensure!(gpu.supports_group(1024));
    let mut seq = record(&gpu)?;
    let initial = fixture(&mut seq);
    for previous in [0, 1] {
        let mut snapshots: Vec<Vec<f32>> = Vec::new();
        for (width, &n) in WIDTHS[..MAX_N - 1].iter().enumerate() {
            let state = check(&gpu, &mut seq, &initial, width, previous, 0)?;
            for best in 1..n - 1 {
                let replay = check(&gpu, &mut seq, &state, MAX_N - 1, 0, best)?;
                let prefix = &snapshots[best as usize - 1];
                compare("replay vs accepted prefix", prefix, &replay)?;
            }
            snapshots.push(state);
        }
    }
    eprintln!("GDN SIMD16 n=2..16 previous=0,1 state_bits=exact core_bits=exact replay_bits=exact");
    for width in 0..WIDTHS.len() {
        if matches!(WIDTHS[width], 9..=15) {
            continue;
        }
        time(&gpu, &mut seq, width)?;
    }
    Ok(())
}

// Measure the exact shapes of beta/alpha, GQA K and V, and the index key.
// Each op gets separate storage for X, W and Y. This also gives all group
// sizes the same barriers under the sequence's shared-input fan-out rule.
fn small(gpu: &Gpu, rows: usize, format: u32, count: usize) -> Result<()> {
    const COLS: usize = 2048;
    const NAMES: [[&str; 3]; 2] = [
        ["multi_mv", "small_mv64", "small_mv256"],
        ["multi_mv8", "small_wide64", "small_wide256"],
    ];
    const ORDERS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
        [1, 0, 2],
        [0, 2, 1],
    ];
    const RUNS: usize = 18;
    let (mut weights, activation) = super::super::fixture(super::super::Format::Q8_0, rows, COLS)?;
    if format == 5 {
        // BF16, with finite, signed values and different offsets by row.
        weights = (0..rows * COLS)
            .flat_map(|i| {
                let v = activation[(i * 29 + i / COLS * 31) % COLS];
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
    }
    let x: Vec<_> = (0..MAX_N * COLS)
        .map(|i| activation[(i * 17 + i / COLS * 79) % COLS])
        .collect();
    let mut resources = vec![];
    for _ in 0..count {
        resources.push(Resource::Bytes(&weights));
        resources.push(Resource::Floats(&x));
        resources.push(Resource::State(rows * MAX_N + PAD));
    }
    let mut starts = vec![];
    let mut ops = vec![];
    for &n in &WIDTHS[..4] {
        for (variant, &kernel) in NAMES[usize::from(n > 4)].iter().enumerate() {
            starts.push(ops.len());
            for j in 0..count {
                ops.push(Op {
                    kernel,
                    groups: [rows as u32 / [8, 4, 16][variant], 1, 1],
                    inputs: vec![Slot(3 * j), Slot(3 * j + 1), Slot(3 * j + 2)],
                    push: vec![
                        n,
                        rows as u32,
                        COLS as u32,
                        format,
                        COLS as u32,
                        rows as u32,
                    ],
                });
            }
        }
    }
    let mut seq = Sequence::record(gpu, resources, &ops, &starts)?;
    for (width, &n) in WIDTHS[..4].iter().enumerate() {
        let end = n as usize * rows;
        let names = NAMES[usize::from(n > 4)];
        let mut reference = vec![];
        for (variant, name) in names.iter().enumerate() {
            for j in 0..count {
                seq.state(Slot(3 * j + 2)).fill(f32::from_bits(POISON));
            }
            seq.run_at(gpu, 3 * width + variant)?;
            for j in 0..count {
                let y = seq.state(Slot(3 * j + 2));
                let case = format!("{name} n={n} rows={rows} op={j}");
                ensure!(y[..end].iter().all(|v| v.is_finite()), "{case} output");
                ensure!(
                    y[end..].iter().all(|v| v.to_bits() == POISON),
                    "{case} overrun"
                );
                if variant == 0 && j == 0 {
                    reference.extend_from_slice(&y[..end]);
                } else {
                    compare(&case, &reference, &y[..end])?;
                }
            }
        }
        let mut samples = [[0.; RUNS]; 3];
        for r in 0..RUNS {
            for variant in ORDERS[r % ORDERS.len()] {
                let before = seq.seconds;
                seq.run_at(gpu, 3 * width + variant)?;
                samples[variant][r] = (seq.seconds - before) * 1000.;
            }
        }
        let mut baseline = 0.;
        for (variant, times) in samples.iter_mut().enumerate() {
            times.sort_by(f64::total_cmp);
            let median = (times[RUNS / 2 - 1] + times[RUNS / 2]) * 0.5;
            if variant == 0 {
                baseline = median;
            }
            eprintln!(
                "SMALL n={n} rows={rows} format={format} count={count} kernel={} bits=exact runs={RUNS} median_ms={median:.6} delta_pct={:+.3}",
                names[variant],
                (median / baseline - 1.) * 100.
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Arc B390 and kernel.spv with small projection entries"]
fn gdn_small_b390_bits() -> Result<()> {
    let gpu = Gpu::new(16)?;
    ensure!(gpu.supports_group(256));
    small(&gpu, 64, 1, 30)?;
    small(&gpu, 512, 1, 20)?;
    small(&gpu, 128, 5, 10)
}
