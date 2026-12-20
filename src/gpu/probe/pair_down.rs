//! Compare real SIMD16 results on partial, permuted and disjoint routes.
use super::*;

#[test]
#[ignore = "requires Arc B390 and kernel.spv with twin_down"]
fn pair_down_b390_bits() -> Result<()> {
    let gpu = Gpu::new(16)?;
    ensure!(gpu.supports_group(256));
    let (w, x) = fixture(Format::Q4K, 16 * 2048, 512)?;
    let (sh, z) = fixture(Format::Q8_0, 2048, 512)?;
    let projected = gpu.upload(&w, 16 * 2048, 512, Format::Q4K)?;
    let shared = gpu.upload(&sh, 2048, 512, Format::Q8_0)?;
    let ops = [
        ("speed_down_tiled", [2, 256, 1]),
        ("twin_down", [2048, 1, 1]),
    ]
    .map(|(kernel, groups)| Op {
        kernel,
        groups,
        inputs: (0..7).map(Slot).collect(),
        push: vec![],
    });
    let mut seq = Sequence::record(
        &gpu,
        vec![
            Resource::Matrix(&projected),
            Resource::State(128),
            Resource::State(16 * 512),
            Resource::Matrix(&shared),
            Resource::State(2 * 512),
            Resource::State(640),
            Resource::State(4096 + 64),
        ],
        &ops,
        &[0, 1],
    )?;
    for (i, a) in seq.state(Slot(2)).iter_mut().enumerate() {
        *a = x[(i + i / 512 * 43) % 512] * (0.05 + i as f32 / 10000.);
    }
    for (i, a) in seq.state(Slot(4)).iter_mut().enumerate() {
        *a = z[(i + i / 512 * 37) % 512];
    }
    seq.state(Slot(5)).fill(f32::NAN);
    seq.state(Slot(5))[256] = 0.713;
    seq.state(Slot(5))[576] = 0.428;
    let mut errors = 0;
    const GUARD: u32 = 0x7fc0_0053;
    for overlap in 0..=8 {
        let routes = seq.state(Slot(1));
        routes.fill(f32::from_bits(0));
        for rank in 0..8 {
            routes[rank * 2] = f32::from_bits(rank as u32);
            let id = if rank < overlap { rank } else { rank + 8 };
            routes[64 + ((rank * 3 + 5) % 8) * 2] = f32::from_bits(id as u32);
        }
        let mut reference = Vec::new();
        let mut diff = 0;
        let mut timings = [vec![], vec![]];
        for round in 0..10 {
            for j in 0..2 {
                let k = j ^ (round & 1);
                seq.state(Slot(6)).fill(f32::from_bits(GUARD));
                let before = seq.seconds;
                seq.run_at(&gpu, k)?;
                if round >= 2 {
                    timings[k].push((seq.seconds - before) * 1e6);
                }
                let (out, tail) = seq.state(Slot(6)).split_at(4096);
                ensure!(tail.iter().all(|v| v.to_bits() == GUARD));
                ensure!(out.iter().all(|v| v.is_finite()));
                if round == 0 && k == 0 {
                    reference.extend(out.iter().map(|v| v.to_bits()));
                }
                let mismatches = out
                    .iter()
                    .zip(&reference)
                    .filter(|(v, b)| v.to_bits() != **b)
                    .count();
                if k == 1 && round == 0 {
                    diff = mismatches;
                }
                ensure!(
                    mismatches == if k == 0 { 0 } else { diff },
                    "unstable kernel"
                );
            }
        }
        let [base, trial] = timings.map(|mut t| {
            t.sort_by(f64::total_cmp);
            (t[3] + t[4]) * 0.5
        });
        errors += diff;
        eprintln!(
            "overlap={overlap} mismatches={diff}/4096 control_us={base:.2} trial_us={trial:.2}"
        );
    }
    ensure!(errors == 0, "{errors} differences in paired FFN down");
    Ok(())
}
