//! Interleave actual B390 kernels. Rotate weights, route overlap, rank
//! permutations and activation rows. Timing includes submit/fence, never
//! host readback or initialization. This is not a generation benchmark.
use super::*;
const GUARD: u32 = 0x7fc0_5123;
const L: usize = 6;
const ORDER: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
    [0, 2, 1],
    [1, 0, 2],
];

struct Trial {
    names: [&'static str; 3],
    shape: &'static str,
    n: usize,
    outputs: Vec<Slot>,
    routes: Vec<Slot>,
    size: usize,
    seq: Sequence,
}
fn add<'a>(rs: &mut Vec<Resource<'a>>, r: Resource<'a>) -> Slot {
    let s = Slot(rs.len());
    rs.push(r);
    s
}
fn random(n: usize, mut x: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as i32) as f32 / 2_147_483_648. * (0.07 + (i % 5) as f32 * 0.1)
        })
        .collect()
}
fn dense(gpu: &Gpu, n: usize, rows: usize, cols: usize) -> Result<Trial> {
    only8(gpu, n, rows, cols, false)
}
fn only8(gpu: &Gpu, n: usize, rows: usize, cols: usize, extended: bool) -> Result<Trial> {
    compare8(gpu, n, rows, cols, extended, false)
}
fn compare8(
    gpu: &Gpu,
    n: usize,
    rows: usize,
    cols: usize,
    extended: bool,
    large: bool,
) -> Result<Trial> {
    let (mut names, mut div) = if large && n <= 4 && rows == 2048 {
        (
            ["paired256_q8", "paired512_q8", "paired1024_q8"],
            [32, 64, 128],
        )
    } else if large && n <= 4 {
        (
            ["prefetch4_256_q8", "prefetch4_512_q8", "prefetch4_1024_q8"],
            [16, 32, 64],
        )
    } else if large && n == 16 {
        (
            ["adjacent_q8_256", "adjacent_q8_512", "adjacent_q8_1024"],
            [8, 16, 32],
        )
    } else if large {
        (
            [
                "prefetch_wide256_q8",
                "prefetch_wide512_q8",
                "prefetch_wide1024_q8",
            ],
            [16, 32, 64],
        )
    } else if !extended {
        (["prefetch4_q8", "paired_q8", "slm_q8"], [8, 16, 16])
    } else if n <= 4 {
        let original = rows == 2048 && n == 2;
        (
            [
                if original {
                    "prefetch4_q8"
                } else {
                    "paired_q8"
                },
                "paired256_q8",
                "prefetch4_256_q8",
            ],
            [if original { 8 } else { 16 }, 32, 16],
        )
    } else if n == 16 {
        (
            ["adjacent_q8", "adjacent_q8_256", "prefetch_adjacent_q8"],
            [4, 8, 4],
        )
    } else {
        (
            [
                "prefetch_wide_q8",
                "prefetch_wide256_q8",
                "prefetch_wide_q8",
            ],
            [8, 16, 8],
        )
    };
    if large && !gpu.supports_group(1024) {
        names[2] = names[0];
        div[2] = div[0];
    }
    let (w, _) = fixture(Format::Q8_0, rows, cols)?;
    let matrices = (0..L)
        .map(|_| gpu.upload(&w, rows, cols, Format::Planar8))
        .collect::<Result<Vec<_>>>()?;
    let mut rs = vec![];
    let xs = random(n * cols, 178999);
    let x = add(&mut rs, Resource::Floats(&xs));
    let weights = matrices
        .iter()
        .map(|m| add(&mut rs, Resource::Matrix(m)))
        .collect::<Vec<_>>();
    let size = n * rows;
    let outputs = (0..L)
        .map(|_| add(&mut rs, Resource::State(size + 64)))
        .collect::<Vec<_>>();
    let mut ops = vec![];
    for (k, &kernel) in names.iter().enumerate() {
        for i in 0..L {
            ops.push(Op {
                kernel,
                groups: [(rows / div[k]) as u32, 1, 1],
                inputs: vec![weights[i], x, outputs[i]],
                push: vec![
                    n as u32,
                    rows as u32,
                    cols as u32,
                    8,
                    cols as u32,
                    rows as u32,
                ],
            });
        }
    }
    let seq = Sequence::record(gpu, rs, &ops, &[0, L, 2 * L])?;
    Ok(Trial {
        names,
        shape: if rows == 8192 { "q8_8192" } else { "q8_2048" },
        n,
        outputs,
        routes: vec![],
        size,
        seq,
    })
}

fn experts(gpu: &Gpu, n: usize, gate: bool) -> Result<Trial> {
    expert_set(gpu, n, gate, false)
}
fn expert_set(gpu: &Gpu, n: usize, gate: bool, alternate: bool) -> Result<Trial> {
    compare_expert(gpu, n, gate, alternate, false)
}
fn compare_expert(gpu: &Gpu, n: usize, gate: bool, alternate: bool, large: bool) -> Result<Trial> {
    let mut names = if large && !gate {
        [
            "shuffle_pair_down",
            "shuffle512_pair_down",
            "shuffle1024_pair_down",
        ]
    } else if large && n <= 4 {
        ["group_gate", "group512_gate", "group1024_gate"]
    } else if large {
        [
            "wide_group_gate",
            "wide_group512_gate",
            "wide_group1024_gate",
        ]
    } else if alternate {
        ensure!(!gate);
        ["pair_down_direct", "shuffle_pair_down", "shuffle_quad_down"]
    } else if gate && n > 4 {
        [
            if n == 16 {
                "iq_quad_gate"
            } else {
                "moe_gate_grouped"
            },
            "wide_group_gate",
            "wide_half_gate",
        ]
    } else if gate {
        [
            ["moe_gate_grouped", "iq_triple_gate", "iq_four_gate"][n - 2],
            "group_gate",
            "slm_gate",
        ]
    } else {
        ["speed_down_tiled", "pair_down_direct", "slm_down"]
    };
    let max_size = gpu.supports_group(1024);
    if large && !max_size {
        names[2] = names[0];
    }
    let groups = if gate {
        if large {
            [32, 16, if max_size { 8 } else { 32 }]
        } else {
            [64, 32, if names[2] == "wide_half_gate" { 64 } else { 32 }]
        }
    } else if large {
        [64, 32, if max_size { 16 } else { 64 }]
    } else if alternate {
        [128, 64, 64]
    } else {
        [256, 128, 128]
    };
    expert_trial(gpu, n, gate, names, groups)
}

fn expert_trial(
    gpu: &Gpu,
    n: usize,
    gate: bool,
    names: [&'static str; 3],
    row_groups: [u32; 3],
) -> Result<Trial> {
    let shape = if gate { "iq4_gate" } else { "q4_down" };
    let mut rs = vec![];
    let (fmt, rows, cols) = if gate {
        (Format::Iq4Xs, L * 8 * n.max(4) * 512, 2048)
    } else {
        (Format::Q4K, L * 8 * n.max(4) * 2048, 512)
    };
    let (mut w, _) = fixture(fmt, rows, cols)?;
    let first = gpu.upload(&w, rows, cols, fmt)?;
    let second = if gate {
        for b in w.chunks_exact_mut(136) {
            for v in &mut b[8..] {
                *v ^= 0x73;
            }
        }
        gpu.upload(&w, rows, cols, fmt)?
    } else {
        let (d, _) = fixture(Format::Q8_0, 2048, 512)?;
        gpu.upload(&d, 2048, 512, Format::Q8_0)?
    };
    drop(w);
    let w0 = add(&mut rs, Resource::Matrix(&first));
    let w1 = add(&mut rs, Resource::Matrix(&second));
    let z = random(512 * n, 0xd51c);
    let shared = add(&mut rs, Resource::Floats(&z));
    let xs = random(n * 4096, 1710);
    let x = add(&mut rs, Resource::Floats(&xs));
    let g = random(320 * n, 783);
    let logits = add(&mut rs, Resource::Floats(&g));
    let size = if gate { n * 4096 } else { n * 2048 };
    let outputs = (0..L)
        .map(|_| add(&mut rs, Resource::State(size + 64)))
        .collect::<Vec<_>>();
    let routes = (0..L)
        .map(|_| add(&mut rs, Resource::State(64 * n)))
        .collect::<Vec<_>>();
    let mut ops = vec![];
    for (k, &kernel) in names.iter().enumerate() {
        for i in 0..L {
            let (inputs, groups, push) = if gate {
                (
                    vec![w0, w1, shared, x, routes[i], outputs[i]],
                    [row_groups[k], 8 * n as u32, 1],
                    vec![n as u32],
                )
            } else {
                (
                    vec![w0, routes[i], x, w1, shared, logits, outputs[i]],
                    [n as u32, row_groups[k], 1],
                    vec![],
                )
            };
            ops.push(Op {
                kernel,
                groups,
                inputs,
                push,
            });
        }
    }
    let seq = Sequence::record(gpu, rs, &ops, &[0, L, 2 * L])?;
    Ok(Trial {
        names,
        shape,
        n,
        outputs,
        routes,
        size,
        seq,
    })
}
impl Trial {
    fn set_routes(&mut self, overlap: usize) {
        for (i, &s) in self.routes.iter().enumerate() {
            let x = self.seq.state(s);
            x.fill(f32::from_bits(0xffff_ffff));
            for t in 0..self.n {
                for rank in 0..8 {
                    let id = if rank < overlap { rank } else { 8 * t + rank };
                    let at = 64 * t + 2 * ((rank * 5 + 3 * t + 7 * i) % 8);
                    x[at] = f32::from_bits((8 * self.n.max(4) * i + id) as u32);
                    x[at + 1] = (rank + t + 1) as f32 / 56.;
                }
            }
        }
    }
    fn run(&mut self, gpu: &Gpu, overlap: usize) -> Result<usize> {
        self.set_routes(overlap);
        let mut reference = Vec::<u32>::new();
        let mut diff = [0usize; 3];
        for k in [0, 1, 2, 2, 1, 0] {
            for &s in &self.outputs {
                self.seq.state(s).fill(f32::from_bits(GUARD));
            }
            self.seq.run_at(gpu, k)?;
            let mut values = Vec::new();
            for (j, &s) in self.outputs.iter().enumerate() {
                if matches!(self.shape, "bf_router" | "swiglu" | "regs" | "regs_large") {
                    let routes = self.shape != "bf_router" && j % 2 == 0;
                    let (stride, count) = if self.shape == "bf_router" {
                        (320, 257)
                    } else if routes {
                        (64, 16)
                    } else {
                        (512, 512)
                    };
                    let (data, tail) = self.seq.state(s).split_at(self.n * stride);
                    ensure!(tail.iter().all(|a| a.to_bits() == GUARD));
                    for (t, row) in data.chunks_exact(stride).enumerate() {
                        ensure!(
                            row[..count].iter().all(|v| v.is_finite())
                                && row[count..].iter().all(|a| a.to_bits() == GUARD),
                            "corrupt {} at {}",
                            self.names[k],
                            self.n
                        );
                        if routes {
                            for (idx, pair) in row[..16].chunks_exact(2).enumerate() {
                                let id = pair[0].to_bits();
                                ensure!(id < 256 && pair[1] >= 0. && pair[1] <= 1.);
                                // Synthetic rows below have analytical winners.
                                let pattern = (j / 2 * self.n + t) % 6;
                                if matches!(pattern, 0 | 1 | 4) {
                                    // The eight winners receive the same rounded
                                    // value. Division uses a device reciprocal.
                                    // Keep the inter-kernel test bit-exact below.
                                    if idx == 0 && pair[1] != 0.125 && k == 0 {
                                        eprintln!(
                                            "TIE {} n={} pattern={pattern} id={id} bits={:08x}",
                                            self.names[k],
                                            self.n,
                                            pair[1].to_bits()
                                        );
                                    }
                                    ensure!(
                                        pair[1].to_bits() == row[1].to_bits()
                                            && (pair[1] - 0.125).abs() <= 2. * f32::EPSILON
                                    );
                                }
                                match pattern {
                                    0 => ensure!(id == idx as u32),
                                    1 => ensure!(id == (6 + 7 * idx) as u32),
                                    2 => ensure!(!matches!(id, 111 | 23 | 65)),
                                    3 => {
                                        ensure!(id == if idx == 0 { 183 } else { (idx - 1) as u32 })
                                    }
                                    4 => ensure!(id == (1 + 16 * idx) as u32),
                                    _ => {}
                                }
                                ensure!(
                                    row[..idx * 2]
                                        .chunks_exact(2)
                                        .all(|other| other[0].to_bits() != id),
                                    "duplicate in {}, n={}, kind={}, buffer {j} token {t}: {:?}",
                                    self.names[k],
                                    self.n,
                                    self.shape,
                                    row[..16]
                                        .chunks_exact(2)
                                        .map(|q| (q[0].to_bits(), q[1]))
                                        .collect::<Vec<_>>()
                                );
                            }
                            ensure!((row[1..16].iter().step_by(2).sum::<f32>() - 1.).abs() < 1e-5);
                        }
                        values.extend(row[..count].iter().map(|a| a.to_bits()));
                    }
                    continue;
                }
                if self.shape == "hc_260" {
                    let (stride, count) = if j < L { (320, 256) } else { (64, 4) };
                    let (data, tail) = self.seq.state(s).split_at(self.n * stride);
                    ensure!(tail.iter().all(|a| a.to_bits() == GUARD));
                    for row in data.chunks_exact(stride) {
                        ensure!(
                            row[..count].iter().all(|a| a.is_finite())
                                && row[count..].iter().all(|a| a.to_bits() == GUARD),
                            "invalid HC data or overwrite at width {} kernel {} slot {j}",
                            self.n,
                            self.names[k]
                        );
                        values.extend(row[..count].iter().map(|a| a.to_bits()));
                    }
                    continue;
                }
                let (v, tail) = self.seq.state(s).split_at(self.size);
                ensure!(
                    v.iter().all(|a| a.is_finite()) && tail.iter().all(|a| a.to_bits() == GUARD),
                    "invalid {} at width {}",
                    self.names[k],
                    self.n
                );
                values.extend(v.iter().map(|a| a.to_bits()));
            }
            if reference.is_empty() {
                reference = values;
            } else {
                let errors = values
                    .iter()
                    .zip(&reference)
                    .filter(|(a, b)| a != b)
                    .count();
                diff[k] = diff[k].max(errors);
            }
        }
        let mut us = [vec![], vec![], vec![]];
        let rounds = if self.n > 4 { 18 } else { 36 };
        for round in 0..rounds {
            for &k in &ORDER[round % 6] {
                let start = self.seq.seconds;
                self.seq.run_at(gpu, k)?;
                us[k].push((self.seq.seconds - start) * 1e6 / L as f64);
            }
        }
        let mut med = [0.; 3];
        for k in 0..3 {
            us[k].sort_by(f64::total_cmp);
            med[k] = (us[k][rounds / 2 - 1] + us[k][rounds / 2]) / 2.;
            let record = serde_json::json!({"shape":self.shape,"width":self.n,"overlap":overlap,"kernel":self.names[k],"layers":L,"samples":rounds,"values":reference.len(),"diff":diff[k],"median_us":med[k],"delta_pct":(med[k]/med[0]-1.)*100.,"p90_us":us[k][rounds*9/10]});
            eprintln!("MEASURE {record}");
        }
        Ok(diff.iter().sum())
    }
}
#[test]
#[ignore = "requires Arc B390 and experimental kernels"]
fn interleaved_b390() -> Result<()> {
    let gpu = Gpu::new(16)?;
    ensure!(gpu.supports_group(256) && gpu.ctx.limits.max_compute_shared_memory_size >= 32768);
    let mut errors = 0;
    for n in 2..=4 {
        for (rows, cols) in [(8192, 2048), (2048, 4096)] {
            errors += dense(&gpu, n, rows, cols)?.run(&gpu, 0)?;
        }
        for gate in [true, false] {
            let mut trial = experts(&gpu, n, gate)?;
            for overlap in [0, 4, 8] {
                errors += trial.run(&gpu, overlap)?;
            }
        }
    }
    ensure!(errors == 0, "{errors} score differences");
    Ok(())
}

fn additional(gpu: &Gpu, n: usize, rows: usize, cols: usize) -> Result<Trial> {
    projection_set(gpu, n, rows, cols, false)
}
fn projection_set(gpu: &Gpu, n: usize, rows: usize, cols: usize, alternate: bool) -> Result<Trial> {
    extended_set(gpu, n, rows, cols, alternate, false)
}
fn extended_set(
    gpu: &Gpu,
    n: usize,
    rows: usize,
    cols: usize,
    alternate: bool,
    extended: bool,
) -> Result<Trial> {
    compare_projection(gpu, n, rows, cols, alternate, extended, false)
}
fn compare_projection(
    gpu: &Gpu,
    n: usize,
    rows: usize,
    cols: usize,
    alternate: bool,
    extended: bool,
    large: bool,
) -> Result<Trial> {
    let hc = rows == 260;
    let mix = rows == 8192 && cols == 256;
    let (mut names, fmt, mut div, shape) = if large && mix && n <= 4 {
        (
            ["even512_mix", "even256_mix", "even1024_mix"],
            Format::Q6K,
            [64, 32, 128],
            "mix_8192",
        )
    } else if large && mix {
        (
            ["even256_mix_wide", "even512_mix_wide", "even1024_mix_wide"],
            Format::Q6K,
            [32, 64, 128],
            "mix_8192",
        )
    } else if large && hc {
        (
            if n <= 4 {
                ["hc_direct256", "hc_direct512", "hc_direct1024"]
            } else {
                [
                    "prefetch_wide_hc256",
                    "prefetch_wide_hc512",
                    "prefetch_wide_hc1024",
                ]
            },
            Format::Planar8,
            [16, 32, 64],
            "hc_260",
        )
    } else if large && rows == 41408 {
        (
            if n <= 4 {
                ["fixed256_q6", "fixed512_q6", "fixed1024_q6"]
            } else {
                [
                    "speed_wide_q6_256",
                    "speed_wide_q6_512",
                    "speed_wide_q6_1024",
                ]
            },
            Format::Q6K,
            [16, 32, 64],
            "q6_vocab",
        )
    } else if large && n <= 4 {
        (
            ["vector256_q5", "vector512_q5", "vector1024_q5"],
            Format::Q5K,
            [32, 64, 128],
            "q5_12288",
        )
    } else if large {
        (
            [
                "speed_wide_q5_256",
                "speed_wide_q5_512",
                "speed_wide_q5_1024",
            ],
            Format::Q5K,
            [16, 32, 64],
            "q5_12288",
        )
    } else if extended && mix && n <= 4 {
        (
            [
                "short_hc_mix_q6",
                "even256_mix",
                if gpu.supports_group(512) {
                    "even512_mix"
                } else {
                    "even256_mix"
                },
            ],
            Format::Q6K,
            [8, 32, if gpu.supports_group(512) { 64 } else { 32 }],
            "mix_8192",
        )
    } else if extended && mix {
        (
            ["block_hc_mix_wide", "even256_mix_wide", "block_hc_mix_wide"],
            Format::Q6K,
            [8, 32, 8],
            "mix_8192",
        )
    } else if extended && hc && n <= 4 {
        (
            ["prefetch_hc_down", "hc_direct256", "hc_pipeline256"],
            Format::Planar8,
            [8, 16, 16],
            "hc_260",
        )
    } else if extended && hc {
        (
            [
                "prefetch_wide_hc_down",
                "prefetch_wide_hc256",
                "prefetch_wide_hc_down",
            ],
            Format::Planar8,
            [8, 16, 8],
            "hc_260",
        )
    } else if extended && rows == 41408 {
        (
            ["speed_wide_q6", "speed_wide_q6_256", "speed_wide_q6"],
            Format::Q6K,
            [8, 16, 8],
            "q6_vocab",
        )
    } else if extended {
        ensure!(rows == 12288 && n > 4);
        (
            ["speed_wide_q5", "speed_wide_q5_256", "speed_wide_q5"],
            Format::Q5K,
            [8, 16, 8],
            "q5_12288",
        )
    } else if alternate && mix {
        (
            ["short_hc_mix_q6", "even128_mix", "even256_mix"],
            Format::Q6K,
            [8, 16, 32],
            "mix_8192",
        )
    } else if alternate && hc {
        (
            ["prefetch_hc_down", "hc_pipeline", "hc_split_tokens"],
            Format::Planar8,
            [8, 8, 4],
            "hc_260",
        )
    } else if alternate && rows == 41408 {
        (
            [
                if n == 2 { "dual_q6" } else { "speed_multi_q6" },
                "fixed128_q6",
                "fixed256_q6",
            ],
            Format::Q6K,
            [if n == 2 { 16 } else { 8 }, 8, 16],
            "q6_vocab",
        )
    } else if alternate {
        ensure!(rows == 12288);
        (
            [
                if n == 3 { "dual_q5" } else { "vector_q5" },
                "vector256_q5",
                "ahead_q5",
            ],
            Format::Q5K,
            [16, 32, 16],
            "q5_12288",
        )
    } else if hc {
        (
            ["prefetch_hc_down", "hc_shuffle", "hc_small"],
            Format::Planar8,
            [8, 8, 2],
            "hc_260",
        )
    } else {
        (
            ["dual_q5", "vector_q5", "single_q5"],
            Format::Q5K,
            [16, 16, 8],
            if rows == 2048 { "q5_2048" } else { "q5_12288" },
        )
    };
    if large && !gpu.supports_group(1024) {
        names[2] = names[0];
        div[2] = div[0];
    }
    let (data, _) = fixture(if hc { Format::Q8_0 } else { fmt }, rows, cols)?;
    let mats = (0..L)
        .map(|_| gpu.upload(&data, rows, cols, fmt))
        .collect::<Result<Vec<_>>>()?;
    let xs = random(n * if mix { 320 } else { cols }, 129571);
    let norm = random(if mix { 8192 * n } else { 0 }, 75934828);
    let mut rs = vec![];
    let weights = mats
        .iter()
        .map(|m| add(&mut rs, Resource::Matrix(m)))
        .collect::<Vec<_>>();
    let x = add(&mut rs, Resource::Floats(&xs));
    let mix_input = if mix {
        Some(add(&mut rs, Resource::Floats(&norm)))
    } else {
        None
    };
    let size = if hc {
        n * 320
    } else if mix {
        2048 * n
    } else {
        rows * n
    };
    let mut outputs = (0..L)
        .map(|_| add(&mut rs, Resource::State(size + 64)))
        .collect::<Vec<_>>();
    if hc {
        outputs.extend((0..L).map(|_| add(&mut rs, Resource::State(64 * n + 64))));
    }
    let mut ops = vec![];
    for (k, &kernel) in names.iter().enumerate() {
        for i in 0..L {
            let mut inputs = vec![weights[i], x, outputs[i]];
            let mut push = vec![n as u32];
            if let Some(slot) = mix_input {
                inputs.insert(2, slot);
            } else if hc {
                inputs.push(outputs[i + L]);
            } else {
                push.extend_from_slice(&[
                    rows as u32,
                    cols as u32,
                    fmt as u32,
                    cols as u32,
                    rows as u32,
                ]);
            }
            ops.push(Op {
                kernel,
                groups: if mix {
                    [2048u32 / div[k] as u32, if div[k] == 8 { 1 } else { 2 }, 1]
                } else {
                    [rows.div_ceil(div[k]) as u32, 1, 1]
                },
                inputs,
                push,
            });
        }
    }
    let seq = Sequence::record(gpu, rs, &ops, &[0, L, 2 * L])?;
    Ok(Trial {
        names,
        shape,
        n,
        outputs,
        routes: Vec::new(),
        size,
        seq,
    })
}

#[test]
#[ignore = "requires Arc B390 and dense Q5 and HC kernels"]
fn dense_b390() -> Result<()> {
    let gpu = Gpu::new(16)?;
    let mut errors = 0;
    for n in 2..=4 {
        for (rows, cols) in [(12288, 2048), (2048, 4096), (260, 8192)] {
            errors += additional(&gpu, n, rows, cols)?.run(&gpu, 0)?;
        }
    }
    ensure!(errors == 0, "{errors} differences in dense kernels");
    Ok(())
}

#[test]
#[ignore = "requires Arc B390 and wide IQ4 kernels"]
fn wide_b390() -> Result<()> {
    let gpu = Gpu::new(16)?;
    let mut errors = 0;
    for n in [5, 6, 7, 8, 16] {
        for gate in [true, false] {
            let mut trial = experts(&gpu, n, gate)?;
            for overlap in [0, 4, 8] {
                errors += trial.run(&gpu, overlap)?;
            }
        }
    }
    ensure!(errors == 0, "{errors} wide route discrepancies");
    Ok(())
}

#[test]
#[ignore = "requires Arc B390 and vector kernels"]
fn vector_b390() -> Result<()> {
    let gpu = Gpu::new(16)?;
    ensure!(gpu.supports_group(256));
    let mut errors = 0;
    for n in 2..=4 {
        for (r, c) in [(41408, 2048), (12288, 2048), (260, 8192), (8192, 256)] {
            errors += projection_set(&gpu, n, r, c, true)?.run(&gpu, 0)?;
        }
        let mut d = expert_set(&gpu, n, false, true)?;
        for overlap in [0, 4, 8] {
            errors += d.run(&gpu, overlap)?;
        }
    }
    ensure!(errors == 0, "{errors} bit differences in vector kernels");
    Ok(())
}

#[test]
#[ignore = "requires Arc B390 and expanded multi-row kernels"]
fn sizes_b390() -> Result<()> {
    let gpu = Gpu::new(16)?;
    ensure!(gpu.supports_group(256));
    let mut errors = 0;
    for n in [2, 3, 4, 5, 6, 7, 8, 16] {
        for (r, c) in [(8192, 2048), (2048, 4096)] {
            errors += only8(&gpu, n, r, c, true)?.run(&gpu, 0)?;
        }
        if n == 16 {
            continue;
        }
        for (r, c) in [(260, 8192), (8192, 256), (41408, 2048), (12288, 2048)] {
            if n <= 4 && c == 2048 {
                continue;
            }
            errors += extended_set(&gpu, n, r, c, true, true)?.run(&gpu, 0)?;
        }
    }
    ensure!(errors == 0, "{errors} differences in expanded kernels");
    Ok(())
}

#[test]
#[ignore = "requires Arc B390 and 512-thread groups"]
fn large_b390() -> Result<()> {
    let gpu = Gpu::new(16)?;
    eprintln!(
        "SIMD16 WG512={} WG1024={} max_subgroups={}",
        gpu.supports_group(512),
        gpu.supports_group(1024),
        gpu.ctx.max_subgroups
    );
    ensure!(gpu.supports_group(512));
    let mut errors = 0;
    for n in [2, 3, 4, 5, 6, 7, 8, 16] {
        for gate in [true, false] {
            if !gate && n == 16 {
                continue;
            }
            let mut trial = compare_expert(&gpu, n, gate, false, true)?;
            for overlap in [0, 4, 8] {
                errors += trial.run(&gpu, overlap)?;
            }
        }
        for (r, c) in [(8192, 2048), (2048, 4096)] {
            errors += compare8(&gpu, n, r, c, false, true)?.run(&gpu, 0)?;
        }
        if n == 16 {
            continue;
        }
        for (r, c) in [(260, 8192), (8192, 256), (41408, 2048), (12288, 2048)] {
            errors += compare_projection(&gpu, n, r, c, false, false, true)?.run(&gpu, 0)?;
        }
    }
    ensure!(errors == 0, "{errors} differences in large groups");
    Ok(())
}

#[test]
#[ignore = "requires Arc B390, 512-thread workgroups and 16 KiB of SLM"]
fn local_b390() -> Result<()> {
    let gpu = Gpu::new(16)?;
    ensure!(gpu.supports_group(512) && gpu.supports_slm(16 * 1024));
    let mut errors = 0;
    for n in [2, 3, 4, 5, 6, 7, 8, 16] {
        let control = if n <= 4 {
            "group512_gate"
        } else {
            "wide_group512_gate"
        };
        let gates = [control, "local_pair_gate", "banked_pair_gate"];
        let downs = ["shuffle512_pair_down", "ahead_pair_down", "codes_pair_down"];
        for gate in [true, false] {
            // As in large_b390, g124 verifies the full sixteen-row gate
            // but executes down twice using the existing eight-row views.
            if !gate && n == 16 {
                continue;
            }
            let mut trial = if gate {
                expert_trial(&gpu, n, true, gates, [16; 3])?
            } else {
                expert_trial(&gpu, n, false, downs, [32; 3])?
            };
            for overlap in [0, 4, 8] {
                errors += trial.run(&gpu, overlap)?;
            }
        }
    }
    ensure!(errors == 0, "{errors} differences in local expert kernels");
    Ok(())
}

// Both sweeps use exactly the g128 local_pair_gate control. Keep the same
// matrices, slots, guard checks, warm-up and timing order as local_b390.
fn pair_sweep(names: [&'static str; 3], groups: [u32; 3], threads: u32, slm: u32) -> Result<()> {
    let gpu = Gpu::new(16)?;
    ensure!(gpu.supports_group(threads) && gpu.supports_slm(slm));
    let mut errors = 0;
    for n in [2, 3, 4, 5, 6, 7, 8, 16] {
        let mut trial = expert_trial(&gpu, n, true, names, groups)?;
        for overlap in [0, 4, 8] {
            errors += trial.run(&gpu, overlap)?;
        }
    }
    ensure!(errors == 0, "{errors} differences in local IQ4_XS gates");
    Ok(())
}

#[test]
#[ignore = "requires Arc B390 and 1024-thread workgroups"]
fn pair_sizes_b390() -> Result<()> {
    pair_sweep(
        [
            "local_pair_gate",
            "local256_pair_gate",
            "local1024_pair_gate",
        ],
        [16, 32, 8],
        1024,
        1024,
    )
}

#[test]
#[ignore = "requires Arc B390, 512-thread workgroups and 2 KiB of SLM"]
fn pair_rows_b390() -> Result<()> {
    pair_sweep(
        ["local_pair_gate", "local_dual_gate", "local_split_gate"],
        [16, 8, 16],
        512,
        2048,
    )
}

// One sequence reuses the same bindings, including garbage in padded
// columns. Check candidate IDs and the exact normalised probabilities as
// well as all 512 shared results, sigmoid values and router rows.
fn shared_set(gpu: &Gpu, n: usize, kind: usize) -> Result<Trial> {
    let (names, threads, shape) = match kind {
        0 => (
            ["shared_bf_router", "bf256_router", "bf512_router"],
            [128, 256, 512],
            "bf_router",
        ),
        1 => (
            ["shared_top8", "shared256_top8", "shared512_top8"],
            [128, 256, 512],
            "swiglu",
        ),
        2 => (
            ["shared_top8", "regs128_top8", "regs256_top8"],
            [128, 128, 256],
            "regs",
        ),
        4 => (
            ["regs512_top8", "regs1024_top8", "shared512_top8"],
            [512, 1024, 512],
            "regs_large",
        ),
        5 => (
            ["bf256_router", "bf512_router", "bf1024_router"],
            [256, 512, 1024],
            "bf_router",
        ),
        _ => (
            ["shared_top8", "regs256_top8", "regs512_top8"],
            [128, 256, 512],
            "regs_large",
        ),
    };
    let router = matches!(kind, 0 | 5);
    let (gate, _) = fixture(Format::Q8_0, 512, 2048)?;
    let mut up = gate.clone();
    up.rotate_left(34 * 64 * 97);
    let weights = random(256 * 2048, 9132)
        .into_iter()
        .flat_map(|f| ((f.to_bits() >> 16) as u16).to_le_bytes())
        .collect::<Vec<_>>();
    let x = random(L * n * 2048, 743597);
    let mut scores = random(L * n * 320, 73489);
    for (i, row) in scores.chunks_exact_mut(320).enumerate() {
        match i % 6 {
            0 => row[..256].fill(0.),
            1 => {
                for (j, a) in row.iter_mut().enumerate() {
                    *a = (j % 7) as f32;
                }
            }
            2 => {
                row[111] = f32::NAN;
                row[23] = f32::INFINITY;
                row[65] = f32::NEG_INFINITY;
            }
            3 => {
                row[..256].fill(-300.);
                row[183] = 300.;
            }
            4 => {
                for j in (1..256).step_by(16) {
                    row[j] = 4.;
                }
            }
            _ => {}
        }
    }
    let mut rs = Vec::new();
    let mut inputs = vec![];
    let mut outputs = vec![];
    for i in 0..L {
        let input = add(
            &mut rs,
            Resource::Floats(&x[i * n * 2048..(i + 1) * n * 2048]),
        );
        if router {
            let bf = add(&mut rs, Resource::Bytes(&weights));
            let aux = add(&mut rs, Resource::Floats(&x[i * 2048..(i + 1) * 2048]));
            let out = add(&mut rs, Resource::State(320 * n + 64));
            outputs.push(out);
            inputs.push(vec![input, bf, aux, out]);
        } else {
            let logits = add(
                &mut rs,
                Resource::Floats(&scores[i * n * 320..(i + 1) * n * 320]),
            );
            let routes = add(&mut rs, Resource::State(64 * n + 64));
            let g = add(&mut rs, Resource::Bytes(&gate));
            let u = add(&mut rs, Resource::Bytes(&up));
            let mid = add(&mut rs, Resource::State(512 * n + 64));
            outputs.extend([routes, mid]);
            inputs.push(vec![logits, routes, g, u, input, mid]);
        }
    }
    let mut ops = vec![];
    for (k, &kernel) in names.iter().enumerate() {
        let count = if router { 256 } else { 512 };
        let groups = [1 + count / (threads[k] / 16), 1, 1];
        for bindings in &inputs {
            ops.push(Op {
                kernel,
                groups,
                inputs: bindings.clone(),
                push: vec![n as u32],
            });
        }
    }
    let seq = Sequence::record(gpu, rs, &ops, &[0, L, 2 * L])?;
    Ok(Trial {
        seq,
        shape,
        n,
        names,
        outputs,
        routes: Vec::new(),
        size: 0,
    })
}

#[test]
#[ignore = "requires Arc B390 and shared projection kernels"]
fn shared_b390() -> Result<()> {
    let gpu = Gpu::new(16)?;
    ensure!(gpu.supports_group(512));
    let mut errors = 0;
    for n in 2..=8 {
        for kind in 0..4 {
            errors += shared_set(&gpu, n, kind)?.run(&gpu, 0)?;
        }
    }
    ensure!(errors == 0, "{errors} shared mismatches");
    Ok(())
}

#[test]
#[ignore = "requires Arc B390 with 1024 threads"]
fn maximum_shared_b390() -> Result<()> {
    let gpu = Gpu::new(16)?;
    ensure!(gpu.supports_group(1024));
    let mut errors = 0;
    for n in 2..=8 {
        for kind in [4, 5] {
            errors += shared_set(&gpu, n, kind)?.run(&gpu, 0)?;
        }
    }
    ensure!(errors == 0, "{errors} large shared mismatches");
    Ok(())
}
