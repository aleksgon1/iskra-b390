//! Dispatch all eight selected Qwen4 experts without readback between matrices.
//! Queue submission, descriptor updates and host scratch storage are protected
//! by the same lock as ordinary GEMV and XMX work.
use super::*;

const HIDDEN: usize = 2048;
const INTERMEDIATE: usize = 512;
const SELECTED: usize = 8;
const MAX_BATCH: usize = 128;
const ROUTES: usize = MAX_BATCH * SELECTED;
// Q4_K rows have just two blocks. On B390 the paired reduction consistently
// benefits from SIMD16, even when the larger IQ4_XS rows use SIMD32.
const PAIR_DOWN_WIDTH: u32 = 16;

pub(super) struct Moe {
    ctx: Arc<ContextVk>,
    aligned: bool,
    bindings: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    gate: vk::Pipeline,
    gate_pair: vk::Pipeline,
    down: vk::Pipeline,
    down_pair: vk::Pipeline,
    merge: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    route: Buffer,
    mid: Buffer,
    parts: Buffer,
}

impl Drop for Moe {
    fn drop(&mut self) {
        // All dispatches are synchronous, and Work waits for the device before
        // dropping this field. Null handles cover partial construction.
        let dev = &self.ctx.dev;
        unsafe {
            dev.destroy_descriptor_pool(self.pool, None);
            dev.destroy_pipeline(self.merge, None);
            dev.destroy_pipeline(self.down_pair, None);
            dev.destroy_pipeline(self.down, None);
            dev.destroy_pipeline(self.gate_pair, None);
            dev.destroy_pipeline(self.gate, None);
            dev.destroy_pipeline_layout(self.layout, None);
            dev.destroy_descriptor_set_layout(self.bindings, None);
        }
    }
}

impl Moe {
    fn new(ctx: &Arc<ContextVk>, width: u32, aligned: bool) -> Result<Self> {
        let dev = &ctx.dev;
        let mut me = Self {
            ctx: ctx.clone(),
            aligned,
            bindings: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            gate: vk::Pipeline::null(),
            gate_pair: vk::Pipeline::null(),
            down: vk::Pipeline::null(),
            down_pair: vk::Pipeline::null(),
            merge: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            route: Buffer::new(ctx, ROUTES * 16, false)?,
            mid: Buffer::new(ctx, MAX_BATCH * SELECTED * INTERMEDIATE * 4, false)?,
            parts: Buffer::new(ctx, ROUTES * HIDDEN * 4, false)?,
        };
        unsafe {
            let bindings = [0, 1, 2, 3, 4, 5, 6, 7].map(|id| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(id)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            });
            me.bindings = dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let sets = [me.bindings];
            me.layout = dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&sets),
                None,
            )?;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(8)];
            me.pool = dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )?;
            me.set = dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(me.pool)
                    .set_layouts(&sets),
            )?[0];
            let (single, paired) = if aligned {
                ("moe_gate_aligned", "moe_gate_pair_aligned")
            } else {
                ("moe_gate", "moe_gate_pair")
            };
            let modules = Modules::load(
                ctx,
                &[single, paired, "moe_down", "moe_down_pair", "moe_merge"],
                "MoE",
            )?;
            me.gate = modules.pipeline(single, width, me.layout)?;
            me.gate_pair = modules.pipeline(paired, width, me.layout)?;
            me.down = modules.pipeline("moe_down", width, me.layout)?;
            me.down_pair = modules.pipeline("moe_down_pair", PAIR_DOWN_WIDTH, me.layout)?;
            me.merge = modules.pipeline("moe_merge", width, me.layout)?;
        }
        Ok(me)
    }
}

// One pass through the token-major plan; each slot is written exactly once.
// The final slot of any odd-length list doubles as its own padding.
fn pair_routes(ids: &[usize], pairs: &mut [[u32; 2]; ROUTES]) -> usize {
    let mut pending = [u32::MAX; 256];
    let mut count = 0;
    for (i, &expert) in ids.iter().enumerate() {
        let slot = &mut pending[expert];
        if *slot == u32::MAX {
            *slot = i as u32;
        } else {
            pairs[count] = [*slot, i as u32];
            count += 1;
            *slot = u32::MAX;
        }
    }
    for slot in pending {
        if slot != u32::MAX {
            pairs[count] = [slot, slot];
            count += 1;
        }
    }
    count
}

// At least a quarter of the reads must be shared to offset the cost
// of running a wider per-row program for the remaining singletons.
fn prefer_pairs(count: usize, routes: usize) -> bool {
    count != 0 && 4 * count <= 3 * routes
}

impl Gpu {
    // A streamed prefill must use the full batch's reduction order even
    // when the two occurrences of an expert land in different uploads.
    pub(crate) fn moe_paired(ids: &[usize]) -> Result<bool> {
        ensure!(
            (SELECTED..=ROUTES).contains(&ids.len())
                && ids.len().is_multiple_of(SELECTED)
                && ids.iter().all(|&id| id < 256),
            "invalid MoE routes"
        );
        Ok(
            ids.len() > SELECTED
                && prefer_pairs(pair_routes(ids, &mut [[0; 2]; ROUTES]), ids.len()),
        )
    }

    /// `x` and `out` have n rows of 2048 values. Indices and normalized
    /// coefficients are token-major rows of 8, supplied by the original router.
    /// Weights contain complete expert stacks for one decoder layer.
    #[allow(clippy::too_many_arguments)]
    pub fn moe(
        &self,
        gate: &Matrix,
        up: &Matrix,
        down: &Matrix,
        x: &[f32],
        ids: &[usize],
        coeffs: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        self.moe_dispatch(gate, up, down, x, ids, coeffs, out, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_dispatch(
        &self,
        gate: &Matrix,
        up: &Matrix,
        down: &Matrix,
        x: &[f32],
        ids: &[usize],
        coeffs: &[f32],
        out: &mut [f32],
        force_pairs: Option<bool>,
    ) -> Result<()> {
        let n = x.len() / HIDDEN;
        ensure!(
            (1..=MAX_BATCH).contains(&n)
                && x.len() == n * HIDDEN
                && out.len() == x.len()
                && ids.len() == n * SELECTED
                && coeffs.len() == ids.len(),
            "invalid MoE batch dimensions"
        );
        let experts = gate.rows / INTERMEDIATE;
        ensure!(
            (SELECTED..=256).contains(&experts)
                && ids.iter().all(|&v| v < experts)
                && coeffs.iter().all(|v| v.is_finite()),
            "invalid MoE route"
        );
        // Read the actual matrix layout, including after the short graph
        // has been dropped. Never infer it from the current environment.
        let aligned = gate.is_iq_aligned();
        let gate_format = if aligned {
            ensure!(self.width == 16, "aligned IQ4_XS requires SIMD16");
            Format::AlignedIq4Xs
        } else {
            Format::Iq4Xs
        };
        for (matrix, k, d, ty) in [
            (gate, HIDDEN, INTERMEDIATE, gate_format),
            (up, HIDDEN, INTERMEDIATE, gate_format),
            (down, INTERMEDIATE, HIDDEN, Format::Q4K),
        ] {
            ensure!(
                Arc::ptr_eq(&matrix.weights.ctx, &self.ctx)
                    && matrix.cols == k
                    && matrix.rows == experts * d
                    && matrix.format == ty,
                "unexpected MoE matrix or device"
            );
        }
        let mut pairs = [[0u32; 2]; ROUTES];
        let count = if force_pairs.unwrap_or(n > 1) {
            pair_routes(ids, &mut pairs)
        } else {
            0
        };
        let paired = force_pairs.unwrap_or_else(|| prefer_pairs(count, ids.len()));
        let mut guard = self
            .work
            .lock()
            .map_err(|_| anyhow::anyhow!("GPU queue poisoned"))?;
        let w = &mut *guard;
        if w.moe.as_ref().is_none_or(|m| m.aligned != aligned) {
            w.moe = Some(Moe::new(&self.ctx, self.width, aligned)?);
        }
        if w.input.bytes < size_of_val(x) {
            w.input = Buffer::new(&self.ctx, MAX_BATCH * HIDDEN * 4, false)?;
        }
        if w.output.bytes < size_of_val(out) {
            w.output = Buffer::new(&self.ctx, MAX_BATCH * HIDDEN * 4, true)?;
        }
        let m = w.moe.as_ref().unwrap();
        let dev = &self.ctx.dev;
        let cmd = w.command;
        let buffers = [
            gate.weights.descriptor(),
            up.weights.descriptor(),
            down.weights.descriptor(),
            w.input.descriptor(),
            m.route.descriptor(),
            m.mid.descriptor(),
            w.output.descriptor(),
            m.parts.descriptor(),
        ];
        let writes = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(m.set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&buffers[i]))
        });
        let groups = 128 / self.width;
        // SAFETY: descriptor buffers stay alive, all indices, dimensions and
        // byte ranges were checked above, and mapped buffers are coherent.
        // Submission completes before any host access to output.
        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr().cast(), w.input.mapped, size_of_val(x));
            let routes = m.route.mapped.cast::<[u32; 2]>();
            for (i, (&id, &p)) in ids.iter().zip(coeffs).enumerate() {
                routes.add(i).write([id as u32, p.to_bits()]);
            }
            if paired {
                ptr::copy_nonoverlapping(pairs.as_ptr(), routes.add(ROUTES), count);
            }
            dev.update_descriptor_sets(&writes, &[]);
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                m.layout,
                0,
                &[m.set],
                &[],
            );
            let (pipeline, rows) = if paired {
                (m.gate_pair, count)
            } else {
                (m.gate, ids.len())
            };
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            dev.cmd_dispatch(cmd, INTERMEDIATE as u32 / groups, rows as u32, 1);
            let barrier = || {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                    &[],
                    &[],
                )
            };
            barrier();
            if paired {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, m.down_pair);
                dev.cmd_dispatch(
                    cmd,
                    HIDDEN as u32 / (128 / PAIR_DOWN_WIDTH),
                    count as u32,
                    1,
                );
                barrier();
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, m.merge);
                dev.cmd_dispatch(cmd, HIDDEN as u32 / 4 / 128, n as u32, 1);
            } else {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, m.down);
                dev.cmd_dispatch(cmd, HIDDEN as u32 / groups, n as u32, 1);
            }
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)],
                &[],
                &[],
            );
            dev.end_command_buffer(cmd)?;
            let commands = [cmd];
            dev.reset_fences(&[w.fence])?;
            dev.queue_submit(
                self.ctx.queue,
                &[vk::SubmitInfo::default().command_buffers(&commands)],
                w.fence,
            )?;
            if let Err(e) = dev.wait_for_fences(&[w.fence], true, u64::MAX) {
                let _ = dev.device_wait_idle();
                return Err(e.into());
            }
            ptr::copy_nonoverlapping(w.output.mapped, out.as_mut_ptr().cast(), size_of_val(out));
        }
        Ok(())
    }
}

/// Reference route includes repeated expert IDs across consecutive tokens,
/// a nontrivial permutation and different probabilities per token. The CPU
/// oracle expands one row at a time instead of reusing the shader's formulas.
pub(super) fn verify(gpu: &Gpu) -> Result<()> {
    let experts = 9;
    let (g, mut x) = fixture(Format::Iq4Xs, experts * INTERMEDIATE, HIDDEN)?;
    let mut u = g.clone();
    u.rotate_left(136 * 13);
    let (d, _) = fixture(Format::Q4K, experts * HIDDEN, INTERMEDIATE)?;
    x.iter_mut().for_each(|v| *v *= 0.007);
    x.extend((0..HIDDEN).map(|i| (((71 * i + 9) % 101) as f32 - 50.) * 0.0001));
    let gate = gpu.upload(&g, experts * INTERMEDIATE, HIDDEN, Format::Iq4Xs)?;
    let up = gpu.upload(&u, experts * INTERMEDIATE, HIDDEN, Format::Iq4Xs)?;
    let down = gpu.upload(&d, experts * HIDDEN, INTERMEDIATE, Format::Q4K)?;
    let ids = [8, 0, 4, 2, 5, 1, 7, 6, 0, 2, 6, 8, 3, 1, 7, 4];
    let coeffs: Vec<f32> = (1..=8)
        .chain((1..=8).rev())
        .map(|i| i as f32 / 36.)
        .collect();
    let mut y = vec![f32::NAN; x.len()];
    let mut bad_ids = ids;
    bad_ids[0] = experts;
    ensure!(
        gpu.moe(&gate, &up, &down, &x, &bad_ids, &coeffs, &mut y)
            .is_err(),
        "out-of-range routing check"
    );
    gpu.moe(&gate, &up, &down, &x, &ids, &coeffs, &mut y)?;
    let mut decoded = vec![0.; HIDDEN];
    let mut dot = |ty: GgmlType, data: &[u8], index: usize, values: &[f32]| {
        let k = values.len();
        let stride = ty.row_bytes(k).unwrap();
        dequantize_row(
            ty,
            &data[index * stride..(index + 1) * stride],
            &mut decoded[..k],
            k,
        );
        decoded
            .iter()
            .zip(values)
            .map(|(&w, &v)| f64::from(w) * f64::from(v))
            .sum::<f64>() as f32
    };
    let mut expected = vec![0f64; x.len()];
    let mut mid = vec![0.; INTERMEDIATE];
    for (token, xrow) in x.chunks_exact(HIDDEN).enumerate() {
        for i in token * SELECTED..(token + 1) * SELECTED {
            let expert = ids[i];
            for (j, v) in mid.iter_mut().enumerate() {
                let row = expert * INTERMEDIATE + j;
                let gate = dot(GgmlType::IQ4XS, &g, row, xrow);
                let up = dot(GgmlType::IQ4XS, &u, row, xrow);
                *v = gate / (1. + (-gate).exp()) * up;
            }
            for j in 0..HIDDEN {
                let v = dot(GgmlType::Q4K, &d, expert * HIDDEN + j, &mid);
                expected[token * HIDDEN + j] += f64::from(v) * f64::from(coeffs[i]);
            }
        }
    }
    let compare = |actual: &[f32]| -> Result<(f64, f64)> {
        let mut abs = 0f64;
        let mut delta = 0f64;
        let mut norm = 0f64;
        for (&got, &reference) in actual.iter().zip(&expected) {
            let err = f64::from(got) - reference;
            abs = abs.max(err.abs());
            delta += err * err;
            norm += reference * reference;
        }
        let relative = (delta / norm).sqrt();
        ensure!(
            relative < 2e-5,
            "MoE parity check failed relative_l2={relative:e}, max_abs={abs:e}"
        );
        Ok((relative, abs))
    };
    let (relative, abs) = compare(&y)?;
    let mut times = [0.0; 19];
    for t in &mut times {
        let start = Instant::now();
        gpu.moe(
            &gate,
            &up,
            &down,
            &x[..HIDDEN],
            &ids[..SELECTED],
            &coeffs[..SELECTED],
            &mut y[..HIDDEN],
        )?;
        *t = start.elapsed().as_secs_f64() * 1e6;
    }
    let (decode, _) = compare(&y[..HIDDEN])?;
    times.sort_by(f64::total_cmp);
    println!(
        "SIMD{} MoE IQ4_XS × Q4_K 8 experts CPU parity OK rel_l2={relative:.3e} max_abs={abs:.3e} batch1 rel_l2={decode:.3e} p50={:.1} us",
        gpu.width, times[9]
    );
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires Arc B390 and compiled kernel.spv"]
fn moe_on_b390() -> Result<()> {
    for width in [16, 32] {
        verify(&Gpu::new(width)?)?;
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn pair_plan() {
    let mut pairs = [[0u32; 2]; ROUTES];
    for n in [8, 16, 56, 128, 512, ROUTES] {
        let ids = (0..n)
            .map(|i| (i * 31 + i / 8 * 17) % 256)
            .collect::<Vec<_>>();
        let count = pair_routes(&ids, &mut pairs);
        let mut seen = vec![0; n];
        for &[a, b] in &pairs[..count] {
            assert_eq!(ids[a as usize], ids[b as usize]);
            seen[a as usize] += 1;
            if a != b {
                seen[b as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&v| v == 1));
    }
}

#[cfg(test)]
#[test]
fn streaming_keeps_the_full_batch_reduction() -> Result<()> {
    // Matching routes all fall in different four-token uploads.
    let ids: Vec<_> = (0..32).chain(0..32).chain(0..8).collect();
    assert!(Gpu::moe_paired(&ids)?);
    for part in ids.chunks(4 * SELECTED) {
        assert!(!Gpu::moe_paired(part)?);
        let mut pairs = [[0; 2]; ROUTES];
        let count = pair_routes(part, &mut pairs);
        assert_eq!(count, part.len());
        for (slot, &pair) in pairs[..count].iter().enumerate() {
            assert_eq!(pair, [slot as u32; 2]);
        }
    }
    // The reverse also occurs: a local upload would pick pairs despite
    // the original batch being mostly disjoint.
    let disjoint: Vec<_> = (0..8).cycle().take(32).chain(8..72).collect();
    assert!(!Gpu::moe_paired(&disjoint)?);
    assert!(Gpu::moe_paired(&disjoint[..32])?);
    assert!(Gpu::moe_paired(&[256; SELECTED]).is_err());
    assert!(Gpu::moe_paired(&[1; ROUTES + SELECTED]).is_err());
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires Arc B390 and compiled kernel.spv"]
fn moe_pairs_split_across_uploads() -> Result<()> {
    let gpu = Gpu::new(16)?;
    let experts = 32;
    let (mut g, _) = fixture(Format::Iq4Xs, experts * INTERMEDIATE, HIDDEN)?;
    let gate = gpu.upload(&g, experts * INTERMEDIATE, HIDDEN, Format::Iq4Xs)?;
    g.rotate_left(136 * 13);
    let up = gpu.upload(&g, experts * INTERMEDIATE, HIDDEN, Format::Iq4Xs)?;
    drop(g);
    let (d, _) = fixture(Format::Q4K, experts * HIDDEN, INTERMEDIATE)?;
    let down = gpu.upload(&d, experts * HIDDEN, INTERMEDIATE, Format::Q4K)?;
    drop(d);
    let ids: Vec<_> = (0..32).chain(0..32).chain(0..8).collect();
    let paired = Gpu::moe_paired(&ids)?;
    assert!(paired);
    let x: Vec<_> = (0..9 * HIDDEN)
        .map(|i| (((i * 71 + 9) % 101) as f32 - 50.) * 0.0001)
        .collect();
    let weights: Vec<_> = (0..ids.len()).map(|i| (i % 8 + 1) as f32 / 36.).collect();
    let mut expected = vec![f32::NAN; x.len()];
    let mut actual = vec![f32::NAN; x.len()];
    gpu.moe(&gate, &up, &down, &x, &ids, &weights, &mut expected)?;
    for (i, part) in ids.chunks(4 * SELECTED).enumerate() {
        let first = i * 4;
        let range = first * HIDDEN..(first + part.len() / SELECTED) * HIDDEN;
        gpu.moe_dispatch(
            &gate,
            &up,
            &down,
            &x[range.clone()],
            part,
            &weights[first * SELECTED..first * SELECTED + part.len()],
            &mut actual[range],
            Some(paired),
        )?;
    }
    assert!(expected.iter().all(|v| v.is_finite()));
    assert!(
        expected
            .iter()
            .zip(actual)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "GPU prefill comparison, requires B390"]
fn moe_pair_benchmark() -> Result<()> {
    const EXPERTS: usize = 64;
    let (mut g, mut x) = fixture(Format::Iq4Xs, EXPERTS * INTERMEDIATE, HIDDEN)?;
    let (d, _) = fixture(Format::Q4K, EXPERTS * HIDDEN, INTERMEDIATE)?;
    let mut seed = 31415u32;
    x.resize(HIDDEN * MAX_BATCH, 0.);
    for v in &mut x {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = (seed as i32) as f32 * 3e-12;
    }
    let mut ids = Vec::new();
    for _ in 0..MAX_BATCH {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let start = (seed >> 12) as usize;
        let offset = (seed >> 17) as usize | 1;
        for i in 0..SELECTED {
            ids.push((start + i * offset) % EXPERTS);
        }
    }
    let probs = vec![0.125; ROUTES];
    for width in [16, 32] {
        let gpu = Gpu::new(width)?;
        let gate = gpu.upload(&g, EXPERTS * INTERMEDIATE, HIDDEN, Format::Iq4Xs)?;
        g.rotate_left(136 * 17);
        let up = gpu.upload(&g, EXPERTS * INTERMEDIATE, HIDDEN, Format::Iq4Xs)?;
        g.rotate_right(136 * 17);
        let down = gpu.upload(&d, EXPERTS * HIDDEN, INTERMEDIATE, Format::Q4K)?;
        for n in [32, MAX_BATCH] {
            let ids = &ids[..SELECTED * n];
            let probs = &probs[..SELECTED * n];
            let x = &x[..HIDDEN * n];
            let count = pair_routes(ids, &mut [[0; 2]; ROUTES]);
            ensure!(count * 4 <= 3 * ids.len(), "test does not activate pairing");
            let mut y = vec![vec![f32::NAN; x.len()]; 2];
            let mut times = [vec![], vec![]];
            for i in 0..10 {
                for a in 0..2 {
                    let j = (a + i) % 2;
                    let t = Instant::now();
                    gpu.moe_dispatch(&gate, &up, &down, x, ids, probs, &mut y[j], Some(j == 1))?;
                    if i > 0 {
                        times[j].push(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
            }
            let mut error = 0.;
            let mut norm = 0.;
            for (&a, &b) in y[0].iter().zip(&y[1]) {
                error += f64::from(a - b).powi(2);
                norm += f64::from(a).powi(2);
            }
            let relative = (error / norm).sqrt();
            ensure!(relative < 2e-5, "MoE batch mismatch {relative}");
            for values in &mut times {
                values.sort_by(f64::total_cmp);
            }
            println!(
                "SIMD{width} MoE N={n} {} routes -> {count} pairs, ungrouped p50={:.3} ms grouped p50={:.3} ms rel_l2={relative:.3e}",
                ids.len(),
                times[0][4],
                times[1][4]
            );
        }
    }
    Ok(())
}
