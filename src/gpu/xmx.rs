//! Xe3 subgroup matrix operations for prefill.
use super::{Buffer, Format, Gpu, Matrix, Modules, Work, fixture, vk};
use anyhow::{Result, ensure};
use ocak_gguf::quant::dequantize_row;
use std::{ptr, sync::Arc, time::Instant};

impl Work {
    fn prepare_xmx(&mut self) -> Result<()> {
        if self.xmx != vk::Pipeline::null() {
            return Ok(());
        }
        // The XMX entry uses SIMD16 even with the SIMD32 vector kernel.
        self.xmx = Modules::load(&self.ctx, &["xmx"], "XMX")?.pipeline("xmx", 16, self.layout)?;
        Ok(())
    }
}

impl Gpu {
    pub fn supports_matmul(&self, m: &Matrix) -> bool {
        matches!(
            m.format,
            Format::Q8_0 | Format::Planar8 | Format::Q5K | Format::Q6K
        ) && m.rows > 0
            && m.cols > 0
            && m.cols.is_multiple_of(64)
            && m.rows
                .checked_mul(m.cols)
                .is_some_and(|n| n <= u32::MAX as usize)
            && Arc::ptr_eq(&self.ctx, &m.weights.ctx)
    }

    /// X [tokens × cols] times W^T. One submission per batch, no expanded
    /// matrix in device memory. The shader masks tail tokens and rows.
    pub fn matmul(&self, m: &Matrix, x: &[f32], out: &mut [f32]) -> Result<()> {
        ensure!(self.supports_matmul(m), "unsupported XMX matrix");
        let tokens = x.len() / m.cols;
        ensure!(
            (1..=128).contains(&tokens)
                && tokens * m.cols == x.len()
                && tokens * m.rows == out.len(),
            "invalid XMX input/output dimensions"
        );
        let groups = [m.rows.div_ceil(64) as u32, tokens.div_ceil(32) as u32];
        let limits = self.ctx.limits.max_compute_work_group_count;
        ensure!(
            groups[0] <= limits[0] && groups[1] <= limits[1],
            "XMX dispatch too large"
        );
        let mut w = self
            .work
            .lock()
            .map_err(|_| anyhow::anyhow!("GPU queue poisoned"))?;
        w.prepare_xmx()?;
        if size_of_val(x) > w.input.bytes {
            w.input = Buffer::new(&self.ctx, size_of_val(x), false)?;
        }
        if size_of_val(out) > w.output.bytes {
            w.output = Buffer::new(&self.ctx, size_of_val(out), true)?;
        }
        let buffers = [
            m.weights.descriptor(),
            w.input.descriptor(),
            w.output.descriptor(),
        ];
        let writes = [0usize, 1, 2].map(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(w.set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&buffers[i]))
        });
        let params = [tokens as u32, m.rows as u32, m.cols as u32, m.format as u32];
        let dev = &self.ctx.dev;
        let cmd = w.command;
        // All buffers are host coherent. The shared work mutex covers the
        // complete host write, queue submission, fence wait and readback.
        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr().cast(), w.input.mapped, size_of_val(x));
            dev.update_descriptor_sets(&writes, &[]);
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, w.xmx);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                w.layout,
                0,
                &[w.set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                w.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                std::slice::from_raw_parts(params.as_ptr().cast(), size_of_val(&params)),
            );
            dev.cmd_dispatch(cmd, groups[0], groups[1], 1);
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            dev.end_command_buffer(cmd)?;
            dev.reset_fences(&[w.fence])?;
            let commands = [cmd];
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

pub(super) fn verify(gpu: &Gpu) -> Result<()> {
    for fmt in [Format::Q5K, Format::Q8_0, Format::Q6K] {
        let (rows, cols, n) = (260, 512, 47);
        let (raw, _) = fixture(fmt, rows, cols)?;
        let m = gpu.upload(&raw, rows, cols, fmt)?;
        let mut seed = 47211u32;
        let x = (0..n * cols)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32) as f32 / 2147483648.0
            })
            .collect::<Vec<_>>();
        let mut out = vec![f32::NAN; n * rows];
        gpu.matmul(&m, &x, &mut out)?;
        let mut decoded = vec![0.; cols];
        let mut error = 0f64;
        let mut energy = 0f64;
        for (r, row) in raw.chunks_exact(raw.len() / rows).enumerate() {
            dequantize_row(fmt.ty(), row, &mut decoded, cols);
            for (t, token) in x.chunks_exact(cols).enumerate() {
                let target = decoded
                    .iter()
                    .zip(token)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum::<f64>();
                let diff = f64::from(out[t * rows + r]) - target;
                error += diff * diff;
                energy += target * target;
            }
        }
        let relative = (error / energy).sqrt();
        ensure!(
            relative < 0.001,
            "XMX {fmt:?} CPU parity failed, relative RMS {relative}"
        );
        println!("XMX {fmt:?} {n}x{cols}x{rows}, CPU parity OK relative RMS {relative:.3e}");
    }
    let (cols, rows, n) = (2048, 12288, 64);
    let (raw, v) = fixture(Format::Q5K, rows, cols)?;
    let m = gpu.upload(&raw, rows, cols, Format::Q5K)?;
    let x = v.repeat(n);
    let mut out = vec![0.; rows * n];
    gpu.matmul(&m, &x, &mut out)?;
    let mut times = [0f64; 7];
    for time in &mut times {
        let now = Instant::now();
        gpu.matmul(&m, &x, &mut out)?;
        *time = now.elapsed().as_secs_f64();
    }
    times.sort_by(f64::total_cmp);
    ensure!(out.iter().all(|x| x.is_finite()), "non-finite XMX output");
    println!(
        "XMX Q5_K {n}x{cols}x{rows} wall p50={:.1} us, {:.2} effective TFLOP/s",
        times[3] * 1e6,
        (2 * n * cols * rows) as f64 / times[3] / 1e12
    );
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires Arc B390 and the XMX SPIR-V shader"]
fn xmx_real() -> Result<()> {
    verify(&Gpu::new(16)?)
}
