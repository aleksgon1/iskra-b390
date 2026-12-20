//! Small, interleaved trials to avoid tuning on a single warmed-up pipeline.
//! Time here is for projections only, never for reported text throughput.
use super::sequence::{Op, Resource, Sequence, Slot};
use super::*;
#[cfg(test)]
mod gdn;
#[cfg(test)]
mod hc_mix;
#[cfg(test)]
mod interleaved;
#[cfg(test)]
mod pair_down;

fn local_copy(gpu: &Gpu, src: &Buffer, index: u32) -> Result<Option<Buffer>> {
    let ctx = &gpu.ctx;
    let dev = &ctx.dev;
    let mem = ctx.memory.memory_types[index as usize];
    if !mem
        .property_flags
        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        || mem.property_flags.intersects(
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::PROTECTED
                | vk::MemoryPropertyFlags::LAZILY_ALLOCATED,
        )
    {
        return Ok(None);
    }
    let work = gpu
        .work
        .lock()
        .map_err(|_| anyhow::anyhow!("queue poisoned"))?;
    // Source is host-coherent. Hold the queue mutex and both buffers until
    // the copy has completed. The new allocation intentionally has no mapping.
    unsafe {
        let info = vk::BufferCreateInfo::default()
            .size(src.bytes as u64)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut dst = Buffer {
            ctx: ctx.clone(),
            handle: dev.create_buffer(&info, None)?,
            memory: vk::DeviceMemory::null(),
            mapped: ptr::null_mut(),
            bytes: src.bytes,
        };
        let req = dev.get_buffer_memory_requirements(dst.handle);
        if req.memory_type_bits & (1 << index) == 0 {
            return Ok(None);
        }
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(index);
        dst.memory = dev.allocate_memory(&alloc, None)?;
        dev.bind_buffer_memory(dst.handle, dst.memory, 0)?;
        let cmd = work.command;
        dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
        dev.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        dev.cmd_copy_buffer(
            cmd,
            src.handle,
            dst.handle,
            &[vk::BufferCopy::default().size(src.bytes as u64)],
        );
        dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)],
            &[],
            &[],
        );
        dev.end_command_buffer(cmd)?;
        dev.reset_fences(&[work.fence])?;
        dev.queue_submit(
            ctx.queue,
            &[vk::SubmitInfo::default().command_buffers(&[cmd])],
            work.fence,
        )?;
        if let Err(e) = dev.wait_for_fences(&[work.fence], true, u64::MAX) {
            let _ = dev.device_wait_idle();
            return Err(e.into());
        }
        Ok(Some(dst))
    }
}

fn trial(gpu: &Gpu, format: Format, rows: usize, cols: usize) -> Result<()> {
    let (data, raw) = fixture(format, rows, cols)?;
    let xstride = cols + 64;
    let ystride = rows.next_multiple_of(64);
    let mut x = vec![0.; xstride * 16];
    for i in 0..16 {
        for j in 0..cols {
            x[i * xstride + j] = raw[(i * 37 + j) % cols] * (1.0 - i as f32 * 0.04);
        }
    }
    let compare = std::env::var("ISKRA_PROBE").unwrap_or_default();
    let wide = compare == "tile16" || compare == "adjacent16";
    let middle = compare == "wide8";
    let short = compare == "short" || middle || compare == "rows8";
    let layout = compare == "soa" || wide || short;
    let mut mats = Vec::new();
    for cached in [false, true] {
        if layout && cached {
            break;
        }
        let w = Buffer::with_usage(
            &gpu.ctx,
            data.len(),
            cached,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        // data.len bytes have been allocated, neither allocation aliases data
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), w.mapped, data.len());
        }
        mats.push(Matrix {
            weights: Arc::new(w),
            rows,
            cols,
            format,
        });
    }
    let mut names = vec![String::from("mapped")];
    let planar = match format {
        Format::Q8_0 => Some("soa_q8"),
        Format::Q6K => Some("soa_q6"),
        _ => None,
    };
    if layout {
        if planar.is_some() {
            let w = Buffer::new(&gpu.ctx, data.len(), false)?;
            // The destination is a new, private host-visible allocation.
            let dst = unsafe { std::slice::from_raw_parts_mut(w.mapped, data.len()) };
            super::soa::pack(format, &data, dst)?;
            mats.push(Matrix {
                weights: Arc::new(w),
                rows,
                cols,
                format,
            });
            names.push(String::from("planar"));
        }
    } else {
        names.push(String::from("mapped_cached"));
        for i in 0..gpu.ctx.memory.memory_type_count {
            if let Some(w) = local_copy(gpu, &mats[0].weights, i)? {
                names.push(format!("device_{i}"));
                mats.push(Matrix {
                    weights: Arc::new(w),
                    rows,
                    cols,
                    format,
                });
            }
        }
    }
    let output = Slot(mats.len() + 1);
    let weights_len = data.len();
    drop(data);
    let mut order = Vec::new();
    let mut ops = Vec::new();
    let mut starts = Vec::new();
    let repeats = if rows < 1024 {
        4
    } else if weights_len < 24 * 1024 * 1024 {
        8
    } else {
        2
    };
    for n in (1u32..=16).filter(|&n| {
        if middle {
            (5..=8).contains(&n)
        } else if short {
            (2..=4).contains(&n)
        } else if wide {
            n == 16
        } else {
            n <= 8
        }
    }) {
        let normal = match n {
            1 => "main",
            2..=4 => "multi_mv",
            _ => "multi_mv8",
        };
        let mut choices = Vec::new();
        if short {
            // The first member is the production shader. Every later
            // member must write the same bits, including on partial rows.
            match format {
                Format::Q5K => choices.extend([("speed_multi_q5", 0), ("dual_q5", 0)]),
                Format::Q6K => {
                    choices.extend([("speed_multi_q6", 0), ("dual_q6", 0), ("soa_q6", 1)])
                }
                Format::Q8_0 if compare == "rows8" => choices.extend([
                    ("soa_q8", 1),
                    ("prefetch4_q8", 1),
                    ("rows2_q8", 1),
                    ("rows4_q8", 1),
                ]),
                Format::Q8_0 if middle => choices.extend([("soa_q8", 1), ("prefetch_wide_q8", 1)]),
                Format::Q8_0 => {
                    choices.extend([("soa_q8", 1), ("prefetch2_q8", 1), ("prefetch4_q8", 1)])
                }
                _ => bail!("Unsupported short projection"),
            }
        } else if wide {
            let (standard, native, placement) = match format {
                Format::Q8_0 => ("soa_q8", "tile16_q8", 1),
                Format::Q5K => ("speed_wide_q5", "tile16_q5", 0),
                Format::Q6K => ("speed_wide_q6", "tile16_q6", 0),
                _ => bail!("Unexpected format"),
            };
            let paired = match format {
                Format::Q8_0 => "adjacent_q8",
                Format::Q5K => "adjacent_q5",
                Format::Q6K => "adjacent_q6",
                _ => unreachable!(),
            };
            choices.extend([
                (standard, placement),
                (native, placement),
                (paired, placement),
            ]);
            if format == Format::Q8_0 {
                choices.push(("prefetch_adjacent_q8", placement));
            }
        } else if layout {
            choices.push((normal, 0));
            if n <= 4 && !(format == Format::Q6K && cols < 2048) {
                let opt = match (format, n == 1) {
                    (Format::Q8_0, true) => "speed_q8",
                    (Format::Q8_0, false) => "speed_multi_q8",
                    (Format::Q6K, true) => "speed_q6",
                    (Format::Q6K, false) => "speed_multi_q6",
                    (Format::Q5K, true) => "speed_q5",
                    (Format::Q5K, false) => "speed_multi_q5",
                    _ => bail!("invalid projection"),
                };
                choices.push((opt, 0));
            }
            if n > 4 && cols >= 2048 && matches!(format, Format::Q5K | Format::Q6K) {
                choices.push((
                    if format == Format::Q5K {
                        "speed_wide_q5"
                    } else {
                        "speed_wide_q6"
                    },
                    0,
                ));
            }
            if let Some(kernel) = planar {
                choices.push((kernel, 1));
            }
        } else {
            choices.extend((0..mats.len()).map(|m| (normal, m)));
            if n > 1 {
                choices.extend([("xmx_verify", 0), ("xmx_verify", 1)]);
            }
        }
        for (kernel, cached) in choices {
            order.push((kernel, n, cached));
            starts.push(ops.len());
            let mut push = vec![
                if n > 1 || kernel.starts_with("soa_") {
                    n
                } else {
                    0
                },
                rows as u32,
                cols as u32,
                format as u32,
            ];
            if n > 1 || kernel.starts_with("soa_") {
                push.extend([xstride as u32, ystride as u32]);
            }
            let step = if kernel == "xmx_verify" {
                64
            } else if kernel == "rows4_q8" {
                32
            } else if kernel.starts_with("dual_") || kernel == "rows2_q8" {
                16
            } else {
                8
            };
            let adjacent = kernel.starts_with("adjacent_") || kernel == "prefetch_adjacent_q8";
            let split = wide && !kernel.starts_with("tile16_") && !adjacent;
            if split {
                push[0] = 8;
            }
            let op = Op {
                kernel,
                groups: [
                    (rows as u32).div_ceil(step) * if adjacent { 2 } else { 1 },
                    1,
                    1,
                ],
                inputs: vec![Slot(cached), Slot(mats.len()), output],
                push,
            };
            for _ in 0..repeats {
                ops.push(op.clone());
                if split {
                    let mut next = op.clone();
                    next.inputs[1] = Slot(mats.len() + 2);
                    next.inputs[2] = Slot(mats.len() + 3);
                    ops.push(next);
                }
            }
        }
    }
    let mut seq = Sequence::record(
        gpu,
        mats.iter()
            .map(Resource::Matrix)
            .chain([
                Resource::Floats(&x),
                Resource::State(16 * ystride),
                Resource::View(Slot(mats.len()), 8 * xstride, 8 * xstride),
                Resource::View(output, 8 * ystride, 8 * ystride),
            ])
            .collect(),
        &ops,
        &starts,
    )?;
    let mut metrics = vec![Vec::new(); order.len()];
    let mut errors = vec![0.; order.len()];
    let mut reference = Vec::new();
    for (id, &(kernel, n, cached)) in order.iter().enumerate() {
        seq.state(output).fill(f32::NAN);
        seq.run_at(gpu, id)?;
        let slice = seq.state(output);
        let mut values = Vec::with_capacity(rows * n as usize);
        for row in slice.chunks_exact(ystride).take(n as usize) {
            values.extend_from_slice(&row[..rows]);
            ensure!(
                row[rows..].iter().all(|v| v.is_nan()),
                "padded tail changed"
            );
        }
        ensure!(
            slice[n as usize * ystride..].iter().all(|v| v.is_nan()),
            "inactive row changed"
        );
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "{format:?} {kernel} {n} output missing"
        );
        if (short && matches!(kernel, "soa_q8" | "speed_multi_q5" | "speed_multi_q6"))
            || (wide && matches!(kernel, "soa_q8" | "speed_wide_q5" | "speed_wide_q6"))
            || (cached == 0 && matches!(kernel, "main" | "multi_mv" | "multi_mv8"))
        {
            reference = values;
            continue;
        }
        if kernel != "xmx_verify" {
            ensure!(
                values.len() == reference.len()
                    && values
                        .iter()
                        .zip(&reference)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{format:?} {kernel} {n} {rows}x{cols} bit mismatch in {:?} vs {:?}",
                values
                    .iter()
                    .zip(&reference)
                    .find(|(a, b)| a.to_bits() != b.to_bits()),
                values
                    .iter()
                    .zip(&reference)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
            );
        }
        let mut d = 0f64;
        let mut m = 0f64;
        for (&x, &y) in values.iter().zip(&reference) {
            d += (x as f64 - y as f64).powi(2);
            m += (y as f64).powi(2);
        }
        let rel = (d / m.max(1e-30)).sqrt();
        ensure!(
            rel <= if kernel == "xmx_verify" { 0.003 } else { 0. },
            "{format:?} {kernel} {n} rel_l2={rel}"
        );
        errors[id] = rel;
    }
    for round in 0..11 {
        for j in 0..order.len() {
            let i = (j * (order.len() - 1) + round * 5) % order.len();
            let before = seq.seconds;
            seq.run_at(gpu, i)?;
            metrics[i].push(1e6 * (seq.seconds - before) / repeats as f64);
        }
    }
    for (i, (kernel, n, cached)) in order.into_iter().enumerate() {
        metrics[i].sort_by(f64::total_cmp);
        println!(
            "{}",
            serde_json::json!({"format":format!("{format:?}"),"rows":rows,"cols":cols,"n":n,"kernel":kernel,"placement":names[cached],"p50_us":metrics[i][5],"p90_us":metrics[i][9],"rel_l2":errors[i]})
        );
    }
    Ok(())
}
pub(super) fn run() -> Result<()> {
    let gpu = Gpu::open(16, false)?;
    if std::env::var("ISKRA_PROBE").as_deref() == Ok("stream") {
        selection(&gpu)?;
        return stream(&gpu);
    }
    let probe = std::env::var("ISKRA_PROBE").unwrap_or_default();
    if matches!(probe.as_str(), "short" | "wide8" | "adjacent16" | "rows8") {
        for (ty, r, c) in [
            (Format::Q5K, 137, 2048),
            (Format::Q5K, 12288, 2048),
            (Format::Q5K, 2048, 4096),
            (Format::Q6K, 137, 2048),
            (Format::Q6K, 65536, 2048),
            (Format::Q6K, 248320, 2048),
            (Format::Q8_0, 260, 8192),
            (Format::Q8_0, 2048, 4096),
            (Format::Q8_0, 8192, 2048),
            (Format::Q8_0, 2048, 512),
            (Format::Q8_0, 512, 2048),
        ] {
            if probe == "short" || ty == Format::Q8_0 {
                trial(&gpu, ty, r, c)?;
            }
        }
        return Ok(());
    }
    for (i, t) in gpu.ctx.memory.memory_types[..gpu.ctx.memory.memory_type_count as usize]
        .iter()
        .enumerate()
    {
        eprintln!("memory type {i}: {:?}", t.property_flags);
    }
    for (ty, r, c) in [
        (Format::Q5K, 137, 2048),
        (Format::Q5K, 12288, 2048),
        (Format::Q8_0, 2048, 4096),
        (Format::Q6K, 65536, 2048),
        (Format::Q8_0, 8192, 2048),
    ] {
        trial(&gpu, ty, r, c)?;
    }
    if std::env::var("ISKRA_PROBE").as_deref() == Ok("soa") {
        for (ty, r, c) in [
            (Format::Q6K, 8192, 256),
            (Format::Q8_0, 260, 8192),
            (Format::Q8_0, 2048, 512),
            (Format::Q8_0, 512, 2048),
        ] {
            trial(&gpu, ty, r, c)?;
        }
    }
    Ok(())
}

fn stream(gpu: &Gpu) -> Result<()> {
    const BYTES: usize = 256 << 20;
    const CHECKS: usize = 65536;
    ensure!(BYTES <= gpu.ctx.limits.max_storage_buffer_range as usize);
    let data: Vec<u32> = (0..BYTES as u32 / 4)
        .map(|i| i.wrapping_mul(747796405).rotate_left(13) ^ i.wrapping_mul(2891336453))
        .collect();
    let mut expected = vec![0u32; CHECKS];
    for (i, v) in data.chunks_exact(64).enumerate() {
        let sum = v.iter().copied().fold(0u32, u32::wrapping_add);
        expected[i % CHECKS] = expected[i % CHECKS].wrapping_add(sum);
    }
    // Reinterpret only initialized u32s and retain the owner for the upload.
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), BYTES) };
    let op = Op {
        kernel: "stream_read",
        groups: [8192, 1, 1],
        inputs: vec![Slot(0), Slot(1)],
        push: vec![],
    };
    let mut seq = Sequence::record(
        gpu,
        vec![Resource::Bytes(bytes), Resource::State(CHECKS)],
        std::slice::from_ref(&op),
        &[0],
    )?;
    drop(data);
    seq.run(gpu)?;
    ensure!(
        seq.state(Slot(1))
            .iter()
            .zip(&expected)
            .all(|(v, e)| v.to_bits() == *e),
        "data check failed"
    );
    let mut times = Vec::new();
    for _ in 0..101 {
        let prior = seq.seconds;
        seq.run(gpu)?;
        times.push(seq.seconds - prior);
    }
    times.sort_by(f64::total_cmp);
    let gbps = |t: f64| BYTES as f64 / (1e9 * t);
    println!(
        "{}",
        serde_json::json!({"benchmark":"stream_read","bytes":BYTES,"submissions":times.len(),"checks":CHECKS,"median_GB_s":gbps(times[50]),"mean_GB_s":gbps(times.iter().sum::<f64>()/times.len() as f64),"best_GB_s":gbps(times[0]),"p10_GB_s":gbps(times[90])})
    );
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires SIMD16 Arc and Rust shaders"]
fn gpu_argmax_matches_cpu() -> Result<()> {
    selection(&Gpu::open(16, false)?)
}
fn selection(gpu: &Gpu) -> Result<()> {
    const V: usize = 248320;
    let mut rows = vec![f32::NAN; 16 * V];
    let mut expected = Vec::new();
    for (i, row) in rows.chunks_exact_mut(V).enumerate() {
        row[0] = f32::NEG_INFINITY;
        row[1] = f32::INFINITY;
        if i != 0 {
            let x = [-17., -0., f32::from_bits(1), f32::MAX, 0.][i % 5];
            row[i * 512 + 15] = x;
            row[V - 1] = x;
            row[i * 512 + 16] = x;
            if i % 5 == 4 {
                row[31] = -0.;
            }
        }
        expected.push(crate::engine::mtp::argmax(row).unwrap_or(u32::MAX));
    }
    let mut seq = Sequence::record(
        gpu,
        vec![
            Resource::Floats(&rows),
            Resource::Scratch(16 * 1024),
            Resource::State(16),
        ],
        &[
            Op {
                kernel: "argmax_tiles",
                groups: [485, 16, 1],
                inputs: vec![Slot(0), Slot(1)],
                push: vec![],
            },
            Op {
                kernel: "argmax_merge",
                groups: [1, 16, 1],
                inputs: vec![Slot(1), Slot(2)],
                push: vec![],
            },
        ],
        &[0],
    )?;
    seq.run(gpu)?;
    let got: Vec<_> = seq.state(Slot(2)).iter().map(|x| x.to_bits()).collect();
    ensure!(got == expected, "GPU selection: {got:?} != {expected:?}");
    println!(
        "{}",
        serde_json::json!({"benchmark":"gpu_argmax","rows":got.len(),"matches":true})
    );
    Ok(())
}
