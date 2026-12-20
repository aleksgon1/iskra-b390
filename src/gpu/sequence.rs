//! Pre-recorded compute commands for the single-stream decoder. All resources
//! outlive the recording. CPU interaction is confined to the two ends of a replay.
use super::*;
use std::collections::HashMap;
mod compile;

// No commands have been recorded yet. During pipeline compilation the
// caller owns the initialized buffer table exclusively and can only fill
// disjoint host-visible regions. Both tasks must finish before recording.
pub(crate) struct InitialBanks<'a>(&'a mut [Region]);
pub(crate) trait Preload {
    fn fill(
        &mut self,
        banks: &mut InitialBanks<'_>,
        compiled: &std::sync::atomic::AtomicBool,
    ) -> Result<()>;
}
#[cfg(windows)]
impl InitialBanks<'_> {
    pub(crate) fn targets(&mut self, slots: [Slot; 3]) -> Result<[&mut [u8]; 3]> {
        Sequence::checked_targets(self.0, slots)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Slot(pub usize);
impl Slot {
    pub const NONE: Self = Self(usize::MAX);
}

#[derive(Clone)]
pub(crate) struct Op {
    pub kernel: &'static str,
    pub groups: [u32; 3],
    pub inputs: Vec<Slot>,
    pub push: Vec<u32>,
}

pub(crate) enum Resource<'a> {
    Matrix(&'a Matrix),
    Bytes(&'a [u8]),
    Floats(&'a [f32]),
    State(usize),
    ExpertBank(usize, usize),
    Scratch(usize),
    View(Slot, usize, usize),
}

// Each set of 128 IQ4 gate/up and Q4 down rows is one independent,
// host-visible 208 MiB allocation. Never bind a single >4 GiB SSBO.
fn bank_region225(sizes: &mut Vec<usize>, index: usize, words: usize) -> Result<(usize, usize)> {
    ensure!(
        index < 39 && (words == 68 << 18 || words == 72 << 18),
        "invalid Qwen4 bank"
    );
    if sizes.len() < index + 4 {
        sizes.resize(index + 4, 0);
    }
    Ok((index + 3, words * 4))
}
fn validate225(sizes: &[usize]) -> Result<()> {
    ensure!(
        sizes.len() >= 3 && sizes[3..].iter().all(|&n| n == 208 << 20),
        "incomplete Qwen4 bank"
    );
    Ok(())
}
#[test]
fn private_arenas225() {
    for banks in (3..=39).step_by(2) {
        let mut sizes = vec![0; 3];
        for mib in [68, 68, 72] {
            for i in (0..banks).rev() {
                let (arena, bytes) = bank_region225(&mut sizes, i, mib << 18).unwrap();
                assert_eq!(arena, i + 3);
                sizes[arena] += bytes;
            }
        }
        validate225(&sizes).unwrap();
        assert_eq!(sizes.iter().sum::<usize>(), banks * (208 << 20));
        sizes[4] = 0;
        assert!(validate225(&sizes).is_err());
    }
    assert!(bank_region225(&mut vec![0; 3], 39, 68 << 18).is_err());
    assert!(bank_region225(&mut vec![0; 3], 38, 0).is_err());
}
struct Region {
    data: Arc<Buffer>,
    offset: usize,
    len: usize,
    cpu_access: bool,
}
impl Region {
    fn descriptor(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo::default()
            .buffer(self.data.handle)
            .offset(self.offset as u64)
            .range(self.len as u64)
    }
}

pub(crate) struct Sequence {
    ctx: Arc<ContextVk>,
    pool: vk::CommandPool,
    sets: vk::DescriptorPool,
    commands: Vec<vk::CommandBuffer>,
    fence: vk::Fence,
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipelines: HashMap<&'static str, vk::Pipeline>,
    pub compile_s: f64,
    pub compile_threads: usize,
    buffers: Vec<Region>,
    timer: vk::QueryPool,
    labels: Vec<Vec<String>>,
    clocks: Vec<u64>,
    measured: HashMap<(usize, String), u64>,
    pub allocated: usize,
    pub submitted: u64,
    pub seconds: f64,
    pub max_submit_s: f64,
}
impl Drop for Sequence {
    fn drop(&mut self) {
        unsafe {
            let dev = &self.ctx.dev;
            dev.destroy_command_pool(self.pool, None);
            if self.timer != vk::QueryPool::null() {
                dev.destroy_query_pool(self.timer, None);
                for width in 0..self.labels.len() {
                    let mut items: Vec<_> = self
                        .measured
                        .iter()
                        .filter(|((n, _), _)| *n == width)
                        .collect();
                    items.sort_unstable_by_key(|(_, v)| std::cmp::Reverse(**v));
                    let ticks = items.iter().map(|(_, v)| **v).sum::<u64>();
                    if ticks == 0 {
                        continue;
                    }
                    let pct = items
                        .into_iter()
                        .map(|((_, key), &v)| {
                            format!("{}={:.1}%", key, v as f64 * 100. / ticks as f64)
                        })
                        .collect::<Vec<_>>();
                    eprintln!(
                        "GPU profile {}ops width={} {:.2}ms {}",
                        self.labels[width].len(),
                        width + 1,
                        ticks as f64 * self.ctx.limits.timestamp_period as f64 / 1e6,
                        pct.join(" ")
                    );
                }
            }
            dev.destroy_descriptor_pool(self.sets, None);
            for (_, p) in self.pipelines.drain() {
                dev.destroy_pipeline(p, None);
            }
            dev.destroy_pipeline_layout(self.layout, None);
            dev.destroy_descriptor_set_layout(self.dsl, None);
            dev.destroy_fence(self.fence, None);
        }
    }
}

// Only overlap independent row kernels and fan-out projections from a shared
// activation. Causal GDN and PLE updates keep their inter-row barriers.
fn independent(a: &Op, b: &Op) -> bool {
    let mv = |k: &str| {
        matches!(
            k,
            "main"
                | "main32"
                | "multi_mv32"
                | "multi_mv8"
                | "small_mv256"
                | "small_wide256"
                | "xmx_verify"
                | "soa_q8"
                | "multi_mv"
                | "plain_mv"
                | "draft_q5_256"
                | "speed_q5"
                | "speed_q6"
                | "speed_q8"
                | "speed_multi_q5"
                | "speed_multi_q6"
                | "dual_q5"
                | "dual_q6"
                | "prefetch2_q8"
                | "prefetch4_q8"
                | "rows2_q8"
                | "rows4_q8"
                | "prefetch_wide_q8"
                | "prefetch_adjacent_q8"
                | "adjacent_q5"
                | "adjacent_q6"
                | "adjacent_q8"
                | "speed_wide_q5"
                | "speed_wide_q6"
                | "speed_multi_q8"
        )
    };
    if mv(a.kernel) && mv(b.kernel) {
        return a.inputs[1] == b.inputs[1]
            && a.inputs[2] != b.inputs[2]
            && a.inputs[2] != a.inputs[1]
            && b.inputs[2] != b.inputs[1];
    }
    a.kernel == b.kernel
        && matches!(
            a.kernel,
            "block_combine"
                | "block_combine_norm"
                | "block_activate"
                | "block_router"
                | "block_top8_shared"
                | "moe_gate"
                | "moe_gate_aligned"
                | "moe_down"
                | "speed_gate"
                | "speed_down"
                | "block_ffn_down"
                | "speed_ffn_down"
                | "gdn_norm"
                | "gqa_prepare"
                | "gqa_tiles"
                | "gqa_merge"
                | "ple_gate"
                | "block_top8"
                | "block_mix"
                | "block_sum"
                | "block_swiglu"
        )
}
#[test]
fn small_gqa_fanout_keeps_projection_barriers() {
    let mv = |kernel: &'static str, x, y| Op {
        kernel,
        groups: [32, 1, 1],
        push: vec![],
        inputs: vec![Slot(0), Slot(x), Slot(y)],
    };
    for (base, trial) in [("multi_mv", "small_mv256"), ("multi_mv8", "small_wide256")] {
        let first = mv(trial, 1, 2);
        for other in [base, trial] {
            assert!(independent(&first, &mv(other, 1, 3)));
            assert!(!independent(&first, &mv(other, 1, 2)));
            assert!(!independent(&first, &mv(other, 2, 3)));
        }
        assert!(!independent(&first, &mv("gqa_prepare", 1, 3)));
    }
}

impl Sequence {
    pub fn record(
        gpu: &Gpu,
        resources: Vec<Resource<'_>>,
        ops: &[Op],
        starts: &[usize],
    ) -> Result<Self> {
        Self::record_with_preload(gpu, resources, ops, starts, None)
    }
    pub(crate) fn record_with_preload(
        gpu: &Gpu,
        resources: Vec<Resource<'_>>,
        ops: &[Op],
        starts: &[usize],
        preload: Option<&mut dyn Preload>,
    ) -> Result<Self> {
        ensure!(
            starts.first() == Some(&0)
                && starts.windows(2).all(|w| w[0] < w[1])
                && starts.last().unwrap() < &ops.len()
        );
        ensure!(!ops.is_empty() && gpu.width == 16, "Граф требует SIMD16");
        let ctx = &gpu.ctx;
        let dev = &ctx.dev;
        let count = u32::try_from(ops.len())?;
        ensure!(
            ctx.limits.max_per_stage_descriptor_storage_buffers >= 8
                && ctx.limits.max_descriptor_set_storage_buffers >= 8,
            "Недостаточно дескрипторов"
        );
        let mut seq = Self {
            ctx: ctx.clone(),
            pool: Default::default(),
            sets: Default::default(),
            commands: vec![],
            fence: Default::default(),
            dsl: Default::default(),
            layout: Default::default(),
            pipelines: HashMap::new(),
            compile_s: 0.,
            compile_threads: 1,
            buffers: Vec::with_capacity(resources.len()),
            timer: Default::default(),
            labels: vec![],
            clocks: vec![],
            measured: HashMap::new(),
            allocated: 0,
            submitted: 0,
            seconds: 0.,
            max_submit_s: 0.,
        };
        // One allocation for constants, one for scratch, and a CPU-cached state arena.
        let align = (ctx.limits.min_storage_buffer_offset_alignment as usize).max(256);
        let mut sizes = vec![0usize; 3];
        let mut regions = Vec::with_capacity(resources.len());
        for resource in &resources {
            let (arena, bytes) = match resource {
                Resource::View(_, _, _) => {
                    regions.push((0, 0, 0));
                    continue;
                }
                Resource::Matrix(m) => {
                    ensure!(Arc::ptr_eq(ctx, &m.weights.ctx));
                    regions.push((0, 0, m.weights.bytes));
                    continue;
                }
                Resource::Bytes(b) => (0, b.len()),
                Resource::Floats(x) => (0, size_of_val(*x)),
                Resource::State(n) => (1, n * 4),
                Resource::ExpertBank(i, n) => bank_region225(&mut sizes, *i, *n)?,
                Resource::Scratch(n) => (2, n * 4),
            };
            ensure!(bytes > 0 && bytes % 4 == 0);
            let offset = sizes[arena].next_multiple_of(align);
            sizes[arena] = offset.checked_add(bytes).context("Слишком большой буфер")?;
            regions.push((arena, offset, bytes));
        }
        validate225(&sizes)?;
        let arenas: Vec<_> = sizes
            .iter()
            .copied()
            .enumerate()
            .map(|(i, n)| Buffer::new(ctx, n.max(256), i == 1 || i >= 3).map(Arc::new))
            .collect::<Result<_>>()?;
        seq.allocated = sizes.iter().sum();
        for (src, (arena, offset, len)) in resources.into_iter().zip(regions) {
            if let Resource::View(slot, off, words) = src {
                let base = &seq.buffers[slot.0];
                ensure!(
                    words > 0
                        && (off + words) * 4 <= base.len
                        && off * 4 % (ctx.limits.min_storage_buffer_offset_alignment as usize) == 0
                );
                seq.buffers.push(Region {
                    data: base.data.clone(),
                    offset: base.offset + off * 4,
                    len: words * 4,
                    cpu_access: false,
                });
                continue;
            }
            let mut data = arenas[arena].clone();
            let cpu_access = matches!(src, Resource::State(_) | Resource::ExpertBank(..));
            let src_ptr = match src {
                Resource::Matrix(m) => {
                    data = m.weights.clone();
                    None
                }
                Resource::Bytes(b) => Some(b.as_ptr()),
                Resource::Floats(x) => Some(x.as_ptr().cast::<u8>()),
                _ => None,
            };
            // The source data remain borrowed for the duration of the copy and
            // every validated region occupies disjoint storage.
            unsafe {
                if let Some(p) = src_ptr {
                    ptr::copy_nonoverlapping(p, data.mapped.add(offset), len);
                } else if cpu_access {
                    ptr::write_bytes(data.mapped.add(offset), 0, len);
                }
            }
            seq.buffers.push(Region {
                data,
                offset,
                len,
                cpu_access,
            });
        }
        let stage = vk::ShaderStageFlags::COMPUTE;
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let write = vk::AccessFlags::SHADER_WRITE;
        let read = vk::AccessFlags::SHADER_READ;
        unsafe {
            let bindings = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_count(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .stage_flags(stage)
            });
            seq.dsl = dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let push = [vk::PushConstantRange::default().size(64).stage_flags(stage)];
            let layouts = vec![seq.dsl; ops.len()];
            seq.layout = dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts[..1])
                    .push_constant_ranges(&push),
                None,
            )?;
            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(count * 8)];
            seq.sets = dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&pool_sizes)
                    .max_sets(count),
                None,
            )?;
            let sets = dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(seq.sets)
                    .set_layouts(&layouts),
            )?;
            seq.pool = dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(ctx.family),
                None,
            )?;
            seq.commands = dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(seq.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(starts.len() as u32),
            )?;
            seq.fence = dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
            if std::env::var_os("ISKRA_GPU_TIMINGS").is_some() && ctx.clock_bits > 0 {
                for (i, &from) in starts.iter().enumerate() {
                    let to = starts.get(i + 1).copied().unwrap_or(ops.len());
                    seq.labels.push(
                        ops[from..to]
                            .iter()
                            .map(|op| match op.kernel {
                                "main" | "plain_mv" | "multi_mv" if op.push.len() >= 4 => {
                                    format!("mv{}_{}", op.push[3], op.push[1])
                                }
                                "draft_q5_256" if op.push.len() >= 4 => {
                                    format!("draft_q5_256_{}", op.push[1])
                                }
                                _ => op.kernel.to_string(),
                            })
                            .collect(),
                    );
                }
                let n = seq.labels.iter().map(|s| s.len()).max().unwrap() + 1;
                seq.timer = dev.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(n as u32),
                    None,
                )?;
                seq.clocks.resize(n, 0);
            }
            if let Some(preload) = preload {
                use std::sync::atomic::{AtomicBool, Ordering};
                let mut buffers = std::mem::take(&mut seq.buffers);
                let compiled = AtomicBool::new(false);
                std::thread::scope(|scope| -> Result<()> {
                    let compiler = std::thread::Builder::new()
                        .name("arc-compile".into())
                        .spawn_scoped(scope, || {
                            let r = seq.compile(ops);
                            compiled.store(true, Ordering::Release);
                            r
                        })?;
                    let fills = preload.fill(&mut InitialBanks(&mut buffers), &compiled);
                    compiler
                        .join()
                        .map_err(|_| anyhow::anyhow!("pipeline worker failed"))??;
                    fills
                })?;
                seq.buffers = buffers;
            } else {
                seq.compile(ops)?;
            }
            let overlap = std::env::var_os("ISKRA_STRICT_BARRIERS").is_none();
            let mut query = 0u32;
            let mut cmd = seq.commands[0];
            dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            let mut last = vk::Pipeline::null();
            for (i, (op, set)) in ops.iter().zip(sets).enumerate() {
                ensure!(
                    op.inputs.len() <= 8
                        && op.push.len() <= 16
                        && op
                            .groups
                            .iter()
                            .zip(ctx.limits.max_compute_work_group_count)
                            .all(|(&v, max)| v > 0 && v <= max),
                    "Invalid dispatch {}",
                    op.kernel
                );
                let pipe = seq.pipelines[op.kernel];
                let infos: Vec<_> = op
                    .inputs
                    .iter()
                    .map(|s| {
                        if *s == Slot::NONE {
                            seq.buffers[0].descriptor()
                        } else {
                            seq.buffers[s.0].descriptor()
                        }
                    })
                    .collect();
                let writes: Vec<_> = infos
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| op.inputs[*j] != Slot::NONE)
                    .map(|(j, b)| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(j as u32)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(std::slice::from_ref(b))
                    })
                    .collect();
                dev.update_descriptor_sets(&writes, &[]);
                let start = starts.binary_search(&i).ok();
                if let Some(next) = start.filter(|idx| *idx > 0) {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        compute,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(write)
                            .dst_access_mask(vk::AccessFlags::HOST_READ)],
                        &[],
                        &[],
                    );
                    dev.end_command_buffer(cmd)?;
                    cmd = seq.commands[next];
                    last = vk::Pipeline::null();
                    dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                }
                if let Some(k) = start
                    && seq.timer != vk::QueryPool::null()
                {
                    query = 0;
                    dev.cmd_reset_query_pool(cmd, seq.timer, 0, seq.labels[k].len() as u32 + 1);
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, seq.timer, 0);
                }
                if start.is_none() && overlap && independent(&ops[i - 1], op) {
                    // The following barrier covers all preceding dispatches.
                } else if start.is_none() {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        compute,
                        compute,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(write)
                            .dst_access_mask(read | write)],
                        &[],
                        &[],
                    );
                } else {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        compute | vk::PipelineStageFlags::HOST,
                        compute,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(write | vk::AccessFlags::HOST_WRITE)
                            .dst_access_mask(read | write)],
                        &[],
                        &[],
                    );
                }
                if pipe != last {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                    last = pipe;
                }
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    seq.layout,
                    0,
                    &[set],
                    &[],
                );
                if !op.push.is_empty() {
                    dev.cmd_push_constants(
                        cmd,
                        seq.layout,
                        stage,
                        0,
                        std::slice::from_raw_parts(op.push.as_ptr().cast(), op.push.len() * 4),
                    );
                }
                dev.cmd_dispatch(cmd, op.groups[0], op.groups[1], op.groups[2]);
                if seq.timer != vk::QueryPool::null() {
                    query += 1;
                    dev.cmd_write_timestamp(
                        cmd,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        seq.timer,
                        query,
                    );
                }
            }
            dev.cmd_pipeline_barrier(
                cmd,
                compute,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(write)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)],
                &[],
                &[],
            );
            dev.end_command_buffer(cmd)?;
        }
        Ok(seq)
    }

    pub fn run(&mut self, gpu: &Gpu) -> Result<()> {
        self.run_at(gpu, 0)
    }
    pub fn run_at(&mut self, gpu: &Gpu, index: usize) -> Result<()> {
        ensure!(Arc::ptr_eq(&gpu.ctx, &self.ctx));
        let _guard = gpu
            .work
            .lock()
            .map_err(|_| anyhow::anyhow!("GPU queue poisoned"))?;
        let dev = &self.ctx.dev;
        let start = Instant::now();
        unsafe {
            dev.reset_fences(&[self.fence])?;
            let commands = [self.commands[index]];
            let sub = [vk::SubmitInfo::default().command_buffers(&commands)];
            dev.queue_submit(self.ctx.queue, &sub, self.fence)?;
            if let Err(e) = dev.wait_for_fences(&[self.fence], true, u64::MAX) {
                let _ = dev.device_wait_idle();
                return Err(e.into());
            }
        }
        if self.timer != vk::QueryPool::null() {
            let keys = &self.labels[index];
            let values = &mut self.clocks[..keys.len() + 1];
            unsafe {
                dev.get_query_pool_results(
                    self.timer,
                    0,
                    values,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )?;
            }
            let mask = u64::MAX >> (64 - self.ctx.clock_bits);
            for (pair, name) in values.windows(2).zip(keys) {
                *self.measured.entry((index, name.clone())).or_default() +=
                    pair[1].wrapping_sub(pair[0]) & mask;
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        self.seconds += elapsed;
        self.max_submit_s = self.max_submit_s.max(elapsed);
        self.submitted += 1;
        Ok(())
    }
    // All mapped state is coherent. The mutex plus exclusive borrow of self
    // prevents concurrent submissions while host accessors are alive.
    // The calls are synchronous. The exclusive borrow keeps the next
    // submission out until all three uploads and any fallback have joined.
    #[cfg(windows)]
    pub(crate) fn expert_targets(&mut self, slots: [Slot; 3]) -> Result<[&mut [u8]; 3]> {
        Self::checked_targets(&mut self.buffers, slots)
    }
    #[cfg(windows)]
    fn checked_targets(buffers: &mut [Region], slots: [Slot; 3]) -> Result<[&mut [u8]; 3]> {
        let regions = slots.map(|s| &buffers[s.0]);
        for (i, r) in regions.iter().enumerate() {
            ensure!(r.cpu_access && r.len > 0 && !r.data.mapped.is_null());
            let end = r
                .offset
                .checked_add(r.len)
                .context("expert buffer overflow")?;
            ensure!(end <= r.data.bytes);
            for prev in &regions[..i] {
                ensure!(
                    r.data.handle != prev.data.handle
                        || end <= prev.offset
                        || prev.offset + prev.len <= r.offset,
                    "overlapping expert buffers"
                );
            }
        }
        // SAFETY: each distinct buffer is backed by its own allocation.
        // Views of the same allocation are explicitly checked for overlap.
        // Bytes are initialized and coherent, like state() below.
        Ok(regions
            .map(|r| unsafe { std::slice::from_raw_parts_mut(r.data.mapped.add(r.offset), r.len) }))
    }
    pub fn state(&mut self, s: Slot) -> &mut [f32] {
        let r = &self.buffers[s.0];
        assert!(r.cpu_access && r.offset % 4 == 0 && r.len % 4 == 0);
        unsafe {
            std::slice::from_raw_parts_mut(r.data.mapped.add(r.offset).cast::<f32>(), r.len / 4)
        }
    }
}
