//! Intel Arc Xe3 quantized matrix-vector products.
//! The only foreign boundary here is the Vulkan driver. The compute shader is
//! built separately from Rust in shaders/, then loaded once per GPU context.
#[cfg(windows)]
pub(crate) mod file_read;
mod iq_align;
mod modules;
use modules::Modules;
mod moe;
mod probe;
#[cfg(test)]
#[path = "gpu/probe/screen_score.rs"]
mod score_probe;
mod soa;
#[cfg(windows)]
pub(crate) fn prefetch_tensor(bytes: &[u8]) {
    if bytes.len() < 4 * 1024 * 1024 {
        return;
    }
    #[repr(C)]
    struct Range {
        ptr: *const u8,
        len: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn PrefetchVirtualMemory(
            process: *mut std::ffi::c_void,
            count: usize,
            ranges: *const Range,
            flags: u32,
        ) -> i32;
    }
    let r = Range {
        ptr: bytes.as_ptr(),
        len: bytes.len(),
    };
    // The OS treats this as a hint on our live read-only file mapping.
    // Nothing depends on it succeeding. Exact same copy follows either way.
    unsafe {
        let _ = PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0);
    }
}
pub(crate) mod sequence;
mod xmx;

use anyhow::{Context, Result, bail, ensure};
use ash::{Device, Entry, Instance, vk};
use ocak_gguf::{GgmlType, quant::dequantize_row};
use std::{
    ffi::CStr,
    io::Cursor,
    path::PathBuf,
    ptr,
    sync::{Arc, Mutex},
    time::Instant,
};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Iq4Xs = 0,
    Q8_0 = 1,
    Q4K = 2,
    Q5K = 3,
    Q6K = 4,
    Planar8 = 8,
    // Host-only tag, never a format number for a generic shader.
    AlignedIq4Xs = 9,
}

impl Format {
    fn ty(self) -> GgmlType {
        match self {
            Self::Iq4Xs | Self::AlignedIq4Xs => GgmlType::IQ4XS,
            Self::Q8_0 | Self::Planar8 => GgmlType::Q8_0,
            Self::Q4K => GgmlType::Q4K,
            Self::Q5K => GgmlType::Q5K,
            Self::Q6K => GgmlType::Q6K,
        }
    }

    fn bytes(self, rows: usize, cols: usize) -> Result<usize> {
        let (n, size) = self.ty().block().context("unknown quantization")?;
        ensure!(
            rows > 0 && cols > 0 && cols % n == 0,
            "invalid {self:?} shape {rows} x {cols}"
        );
        rows.checked_mul(cols / n)
            .and_then(|blocks| blocks.checked_mul(size))
            .context("quantized weight size overflow")
    }
}

impl TryFrom<GgmlType> for Format {
    type Error = anyhow::Error;
    fn try_from(ty: GgmlType) -> Result<Self> {
        Ok(match ty {
            GgmlType::IQ4XS => Self::Iq4Xs,
            GgmlType::Q8_0 => Self::Q8_0,
            GgmlType::Q4K => Self::Q4K,
            GgmlType::Q5K => Self::Q5K,
            GgmlType::Q6K => Self::Q6K,
            _ => bail!("GPU matvec unsupported for {ty:?}"),
        })
    }
}

fn shader() -> Result<Vec<u32>> {
    let path = if let Some(p) = std::env::var_os("ISKRA_SHADER") {
        PathBuf::from(p)
    } else {
        let sidecar = std::env::current_exe()?.with_file_name("kernel.spv");
        if sidecar.is_file() {
            sidecar
        } else {
            // Resolve the optional monolithic shader relative to the executable.
            // The packaged launcher uses ISKRA_SHADER_DIR for the split modules.
            sidecar.with_file_name("shaders").join("kernel.spv")
        }
    };
    let data = std::fs::read(&path).with_context(|| {
        format!(
            "missing shader {}. Build shaders/kernel.spv or set ISKRA_SHADER",
            path.display()
        )
    })?;
    Ok(ash::util::read_spv(&mut Cursor::new(data))?)
}

struct Vulkan {
    _entry: Entry,
    instance: Instance,
}

impl Drop for Vulkan {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) }
    }
}

struct ContextVk {
    _vk: Vulkan,
    shader_dir: Option<PathBuf>,
    dev: Device,
    queue: vk::Queue,
    family: u32,
    clock_bits: u32,
    max_width: u32,
    max_subgroups: u32,
    budget_mib: u64,
    memory: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
}

impl Drop for ContextVk {
    fn drop(&mut self) {
        unsafe { self.dev.destroy_device(None) }
    }
}

impl ContextVk {
    fn open(width: u32, describe: bool) -> Result<Arc<Self>> {
        ensure!(width == 16 || width == 32, "subgroup size must be 16 or 32");
        // Resolve once, including for pipelines initialized later on this device.
        let shader_dir = std::env::var_os("ISKRA_SHADER_DIR")
            .filter(|s| !s.is_empty())
            .map(|s| std::path::absolute(PathBuf::from(s)))
            .transpose()
            .context("resolving ISKRA_SHADER_DIR")?;
        // All pNext structures and their backing arrays stay alive until each
        // Vulkan call returns. The loader lives as long as the device.
        unsafe {
            let entry = Entry::load().context("cannot load Vulkan")?;
            let app = vk::ApplicationInfo::default()
                .application_name(c"Iskra")
                .api_version(vk::API_VERSION_1_3);
            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )?;
            let api = Vulkan {
                _entry: entry,
                instance,
            };
            let inst = &api.instance;
            let phys = inst
                .enumerate_physical_devices()?
                .into_iter()
                .find(|&p| {
                    let props = inst.get_physical_device_properties(p);
                    props.vendor_id == 0x8086
                        && CStr::from_ptr(props.device_name.as_ptr())
                            .to_string_lossy()
                            .contains("B390")
                })
                .context("Intel Arc B390 not found by Vulkan")?;
            let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
            let mut sizes = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut props = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut sub)
                .push_next(&mut sizes)
                .push_next(&mut driver);
            inst.get_physical_device_properties2(phys, &mut props);
            let props = props.properties;
            let memory = inst.get_physical_device_memory_properties(phys);
            let mut ctrl = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
            let mut memory_model = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
            let mut cooperative = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut fp = vk::PhysicalDeviceShaderFloat16Int8Features::default();
            let mut storage = vk::PhysicalDevice16BitStorageFeatures::default();
            let mut dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut dot)
                .push_next(&mut ctrl)
                .push_next(&mut cooperative)
                .push_next(&mut fp)
                .push_next(&mut storage)
                .push_next(&mut memory_model);
            inst.get_physical_device_features2(phys, &mut features);
            let extensions = inst.enumerate_device_extension_properties(phys)?;
            let has = |name: &CStr| {
                extensions
                    .iter()
                    .any(|ext| CStr::from_ptr(ext.extension_name.as_ptr()) == name)
            };
            let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let budget_mib = if has(ash::ext::memory_budget::NAME) {
                let mut memory2 =
                    vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
                inst.get_physical_device_memory_properties2(phys, &mut memory2);
                // Intel's shared memory override changes the live budget,
                // even if the nominal size on this single-heap UMA is unchanged.
                budget.heap_budget[0] >> 20
            } else {
                memory.memory_heaps[0].size >> 20
            };
            if describe {
                println!(
                    "{} | driver {} | Vulkan {}.{}.{} | subgroup {}..{} | shared {} KiB",
                    CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy(),
                    CStr::from_ptr(driver.driver_info.as_ptr()).to_string_lossy(),
                    vk::api_version_major(props.api_version),
                    vk::api_version_minor(props.api_version),
                    vk::api_version_patch(props.api_version),
                    sizes.min_subgroup_size,
                    sizes.max_subgroup_size,
                    props.limits.max_compute_shared_memory_size / 1024
                );
                if has(ash::ext::memory_budget::NAME) {
                    for (i, heap) in memory.memory_heaps[..memory.memory_heap_count as usize]
                        .iter()
                        .enumerate()
                    {
                        println!(
                            "UMA heap {i} size={} MiB budget={} MiB process={} MiB",
                            heap.size >> 20,
                            budget.heap_budget[i] >> 20,
                            budget.heap_usage[i] >> 20
                        );
                    }
                }
                if has(ash::khr::cooperative_matrix::NAME) {
                    let cm = ash::khr::cooperative_matrix::Instance::new(&api._entry, inst);
                    let modes = cm.get_physical_device_cooperative_matrix_properties(phys)?;
                    println!("VK_KHR_cooperative_matrix types reported by driver");
                    let describe_type = |t: vk::ComponentTypeKHR| {
                        // VK_KHR_shader_bfloat16 postdates ash 0.38.
                        if t.as_raw() == 1000141000 {
                            String::from("BFLOAT16")
                        } else {
                            format!("{t:?}")
                        }
                    };
                    for mode in modes {
                        println!(
                            "  {}x{}x{} {} x {} + {} -> {}, {:?}",
                            mode.m_size,
                            mode.n_size,
                            mode.k_size,
                            describe_type(mode.a_type),
                            describe_type(mode.b_type),
                            describe_type(mode.c_type),
                            describe_type(mode.result_type),
                            mode.scope
                        );
                    }
                }
            }
            ensure!(
                props.api_version >= vk::API_VERSION_1_3
                    && memory_model.vulkan_memory_model != 0
                    && ctrl.subgroup_size_control != 0
                    && ctrl.compute_full_subgroups != 0
                    && sizes
                        .required_subgroup_size_stages
                        .contains(vk::ShaderStageFlags::COMPUTE)
                    && (sizes.min_subgroup_size..=sizes.max_subgroup_size).contains(&width)
                    && sub
                        .supported_operations
                        .contains(vk::SubgroupFeatureFlags::ARITHMETIC),
                "required Vulkan memory model, compute subgroup width {width} or arithmetic unavailable"
            );
            let family = inst
                .get_physical_device_queue_family_properties(phys)
                .iter()
                .position(|p| p.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .context("no Vulkan compute queue")? as u32;
            let clock_bits = inst.get_physical_device_queue_family_properties(phys)
                [family as usize]
                .timestamp_valid_bits;
            let qinfo = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&[1.0])];
            // The rust-gpu Vulkan target emits OpMemoryModel Logical Vulkan.
            let mut enable_memory =
                vk::PhysicalDeviceVulkanMemoryModelFeatures::default().vulkan_memory_model(true);
            ensure!(
                cooperative.cooperative_matrix != 0
                    && fp.shader_float16 != 0
                    && storage.storage_buffer16_bit_access != 0,
                "B390 requires cooperative matrices, FP16 and 16-bit storage support"
            );
            let extensions = [ash::khr::cooperative_matrix::NAME.as_ptr()];
            let mut enable_cooperative =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut enable_fp =
                vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
            let mut enable_storage =
                vk::PhysicalDevice16BitStorageFeatures::default().storage_buffer16_bit_access(true);
            ensure!(
                props.api_version >= vk::API_VERSION_1_3 && dot.shader_integer_dot_product != 0,
                "screen104 requires Vulkan 1.3 and packed integer dots"
            );
            let mut enable_dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
                .shader_integer_dot_product(true);
            let info = vk::DeviceCreateInfo::default()
                .push_next(&mut enable_dot)
                .queue_create_infos(&qinfo)
                .enabled_extension_names(&extensions)
                .push_next(&mut enable_cooperative)
                .push_next(&mut enable_fp)
                .push_next(&mut enable_storage)
                .push_next(&mut enable_memory)
                .push_next(&mut ctrl);
            let dev = inst.create_device(phys, &info, None)?;
            Ok(Arc::new(Self {
                _vk: api,
                shader_dir,
                queue: dev.get_device_queue(family, 0),
                dev,
                family,
                clock_bits,
                max_width: sizes.max_subgroup_size,
                max_subgroups: sizes.max_compute_workgroup_subgroups,
                budget_mib,
                memory,
                limits: props.limits,
            }))
        }
    }
}

struct Buffer {
    ctx: Arc<ContextVk>,
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    bytes: usize,
}

// Buffer owns its persistent mapping. Only the immutable weights are shared.
// Mutable input/output mappings and queue use are serialized by Gpu::work.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            let dev = &self.ctx.dev;
            if !self.mapped.is_null() {
                dev.unmap_memory(self.memory);
            }
            dev.destroy_buffer(self.handle, None);
            dev.free_memory(self.memory, None);
        }
    }
}

impl Buffer {
    fn new(ctx: &Arc<ContextVk>, size: usize, readback: bool) -> Result<Self> {
        Self::with_usage(ctx, size, readback, vk::BufferUsageFlags::STORAGE_BUFFER)
    }
    fn with_usage(
        ctx: &Arc<ContextVk>,
        size: usize,
        readback: bool,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        let bytes = size.checked_add(3).context("buffer too large")? & !3;
        ensure!(
            bytes != 0 && bytes <= ctx.limits.max_storage_buffer_range as usize,
            "storage buffer size {bytes} exceeds device range"
        );
        let dev = &ctx.dev;
        unsafe {
            let info = vk::BufferCreateInfo::default()
                .size(bytes as u64)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let mut b = Self {
                ctx: ctx.clone(),
                handle: dev.create_buffer(&info, None)?,
                memory: vk::DeviceMemory::null(),
                mapped: ptr::null_mut(),
                bytes,
            };
            let req = dev.get_buffer_memory_requirements(b.handle);
            let needed =
                vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
            let types = &ctx.memory.memory_types[..ctx.memory.memory_type_count as usize];
            let (idx, _) = types
                .iter()
                .enumerate()
                .filter(|(i, t)| {
                    req.memory_type_bits & (1 << i) != 0 && t.property_flags.contains(needed)
                })
                .max_by_key(|(_, t)| {
                    let f = t.property_flags;
                    (
                        f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
                        f.contains(vk::MemoryPropertyFlags::HOST_CACHED) == readback,
                    )
                })
                .context("no host-visible coherent UMA allocation")?;
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(idx as u32);
            b.memory = dev.allocate_memory(&alloc, None)?;
            dev.bind_buffer_memory(b.handle, b.memory, 0)?;
            b.mapped = dev
                .map_memory(b.memory, 0, bytes as u64, vk::MemoryMapFlags::empty())?
                .cast();
            Ok(b)
        }
    }

    fn descriptor(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo::default()
            .buffer(self.handle)
            .range(self.bytes as u64)
    }
}

pub struct Matrix {
    weights: Arc<Buffer>,
    rows: usize,
    cols: usize,
    format: Format,
}

struct Work {
    ctx: Arc<ContextVk>,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    xmx: vk::Pipeline,
    moe: Option<moe::Moe>,
    command_pool: vk::CommandPool,
    command: vk::CommandBuffer,
    descriptor_pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    fence: vk::Fence,
    input: Buffer,
    output: Buffer,
}

impl Drop for Work {
    fn drop(&mut self) {
        unsafe {
            let dev = &self.ctx.dev;
            let _ = dev.device_wait_idle();
            dev.destroy_fence(self.fence, None);
            dev.destroy_command_pool(self.command_pool, None);
            dev.destroy_descriptor_pool(self.descriptor_pool, None);
            dev.destroy_pipeline(self.pipeline, None);
            dev.destroy_pipeline(self.xmx, None);
            dev.destroy_pipeline_layout(self.layout, None);
            dev.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

impl Work {
    fn new(ctx: &Arc<ContextVk>, width: u32) -> Result<Self> {
        let mut work = Self {
            ctx: ctx.clone(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            xmx: vk::Pipeline::null(),
            moe: None,
            command_pool: vk::CommandPool::null(),
            command: vk::CommandBuffer::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            fence: vk::Fence::null(),
            input: Buffer::new(ctx, 8192 * 4, false)?,
            output: Buffer::new(ctx, 8192 * 4, true)?,
        };
        let dev = &ctx.dev;
        unsafe {
            let bindings = [0, 1, 2].map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_count(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            });
            work.set_layout = dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let sets = [work.set_layout];
            let push = [vk::PushConstantRange::default()
                .size(16)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            work.layout = dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sets)
                    .push_constant_ranges(&push),
                None,
            )?;
            work.pipeline =
                Modules::load(ctx, &["main"], "main")?.pipeline("main", width, work.layout)?;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(3)];
            work.descriptor_pool = dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )?;
            work.set = dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(work.descriptor_pool)
                    .set_layouts(&sets),
            )?[0];
            work.command_pool = dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            work.command = dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(work.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            work.fence = dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
        }
        Ok(work)
    }
}

pub struct Gpu {
    ctx: Arc<ContextVk>,
    width: u32,
    work: Mutex<Work>,
}

impl Matrix {
    pub fn is_planar(&self) -> bool {
        self.format == Format::Planar8
    }
}

impl Gpu {
    pub(crate) fn supports_group(&self, x: u32) -> bool {
        x > 0
            && x.is_multiple_of(self.width)
            && x / self.width <= self.ctx.max_subgroups
            && x <= self.ctx.limits.max_compute_work_group_size[0]
            && x <= self.ctx.limits.max_compute_work_group_invocations
    }
    pub(crate) fn supports_slm(&self, bytes: u32) -> bool {
        self.ctx.limits.max_compute_shared_memory_size >= bytes
    }
    pub fn budget_mib(&self) -> u64 {
        self.ctx.budget_mib
    }
    pub fn new(subgroup: u32) -> Result<Self> {
        Self::open(subgroup, false)
    }

    fn open(width: u32, describe: bool) -> Result<Self> {
        let ctx = ContextVk::open(width, describe)?;
        let work = Mutex::new(Work::new(&ctx, width)?);
        Ok(Self { ctx, width, work })
    }

    /// Upload once, outside the generation loop. A concatenation of expert
    /// matrices can be treated as a single matrix with extra rows.
    pub fn upload(
        &self,
        weights: &[u8],
        rows: usize,
        cols: usize,
        format: Format,
    ) -> Result<Matrix> {
        self.upload_source(
            weights,
            rows,
            cols,
            format,
            #[cfg(windows)]
            None,
        )
    }

    pub(crate) fn upload_source(
        &self,
        weights: &[u8],
        rows: usize,
        cols: usize,
        format: Format,
        #[cfg(windows)] direct: Option<(&file_read::Direct, Option<(&std::fs::File, u64)>)>,
    ) -> Result<Matrix> {
        ensure!(
            format.bytes(rows, cols)? == weights.len(),
            "unexpected {format:?} weight length"
        );
        ensure!(
            rows <= u32::MAX as usize && cols <= u32::MAX as usize,
            "tensor exceeds shader indexing range"
        );
        #[cfg(windows)]
        if direct.is_none() && std::env::var_os("ISKRA_READAHEAD").is_none_or(|x| x != "0") {
            prefetch_tensor(weights);
        }
        let cache = std::env::var_os("ISKRA_HOST_CACHE").is_some_and(|v| v == "1");
        let buffer = Buffer::new(&self.ctx, weights.len(), cache)?;
        #[cfg(windows)]
        let mut buffer = buffer;
        unsafe {
            if format == Format::AlignedIq4Xs {
                ensure!(
                    self.width == 16
                        && cols == 2048
                        && rows <= 512 * 256
                        && rows.is_multiple_of(512),
                    "invalid IQ4_XS expert stack"
                );
                iq_align::pack(
                    weights,
                    std::slice::from_raw_parts_mut(buffer.mapped, weights.len()),
                )?;
            } else if format == Format::Planar8 {
                ensure!(
                    self.width == 16
                        && rows
                            .checked_mul(cols)
                            .is_some_and(|n| n <= u32::MAX as usize)
                        && cols.is_multiple_of(64)
                );
                soa::pack(
                    Format::Q8_0,
                    weights,
                    std::slice::from_raw_parts_mut(buffer.mapped, weights.len()),
                )?;
            } else {
                #[cfg(windows)]
                let copied = direct
                    .is_some_and(|(reader, range)| reader.load(range, &mut buffer, weights.len()));
                #[cfg(not(windows))]
                let copied = false;
                if !copied {
                    // Full replacement also covers a failed partial ReadFile.
                    ptr::copy_nonoverlapping(weights.as_ptr(), buffer.mapped, weights.len());
                }
            }
            ptr::write_bytes(
                buffer.mapped.add(weights.len()),
                0,
                buffer.bytes - weights.len(),
            );
        }
        Ok(Matrix {
            weights: Arc::new(buffer),
            rows,
            cols,
            format,
        })
    }

    pub fn matvec(&self, matrix: &Matrix, x: &[f32], out: &mut [f32]) -> Result<()> {
        ensure!(matrix.rows == out.len(), "output row count mismatch");
        self.matvec_rows(matrix, 0, x, out)
    }

    pub fn matvec_rows(
        &self,
        matrix: &Matrix,
        first: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.ctx, &matrix.weights.ctx),
            "matrix belongs to a different device"
        );
        ensure!(
            matrix.cols == x.len()
                && !out.is_empty()
                && first <= matrix.rows
                && out.len() <= matrix.rows - first,
            "input length or row range mismatch"
        );
        ensure!(
            !matrix.is_planar() || (first == 0 && out.len() == matrix.rows),
            "planar Q8 requires all rows"
        );
        ensure!(
            !matrix.is_iq_aligned(),
            "aligned IQ4_XS requires a dedicated MoE kernel"
        );
        let groups = (out.len() as u32).div_ceil(128 / self.width);
        ensure!(
            groups <= self.ctx.limits.max_compute_work_group_count[0],
            "too many rows in one dispatch"
        );
        let mut w = self
            .work
            .lock()
            .map_err(|_| anyhow::anyhow!("GPU queue poisoned"))?;
        if size_of_val(x) > w.input.bytes {
            w.input = Buffer::new(&self.ctx, size_of_val(x), false)?;
        }
        if size_of_val(out) > w.output.bytes {
            w.output = Buffer::new(&self.ctx, size_of_val(out), true)?;
        }
        let dev = &self.ctx.dev;
        let cmd = w.command;
        let buffers = [
            matrix.weights.descriptor(),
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
        let params = [
            first as u32,
            out.len() as u32,
            x.len() as u32,
            matrix.format as u32,
        ];
        // Coherent memory makes host writes visible at submission. The final
        // barrier and fence make all output writes visible before host reads.
        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr().cast(), w.input.mapped, size_of_val(x));
            dev.update_descriptor_sets(&writes, &[]);
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, w.pipeline);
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
            dev.cmd_dispatch(cmd, groups, 1, 1);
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

/// Synthetic, valid GGUF blocks with independently randomized packed codes,
/// scale fields, sign bits, and nonzero, finite FP16 multipliers.
fn fixture(format: Format, rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<f32>)> {
    let mut seed = 0x31d49af5u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut data = vec![0; format.bytes(rows, cols)?];
    let (_, bytes) = format.ty().block().unwrap();
    for block in data.chunks_exact_mut(bytes) {
        for byte in block.iter_mut() {
            *byte = next() as u8;
        }
        let offset = if format == Format::Q6K { 208 } else { 0 };
        let scale = 0x1000u16 | ((next() as u16) & 0x87ff);
        block[offset..offset + 2].copy_from_slice(&scale.to_le_bytes());
        if format == Format::Q4K || format == Format::Q5K {
            let min = 0x2400u16 | ((next() as u16) & 0x03ff);
            block[2..4].copy_from_slice(&min.to_le_bytes());
        }
    }
    let x = (0..cols)
        .map(|_| (next() as i32) as f32 / 2_147_483_648.0)
        .collect();
    Ok((data, x))
}

fn verify(gpu: &Gpu, format: Format, cols: usize) -> Result<()> {
    // Odd row count exercises padding, 2-byte-aligned blocks and partial groups.
    let rows = 137;
    let (data, x) = fixture(format, rows, cols)?;
    let m = gpu.upload(&data, rows, cols, format)?;
    let mut y = vec![f32::NAN; rows];
    gpu.matvec(&m, &x, &mut y)?;
    let mut decoded = vec![0.0; cols];
    let mut max_err = 0.0f64;
    for (index, row) in data.chunks_exact(data.len() / rows).enumerate() {
        dequantize_row(format.ty(), row, &mut decoded, cols);
        let mut exact = 0.0f64;
        let mut magnitude = 0.0f64;
        for (&w, &v) in decoded.iter().zip(&x) {
            let term = f64::from(w) * f64::from(v);
            exact += term;
            magnitude += term.abs();
        }
        let delta = (f64::from(y[index]) - exact).abs();
        ensure!(
            delta <= 1e-6 * (1.0 + magnitude),
            "{format:?} row {index} CPU {exact} GPU {} difference {delta}",
            y[index]
        );
        max_err = max_err.max(delta);
    }
    let mut part = [f32::NAN; 41];
    gpu.matvec_rows(&m, 13, &x, &mut part)?;
    ensure!(part == y[13..54], "row offset failed for {format:?}");
    println!(
        "SIMD{} {:?} {}x{} CPU parity OK max_abs={max_err:.3e}",
        gpu.width,
        format.ty(),
        rows,
        cols
    );
    Ok(())
}

fn measure(gpu: &Gpu, m: &Matrix, x: &[f32]) -> Result<f64> {
    let mut out = vec![0.0; m.rows];
    for _ in 0..4 {
        gpu.matvec(m, x, &mut out)?;
    }
    let mut times = [0.0; 21];
    for time in &mut times {
        let start = Instant::now();
        gpu.matvec(m, x, &mut out)?;
        *time = start.elapsed().as_secs_f64();
    }
    ensure!(out.iter().all(|v| v.is_finite()), "nonfinite output");
    times.sort_by(f64::total_cmp);
    let median = times[times.len() / 2];
    println!(
        "SIMD{} {} {}x{} wall p50={:.1} us p95={:.1} us {:.2} GB/s effective",
        gpu.width,
        m.format.ty().name(),
        m.rows,
        m.cols,
        median * 1e6,
        times[19] * 1e6,
        m.weights.bytes as f64 / median / 1e9
    );
    Ok(median)
}

/// Exercises the actual device. Timings include input and output copies, driver
/// submission, and synchronization. They exclude weight upload and shader JIT.
pub fn run() -> Result<()> {
    if std::env::var_os("ISKRA_PROBE").is_some() {
        return probe::run();
    }
    let (rows, cols) = (32768, 2048);
    let formats = [Format::Iq4Xs, Format::Q5K, Format::Q6K];
    let mut best = [(f64::INFINITY, 0); 3];
    for width in [16, 32] {
        let gpu = Gpu::open(width, width == 16)?;
        for (format, cols) in [
            (Format::Iq4Xs, 2048),
            (Format::Q8_0, 96),
            (Format::Q4K, 512),
            (Format::Q5K, 2048),
            (Format::Q6K, 768),
        ] {
            verify(&gpu, format, cols)?;
        }
        moe::verify(&gpu)?;
        if width == 16 {
            xmx::verify(&gpu)?;
        }
        for (i, format) in formats.into_iter().enumerate() {
            let (w, x) = fixture(format, rows, cols)?;
            let matrix = gpu.upload(&w, rows, cols, format)?;
            drop(w);
            let latency = measure(&gpu, &matrix, &x)?;
            if latency < best[i].0 {
                best[i] = (latency, width);
            }
        }
    }
    for (format, (_, width)) in formats.into_iter().zip(best) {
        println!(
            "Lowest median for {} {rows}x{cols} = SIMD{width}",
            format.ty().name()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_shapes() {
        assert_eq!(Format::Iq4Xs.bytes(512, 2048).unwrap(), 557056);
        assert_eq!(Format::Q6K.bytes(1, 256).unwrap(), 210);
        assert!(Format::Q4K.bytes(1, 255).is_err());
        assert!(Format::Q8_0.bytes(usize::MAX, 32).is_err());
        assert!(Format::try_from(GgmlType::IQ2XS).is_err());
    }

    #[test]
    #[ignore = "needs B390 and a compiled shader"]
    fn b390() -> Result<()> {
        run()
    }
}
