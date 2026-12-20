//! Read-only streaming calibration, not a model kernel.
use spirv_std::{
    arch::{subgroup_i_add, IndexUnchecked},
    glam::{UVec3, UVec4},
    spirv,
};

// 8192 workgroups with 128 threads read 256 MiB of disjoint data.
// Every word contributes to a sum which is verified on the CPU.
#[spirv(compute(threads(128), entry_point_name = "stream_read"))]
pub fn stream_read(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] data: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] checksums: &mut [u32],
) {
    let idx = group.x * 8 + sg;
    let mut sum = UVec4::ZERO;
    let mut i = 0;
    while i < 16 {
        let j = idx * 16 + lane + i * 1048576;
        sum += unsafe { *data.index_unchecked(j as usize) };
        i += 1;
    }
    let checksum = subgroup_i_add(sum.x + sum.y + sum.z + sum.w);
    if lane == 0 {
        unsafe {
            *checksums.index_unchecked_mut(idx as usize) = checksum;
        }
    }
}
