//! Isolated B390 QSA index scoring. The host pads to full groups and
//! masks out invisible pools before top-k. One SIMD16 scores two keys.
#![no_std]

use spirv_std::{
    arch::{subgroup_shuffle, IndexUnchecked},
    glam::{UVec3, Vec4},
    spirv,
};

#[repr(C)]
pub struct Params {
    stride: u32,
    scale: f32,
}

#[inline(always)]
fn get(src: &[f32], i: u32) -> f32 {
    unsafe { *src.index_unchecked(i as usize) }
}

#[spirv(compute(threads(128), entry_point_name = "qsa_score231"))]
pub fn qsa_score231(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] keys: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] queries: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] scores: &mut [f32],
) {
    let key = group.x * 16 + 2 * sg + (lane >> 3);
    let row = group.y;
    let col = lane & 7;
    let mut partial = Vec4::ZERO;
    let mut i = col;
    while i < 128 {
        let q = row * 512 + i;
        let heads = Vec4::new(
            get(queries, q),
            get(queries, q + 128),
            get(queries, q + 256),
            get(queries, q + 384),
        );
        partial += heads * get(keys, key * 128 + i);
        i += 8;
    }
    // Match the AVX2 lane order. A tree reduction changes rounding at ties.
    let mut sum = Vec4::splat(-0.0);
    let mut j = 0;
    while j < 8 {
        sum += subgroup_shuffle(partial, (lane & 8) + j);
        j += 1;
    }
    if col == 0 {
        let h = (sum * p.scale).max(Vec4::ZERO);
        let score = ((h.x + h.y) + h.z) + h.w;
        unsafe { *scores.index_unchecked_mut((row * p.stride + key) as usize) = score };
    }
}
