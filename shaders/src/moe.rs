//! IQ4_XS × IQ4_XS / Q4_K routed feed-forward block for Qwen4-35B-A3B.
//! One subgroup computes one row. No expanded weights or per-expert copies.
#[path = "iq_dual.rs"]
pub mod iq_dual;
#[path = "iq_pair.rs"]
pub mod iq_pair;
#[path = "iq_quad.rs"]
pub mod iq_quad;

use super::{f16_to_f32, input, iq4, k_values, word};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{
    arch::{subgroup_f_add, subgroup_i_add, subgroup_u_min, IndexUnchecked},
    glam::{UVec3, Vec2, Vec4},
    spirv,
};

// Both layouts use 272 words per 2048-wide row. The aligned upload
// gathers its eight two-word headers in the first cache line, followed
// by 256 contiguous data words. Specialize the layout at the entry point.
#[inline(always)]
fn iq_offsets<const ALIGNED: bool>(row_base: u32, j: u32) -> (u32, u32) {
    if ALIGNED {
        (row_base + 2 * (j >> 5), row_base + 16 + j)
    } else {
        let b = row_base + (j >> 5) * 34;
        (b, b + 2 + (j & 31))
    }
}

#[inline(always)]
fn dot8<const ALIGNED: bool>(w: &[u32], row_base: u32, j: u32, a: Vec4, z: Vec4) -> f32 {
    let (b, data) = iq_offsets::<ALIGNED>(row_base, j);
    let d = word(w, b);
    let sub = (j >> 2) & 7;
    let scale = ((word(w, b + 1) >> (4 * sub)) & 15) | (((d >> (16 + 2 * sub)) & 3) << 4);
    let q = word(w, data);
    (iq4(q).dot(a) + iq4(q >> 4).dot(z)) * (f16_to_f32(d) * ((scale as i32 - 32) as f32))
}

#[inline(always)]
fn dot8_pair<const ALIGNED: bool>(
    w: &[u32],
    row_base: u32,
    j: u32,
    x: &[Vec4],
    a: u32,
    z: u32,
) -> Vec2 {
    let (b, data) = iq_offsets::<ALIGNED>(row_base, j);
    let d = word(w, b);
    let sub = (j >> 2) & 7;
    let scale = ((word(w, b + 1) >> (4 * sub)) & 15) | (((d >> (16 + 2 * sub)) & 3) << 4);
    let q = word(w, data);
    let lo = iq4(q);
    let hi = iq4(q >> 4);
    Vec2::new(
        lo.dot(input(x, a)) + hi.dot(input(x, a + 4)),
        lo.dot(input(x, z)) + hi.dot(input(x, z + 4)),
    ) * (f16_to_f32(d) * ((scale as i32 - 32) as f32))
}

// Prefill packs eight (expert, probability) tuples tightly. Verification
// aligns every token's tuple array to 256 bytes for use in descriptor views.
#[inline(always)]
pub(super) fn route_offset<const PADDED: bool>(slot: u32) -> u32 {
    if PADDED {
        (slot >> 3) * 64 + 2 * (slot & 7)
    } else {
        2 * slot
    }
}

#[inline(always)]
fn paired_lanes<const ALIGNED: bool>(
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    row_base: u32,
    slots: (u32, u32),
    lane: u32,
    width: u32,
) -> (Vec2, Vec2) {
    // Advance j exactly as in moe_gate_inner. Each component independently
    // accumulates that token's partial dot in the same order.
    let mut g = Vec2::ZERO;
    let mut u = Vec2::ZERO;
    let mut j = lane;
    while j < 256 {
        let i = (j >> 2) * 8 + (j & 3);
        let a = (slots.0 >> 3) * 512 + i;
        let z = (slots.1 >> 3) * 512 + i;
        g += dot8_pair::<ALIGNED>(gate, row_base, j, x, a, z);
        u += dot8_pair::<ALIGNED>(up, row_base, j, x, a, z);
        j += width;
    }
    (g, u)
}

// During prefill the same expert may appear in several tokens. Read and
// decode its weights once per pair. Store results by the original slot.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "moe_gate_pair"))]
pub fn moe_gate_pair(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    let row = group.x * (128 / width) + subgroup;
    let slot0 = word(route, 2048 + group.y * 2);
    let slot1 = word(route, 2048 + group.y * 2 + 1);
    gate_pair_inner::<false, false>(gate, up, x, route, mid, row, lane, width, slot0, slot1);
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "moe_gate_pair_aligned"))]
pub fn moe_gate_pair_aligned(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    let row = group.x * (128 / width) + subgroup;
    let slot0 = word(route, 2048 + group.y * 2);
    let slot1 = word(route, 2048 + group.y * 2 + 1);
    gate_pair_inner::<false, true>(gate, up, x, route, mid, row, lane, width, slot0, slot1);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gate_pair_inner<const PADDED: bool, const ALIGNED: bool>(
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    route: &[u32],
    mid: &mut [f32],
    row: u32,
    lane: u32,
    width: u32,
    slot0: u32,
    slot1: u32,
) {
    let offset0 = route_offset::<PADDED>(slot0);
    let expert = word(route, offset0);
    let row_base = (expert * 512 + row) * (8 * 34);
    let (g, u) = paired_lanes::<ALIGNED>(gate, up, x, row_base, (slot0, slot1), lane, width);
    let g = subgroup_f_add(g);
    let u = subgroup_f_add(u);
    if lane == 0 {
        let w0 = f32::from_bits(word(route, offset0 + 1));
        let act0 = (g.x / (1.0 + (-g.x).exp())) * u.x * w0;
        unsafe {
            *mid.index_unchecked_mut((slot0 * 512 + row) as usize) = act0;
        }
        if slot0 != slot1 {
            let w1 = f32::from_bits(word(route, route_offset::<PADDED>(slot1) + 1));
            let act1 = (g.y / (1.0 + (-g.y).exp())) * u.y * w1;
            unsafe {
                *mid.index_unchecked_mut((slot1 * 512 + row) as usize) = act1;
            }
        }
    }
}

// x contains n×2048 activations. route[2*r] is the expert index and
// route[2*r+1] holds the bits of its normalized probability.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn moe_gate_inner<const PADDED: bool, const ALIGNED: bool>(
    group: UVec3,
    subgroup: u32,
    lane: u32,
    width: u32,
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    route: &[u32],
    mid: &mut [f32],
) {
    let row = group.x * (128 / width) + subgroup;
    let slot = group.y;
    let route_offset = route_offset::<PADDED>(slot);
    let expert = word(route, route_offset);
    let row_base = (expert * 512 + row) * (8 * 34);
    let x_base = (slot >> 3) * 512;
    let mut g = 0.0;
    let mut u = 0.0;
    let mut j = lane;
    while j < 256 {
        let i = x_base + (j >> 2) * 8 + (j & 3);
        let a = input(x, i);
        let z = input(x, i + 4);
        g += dot8::<ALIGNED>(gate, row_base, j, a, z);
        u += dot8::<ALIGNED>(up, row_base, j, a, z);
        j += width;
    }
    let g = subgroup_f_add(g);
    let u = subgroup_f_add(u);
    if lane == 0 {
        let w = f32::from_bits(word(route, route_offset + 1));
        let act = (g / (1.0 + (-g).exp())) * u * w;
        unsafe {
            *mid.index_unchecked_mut((slot * 512 + row) as usize) = act;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "moe_gate"))]
pub fn moe_gate(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    moe_gate_inner::<false, false>(group, subgroup, lane, width, gate, up, x, route, mid);
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "moe_gate_aligned"))]
pub fn moe_gate_aligned(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    moe_gate_inner::<false, true>(group, subgroup, lane, width, gate, up, x, route, mid);
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "moe_gate_multi"))]
pub fn moe_gate_multi(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    moe_gate_inner::<true, false>(group, subgroup, lane, width, gate, up, x, route, mid);
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "moe_gate_multi_aligned"))]
pub fn moe_gate_multi_aligned(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    moe_gate_inner::<true, true>(group, subgroup, lane, width, gate, up, x, route, mid);
}

#[repr(C)]
pub struct GateBatch {
    pub(super) n: u32,
}

// SIMD16 scans four IDs per lane at n=8 and eight at n=16. The full
// 16-token dispatch binds the base buffers, not either eight-token view.
// For a given expert, pair its occurrences in original slot order, even if
// an intervening token picked a different expert. Unlike moe_gate_pair this
// needs no host pairing table: the router output is already resident.
#[inline(always)]
pub(super) fn scan_routes(
    route: &[u32],
    count: u32,
    slot: u32,
    expert: u32,
    lane: u32,
    width: u32,
) -> (u32, u32) {
    let mut before = 0u32;
    let mut next = count;
    let mut i = lane;
    while i < count {
        let hit = word(route, route_offset::<true>(i)) == expert;
        before += (hit && i < slot) as u32;
        if hit && i > slot && i < next {
            next = i;
        }
        i += width;
    }
    (before, next)
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "moe_gate_grouped"))]
pub fn moe_gate_grouped(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    grouped_inner::<false>(group, subgroup, lane, width, p, gate, up, x, route, mid);
}

// Interleave the slots within one 32-row strip. For experts occurring
// three or more times, later owners can reuse the same lines before the
// next strip. Correctness does not require any particular dispatch order.
#[inline(always)]
fn strip_group(group: UVec3) -> UVec3 {
    UVec3::new(group.y * 4 + (group.x & 3), group.x >> 2, 0)
}

// Same bindings and [n] as moe_gate_grouped. Dispatch [32*n, 16, 1].
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "iq_strip_gate"))]
pub fn iq_strip_gate(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    if p.n < 3 || p.n > 7 || width != 16 || group.y >= 16 {
        return;
    }
    let mapped = strip_group(group);
    grouped_inner::<false>(mapped, subgroup, lane, width, p, gate, up, x, route, mid);
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "moe_gate_grouped_aligned"))]
pub fn moe_gate_grouped_aligned(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    grouped_inner::<true>(group, subgroup, lane, width, p, gate, up, x, route, mid);
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn grouped_inner<const ALIGNED: bool>(
    group: UVec3,
    subgroup: u32,
    lane: u32,
    width: u32,
    p: &GateBatch,
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    route: &[u32],
    mid: &mut [f32],
) {
    let count = p.n * 8;
    let slot = group.y;
    if slot >= count || (p.n > 8 && p.n != 16) {
        return;
    }
    let expert = word(route, route_offset::<true>(slot));
    let (before, next) = scan_routes(route, count, slot, expert, lane, width);
    // The owner writes both output slots. Its partner does not access
    // weights or outputs, so no communication across workgroups is needed.
    if subgroup_i_add(before) & 1 != 0 {
        return;
    }
    let partner = subgroup_u_min(next);
    if partner < count {
        let row = group.x * (128 / width) + subgroup;
        gate_pair_inner::<true, ALIGNED>(gate, up, x, route, mid, row, lane, width, slot, partner);
    } else {
        moe_gate_inner::<true, ALIGNED>(group, subgroup, lane, width, gate, up, x, route, mid);
    }
}

// Graph-only route layout, in u32s: [0,16) holds the untouched ID/weight
// pairs, [16,24) holds one work assignment per slot, [24,64) stays unused.
// The prefill route array has no padding and must not use these kernels.
const SINGLE: u32 = 128;
const FOLLOWER: u32 = u32::MAX;

#[inline(always)]
fn assignment_offset(slot: u32) -> usize {
    ((slot >> 3) * 64 + 16 + (slot & 7)) as usize
}

#[inline(always)]
fn save_assignment(route: &mut [u32], slot: u32, count: u32, before: u32, next: u32) {
    let assignment = if before & 1 != 0 {
        FOLLOWER
    } else if next == count {
        SINGLE
    } else {
        next
    };
    unsafe {
        *route.index_unchecked_mut(assignment_offset(slot)) = assignment;
    }
}

// Dispatch [n, 1, 1] after every top-8 output of this layer is visible.
// Each subgroup reads only the original IDs and writes one unique padding
// word. No workgroup depends on a write made by another in this dispatch.
#[spirv(compute(threads(128), entry_point_name = "moe_route_pairs"))]
pub fn moe_route_pairs(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] route: &mut [u32],
) {
    if p.n < 2 || (p.n > 8 && p.n != 16) || group.x >= p.n {
        return;
    }
    let count = p.n * 8;
    let slot = group.x * 8 + subgroup;
    let expert = word(route, route_offset::<true>(slot));
    let (before, next) = scan_routes(route, count, slot, expert, lane, 16);
    let before = subgroup_i_add(before);
    let next = subgroup_u_min(next);
    if lane == 0 {
        save_assignment(route, slot, count, before, next);
    }
}

// After a compute write-to-read barrier, dispatch [64, 8*n, 1] with the
// same base route buffer. The owner writes both original output positions.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "moe_gate_pairs"))]
pub fn moe_gate_pairs(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    let count = p.n * 8;
    let slot = group.y;
    if p.n < 2 || (p.n > 8 && p.n != 16) || slot >= count {
        return;
    }
    let partner = unsafe { *route.index_unchecked(assignment_offset(slot)) };
    if partner < count {
        let row = group.x * 8 + subgroup;
        gate_pair_inner::<true, false>(gate, up, x, route, mid, row, lane, 16, slot, partner);
    } else if partner == SINGLE {
        moe_gate_inner::<true, false>(group, subgroup, lane, 16, gate, up, x, route, mid);
    }
}

// One subgroup handles the sum of eight expert rows for a single output
// coordinate. Applying the router probabilities before down projection avoids
// writing 8×2048 floats per token or dispatching a separate reduction pass.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "moe_down"))]
pub fn moe_down(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] y: &mut [f32],
) {
    let row = group.x * (128 / width) + subgroup;
    let mut sum = 0.0;
    let mut r = 0;
    while r < 8 {
        let slot = group.y * 8 + r;
        let expert = word(route, 2 * slot);
        let row_base = (expert * 2048 + row) * (2 * 36);
        let mut j = lane;
        while j < 64 {
            let b = row_base + (j >> 5) * 36;
            let i = slot * 128 + (j >> 3) * 16 + (j & 7);
            let sub = (j >> 3) & 3;
            let dm = word(down, b);
            let d = f16_to_f32(dm);
            let m = f16_to_f32(dm >> 16);
            let q = word(down, b + 4 + (j & 31));
            sum += k_values(down, b, sub * 2, q & 0x0f0f0f0f, d, m).dot(input(mid, i))
                + k_values(down, b, sub * 2 + 1, (q >> 4) & 0x0f0f0f0f, d, m)
                    .dot(input(mid, i + 8));
            j += width;
        }
        r += 1;
    }
    let sum = subgroup_f_add(sum);
    if lane == 0 {
        unsafe {
            *y.index_unchecked_mut((group.y * 2048 + row) as usize) = sum;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "moe_down_pair"))]
pub fn moe_down_pair(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] parts: &mut [f32],
) {
    let row = group.x * (128 / width) + subgroup;
    let slot0 = word(route, 2048 + group.y * 2);
    let slot1 = word(route, 2048 + group.y * 2 + 1);
    let expert = word(route, 2 * slot0);
    let row_base = (expert * 2048 + row) * (2 * 36);
    let mut sum = Vec2::ZERO;
    let mut j = lane;
    while j < 64 {
        let b = row_base + (j >> 5) * 36;
        let i = (j >> 3) * 16 + (j & 7);
        let a = slot0 * 128 + i;
        let z = slot1 * 128 + i;
        let sub = (j >> 3) & 3;
        let dm = word(down, b);
        let d = f16_to_f32(dm);
        let m = f16_to_f32(dm >> 16);
        let q = word(down, b + 4 + (j & 31));
        let lo = k_values(down, b, sub * 2, q & 0x0f0f0f0f, d, m);
        let hi = k_values(down, b, sub * 2 + 1, (q >> 4) & 0x0f0f0f0f, d, m);
        sum += Vec2::new(
            lo.dot(input(mid, a)) + hi.dot(input(mid, a + 8)),
            lo.dot(input(mid, z)) + hi.dot(input(mid, z + 8)),
        );
        j += width;
    }
    let sum = subgroup_f_add(sum);
    if lane == 0 {
        unsafe {
            *parts.index_unchecked_mut((slot0 * 2048 + row) as usize) = sum.x;
            if slot0 != slot1 {
                *parts.index_unchecked_mut((slot1 * 2048 + row) as usize) = sum.y;
            }
        }
    }
}

// The paired down projection produces one vector per original route. Sum
// eight consecutive vectors per token without GPU atomics or host readback.
#[spirv(compute(threads(128), entry_point_name = "moe_merge"))]
pub fn moe_merge(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] y: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] parts: &[Vec4],
) {
    let start = id.y * 8 * 512 + id.x;
    let mut sum = Vec4::ZERO;
    let mut i = 0;
    while i < 8 {
        sum += input(parts, start + i * 512);
        i += 1;
    }
    unsafe {
        *y.index_unchecked_mut((id.y * 512 + id.x) as usize) = sum;
    }
}

#[cfg(test)]
#[test]
fn strip_schedule_visits_each_grouped_slot_and_row_once() {
    for n in 3..=7u32 {
        let mut visits = vec![0u8; (8 * n * 512) as usize];
        for y in 0..16 {
            for x in 0..32 * n {
                let mapped = strip_group(UVec3::new(x, y, 0));
                assert!(mapped.x < 64 && mapped.y < 8 * n);
                for sg in 0..8 {
                    let row = mapped.x * 8 + sg;
                    assert_eq!(row / 32, y);
                    visits[(mapped.y * 512 + row) as usize] += 1;
                }
            }
        }
        assert!(visits.iter().all(|&v| v == 1));
    }
}

#[cfg(test)]
#[test]
fn grouped_routes_cover_each_slot_once() {
    for n in (2..=8u32).chain([16]) {
        let count = 8 * n;
        // Disjoint, identical but permuted, alternating disjoint sets, and
        // partial overlaps. Poison padding and weights to catch wrong strides.
        // The final case has only cross-tile matches at width 16.
        for case in 0..5 {
            let mut route = vec![u32::MAX; n as usize * 64];
            let mut hist = [0u32; 256];
            for slot in 0..count {
                let (t, r) = (slot / 8, slot % 8);
                let e = match case {
                    0 => slot,
                    1 => (r + t) % 8,
                    2 => 8 * (t % 2) + r,
                    3 => (r * 5 + t * 7) % 19,
                    _ => slot % 64,
                };
                route[(64 * t + 2 * r) as usize] = e;
                hist[e as usize] += 1;
            }
            for width in [16, 32] {
                let mut writes = vec![0u32; count as usize];
                let mut pairs = 0;
                for slot in 0..count {
                    let expert = route[route_offset::<true>(slot) as usize];
                    let (mut before, mut next) = (0, count);
                    for lane in 0..width {
                        let (a, b) = scan_routes(&route, count, slot, expert, lane, width);
                        before += a;
                        next = next.min(b);
                    }
                    if n == 16 && case == 4 {
                        assert_eq!(before, slot / 64);
                        assert_eq!(next, if slot < 64 { slot + 64 } else { count });
                    }
                    if before & 1 == 0 {
                        writes[slot as usize] += 1;
                        if next < count {
                            assert!(next > slot);
                            assert_eq!(route[route_offset::<true>(next) as usize], expert);
                            writes[next as usize] += 1;
                            pairs += 1;
                        }
                    }
                }
                assert!(writes.iter().all(|&w| w == 1));
                assert_eq!(pairs, hist.iter().map(|c| c / 2).sum::<u32>());
            }
        }
    }
}

#[cfg(test)]
#[test]
fn staged_pairs_preserve_routes_and_match_original_order() {
    for n in (2..=8u32).chain([16]) {
        let count = n * 8;
        // Poison all padding first. Mix repeated experts, singletons
        // and matches spanning both halves of the 16-row graph.
        let mut route = vec![0xdeadbeef; n as usize * 64];
        let mut occurrences = vec![Vec::new(); 256];
        for slot in 0..count {
            let id = match slot % 8 {
                0 => 255,
                1 => slot % 64,
                2 => 64 + slot / 8,
                _ => 80 + (slot * 13) % 19,
            };
            let i = route_offset::<true>(slot) as usize;
            route[i] = id;
            route[i + 1] = (1.0 / (slot + 1) as f32).to_bits();
            occurrences[id as usize].push(slot);
        }
        let original = route.clone();
        // Populate in reverse to exercise scans after other writes.
        for slot in (0..count).rev() {
            let id = route[route_offset::<true>(slot) as usize];
            let (mut before, mut next) = (0, count);
            for lane in 0..16 {
                let (a, b) = scan_routes(&route, count, slot, id, lane, 16);
                before += a;
                next = next.min(b);
            }
            save_assignment(&mut route, slot, count, before, next);
        }
        for (a, b) in route.chunks_exact(64).zip(original.chunks_exact(64)) {
            assert_eq!(a[..16], b[..16]);
            assert_eq!(a[24..], b[24..]);
        }
        let mut writes = vec![0u8; count as usize];
        for slots in occurrences {
            for pair in slots.chunks(2) {
                let leader = pair[0];
                let work = route[assignment_offset(leader)];
                assert_eq!(work, pair.get(1).copied().unwrap_or(SINGLE));
                writes[leader as usize] += 1;
                if work < count {
                    assert_eq!(route[assignment_offset(work)], FOLLOWER);
                    writes[work as usize] += 1;
                }
            }
        }
        assert!(writes.iter().all(|&x| x == 1));
    }
}

#[cfg(test)]
#[test]
fn grouped_lanes_match_single_iq4_xs_bitwise() {
    let mut seed = 42u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut weights = || {
        let mut w = (0..3 * 8 * 34).map(|_| random()).collect::<Vec<_>>();
        for b in w.chunks_exact_mut(34) {
            b[0] = (b[0] & 0xffff0000) | 0x2000;
        }
        w
    };
    let (gate, up) = (weights(), weights());
    let mut value = || random() as i32 as f32 * 1e-9;
    let x = (0..16 * 512)
        .map(|_| Vec4::new(value(), value(), value(), value()))
        .collect::<Vec<_>>();
    for slots in [(0, 8), (5, 63), (24, 40), (0, 64), (63, 127), (64, 127)] {
        for row in 0..3 {
            for width in [16, 32] {
                for lane in 0..width {
                    let (g, u) =
                        paired_lanes::<false>(&gate, &up, &x, row * 8 * 34, slots, lane, width);
                    for (slot, g, u) in [(slots.0, g.x, u.x), (slots.1, g.y, u.y)] {
                        let start = (slot / 8 * 512) as usize;
                        let single = |w: &[u32]| {
                            super::iq4_xs(w, &x[start..start + 512], row, 2048, lane, width)
                        };
                        assert_eq!(g.to_bits(), single(&gate).to_bits());
                        assert_eq!(u.to_bits(), single(&up).to_bits());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn aligned_gate_single_and_pair_match_gguf_lanes_bitwise() {
    // Construct the new layout by concatenation, independently of iq_offsets.
    fn align(words: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(words.len());
        for row in words.chunks_exact(272) {
            for block in row.chunks_exact(34) {
                out.extend_from_slice(&block[..2]);
            }
            for block in row.chunks_exact(34) {
                out.extend_from_slice(&block[2..]);
            }
        }
        out
    }
    let mut seed = 0x1832_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut matrix = || {
        let mut words: Vec<_> = (0..3 * 272).map(|_| next()).collect();
        for b in words.chunks_exact_mut(34) {
            b[0] = (b[0] & 0xffff_83ff) | 0x2400;
        }
        words
    };
    let (gate, up) = (matrix(), matrix());
    let (ga, ua) = (align(&gate), align(&up));
    let x: Vec<_> = (0..16 * 512)
        .map(|_| Vec4::from_array(std::array::from_fn(|_| next() as i32 as f32 * 1e-9)))
        .collect();
    for row in 0..3 {
        let base = row * 272;
        for width in [16, 32] {
            for lane in 0..width {
                for slots in [(0, 0), (7, 8), (23, 29), (63, 127)] {
                    let (g, u) = paired_lanes::<true>(&ga, &ua, &x, base, slots, lane, width);
                    for (slot, g, u) in [(slots.0, g.x, u.x), (slots.1, g.y, u.y)] {
                        let start = (slot / 8 * 512) as usize;
                        let activations = &x[start..start + 512];
                        for (raw, packed, pair) in [(&gate, &ga, g), (&up, &ua, u)] {
                            let expected = super::iq4_xs(raw, activations, row, 2048, lane, width);
                            let mut sum = 0.0f32;
                            for j in (lane..256).step_by(width as usize) {
                                let i = (j >> 2) * 8 + (j & 3);
                                let a = input(activations, i);
                                let z = input(activations, i + 4);
                                sum += dot8::<true>(packed, base, j, a, z);
                            }
                            assert_eq!(sum.to_bits(), expected.to_bits());
                            assert_eq!(pair.to_bits(), expected.to_bits());
                        }
                    }
                }
            }
        }
    }
}
