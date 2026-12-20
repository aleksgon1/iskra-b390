//! Group consecutive occurrences of each expert into packets of at most
//! four, preserving their original output slots and FP32 accumulation order.
#[path = "local_iq.rs"]
pub mod local_iq;

use super::{gate_pair_inner, moe_gate_inner, route_offset, GateBatch};
use crate::{f16_to_f32, input, iq4, word};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{
    arch::{
        subgroup_f_add, subgroup_i_add, subgroup_u_min,
        workgroup_memory_barrier_with_group_sync as sync, IndexUnchecked,
    },
    glam::{UVec3, UVec4, Vec2, Vec4},
    spirv,
};

// The graph has at most 128 slots. Sum the number of earlier and later
// hits with one subgroup reduction. Neither counter can carry into the
// next byte. Only the three earliest later hits in a lane can be consumed
// by the owner. Scan backward to keep them sorted in the low three bytes.
#[inline(always)]
fn scan(route: &[u32], count: u32, slot: u32, expert: u32, lane: u32) -> (u32, u32) {
    let mut counts = 0;
    let mut packed = u32::MAX;
    let mut end = (count + 15) & !15;
    while end != 0 {
        end -= 16;
        let i = end + lane;
        if i < count && word(route, route_offset::<true>(i)) == expert {
            if i < slot {
                counts += 1;
            } else if i > slot {
                counts += 256;
                packed = (packed << 8) | i;
            }
        }
    }
    (counts, packed)
}

// At most two pops. The initial 0xff in each missing slot is greater
// than every real slot, even after both shifts.
#[inline(always)]
fn pop(packed: u32, chosen: u32) -> u32 {
    if packed & 255 == chosen {
        packed >> 8
    } else {
        packed
    }
}

#[inline(always)]
fn term(lo: Vec4, hi: Vec4, x: &[Vec4], i: u32) -> f32 {
    lo.dot(input(x, i)) + hi.dot(input(x, i + 4))
}

#[inline(always)]
fn dot<const FOUR: bool>(w: &[u32], b: u32, j: u32, x: &[Vec4], offsets: UVec4) -> Vec4 {
    let d = word(w, b);
    let sub = (j >> 2) & 7;
    let scale = ((word(w, b + 1) >> (4 * sub)) & 15) | (((d >> (16 + 2 * sub)) & 3) << 4);
    let q = word(w, b + 2 + (j & 31));
    let lo = iq4(q);
    let hi = iq4(q >> 4);
    Vec4::new(
        term(lo, hi, x, offsets.x),
        term(lo, hi, x, offsets.y),
        term(lo, hi, x, offsets.z),
        if FOUR { term(lo, hi, x, offsets.w) } else { 0. },
    ) * (f16_to_f32(d) * ((scale as i32 - 32) as f32))
}

#[inline(always)]
fn partial<const FOUR: bool>(
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    row: u32,
    slots: UVec4,
    lane: u32,
) -> (Vec4, Vec4) {
    let starts = (slots >> 3u32) * 512;
    let mut g = Vec4::ZERO;
    let mut u = Vec4::ZERO;
    let mut j = lane;
    while j < 256 {
        let b = row * (8 * 34) + (j >> 5) * 34;
        let offsets = starts + UVec4::splat((j >> 2) * 8 + (j & 3));
        g += dot::<FOUR>(gate, b, j, x, offsets);
        u += dot::<FOUR>(up, b, j, x, offsets);
        j += 16;
    }
    (g, u)
}

#[inline(always)]
fn store(mid: &mut [f32], route: &[u32], slot: u32, row: u32, g: f32, u: f32) {
    let weight = f32::from_bits(word(route, route_offset::<true>(slot) + 1));
    let act = (g / (1.0 + (-g).exp())) * u * weight;
    unsafe {
        *mid.index_unchecked_mut((slot * 512 + row) as usize) = act;
    }
}

// Same graph bindings, padded routes, [64, 8*n, 1] dispatch and [n]
// push constant as moe_gate_grouped. All decisions are subgroup-uniform.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "iq_quad_gate"))]
pub fn iq_quad_gate(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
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
    let expert = word(route, route_offset::<true>(slot));
    let (counts, packed) = scan(route, count, slot, expert, lane);
    let counts = subgroup_i_add(counts);
    if counts & 3 != 0 {
        return;
    }
    let later = counts >> 8;
    if later == 0 {
        moe_gate_inner::<true, false>(group, sg, lane, 16, gate, up, x, route, mid);
        return;
    }
    let row = group.x * 8 + sg;
    let second = subgroup_u_min(packed & 255);
    if later == 1 {
        gate_pair_inner::<true, false>(gate, up, x, route, mid, row, lane, 16, slot, second);
        return;
    }
    let packed = pop(packed, second);
    let third = subgroup_u_min(packed & 255);
    let index = expert * 512 + row;
    let (fourth, g, u) = if later > 2 {
        let fourth = subgroup_u_min(pop(packed, third) & 255);
        let slots = UVec4::new(slot, second, third, fourth);
        let (g, u) = partial::<true>(gate, up, x, index, slots, lane);
        (fourth, g, u)
    } else {
        let slots = UVec4::new(slot, second, third, slot);
        let (g, u) = partial::<false>(gate, up, x, index, slots, lane);
        (slot, g, u)
    };
    let g = subgroup_f_add(g);
    let u = subgroup_f_add(u);
    if lane == 0 {
        store(mid, route, slot, row, g.x, u.x);
        store(mid, route, second, row, g.y, u.y);
        store(mid, route, third, row, g.z, u.z);
        if later > 2 {
            store(mid, route, fourth, row, g.w, u.w);
        }
    }
}

// At width three, lanes 0..7 and 8..15 each check a different other
// token, skipping the current top eight. select8 masks each winner with
// -1 even on ties. Each token can therefore contribute at most one hit.
// Later slots use separate bytes, plus one to reserve zero for no hit.
// Any earlier hit marks a follower. Even 8 + 16 fits in the third byte.
#[inline(always)]
fn triple_hit(route: &[u32], slot: u32, expert: u32, lane: u32) -> u32 {
    let other = lane + if lane >= (slot & !7) { 8 } else { 0 };
    let shift = if other < slot { 16 } else { lane & 8 };
    let hit = word(route, route_offset::<true>(other)) == expert;
    (if hit { other + 1 } else { 0 }) << shift
}

#[inline(always)]
fn triple_slots(packed: u32) -> (u32, u32) {
    if packed >= 1 << 16 {
        return (u32::MAX, 0);
    }
    let a = packed & 255;
    let b = packed >> 8;
    if a == 0 {
        (b, 0)
    } else {
        (a, b)
    }
}

// [64, 24, 1], SIMD16, original IQ4_XS layout and padded route rows.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "iq_triple_gate"))]
pub fn iq_triple_gate(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    let slot = group.y;
    if p.n != 3 || slot >= 24 {
        return;
    }
    let expert = word(route, route_offset::<true>(slot));
    let (second, third) = triple_slots(subgroup_i_add(triple_hit(route, slot, expert, lane)));
    if second == u32::MAX {
        return;
    }
    if second == 0 {
        moe_gate_inner::<true, false>(group, sg, lane, 16, gate, up, x, route, mid);
        return;
    }
    let row = group.x * 8 + sg;
    let second = second - 1;
    if third == 0 {
        gate_pair_inner::<true, false>(gate, up, x, route, mid, row, lane, 16, slot, second);
        return;
    }
    let third = third - 1;
    let slots = UVec4::new(slot, second, third, slot);
    let (g, u) = partial::<false>(gate, up, x, expert * 512 + row, slots, lane);
    let g = subgroup_f_add(g);
    let u = subgroup_f_add(u);
    if lane == 0 {
        store(mid, route, slot, row, g.x, u.x);
        store(mid, route, second, row, g.y, u.y);
        store(mid, route, third, row, g.z, u.z);
    }
}

// At width four, the first two other rows still use triple_hit. The
// third is token 3 unless the current token is itself 3. A later hit
// goes in byte 3, an earlier one joins the follower sum in byte 2
// (at most 8 + 16 + 24). One subgroup sum covers all three rows.
#[inline(always)]
fn four_hits(route: &[u32], slot: u32, expert: u32, lane: u32) -> u32 {
    let mut hits = triple_hit(route, slot, expert, lane);
    if lane < 8 {
        let base = if slot < 24 { 24 } else { 16 };
        let other = base + lane;
        let hit = word(route, route_offset::<true>(other)) == expert;
        hits += (if hit { other + 1 } else { 0 }) << base;
    }
    hits
}

#[inline(always)]
fn four_slots(packed: u32) -> (u32, u32, u32) {
    let (a, b) = triple_slots(packed & 0x00ff_ffff);
    let c = packed >> 24;
    if a == u32::MAX {
        (a, 0, 0)
    } else if a == 0 {
        (c, 0, 0)
    } else if b == 0 {
        (a, c, 0)
    } else {
        (a, b, c)
    }
}

// [64, 32, 1], SIMD16, original IQ4_XS layout and padded route rows.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "iq_four_gate"))]
pub fn iq_four_gate(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    let slot = group.y;
    if p.n != 4 || slot >= 32 {
        return;
    }
    let expert = word(route, route_offset::<true>(slot));
    let (second, third, fourth) = four_slots(subgroup_i_add(four_hits(route, slot, expert, lane)));
    if second == u32::MAX {
        return;
    }
    if second == 0 {
        moe_gate_inner::<true, false>(group, sg, lane, 16, gate, up, x, route, mid);
        return;
    }
    let row = group.x * 8 + sg;
    let second = second - 1;
    if third == 0 {
        gate_pair_inner::<true, false>(gate, up, x, route, mid, row, lane, 16, slot, second);
        return;
    }
    let third = third - 1;
    let index = expert * 512 + row;
    let (g, u) = if fourth == 0 {
        let slots = UVec4::new(slot, second, third, slot);
        partial::<false>(gate, up, x, index, slots, lane)
    } else {
        let slots = UVec4::new(slot, second, third, fourth - 1);
        partial::<true>(gate, up, x, index, slots, lane)
    };
    let g = subgroup_f_add(g);
    let u = subgroup_f_add(u);
    if lane == 0 {
        store(mid, route, slot, row, g.x, u.x);
        store(mid, route, second, row, g.y, u.y);
        store(mid, route, third, row, g.z, u.z);
        if fourth != 0 {
            store(mid, route, fourth - 1, row, g.w, u.w);
        }
    }
}

// Both 256-thread experiments use [32, 8*n, 1] with one SIMD16 per row.
// All sixteen subgroups inspect the same routes, so the owner, number of
// members and every decision around the SLM barriers are workgroup-uniform.
#[inline(always)]
fn short_hit(n: u32, route: &[u32], slot: u32, expert: u32, lane: u32) -> u32 {
    if n == 4 {
        four_hits(route, slot, expert, lane)
    } else if n == 3 || lane < 8 {
        triple_hit(route, slot, expert, lane)
    } else {
        0
    }
}

#[inline(always)]
fn owner(n: u32, route: &[u32], slot: u32, expert: u32, lane: u32) -> (UVec4, u32) {
    let (b, c, d) = four_slots(subgroup_i_add(short_hit(n, route, slot, expert, lane)));
    let count = if b == u32::MAX {
        0
    } else {
        1 + (b != 0) as u32 + (c != 0) as u32 + (d != 0) as u32
    };
    (
        UVec4::new(slot, b.max(1) - 1, c.max(1) - 1, d.max(1) - 1),
        count,
    )
}

// The first four and last four sub-blocks of each IQ4_XS block use
// the same FP16 base. Fetch the header just once for j and j+16.
#[inline(always)]
fn scales(w: &[u32], b: u32, lane: u32) -> Vec2 {
    let d = word(w, b);
    let high = d >> (16 + 2 * (lane >> 2));
    let low = word(w, b + 1) >> (4 * (lane >> 2));
    let a = (low & 15) | ((high & 3) << 4);
    let z = ((low >> 16) & 15) | (((high >> 8) & 3) << 4);
    let base = f16_to_f32(d);
    Vec2::new(
        base * ((a as i32 - 32) as f32),
        base * ((z as i32 - 32) as f32),
    )
}

// One pair of token activation reads feeds both gate and up.
#[inline(always)]
fn joint_term<T: IndexUnchecked<Vec4> + ?Sized>(
    x: &T,
    i: u32,
    gap: u32,
    g: (Vec4, Vec4),
    u: (Vec4, Vec4),
) -> Vec2 {
    let a = unsafe { *x.index_unchecked(i as usize) };
    let z = unsafe { *x.index_unchecked((i + gap) as usize) };
    Vec2::new(g.0.dot(a) + g.1.dot(z), u.0.dot(a) + u.1.dot(z))
}

#[inline(always)]
fn joint<const K: u32, T: IndexUnchecked<Vec4> + ?Sized>(
    g: u32,
    u: u32,
    x: &T,
    offsets: UVec4,
    gap: u32,
) -> (Vec4, Vec4) {
    let g = (iq4(g), iq4(g >> 4));
    let u = (iq4(u), iq4(u >> 4));
    decoded_joint::<K, _>(g, u, x, offsets, gap)
}

#[inline(always)]
fn decoded_joint<const K: u32, T: IndexUnchecked<Vec4> + ?Sized>(
    g: (Vec4, Vec4),
    u: (Vec4, Vec4),
    x: &T,
    offsets: UVec4,
    gap: u32,
) -> (Vec4, Vec4) {
    let a = joint_term(x, offsets.x, gap, g, u);
    let b = if K >= 2 {
        joint_term(x, offsets.y, gap, g, u)
    } else {
        Vec2::ZERO
    };
    let c = if K >= 3 {
        joint_term(x, offsets.z, gap, g, u)
    } else {
        Vec2::ZERO
    };
    let d = if K == 4 {
        joint_term(x, offsets.w, gap, g, u)
    } else {
        Vec2::ZERO
    };
    (Vec4::new(a.x, b.x, c.x, d.x), Vec4::new(a.y, b.y, c.y, d.y))
}

type Sums = (Vec4, Vec4);

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate<const K: u32, const LOCAL: bool, T: IndexUnchecked<Vec4> + ?Sized>(
    gate: &[u32],
    up: &[u32],
    x: &T,
    slots: UVec4,
    base: u32,
    lane: u32,
    mut sums: Sums,
) -> Sums {
    let half = LOCAL && K > 2;
    let mut offsets = if LOCAL {
        UVec4::new(0, if half { 256 } else { 512 }, 512, 768) + UVec4::splat(lane)
    } else {
        (slots >> 3u32) * 512 + UVec4::splat((lane >> 2) * 8 + (lane & 3))
    };
    let gap = if LOCAL { 16 } else { 4 };
    let mut b = base;
    let end = base + if half { 4 * 34 } else { 8 * 34 };
    while b < end {
        let gs = scales(gate, b, lane);
        let us = scales(up, b, lane);
        let q = b + 2 + lane;
        let a = joint::<K, _>(word(gate, q), word(up, q), x, offsets, gap);
        sums.0 += a.0 * gs.x;
        sums.1 += a.1 * us.x;
        let z = joint::<K, _>(
            word(gate, q + 16),
            word(up, q + 16),
            x,
            offsets + UVec4::splat(32),
            gap,
        );
        sums.0 += z.0 * gs.y;
        sums.1 += z.1 * us.y;
        offsets += UVec4::splat(64);
        b += 34;
    }
    sums
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn group_sum<const LOCAL: bool, T: IndexUnchecked<Vec4> + ?Sized>(
    gate: &[u32],
    up: &[u32],
    x: &T,
    slots: UVec4,
    base: u32,
    lane: u32,
    count: u32,
    sums: Sums,
) -> Sums {
    match count {
        1 => accumulate::<1, LOCAL, _>(gate, up, x, slots, base, lane, sums),
        2 => accumulate::<2, LOCAL, _>(gate, up, x, slots, base, lane, sums),
        3 => accumulate::<3, LOCAL, _>(gate, up, x, slots, base, lane, sums),
        _ => accumulate::<4, LOCAL, _>(gate, up, x, slots, base, lane, sums),
    }
}

#[inline(always)]
fn reduce_group(x: Vec4, count: u32) -> Vec4 {
    match count {
        1 => Vec4::new(subgroup_f_add(x.x), 0., 0., 0.),
        2 => subgroup_f_add(Vec2::new(x.x, x.y)).extend(0.).extend(0.),
        _ => subgroup_f_add(x),
    }
}

#[inline(always)]
fn finish_group(
    mid: &mut [f32],
    route: &[u32],
    slots: UVec4,
    count: u32,
    row: u32,
    lane: u32,
    sums: Sums,
) {
    let g = reduce_group(sums.0, count);
    let u = reduce_group(sums.1, count);
    if lane == 0 {
        store(mid, route, slots.x, row, g.x, u.x);
        if count >= 2 {
            store(mid, route, slots.y, row, g.y, u.y);
        }
        if count >= 3 {
            store(mid, route, slots.z, row, g.z, u.z);
        }
        if count == 4 {
            store(mid, route, slots.w, row, g.w, u.w);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256), entry_point_name = "group_gate"))]
pub fn group_gate(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    if p.n < 2 || p.n > 4 || group.y >= 8 * p.n || group.x >= 32 {
        return;
    }
    let expert = word(route, route_offset::<true>(group.y));
    let (slots, count) = owner(p.n, route, group.y, expert, lane);
    if count == 0 {
        return;
    }
    let row = group.x * 16 + sg;
    let base = (expert * 512 + row) * (8 * 34);
    let sums = group_sum::<false, _>(
        gate,
        up,
        x,
        slots,
        base,
        lane,
        count,
        (Vec4::ZERO, Vec4::ZERO),
    );
    finish_group(mid, route, slots, count, row, lane, sums);
}

// A packet starts at every fourth occurrence of an expert. Its first
// slot is owned locally, the next three are taken in ascending order.
#[inline(always)]
fn packet_count(counts: u32) -> u32 {
    if counts & 3 == 0 {
        1 + (counts >> 8).min(3)
    } else {
        0
    }
}

#[inline(always)]
fn wide_owner(n: u32, route: &[u32], slot: u32, expert: u32, lane: u32) -> (UVec4, u32) {
    let (counts, packed) = scan(route, n * 8, slot, expert, lane);
    let count = packet_count(subgroup_i_add(counts));
    let mut slots = UVec4::splat(slot);
    if count >= 2 {
        slots.y = subgroup_u_min(packed & 255);
        if count >= 3 {
            let packed = pop(packed, slots.y);
            slots.z = subgroup_u_min(packed & 255);
            if count == 4 {
                slots.w = subgroup_u_min(pop(packed, slots.z) & 255);
            }
        }
    }
    (slots, count)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn wide_group<const ROWS: u32>(
    group: UVec3,
    sg: u32,
    lane: u32,
    n: u32,
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    route: &[u32],
    mid: &mut [f32],
) {
    let slot = group.y;
    if n < 5 || (n > 8 && n != 16) || slot >= n * 8 || group.x >= 512 / ROWS {
        return;
    }
    let expert = word(route, route_offset::<true>(slot));
    let (slots, count) = wide_owner(n, route, slot, expert, lane);
    if count == 0 {
        return;
    }
    let row = group.x * ROWS + sg;
    let base = (expert * 512 + row) * (8 * 34);
    let sums = group_sum::<false, _>(
        gate,
        up,
        x,
        slots,
        base,
        lane,
        count,
        (Vec4::ZERO, Vec4::ZERO),
    );
    finish_group(mid, route, slots, count, row, lane, sums);
}

// Both kernels use the full padded route and activation arrays at n=16.
// Dispatch [32,8*n,1] for wide_group_gate and [64,8*n,1] for wide_half_gate.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256), entry_point_name = "wide_group_gate"))]
pub fn wide_group_gate(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    wide_group::<16>(group, sg, lane, p.n, gate, up, x, route, mid);
}

// Merge consecutive row tiles only. Every subgroup for a given y keeps
// the same expert, owner calculation, slot order and reduction as before.
macro_rules! larger_group_gate {
    ($entry:ident, $name:literal, $threads:tt, $base:ident) => {
        #[allow(clippy::too_many_arguments)]
        #[spirv(compute(threads($threads), entry_point_name = $name))]
        pub fn $entry(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(subgroup_id)] sg: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            #[spirv(push_constant)] p: &GateBatch,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
        ) {
            let (tile, sub) = crate::block::tile256(group.x, sg, $threads);
            let g = UVec3::new(tile, group.y, group.z);
            $base(g, sub, lane, p, gate, up, x, route, mid);
        }
    };
}

// Push [n], dispatch [16,8*n,1] for 512 threads and [8,8*n,1] for 1024.
larger_group_gate!(group512_gate, "group512_gate", 512, group_gate);
larger_group_gate!(group1024_gate, "group1024_gate", 1024, group_gate);
larger_group_gate!(
    wide_group512_gate,
    "wide_group512_gate",
    512,
    wide_group_gate
);
larger_group_gate!(
    wide_group1024_gate,
    "wide_group1024_gate",
    1024,
    wide_group_gate
);

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "wide_half_gate"))]
pub fn wide_half_gate(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    wide_group::<8>(group, sg, lane, p.n, gate, up, x, route, mid);
}

// 16 KiB. Transpose the 4x2 runs of Vec4 within each 32-vector region
// so each SIMD16 reads a contiguous half from SLM. For one or two tokens
// the whole input fits. For three or four use two passes over 1024 floats.
type Tile = [Vec4; 1024];

#[inline(always)]
fn stage(x: &[Vec4], tile: &mut Tile, slots: UVec4, count: u32, pass: u32, thread: u32) {
    let i = pass * 256 + thread;
    let j = ((thread & !31) | ((thread & 4) << 2) | ((thread & 24) >> 1) | (thread & 3)) as usize;
    let a = (slots.x >> 3) * 512 + i;
    let b = (slots.y >> 3) * 512 + i;
    unsafe {
        *tile.index_unchecked_mut(j) = input(x, a);
        if count <= 2 {
            *tile.index_unchecked_mut(j + 256) = input(x, a + 256);
            if count == 2 {
                *tile.index_unchecked_mut(j + 512) = input(x, b);
                *tile.index_unchecked_mut(j + 768) = input(x, b + 256);
            }
        } else {
            *tile.index_unchecked_mut(j + 256) = input(x, b);
            *tile.index_unchecked_mut(j + 512) = input(x, (slots.z >> 3) * 512 + i);
            if count == 4 {
                *tile.index_unchecked_mut(j + 768) = input(x, (slots.w >> 3) * 512 + i);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256), entry_point_name = "slm_gate"))]
pub fn slm_gate(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
    #[spirv(workgroup)] tile: &mut Tile,
) {
    if p.n < 2 || p.n > 4 || group.y >= 8 * p.n || group.x >= 32 {
        return;
    }
    let expert = word(route, route_offset::<true>(group.y));
    let (slots, count) = owner(p.n, route, group.y, expert, lane);
    if count == 0 {
        return;
    }
    let row = group.x * 16 + sg;
    let base = (expert * 512 + row) * (8 * 34);
    let mut sums = (Vec4::ZERO, Vec4::ZERO);
    let mut pass = 0;
    loop {
        if pass != 0 {
            sync();
        }
        stage(x, tile, slots, count, pass, sg * 16 + lane);
        sync();
        sums = group_sum::<true, _>(
            gate,
            up,
            tile,
            slots,
            base + pass * 4 * 34,
            lane,
            count,
            sums,
        );
        if count <= 2 || pass != 0 {
            break;
        }
        pass = 1;
    }
    finish_group(mid, route, slots, count, row, lane, sums);
}

// Reuse the unused words of the padded route row. One descriptor per
// owner covers up to four matching slots. Byte 3 is 0xff for followers.
#[inline(always)]
fn pack(a: u32, b: u32, c: u32, later: u32) -> u32 {
    (a & 255) | ((b & 255) << 8) | ((c & 255) << 16) | (later.min(3) << 24)
}

// One invocation per top-8 winner in shared_top8_quad. Top-8 is unique
// within each token, so each of the other three rows contributes at most
// one slot. Scan rows in reverse to leave the earliest hit in byte zero.
#[inline(always)]
pub(crate) fn prepare_small(winners: &[u32; 32], n: u32, slot: u32, route: &mut [u32]) {
    let expert = unsafe { *winners.index_unchecked(slot as usize) };
    let mut packed = u32::MAX;
    let mut count = 0;
    let mut token = n;
    while token != 0 {
        token -= 1;
        if token != slot >> 3 {
            let base = token * 8;
            let mut hit = 255;
            let mut i = base;
            while i < base + 8 {
                let id = unsafe { *winners.index_unchecked(i as usize) };
                hit = if id == expert { i } else { hit };
                i += 1;
            }
            if hit != 255 {
                packed = (packed << 8) | hit;
                count += 1;
            }
        }
    }
    let meta = if packed & 255 < slot {
        u32::MAX
    } else {
        pack(packed, packed >> 8, packed >> 16, count)
    };
    unsafe {
        *route.index_unchecked_mut(super::assignment_offset(slot)) = meta;
    }
}

#[spirv(compute(threads(128), entry_point_name = "iq_quad_routes"))]
pub fn iq_quad_routes(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] route: &mut [u32],
) {
    if p.n != 16 || group.x >= 16 {
        return;
    }
    let slot = group.x * 8 + sg;
    let expert = word(route, route_offset::<true>(slot));
    let (counts, packed) = scan(route, 128, slot, expert, lane);
    let counts = subgroup_i_add(counts);
    let meta = if counts & 3 == 0 {
        let second = subgroup_u_min(packed & 255);
        let packed = pop(packed, second);
        let third = subgroup_u_min(packed & 255);
        let fourth = subgroup_u_min(pop(packed, third) & 255);
        pack(second, third, fourth, counts >> 8)
    } else {
        u32::MAX
    };
    if lane == 0 {
        unsafe {
            *route.index_unchecked_mut(super::assignment_offset(slot)) = meta;
        }
    }
}

// Same graph bindings, padded routes, [64, 8*n, 1] dispatch and [n]
// push constant as moe_gate_grouped. All decisions are subgroup-uniform.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "iq_quad_prepared"))]
pub fn iq_quad_prepared(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    let slot = group.y;
    if (p.n != 16 && (p.n < 2 || p.n > 4)) || slot >= p.n * 8 {
        return;
    }
    let meta = unsafe { *route.index_unchecked(super::assignment_offset(slot)) };
    if meta == u32::MAX {
        return;
    }
    let later = meta >> 24;
    if later == 0 {
        moe_gate_inner::<true, false>(group, sg, lane, 16, gate, up, x, route, mid);
        return;
    }
    let row = group.x * 8 + sg;
    let second = meta & 255;
    if later == 1 {
        gate_pair_inner::<true, false>(gate, up, x, route, mid, row, lane, 16, slot, second);
        return;
    }
    let third = (meta >> 8) & 255;
    let expert = word(route, route_offset::<true>(slot));
    let index = expert * 512 + row;
    let (fourth, g, u) = if later > 2 {
        let fourth = (meta >> 16) & 255;
        let slots = UVec4::new(slot, second, third, fourth);
        let (g, u) = partial::<true>(gate, up, x, index, slots, lane);
        (fourth, g, u)
    } else {
        let slots = UVec4::new(slot, second, third, slot);
        let (g, u) = partial::<false>(gate, up, x, index, slots, lane);
        (slot, g, u)
    };
    let g = subgroup_f_add(g);
    let u = subgroup_f_add(u);
    if lane == 0 {
        store(mid, route, slot, row, g.x, u.x);
        store(mid, route, second, row, g.y, u.y);
        store(mid, route, third, row, g.z, u.z);
        if later > 2 {
            store(mid, route, fourth, row, g.w, u.w);
        }
    }
}

#[cfg(test)]
fn check_packets<const SLOTS: usize>(
    hits: fn(&[u32], u32, u32, u32) -> u32,
    decode: fn(u32) -> (u32, u32, u32),
) {
    let check = |ids: [u32; SLOTS]| {
        // Poison the padding with a real expert and make all weights equal.
        let mut route = vec![255u32; SLOTS / 8 * 64];
        for (slot, &expert) in ids.iter().enumerate() {
            let offset = route_offset::<true>(slot as u32) as usize;
            route[offset] = expert;
            route[offset + 1] = 0.125f32.to_bits();
        }
        let mut writes = [0u8; SLOTS];
        for slot in 0..SLOTS as u32 {
            let expert = ids[slot as usize];
            let packed = (0..16).map(|lane| hits(&route, slot, expert, lane)).sum();
            let (second, third, fourth) = decode(packed);
            let mut matches = (0..SLOTS as u32).filter(|&i| ids[i as usize] == expert);
            if matches.next() != Some(slot) {
                assert_eq!((second, third, fourth), (u32::MAX, 0, 0));
                continue;
            }
            assert_eq!(second, matches.next().map_or(0, |i| i + 1));
            assert_eq!(third, matches.next().map_or(0, |i| i + 1));
            assert_eq!(fourth, matches.next().map_or(0, |i| i + 1));
            assert_eq!(matches.next(), None);
            writes[slot as usize] += 1;
            for hit in [second, third, fourth] {
                if hit != 0 {
                    writes[(hit - 1) as usize] += 1;
                }
            }
        }
        assert_eq!(writes, [1; SLOTS]);
    };

    // Equal logits select IDs 0..7 in ascending order in block::select8.
    check(std::array::from_fn(|slot| (slot & 7) as u32));
    // Each digit gives the rank of expert 255 in one token, or 8 for a
    // miss. Cover all 9^n combinations, including n-1 earlier hits.
    for case in 0..9usize.pow((SLOTS / 8) as u32) {
        check(std::array::from_fn(|slot| {
            let rank = case / 9usize.pow((slot / 8) as u32) % 9;
            if rank == slot % 8 {
                255
            } else {
                slot as u32
            }
        }));
    }
}

#[cfg(test)]
#[test]
fn short_packets_cover_every_owner_and_follower() {
    check_packets::<16>(|r, s, e, l| short_hit(2, r, s, e, l), four_slots);
    check_packets::<24>(|r, s, e, l| short_hit(3, r, s, e, l), four_slots);
    check_packets::<32>(|r, s, e, l| short_hit(4, r, s, e, l), four_slots);
}

#[cfg(test)]
#[test]
fn grouped_and_staged_lanes_match_iq4_xs_bitwise() {
    let mut seed = 0xd9468_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut matrix = || {
        let mut w: Vec<_> = (0..512 * 8 * 34).map(|_| next()).collect();
        for block in w.chunks_exact_mut(34) {
            block[0] = (block[0] & 0xffff_83ff) | 0x2400;
        }
        w
    };
    let (gate, up) = (matrix(), matrix());
    let x: Vec<_> = (0..4 * 512)
        .map(|_| Vec4::from_array(std::array::from_fn(|_| next() as i32 as f32 * 1e-9)))
        .collect();
    for mask in 1..16u32 {
        let count = mask.count_ones();
        let mut ids = [0; 4];
        for (k, token) in (0..4).filter(|t| mask & (1 << t) != 0).enumerate() {
            ids[k] = token * 8 + (7 - token);
        }
        let slots = UVec4::from_array(ids);
        let mut tiles = [[Vec4::splat(f32::NAN); 1024]; 2];
        let passes = if count <= 2 { 1 } else { 2 };
        for pass in 0..passes {
            for thread in 0..256 {
                stage(&x, &mut tiles[pass as usize], slots, count, pass, thread);
            }
        }
        for group in [0, 31] {
            for sg in 0..16 {
                let row = group * 16 + sg;
                let base = row * 8 * 34;
                for lane in 0..16 {
                    let mut slm = (Vec4::ZERO, Vec4::ZERO);
                    let global = group_sum::<false, _>(
                        &gate,
                        &up,
                        x.as_slice(),
                        slots,
                        base,
                        lane,
                        count,
                        slm,
                    );
                    for pass in 0..passes {
                        slm = group_sum::<true, _>(
                            &gate,
                            &up,
                            &tiles[pass as usize],
                            slots,
                            base + pass * 4 * 34,
                            lane,
                            count,
                            slm,
                        );
                    }
                    for (k, slot) in ids.iter().copied().take(count as usize).enumerate() {
                        let start = (slot >> 3) as usize * 512;
                        let values = &x[start..start + 512];
                        for (w, a, b) in
                            [(&gate, global.0[k], slm.0[k]), (&up, global.1[k], slm.1[k])]
                        {
                            let expected = crate::iq4_xs(w, values, row, 2048, lane, 16);
                            assert_eq!(a.to_bits(), expected.to_bits());
                            assert_eq!(b.to_bits(), expected.to_bits());
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn triple_packets_cover_all_ranks_and_tied_top_eight_once() {
    check_packets::<24>(triple_hit, |packed| {
        let (a, b) = triple_slots(packed);
        (a, b, 0)
    });
}

#[cfg(test)]
#[test]
fn four_packets_cover_all_ranks_and_tied_top_eight_once() {
    check_packets::<32>(four_hits, four_slots);
}

#[test]
fn packed_routes_preserve_all_slots_and_cap_the_count() {
    for id in 0..128 {
        for n in 0..16 {
            let p = pack(id, 127 - id, id / 3, n);
            assert_ne!(p, u32::MAX);
            assert_eq!(
                (p & 255, (p >> 8) & 255, (p >> 16) & 255, p >> 24),
                (id, 127 - id, id / 3, n.min(3))
            );
            let pos = super::assignment_offset(id);
            assert_eq!(pos / 64, id as usize / 8);
            assert!((16..24).contains(&(pos % 64)));
        }
    }
}

#[cfg(test)]
#[test]
fn fused_small_routes_match_sorted_groups_without_touching_scores_or_padding() {
    for n in 2..=4u32 {
        for mask in 0..1u32 << n {
            for shift in 0..8u32 {
                let mut winners = [255u32; 32];
                let mut route = [0xcafe_babe; 4 * 64];
                let mut occurrences = vec![Vec::new(); 256];
                for slot in 0..n * 8 {
                    let token = slot >> 3;
                    let rank = (slot + token * shift) & 7;
                    let id = if mask & (1 << token) != 0 {
                        255 - rank
                    } else {
                        token * 8 + rank
                    };
                    winners[slot as usize] = id;
                    occurrences[id as usize].push(slot);
                    let pos = route_offset::<true>(slot) as usize;
                    route[pos] = id;
                    route[pos + 1] = (0.1 * (slot + 1) as f32).to_bits();
                }
                let mut expected = route;
                for slots in occurrences.iter().filter(|v| !v.is_empty()) {
                    let mut bytes = [255u8; 4];
                    bytes[3] = (slots.len() - 1) as u8;
                    for (i, &other) in slots[1..].iter().enumerate() {
                        bytes[i] = other as u8;
                        expected[super::assignment_offset(other)] = u32::MAX;
                    }
                    expected[super::assignment_offset(slots[0])] = u32::from_le_bytes(bytes);
                }
                for slot in 0..n * 8 {
                    prepare_small(&winners, n, slot, &mut route);
                }
                assert_eq!(route, expected, "n={n}, mask={mask}, shift={shift}");
            }
        }
    }
}

#[cfg(test)]
#[test]
fn wide_packets_cover_every_repeat_mask_and_route_slot() {
    for n in [5u32, 6, 7, 8, 16] {
        let mut route = vec![255; n as usize * 64];
        let mut covered = [false; 128];
        // Exercise every subset of tokens containing expert 255. Vary
        // its rank across masks and include runs of hits on the same lane.
        for mask in 1..1u32 << n {
            let mut hits = [0; 16];
            let mut len = 0;
            for t in 0..n {
                // Remove the fixed hit bit before picking three free bits.
                let other = (mask & ((1 << t) - 1)) | ((mask >> (t + 1)) << t);
                let rank = if mask == (1 << n) - 1 {
                    7
                } else {
                    (other ^ t) & 7
                };
                for r in 0..8 {
                    let slot = t * 8 + r;
                    let hit = mask & (1 << t) != 0 && rank == r;
                    route[route_offset::<true>(slot) as usize] = if hit { 255 } else { slot };
                    if hit {
                        hits[len] = slot;
                        len += 1;
                        covered[slot as usize] = true;
                    }
                }
            }
            for (rank, &slot) in hits[..len].iter().enumerate() {
                let mut counts = 0;
                let mut packed = [0; 16];
                for (lane, p) in packed.iter_mut().enumerate() {
                    let (c, bits) = scan(&route, n * 8, slot, 255, lane as u32);
                    counts += c;
                    *p = bits;
                }
                let count = packet_count(counts) as usize;
                if rank % 4 != 0 {
                    assert_eq!(count, 0);
                    continue;
                }
                assert_eq!(count, (len - rank).min(4));
                for &want in &hits[rank + 1..rank + count] {
                    let next = packed.iter().map(|p| p & 255).min().unwrap();
                    assert_eq!(next, want);
                    packed = packed.map(|p| pop(p, next));
                }
            }
        }
        assert!(covered[..n as usize * 8].iter().all(|&seen| seen));
    }
}

#[cfg(test)]
#[test]
fn owners_cover_each_route_once_in_original_order() {
    for n in (2..=8u32).chain([16]) {
        let count = n * 8;
        for repeats in 1..=n {
            // Include the same lane on many successive scans, an expert
            // moving between lanes, and tails of all sizes after each quad.
            let mut route = vec![u32::MAX; n as usize * 64];
            let mut occurrences = vec![Vec::new(); 256];
            for slot in 0..count {
                let token = slot >> 3;
                let id = match slot & 7 {
                    0 if token < repeats => 255,
                    0 => 128 + token,
                    r if r == 1 + (token * 3) % 7 => 254,
                    r => r + (token % 5) * 8,
                };
                route[route_offset::<true>(slot) as usize] = id;
                occurrences[id as usize].push(slot);
            }
            let mut writes = vec![0; count as usize];
            for slot in 0..count {
                let id = route[route_offset::<true>(slot) as usize];
                let mut counts = 0u32;
                let mut lanes = [0u32; 16];
                for (lane, packed) in lanes.iter_mut().enumerate() {
                    let (rank, data) = scan(&route, count, slot, id, lane as u32);
                    counts += rank;
                    *packed = data;
                }
                let expected = &occurrences[id as usize];
                let rank = expected.iter().position(|&s| s == slot).unwrap();
                assert_eq!(counts & 255, rank as u32);
                assert_eq!(counts >> 8, (expected.len() - rank - 1) as u32);
                if counts & 3 != 0 {
                    continue;
                }
                let mut slots = vec![slot];
                for _ in 0..(counts >> 8).min(3) {
                    let chosen = lanes.iter().map(|&p| p & 255).min().unwrap();
                    slots.push(chosen);
                    lanes = lanes.map(|p| pop(p, chosen));
                }
                assert_eq!(slots, expected[rank..expected.len().min(rank + 4)]);
                for s in slots {
                    writes[s as usize] += 1;
                }
            }
            assert!(writes.iter().all(|&n| n == 1));
        }
    }
}

#[cfg(test)]
#[test]
fn triples_and_quads_match_individual_expert_lanes_bitwise() {
    let mut seed = 0x9037_u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut matrix = || {
        let mut w: Vec<_> = (0..3 * 8 * 34).map(|_| rand()).collect();
        for b in w.chunks_exact_mut(34) {
            let scale = ::half::f16::from_f32(rand() as i32 as f32 * 1e-11);
            b[0] = (b[0] & 0xffff_0000) | u32::from(scale.to_bits());
        }
        w
    };
    let (gate, up) = (matrix(), matrix());
    let x: Vec<_> = (0..16 * 512)
        .map(|_| Vec4::from_array(std::array::from_fn(|_| rand() as i32 as f32 * 1e-9)))
        .collect();
    for ids in [[0, 8, 16, 24], [6, 10, 23, 39], [55, 63, 71, 127]] {
        let slots = UVec4::from_array(ids);
        // A triple must ignore its inactive component, even on poisoned data.
        let mut poisoned = x.clone();
        poisoned[slots.w as usize / 8 * 512..].fill(Vec4::splat(f32::NAN));
        for row in 0..3 {
            for lane in 0..16 {
                let (g, u) = partial::<true>(&gate, &up, &x, row, slots, lane);
                let (tg, tu) = partial::<false>(&gate, &up, &poisoned, row, slots, lane);
                assert_eq!((tg.w, tu.w), (0., 0.));
                for (k, s) in ids.into_iter().enumerate() {
                    let start = s as usize / 8 * 512;
                    let reference =
                        |w: &[u32]| crate::iq4_xs(w, &x[start..start + 512], row, 2048, lane, 16);
                    assert_eq!(g[k].to_bits(), reference(&gate).to_bits());
                    assert_eq!(u[k].to_bits(), reference(&up).to_bits());
                    if k < 3 {
                        assert_eq!(tg[k].to_bits(), g[k].to_bits());
                        assert_eq!(tu[k].to_bits(), u[k].to_bits());
                    }
                }
            }
        }
    }
}
