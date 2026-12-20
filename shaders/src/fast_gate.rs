//! SIMD16 replacement for moe_gate_grouped. The same [64, 8*n, 1]
//! dispatch and [n] push use ordinary IQ4_XS weights and padded routes.
use super::{
    centroid, f16_to_f32, input,
    moe::{route_offset, scan_routes, GateBatch},
    speed::lookup,
    word,
};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{
    arch::{subgroup_f_add, subgroup_i_add, subgroup_u_min, IndexUnchecked},
    glam::{UVec3, Vec2, Vec4},
    spirv,
};

// The two halves use sub and sub+4. Their low scale nibbles are 16 bits
// apart and their high two bits are 8 bits apart. Convert d just once.
#[inline(always)]
fn scales(w: &[u32], block: u32, sub: u32) -> Vec2 {
    let header = word(w, block);
    let low = word(w, block + 1) >> (4 * sub);
    let high = header >> (12 + 2 * sub);
    let a = (low & 15) | (high & 48);
    let b = ((low >> 16) & 15) | ((high >> 8) & 48);
    let d = f16_to_f32(header);
    Vec2::new(d * (a as i32 - 32) as f32, d * (b as i32 - 32) as f32)
}

// Each lane holds centroid(lane). Decode the packed byte once per
// projection and reuse both vectors for a second token when present.
#[inline(always)]
fn dot<const PAIR: bool>(lut: f32, q: u32, a: Vec4, b: Vec4, c: Vec4, d: Vec4) -> Vec2 {
    let lo = lookup(lut, q);
    let hi = lookup(lut, q >> 4);
    let first = lo.dot(a) + hi.dot(b);
    let second = if PAIR { lo.dot(c) + hi.dot(d) } else { 0. };
    Vec2::new(first, second)
}

#[inline(always)]
fn half<const PAIR: bool>(
    lut: f32,
    gate: u32,
    up: u32,
    x: &[Vec4],
    i: u32,
    j: u32,
) -> (Vec2, Vec2) {
    let a = input(x, i);
    let b = input(x, i + 4);
    let c = if PAIR { input(x, j) } else { Vec4::ZERO };
    let d = if PAIR { input(x, j + 4) } else { Vec4::ZERO };
    (
        dot::<PAIR>(lut, gate, a, b, c, d),
        dot::<PAIR>(lut, up, a, b, c, d),
    )
}

#[inline(always)]
fn partial<const PAIR: bool>(
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    row: u32,
    slot: u32,
    partner: u32,
    lane: u32,
) -> (Vec2, Vec2) {
    let lut = centroid(lane);
    let sub = lane >> 2;
    let start = sub * 8 + (lane & 3);
    let mut i = (slot >> 3) * 512 + start;
    let mut j = (partner >> 3) * 512 + start;
    let mut base = row * (8 * 34);
    let mut g = Vec2::ZERO;
    let mut u = Vec2::ZERO;
    let mut block = 0;
    while block < 8 {
        let gs = scales(gate, base, sub);
        let us = scales(up, base, sub);
        let q = base + 2 + lane;
        // Preserve the two successive j=lane and j=lane+16 accumulations
        // of the baseline. Never add the halves together before the sum.
        let (ga, ua) = half::<PAIR>(lut, word(gate, q), word(up, q), x, i, j);
        g += ga * gs.x;
        u += ua * us.x;
        let (gb, ub) = half::<PAIR>(lut, word(gate, q + 16), word(up, q + 16), x, i + 32, j + 32);
        g += gb * gs.y;
        u += ub * us.y;
        i += 64;
        j += 64;
        base += 34;
        block += 1;
    }
    (g, u)
}

#[inline(always)]
fn store(mid: &mut [f32], route: &[u32], row: u32, slot: u32, g: f32, u: f32) {
    let weight = f32::from_bits(word(route, route_offset::<true>(slot) + 1));
    let act = (g / (1.0 + (-g).exp())) * u * weight;
    unsafe {
        *mid.index_unchecked_mut((slot * 512 + row) as usize) = act;
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "fast_gate_grouped"))]
pub fn fast_gate_grouped(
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
    if slot >= count || (p.n > 8 && p.n != 16) {
        return;
    }
    let expert = word(route, route_offset::<true>(slot));
    let (before, next) = scan_routes(route, count, slot, expert, lane, 16);
    // Only subgroup-uniform decisions precede the centroid shuffles.
    if subgroup_i_add(before) & 1 != 0 {
        return;
    }
    let partner = subgroup_u_min(next);
    let row = group.x * 8 + sg;
    let index = expert * 512 + row;
    if partner < count {
        let (g, u) = partial::<true>(gate, up, x, index, slot, partner, lane);
        let g = subgroup_f_add(g);
        let u = subgroup_f_add(u);
        if lane == 0 {
            store(mid, route, row, slot, g.x, u.x);
            store(mid, route, row, partner, g.y, u.y);
        }
    } else {
        let (g, u) = partial::<false>(gate, up, x, index, slot, slot, lane);
        let g = subgroup_f_add(g.x);
        let u = subgroup_f_add(u.x);
        if lane == 0 {
            store(mid, route, row, slot, g, u);
        }
    }
}

#[cfg(test)]
#[test]
fn fast_gate_lanes_match_iq4_xs_bitwise() {
    let mut seed = 7243u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut weights = || {
        let mut w = (0..3 * 8 * 34).map(|_| random()).collect::<Vec<_>>();
        for b in w.chunks_exact_mut(34) {
            let d = ::half::f16::from_f32(random() as i32 as f32 * 1e-11);
            b[0] = (b[0] & 0xffff_0000) | u32::from(d.to_bits());
        }
        w
    };
    let (gate, up) = (weights(), weights());
    let x = (0..16 * 512)
        .map(|_| Vec4::from_array(std::array::from_fn(|_| random() as i32 as f32 * 1e-9)))
        .collect::<Vec<_>>();
    // Include the first and final slots and a pair across the 8-token boundary.
    for (slot, partner) in [(0, 8), (5, 63), (60, 65), (80, 127)] {
        for row in 0..3 {
            for lane in 0..16 {
                let (g, u) = partial::<true>(&gate, &up, &x, row, slot, partner, lane);
                for (s, a, b) in [(slot, g.x, u.x), (partner, g.y, u.y)] {
                    let start = (s / 8 * 512) as usize;
                    let single =
                        |w: &[u32]| super::iq4_xs(w, &x[start..start + 512], row, 2048, lane, 16);
                    let (sg, su) = partial::<false>(&gate, &up, &x, row, s, s, lane);
                    assert_eq!(a.to_bits(), single(&gate).to_bits());
                    assert_eq!(b.to_bits(), single(&up).to_bits());
                    assert_eq!(sg.x.to_bits(), a.to_bits());
                    assert_eq!(su.x.to_bits(), b.to_bits());
                }
            }
        }
    }
}
