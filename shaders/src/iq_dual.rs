//! SIMD16 computes adjacent output rows of the same IQ4_XS expert.
//! Both gate/up projections for both rows share each activation load.
use super::{route_offset, scan_routes, GateBatch};
use crate::{f16_to_f32, input, iq4, word};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{
    arch::{subgroup_f_add, subgroup_i_add, subgroup_u_min, IndexUnchecked},
    glam::{UVec3, Vec2, Vec4},
    spirv,
};

const ROW_WORDS: u32 = 8 * 34;

// The two components are distinct tokens. Decode only one weight word
// at a time and retain the GGUF gate's two dots and scale order.
#[inline(always)]
fn dot<const PAIR: bool>(w: &[u32], b: u32, j: u32, a: Vec4, z: Vec4, c: Vec4, d: Vec4) -> Vec2 {
    let header = word(w, b);
    let sub = (j >> 2) & 7;
    let scale = ((word(w, b + 1) >> (4 * sub)) & 15) | (((header >> (16 + 2 * sub)) & 3) << 4);
    let q = word(w, b + 2 + (j & 31));
    let lo = iq4(q);
    let hi = iq4(q >> 4);
    let first = lo.dot(a) + hi.dot(z);
    let second = if PAIR { lo.dot(c) + hi.dot(d) } else { 0. };
    Vec2::new(first, second) * (f16_to_f32(header) * ((scale as i32 - 32) as f32))
}

#[inline(always)]
fn partial<const PAIR: bool>(
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    row: u32,
    slots: (u32, u32),
    lane: u32,
) -> (Vec2, Vec2, Vec2, Vec2) {
    let mut g0 = Vec2::ZERO;
    let mut u0 = Vec2::ZERO;
    let mut g1 = Vec2::ZERO;
    let mut u1 = Vec2::ZERO;
    let mut j = lane;
    while j < 256 {
        let b = row * ROW_WORDS + (j >> 5) * 34;
        let i = (j >> 2) * 8 + (j & 3);
        let first = (slots.0 >> 3) * 512 + i;
        let second = (slots.1 >> 3) * 512 + i;
        let a = input(x, first);
        let z = input(x, first + 4);
        let c = if PAIR { input(x, second) } else { Vec4::ZERO };
        let d = if PAIR {
            input(x, second + 4)
        } else {
            Vec4::ZERO
        };
        g0 += dot::<PAIR>(gate, b, j, a, z, c, d);
        u0 += dot::<PAIR>(up, b, j, a, z, c, d);
        g1 += dot::<PAIR>(gate, b + ROW_WORDS, j, a, z, c, d);
        u1 += dot::<PAIR>(up, b + ROW_WORDS, j, a, z, c, d);
        j += 16;
    }
    (g0, u0, g1, u1)
}

#[inline(always)]
fn store(mid: &mut [f32], route: &[u32], slot: u32, row: u32, sums: Vec4) {
    let weight = f32::from_bits(word(route, route_offset::<true>(slot) + 1));
    let a = (sums.x / (1.0 + (-sums.x).exp())) * sums.y * weight;
    let b = (sums.z / (1.0 + (-sums.z).exp())) * sums.w * weight;
    let index = (slot * 512 + row) as usize;
    unsafe {
        *mid.index_unchecked_mut(index) = a;
        *mid.index_unchecked_mut(index + 1) = b;
    }
}

// moe_gate_grouped bindings and [n] push, half the groups: [32, 8*n, 1].
// The original, unmodified IQ4_XS layout is required.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "iq_dual_gate"))]
pub fn iq_dual_gate(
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
    if p.n < 2 || (p.n > 8 && p.n != 16) || slot >= count || group.x >= 32 {
        return;
    }
    let expert = word(route, route_offset::<true>(slot));
    let (before, next) = scan_routes(route, count, slot, expert, lane, 16);
    if subgroup_i_add(before) & 1 != 0 {
        return;
    }
    let partner = subgroup_u_min(next);
    let row = 2 * (group.x * 8 + sg);
    let index = expert * 512 + row;
    if partner < count {
        let (g, u, h, v) = partial::<true>(gate, up, x, index, (slot, partner), lane);
        let g = subgroup_f_add(g);
        let u = subgroup_f_add(u);
        let h = subgroup_f_add(h);
        let v = subgroup_f_add(v);
        if lane == 0 {
            store(mid, route, slot, row, Vec4::new(g.x, u.x, h.x, v.x));
            store(mid, route, partner, row, Vec4::new(g.y, u.y, h.y, v.y));
        }
    } else {
        let (g, u, h, v) = partial::<false>(gate, up, x, index, (slot, slot), lane);
        let g = subgroup_f_add(g.x);
        let u = subgroup_f_add(u.x);
        let h = subgroup_f_add(h.x);
        let v = subgroup_f_add(v.x);
        if lane == 0 {
            store(mid, route, slot, row, Vec4::new(g, u, h, v));
        }
    }
}

#[cfg(test)]
#[test]
fn dual_rows_match_single_and_paired_gates_bitwise_for_every_slot() {
    let mut seed = 0x0d91_7a35u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut matrix = || {
        let mut w: Vec<_> = (0..512 * ROW_WORDS).map(|_| next()).collect();
        for b in w.chunks_exact_mut(34) {
            b[0] = (b[0] & 0xffff_83ff) | 0x2400;
        }
        w
    };
    let (gate, up) = (matrix(), matrix());
    let x: Vec<_> = (0..16 * 512)
        .map(|_| Vec4::from_array(std::array::from_fn(|_| next() as i32 as f32 * 1e-9)))
        .collect();
    let mut pair_index = 0;
    for n in (2..=8u32).chain([16]) {
        for slot in 0..8 * n {
            // Test the singleton and a pair for every rank, moving the
            // partner to another token/rank, including across tile 8.
            let other = (slot + 8 * n.div_ceil(2)) % (8 * n);
            let other = (other & !7) | ((other + 3) & 7);
            let slots = (slot.min(other), slot.max(other));
            let row = 2 * (pair_index % 256);
            pair_index += 1;
            for lane in 0..16 {
                let single = partial::<false>(&gate, &up, &x, row, (slot, slot), lane);
                let pair = partial::<true>(&gate, &up, &x, row, slots, lane);
                for (r, g, u, gp, upair) in [
                    (row, single.0, single.1, pair.0, pair.1),
                    (row + 1, single.2, single.3, pair.2, pair.3),
                ] {
                    let start = (slot / 8 * 512) as usize;
                    let reference =
                        |w: &[u32]| crate::iq4_xs(w, &x[start..start + 512], r, 2048, lane, 16);
                    assert_eq!(g.x.to_bits(), reference(&gate).to_bits());
                    assert_eq!(u.x.to_bits(), reference(&up).to_bits());
                    let (a, b) = super::paired_lanes::<false>(
                        &gate,
                        &up,
                        &x,
                        r * ROW_WORDS,
                        slots,
                        lane,
                        16,
                    );
                    assert_eq!(
                        gp.to_array().map(f32::to_bits),
                        a.to_array().map(f32::to_bits)
                    );
                    assert_eq!(
                        upair.to_array().map(f32::to_bits),
                        b.to_array().map(f32::to_bits)
                    );
                }
            }
        }
    }
    assert!(pair_index >= 256);
}

#[cfg(test)]
#[test]
fn dual_stores_use_original_weights_and_cover_all_rows_once() {
    let mut route = vec![u32::MAX; 16 * 64];
    let mut mid = vec![f32::NAN; 128 * 512];
    for slot in 0..128u32 {
        let weight = 1.0f32 / (slot + 1) as f32;
        route[((slot / 8) * 64 + 2 * (slot % 8) + 1) as usize] = weight.to_bits();
        for group in 0..32 {
            for sg in 0..8 {
                let row = 2 * (group * 8 + sg);
                let i = (slot * 512 + row) as usize;
                assert!(mid[i].is_nan() && mid[i + 1].is_nan());
                let g = row as f32 / 64. - 3.;
                store(&mut mid, &route, slot, row, Vec4::new(g, -1.5, -g, 0.75));
                for (k, a, b) in [(i, g, -1.5), (i + 1, -g, 0.75)] {
                    let expected = (a / (1. + (-a).exp())) * b * weight;
                    assert_eq!(mid[k].to_bits(), expected.to_bits());
                }
            }
        }
    }
    assert!(mid.iter().all(|v| v.is_finite()));
}
