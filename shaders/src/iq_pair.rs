//! SIMD16 IQ4_XS gate/up with the same route ownership as moe_gate_grouped.
//! Each byte decodes into one exact pair of IQ4_NL centroids. Keep the
//! two dot products in the same order as the register decoder.
use super::{route_offset, scan_routes, GateBatch};
use crate::{f16_to_f32, input, word};
#[cfg(not(test))]
use spirv_std::float::f16x2_to_vec2;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{
    arch::{subgroup_f_add, subgroup_i_add, subgroup_u_min, IndexUnchecked},
    glam::{UVec3, Vec2, Vec4},
    spirv,
};

#[cfg(test)]
fn f16x2_to_vec2(packed: u32) -> Vec2 {
    Vec2::new(f16_to_f32(packed), f16_to_f32(packed >> 16))
}

#[inline(always)]
fn unpack(table: &[u32], q: u32) -> (Vec4, Vec4) {
    let a = f16x2_to_vec2(word(table, q & 255));
    let b = f16x2_to_vec2(word(table, (q >> 8) & 255));
    let c = f16x2_to_vec2(word(table, (q >> 16) & 255));
    let d = f16x2_to_vec2(word(table, q >> 24));
    (Vec4::new(a.x, b.x, c.x, d.x), Vec4::new(a.y, b.y, c.y, d.y))
}

#[inline(always)]
fn dot<const PAIR: bool>(
    w: &[u32],
    table: &[u32],
    b: u32,
    j: u32,
    x: &[Vec4],
    a: u32,
    z: u32,
) -> Vec2 {
    let d = word(w, b);
    let sub = (j >> 2) & 7;
    let scale = ((word(w, b + 1) >> (4 * sub)) & 15) | (((d >> (16 + 2 * sub)) & 3) << 4);
    let (lo, hi) = unpack(table, word(w, b + 2 + (j & 31)));
    let first = lo.dot(input(x, a)) + hi.dot(input(x, a + 4));
    let second = if PAIR {
        lo.dot(input(x, z)) + hi.dot(input(x, z + 4))
    } else {
        0.
    };
    Vec2::new(first, second) * (f16_to_f32(d) * ((scale as i32 - 32) as f32))
}

#[inline(always)]
fn partial<const PAIR: bool>(
    gate: &[u32],
    up: &[u32],
    table: &[u32],
    x: &[Vec4],
    row: u32,
    slots: (u32, u32),
    lane: u32,
) -> (Vec2, Vec2) {
    let mut g = Vec2::ZERO;
    let mut u = Vec2::ZERO;
    let mut j = lane;
    while j < 256 {
        let b = row * (8 * 34) + (j >> 5) * 34;
        let i = (j >> 2) * 8 + (j & 3);
        let a = (slots.0 >> 3) * 512 + i;
        let z = (slots.1 >> 3) * 512 + i;
        g += dot::<PAIR>(gate, table, b, j, x, a, z);
        u += dot::<PAIR>(up, table, b, j, x, a, z);
        j += 16;
    }
    (g, u)
}

#[inline(always)]
fn store(mid: &mut [f32], route: &[u32], slot: u32, row: u32, g: f32, u: f32) {
    let w = f32::from_bits(word(route, route_offset::<true>(slot) + 1));
    let y = (g / (1.0 + (-g).exp())) * u * w;
    unsafe {
        *mid.index_unchecked_mut((slot * 512 + row) as usize) = y;
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "iq_pair_gate"))]
pub fn iq_pair_gate(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &GateBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] table: &[u32],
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
    if subgroup_i_add(before) & 1 != 0 {
        return;
    }
    let partner = subgroup_u_min(next);
    let row = group.x * 8 + sg;
    let index = expert * 512 + row;
    if partner < count {
        let (g, u) = partial::<true>(gate, up, table, x, index, (slot, partner), lane);
        let g = subgroup_f_add(g);
        let u = subgroup_f_add(u);
        if lane == 0 {
            store(mid, route, slot, row, g.x, u.x);
            store(mid, route, partner, row, g.y, u.y);
        }
    } else {
        let (g, u) = partial::<false>(gate, up, table, x, index, (slot, slot), lane);
        let g = subgroup_f_add(g.x);
        let u = subgroup_f_add(u.x);
        if lane == 0 {
            store(mid, route, slot, row, g, u);
        }
    }
}

#[cfg(test)]
#[test]
fn paired_codes_match_register_decode_and_single_lanes() {
    let codes = ocak_gguf::iq_tables::KVALUES_IQ4NL
        .map(|c| u32::from(::half::f16::from_f32(f32::from(c)).to_bits()));
    let table: [u32; 256] = std::array::from_fn(|i| codes[i & 15] | codes[i >> 4] << 16);
    // Check each byte in each position with different neighboring codes.
    for i in 0u32..=255 {
        let q = (i * 0x01010101) ^ 0x0573_a1c9;
        let (lo, hi) = unpack(&table, q);
        assert_eq!(lo, crate::iq4(q));
        assert_eq!(hi, crate::iq4(q >> 4));
    }
    let mut seed = 9043u32;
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
    for slots in [(0, 8), (7, 23), (15, 39), (56, 127)] {
        for row in 0..3 {
            for lane in 0..16 {
                let (g, u) = partial::<true>(&gate, &up, &table, &x, row, slots, lane);
                for (s, a, b) in [(slots.0, g.x, u.x), (slots.1, g.y, u.y)] {
                    let (one_g, one_u) =
                        partial::<false>(&gate, &up, &table, &x, row, (s, s), lane);
                    let start = (s / 8 * 512) as usize;
                    let reference =
                        |w: &[u32]| crate::iq4_xs(w, &x[start..start + 512], row, 2048, lane, 16);
                    assert_eq!(a.to_bits(), reference(&gate).to_bits());
                    assert_eq!(b.to_bits(), reference(&up).to_bits());
                    assert_eq!(a.to_bits(), one_g.x.to_bits());
                    assert_eq!(b.to_bits(), one_u.x.to_bits());
                }
            }
        }
    }
}
