//! Specialized single-token kernels for full 16-lane Xe subgroups.
//! Same bindings and per-lane reduction order as main and the MoE graph.
use super::{bytes, centroid, f16_to_f32, input, signed, word, Params};
#[cfg(not(test))]
use spirv_std::arch::subgroup_shuffle;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{
    arch::{subgroup_f_add, IndexUnchecked},
    glam::{UVec3, Vec4},
    spirv,
};

// The host has no live subgroup. Lane i in speed_gate holds centroid(i).
#[cfg(test)]
fn subgroup_shuffle(_: f32, i: u32) -> f32 {
    assert!(i < 16);
    centroid(i)
}

#[inline(always)]
fn put(dst: &mut [f32], i: u32, v: f32) {
    unsafe { *dst.index_unchecked_mut(i as usize) = v }
}

// Each lane holds one IQ4_NL centroid for the entire row. Shuffle by
// nibble to look up the four signed values without a table in memory.
#[inline(always)]
pub(super) fn lookup(lut: f32, q: u32) -> Vec4 {
    Vec4::new(
        subgroup_shuffle(lut, q & 15),
        subgroup_shuffle(lut, (q >> 8) & 15),
        subgroup_shuffle(lut, (q >> 16) & 15),
        subgroup_shuffle(lut, (q >> 24) & 15),
    )
}

#[inline(always)]
fn iq_dot(lut: f32, q: u32, a: Vec4, b: Vec4) -> f32 {
    lookup(lut, q).dot(a) + lookup(lut, q >> 4).dot(b)
}

#[inline(always)]
fn iq_scale(d: u32, scales: u32, sub: u32) -> f32 {
    let lo = (scales >> (4 * sub)) & 15;
    let hi = ((d >> (16 + 2 * sub)) & 3) << 4;
    f16_to_f32(d) * ((lo | hi) as i32 - 32) as f32
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn speed_gate_inner<const PADDED: bool>(
    group: UVec3,
    sg: u32,
    lane: u32,
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    route: &[u32],
    mid: &mut [f32],
) {
    let lut = centroid(lane);
    let row = group.x * 8 + sg;
    let slot = group.y;
    let route_offset = if PADDED {
        (slot >> 3) * 64 + 2 * (slot & 7)
    } else {
        2 * slot
    };
    let expert = word(route, route_offset);
    let base = (expert * 512 + row) * (8 * 34);
    let sub = lane >> 2;
    let x0 = (slot >> 3) * 512 + sub * 8 + (lane & 3);
    let mut g = 0.;
    let mut u = 0.;
    let mut block = 0;
    while block < 8 {
        let p = base + block * 34;
        let i = x0 + block * 64;
        let dg = word(gate, p);
        let du = word(up, p);
        let gs = word(gate, p + 1);
        let us = word(up, p + 1);
        let a = input(x, i);
        let b = input(x, i + 4);
        let c = input(x, i + 32);
        let d = input(x, i + 36);
        g += iq_dot(lut, word(gate, p + 2 + lane), a, b) * iq_scale(dg, gs, sub);
        u += iq_dot(lut, word(up, p + 2 + lane), a, b) * iq_scale(du, us, sub);
        g += iq_dot(lut, word(gate, p + 18 + lane), c, d) * iq_scale(dg, gs, sub + 4);
        u += iq_dot(lut, word(up, p + 18 + lane), c, d) * iq_scale(du, us, sub + 4);
        block += 1;
    }
    let g = subgroup_f_add(g);
    let u = subgroup_f_add(u);
    if lane == 0 {
        let weight = f32::from_bits(word(route, route_offset + 1));
        put(mid, slot * 512 + row, (g / (1. + (-g).exp())) * u * weight);
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "speed_gate"))]
pub fn speed_gate(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    speed_gate_inner::<false>(group, sg, lane, gate, up, x, route, mid);
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "speed_gate_multi"))]
pub fn speed_gate_multi(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
) {
    speed_gate_inner::<true>(group, sg, lane, gate, up, x, route, mid);
}

// Two Q8_0 blocks occupy 17 words. In the first block the data is
// displaced by half a word, in the second the data starts aligned.
#[inline(always)]
fn q8(w: &[u32], x: &[Vec4], row: u32, cols: u32, lane: u32) -> f32 {
    if cols & 63 != 0 {
        return super::q8(w, x, row, cols, lane, 16);
    }
    q8_pairs(w, x, row, cols, lane, 0)
}

// The shared expert uses only 2048- and 512-wide projections. Both are
// multiples of the 64-value tile. x0 is the activation offset in Vec4s.
#[inline(always)]
pub(super) fn q8_pairs(w: &[u32], x: &[Vec4], row: u32, cols: u32, lane: u32, x0: u32) -> f32 {
    let pairs = cols >> 6;
    let start = row * pairs * 17;
    let mut sum = 0.;
    let mut pair = 0;
    while pair < pairs {
        let b = start + pair * 17;
        let a = word(w, b + lane);
        let c = word(w, b + lane + 1);
        let low = word(w, b);
        let high = word(w, b + 8);
        let q = if lane < 8 { (a >> 16) | (c << 16) } else { c };
        let d = f16_to_f32(if lane < 8 { low } else { high >> 16 });
        let v = Vec4::new(signed(q), signed(q >> 8), signed(q >> 16), signed(q >> 24));
        sum += v.dot(input(x, x0 + pair * 16 + lane)) * d;
        pair += 1;
    }
    sum
}

// For each Q4_K or Q5_K block, read its header once for both 128-value
// halves. Unpack two adjacent scales per byte operation. The two halves
// share the same high-bit word in Q5_K.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn k_pair(x: &[Vec4], i: u32, q: u32, h: u32, d: f32, m: f32, s: u32, z: u32) -> f32 {
    let qa = (q & 0x0f0f0f0f) | ((h & 0x01010101) << 4);
    let qb = ((q >> 4) & 0x0f0f0f0f) | ((h & 0x02020202) << 3);
    let a = bytes(qa) * (d * (s & 63) as f32) - Vec4::splat(m * (z & 63) as f32);
    let b = bytes(qb) * (d * ((s >> 8) & 63) as f32) - Vec4::splat(m * ((z >> 8) & 63) as f32);
    a.dot(input(x, i)) + b.dot(input(x, i + 8))
}

#[inline(always)]
fn k_block<const FIVE: bool>(
    w: &[u32],
    x: &[Vec4],
    b: u32,
    x0: u32,
    lane: u32,
    mut sum: f32,
) -> f32 {
    let side = lane >> 3;
    let i = x0 + side * 16 + (lane & 7);
    let dm = word(w, b);
    let d = f16_to_f32(dm);
    let m = f16_to_f32(dm >> 16);
    let s = word(w, b + 1) >> (side * 16);
    let z = word(w, b + 2) >> (side * 16);
    let sz = word(w, b + 3) >> (side * 16);
    let s2 = (sz & 0x0f0f) | ((s >> 2) & 0x3030);
    let z2 = ((sz >> 4) & 0x0f0f) | ((z >> 2) & 0x3030);
    let h = if FIVE {
        word(w, b + 4 + (lane & 7)) >> (side * 2)
    } else {
        0
    };
    let q = b + lane + if FIVE { 12 } else { 4 };
    sum += k_pair(x, i, word(w, q), h, d, m, s, z);
    sum += k_pair(x, i + 32, word(w, q + 16), h >> 4, d, m, s2, z2);
    sum
}

#[inline(always)]
fn q5(w: &[u32], x: &[Vec4], row: u32, cols: u32, lane: u32) -> f32 {
    let blocks = cols >> 8;
    let start = row * blocks * 44;
    let mut sum = 0.;
    let mut block = 0;
    while block < blocks {
        sum = k_block::<true>(w, x, start + block * 44, block * 64, lane, sum);
        block += 1;
    }
    sum
}

#[inline(always)]
fn routed(down: &[u32], route: &[u32], mid: &[Vec4], token: u32, row: u32, lane: u32) -> f32 {
    subgroup_f_add(routed_partial::<16>(down, route, mid, token, row, lane))
}

// Prefill packs 16 route words per token, while the verification graph
// pads each row to a 256-byte descriptor boundary. Mid is dense in both.
#[inline(always)]
fn routed_partial<const ROUTE_STRIDE: u32>(
    down: &[u32],
    route: &[u32],
    mid: &[Vec4],
    token: u32,
    row: u32,
    lane: u32,
) -> f32 {
    let mut sum = 0.;
    let mut r = 0;
    while r < 8 {
        let slot = token * 8 + r;
        let expert = word(route, token * ROUTE_STRIDE + 2 * r);
        let b = (expert * 2048 + row) * 72;
        sum = k_block::<false>(down, mid, b, slot * 128, lane, sum);
        sum = k_block::<false>(down, mid, b + 36, slot * 128 + 64, lane, sum);
        r += 1;
    }
    sum
}

#[spirv(compute(threads(128), entry_point_name = "speed_down"))]
pub fn speed_down(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] y: &mut [f32],
) {
    let row = group.x * 8 + sg;
    let sum = routed(down, route, mid, group.y, row, lane);
    if lane == 0 {
        put(y, group.y * 2048 + row, sum);
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "speed_ffn_down"))]
pub fn speed_ffn_down(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] routes: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] shared_down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] shared_mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out: &mut [f32],
) {
    let row = group.x * 8 + sg;
    let shared = subgroup_f_add(q8(shared_down, shared_mid, row, 512, lane));
    let sum = routed(down, routes, mid, 0, row, lane);
    if lane == 0 {
        let gate = unsafe { *logits.index_unchecked(256) };
        put(out, row, sum + shared * gate);
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "speed_ffn_down_multi"))]
pub fn speed_ffn_down_multi(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] routes: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] shared_down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] shared_mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out: &mut [f32],
) {
    let row = group.x * 8 + sg;
    let token = group.y;
    let shared = subgroup_f_add(q8_pairs(
        shared_down,
        shared_mid,
        row,
        512,
        lane,
        token * 128,
    ));
    let sum = subgroup_f_add(routed_partial::<64>(down, routes, mid, token, row, lane));
    if lane == 0 {
        let gate = unsafe { *logits.index_unchecked((token * 320 + 256) as usize) };
        put(out, token * 2048 + row, sum + shared * gate);
    }
}

// Dispatch [tokens, 256, 1] so adjacent X groups request the same eight
// output coordinates for different tokens. Cache reuse is opportunistic:
// correctness and the original reduction order do not depend on scheduling.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "speed_down_tiled"))]
pub fn speed_down_tiled(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] routes: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] shared_down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] shared_mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out: &mut [f32],
) {
    speed_ffn_down_multi(
        UVec3::new(group.y, group.x, group.z),
        sg,
        lane,
        down,
        routes,
        mid,
        shared_down,
        shared_mid,
        logits,
        out,
    );
}

// A Q6_K block spans 52.5 u32s. Two adjacent blocks always start
// aligned when the row width is divisible by 512. Specialize both loads
// instead of branching on the address of every packed low/high word.
#[inline(always)]
fn q6_word<const ODD: bool>(w: &[u32], i: u32) -> u32 {
    if ODD {
        (word(w, i) >> 16) | (word(w, i + 1) << 16)
    } else {
        word(w, i)
    }
}

#[inline(always)]
fn q6_part<const ODD: bool>(w: &[u32], x: &[Vec4], b: u32, i: u32, lane: u32, side: u32) -> f32 {
    let lo = q6_word::<ODD>(w, b + side * 16 + lane);
    let hi = q6_word::<ODD>(w, b + 32 + side * 8 + (lane & 7)) >> ((lane >> 3) * 2);
    let a = (lo & 0x0f0f0f0f) | ((hi & 0x03030303) << 4);
    let c = ((lo >> 4) & 0x0f0f0f0f) | (hi & 0x30303030);
    let scales = b + 48 + side * 2;
    let shift = (lane >> 2) * 8;
    let sa = signed(q6_word::<ODD>(w, scales) >> shift);
    let sc = signed(q6_word::<ODD>(w, scales + 1) >> shift);
    let bias = Vec4::splat(32.0);
    sa * (bytes(a) - bias).dot(input(x, i)) + sc * (bytes(c) - bias).dot(input(x, i + 16))
}

#[inline(always)]
pub(super) fn q6(w: &[u32], x: &[Vec4], row: u32, cols: u32, lane: u32) -> f32 {
    if cols & 511 != 0 {
        return super::k6(w, x, row, cols, lane, 16);
    }
    let pairs = cols >> 9;
    let start = row * pairs * 105;
    let mut sum = 0.;
    let mut pair = 0;
    while pair < pairs {
        let b = start + pair * 105;
        let i = pair * 128 + lane;
        let d0 = f16_to_f32(word(w, b + 52));
        let d1 = f16_to_f32(word(w, b + 104) >> 16);
        sum += d0 * q6_part::<false>(w, x, b, i, lane, 0);
        sum += d0 * q6_part::<false>(w, x, b, i + 32, lane, 1);
        sum += d1 * q6_part::<true>(w, x, b + 52, i + 64, lane, 0);
        sum += d1 * q6_part::<true>(w, x, b + 52, i + 96, lane, 1);
        pair += 1;
    }
    sum
}

#[spirv(compute(threads(128), entry_point_name = "speed_q5"))]
pub fn speed_q5(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] w: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let row = group.x * 8 + sg;
    if row < p.count {
        let dot = subgroup_f_add(q5(w, x, p.first + row, p.cols, lane));
        if lane == 0 {
            put(y, row, dot);
        }
    }
}

#[spirv(compute(threads(128), entry_point_name = "speed_q6"))]
pub fn speed_q6(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] w: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let row = group.x * 8 + sg;
    if row < p.count {
        let dot = subgroup_f_add(q6(w, x, p.first + row, p.cols, lane));
        if lane == 0 {
            put(y, row, dot);
        }
    }
}

#[spirv(compute(threads(128), entry_point_name = "speed_q8"))]
pub fn speed_q8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] w: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let row = group.x * 8 + sg;
    if row < p.count {
        let dot = subgroup_f_add(q8(w, x, p.first + row, p.cols, lane));
        if lane == 0 {
            put(y, row, dot);
        }
    }
}

#[cfg(test)]
#[test]
fn padded_routes_match_single_token_lanes() {
    let mut seed = 78549u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut down = vec![0u32; 8 * 2048 * 72];
    for expert in down.chunks_exact_mut(2048 * 72) {
        for row in [0, 133, 2047] {
            for block in expert[row * 72..][..72].chunks_exact_mut(36) {
                block[0] = 0x2000_2600;
                for q in &mut block[1..] {
                    *q = random();
                }
            }
        }
    }
    let mut routes = [0u32; 4 * 64];
    let mid = (0..4 * 1024)
        .map(|_| Vec4::from_array(std::array::from_fn(|_| random() as i32 as f32 * 1e-9)))
        .collect::<Vec<_>>();
    for token in 0..4 {
        for r in 0..8 {
            routes[token * 64 + 2 * r] = ((r + 3 * token) % 8) as u32;
        }
        for row in [0, 133, 2047] {
            for lane in 0..16 {
                let expected = routed_partial::<16>(
                    &down,
                    &routes[token * 64..],
                    &mid[token * 1024..],
                    0,
                    row,
                    lane,
                );
                let a = routed_partial::<64>(&down, &routes, &mid, token as u32, row, lane);
                let b = super::block::routed_partial(&down, &routes, &mid, token as u32, row, lane);
                assert_eq!(a.to_bits(), expected.to_bits());
                assert_eq!(b.to_bits(), expected.to_bits());
            }
        }
    }
    for cols in [512, 2048] {
        let mut w = vec![0u32; (cols / 64 * 17) as usize];
        for pair in w.chunks_exact_mut(17) {
            for q in &mut *pair {
                *q = random();
            }
            pair[0] = (pair[0] & 0xffff_0000) | 0x3000;
            pair[8] = (pair[8] & 0x0000_ffff) | 0x2000_0000;
        }
        for token in 0..4 {
            let start = token * (cols / 4);
            for lane in 0..16 {
                let one = super::q8(&w, &mid[start as usize..], 0, cols, lane, 16);
                let batch = q8_pairs(&w, &mid, 0, cols, lane, start);
                assert_eq!(one.to_bits(), batch.to_bits());
            }
        }
    }
}

#[cfg(test)]
#[test]
fn specialized_lanes_match_generic() {
    use ocak_gguf::GgmlType::*;
    let mut seed = 111u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for ty in [IQ4XS, Q4K, Q5K, Q6K, Q8_0] {
        for cols in [256usize, 512, 768, 2048, 8192] {
            let (n, block) = ty.block().unwrap();
            let len = 3 * cols / n * block;
            let mut raw = vec![0; len.next_multiple_of(4)];
            for b in raw[..len].chunks_exact_mut(block) {
                for byte in &mut *b {
                    *byte = (rand() >> 24) as u8;
                }
                let i = if ty == Q6K { 208 } else { 0 };
                let d = ::half::f16::from_f32(rand() as i32 as f32 * 1e-11);
                b[i..i + 2].copy_from_slice(&d.to_le_bytes());
                if matches!(ty, Q4K | Q5K) {
                    b[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
                }
            }
            let w = raw
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>();
            let x = (0..cols / 4)
                .map(|_| Vec4::from_array(std::array::from_fn(|_| rand() as i32 as f32 * 1e-9)))
                .collect::<Vec<_>>();
            let cols = cols as u32;
            for row in 0..3 {
                for lane in 0..16 {
                    let (got, want) = match ty {
                        Q8_0 => (
                            q8(&w, &x, row, cols, lane),
                            super::q8(&w, &x, row, cols, lane, 16),
                        ),
                        Q6K => (
                            q6(&w, &x, row, cols, lane),
                            super::k6(&w, &x, row, cols, lane, 16),
                        ),
                        Q5K => (
                            q5(&w, &x, row, cols, lane),
                            super::k45(&w, &x, row, cols, lane, 16, true),
                        ),
                        Q4K => {
                            let mut sum = 0.;
                            for k in 0..cols / 256 {
                                let b = (row * (cols / 256) + k) * 36;
                                sum = k_block::<false>(&w, &x, b, k * 64, lane, sum);
                            }
                            (sum, super::k45(&w, &x, row, cols, lane, 16, false))
                        }
                        IQ4XS => {
                            let mut sum = 0.;
                            for k in 0..cols / 256 {
                                let b = (row * (cols / 256) + k) * 34;
                                for part in 0..2 {
                                    let sub = (lane >> 2) + 4 * part;
                                    let i = k * 64 + sub * 8 + (lane & 3);
                                    let q = word(&w, b + 2 + lane + part * 16);
                                    let dot =
                                        iq_dot(centroid(lane), q, input(&x, i), input(&x, i + 4));
                                    sum += dot * iq_scale(word(&w, b), word(&w, b + 1), sub);
                                }
                            }
                            (sum, super::iq4_xs(&w, &x, row, cols, lane, 16))
                        }
                        _ => unreachable!(),
                    };
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{ty:?}, k={cols}, row={row}, lane={lane}"
                    );
                }
            }
        }
    }
}
