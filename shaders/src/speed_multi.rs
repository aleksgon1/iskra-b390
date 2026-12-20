//! SIMD16 verification projections. Each entry has the multi_mv ABI.
//! The planner selects one format before dispatch. A lane unpacks weights
//! once and reuses them for 2..8 or 16 independent FP32 dot products.
use super::{
    bytes, f16_to_f32, half,
    multi::{write_row, write_wide, Multi, Tokens},
    signed,
    soa::Batch,
    unaligned, word,
};
use spirv_std::{
    arch::subgroup_f_add,
    glam::{UVec3, Vec2, Vec3, Vec4},
    spirv,
};

#[inline(always)]
fn i8x4(q: u32) -> Vec4 {
    Vec4::new(signed(q), signed(q >> 8), signed(q >> 16), signed(q >> 24))
}

// Every pair of Q8_0 blocks spans exactly 17 words. Coalesced loads of
// adjacent words replace lane-dependent branches on half-word offsets.
#[inline(always)]
fn q8<T: Tokens>(p: &Multi, w: &[u32], x: &[Vec4], row: u32, lane: u32) -> T {
    let stride = p.x_stride >> 2;
    let mut sum = T::ZERO;
    if p.cols & 63 != 0 {
        let mut j = lane;
        let row0 = row * (p.cols >> 5);
        while j < p.cols / 4 {
            let b = (row0 + (j >> 3)) * 34;
            let q = unaligned(w, b + 2 + (j & 7) * 4);
            sum = sum + T::terms(i8x4(q), x, j, stride) * half(w, b);
            j += 16;
        }
        return sum;
    }
    let pairs = p.cols >> 6;
    let start = row * pairs * 17;
    let mut pair = 0;
    while pair < pairs {
        let b = start + pair * 17;
        let a = word(w, b + lane);
        let c = word(w, b + lane + 1);
        let d0 = word(w, b);
        let d1 = word(w, b + 8);
        let q = if lane < 8 { (a >> 16) | (c << 16) } else { c };
        let d = f16_to_f32(if lane < 8 { d0 } else { d1 >> 16 });
        sum = sum + T::terms(i8x4(q), x, pair * 16 + lane, stride) * d;
        pair += 1;
    }
    sum
}

// The pair of 32-value groups is summed before accumulation, just as in
// multi_mv. The byte-wise scales and minima are shared between all tokens.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn q5_terms<T: Tokens>(
    x: &[Vec4],
    i: u32,
    stride: u32,
    low: u32,
    h: u32,
    d: f32,
    m: f32,
    s: u32,
    z: u32,
) -> T {
    let qa = (low & 0x0f0f0f0f) | ((h & 0x01010101) << 4);
    let qb = ((low >> 4) & 0x0f0f0f0f) | ((h & 0x02020202) << 3);
    let a = bytes(qa) * (d * (s & 63) as f32) - Vec4::splat(m * (z & 63) as f32);
    let c = bytes(qb) * (d * ((s >> 8) & 63) as f32) - Vec4::splat(m * ((z >> 8) & 63) as f32);
    T::terms(a, x, i, stride) + T::terms(c, x, i + 8, stride)
}

#[inline(always)]
pub(super) fn q5<T: Tokens>(p: &Multi, w: &[u32], x: &[Vec4], row: u32, lane: u32) -> T {
    let stride = p.x_stride >> 2;
    let blocks = p.cols >> 8;
    let start = row * blocks * 44;
    let side = lane >> 3;
    let x0 = side * 16 + (lane & 7);
    let mut sum = T::ZERO;
    let mut block = 0;
    while block < blocks {
        let b = start + block * 44;
        let i = x0 + block * 64;
        let dm = word(w, b);
        let d = f16_to_f32(dm);
        let m = f16_to_f32(dm >> 16);
        let s = word(w, b + 1) >> (side * 16);
        let z = word(w, b + 2) >> (side * 16);
        let sz = word(w, b + 3) >> (side * 16);
        let h = word(w, b + 4 + (lane & 7)) >> (side * 2);
        let q = b + 12 + lane;
        sum = sum + q5_terms::<T>(x, i, stride, word(w, q), h, d, m, s, z);
        let s2 = (sz & 0x0f0f) | ((s >> 2) & 0x3030);
        let z2 = ((sz >> 4) & 0x0f0f) | ((z >> 2) & 0x3030);
        sum = sum + q5_terms::<T>(x, i + 32, stride, word(w, q + 16), h >> 4, d, m, s2, z2);
        block += 1;
    }
    sum
}

#[inline(always)]
fn load<const ODD: bool>(w: &[u32], i: u32) -> u32 {
    if ODD {
        (word(w, i) >> 16) | (word(w, i + 1) << 16)
    } else {
        word(w, i)
    }
}

#[inline(always)]
pub(super) fn q6_terms<T: Tokens, const ODD: bool>(
    w: &[u32],
    x: &[Vec4],
    b: u32,
    i: u32,
    stride: u32,
    lane: u32,
    side: u32,
) -> T {
    let lo = load::<ODD>(w, b + side * 16 + lane);
    let hi = load::<ODD>(w, b + 32 + side * 8 + (lane & 7)) >> ((lane >> 3) * 2);
    let a = (lo & 0x0f0f0f0f) | ((hi & 0x03030303) << 4);
    let c = ((lo >> 4) & 0x0f0f0f0f) | (hi & 0x30303030);
    let scales = b + 48 + side * 2;
    let shift = (lane >> 2) * 8;
    let sa = signed(load::<ODD>(w, scales) >> shift);
    let sc = signed(load::<ODD>(w, scales + 1) >> shift);
    let bias = Vec4::splat(32.);
    T::terms(bytes(a) - bias, x, i, stride) * sa + T::terms(bytes(c) - bias, x, i + 16, stride) * sc
}

// Q6_K alternates word-aligned and half-word-aligned 210-byte blocks.
// Handle a leading or trailing single block only on odd-width matrices.
#[inline(always)]
pub(super) fn q6<T: Tokens>(p: &Multi, w: &[u32], x: &[Vec4], row: u32, lane: u32) -> T {
    q6_at::<T>(p, w, x, row, lane, 0)
}

// Keep the SSBO unsliced. Only the hidden vector may start at an offset
// (in Vec4s). The weight unpacking still uses the original subgroup lane.
#[inline(always)]
pub(super) fn q6_at<T: Tokens>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
    x_base: u32,
) -> T {
    let stride = p.x_stride >> 2;
    let blocks = p.cols >> 8;
    let start = row * blocks;
    let mut b = start * 105 / 2;
    let mut i = x_base + lane;
    let mut left = blocks;
    let mut sum = T::ZERO;
    if start & 1 != 0 {
        let d = f16_to_f32(word(w, b + 52) >> 16);
        sum = sum + q6_terms::<T, true>(w, x, b, i, stride, lane, 0) * d;
        sum = sum + q6_terms::<T, true>(w, x, b, i + 32, stride, lane, 1) * d;
        b += 53;
        i += 64;
        left -= 1;
    }
    while left >= 2 {
        let d0 = f16_to_f32(word(w, b + 52));
        let d1 = f16_to_f32(word(w, b + 104) >> 16);
        sum = sum + q6_terms::<T, false>(w, x, b, i, stride, lane, 0) * d0;
        sum = sum + q6_terms::<T, false>(w, x, b, i + 32, stride, lane, 1) * d0;
        sum = sum + q6_terms::<T, true>(w, x, b + 52, i + 64, stride, lane, 0) * d1;
        sum = sum + q6_terms::<T, true>(w, x, b + 52, i + 96, stride, lane, 1) * d1;
        b += 105;
        i += 128;
        left -= 2;
    }
    if left != 0 {
        let d = f16_to_f32(word(w, b + 52));
        sum = sum + q6_terms::<T, false>(w, x, b, i, stride, lane, 0) * d;
        sum = sum + q6_terms::<T, false>(w, x, b, i + 32, stride, lane, 1) * d;
    }
    sum
}

// Batch<T> only changes the number of simultaneous dot products. Both
// formats still read GGUF blocks directly, including odd Q6_K row starts.
#[inline(always)]
fn batch<T: Tokens, const Q6: bool>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
) -> Batch<T> {
    if Q6 {
        q6(p, w, x, row, lane)
    } else {
        q5(p, w, x, row, lane)
    }
}

#[inline(always)]
fn wide_partial<const Q6: bool>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
) -> (Vec4, Vec4) {
    match p.n {
        5 => {
            let v = batch::<f32, Q6>(p, w, x, row, lane);
            (v.0, Vec4::new(v.1, 0., 0., 0.))
        }
        6 => {
            let v = batch::<Vec2, Q6>(p, w, x, row, lane);
            (v.0, v.1.extend(0.).extend(0.))
        }
        7 => {
            let v = batch::<Vec3, Q6>(p, w, x, row, lane);
            (v.0, v.1.extend(0.))
        }
        _ => {
            let v = batch::<Vec4, Q6>(p, w, x, row, lane);
            (v.0, v.1)
        }
    }
}

#[inline(always)]
fn wide<const Q6: bool>(p: &Multi, w: &[u32], x: &[Vec4], y: &mut [f32], row: u32, lane: u32) {
    if row >= p.count || p.n < 5 || p.n > 8 {
        return;
    }
    // Identical reduction shape to multi_mv8, including partial tails.
    let (a, b) = wide_partial::<Q6>(p, w, x, row, lane);
    let v = (subgroup_f_add(a), subgroup_f_add(b));
    if lane == 0 {
        write_wide(p, y, row, v);
    }
}

#[spirv(compute(threads(128), entry_point_name = "speed_wide_q6"))]
pub fn speed_wide_q6(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    wide::<true>(p, weights, x, y, group.x * 8 + sg, lane);
}

#[spirv(compute(threads(128), entry_point_name = "speed_wide_q5"))]
pub fn speed_wide_q5(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    wide::<false>(p, weights, x, y, group.x * 8 + sg, lane);
}

// One SIMD16 subgroup still owns one output row. Dispatch ceil(count / 16)
// workgroups for the same n=5..8 projection and the same Multi strides.
#[inline(always)]
fn wide_row256(group: u32, sg: u32) -> u32 {
    group * 16 + sg
}

#[spirv(compute(threads(256), entry_point_name = "speed_wide_q5_256"))]
pub fn speed_wide_q5_256(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    wide::<false>(p, weights, x, y, wide_row256(group.x, sg), lane);
}

#[spirv(compute(threads(256), entry_point_name = "speed_wide_q6_256"))]
pub fn speed_wide_q6_256(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    wide::<true>(p, weights, x, y, wide_row256(group.x, sg), lane);
}

// Vary the number of SIMD16 subgroups only. Each subgroup keeps the
// original projection, including its token accumulators and reduction.
macro_rules! dense_group {
    ($entry:ident, $name:literal, $threads:tt, $weight:ty, $rows:literal, $kernel:path) => {
        #[spirv(compute(threads($threads), entry_point_name = $name))]
        pub fn $entry(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(subgroup_id)] sg: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            #[spirv(push_constant)] p: &Multi,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[$weight],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
        ) {
            let row = (group.x * ($threads / 16) + sg) * $rows;
            $kernel(p, weights, x, y, row, lane);
        }
    };
}
pub(super) use dense_group;

dense_group!(
    speed_wide_q5_512,
    "speed_wide_q5_512",
    512,
    u32,
    1,
    wide::<false>
);
dense_group!(
    speed_wide_q5_1024,
    "speed_wide_q5_1024",
    1024,
    u32,
    1,
    wide::<false>
);
dense_group!(
    speed_wide_q6_512,
    "speed_wide_q6_512",
    512,
    u32,
    1,
    wide::<true>
);
dense_group!(
    speed_wide_q6_1024,
    "speed_wide_q6_1024",
    1024,
    u32,
    1,
    wide::<true>
);

#[test]
fn wide256_dispatch_matches_two_wide_groups() {
    for count in [1u32, 15, 16, 17, 2048, 12288, 248320] {
        let mut next = 0;
        for group in 0..count.div_ceil(16) {
            for sg in 0..16 {
                let row = wide_row256(group, sg);
                assert_eq!(row, (group * 2 + sg / 8) * 8 + sg % 8);
                if row < count {
                    assert_eq!(row, next);
                    next += 1;
                }
            }
        }
        assert_eq!(next, count);
    }
}

#[spirv(compute(threads(128), entry_point_name = "speed_multi_q5"))]
pub fn speed_multi_q5(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let row = group.x * 8 + sg;
    if row >= p.count {
        return;
    }
    let v = match p.n {
        2 => subgroup_f_add(q5::<Vec2>(p, weights, x, row, lane))
            .extend(0.)
            .extend(0.),
        3 => subgroup_f_add(q5::<Vec3>(p, weights, x, row, lane)).extend(0.),
        4 => subgroup_f_add(q5::<Vec4>(p, weights, x, row, lane)),
        _ => return,
    };
    if lane == 0 {
        write_row(p, y, row, v);
    }
}

#[spirv(compute(threads(128), entry_point_name = "speed_multi_q6"))]
pub fn speed_multi_q6(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let row = group.x * 8 + sg;
    if row >= p.count {
        return;
    }
    let v = match p.n {
        2 => subgroup_f_add(q6::<Vec2>(p, weights, x, row, lane))
            .extend(0.)
            .extend(0.),
        3 => subgroup_f_add(q6::<Vec3>(p, weights, x, row, lane)).extend(0.),
        4 => subgroup_f_add(q6::<Vec4>(p, weights, x, row, lane)),
        _ => return,
    };
    if lane == 0 {
        write_row(p, y, row, v);
    }
}

#[spirv(compute(threads(128), entry_point_name = "speed_multi_q8"))]
pub fn speed_multi_q8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let row = group.x * 8 + sg;
    if row >= p.count {
        return;
    }
    let v = match p.n {
        2 => subgroup_f_add(q8::<Vec2>(p, weights, x, row, lane))
            .extend(0.)
            .extend(0.),
        3 => subgroup_f_add(q8::<Vec3>(p, weights, x, row, lane)).extend(0.),
        4 => subgroup_f_add(q8::<Vec4>(p, weights, x, row, lane)),
        _ => return,
    };
    if lane == 0 {
        write_row(p, y, row, v);
    }
}

// A complete 16-token tile has four independent vector accumulators.
// Each Batch advances the input by four strides, with one shared decode
// of the weight block and no inner loop over the tokens.
type Tile16 = Batch<Batch<Batch<Vec4>>>;

#[inline(always)]
fn tile16_partial<const FORMAT: u32>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
) -> Tile16 {
    match FORMAT {
        1 => super::soa::q8(p, w, x, row, lane),
        3 => q5(p, w, x, row, lane),
        _ => q6(p, w, x, row, lane),
    }
}

#[inline(always)]
fn write_tile16(p: &Multi, y: &mut [f32], row: u32, v: Tile16) {
    let Batch(a, Batch(b, Batch(c, d))) = v;
    write_row(p, y, row, a);
    write_row(p, y, row + 4 * p.y_stride, b);
    write_row(p, y, row + 8 * p.y_stride, c);
    write_row(p, y, row + 12 * p.y_stride, d);
}

#[inline(always)]
fn tile16<const FORMAT: u32>(p: &Multi, w: &[u32], x: &[Vec4], y: &mut [f32], row: u32, lane: u32) {
    if row >= p.count || p.n != 16 {
        return;
    }
    let Batch(a, Batch(b, Batch(c, d))) = tile16_partial::<FORMAT>(p, w, x, row, lane);
    let a = subgroup_f_add(a);
    let b = subgroup_f_add(b);
    let c = subgroup_f_add(c);
    let d = subgroup_f_add(d);
    if lane == 0 {
        write_tile16(p, y, row, Batch(a, Batch(b, Batch(c, d))));
    }
}

#[spirv(compute(threads(128), entry_point_name = "tile16_q5"))]
pub fn tile16_q5(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    tile16::<3>(p, weights, x, y, group.x * 8 + sg, lane);
}

#[spirv(compute(threads(128), entry_point_name = "tile16_q6"))]
pub fn tile16_q6(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    tile16::<4>(p, weights, x, y, group.x * 8 + sg, lane);
}

#[spirv(compute(threads(128), entry_point_name = "tile16_q8"))]
pub fn tile16_q8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    tile16::<1>(p, weights, x, y, group.x * 8 + sg, lane);
}

#[cfg(test)]
#[test]
fn specialized_verification_matches_multi_mv() {
    check_verification::<false>();
}

#[cfg(test)]
#[test]
fn tile16_matches_gguf_lanes_and_padded_strides() {
    check_verification::<true>();
}

#[cfg(test)]
fn check_verification<const TILE16: bool>() {
    use super::multi::partial;
    use ocak_gguf::GgmlType::*;
    let mut seed = 12667u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for (format, ty) in [(1, Q8_0), (3, Q5K), (4, Q6K)] {
        for cols in [96usize, 256, 512, 768, 2048, 4096, 8192] {
            let (n, block) = ty.block().unwrap();
            if cols % n != 0 {
                continue;
            }
            let bytes = 3 * cols / n * block;
            let mut raw = vec![0; bytes.next_multiple_of(4)];
            for b in raw[..bytes].chunks_exact_mut(block) {
                for byte in &mut *b {
                    *byte = (random() >> 24) as u8;
                }
                let i = if ty == Q6K { 208 } else { 0 };
                let d = ::half::f16::from_f32(random() as i32 as f32 * 1e-11);
                b[i..i + 2].copy_from_slice(&d.to_le_bytes());
                if ty == Q5K {
                    b[2..4].copy_from_slice(&0x2314u16.to_le_bytes());
                }
            }
            let weights = raw
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>();
            let stride = cols + 64;
            let x = (0..stride * if TILE16 { 4 } else { 2 })
                .map(|_| Vec4::from_array(std::array::from_fn(|_| random() as i32 as f32 * 1e-9)))
                .collect::<Vec<_>>();
            let mut p = Multi {
                n: 2,
                count: 3,
                cols: cols as u32,
                format,
                x_stride: stride as u32,
                y_stride: 64,
            };
            if TILE16 {
                p.n = 16;
                let planar;
                let w = if ty == Q8_0 {
                    let mut data = Vec::with_capacity(raw.len());
                    for range in [2..34, 0..2] {
                        for b in raw[..bytes].chunks_exact(block) {
                            data.extend_from_slice(&b[range.clone()]);
                        }
                    }
                    data.resize(raw.len(), 0);
                    planar = data
                        .chunks_exact(4)
                        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                        .collect::<Vec<_>>();
                    &planar
                } else {
                    &weights
                };
                for lane in 0..16 {
                    let mut out = vec![f32::NAN; 16 * p.y_stride as usize];
                    for row in 0..p.count {
                        let v = match ty {
                            Q5K => tile16_partial::<3>(&p, w, &x, row, lane),
                            Q6K => tile16_partial::<4>(&p, w, &x, row, lane),
                            _ => tile16_partial::<1>(&p, w, &x, row, lane),
                        };
                        write_tile16(&p, &mut out, row, v);
                        // Four independent GGUF projections also catch any
                        // error in the advancement of a nested Batch stride.
                        for t in 0..4 {
                            let input = &x[t * stride..(t + 1) * stride];
                            let reference = partial::<Vec4>(&p, &weights, input, row, lane);
                            for (j, expected) in reference.to_array().into_iter().enumerate() {
                                let i = (4 * t + j) * p.y_stride as usize + row as usize;
                                assert_eq!(
                                    out[i].to_bits(),
                                    expected.to_bits(),
                                    "{ty:?}, k={cols}, row={row}, lane={lane}, token={}",
                                    4 * t + j
                                );
                            }
                        }
                    }
                    for v in out.chunks_exact(p.y_stride as usize) {
                        assert!(v[p.count as usize..].iter().all(|x| x.is_nan()));
                    }
                }
                continue;
            }
            for row in 0..p.count {
                for lane in 0..16 {
                    macro_rules! check {
                        ($vec:ty, $n:literal) => {{
                            p.n = $n;
                            let expected = partial::<$vec>(&p, &weights, &x, row, lane);
                            let got = match ty {
                                Q5K => q5::<$vec>(&p, &weights, &x, row, lane),
                                Q6K => q6::<$vec>(&p, &weights, &x, row, lane),
                                _ => q8::<$vec>(&p, &weights, &x, row, lane),
                            };
                            assert_eq!(
                                got.to_array().map(f32::to_bits),
                                expected.to_array().map(f32::to_bits),
                                "{ty:?}, k={cols}, row={row}, lane={lane}, n={}",
                                $n
                            );
                        }};
                    }
                    check!(Vec2, 2);
                    check!(Vec3, 3);
                    check!(Vec4, 4);
                    if matches!(ty, Q5K | Q6K) {
                        let first = partial::<Vec4>(&p, &weights, &x, row, lane).to_array();
                        let tail =
                            partial::<Vec4>(&p, &weights, &x[stride..], row, lane).to_array();
                        for n in 5..=8 {
                            p.n = n;
                            let input = &x[..n as usize * (stride / 4)];
                            let (a, b) = if ty == Q6K {
                                wide_partial::<true>(&p, &weights, input, row, lane)
                            } else {
                                wide_partial::<false>(&p, &weights, input, row, lane)
                            };
                            let mut expected = tail;
                            expected[n as usize - 4..].fill(0.);
                            assert_eq!(a.to_array().map(f32::to_bits), first.map(f32::to_bits));
                            assert_eq!(b.to_array().map(f32::to_bits), expected.map(f32::to_bits));
                        }
                    }
                }
            }
        }
    }
}
