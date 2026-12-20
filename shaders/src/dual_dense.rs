//! Pair two consecutive output rows per SIMD16 subgroup. Both rows
//! address the same activation vectors in each loop iteration. Keep the
//! original accumulation and subgroup reduction order for each output.
use super::{
    bytes, f16_to_f32, input,
    multi::{write_row, Multi, Tokens},
    speed_multi::{dense_group, q5_terms, q6_terms},
    word,
};
use spirv_std::{
    arch::{subgroup_f_add, IndexUnchecked},
    glam::{UVec3, UVec4, Vec2, Vec3, Vec4},
    spirv,
};

#[inline(always)]
fn block5<T: Tokens>(
    mut sum: T,
    w: &[u32],
    x: &[Vec4],
    b: u32,
    i: u32,
    lane: u32,
    stride: u32,
) -> T {
    let side = lane >> 3;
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
    sum + q5_terms::<T>(x, i + 32, stride, word(w, q + 16), h >> 4, d, m, s2, z2)
}

#[inline(always)]
fn block6<T: Tokens, const ODD: bool>(
    mut sum: T,
    w: &[u32],
    x: &[Vec4],
    b: u32,
    i: u32,
    lane: u32,
    stride: u32,
) -> T {
    let dm = word(w, b + 52);
    let d = f16_to_f32(if ODD { dm >> 16 } else { dm });
    sum = sum + q6_terms::<T, ODD>(w, x, b, i, stride, lane, 0) * d;
    sum + q6_terms::<T, ODD>(w, x, b, i + 32, stride, lane, 1) * d
}

// Only even numbers of blocks for Q6_K. A missing second output row
// aliases the first one on read and is never stored.
#[inline(always)]
fn pair<T: Tokens, const Q6: bool>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
) -> (T, T) {
    let blocks = p.cols >> 8;
    let stride = p.x_stride >> 2;
    let mut a = T::ZERO;
    let mut b = T::ZERO;
    let pitch = if Q6 { (blocks >> 1) * 105 } else { blocks * 44 };
    let mut offset = row * pitch;
    let next = if row + 1 < p.count { pitch } else { 0 };
    if Q6 {
        let mut i = lane;
        let mut r = blocks >> 1;
        while r > 0 {
            a = block6::<T, false>(a, w, x, offset, i, lane, stride);
            b = block6::<T, false>(b, w, x, offset + next, i, lane, stride);
            a = block6::<T, true>(a, w, x, offset + 52, i + 64, lane, stride);
            b = block6::<T, true>(b, w, x, offset + next + 52, i + 64, lane, stride);
            offset += 105;
            i += 128;
            r -= 1;
        }
    } else {
        let mut i = (lane >> 3) * 16 + (lane & 7);
        let mut r = blocks;
        while r > 0 {
            a = block5(a, w, x, offset, i, lane, stride);
            b = block5(b, w, x, offset + next, i, lane, stride);
            offset += 44;
            i += 64;
            r -= 1;
        }
    }
    (a, b)
}

#[inline(always)]
fn project<const Q6: bool>(p: &Multi, w: &[u32], x: &[Vec4], y: &mut [f32], row: u32, lane: u32) {
    if row >= p.count || p.cols & (if Q6 { 511 } else { 255 }) != 0 {
        return;
    }
    let (a, b) = match p.n {
        2 => {
            let (a, b) = pair::<Vec2, Q6>(p, w, x, row, lane);
            (
                subgroup_f_add(a).extend(0.).extend(0.),
                subgroup_f_add(b).extend(0.).extend(0.),
            )
        }
        3 => {
            let (a, b) = pair::<Vec3, Q6>(p, w, x, row, lane);
            (subgroup_f_add(a).extend(0.), subgroup_f_add(b).extend(0.))
        }
        4 => {
            let (a, b) = pair::<Vec4, Q6>(p, w, x, row, lane);
            (subgroup_f_add(a), subgroup_f_add(b))
        }
        _ => return,
    };
    if lane == 0 {
        write_row(p, y, row, a);
        if row + 1 < p.count {
            write_row(p, y, row + 1, b);
        }
    }
}

#[spirv(compute(threads(128), entry_point_name = "dual_q5"))]
pub fn dual_q5(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project::<false>(p, weights, x, y, 2 * (group.x * 8 + sg), lane);
}

#[spirv(compute(threads(128), entry_point_name = "dual_q6"))]
pub fn dual_q6(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project::<true>(p, weights, x, y, 2 * (group.x * 8 + sg), lane);
}

// Original 176-byte GGUF Q5_K block. Each header starts on a 16-byte
// boundary even when the number of blocks in a row is odd.
#[repr(C)]
pub struct Block5 {
    header: UVec4,
    hi: [u32; 8],
    qs: [u32; 32],
}

#[derive(Clone, Copy)]
struct Lane5 {
    header: UVec4,
    high: u32,
    low: u32,
    next: u32,
}

#[inline(always)]
fn load5(w: &[Block5], block: u32, lane: u32) -> Lane5 {
    unsafe {
        let b = w.index_unchecked(block as usize);
        Lane5 {
            header: b.header,
            high: *b.hi.index_unchecked((lane & 7) as usize) >> (2 * (lane >> 3)),
            low: *b.qs.index_unchecked(lane as usize),
            next: *b.qs.index_unchecked((lane + 16) as usize),
        }
    }
}

// Return the two weights for q5_terms in their original dot-product order.
#[inline(always)]
fn unpack5<const SECOND: bool>(v: Lane5, lane: u32) -> (Vec4, Vec4) {
    let shift = (lane >> 3) * 16;
    let d = f16_to_f32(v.header.x);
    let m = f16_to_f32(v.header.x >> 16);
    let s = v.header.y >> shift;
    let z = v.header.z >> shift;
    let (s, z, low, h) = if SECOND {
        let sz = v.header.w >> shift;
        (
            (sz & 0x0f0f) | ((s >> 2) & 0x3030),
            ((sz >> 4) & 0x0f0f) | ((z >> 2) & 0x3030),
            v.next,
            v.high >> 4,
        )
    } else {
        (s, z, v.low, v.high)
    };
    let qa = (low & 0x0f0f0f0f) | ((h & 0x01010101) << 4);
    let qb = ((low >> 4) & 0x0f0f0f0f) | ((h & 0x02020202) << 3);
    (
        bytes(qa) * (d * (s & 63) as f32) - Vec4::splat(m * (z & 63) as f32),
        bytes(qb) * (d * ((s >> 8) & 63) as f32) - Vec4::splat(m * ((z >> 8) & 63) as f32),
    )
}

#[inline(always)]
fn terms5<const TWO: bool>(x: &[Vec4], i: u32, a: (Vec4, Vec4), b: (Vec4, Vec4)) -> Vec2 {
    let lo = input(x, i);
    let hi = input(x, i + 8);
    Vec2::new(
        a.0.dot(lo) + a.1.dot(hi),
        if TWO { b.0.dot(lo) + b.1.dot(hi) } else { 0.0 },
    )
}

#[inline(always)]
fn products5<const N: u32, const TWO: bool, const SECOND: bool>(
    x: &[Vec4],
    i: u32,
    stride: u32,
    lane: u32,
    first: Lane5,
    second: Lane5,
) -> (Vec4, Vec4) {
    let a = unpack5::<SECOND>(first, lane);
    let b = if TWO {
        unpack5::<SECOND>(second, lane)
    } else {
        a
    };
    let t0 = terms5::<TWO>(x, i, a, b);
    let t1 = terms5::<TWO>(x, i + stride, a, b);
    let t2 = if N >= 3 {
        terms5::<TWO>(x, i + 2 * stride, a, b)
    } else {
        Vec2::ZERO
    };
    let t3 = if N == 4 {
        terms5::<TWO>(x, i + 3 * stride, a, b)
    } else {
        Vec2::ZERO
    };
    (
        Vec4::new(t0.x, t1.x, t2.x, t3.x),
        Vec4::new(t0.y, t1.y, t2.y, t3.y),
    )
}

#[inline(always)]
fn vector_lanes<const N: u32, const TWO: bool>(
    p: &Multi,
    w: &[Block5],
    x: &[Vec4],
    row: u32,
    lane: u32,
) -> (Vec4, Vec4) {
    let blocks = p.cols >> 8;
    let stride = p.x_stride >> 2;
    let mut i = (lane >> 3) * 16 + (lane & 7);
    let mut a = Vec4::ZERO;
    let mut b = Vec4::ZERO;
    let mut block = row * blocks;
    let end = block + blocks;
    while block < end {
        let first = load5(w, block, lane);
        let second = if TWO {
            load5(w, block + blocks, lane)
        } else {
            first
        };
        // Keep the two additions separate, even across the block boundary.
        let lo = products5::<N, TWO, false>(x, i, stride, lane, first, second);
        a += lo.0;
        b += lo.1;
        let hi = products5::<N, TWO, true>(x, i + 32, stride, lane, first, second);
        a += hi.0;
        b += hi.1;
        block += 1;
        i += 64;
    }
    (a, b)
}

#[inline(always)]
fn reduce5(v: Vec4, n: u32) -> Vec4 {
    match n {
        2 => subgroup_f_add(Vec2::new(v.x, v.y)).extend(0.).extend(0.),
        3 => subgroup_f_add(Vec3::new(v.x, v.y, v.z)).extend(0.),
        _ => subgroup_f_add(v),
    }
}

#[inline(always)]
fn project5<const TWO: bool>(
    p: &Multi,
    w: &[Block5],
    x: &[Vec4],
    y: &mut [f32],
    row: u32,
    lane: u32,
) {
    if row >= p.count || (TWO && row + 1 >= p.count) || p.cols == 0 || p.cols & 255 != 0 {
        return;
    }
    let (a, b) = match p.n {
        2 => vector_lanes::<2, TWO>(p, w, x, row, lane),
        3 => vector_lanes::<3, TWO>(p, w, x, row, lane),
        4 => vector_lanes::<4, TWO>(p, w, x, row, lane),
        _ => return,
    };
    let a = reduce5(a, p.n);
    let b = if TWO { reduce5(b, p.n) } else { Vec4::ZERO };
    if lane == 0 {
        write_row(p, y, row, a);
        if TWO {
            write_row(p, y, row + 1, b);
        }
    }
}

// SIMD16, [rows/16, 1, 1] for vector_q5 and [rows/8, 1, 1] for single_q5.
#[spirv(compute(threads(128), entry_point_name = "vector_q5"))]
pub fn vector_q5(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[Block5],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project5::<true>(p, weights, x, y, 2 * (group.x * 8 + sg), lane);
}

#[spirv(compute(threads(128), entry_point_name = "single_q5"))]
pub fn single_q5(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[Block5],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project5::<false>(p, weights, x, y, group.x * 8 + sg, lane);
}

// One SIMD16 subgroup still owns both rows. Only the number of subgroups
// per workgroup changes relative to vector_q5.
#[inline(always)]
fn first_row5<const SUBGROUPS: u32>(group: u32, sg: u32) -> u32 {
    2 * (group * SUBGROUPS + sg)
}

// [384, 1, 1] for the 12288 x 2048 projection.
#[spirv(compute(threads(256), entry_point_name = "vector256_q5"))]
pub fn vector256_q5(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[Block5],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project5::<true>(p, weights, x, y, first_row5::<16>(group.x, sg), lane);
}

dense_group!(
    vector512_q5,
    "vector512_q5",
    512,
    Block5,
    2,
    project5::<true>
);
dense_group!(
    vector1024_q5,
    "vector1024_q5",
    1024,
    Block5,
    2,
    project5::<true>
);

// There are eight blocks per row. Issue loads for two adjacent blocks of
// both rows before consuming the first one. Keep a single accumulation
// chain per row and reuse each activation vector for its two products.
#[inline(always)]
fn ahead_lanes5<const N: u32>(
    p: &Multi,
    w: &[Block5],
    x: &[Vec4],
    row: u32,
    lane: u32,
) -> (Vec4, Vec4) {
    let stride = p.x_stride >> 2;
    let mut i = (lane >> 3) * 16 + (lane & 7);
    let mut a = Vec4::ZERO;
    let mut b = Vec4::ZERO;
    let mut j = 0;
    while j < 8 {
        let k = row * 8 + j;
        let a0 = load5(w, k, lane);
        let b0 = load5(w, k + 8, lane);
        let a1 = load5(w, k + 1, lane);
        let b1 = load5(w, k + 9, lane);
        let lo0 = products5::<N, true, false>(x, i, stride, lane, a0, b0);
        a += lo0.0;
        b += lo0.1;
        let hi0 = products5::<N, true, true>(x, i + 32, stride, lane, a0, b0);
        a += hi0.0;
        b += hi0.1;
        let lo1 = products5::<N, true, false>(x, i + 64, stride, lane, a1, b1);
        a += lo1.0;
        b += lo1.1;
        let hi1 = products5::<N, true, true>(x, i + 96, stride, lane, a1, b1);
        a += hi1.0;
        b += hi1.1;
        j += 2;
        i += 128;
    }
    (a, b)
}

// [768, 1, 1] for the 12288 x 2048 projection.
#[spirv(compute(threads(128), entry_point_name = "ahead_q5"))]
pub fn ahead_q5(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[Block5],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let row = first_row5::<8>(group.x, sg);
    if row + 1 >= p.count || p.cols != 2048 {
        return;
    }
    let (a, b) = match p.n {
        2 => ahead_lanes5::<2>(p, weights, x, row, lane),
        3 => ahead_lanes5::<3>(p, weights, x, row, lane),
        4 => ahead_lanes5::<4>(p, weights, x, row, lane),
        _ => return,
    };
    let a = reduce5(a, p.n);
    let b = reduce5(b, p.n);
    if lane == 0 {
        write_row(p, y, row, a);
        write_row(p, y, row + 1, b);
    }
}

#[test]
fn q5_pair_dispatch_covers_all_projection_rows() {
    for pair in 0..6144 {
        assert_eq!(first_row5::<16>(pair / 16, pair % 16), pair * 2);
        assert_eq!(first_row5::<8>(pair / 8, pair % 8), pair * 2);
    }
}

#[cfg(test)]
#[test]
fn q5_vector_and_single_match_dual_lanes() {
    assert_eq!(core::mem::size_of::<Block5>(), 176);
    assert_eq!(core::mem::offset_of!(Block5, hi), 16);
    assert_eq!(core::mem::offset_of!(Block5, qs), 48);
    let mut seed = 0x34d7e1u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for cols in [256, 768, 2048] {
        let rows = 32;
        let mut raw: Vec<_> = (0..rows * (cols / 256) * 44).map(|_| rand()).collect();
        let blocks: Vec<_> = raw
            .chunks_exact_mut(44)
            .map(|b| {
                b[0] = (b[0] & 0x03ff03ff) | 0x18001c00;
                Block5 {
                    header: UVec4::from_array(b[..4].try_into().unwrap()),
                    hi: b[4..12].try_into().unwrap(),
                    qs: b[12..].try_into().unwrap(),
                }
            })
            .collect();
        for n in 2..=4 {
            let p = Multi {
                n,
                count: rows,
                cols,
                format: 3,
                x_stride: cols + 64,
                y_stride: rows + 16,
            };
            let x: Vec<_> = (0..((n - 1) * p.x_stride + cols) / 4)
                .map(|_| Vec4::from_array(std::array::from_fn(|_| rand() as i32 as f32 * 1e-9)))
                .collect();
            for lane in 0..16 {
                for row in (0..rows).step_by(2) {
                    let expected = match n {
                        2 => {
                            let (a, b) = pair::<Vec2, false>(&p, &raw, &x, row, lane);
                            (a.extend(0.).extend(0.), b.extend(0.).extend(0.))
                        }
                        3 => {
                            let (a, b) = pair::<Vec3, false>(&p, &raw, &x, row, lane);
                            (a.extend(0.), b.extend(0.))
                        }
                        _ => pair::<Vec4, false>(&p, &raw, &x, row, lane),
                    };
                    let run = |r, two| match (n, two) {
                        (2, true) => vector_lanes::<2, true>(&p, &blocks, &x, r, lane),
                        (3, true) => vector_lanes::<3, true>(&p, &blocks, &x, r, lane),
                        (_, true) => vector_lanes::<4, true>(&p, &blocks, &x, r, lane),
                        (2, false) => vector_lanes::<2, false>(&p, &blocks, &x, r, lane),
                        (3, false) => vector_lanes::<3, false>(&p, &blocks, &x, r, lane),
                        (_, false) => vector_lanes::<4, false>(&p, &blocks, &x, r, lane),
                    };
                    let got = run(row, true);
                    if cols == 2048 {
                        let (a, b) = match n {
                            2 => ahead_lanes5::<2>(&p, &blocks, &x, row, lane),
                            3 => ahead_lanes5::<3>(&p, &blocks, &x, row, lane),
                            _ => ahead_lanes5::<4>(&p, &blocks, &x, row, lane),
                        };
                        for (actual, reference) in [(a, expected.0), (b, expected.1)] {
                            assert_eq!(
                                actual.to_array().map(f32::to_bits),
                                reference.to_array().map(f32::to_bits)
                            );
                        }
                    }
                    for (r, reference, result) in
                        [(row, expected.0, got.0), (row + 1, expected.1, got.1)]
                    {
                        let bits = reference.to_array().map(f32::to_bits);
                        assert_eq!(result.to_array().map(f32::to_bits), bits);
                        assert_eq!(run(r, false).0.to_array().map(f32::to_bits), bits);
                    }
                }
            }
        }
    }
}

#[test]
fn dual_matches_gguf_every_lane_and_odd_tail() {
    use super::speed_multi::{q5, q6};
    for (q, cols) in [(false, 256), (false, 2048), (true, 512), (true, 2048)] {
        let p = Multi {
            n: 4,
            count: 5,
            cols,
            format: if q { 4 } else { 3 },
            x_stride: cols + 64,
            y_stride: 64,
        };
        let mut w =
            vec![0u32; ((p.count * cols / 256) * (if q { 210 } else { 176 })).div_ceil(4) as usize];
        for (i, v) in w.iter_mut().enumerate() {
            *v = (i as u32).wrapping_mul(0x9e3779b9).rotate_left(11);
        }
        for j in 0..p.count * cols / 256 {
            if q {
                let half = j * 105 + 104;
                let shift = (half % 2) * 16;
                let v = &mut w[(half / 2) as usize];
                *v = (*v & !(0xffff << shift)) | ((0x1800 + j) << shift);
            } else {
                w[(j * 44) as usize] = 0x18001c00 + j;
            }
        }
        let x: Vec<_> = (0..p.x_stride)
            .map(|j| Vec4::new(j as f32, j as f32 - 87., -5., 3.) * 0.0001)
            .collect();
        for lane in 0..16 {
            for row in (0..5).step_by(2) {
                let run = |r| {
                    if q {
                        q6::<Vec4>(&p, &w, &x, r, lane)
                    } else {
                        q5::<Vec4>(&p, &w, &x, r, lane)
                    }
                };
                let (a, b) = if q {
                    pair::<Vec4, true>(&p, &w, &x, row, lane)
                } else {
                    pair::<Vec4, false>(&p, &w, &x, row, lane)
                };
                for (v, r) in [(a, row), (b, if row == 4 { row } else { row + 1 })] {
                    assert_eq!(
                        v.to_array().map(f32::to_bits),
                        run(r).to_array().map(f32::to_bits)
                    );
                }
            }
        }
    }
}
