//! SIMD16 projection probe for lossless, plane-separated GGUF blocks.
//! Concatenate these byte ranges, scanning all blocks in row order for
//! each plane, without gaps. Only the very end needs u32 padding.
//! Q8_0: [2, 34), [0, 2). Q6_K: [0, 192), [192, 208), [208, 210).
//! Push [n, total_rows, cols, format, x_stride, y_stride] even for n=1.
//! The whole matrix is bound. One workgroup projects eight rows.
use super::{
    bytes, f16_to_f32, input,
    multi::{write_row, write_wide, Multi, Tokens},
    signed, word,
};
use core::ops::{Add, Mul};
use spirv_std::{
    arch::{subgroup_f_add, IndexUnchecked},
    glam::{UVec3, Vec2, Vec3, Vec4},
    spirv,
};

impl Tokens for f32 {
    const ZERO: Self = 0.;
    #[inline(always)]
    fn terms(w: Vec4, x: &[Vec4], i: u32, _: u32) -> Self {
        w.dot(input(x, i))
    }
}

// Keep the final 1..4 lanes separate, so the generated shader has no
// speculative reads from inactive tokens and no branches in the dot loop.
#[derive(Clone, Copy)]
pub(super) struct Batch<T>(pub(super) Vec4, pub(super) T);

impl<T: Tokens> Add for Batch<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0, self.1 + other.1)
    }
}

impl<T: Tokens> Mul<f32> for Batch<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, d: f32) -> Self {
        Self(self.0 * d, self.1 * d)
    }
}

impl<T: Tokens> Tokens for Batch<T> {
    const ZERO: Self = Self(Vec4::ZERO, T::ZERO);
    #[inline(always)]
    fn terms(w: Vec4, x: &[Vec4], i: u32, stride: u32) -> Self {
        Self(
            Vec4::terms(w, x, i, stride),
            T::terms(w, x, i + 4 * stride, stride),
        )
    }
}

#[inline(always)]
pub(super) fn q8<T: Tokens>(p: &Multi, w: &[u32], x: &[Vec4], row: u32, lane: u32) -> T {
    let stride = p.x_stride >> 2;
    let words = p.cols >> 2;
    let scales = p.count * words;
    let mut q = row * words + lane;
    // Each iteration moves by 16 words, so the halfword selector is
    // invariant even for an odd number of 32-element blocks per row.
    let shift = (q & 8) << 1;
    let mut sum = T::ZERO;
    let mut i = lane;
    while i < words {
        let a = word(w, q);
        let v = Vec4::new(signed(a), signed(a >> 8), signed(a >> 16), signed(a >> 24));
        let d = f16_to_f32(word(w, scales + (q >> 4)) >> shift);
        sum = sum + T::terms(v, x, i, stride) * d;
        i += 16;
        q += 16;
    }
    sum
}

#[inline(always)]
fn q6<T: Tokens>(p: &Multi, w: &[u32], x: &[Vec4], row: u32, lane: u32) -> T {
    let stride = p.x_stride >> 2;
    let blocks = p.cols >> 8;
    let total = p.count * blocks;
    let shift = (lane >> 2) * 8;
    let part = (lane >> 3) * 2;
    let mut sum = T::ZERO;
    let mut k = 0;
    while k < blocks {
        let block = row * blocks + k;
        let base = block * 48;
        let scales = total * 48 + block * 4;
        let d = f16_to_f32(word(w, total * 52 + (block >> 1)) >> ((block & 1) * 16));
        let mut side = 0;
        while side < 2 {
            let ql = word(w, base + side * 16 + lane);
            let qh = word(w, base + 32 + side * 8 + (lane & 7)) >> part;
            let a = (ql & 0x0f0f0f0f) | ((qh & 0x03030303) << 4);
            let c = ((ql >> 4) & 0x0f0f0f0f) | (qh & 0x30303030);
            let sa = signed(word(w, scales + side * 2) >> shift);
            let sc = signed(word(w, scales + side * 2 + 1) >> shift);
            let i = k * 64 + side * 32 + lane;
            let bias = Vec4::splat(32.);
            let lo = T::terms(bytes(a) - bias, x, i, stride) * sa;
            let hi = T::terms(bytes(c) - bias, x, i + 16, stride) * sc;
            // Keep the two terms and the block multiplier in exactly
            // the same order as multi::partial, including for n=1.
            sum = sum + (lo + hi) * d;
            side += 1;
        }
        k += 1;
    }
    sum
}

#[inline(always)]
fn partial<T: Tokens, const Q6: bool>(p: &Multi, w: &[u32], x: &[Vec4], row: u32, lane: u32) -> T {
    if Q6 {
        q6(p, w, x, row, lane)
    } else {
        q8(p, w, x, row, lane)
    }
}

#[inline(always)]
fn project<const Q6: bool>(p: &Multi, w: &[u32], x: &[Vec4], y: &mut [f32], row: u32, lane: u32) {
    if row >= p.count {
        return;
    }
    let (a, b) = match p.n {
        1 => {
            let v = subgroup_f_add(partial::<f32, Q6>(p, w, x, row, lane));
            if lane == 0 {
                unsafe {
                    *y.index_unchecked_mut(row as usize) = v;
                }
            }
            return;
        }
        2 => (
            subgroup_f_add(partial::<Vec2, Q6>(p, w, x, row, lane))
                .extend(0.)
                .extend(0.),
            Vec4::ZERO,
        ),
        3 => (
            subgroup_f_add(partial::<Vec3, Q6>(p, w, x, row, lane)).extend(0.),
            Vec4::ZERO,
        ),
        4 => (
            subgroup_f_add(partial::<Vec4, Q6>(p, w, x, row, lane)),
            Vec4::ZERO,
        ),
        5 => {
            let v = partial::<Batch<f32>, Q6>(p, w, x, row, lane);
            (
                subgroup_f_add(v.0),
                Vec4::new(subgroup_f_add(v.1), 0., 0., 0.),
            )
        }
        6 => {
            let v = partial::<Batch<Vec2>, Q6>(p, w, x, row, lane);
            (
                subgroup_f_add(v.0),
                subgroup_f_add(v.1).extend(0.).extend(0.),
            )
        }
        7 => {
            let v = partial::<Batch<Vec3>, Q6>(p, w, x, row, lane);
            (subgroup_f_add(v.0), subgroup_f_add(v.1).extend(0.))
        }
        8 => {
            let v = partial::<Batch<Vec4>, Q6>(p, w, x, row, lane);
            (subgroup_f_add(v.0), subgroup_f_add(v.1))
        }
        _ => return,
    };
    if lane == 0 {
        if p.n > 4 {
            write_wide(p, y, row, (a, b));
        } else {
            write_row(p, y, row, a);
        }
    }
}

#[spirv(compute(threads(128), entry_point_name = "soa_q8"))]
pub fn soa_q8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project::<false>(p, weights, x, y, group.x * 8 + sg, lane);
}

#[spirv(compute(threads(128), entry_point_name = "soa_q6"))]
pub fn soa_q6(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project::<true>(p, weights, x, y, group.x * 8 + sg, lane);
}

#[cfg(test)]
#[test]
fn soa_matches_original_gguf_lanes_bitwise() {
    fn check<const Q6: bool>(cols: usize) {
        let (width, size, scale, planes): (_, _, _, &[_]) = if Q6 {
            (256, 210, 208, &[0..192, 192..208, 208..210])
        } else {
            (32, 34, 0, &[2..34, 0..2])
        };
        // Odd row and block counts exercise the final packed halfword.
        let rows = 3;
        let mut seed = 1103u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        let mut raw = vec![0; rows * (cols / width) * size];
        for b in raw.chunks_exact_mut(size) {
            for byte in b.iter_mut() {
                *byte = (random() >> 24) as u8;
            }
            let d = ::half::f16::from_f32(random() as i32 as f32 * 1e-11);
            b[scale..scale + 2].copy_from_slice(&d.to_le_bytes());
        }
        let mut packed = Vec::with_capacity(raw.len());
        for range in planes {
            for b in raw.chunks_exact(size) {
                packed.extend_from_slice(&b[range.clone()]);
            }
        }
        assert_eq!(packed.len(), raw.len());
        let words = |mut data: Vec<u8>| {
            data.resize(data.len().next_multiple_of(4), 0);
            data.chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let (gguf, soa) = (words(raw), words(packed));
        let stride = (cols + 64) / 4;
        let x = (0..stride * 8)
            .map(|_| Vec4::from_array(std::array::from_fn(|_| random() as i32 as f32 * 1e-9)))
            .collect::<Vec<_>>();
        let p = Multi {
            n: 8,
            count: rows as u32,
            cols: cols as u32,
            format: if Q6 { 4 } else { 1 },
            x_stride: stride as u32 * 4,
            y_stride: 64,
        };
        for row in 0..p.count {
            for lane in 0..16 {
                let reference: [u32; 8] = std::array::from_fn(|token| {
                    let start = token * stride;
                    let v = &x[start..start + cols / 4];
                    let f = if Q6 { super::k6 } else { super::q8 };
                    f(&gguf, v, row, p.cols, lane, 16).to_bits()
                });
                let one = partial::<f32, Q6>(&p, &soa, &x, row, lane);
                assert_eq!(one.to_bits(), reference[0]);
                macro_rules! verify {
                    ($ty:ty) => {{
                        let v = partial::<$ty, Q6>(&p, &soa, &x, row, lane);
                        let bits = v.to_array().map(f32::to_bits);
                        assert_eq!(bits, reference[..bits.len()]);
                        let v = partial::<Batch<$ty>, Q6>(&p, &soa, &x, row, lane);
                        assert_eq!(v.0.to_array().map(f32::to_bits), reference[..4]);
                        assert_eq!(
                            v.1.to_array().map(f32::to_bits),
                            reference[4..4 + bits.len()]
                        );
                    }};
                }
                verify!(Vec2);
                verify!(Vec3);
                verify!(Vec4);
                let five = partial::<Batch<f32>, Q6>(&p, &soa, &x, row, lane);
                assert_eq!(five.0.to_array().map(f32::to_bits), reference[..4]);
                assert_eq!(five.1.to_bits(), reference[4]);
            }
        }
    }
    for cols in [32, 96, 256, 512, 768, 2048, 4096, 8192] {
        check::<false>(cols);
        if cols % 256 == 0 {
            check::<true>(cols);
        }
    }
}
