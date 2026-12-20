//! One Xe subgroup computes one output row. The host verifies tensor dimensions,
//! row ranges and block sizes. Every storage access is to a validated block.
#![cfg_attr(target_arch = "spirv", no_std)]
#![cfg_attr(target_arch = "spirv", feature(f16, asm_experimental_arch))]
pub mod adjacent;
pub mod argmax;
pub mod block;
pub mod down_group;
pub mod down_tile;
pub mod draft;
pub mod dual_dense;
pub mod fast_down;
pub mod fast_gate;
pub mod fixed_q6;
pub mod gdn;
pub mod gqa;
pub mod moe;
pub mod multi;
pub mod ple;
pub mod prefetch_q8;
pub mod rows_q8;
pub mod screen;
pub mod screen_pick;
pub mod shared;
pub mod soa;
pub mod speed;
pub mod speed_multi;
pub mod stream;
pub mod twin_down;
pub mod xmx;

#[cfg(not(test))]
use spirv_std::float::f16_to_f32;
use spirv_std::{
    arch::{subgroup_f_add, IndexUnchecked},
    glam::{UVec3, Vec4},
    spirv,
};

#[cfg(test)]
fn f16_to_f32(bits: u32) -> f32 {
    ::half::f16::from_bits(bits as u16).to_f32()
}

#[repr(C)]
pub struct Params {
    first: u32,
    count: u32,
    cols: u32,
    format: u32,
}

#[inline(always)]
fn word(w: &[u32], i: u32) -> u32 {
    unsafe { *w.index_unchecked(i as usize) }
}

#[inline(always)]
fn input(x: &[Vec4], i: u32) -> Vec4 {
    unsafe { *x.index_unchecked(i as usize) }
}

// Both Q6_K and Q8_0 have 2-byte block alignment. Read the two halfwords
// without relying on 8/16 bit storage or reading beyond the padded buffer.
#[inline(always)]
fn unaligned(w: &[u32], offset: u32) -> u32 {
    let p = offset >> 2;
    if offset & 2 == 0 {
        word(w, p)
    } else {
        (word(w, p) >> 16) | (word(w, p + 1) << 16)
    }
}

#[inline(always)]
fn half(w: &[u32], offset: u32) -> f32 {
    f16_to_f32(word(w, offset >> 2) >> ((offset & 2) * 8))
}

#[inline(always)]
fn signed(b: u32) -> f32 {
    (((b << 24) as i32) >> 24) as f32
}

// Four little-endian registers contain the sixteen signed IQ4_NL centroids.
#[inline(always)]
fn centroid(code: u32) -> f32 {
    let lo = if code & 4 == 0 {
        0xbfad9881u32
    } else {
        0xf6eaddcf
    };
    let hi = if code & 4 == 0 {
        0x26190d01u32
    } else {
        0x71594535
    };
    let table = if code & 8 == 0 { lo } else { hi };
    signed(table >> ((code & 3) * 8))
}

#[inline(always)]
fn iq4(q: u32) -> Vec4 {
    Vec4::new(
        centroid(q),
        centroid(q >> 8),
        centroid(q >> 16),
        centroid(q >> 24),
    )
}

#[inline(always)]
fn bytes(q: u32) -> Vec4 {
    Vec4::new(
        (q & 255) as f32,
        ((q >> 8) & 255) as f32,
        ((q >> 16) & 255) as f32,
        (q >> 24) as f32,
    )
}

#[inline(always)]
fn iq4_xs(w: &[u32], x: &[Vec4], row: u32, cols: u32, lane: u32, width: u32) -> f32 {
    let start = row * (cols >> 8);
    let mut sum = 0.0;
    let mut j = lane;
    while j < cols / 8 {
        let b = (start + (j >> 5)) * 34;
        let sub = (j >> 2) & 7;
        let d = word(w, b);
        let scale = ((word(w, b + 1) >> (4 * sub)) & 15) | (((d >> (16 + 2 * sub)) & 3) << 4);
        let q = word(w, b + 2 + (j & 31));
        let i = (j >> 2) * 8 + (j & 3);
        let dot = iq4(q).dot(input(x, i)) + iq4(q >> 4).dot(input(x, i + 4));
        sum += dot * (f16_to_f32(d) * ((scale as i32 - 32) as f32));
        j += width;
    }
    sum
}

#[inline(always)]
fn q8(w: &[u32], x: &[Vec4], row: u32, cols: u32, lane: u32, width: u32) -> f32 {
    let start = row * (cols >> 5);
    let mut sum = 0.0;
    let mut j = lane;
    while j < cols / 4 {
        let b = (start + (j >> 3)) * 34;
        let q = unaligned(w, b + 2 + (j & 7) * 4);
        let vals = Vec4::new(signed(q), signed(q >> 8), signed(q >> 16), signed(q >> 24));
        sum += vals.dot(input(x, j)) * half(w, b);
        j += width;
    }
    sum
}

#[inline(always)]
fn k_values(w: &[u32], b: u32, sub: u32, q: u32, d: f32, min: f32) -> Vec4 {
    let shift = (sub & 3) * 8;
    let a = word(w, b + 1) >> shift;
    let c = word(w, b + 2) >> shift;
    let h = word(w, b + 3) >> shift;
    let s = if sub < 4 {
        a & 63
    } else {
        (h & 15) | ((a >> 2) & 48)
    };
    let m = if sub < 4 {
        c & 63
    } else {
        ((h >> 4) & 15) | ((c >> 2) & 48)
    };
    bytes(q) * (d * s as f32) - Vec4::splat(min * m as f32)
}

#[inline(always)]
fn k45(w: &[u32], x: &[Vec4], row: u32, cols: u32, lane: u32, width: u32, five: bool) -> f32 {
    let start = row * (cols >> 8);
    let mut j = lane;
    let mut sum = 0.0;
    while j < cols / 8 {
        let b = (start + (j >> 5)) * if five { 44 } else { 36 };
        let sub = (j >> 3) & 3;
        let i = (j >> 3) * 16 + (j & 7);
        let dm = word(w, b);
        let d = f16_to_f32(dm);
        let m = f16_to_f32(dm >> 16);
        let low = word(w, b + (if five { 12 } else { 4 }) + (j & 31));
        let high = if five {
            word(w, b + 4 + (j & 7)) >> (2 * sub)
        } else {
            0
        };
        let qa = (low & 0x0f0f0f0f) | ((high & 0x01010101) << 4);
        let qb = ((low >> 4) & 0x0f0f0f0f) | ((high & 0x02020202) << 3);
        sum += k_values(w, b, sub * 2, qa, d, m).dot(input(x, i))
            + k_values(w, b, sub * 2 + 1, qb, d, m).dot(input(x, i + 8));
        j += width;
    }
    sum
}

#[inline(always)]
fn k6(w: &[u32], x: &[Vec4], row: u32, cols: u32, lane: u32, width: u32) -> f32 {
    let start = row * (cols >> 8);
    let mut j = lane;
    let mut sum = 0.0;
    while j < cols / 8 {
        let b = (start + (j >> 5)) * 210;
        let side = (j >> 4) & 1;
        let part = (j >> 3) & 1;
        let i = (j >> 4) * 32 + (j & 15);
        let ql = unaligned(w, b + side * 64 + (j & 15) * 4);
        let qh = unaligned(w, b + 128 + side * 32 + (j & 7) * 4) >> (part * 2);
        let a = (ql & 0x0f0f0f0f) | ((qh & 0x03030303) << 4);
        let c = ((ql >> 4) & 0x0f0f0f0f) | (qh & 0x30303030);
        let scales = b + 192 + side * 8;
        let shift = ((j >> 2) & 3) * 8;
        let sa = signed(unaligned(w, scales) >> shift);
        let sc = signed(unaligned(w, scales + 4) >> shift);
        let bias = Vec4::splat(32.0);
        sum += half(w, b + 208)
            * (sa * (bytes(a) - bias).dot(input(x, i))
                + sc * (bytes(c) - bias).dot(input(x, i + 16)));
        j += width;
    }
    sum
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "plain_mv"))]
pub fn plain_mv(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(push_constant)] p: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let row = group.x * (128 / width) + subgroup;
    if row < p.count {
        let mut j = lane;
        let mut sum = 0.;
        while j < p.cols / 4 {
            let a = (row * p.cols / 4 + j) * 2;
            let b = word(weights, a);
            let c = word(weights, a + 1);
            let v = if p.format == 5 {
                Vec4::new(
                    f32::from_bits(b << 16),
                    f32::from_bits(b & 0xffff0000),
                    f32::from_bits(c << 16),
                    f32::from_bits(c & 0xffff0000),
                )
            } else if p.format == 6 {
                Vec4::new(
                    f16_to_f32(b),
                    f16_to_f32(b >> 16),
                    f16_to_f32(c),
                    f16_to_f32(c >> 16),
                )
            } else {
                Vec4::new(
                    f32::from_bits(word(weights, a * 2)),
                    f32::from_bits(word(weights, a * 2 + 1)),
                    f32::from_bits(word(weights, a * 2 + 2)),
                    f32::from_bits(word(weights, a * 2 + 3)),
                )
            };
            sum += v.dot(input(x, j));
            j += width;
        }
        let reduced = subgroup_f_add(sum);
        if lane == 0 {
            unsafe {
                *y.index_unchecked_mut(row as usize) = reduced;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128)))]
pub fn main(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(push_constant)] p: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let dst = group.x * (128 / width) + subgroup;
    if dst < p.count {
        let row = p.first + dst;
        let value = match p.format {
            0 => iq4_xs(weights, x, row, p.cols, lane, width),
            1 => q8(weights, x, row, p.cols, lane, width),
            8 => soa::q8::<f32>(
                &multi::Multi {
                    n: 1,
                    count: p.count,
                    cols: p.cols,
                    format: 8,
                    x_stride: p.cols,
                    y_stride: p.count,
                },
                weights,
                x,
                row,
                lane,
            ),
            2 => k45(weights, x, row, p.cols, lane, width, false),
            3 => k45(weights, x, row, p.cols, lane, width, true),
            _ => k6(weights, x, row, p.cols, lane, width),
        };
        let sum = subgroup_f_add(value);
        if lane == 0 {
            unsafe { *y.index_unchecked_mut(dst as usize) = sum };
        }
    }
}

/// Check every column against the scalar GGUF decoder using basis vectors.
/// This exercises the Rust shader math even on machines without a B390.
#[cfg(test)]
#[test]
fn column_parity() {
    use ocak_gguf::{quant::dequantize_row, GgmlType::*};
    let mut seed = 42u32;
    for ty in [IQ4XS, Q8_0, Q4K, Q5K, Q6K] {
        let (cols, block) = ty.block().unwrap();
        let mut raw = vec![0u8; block * 2];
        for byte in &mut raw {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *byte = (seed >> 24) as u8;
        }
        for b in raw.chunks_exact_mut(block) {
            let d = if ty == Q6K { 208 } else { 0 };
            b[d..d + 2].copy_from_slice(&0x2c00u16.to_le_bytes());
            if matches!(ty, Q4K | Q5K) {
                b[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
            }
        }
        let w = raw
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>();
        for row in 0..2 {
            let mut exact = vec![0.0; cols];
            dequantize_row(ty, &raw[row * block..][..block], &mut exact, cols);
            for (col, &expected) in exact.iter().enumerate() {
                let mut x = vec![Vec4::ZERO; cols / 4];
                x[col / 4][col % 4] = 1.0;
                for width in [16, 32] {
                    let value = (0..width)
                        .map(|lane| {
                            let r = row as u32;
                            let n = cols as u32;
                            match ty {
                                IQ4XS => iq4_xs(&w, &x, r, n, lane, width),
                                Q8_0 => q8(&w, &x, r, n, lane, width),
                                Q4K | Q5K => k45(&w, &x, r, n, lane, width, ty == Q5K),
                                Q6K => k6(&w, &x, r, n, lane, width),
                                _ => unreachable!(),
                            }
                        })
                        .sum::<f32>();
                    assert_eq!(
                        value, expected,
                        "{ty:?}, row {row}, column {col}, SIMD{width}"
                    );
                }
            }
        }
    }
}
