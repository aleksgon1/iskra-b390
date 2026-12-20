//! SIMD16 register tiling for the existing planar Q8 layout. Each subgroup
//! owns 2 or 4 output rows and loads each token's input vector only once per
//! step. Multi strides count f32s, as in soa_q8. One workgroup has 8 subgroups.
use super::{
    f16_to_f32, input,
    multi::{write_row, Multi, Tokens},
    signed, word,
};
use spirv_std::{
    arch::subgroup_f_add,
    glam::{UVec3, Vec2, Vec3, Vec4},
    spirv,
};

#[derive(Clone, Copy)]
struct Inputs(Vec4, Vec4, Vec4, Vec4);

// Use the same reduction type as the original kernel. The width is
// specialized before loading activations, including for a three-token tail.
trait Width: Tokens {
    const N: u32;
    fn products(w: Vec4, x: Inputs) -> Self;
    fn reduced(self) -> Vec4;
}

impl Width for Vec2 {
    const N: u32 = 2;
    #[inline(always)]
    fn products(w: Vec4, x: Inputs) -> Self {
        Self::new(w.dot(x.0), w.dot(x.1))
    }
    #[inline(always)]
    fn reduced(self) -> Vec4 {
        subgroup_f_add(self).extend(0.).extend(0.)
    }
}

impl Width for Vec3 {
    const N: u32 = 3;
    #[inline(always)]
    fn products(w: Vec4, x: Inputs) -> Self {
        Vec2::products(w, x).extend(w.dot(x.2))
    }
    #[inline(always)]
    fn reduced(self) -> Vec4 {
        subgroup_f_add(self).extend(0.)
    }
}

impl Width for Vec4 {
    const N: u32 = 4;
    #[inline(always)]
    fn products(w: Vec4, x: Inputs) -> Self {
        Vec3::products(w, x).extend(w.dot(x.3))
    }
    #[inline(always)]
    fn reduced(self) -> Vec4 {
        subgroup_f_add(self)
    }
}

#[inline(always)]
fn accumulate<T: Width>(sum: T, q: u32, d: u32, x: Inputs) -> T {
    let w = Vec4::new(signed(q), signed(q >> 8), signed(q >> 16), signed(q >> 24));
    sum + T::products(w, x) * f16_to_f32(d)
}

#[inline(always)]
fn partial<T: Width, const FOUR: bool>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
) -> (T, T, T, T) {
    let stride = p.x_stride >> 2;
    let words = p.cols >> 2;
    let base = row * words;
    // A partial last tile aliases its first row for missing reads. The
    // corresponding sums never reach a store. Keep the full scale plane.
    let b = if row + 1 < p.count { words } else { 0 };
    let c = if FOUR && row + 2 < p.count {
        2 * words
    } else {
        0
    };
    let d = if FOUR && row + 3 < p.count {
        3 * words
    } else {
        0
    };
    let mut scale = p.count * words + (base >> 4);
    let shift = (lane & 8) << 1;
    let mut sa = T::ZERO;
    let mut sb = T::ZERO;
    let mut sc = T::ZERO;
    let mut sd = T::ZERO;
    let mut i = lane;
    while i < words {
        let j = base + i;
        let qa = word(w, j);
        let qb = word(w, j + b);
        let qc = if FOUR { word(w, j + c) } else { 0 };
        let qd = if FOUR { word(w, j + d) } else { 0 };
        let da = word(w, scale);
        let db = word(w, scale + (b >> 4));
        let dc = if FOUR { word(w, scale + (c >> 4)) } else { 0 };
        let dd = if FOUR { word(w, scale + (d >> 4)) } else { 0 };
        let values = Inputs(
            input(x, i),
            input(x, i + stride),
            if T::N >= 3 {
                input(x, i + 2 * stride)
            } else {
                Vec4::ZERO
            },
            if T::N == 4 {
                input(x, i + 3 * stride)
            } else {
                Vec4::ZERO
            },
        );
        // Independent accumulators across output rows only. K advances
        // in the original order for each row, with scale after the dot.
        sa = accumulate(sa, qa, da >> shift, values);
        sb = accumulate(sb, qb, db >> shift, values);
        if FOUR {
            sc = accumulate(sc, qc, dc >> shift, values);
            sd = accumulate(sd, qd, dd >> shift, values);
        }
        i += 16;
        scale += 1;
    }
    (sa, sb, sc, sd)
}

#[inline(always)]
fn output<T: Width>(p: &Multi, y: &mut [f32], row: u32, lane: u32, sum: T) {
    let v = sum.reduced();
    if lane == 0 && row < p.count {
        write_row(p, y, row, v);
    }
}

#[inline(always)]
fn tile<T: Width, const FOUR: bool>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    y: &mut [f32],
    row: u32,
    lane: u32,
) {
    let (a, b, c, d) = partial::<T, FOUR>(p, w, x, row, lane);
    output(p, y, row, lane, a);
    output(p, y, row + 1, lane, b);
    if FOUR {
        output(p, y, row + 2, lane, c);
        output(p, y, row + 3, lane, d);
    }
}

#[inline(always)]
fn project<const FOUR: bool>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    y: &mut [f32],
    subgroup: u32,
    lane: u32,
) {
    let row = subgroup * if FOUR { 4 } else { 2 };
    if row >= p.count || p.cols == 0 || p.cols & 255 != 0 {
        return;
    }
    match p.n {
        2 => tile::<Vec2, FOUR>(p, w, x, y, row, lane),
        3 => tile::<Vec3, FOUR>(p, w, x, y, row, lane),
        4 => tile::<Vec4, FOUR>(p, w, x, y, row, lane),
        _ => {}
    }
}

// Dispatch [ceil(count / 16), 1, 1] for rows2_q8.
#[spirv(compute(threads(128), entry_point_name = "rows2_q8"))]
pub fn rows2_q8(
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

// Dispatch [ceil(count / 32), 1, 1] for rows4_q8.
#[spirv(compute(threads(128), entry_point_name = "rows4_q8"))]
pub fn rows4_q8(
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
mod tests {
    use super::*;
    use crate::soa::q8;

    fn check<T: Width, const N: usize>(
        p: &Multi,
        w: &[u32],
        x: &[Vec4],
        bits: impl Fn(T) -> [u32; N],
    ) {
        for step in [2, 4] {
            for row in (0..p.count).step_by(step) {
                for lane in 0..16 {
                    let (a, b, c, d) = if step == 4 {
                        partial::<T, true>(p, w, x, row, lane)
                    } else {
                        partial::<T, false>(p, w, x, row, lane)
                    };
                    for (offset, v) in [a, b, c, d].into_iter().take(step).enumerate() {
                        let r = row + offset as u32;
                        let target = if r < p.count { r } else { row };
                        let expected = q8::<T>(p, w, x, target, lane);
                        assert_eq!(bits(v), bits(expected), "rows{step}, row={r}, lane={lane}");
                    }
                }
            }
        }
    }

    #[test]
    fn both_row_tiles_match_all_planar_lanes_and_tail_aliases_bitwise() {
        let mut seed = 0xace5_1289u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for (count, cols, pad) in [
            (1, 256, 0),
            (2, 768, 64),
            (3, 256, 0),
            (16, 2048, 0),
            (33, 4096, 64),
            (35, 8192, 0),
        ] {
            let mut w: Vec<_> = (0..count * cols / 4).map(|_| next()).collect();
            for _ in 0..count * cols / 64 {
                let mut scale =
                    || u32::from(::half::f16::from_f32(next() as i32 as f32 * 1e-10).to_bits());
                w.push(scale() | (scale() << 16));
            }
            let stride = (cols + pad) / 4;
            let x: Vec<_> = (0..3 * stride + cols / 4)
                .map(|_| Vec4::from_array(std::array::from_fn(|_| next() as i32 as f32 * 1e-9)))
                .collect();
            for n in 2..=4 {
                let p = Multi {
                    n,
                    count,
                    cols,
                    format: 8,
                    x_stride: stride * 4,
                    y_stride: 64,
                };
                // Neither unused token rows nor final padding may be read.
                let x = &x[..((n - 1) * stride + cols / 4) as usize];
                match n {
                    2 => check(&p, &w, x, |v: Vec2| v.to_array().map(f32::to_bits)),
                    3 => check(&p, &w, x, |v: Vec3| v.to_array().map(f32::to_bits)),
                    _ => check(&p, &w, x, |v: Vec4| v.to_array().map(f32::to_bits)),
                }
            }
        }
    }
}
