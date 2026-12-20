//! Fixed Q6_K width for the vocabulary projection. Each projection reads
//! the original GGUF data directly, including the odd 210-byte blocks.
use super::{
    f16_to_f32,
    multi::{write_row, Multi, Tokens},
    signed,
    speed_multi::dense_group,
    word,
};
use spirv_std::{
    arch::subgroup_f_add,
    glam::{UVec3, Vec2, Vec3, Vec4},
    spirv,
};

// At 2^23 the interval between adjacent f32 is exactly 1. Deposit the
// six unsigned bits directly and subtract the integer origin and Q6 bias
// together. Both operations are exact for every possible coefficient.
#[inline(always)]
fn digit(bits: u32) -> f32 {
    f32::from_bits(0x4b000000 | (bits & 63)) - 8388640.0
}

#[inline(always)]
fn unpack(v: u32) -> Vec4 {
    Vec4::new(digit(v), digit(v >> 8), digit(v >> 16), digit(v >> 24))
}

#[inline(always)]
fn read<const ODD: bool>(w: &[u32], i: u32) -> u32 {
    let a = word(w, i);
    if ODD {
        (a >> 16) | (word(w, i + 1) << 16)
    } else {
        a
    }
}

#[inline(always)]
fn block<T: Tokens, const ODD: bool>(
    w: &[u32],
    x: &[Vec4],
    offset: u32,
    j: u32,
    lane: u32,
    stride: u32,
    mut sum: T,
) -> T {
    let a = read::<ODD>(w, offset + lane);
    let b = read::<ODD>(w, offset + 16 + lane);
    let shift = (lane >> 3) * 2;
    let ha = read::<ODD>(w, offset + 32 + (lane & 7)) >> shift;
    let hb = read::<ODD>(w, offset + 40 + (lane & 7)) >> shift;
    let s = (lane >> 2) * 8;
    let sa = signed(read::<ODD>(w, offset + 48) >> s);
    let sb = signed(read::<ODD>(w, offset + 49) >> s);
    let sc = signed(read::<ODD>(w, offset + 50) >> s);
    let sd = signed(read::<ODD>(w, offset + 51) >> s);
    let d = f16_to_f32(word(w, offset + 52) >> if ODD { 16 } else { 0 });
    let qa = unpack((a & 0x0f0f0f0f) | ((ha & 0x03030303) << 4));
    let qb = unpack(((a >> 4) & 0x0f0f0f0f) | (ha & 0x30303030));
    let qc = unpack((b & 0x0f0f0f0f) | ((hb & 0x03030303) << 4));
    let qd = unpack(((b >> 4) & 0x0f0f0f0f) | (hb & 0x30303030));
    sum = sum + (T::terms(qa, x, j, stride) * sa + T::terms(qb, x, j + 16, stride) * sb) * d;
    sum + (T::terms(qc, x, j + 32, stride) * sc + T::terms(qd, x, j + 48, stride) * sd) * d
}

#[inline(always)]
fn contribution<T: Tokens>(w: &[u32], x: &[Vec4], row: u32, lane: u32, stride: u32) -> T {
    let mut sum = T::ZERO;
    let mut b = row * 420;
    let mut j = lane;
    while j < 512 {
        sum = block::<T, false>(w, x, b, j, lane, stride, sum);
        sum = block::<T, true>(w, x, b + 52, j + 64, lane, stride, sum);
        j += 128;
        b += 105;
    }
    sum
}
#[inline(always)]
fn project(p: &Multi, w: &[u32], x: &[Vec4], y: &mut [f32], row: u32, lane: u32) {
    if row >= p.count || p.cols != 2048 {
        return;
    }
    let stride = p.x_stride >> 2;
    let v = match p.n {
        2 => subgroup_f_add(contribution::<Vec2>(w, x, row, lane, stride))
            .extend(0.)
            .extend(0.),
        3 => subgroup_f_add(contribution::<Vec3>(w, x, row, lane, stride)).extend(0.),
        4 => subgroup_f_add(contribution::<Vec4>(w, x, row, lane, stride)),
        _ => return,
    };
    if lane == 0 {
        write_row(p, y, row, v);
    }
}

#[spirv(compute(threads(128), entry_point_name = "fixed128_q6"))]
pub fn fixed128_q6(
    #[spirv(workgroup_id)] g: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] w: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project(p, w, x, y, g.x * 8 + sg, lane);
}

#[spirv(compute(threads(256), entry_point_name = "fixed256_q6"))]
pub fn fixed256_q6(
    #[spirv(workgroup_id)] g: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] w: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project(p, w, x, y, g.x * 16 + sg, lane);
}

dense_group!(fixed512_q6, "fixed512_q6", 512, u32, 1, project);
dense_group!(fixed1024_q6, "fixed1024_q6", 1024, u32, 1, project);

#[test]
fn every_six_bit_code_and_lane_preserves_fp32() {
    for code in 0..=255u32 {
        assert_eq!(digit(code).to_bits(), ((code & 63) as f32 - 32.0).to_bits());
    }
    let mut seed = 194319u32;
    let mut rng = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut w = [0u32; 420 * 3];
    for t in &mut w {
        *t = rng()
    }
    for b in w.chunks_exact_mut(105) {
        b[52] = (b[52] & 0xffff0000) | 0x238fu32;
        b[104] = (b[104] & 0xffff) | 0x89170000u32;
    }
    let mut x = [Vec4::ZERO; 4 * 528];
    for t in &mut x {
        *t = Vec4::new(
            rng() as i32 as f32,
            rng() as i32 as f32,
            rng() as i32 as f32,
            rng() as i32 as f32,
        ) * 3e-10;
    }
    for n in 2..=4 {
        let p = Multi {
            n,
            count: 3,
            cols: 2048,
            format: 4,
            x_stride: 2112,
            y_stride: 64,
        };
        for row in 0..3 {
            for lane in 0..16 {
                macro_rules! check {
                    ($t:ty) => {{
                        let actual = contribution::<$t>(&w, &x, row, lane, p.x_stride >> 2);
                        let original = super::speed_multi::q6::<$t>(&p, &w, &x, row, lane);
                        assert_eq!(
                            actual.to_array().map(f32::to_bits),
                            original.to_array().map(f32::to_bits)
                        );
                    }};
                }
                match n {
                    2 => check!(Vec2),
                    3 => check!(Vec3),
                    _ => check!(Vec4),
                }
            }
        }
    }
}
