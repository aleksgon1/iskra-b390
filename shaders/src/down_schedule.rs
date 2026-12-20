//! B390 down projections with the codes_pair_down layout. Compare replacing
//! the memory schedule separately from replacing the Q4 unpack operations.
use super::super::q8_dot;
use super::{
    add_pair, codes, f16_to_f32, input, reduce, shuffled_expert, shuffled_shared, word, Block,
};
use crate::bytes;
use spirv_std::{
    arch::IndexUnchecked,
    glam::{UVec2, UVec3, UVec4, Vec2, Vec4},
    spirv,
};

const CARRY: u32 = 0;
const WEAVE: u32 = 1;
const MASK: u32 = 2;
const BIAS: u32 = 3;

// One unit in the final significand position represents exactly 1.0 at
// 2^23. The integer subtraction has an exact result for all 16 codes.
#[inline(always)]
fn digit(q: u32) -> f32 {
    f32::from_bits(0x4b00_0000 | (q & 15)) - 8388608.
}

#[inline(always)]
fn digits(q: u32) -> Vec4 {
    Vec4::new(digit(q), digit(q >> 8), digit(q >> 16), digit(q >> 24))
}

#[inline(always)]
fn dots<const MODE: u32>(q: u32, d: f32, m: f32, s: u32, z: u32, a: Vec4, b: Vec4) -> f32 {
    let low = if MODE == MASK {
        bytes(q & 0x0f0f_0f0f)
    } else {
        digits(q)
    };
    let high = if MODE == MASK {
        bytes(q & 0xf0f0_f0f0)
    } else {
        digits(q >> 4)
    };
    // Leave the high nibble in place on the byte conversion path. d comes
    // from binary16, so a factor of 2^-4 is exact even for the smallest
    // nonzero scale. The largest product uses at most 11+6+4 bits.
    let upper_d = if MODE == MASK { d * 0.0625 } else { d };
    let lo = low * (d * (s & 63) as f32) - Vec4::splat(m * (z & 63) as f32);
    let hi = high * (upper_d * ((s >> 8) & 63) as f32) - Vec4::splat(m * ((z >> 8) & 63) as f32);
    lo.dot(a) + hi.dot(b)
}

#[inline(always)]
fn add_row<const MODE: u32>(h: UVec4, q: UVec2, lane: u32, x: [Vec4; 4], sum: f32) -> f32 {
    let d = f16_to_f32(h.x);
    let m = f16_to_f32(h.x >> 16);
    let shift = (lane >> 3) * 16;
    let s = h.y >> shift;
    let z = h.z >> shift;
    let sz = h.w >> shift;
    let s2 = (sz & 0x0f0f) | ((s >> 2) & 0x3030);
    let z2 = ((sz >> 4) & 0x0f0f) | ((z >> 2) & 0x3030);
    let sum = sum + dots::<MODE>(q.x, d, m, s, z, x[0], x[1]);
    sum + dots::<MODE>(q.y, d, m, s2, z2, x[2], x[3])
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn block<const MODE: u32>(
    hx: UVec4,
    hy: UVec4,
    qx: UVec2,
    qy: UVec2,
    mid: &[Vec4],
    i: u32,
    lane: u32,
    sum: Vec2,
) -> Vec2 {
    if MODE == CARRY || MODE == WEAVE {
        return add_pair(hx, hy, qx, qy, mid, i, lane, sum);
    }
    let x = [
        input(mid, i),
        input(mid, i + 8),
        input(mid, i + 32),
        input(mid, i + 40),
    ];
    Vec2::new(
        add_row::<MODE>(hx, qx, lane, x, sum.x),
        add_row::<MODE>(hy, qy, lane, x, sum.y),
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn schedule<const MODE: u32>(
    down: &[Block],
    routes: &[u32],
    mid: &[Vec4],
    shared_down: &[u32],
    shared_mid: &[Vec4],
    token: u32,
    row: u32,
    lane: u32,
    loaded: u32,
) -> (Vec2, Vec2) {
    let first = token * 1024 + (lane >> 3) * 16 + (lane & 7);
    let mut sum = Vec2::ZERO;
    let mut shared = Vec2::ZERO;
    let mut next_k = 0usize;
    let mut next_x = UVec2::ZERO;
    let mut next_y = UVec2::ZERO;
    if MODE == CARRY {
        let id = shuffled_expert(routes, token, loaded, 0);
        next_k = ((id * 2048 + row) * 2) as usize;
        unsafe {
            next_x = codes(down.index_unchecked(next_k), lane);
            next_y = codes(down.index_unchecked(next_k + 2), lane);
        }
    }
    let mut r = 0;
    while r < 8 {
        let k = if MODE == CARRY {
            next_k
        } else {
            let id = shuffled_expert(routes, token, loaded, r);
            ((id * 2048 + row) * 2) as usize
        };
        let i = first + r * 128;
        unsafe {
            let x0 = down.index_unchecked(k);
            let y0 = down.index_unchecked(k + 2);
            let x1 = down.index_unchecked(k + 1);
            let y1 = down.index_unchecked(k + 3);
            let hx = x0.header;
            let hy = y0.header;
            let a = if MODE == CARRY {
                next_x
            } else {
                codes(x0, lane)
            };
            let b = if MODE == CARRY {
                next_y
            } else {
                codes(y0, lane)
            };
            let c = codes(x1, lane);
            let d = codes(y1, lane);
            sum = block::<MODE>(hx, hy, a, b, mid, i, lane, sum);

            // Carry only the four code words into the next rank. Late
            // headers avoid holding four more vectors across a block.
            if MODE == CARRY && r + 1 < 8 {
                let id = shuffled_expert(routes, token, loaded, r + 1);
                next_k = ((id * 2048 + row) * 2) as usize;
                next_x = codes(down.index_unchecked(next_k), lane);
                next_y = codes(down.index_unchecked(next_k + 2), lane);
            }
            // Exactly eight Q8 pairs per row and eight routed experts.
            // Issue this independent work between the two Q4 blocks.
            if MODE == WEAVE {
                let x = input(shared_mid, token * 128 + r * 16 + lane);
                let off = row * 136 + r * 17;
                shared.x += q8_dot(shared_down, off, lane, x);
                shared.y += q8_dot(shared_down, off + 136, lane, x);
            }
            sum = block::<MODE>(x1.header, y1.header, c, d, mid, i + 64, lane, sum);
        }
        r += 1;
    }
    (sum, shared)
}

// Seven original bindings, [n,32,1], no push constants. Each subgroup
// always owns both adjacent output rows for one token and all eight ranks.
macro_rules! down_kernel {
    ($entry:ident, $name:literal, $mode:ident) => {
        #[allow(clippy::too_many_arguments)]
        #[spirv(compute(threads(512), entry_point_name = $name))]
        pub fn $entry(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(subgroup_id)] sg: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[Block],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] routes: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mid: &[Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] shared_down: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] shared_mid: &[Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] logits: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out: &mut [f32],
        ) {
            let token = group.x;
            let row = group.y * 64 + sg * 2;
            let loaded = word(routes, token * 64 + lane);
            let mut sh = Vec2::ZERO;
            if $mode != WEAVE {
                let v = shuffled_shared::<false>(shared_down, shared_mid, token, row, lane);
                sh = reduce(Vec2::new(v.x, v.y));
            }
            let (routed, shared) = schedule::<$mode>(
                down,
                routes,
                mid,
                shared_down,
                shared_mid,
                token,
                row,
                lane,
                loaded,
            );
            if $mode == WEAVE {
                sh = reduce(shared);
            }
            let sum = reduce(routed);
            if lane == 0 {
                let i = (token * 2048 + row) as usize;
                unsafe {
                    let gate = *logits.index_unchecked((token * 320 + 256) as usize);
                    *out.index_unchecked_mut(i) = sum.x + sh.x * gate;
                    *out.index_unchecked_mut(i + 1) = sum.y + sh.y * gate;
                }
            }
        }
    };
}

down_kernel!(weave_pair_down, "weave_pair_down", WEAVE);

#[cfg(test)]
#[test]
fn nibble_conversions_preserve_extreme_half_scales() {
    let a = Vec4::new(-0.96875, 0.213, -0.16, 0.27);
    let b = Vec4::new(1.2, 0.03, 0.57, -2.13);
    for bits in [0, 1, 0x03ff, 0x0400, 0x2ab5, 0x7bff, 0x8000, 0xfbff] {
        let d = f16_to_f32(bits);
        let m = f16_to_f32(0x1357);
        for code in 0u32..=255 {
            let q = code * 0x0101_0101 ^ 0xa50c_3108;
            for s in [0, 1, 0x1101, 0x3f1f, 0x3f3f] {
                let z = 0x3f3f ^ s;
                let expected = super::dot_pair(q, d, m, s, z, a, b).to_bits();
                assert_eq!(dots::<MASK>(q, d, m, s, z, a, b).to_bits(), expected);
                assert_eq!(dots::<BIAS>(q, d, m, s, z, a, b).to_bits(), expected);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn scheduled_lanes_preserve_both_sums_in_route_order() {
    let mut seed = 0xa46e_51f9u32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let down = (0..8 * 2048 * 2)
        .map(|_| Block {
            header: UVec4::new(
                0x2000_2400 | (random() & 0x03ff_03ff),
                random(),
                random(),
                random(),
            ),
            values: std::array::from_fn(|_| random()),
        })
        .collect::<Vec<_>>();
    let mut shared = (0..2048 * 136).map(|_| random()).collect::<Vec<_>>();
    for pair in shared.chunks_exact_mut(17) {
        pair[0] = (pair[0] & 0xffff_83ff) | 0x1400;
        pair[8] = (pair[8] & 0x83ff_ffff) | 0x1800_0000;
    }
    let mid = (0..4 * 1024)
        .map(|_| Vec4::from_array(std::array::from_fn(|_| random() as i32 as f32 * 1e-9)))
        .collect::<Vec<_>>();
    let mut routes = [u32::MAX; 4 * 64];
    for t in 0..4 {
        for r in 0..8 {
            routes[(t * 64 + 2 * r) as usize] = (t * 7 + r * 3) & 7;
        }
        for row in [0, 62, 64, 1022, 2046] {
            for lane in 0..16 {
                let loaded = word(&routes, t * 64 + lane);
                let expected =
                    super::ahead_routed::<false>(&down, &routes, &mid, t, row, lane, loaded);
                let q8 = shuffled_shared::<false>(&shared, &mid, t, row, lane);
                let check = |(v, sh): (Vec2, Vec2), weave: bool| {
                    assert_eq!(v.x.to_bits(), expected.x.to_bits());
                    assert_eq!(v.y.to_bits(), expected.y.to_bits());
                    if weave {
                        assert_eq!(sh.x.to_bits(), q8.x.to_bits());
                        assert_eq!(sh.y.to_bits(), q8.y.to_bits());
                    }
                };
                check(
                    schedule::<CARRY>(&down, &routes, &mid, &shared, &mid, t, row, lane, loaded),
                    false,
                );
                check(
                    schedule::<WEAVE>(&down, &routes, &mid, &shared, &mid, t, row, lane, loaded),
                    true,
                );
                check(
                    schedule::<MASK>(&down, &routes, &mid, &shared, &mid, t, row, lane, loaded),
                    false,
                );
                check(
                    schedule::<BIAS>(&down, &routes, &mid, &shared, &mid, t, row, lane, loaded),
                    false,
                );
            }
        }
    }
}
