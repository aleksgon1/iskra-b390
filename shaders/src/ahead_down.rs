//! Unroll both 256-column Q4_K blocks of one rank. Compare reading the
//! complete second block early with fetching only its two code words.
#[path = "down_schedule.rs"]
pub mod down_schedule;

use super::{dot_pair, f16_to_f32, input, reduce, shuffled_expert, shuffled_shared, word, Block};
use spirv_std::{
    arch::IndexUnchecked,
    glam::{UVec2, UVec3, UVec4, Vec2, Vec4},
    spirv,
};

#[inline(always)]
fn codes(w: &Block, lane: u32) -> UVec2 {
    unsafe {
        UVec2::new(
            *w.values.index_unchecked(lane as usize),
            *w.values.index_unchecked(lane as usize + 16),
        )
    }
}

// As in fast_down::accumulate, keep the two separately rounded additions.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn add_loaded(h: UVec4, q: UVec2, lane: u32, a: Vec4, b: Vec4, c: Vec4, e: Vec4, sum: f32) -> f32 {
    let d = f16_to_f32(h.x);
    let m = f16_to_f32(h.x >> 16);
    let shift = (lane >> 3) * 16;
    let s = h.y >> shift;
    let z = h.z >> shift;
    let sz = h.w >> shift;
    let s2 = (sz & 0x0f0f) | ((s >> 2) & 0x3030);
    let z2 = ((sz >> 4) & 0x0f0f) | ((z >> 2) & 0x3030);
    let sum = sum + dot_pair(q.x, d, m, s, z, a, b);
    sum + dot_pair(q.y, d, m, s2, z2, c, e)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn add_pair(
    hx: UVec4,
    hy: UVec4,
    qx: UVec2,
    qy: UVec2,
    mid: &[Vec4],
    i: u32,
    lane: u32,
    sum: Vec2,
) -> Vec2 {
    let a = input(mid, i);
    let b = input(mid, i + 8);
    let c = input(mid, i + 32);
    let e = input(mid, i + 40);
    Vec2::new(
        add_loaded(hx, qx, lane, a, b, c, e, sum.x),
        add_loaded(hy, qy, lane, a, b, c, e, sum.y),
    )
}

#[inline(always)]
fn ahead_routed<const HEADERS: bool>(
    down: &[Block],
    routes: &[u32],
    mid: &[Vec4],
    token: u32,
    row: u32,
    lane: u32,
    loaded: u32,
) -> Vec2 {
    let first = token * 1024 + (lane >> 3) * 16 + (lane & 7);
    let mut sum = Vec2::ZERO;
    let mut r = 0;
    while r < 8 {
        let expert = shuffled_expert(routes, token, loaded, r);
        let k = ((expert * 2048 + row) * 2) as usize;
        let i = first + r * 128;
        unsafe {
            let x0 = down.index_unchecked(k);
            let y0 = down.index_unchecked(k + 2);
            let x1 = down.index_unchecked(k + 1);
            let y1 = down.index_unchecked(k + 3);
            let hx = x0.header;
            let hy = y0.header;
            let a = codes(x0, lane);
            let b = codes(y0, lane);
            let c = codes(x1, lane);
            let d = codes(y1, lane);
            let mut h1 = UVec4::ZERO;
            let mut h2 = UVec4::ZERO;
            if HEADERS {
                h1 = x1.header;
                h2 = y1.header;
            }
            sum = add_pair(hx, hy, a, b, mid, i, lane, sum);
            if !HEADERS {
                h1 = x1.header;
                h2 = y1.header;
            }
            sum = add_pair(h1, h2, c, d, mid, i + 64, lane, sum);
        }
        r += 1;
    }
    sum
}

// Same [tokens,32,1], seven bindings and no push as shuffle512_pair_down.
macro_rules! ahead_kernel {
    ($entry:ident, $name:literal, $headers:tt) => {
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
            let shared = shuffled_shared::<false>(shared_down, shared_mid, token, row, lane);
            let sh = reduce(Vec2::new(shared.x, shared.y));
            let sum = reduce(ahead_routed::<$headers>(
                down, routes, mid, token, row, lane, loaded,
            ));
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

ahead_kernel!(ahead_pair_down, "ahead_pair_down", true);
ahead_kernel!(codes_pair_down, "codes_pair_down", false);

#[cfg(test)]
#[test]
fn both_schedules_preserve_every_rank_and_q4_half() {
    let mut seed = 0x3543_2371u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let blocks = (0..8 * 2048 * 2)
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
    let mid = (0..16 * 1024)
        .map(|_| Vec4::from_array(std::array::from_fn(|_| random() as i32 as f32 * 1e-9)))
        .collect::<Vec<_>>();
    let mut routes = vec![u32::MAX; 16 * 64];
    for token in 0..16 {
        for r in 0..8 {
            routes[(token * 64 + 2 * r) as usize] = (token * 3 + r * 5) & 7;
        }
        for row in [0, 62, 64, 1022, 2046] {
            for lane in 0..16 {
                let loaded = word(&routes, token * 64 + lane);
                let v = super::shuffled_routed::<false>(
                    &blocks, &routes, &mid, token, row, lane, loaded,
                );
                for got in [
                    ahead_routed::<false>(&blocks, &routes, &mid, token, row, lane, loaded),
                    ahead_routed::<true>(&blocks, &routes, &mid, token, row, lane, loaded),
                ] {
                    assert_eq!(v.x.to_bits(), got.x.to_bits());
                    assert_eq!(v.y.to_bits(), got.y.to_bits());
                }
            }
        }
    }
}
