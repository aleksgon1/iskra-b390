//! Fused expert down projection. Each SIMD16 subgroup handles a pair of
//! neighboring rows so both use the same route and activation loads.
#[path = "ahead_down.rs"]
pub mod ahead_down;

use super::{bytes, f16_to_f32, input, signed, word};
use spirv_std::{
    arch::{subgroup_f_add, workgroup_memory_barrier_with_group_sync as sync, IndexUnchecked},
    glam::{UVec3, UVec4, Vec2, Vec4},
    spirv,
};

// The ordinary GGUF Q4_K bytes, with a 16-byte aligned header. All 144
// bytes per block and both consecutive blocks per row are kept in place.
#[repr(C)]
pub struct Block {
    header: UVec4,
    values: [u32; 32],
}

#[inline(always)]
fn dot_pair(q: u32, d: f32, m: f32, scales: u32, mins: u32, a: Vec4, b: Vec4) -> f32 {
    let lo =
        bytes(q & 0x0f0f0f0f) * (d * (scales & 63) as f32) - Vec4::splat(m * (mins & 63) as f32);
    let hi = bytes((q >> 4) & 0x0f0f0f0f) * (d * ((scales >> 8) & 63) as f32)
        - Vec4::splat(m * ((mins >> 8) & 63) as f32);
    lo.dot(a) + hi.dot(b)
}

// Keep the lane's two consecutive additions separate. Pre-summing the
// block or moving the minimum outside the dot would change FP32 rounding.
#[inline(always)]
fn accumulate(w: &Block, lane: u32, a: Vec4, b: Vec4, c: Vec4, e: Vec4, sum: f32) -> f32 {
    let h = w.header;
    let d = f16_to_f32(h.x);
    let m = f16_to_f32(h.x >> 16);
    let shift = (lane >> 3) * 16;
    let s = h.y >> shift;
    let z = h.z >> shift;
    let sz = h.w >> shift;
    let s2 = (sz & 0x0f0f) | ((s >> 2) & 0x3030);
    let z2 = ((sz >> 4) & 0x0f0f) | ((z >> 2) & 0x3030);
    let q0 = unsafe { *w.values.index_unchecked(lane as usize) };
    let q1 = unsafe { *w.values.index_unchecked(lane as usize + 16) };
    let sum = sum + dot_pair(q0, d, m, s, z, a, b);
    sum + dot_pair(q1, d, m, s2, z2, c, e)
}

// Index fixed-size workgroup arrays directly, without converting them to
// runtime SSBO slices. All activation offsets count Vec4s.
#[inline(always)]
fn activation<T: IndexUnchecked<Vec4> + ?Sized>(x: &T, i: u32) -> Vec4 {
    unsafe { *x.index_unchecked(i as usize) }
}

#[inline(always)]
fn routed<T: IndexUnchecked<Vec4> + ?Sized>(
    down: &[Block],
    routes: &[u32],
    mid: &T,
    mid_base: u32,
    token: u32,
    row: u32,
    lane: u32,
) -> Vec2 {
    let first = mid_base + (lane >> 3) * 16 + (lane & 7);
    let mut sum = Vec2::ZERO;
    let mut r = 0;
    while r < 8 {
        let expert = word(routes, token * 64 + 2 * r);
        let base = (expert * 2048 + row) * 2;
        let mut block = 0;
        while block < 2 {
            let i = first + r * 128 + block * 64;
            let a = activation(mid, i);
            let b = activation(mid, i + 8);
            let c = activation(mid, i + 32);
            let e = activation(mid, i + 40);
            let k = (base + block) as usize;
            unsafe {
                sum.x = accumulate(down.index_unchecked(k), lane, a, b, c, e, sum.x);
                sum.y = accumulate(down.index_unchecked(k + 2), lane, a, b, c, e, sum.y);
            }
            block += 1;
        }
        r += 1;
    }
    sum
}

// A 512-element Q8_0 row is exactly eight 17-word block pairs. The lower
// and upper eight lanes select opposite halfwords for their block scale.
#[inline(always)]
fn q8_dot(w: &[u32], b: u32, lane: u32, x: Vec4) -> f32 {
    let a = word(w, b + lane);
    let c = word(w, b + lane + 1);
    let q = if lane < 8 { (a >> 16) | (c << 16) } else { c };
    let d = f16_to_f32(if lane < 8 {
        word(w, b)
    } else {
        word(w, b + 8) >> 16
    });
    let v = Vec4::new(signed(q), signed(q >> 8), signed(q >> 16), signed(q >> 24));
    v.dot(x) * d
}

#[inline(always)]
fn shared<T: IndexUnchecked<Vec4> + ?Sized>(
    w: &[u32],
    x: &T,
    x_base: u32,
    row: u32,
    lane: u32,
) -> Vec2 {
    let mut sum = Vec2::ZERO;
    let mut pair = 0;
    while pair < 8 {
        let a = activation(x, x_base + pair * 16 + lane);
        let b = row * 136 + pair * 17;
        sum.x += q8_dot(w, b, lane, a);
        sum.y += q8_dot(w, b + 136, lane, a);
        pair += 1;
    }
    sum
}

#[inline(always)]
fn reduce(v: Vec2) -> Vec2 {
    Vec2::new(subgroup_f_add(v.x), subgroup_f_add(v.y))
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn project_pair<const LOCAL: bool, T: IndexUnchecked<Vec4> + ?Sized>(
    down: &[Block],
    routes: &[u32],
    mid: &T,
    shared_down: &[u32],
    shared_mid: &T,
    logits: &[f32],
    out: &mut [f32],
    token: u32,
    row: u32,
    lane: u32,
) {
    let shared_base = if LOCAL { 1024 } else { token * 128 };
    let mid_base = if LOCAL { 0 } else { token * 1024 };
    let sh = reduce(shared(shared_down, shared_mid, shared_base, row, lane));
    let sum = reduce(routed(down, routes, mid, mid_base, token, row, lane));
    if lane == 0 {
        let i = (token * 2048 + row) as usize;
        unsafe {
            let gate = *logits.index_unchecked((token * 320 + 256) as usize);
            *out.index_unchecked_mut(i) = sum.x + sh.x * gate;
            *out.index_unchecked_mut(i + 1) = sum.y + sh.y * gate;
        }
    }
}

// Exactly [tokens, 256, 1] groups, full SIMD16, no push constants.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(64), entry_point_name = "fast_down_tiled"))]
pub fn fast_down_tiled(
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
    let row = group.y * 8 + 2 * sg;
    project_pair::<false, _>(
        down,
        routes,
        mid,
        shared_down,
        shared_mid,
        logits,
        out,
        group.x,
        row,
        lane,
    );
}

// Both 128-thread variants use [tokens,128,1] groups. Eight subgroups
// cover 16 adjacent output rows of one token with the original bindings.
#[inline(always)]
fn pair_row(tile: u32, sg: u32) -> u32 {
    tile * 16 + sg * 2
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "pair_down_direct"))]
pub fn pair_down_direct(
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
    let row = pair_row(group.y, sg);
    project_pair::<false, _>(
        down,
        routes,
        mid,
        shared_down,
        shared_mid,
        logits,
        out,
        group.x,
        row,
        lane,
    );
}

// SIMD16 reads a single contiguous 64-byte route record. Odd lanes hold
// router weights and are never used as a shuffle source. Only the route ID
// is broadcast: the 512 activations already include its router weight.
#[inline(always)]
fn shuffled_expert(routes: &[u32], token: u32, loaded: u32, r: u32) -> u32 {
    let source = 2 * r;
    #[cfg(target_arch = "spirv")]
    {
        let _ = (routes, token);
        spirv_std::arch::subgroup_shuffle(loaded, source)
    }
    #[cfg(not(target_arch = "spirv"))]
    {
        // Emulate the word loaded by the source lane on the CPU.
        let _ = loaded;
        word(routes, token * 64 + source)
    }
}

#[inline(always)]
fn shuffled_routed<const FOUR: bool>(
    down: &[Block],
    routes: &[u32],
    mid: &[Vec4],
    token: u32,
    row: u32,
    lane: u32,
    loaded: u32,
) -> Vec4 {
    let first = token * 1024 + (lane >> 3) * 16 + (lane & 7);
    let mut sum = Vec4::ZERO;
    let mut r = 0;
    while r < 8 {
        let expert = shuffled_expert(routes, token, loaded, r);
        let base = (expert * 2048 + row) * 2;
        let mut block = 0;
        while block < 2 {
            let i = first + r * 128 + block * 64;
            let a = input(mid, i);
            let b = input(mid, i + 8);
            let c = input(mid, i + 32);
            let e = input(mid, i + 40);
            let k = (base + block) as usize;
            unsafe {
                sum.x = accumulate(down.index_unchecked(k), lane, a, b, c, e, sum.x);
                sum.y = accumulate(down.index_unchecked(k + 2), lane, a, b, c, e, sum.y);
                if FOUR {
                    sum.z = accumulate(down.index_unchecked(k + 4), lane, a, b, c, e, sum.z);
                    sum.w = accumulate(down.index_unchecked(k + 6), lane, a, b, c, e, sum.w);
                }
            }
            block += 1;
        }
        r += 1;
    }
    sum
}

#[inline(always)]
fn shuffled_shared<const FOUR: bool>(
    w: &[u32],
    x: &[Vec4],
    token: u32,
    row: u32,
    lane: u32,
) -> Vec4 {
    let mut sum = Vec4::ZERO;
    let mut pair = 0;
    while pair < 8 {
        let a = input(x, token * 128 + pair * 16 + lane);
        let b = row * 136 + pair * 17;
        sum.x += q8_dot(w, b, lane, a);
        sum.y += q8_dot(w, b + 136, lane, a);
        if FOUR {
            sum.z += q8_dot(w, b + 272, lane, a);
            sum.w += q8_dot(w, b + 408, lane, a);
        }
        pair += 1;
    }
    sum
}

#[inline(always)]
fn shuffled_reduce<const FOUR: bool>(v: Vec4) -> Vec4 {
    let a = reduce(Vec2::new(v.x, v.y));
    let b = if FOUR {
        reduce(Vec2::new(v.z, v.w))
    } else {
        Vec2::ZERO
    };
    Vec4::new(a.x, a.y, b.x, b.y)
}

#[inline(always)]
fn shuffled_row<const FOUR: bool>(tile: u32, sg: u32) -> u32 {
    tile * 32 + sg * if FOUR { 4 } else { 2 }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn shuffled_down<const FOUR: bool>(
    group: UVec3,
    sg: u32,
    lane: u32,
    down: &[Block],
    routes: &[u32],
    mid: &[Vec4],
    shared_down: &[u32],
    shared_mid: &[Vec4],
    logits: &[f32],
    out: &mut [f32],
) {
    let token = group.x;
    let row = shuffled_row::<FOUR>(group.y, sg);
    let loaded = word(routes, token * 64 + lane);
    let sh = shuffled_reduce::<FOUR>(shuffled_shared::<FOUR>(
        shared_down,
        shared_mid,
        token,
        row,
        lane,
    ));
    let sum = shuffled_reduce::<FOUR>(shuffled_routed::<FOUR>(
        down, routes, mid, token, row, lane, loaded,
    ));
    if lane == 0 {
        let i = (token * 2048 + row) as usize;
        unsafe {
            let gate = *logits.index_unchecked((token * 320 + 256) as usize);
            *out.index_unchecked_mut(i) = sum.x + sh.x * gate;
            *out.index_unchecked_mut(i + 1) = sum.y + sh.y * gate;
            if FOUR {
                *out.index_unchecked_mut(i + 2) = sum.z + sh.z * gate;
                *out.index_unchecked_mut(i + 3) = sum.w + sh.w * gate;
            }
        }
    }
}

// Both kernels use [tokens,64,1] with no push constants. A workgroup
// covers 32 consecutive rows via 16 pairs or 8 groups of four.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256), entry_point_name = "shuffle_pair_down"))]
pub fn shuffle_pair_down(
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
    shuffled_down::<false>(
        group,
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

// Keep tokens on x, coalesce adjacent row tiles on y. The original
// projection, including both reductions, remains per SIMD16 subgroup.
macro_rules! larger_pair_down {
    ($entry:ident, $name:literal, $threads:tt) => {
        #[allow(clippy::too_many_arguments)]
        #[spirv(compute(threads($threads), entry_point_name = $name))]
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
            let (tile, sub) = super::block::tile256(group.y, sg, $threads);
            let g = UVec3::new(group.x, tile, group.z);
            shuffled_down::<false>(
                g,
                sub,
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
    };
}

// [tokens,32,1] and [tokens,16,1] respectively, no push constants.
larger_pair_down!(shuffle512_pair_down, "shuffle512_pair_down", 512);
larger_pair_down!(shuffle1024_pair_down, "shuffle1024_pair_down", 1024);

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "shuffle_quad_down"))]
pub fn shuffle_quad_down(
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
    shuffled_down::<true>(
        group,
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

// Each thread copies one float4 from each of the eight routed experts
// and one from the shared expert. Consecutive lanes read consecutive Vec4s.
#[inline(always)]
fn stage(local: &mut [Vec4; 1152], mid: &[Vec4], shared_mid: &[Vec4], token: u32, thread: u32) {
    let mut i = thread;
    while i < 1024 {
        unsafe {
            *local.index_unchecked_mut(i as usize) = input(mid, token * 1024 + i);
        }
        i += 128;
    }
    unsafe {
        *local.index_unchecked_mut(1024 + thread as usize) =
            input(shared_mid, token * 128 + thread);
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "slm_down"))]
pub fn slm_down(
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
    #[spirv(workgroup)] local: &mut [Vec4; 1152],
) {
    stage(local, mid, shared_mid, group.x, sg * 16 + lane);
    sync();
    let row = pair_row(group.y, sg);
    project_pair::<true, _>(
        down,
        routes,
        local,
        shared_down,
        local,
        logits,
        out,
        group.x,
        row,
        lane,
    );
}

#[test]
fn pair_tiles_cover_all_rows_once() {
    let mut row = 0;
    for tile in 0..128 {
        for sg in 0..8 {
            assert_eq!(pair_row(tile, sg), row);
            row += 2;
        }
    }
    assert_eq!(row, 2048);
}

#[test]
fn shuffle_tiles_cover_every_row_and_broadcast_only_expert_ids() {
    for tile in 0..64 {
        for sg in 0..8 {
            let first = shuffled_row::<true>(tile, sg);
            assert_eq!(first, (tile * 8 + sg) * 4);
            assert_eq!(shuffled_row::<false>(tile, sg * 2), first);
            assert_eq!(shuffled_row::<false>(tile, sg * 2 + 1), first + 2);
        }
    }
    let mut routes = [u32::MAX; 16 * 64];
    for token in 0..16u32 {
        for r in 0..8 {
            routes[(token * 64 + r * 2) as usize] = 255 - (token * 8 + r);
        }
        for lane in 0..16 {
            let loaded = word(&routes, token * 64 + lane);
            for r in 0..8 {
                let id = shuffled_expert(&routes, token, loaded, r);
                assert_eq!(id, 255 - (token * 8 + r));
            }
        }
    }
}

#[cfg(test)]
#[test]
fn paired_down_matches_both_single_rows_bitwise() {
    assert_eq!(core::mem::size_of::<Block>(), 144);
    assert_eq!(core::mem::offset_of!(Block, values), 16);
    let mut seed = 314159u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut raw = vec![0u32; 8 * 2048 * 72];
    let mut q8 = vec![0u32; 2048 * 136];
    for row in [0usize, 132, 2044] {
        for expert in raw.chunks_exact_mut(2048 * 72) {
            for block in expert[row * 72..][..288].chunks_exact_mut(36) {
                block[0] = 0x2000_2400 | (random() & 0x03ff_03ff);
                for value in &mut block[1..] {
                    *value = random();
                }
            }
        }
        for pair in q8[row * 136..][..544].chunks_exact_mut(17) {
            for value in &mut *pair {
                *value = random();
            }
            pair[0] = (pair[0] & 0xffff_0000) | 0x2031;
            pair[8] = (pair[8] & 0xffff) | 0x9ffa_0000;
        }
    }
    let blocks = raw
        .chunks_exact(36)
        .map(|b| Block {
            header: UVec4::new(b[0], b[1], b[2], b[3]),
            values: b[4..].try_into().unwrap(),
        })
        .collect::<Vec<_>>();
    let mut routes = vec![u32::MAX; 16 * 64];
    let mid = (0..16 * 1024)
        .map(|_| Vec4::from_array(std::array::from_fn(|_| random() as i32 as f32 * 1e-9)))
        .collect::<Vec<_>>();
    let shared_mid = (0..16 * 128)
        .map(|_| Vec4::from_array(std::array::from_fn(|_| random() as i32 as f32 * 1e-9)))
        .collect::<Vec<_>>();
    for token in 0..16u32 {
        let mut local = [Vec4::ZERO; 1152];
        for thread in 0..128 {
            stage(&mut local, &mid, &shared_mid, token, thread);
        }
        assert_eq!(&local[..1024], &mid[token as usize * 1024..][..1024]);
        assert_eq!(&local[1024..], &shared_mid[token as usize * 128..][..128]);
        for r in 0..8 {
            routes[(token * 64 + 2 * r) as usize] = (3 * token + 5 * r) & 7;
        }
        for row in [0u32, 2, 132, 134, 2044, 2046] {
            for lane in 0..16 {
                let pair = routed(&blocks, &routes, &mid[..], token * 1024, token, row, lane);
                let sh = shared(&q8, &shared_mid[..], token * 128, row, lane);
                let loaded = word(&routes, token * 64 + lane);
                let two =
                    shuffled_routed::<false>(&blocks, &routes, &mid, token, row, lane, loaded);
                let two_sh = shuffled_shared::<false>(&q8, &shared_mid, token, row, lane);
                let four =
                    shuffled_routed::<true>(&blocks, &routes, &mid, token, row & !3, lane, loaded);
                let four_sh = shuffled_shared::<true>(&q8, &shared_mid, token, row & !3, lane);
                for i in 0..2 {
                    let j = (row & 2) as usize + i;
                    assert_eq!(pair[i].to_bits(), two[i].to_bits());
                    assert_eq!(pair[i].to_bits(), four[j].to_bits());
                    assert_eq!(sh[i].to_bits(), two_sh[i].to_bits());
                    assert_eq!(sh[i].to_bits(), four_sh[j].to_bits());
                }
                let cached = routed(&blocks, &routes, &local, 0, token, row, lane);
                let cached_sh = shared(&q8, &local, 1024, row, lane);
                assert_eq!(
                    pair.to_array().map(f32::to_bits),
                    cached.to_array().map(f32::to_bits)
                );
                assert_eq!(
                    sh.to_array().map(f32::to_bits),
                    cached_sh.to_array().map(f32::to_bits)
                );
                for (r, actual, shared_actual) in [(row, pair.x, sh.x), (row + 1, pair.y, sh.y)] {
                    let expected =
                        super::block::routed_partial(&raw, &routes, &mid, token, r, lane);
                    let ref_sh =
                        super::speed::q8_pairs(&q8, &shared_mid, r, 512, lane, token * 128);
                    assert_eq!(actual.to_bits(), expected.to_bits());
                    assert_eq!(shared_actual.to_bits(), ref_sh.to_bits());
                }
            }
        }
    }
}
