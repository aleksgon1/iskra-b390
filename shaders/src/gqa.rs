//! Qwen4 text attention on Xe3. Each 128-thread workgroup has eight SIMD16
//! subgroups. Workgroup z selects a verification row, or zero for decoding.
//! Each row has a distinct absolute position below 2048.
use super::{f16_to_f32, input, word};
#[cfg(not(test))]
use spirv_std::float::f32_to_f16;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{
    arch::{
        subgroup_f_add, subgroup_f_max, workgroup_memory_barrier_with_group_sync as sync,
        IndexUnchecked,
    },
    glam::{UVec3, Vec4},
    spirv,
};

#[cfg(test)]
fn f32_to_f16(x: f32) -> u32 {
    ::half::f16::from_f32(x).to_bits() as u32
}

const TILES: u32 = 64;
const STRIDE: u32 = 260; // weighted vector, local maximum, mass, two padding words
const LOW: f32 = -3.4e38;

// Per-row scratch pitches in 32-bit words, matching Plan::widen. Constants
// and persistent caches are shared by the entire batch. Only the one-word
// position needs padding to reach the graph's 64-word alignment.
const POS: u32 = 64;
const QUERY: u32 = 8192;
const KV: u32 = 512;
const INDEX: u32 = 128;
const OUTPUT: u32 = 4096;

#[inline(always)]
fn partial_base(token: u32, head: u32) -> u32 {
    (token * 16 + head) * TILES * STRIDE
}

#[repr(C)]
pub struct Config {
    eps: f32,
}

#[inline(always)]
fn get(x: &[f32], i: u32) -> f32 {
    unsafe { *x.index_unchecked(i as usize) }
}

#[inline(always)]
fn put(x: &mut [f32], i: u32, value: f32) {
    unsafe {
        *x.index_unchecked_mut(i as usize) = value;
    }
}

// The CPU rounds codes away from zero at ties, using the full-precision
// scale. Only the scale used for subsequent decoding is rounded to fp16.
#[inline(always)]
fn decode_q8(x: f32, inv: f32, scale: f32) -> f32 {
    let v = (x.abs() * inv + 0.5).floor() * scale;
    if x < 0. {
        -v
    } else {
        v
    }
}

#[inline(always)]
fn append_q8(a: f32, b: f32, dest: &mut [f32], offset: u32) {
    let d = subgroup_f_max(a.abs().max(b.abs())) * (1. / 127.);
    let inv = if d > 0. { 1. / d } else { 0. };
    let scale = f16_to_f32(f32_to_f16(d));
    put(dest, offset, decode_q8(a, inv, scale));
    put(dest, offset + 16, decode_q8(b, inv, scale));
}

#[inline(always)]
fn channels(i: u32) -> (u32, u32) {
    if i < 32 {
        (i, i + 32)
    } else {
        (i * 2, i * 2 + 1)
    }
}

#[inline(always)]
fn store_pair(dst: &mut [f32], base: u32, a: u32, b: u32, x: f32, y: f32) {
    put(dst, base + a, x);
    put(dst, base + b, y);
}

// Q is stored as 16 interleaved [query, gate] pairs of 256 channels each.
// Rotate channels 0..32 against 32..64 and keep 64..256 unrotated.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "gqa_prepare"))]
pub fn gqa_prepare(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Config,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] query: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] key: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] value: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] angles: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] keys: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] values: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] pos: &[u32],
    #[spirv(workgroup)] sums: &mut [f32; 8],
    #[spirv(workgroup)] rotated: &mut [f32; 256],
) {
    prepare::<false>(
        group, sg, lane, p.eps, query, key, value, norm, angles, keys, values, pos, sums, rotated,
    );
}

// Separate entry point for the private NextN KV only. Target programs
// always use gqa_prepare, including all verification and prefill widths.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "draft_gqa_prepare_f32"))]
pub fn draft_gqa_prepare_f32(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Config,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] query: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] key: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] value: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] angles: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] keys: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] values: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] pos: &[u32],
    #[spirv(workgroup)] sums: &mut [f32; 8],
    #[spirv(workgroup)] rotated: &mut [f32; 256],
) {
    prepare::<true>(
        group, sg, lane, p.eps, query, key, value, norm, angles, keys, values, pos, sums, rotated,
    );
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn prepare<const DRAFT_F32: bool>(
    group: UVec3,
    sg: u32,
    lane: u32,
    eps: f32,
    query: &mut [f32],
    key: &[f32],
    value: &[f32],
    norm: &[f32],
    angles: &[f32],
    keys: &mut [f32],
    values: &mut [f32],
    pos: &[u32],
    sums: &mut [f32; 8],
    rotated: &mut [f32; 256],
) {
    let head = group.x;
    let t = word(pos, group.z * POS);
    let i = sg * 16 + lane;
    let (a, b) = channels(i);
    let q = head < 16;
    let head_offset = if q { head * 512 } else { (head - 16) * 256 };
    let base = group.z * (if q { QUERY } else { KV }) + head_offset;
    let x = if q {
        get(query, base + a)
    } else {
        get(key, base + a)
    };
    let y = if q {
        get(query, base + b)
    } else {
        get(key, base + b)
    };
    let local = subgroup_f_add(x * x + y * y);
    if lane == 0 {
        unsafe {
            *sums.index_unchecked_mut(sg as usize) = local;
        }
    }
    sync();
    let contribution = if lane < 8 {
        unsafe { *sums.index_unchecked(lane as usize) }
    } else {
        0.
    };
    let inv = 1. / (subgroup_f_add(contribution) * (1. / 256.) + eps).sqrt();
    let w = if q { 0 } else { 256 };
    let u = x * inv * get(norm, w + a);
    let v = y * inv * get(norm, w + b);
    let mut ra = u;
    let mut rb = v;
    if i < 32 {
        let off = t * 64 + i * 2;
        let s = get(angles, off);
        let c = get(angles, off + 1);
        ra = u * c - v * s;
        rb = u * s + v * c;
    }
    if q {
        put(query, base + a, ra);
        put(query, base + b, rb);
    } else if DRAFT_F32 {
        // Each lane owns two distinct channels. Already-f32 caches can
        // take the rotated key and unmodified value directly, without the
        // workgroup transpose or the Q8 round trip.
        let dst = t * KV + head_offset;
        store_pair(keys, dst, a, b, ra, rb);
        store_pair(
            values,
            dst,
            a,
            b,
            get(value, base + a),
            get(value, base + b),
        );
    } else {
        unsafe {
            *rotated.index_unchecked_mut(a as usize) = ra;
            *rotated.index_unchecked_mut(b as usize) = rb;
        }
        sync();
        // A whole quantization block is owned by one subgroup.
        let j = sg * 32 + lane;
        let dst = t * KV + head_offset + j;
        let ka = unsafe { *rotated.index_unchecked(j as usize) };
        let kb = unsafe { *rotated.index_unchecked((j + 16) as usize) };
        append_q8(ka, kb, keys, dst);
        append_q8(get(value, base + j), get(value, base + j + 16), values, dst);
    }
}

#[inline(always)]
fn tile_width(ctx: u32) -> u32 {
    ((ctx + TILES - 1) / TILES).max(4)
}

#[cfg(test)]
#[test]
fn draft_f32_writes_two_heads_without_rounding_or_touching_other_positions() {
    let mut cache = [0f32; 3 * KV as usize];
    let sample = |i: u32| f32::from_bits(0x3f80_0001 + 3 * i);
    for head in 0..2 {
        for i in 0..128 {
            let (a, b) = channels(i);
            let base = head * 256;
            store_pair(
                &mut cache,
                KV + base,
                a,
                b,
                sample(base + a),
                sample(base + b),
            );
        }
    }
    for (i, &v) in cache.iter().enumerate() {
        let i = i as u32;
        let expected = if (KV..2 * KV).contains(&i) {
            sample(i - KV)
        } else {
            0.
        };
        assert_eq!(v.to_bits(), expected.to_bits());
    }
}

// Preparation wrote the entire batch. Mask rows after this query before
// reading any keys or values, including the final tile's partial tail.
#[inline(always)]
fn causal_tile(t: u32, tile: u32) -> (u32, u32) {
    let ctx = t + 1;
    let width = tile_width(ctx);
    let start = tile * width;
    (start, (start + width).min(ctx))
}

// Each subgroup processes one query head. All eight subgroups in the
// workgroup visit the same K/V rows together. A lane holds 16 channels,
// accumulated in registers by the online, maximum-shifted softmax.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "gqa_tiles"))]
pub fn gqa_tiles(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] query: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] keys: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] values: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] part: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pos: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] index: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] raw: &mut [f32],
) {
    let t = word(pos, group.z * POS);
    if group.x == 0 && group.y == 0 {
        let j = sg * 16 + lane;
        put(raw, t * INDEX + j, get(index, group.z * INDEX + j));
    }
    let (mut row, end) = causal_tile(t, group.y);
    if row >= end {
        return;
    }
    let head = group.x * 8 + sg;
    let base = group.z * (QUERY / 4) + head * 128 + lane;
    let q0 = input(query, base);
    let q1 = input(query, base + 16);
    let q2 = input(query, base + 32);
    let q3 = input(query, base + 48);
    let mut m = LOW;
    let mut mass = 0.;
    let mut a0 = Vec4::ZERO;
    let mut a1 = Vec4::ZERO;
    let mut a2 = Vec4::ZERO;
    let mut a3 = Vec4::ZERO;
    while row < end {
        let b = row * (KV / 4) + group.x * 64 + lane;
        let d = q0.dot(input(keys, b))
            + q1.dot(input(keys, b + 16))
            + q2.dot(input(keys, b + 32))
            + q3.dot(input(keys, b + 48));
        let score = subgroup_f_add(d) * 0.0625;
        let next = m.max(score);
        let old = (m - next).exp();
        let weight = (score - next).exp();
        mass = old * mass + weight;
        a0 = a0 * old + input(values, b) * weight;
        a1 = a1 * old + input(values, b + 16) * weight;
        a2 = a2 * old + input(values, b + 32) * weight;
        a3 = a3 * old + input(values, b + 48) * weight;
        m = next;
        row += 1;
    }
    let offset = ((partial_base(group.z, head) + group.y * STRIDE) / 4 + lane) as usize;
    unsafe {
        *part.index_unchecked_mut(offset) = a0;
        *part.index_unchecked_mut(offset + 16) = a1;
        *part.index_unchecked_mut(offset + 32) = a2;
        *part.index_unchecked_mut(offset + 48) = a3;
        if lane == 0 {
            *part.index_unchecked_mut(offset + 64) = Vec4::new(m, mass, 0., 0.);
        }
    }
}

// Merge tile softmax states in the correct common exponent frame. Each
// workgroup writes one head and applies the original, unrotated gate.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "gqa_merge"))]
pub fn gqa_merge(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] part: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] query: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] pos: &[u32],
    #[spirv(workgroup)] maxima: &mut [f32; 8],
    #[spirv(workgroup)] masses: &mut [f32; 8],
    #[spirv(workgroup)] weights: &mut [f32; 64],
) {
    let t = word(pos, group.z * POS);
    let count = 1 + t / tile_width(t + 1);
    let i = sg * 16 + lane;
    let base = partial_base(group.z, group.x);
    let stats = base + i * STRIDE + 256;
    let m = if i < count { get(part, stats) } else { LOW };
    let peak = subgroup_f_max(m);
    if lane == 0 {
        unsafe {
            *maxima.index_unchecked_mut(sg as usize) = peak;
        }
    }
    sync();
    let local = if lane < 8 {
        unsafe { *maxima.index_unchecked(lane as usize) }
    } else {
        LOW
    };
    let global = subgroup_f_max(local);
    let mut mass = 0.;
    if i < count {
        let w = (m - global).exp();
        mass = w * get(part, stats + 1);
        unsafe {
            *weights.index_unchecked_mut(i as usize) = w;
        }
    }
    let subtotal = subgroup_f_add(mass);
    if lane == 0 {
        unsafe {
            *masses.index_unchecked_mut(sg as usize) = subtotal;
        }
    }
    sync();
    let local = if lane < 8 {
        unsafe { *masses.index_unchecked(lane as usize) }
    } else {
        0.
    };
    let inv = 1. / subgroup_f_add(local);
    let mut x = 0.;
    let mut y = 0.;
    let mut j = 0;
    while j < count {
        let w = unsafe { *weights.index_unchecked(j as usize) };
        let offset = base + j * STRIDE + i;
        x += w * get(part, offset);
        y += w * get(part, offset + 128);
        j += 1;
    }
    let gate = group.z * QUERY + group.x * 512 + 256 + i;
    let dest = group.z * OUTPUT + group.x * 256 + i;
    put(out, dest, x * inv / (1. + (-get(query, gate)).exp()));
    put(
        out,
        dest + 128,
        y * inv / (1. + (-get(query, gate + 128)).exp()),
    );
}

#[cfg(test)]
#[test]
fn batch_tiles_use_only_causal_rows() {
    for t in 0..2048 {
        let count = 1 + t / tile_width(t + 1);
        let mut next = 0;
        for tile in 0..TILES {
            let (start, end) = causal_tile(t, tile);
            assert_eq!(start < end, tile < count);
            if tile < count {
                assert_eq!(start, next);
                assert!(end <= t + 1);
                next = end;
            }
        }
        assert_eq!(next, t + 1);
    }
    for token in 0..8 {
        for head in 0..16 {
            let offset = partial_base(token, head);
            assert_eq!(offset, token * 266240 + head * 16640);
            assert_eq!(offset % 64, 0);
            assert_eq!(offset + TILES * STRIDE, partial_base(token, head + 1));
        }
    }
}
