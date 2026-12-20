//! IQ4_XS gate/up from the unchanged GGUF buffers. One workgroup builds
//! a table for all 256 combinations of low/high IQ4_NL nibbles.
use super::{
    decoded_joint, finish_group, owner, route_offset, scales, wide_owner, GateBatch, Sums,
};
use crate::{centroid, input, word};
#[cfg(not(test))]
use spirv_std::float::f16x2_to_vec2;
use spirv_std::{
    arch::{workgroup_memory_barrier_with_group_sync as sync, IndexUnchecked},
    glam::{UVec3, UVec4, Vec2, Vec4},
    spirv,
};

#[cfg(test)]
fn f16x2_to_vec2(pair: u32) -> Vec2 {
    Vec2::new(crate::f16_to_f32(pair), crate::f16_to_f32(pair >> 16))
}

// All 16 centroids are nonzero integers with magnitude <= 127. They
// are exactly representable in binary16, with 13 trailing FP32 bits
// clear. Convert the exponent bias from 127 to 15 and preserve the sign.
#[inline(always)]
fn half_code(code: u32) -> u32 {
    let bits = centroid(code).to_bits();
    let magnitude = ((bits & 0x7fff_ffff) >> 13) - ((127 - 15) << 10);
    ((bits >> 16) & 0x8000) | magnitude
}

#[inline(always)]
fn stage<const LEN: usize>(table: &mut [u32; LEN], thread: u32, threads: u32) {
    let mut i = thread;
    while i < LEN as u32 {
        let byte = match LEN {
            256 => i,
            512 => i >> 1,
            _ => i >> 4,
        };
        let pair = half_code(byte & 15) | (half_code(byte >> 4) << 16);
        unsafe { *table.index_unchecked_mut(i as usize) = pair };
        i += threads;
    }
}

// With two copies each lane parity gets its own bank set. Initializing
// this layout costs one word per thread in a 512-thread workgroup.
#[inline(always)]
fn lookup<const LEN: usize>(table: &[u32; LEN], byte: u32, lane: u32) -> Vec2 {
    let index = match LEN {
        256 => byte,
        512 => byte * 2 + (lane & 1),
        _ => byte * 16 + lane,
    };
    f16x2_to_vec2(unsafe { *table.index_unchecked(index as usize) })
}

#[inline(always)]
fn unpack<const LEN: usize>(table: &[u32; LEN], q: u32, lane: u32) -> (Vec4, Vec4) {
    let a = lookup(table, q & 255, lane);
    let b = lookup(table, (q >> 8) & 255, lane);
    let c = lookup(table, (q >> 16) & 255, lane);
    let d = lookup(table, q >> 24, lane);
    (Vec4::new(a.x, b.x, c.x, d.x), Vec4::new(a.y, b.y, c.y, d.y))
}

#[inline(always)]
fn partial<const K: u32, const LEN: usize>(
    table: &[u32; LEN],
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    slots: UVec4,
    base: u32,
    lane: u32,
) -> Sums {
    let mut offsets = (slots >> 3u32) * 512 + UVec4::splat((lane >> 2) * 8 + (lane & 3));
    let mut sums = (Vec4::ZERO, Vec4::ZERO);
    let mut b = base;
    while b < base + 8 * 34 {
        let gs = scales(gate, b, lane);
        let us = scales(up, b, lane);
        let q = b + 2 + lane;
        let a = decoded_joint::<K, _>(
            unpack(table, word(gate, q), lane),
            unpack(table, word(up, q), lane),
            x,
            offsets,
            4,
        );
        sums.0 += a.0 * gs.x;
        sums.1 += a.1 * us.x;
        let z = decoded_joint::<K, _>(
            unpack(table, word(gate, q + 16), lane),
            unpack(table, word(up, q + 16), lane),
            x,
            offsets + UVec4::splat(32),
            4,
        );
        sums.0 += z.0 * gs.y;
        sums.1 += z.1 * us.y;
        offsets += UVec4::splat(64);
        b += 34;
    }
    sums
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn local_sum<const LEN: usize>(
    table: &[u32; LEN],
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    slots: UVec4,
    base: u32,
    lane: u32,
    count: u32,
) -> Sums {
    match count {
        1 => partial::<1, LEN>(table, gate, up, x, slots, base, lane),
        2 => partial::<2, LEN>(table, gate, up, x, slots, base, lane),
        3 => partial::<3, LEN>(table, gate, up, x, slots, base, lane),
        _ => partial::<4, LEN>(table, gate, up, x, slots, base, lane),
    }
}

// Two rows of the same expert share the load of each activation pair.
// Components are (gate0, up0, gate1, up1) for one token.
#[inline(always)]
fn dual_term(
    x: &[Vec4],
    i: u32,
    g0: (Vec4, Vec4),
    u0: (Vec4, Vec4),
    g1: (Vec4, Vec4),
    u1: (Vec4, Vec4),
) -> Vec4 {
    let a = input(x, i);
    let b = input(x, i + 4);
    Vec4::new(
        g0.0.dot(a) + g0.1.dot(b),
        u0.0.dot(a) + u0.1.dot(b),
        g1.0.dot(a) + g1.1.dot(b),
        u1.0.dot(a) + u1.1.dot(b),
    )
}

const ROW_WORDS: u32 = 8 * 34;

#[inline(always)]
fn dual_joint<const K: u32, const LEN: usize>(
    table: &[u32; LEN],
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    offsets: UVec4,
    q: u32,
    lane: u32,
) -> (Sums, Sums) {
    let g0 = unpack(table, word(gate, q), lane);
    let u0 = unpack(table, word(up, q), lane);
    let g1 = unpack(table, word(gate, q + ROW_WORDS), lane);
    let u1 = unpack(table, word(up, q + ROW_WORDS), lane);
    let a = dual_term(x, offsets.x, g0, u0, g1, u1);
    let b = if K >= 2 {
        dual_term(x, offsets.y, g0, u0, g1, u1)
    } else {
        Vec4::ZERO
    };
    let c = if K >= 3 {
        dual_term(x, offsets.z, g0, u0, g1, u1)
    } else {
        Vec4::ZERO
    };
    let d = if K == 4 {
        dual_term(x, offsets.w, g0, u0, g1, u1)
    } else {
        Vec4::ZERO
    };
    (
        (Vec4::new(a.x, b.x, c.x, d.x), Vec4::new(a.y, b.y, c.y, d.y)),
        (Vec4::new(a.z, b.z, c.z, d.z), Vec4::new(a.w, b.w, c.w, d.w)),
    )
}

#[inline(always)]
fn dual_partial<const K: u32, const LEN: usize>(
    table: &[u32; LEN],
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    slots: UVec4,
    base: u32,
    lane: u32,
) -> (Sums, Sums) {
    let mut offsets = (slots >> 3u32) * 512 + UVec4::splat((lane >> 2) * 8 + (lane & 3));
    let mut first = (Vec4::ZERO, Vec4::ZERO);
    let mut second = first;
    let mut b = base;
    while b < base + ROW_WORDS {
        let g0 = scales(gate, b, lane);
        let u0 = scales(up, b, lane);
        let g1 = scales(gate, b + ROW_WORDS, lane);
        let u1 = scales(up, b + ROW_WORDS, lane);
        let q = b + 2 + lane;
        let (a, c) = dual_joint::<K, LEN>(table, gate, up, x, offsets, q, lane);
        first.0 += a.0 * g0.x;
        first.1 += a.1 * u0.x;
        second.0 += c.0 * g1.x;
        second.1 += c.1 * u1.x;
        let (a, c) =
            dual_joint::<K, LEN>(table, gate, up, x, offsets + UVec4::splat(32), q + 16, lane);
        first.0 += a.0 * g0.y;
        first.1 += a.1 * u0.y;
        second.0 += c.0 * g1.y;
        second.1 += c.1 * u1.y;
        offsets += UVec4::splat(64);
        b += 34;
    }
    (first, second)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dual_sum<const LEN: usize>(
    table: &[u32; LEN],
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    slots: UVec4,
    base: u32,
    lane: u32,
    count: u32,
) -> (Sums, Sums) {
    match count {
        1 => dual_partial::<1, LEN>(table, gate, up, x, slots, base, lane),
        2 => dual_partial::<2, LEN>(table, gate, up, x, slots, base, lane),
        3 => dual_partial::<3, LEN>(table, gate, up, x, slots, base, lane),
        _ => dual_partial::<4, LEN>(table, gate, up, x, slots, base, lane),
    }
}

#[inline(always)]
fn first_row(tile: u32, sg: u32, threads: u32, dual: bool) -> u32 {
    (tile * (threads / 16) + sg) * if dual { 2 } else { 1 }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn local_gate<const LEN: usize, const THREADS: u32, const DUAL: bool>(
    group: UVec3,
    sg: u32,
    lane: u32,
    n: u32,
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    route: &[u32],
    mid: &mut [f32],
    table: &mut [u32; LEN],
) {
    let slot = group.y;
    let rows = (THREADS / 16) * if DUAL { 2 } else { 1 };
    if n < 2 || (n > 8 && n != 16) || slot >= n * 8 || group.x >= 512 / rows {
        return;
    }
    let expert = word(route, route_offset::<true>(slot));
    let (slots, count) = if n <= 4 {
        owner(n, route, slot, expert, lane)
    } else {
        wide_owner(n, route, slot, expert, lane)
    };
    // Each subgroup inspected the same slot and complete set of routes.
    // All subgroups either exit here or participate in the barrier.
    if count == 0 {
        return;
    }
    stage(table, sg * 16 + lane, THREADS);
    sync();
    let row = first_row(group.x, sg, THREADS, DUAL);
    let base = (expert * 512 + row) * ROW_WORDS;
    if DUAL {
        let (a, b) = dual_sum(table, gate, up, x, slots, base, lane, count);
        finish_group(mid, route, slots, count, row, lane, a);
        finish_group(mid, route, slots, count, row + 1, lane, b);
    } else {
        let sums = local_sum(table, gate, up, x, slots, base, lane, count);
        finish_group(mid, route, slots, count, row, lane, sums);
    }
}

// All variants keep [n] and the six group512_gate bindings. Each SIMD16
// owns one row, or two consecutive rows in the dual variant.
macro_rules! pair_gate {
    ($entry:ident, $name:literal, $len:tt, $threads:tt, $dual:tt) => {
        #[allow(clippy::too_many_arguments)]
        #[spirv(compute(threads($threads), entry_point_name = $name))]
        pub fn $entry(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(subgroup_id)] sg: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            #[spirv(push_constant)] p: &GateBatch,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] x: &[Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] route: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mid: &mut [f32],
            #[spirv(workgroup)] table: &mut [u32; $len],
        ) {
            local_gate::<$len, $threads, $dual>(
                group, sg, lane, p.n, gate, up, x, route, mid, table,
            );
        }
    };
}

pair_gate!(local_pair_gate, "local_pair_gate", 256, 512, false);
pair_gate!(banked_pair_gate, "banked_pair_gate", 4096, 512, false);
pair_gate!(local256_pair_gate, "local256_pair_gate", 256, 256, false);
pair_gate!(local1024_pair_gate, "local1024_pair_gate", 256, 1024, false);
pair_gate!(local_dual_gate, "local_dual_gate", 256, 512, true);
pair_gate!(local_split_gate, "local_split_gate", 512, 512, false);

#[test]
fn every_pair_grid_covers_all_rows_and_initializes_all_codes() {
    for (threads, dual, tiles) in [
        (256, false, 32),
        (512, false, 16),
        (1024, false, 8),
        (512, true, 8),
    ] {
        let mut expected = 0;
        for tile in 0..tiles {
            for sg in 0..threads / 16 {
                assert_eq!(first_row(tile, sg, threads, dual), expected);
                expected += if dual { 2 } else { 1 };
            }
        }
        assert_eq!(expected, 512);
        let mut compact = [0u32; 256];
        for thread in 0..threads {
            stage(&mut compact, thread, threads);
        }
        for byte in 0..256 {
            let expected = Vec2::new(centroid(byte & 15), centroid(byte >> 4));
            assert_eq!(lookup(&compact, byte, byte & 15), expected);
        }
    }
}

#[cfg(test)]
#[test]
fn both_local_tables_preserve_all_codes_and_grouped_lanes() {
    let mut compact = [0u32; 256];
    let mut banked = [0u32; 4096];
    let mut split = [0u32; 512];
    for thread in 0..512 {
        stage(&mut compact, thread, 512);
        stage(&mut banked, thread, 512);
        stage(&mut split, thread, 512);
    }
    for lane in 0..16 {
        for byte in 0..256 {
            let expected = Vec2::new(centroid(byte & 15), centroid(byte >> 4));
            assert_eq!(lookup(&compact, byte, lane), expected);
            assert_eq!(lookup(&banked, byte, lane), expected);
            assert_eq!(lookup(&split, byte, lane), expected);
        }
    }
    let mut seed = 0x48e3_1245u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut matrix = || {
        let mut w: Vec<_> = (0..3 * 8 * 34).map(|_| next()).collect();
        for b in w.chunks_exact_mut(34) {
            b[0] = (b[0] & 0xffff_83ff) | 0x2400;
        }
        w
    };
    let (g, u) = (matrix(), matrix());
    let x = (0..16 * 512)
        .map(|_| Vec4::from_array(std::array::from_fn(|_| next() as i32 as f32 * 1e-9)))
        .collect::<Vec<_>>();
    let slots = UVec4::new(7, 13, 38, 127);
    for count in 1..=4 {
        for base in [0, 8 * 34, 16 * 34] {
            for lane in 0..16 {
                let reference = super::group_sum::<false, _>(
                    &g,
                    &u,
                    &x[..],
                    slots,
                    base,
                    lane,
                    count,
                    (Vec4::ZERO, Vec4::ZERO),
                );
                if base < 2 * ROW_WORDS {
                    let (a, b) = dual_sum(&compact, &g, &u, &x, slots, base, lane, count);
                    let second =
                        local_sum(&compact, &g, &u, &x, slots, base + ROW_WORDS, lane, count);
                    for (got, expected) in [
                        (a.0, reference.0),
                        (a.1, reference.1),
                        (b.0, second.0),
                        (b.1, second.1),
                    ] {
                        assert_eq!(
                            got.to_array().map(f32::to_bits),
                            expected.to_array().map(f32::to_bits)
                        );
                    }
                }
                for sums in [
                    local_sum(&compact, &g, &u, &x, slots, base, lane, count),
                    local_sum(&banked, &g, &u, &x, slots, base, lane, count),
                    local_sum(&split, &g, &u, &x, slots, base, lane, count),
                ] {
                    assert_eq!(
                        sums.0.to_array().map(f32::to_bits),
                        reference.0.to_array().map(f32::to_bits)
                    );
                    assert_eq!(
                        sums.1.to_array().map(f32::to_bits),
                        reference.1.to_array().map(f32::to_bits)
                    );
                }
            }
        }
    }
}
