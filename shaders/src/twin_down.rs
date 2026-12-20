//! Two-token FFN down projection. One SIMD16 subgroup per expert slot,
//! one workgroup per output coordinate. Reuse a Q4_K row even when the
//! two routers ranked that expert differently. Keep the four addends
//! separate until each token can consume them in its own rank order.
use crate::{bytes, f16_to_f32, input, moe::route_offset, signed, word};
use spirv_std::{
    arch::{
        subgroup_f_add, subgroup_u_min, workgroup_memory_barrier_with_group_sync as sync,
        IndexUnchecked,
    },
    glam::{UVec3, Vec2, Vec4},
    spirv,
};

// 16 routed slots followed by the 8 Q8_0 block pairs of the shared row.
type Tile = [Vec4; 24 * 16];

// Each top-8 list has distinct IDs. Only the other list can contain a
// partner. Both halves of the subgroup inspect the same eight entries.
#[inline(always)]
fn candidate(route: &[u32], slot: u32, expert: u32, lane: u32) -> u32 {
    let other = ((slot ^ 8) & 8) + (lane & 7);
    if word(route, route_offset::<true>(other)) == expert {
        other
    } else {
        16
    }
}

// Same two dots as speed::k_pair for Q4_K. The router weights have
// already been applied to each token's own mid activations by the gate.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn terms<const PAIR: bool>(
    q: u32,
    d: f32,
    m: f32,
    s: u32,
    z: u32,
    mid: &[Vec4],
    i: u32,
    j: u32,
) -> Vec2 {
    let lo = bytes(q & 0x0f0f0f0f) * (d * (s & 63) as f32) - Vec4::splat(m * (z & 63) as f32);
    let hi = bytes((q >> 4) & 0x0f0f0f0f) * (d * ((s >> 8) & 63) as f32)
        - Vec4::splat(m * ((z >> 8) & 63) as f32);
    let first = lo.dot(input(mid, i)) + hi.dot(input(mid, i + 8));
    let second = if PAIR {
        lo.dot(input(mid, j)) + hi.dot(input(mid, j + 8))
    } else {
        0.
    };
    Vec2::new(first, second)
}

#[inline(always)]
fn block<const PAIR: bool>(
    w: &[u32],
    b: u32,
    mid: &[Vec4],
    lane: u32,
    i: u32,
    j: u32,
) -> (Vec2, Vec2) {
    let shift = (lane >> 3) * 16;
    let dm = word(w, b);
    let d = f16_to_f32(dm);
    let m = f16_to_f32(dm >> 16);
    let s = word(w, b + 1) >> shift;
    let z = word(w, b + 2) >> shift;
    let sz = word(w, b + 3) >> shift;
    let s2 = (sz & 0x0f0f) | ((s >> 2) & 0x3030);
    let z2 = ((sz >> 4) & 0x0f0f) | ((z >> 2) & 0x3030);
    let q = b + 4 + lane;
    (
        terms::<PAIR>(word(w, q), d, m, s, z, mid, i, j),
        terms::<PAIR>(word(w, q + 16), d, m, s2, z2, mid, i + 32, j + 32),
    )
}

#[inline(always)]
fn stage<const PAIR: bool>(
    down: &[u32],
    mid: &[Vec4],
    base: u32,
    slot: u32,
    partner: u32,
    lane: u32,
    tile: &mut Tile,
) {
    let offset = (lane >> 3) * 16 + (lane & 7);
    let i = slot * 128 + offset;
    let j = partner * 128 + offset;
    let (a, b) = block::<PAIR>(down, base, mid, lane, i, j);
    let (c, d) = block::<PAIR>(down, base + 36, mid, lane, i + 64, j + 64);
    unsafe {
        *tile.index_unchecked_mut((slot * 16 + lane) as usize) = Vec4::new(a.x, b.x, c.x, d.x);
        if PAIR {
            *tile.index_unchecked_mut((partner * 16 + lane) as usize) =
                Vec4::new(a.y, b.y, c.y, d.y);
        }
    }
}

// The second eight subgroups also unpack one shared Q8_0 block pair each.
// Store *unscaled* dots so the consumer can do sum += dot * scale exactly
// as in q8_pairs, including any FMA contraction chosen by the driver.
#[inline(always)]
fn shared(w: &[u32], x: &[Vec4], row: u32, pair: u32, lane: u32) -> Vec4 {
    let b = (row * 8 + pair) * 17;
    let c = word(w, b + lane + 1);
    let q = if lane < 8 {
        (word(w, b + lane) >> 16) | (c << 16)
    } else {
        c
    };
    let d = f16_to_f32(if lane < 8 {
        word(w, b)
    } else {
        word(w, b + 8) >> 16
    });
    let v = Vec4::new(signed(q), signed(q >> 8), signed(q >> 16), signed(q >> 24));
    let i = pair * 16 + lane;
    Vec4::new(v.dot(input(x, i)), v.dot(input(x, i + 128)), d, 0.)
}

#[inline(always)]
fn accumulate(tile: &Tile, token: u32, lane: u32) -> (f32, f32) {
    let mut routed = 0.;
    let mut shared = 0.;
    let mut r = 0;
    while r < 8 {
        let i = r * 16 + lane;
        let q4 = unsafe { *tile.index_unchecked((token * 128 + i) as usize) };
        let q8 = unsafe { *tile.index_unchecked((256 + i) as usize) };
        routed += q4.x;
        routed += q4.y;
        routed += q4.z;
        routed += q4.w;
        let dot = if token == 0 { q8.x } else { q8.y };
        shared += dot * q8.z;
        r += 1;
    }
    (routed, shared)
}

// Exactly two padded token rows. Bindings match speed_down_tiled, no
// push constants. Dispatch [2048, 1, 1] with full SIMD16 subgroups.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256), entry_point_name = "twin_down"))]
pub fn twin_down(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] routes: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] shared_down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] shared_mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out: &mut [f32],
    #[spirv(workgroup)] tile: &mut Tile,
) {
    let row = group.x;
    let expert = word(routes, route_offset::<true>(sg));
    let partner = subgroup_u_min(candidate(routes, sg, expert, lane));
    let base = (expert * 2048 + row) * 72;
    if partner == 16 {
        stage::<false>(down, mid, base, sg, sg, lane, tile);
    } else if sg < partner {
        stage::<true>(down, mid, base, sg, partner, lane, tile);
    }
    if sg >= 8 {
        let v = shared(shared_down, shared_mid, row, sg - 8, lane);
        unsafe {
            *tile.index_unchecked_mut(((sg + 8) * 16 + lane) as usize) = v;
        }
    }
    sync();
    if sg < 2 {
        let (routed, shared) = accumulate(tile, sg, lane);
        let shared = subgroup_f_add(shared);
        let sum = subgroup_f_add(routed);
        if lane == 0 {
            unsafe {
                let gate = *logits.index_unchecked((sg * 320 + 256) as usize);
                *out.index_unchecked_mut((sg * 2048 + row) as usize) = sum + shared * gate;
            }
        }
    }
}

#[cfg(test)]
#[test]
fn twin_matches_both_token_lanes_at_every_overlap_and_rank_rotation() {
    use crate::{block::routed_partial, speed::q8_pairs};
    let mut seed = 0x9a32_7253u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let rows = [0usize, 7, 8, 2047];
    let mut down = vec![0; 16 * 2048 * 72];
    let mut q8 = vec![0; 2048 * 136];
    for row in rows {
        for expert in down.chunks_exact_mut(2048 * 72) {
            for b in expert[row * 72..][..72].chunks_exact_mut(36) {
                b[0] = 0x2000_2400 | (next() & 0x03ff_03ff);
                b[1..].fill_with(&mut next);
            }
        }
        for pair in q8[row * 136..][..136].chunks_exact_mut(17) {
            pair.fill_with(&mut next);
            pair[0] = (pair[0] & 0xffff_0000) | 0x9c47;
            pair[8] = (pair[8] & 0xffff) | 0x2314_0000;
        }
    }
    let mut activations = |n| {
        (0..n)
            .map(|_| Vec4::from_array(std::array::from_fn(|_| next() as i32 as f32 * 1e-9)))
            .collect::<Vec<_>>()
    };
    let mid = activations(16 * 128);
    let shared_mid = activations(2 * 128);
    for common in 0..=8u32 {
        for rotation in 0..8u32 {
            let mut routes = [u32::MAX; 128];
            for r in 0..8u32 {
                routes[2 * r as usize] = r;
                let id = (r + rotation) & 7;
                routes[64 + 2 * r as usize] = if id < common { id } else { id + 8 };
            }
            for row in rows.map(|r| r as u32) {
                let mut tile = [Vec4::splat(f32::NAN); 24 * 16];
                let mut owners = 0;
                for slot in 0..16 {
                    let expert = routes[route_offset::<true>(slot) as usize];
                    let partner = (0..16)
                        .map(|l| candidate(&routes, slot, expert, l))
                        .min()
                        .unwrap();
                    let base = (expert * 2048 + row) * 72;
                    owners += (slot < partner) as u32;
                    for lane in 0..16 {
                        if partner == 16 {
                            stage::<false>(&down, &mid, base, slot, slot, lane, &mut tile);
                        } else if slot < partner {
                            stage::<true>(&down, &mid, base, slot, partner, lane, &mut tile);
                        }
                        if slot >= 8 {
                            tile[((slot + 8) * 16 + lane) as usize] =
                                shared(&q8, &shared_mid, row, slot - 8, lane);
                        }
                    }
                }
                assert_eq!(owners, 16 - common);
                for token in 0..2 {
                    for lane in 0..16 {
                        let (routed, sh) = accumulate(&tile, token, lane);
                        let a = routed_partial(&down, &routes, &mid, token, row, lane);
                        let b = q8_pairs(&q8, &shared_mid, row, 512, lane, token * 128);
                        assert_eq!(routed.to_bits(), a.to_bits());
                        assert_eq!(sh.to_bits(), b.to_bits());
                    }
                }
            }
        }
    }
}
