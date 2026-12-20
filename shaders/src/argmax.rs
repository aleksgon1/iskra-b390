//! Exact greedy selection for a 248320-entry Qwen4 vocabulary. Dispatch
//! [485, n, 1] then [1, n, 1] at SIMD16. Both stages take no push constants.
use super::word;
use spirv_std::{
    arch::{
        subgroup_u_max, subgroup_u_min, workgroup_memory_barrier_with_group_sync as sync,
        IndexUnchecked,
    },
    glam::UVec3,
    spirv,
};

const VOCAB: u32 = 248320;
const TILE: u32 = 512;
const TILES: u32 = VOCAB / TILE;
const STRIDE: u32 = 1024; // words per token, containing TILES (key, id) pairs

// Unsigned equivalent of engine::mtp::argmax's signed key. Read the
// logits as raw bits to preserve subnormals and distinguish -0 from +0.
// No finite value maps to zero, the sentinel for both infinities and NaNs.
#[inline(always)]
fn key(bits: u32) -> u32 {
    if bits & 0x7fff_ffff < 0x7f80_0000 {
        bits ^ (((bits as i32 >> 31) as u32) | 0x8000_0000)
    } else {
        0
    }
}

#[inline(always)]
fn reduce_lanes(k: u32, id: u32) -> (u32, u32) {
    let best = subgroup_u_max(k);
    let winner = subgroup_u_min(if k == best { id } else { u32::MAX });
    (best, winner)
}

// Only invocation (sg=0, lane=0) consumes the final result. The first
// subgroup reads each of the eight candidates twice for a full SIMD16.
#[inline(always)]
fn reduce_tile(sg: u32, lane: u32, k: u32, id: u32, local: &mut [u32; 16]) -> (u32, u32) {
    let (peak, winner) = reduce_lanes(k, id);
    if lane == 0 {
        unsafe {
            *local.index_unchecked_mut(sg as usize) = peak;
            *local.index_unchecked_mut((sg + 8) as usize) = winner;
        }
    }
    sync();
    if sg == 0 {
        let i = (lane & 7) as usize;
        let peak = unsafe { *local.index_unchecked(i) };
        let winner = unsafe { *local.index_unchecked(i + 8) };
        reduce_lanes(peak, winner)
    } else {
        (0, u32::MAX)
    }
}

#[inline(always)]
fn tile_candidate(logits: &[u32], token: u32, tile: u32, thread: u32) -> (u32, u32) {
    let mut best = 0;
    let mut winner = u32::MAX;
    let mut i = tile * TILE + thread;
    let end = (tile + 1) * TILE;
    // IDs increase within a thread. Strict comparison retains the first
    // tied token, and leaves MAX untouched if all four scores are invalid.
    while i < end {
        let k = key(word(logits, token * VOCAB + i));
        if k > best {
            best = k;
            winner = i;
        }
        i += 128;
    }
    (best, winner)
}

#[spirv(compute(threads(128), entry_point_name = "argmax_tiles"))]
pub fn argmax_tiles(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] logits: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] scratch: &mut [u32],
    #[spirv(workgroup)] local: &mut [u32; 16],
) {
    let (k, id) = tile_candidate(logits, group.y, group.x, sg * 16 + lane);
    let (peak, winner) = reduce_tile(sg, lane, k, id, local);
    if sg == 0 && lane == 0 {
        let i = (group.y * STRIDE + group.x * 2) as usize;
        unsafe {
            *scratch.index_unchecked_mut(i) = peak;
            *scratch.index_unchecked_mut(i + 1) = winner;
        }
    }
}

#[inline(always)]
fn merge_candidate(scratch: &[u32], token: u32, thread: u32) -> (u32, u32) {
    let mut best = 0;
    let mut winner = u32::MAX;
    let mut tile = thread;
    // Each later tile contains strictly larger token IDs. The padding
    // at the end of the row is never included in the reduction.
    while tile < TILES {
        let i = token * STRIDE + tile * 2;
        let k = word(scratch, i);
        if k > best {
            best = k;
            winner = word(scratch, i + 1);
        }
        tile += 128;
    }
    (best, winner)
}

// The reranked entries are not ordered by ID. Break ties explicitly,
// including within a thread, using the same key as the ordinary graph.
#[inline(always)]
fn screened_candidate(ids: &[u32], scores: &[u32], row: u32, thread: u32) -> (u32, u32) {
    let mut best = 0;
    let mut winner = u32::MAX;
    let mut i = row * 3880 + thread;
    while i < (row + 1) * 3880 {
        let id = word(ids, i);
        let k = key(word(scores, i));
        if id < VOCAB && (k > best || (k != 0 && k == best && id < winner)) {
            best = k;
            winner = id;
        }
        i += 128;
    }
    (best, winner)
}

#[spirv(compute(threads(128), entry_point_name = "screen_choose"))]
pub fn screen_choose(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ids: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] scores: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] choice: &mut [u32],
    #[spirv(workgroup)] local: &mut [u32; 16],
) {
    let (k, id) = screened_candidate(ids, scores, group.y, sg * 16 + lane);
    let (peak, winner) = reduce_tile(sg, lane, k, id, local);
    if sg == 0 && lane == 0 {
        unsafe {
            *choice.index_unchecked_mut(group.y as usize) = winner;
            *choice.index_unchecked_mut(group.y as usize + 4) = peak;
        }
    }
}
#[test]
fn reranking_ties_boundaries_and_nonfinite() {
    let mut ids = vec![u32::MAX; 3880 * 4];
    let mut scores = vec![f32::NAN.to_bits(); 3880 * 4];
    let off = 3880 * 3;
    for (i, id) in [(39, 22), (167, 1), (3879, 0)] {
        ids[off + i] = id;
        scores[off + i] = 1.25f32.to_bits();
    }
    assert_eq!(screened_candidate(&ids, &scores, 3, 39).1, 0);
    scores[off + 3879] = f32::INFINITY.to_bits();
    assert_eq!(screened_candidate(&ids, &scores, 3, 39).1, 1);
    assert_eq!(screened_candidate(&ids, &scores, 2, 39).1, u32::MAX);
}

#[spirv(compute(threads(128), entry_point_name = "argmax_merge"))]
pub fn argmax_merge(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] scratch: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] state: &mut [u32],
    #[spirv(workgroup)] local: &mut [u32; 16],
) {
    let (k, id) = merge_candidate(scratch, group.y, sg * 16 + lane);
    let (_, winner) = reduce_tile(sg, lane, k, id, local);
    if sg == 0 && lane == 0 {
        unsafe {
            *state.index_unchecked_mut(group.y as usize) = winner;
        }
    }
}

#[cfg(test)]
#[test]
fn tiled_argmax_matches_finite_total_order() {
    use std::cmp::Reverse;
    assert_eq!(VOCAB, TILES * TILE);
    let mut logits = vec![f32::NAN.to_bits(); 8 * VOCAB as usize];
    let mut scratch = vec![u32::MAX; 8 * STRIDE as usize];
    for (i, row) in logits.chunks_exact_mut(VOCAB as usize).enumerate() {
        row[0] = f32::NEG_INFINITY.to_bits();
        row[8] = f32::INFINITY.to_bits();
        row[9] = 0xff80_0001; // negative signaling NaN
        match i {
            0 => {}
            1 => {
                row[1] = (-0f32).to_bits();
                row[2] = 0;
            }
            2 => row[248319] = f32::MIN.to_bits(),
            3 => {
                // Equal scores within a lane, between lanes, and in
                // different tiles (including tiles assigned to one lane).
                for id in [127, 128, 255, 512, 128 * 512, 248319] {
                    row[id] = 12f32.to_bits();
                }
            }
            4 => {
                row[10] = 0;
                row[248319] = 1; // smallest positive subnormal
            }
            5 => {
                row[511] = 0x8000_0002;
                row[512] = 0x8000_0001;
            }
            _ => {
                let mut seed = i as u32;
                for v in row {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *v = seed;
                }
            }
        }
    }
    for (token, row) in logits.chunks_exact(VOCAB as usize).enumerate() {
        let token = token as u32;
        let reduce = |candidate: &dyn Fn(u32) -> (u32, u32)| {
            (0..128)
                .map(candidate)
                .max_by_key(|&(k, id)| (k, Reverse(id)))
                .unwrap()
        };
        for tile in 0..TILES {
            let (k, id) = reduce(&|thread| tile_candidate(&logits, token, tile, thread));
            let i = (token * STRIDE + tile * 2) as usize;
            scratch[i..i + 2].copy_from_slice(&[k, id]);
        }
        let (_, winner) = reduce(&|thread| merge_candidate(&scratch, token, thread));
        let expected = row
            .iter()
            .copied()
            .map(f32::from_bits)
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|(i, x), (j, y)| x.total_cmp(y).then(j.cmp(i)))
            .map_or(u32::MAX, |(i, _)| i as u32);
        assert_eq!(winner, expected, "token {token}");
    }
}
