//! Shortlist four IDs from each stripe, then rescore those IDs with the
//! original Q6_K head. The shortlist itself is approximate and need not
//! contain the maximum of the full vocabulary.
use super::{multi::Multi, speed_multi::q6_at, word};
use spirv_std::{
    arch::{
        subgroup_f_add, subgroup_u_max, subgroup_u_min,
        workgroup_memory_barrier_with_group_sync as sync, IndexUnchecked,
    },
    glam::{UVec3, Vec4},
    spirv,
};

const VOCAB: u32 = 248_320;
const GROUPS: u32 = VOCAB / 256;
const STRIDE: u32 = GROUPS * 4;
const HIDDEN: u32 = 2048;

// The first 60 slabs contain 16 stripes of 256 IDs each. The last
// slab has only ten stripes, so the final (group, j) maps to VOCAB-1.
#[inline(always)]
fn row_id(group: u32, j: u32) -> u32 {
    let slab = group & !15;
    let stripes = if slab == 960 { 10 } else { 16 };
    slab * 256 + j * stripes + (group & 15)
}

type Pick = (u32, u32); // sortable key, row ID
const EMPTY: Pick = (0, u32::MAX);

#[inline(always)]
fn candidate(score: f32, id: u32) -> Pick {
    let bits = score.to_bits();
    let mag = bits & 0x7fff_ffff;
    if mag >= 0x7f80_0000 {
        return EMPTY;
    }
    // Both zeros tie. The unsigned keys of all finite values exceed zero.
    let key = if mag == 0 {
        0x8000_0000
    } else {
        bits ^ (((bits as i32 >> 31) as u32) | 0x8000_0000)
    };
    (key, id)
}

#[inline(always)]
fn better(a: Pick, b: Pick) -> Pick {
    if a.0 > b.0 || (a.0 == b.0 && a.1 < b.1) {
        a
    } else {
        b
    }
}

#[inline(always)]
fn discard(p: Pick, winner: u32) -> Pick {
    if p.1 == winner {
        EMPTY
    } else {
        p
    }
}

// Each lane keeps both entries until they win. In particular the first
// and second highest values can come from the same lane or subgroup.
#[inline(always)]
fn vote(a: Pick, b: Pick) -> Pick {
    let p = better(a, b);
    let peak = subgroup_u_max(p.0);
    let id = subgroup_u_min(if p.0 == peak { p.1 } else { u32::MAX });
    (peak, id)
}

#[inline(always)]
fn local_pick(local: &[u32; 64], i: u32) -> Pick {
    unsafe {
        (
            *local.index_unchecked(i as usize),
            *local.index_unchecked(i as usize + 32),
        )
    }
}

// Pad a short list with its best finite ID. If all scores were invalid,
// use the lowest four IDs of this stripe, never the out-of-range sentinel.
#[inline(always)]
fn valid_id(group: u32, rank: u32, id: u32, first: u32) -> u32 {
    if id < VOCAB {
        id
    } else if first < VOCAB {
        first
    } else {
        row_id(group, rank)
    }
}

// Dispatch [970, n, 1], SIMD16. A single workgroup barrier separates the
// eight independent top-4 lists from a final top-4 over their 32 entries.
#[spirv(compute(threads(128), entry_point_name = "screen_select"))]
pub fn screen_select(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] selected: &mut [u32],
    #[spirv(workgroup)] local: &mut [u32; 64],
) {
    let thread = sg * 16 + lane;
    let i = row_id(group.x, thread);
    let j = row_id(group.x, thread + 128);
    let base = group.y * VOCAB;
    let mut a = candidate(unsafe { *logits.index_unchecked((base + i) as usize) }, i);
    let mut b = candidate(unsafe { *logits.index_unchecked((base + j) as usize) }, j);
    let mut rank = 0;
    while rank < 4 {
        let win = vote(a, b);
        if lane == 0 {
            let slot = (rank * 8 + sg) as usize;
            unsafe {
                *local.index_unchecked_mut(slot) = win.0;
                *local.index_unchecked_mut(slot + 32) = win.1;
            }
        }
        a = discard(a, win.1);
        b = discard(b, win.1);
        rank += 1;
    }
    sync();
    if sg == 0 {
        let mut a = local_pick(local, lane);
        let mut b = local_pick(local, lane + 16);
        let mut first = u32::MAX;
        let mut rank = 0;
        while rank < 4 {
            let win = vote(a, b);
            if rank == 0 {
                first = win.1;
            }
            if lane == 0 {
                let slot = group.y * STRIDE + group.x * 4 + rank;
                unsafe {
                    *selected.index_unchecked_mut(slot as usize) =
                        valid_id(group.x, rank, win.1, first);
                }
            }
            a = discard(a, win.1);
            b = discard(b, win.1);
            rank += 1;
        }
    }
}

#[inline(always)]
fn rerank_lane(weights: &[u32], hidden: &[Vec4], id: u32, token: u32, lane: u32) -> f32 {
    let p = Multi {
        n: 1,
        count: VOCAB,
        cols: HIDDEN,
        format: 4,
        x_stride: HIDDEN,
        y_stride: STRIDE,
    };
    q6_at::<f32>(&p, weights, hidden, id, lane, token * (HIDDEN / 4))
}

// Dispatch [485, n, 1], SIMD16. The eight subgroups cover exactly two
// consecutive shortlists and preserve their order for the final selection.
#[spirv(compute(threads(128), entry_point_name = "screen_rerank"))]
pub fn screen_rerank(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] hidden: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] selected: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] scores: &mut [f32],
) {
    let slot = group.y * STRIDE + group.x * 8 + sg;
    let id = word(selected, slot);
    let score = subgroup_f_add(rerank_lane(weights, hidden, id, group.y, lane));
    if lane == 0 {
        unsafe {
            *scores.index_unchecked_mut(slot as usize) = score;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speed_multi::q6;
    use spirv_std::glam::{Vec2, Vec3};

    #[test]
    fn stripes_cover_every_id_including_the_last_ten_groups() {
        assert_eq!((GROUPS, STRIDE), (970, 3880));
        let mut seen = vec![false; VOCAB as usize];
        for group in 0..GROUPS {
            for j in 0..256 {
                let id = row_id(group, j);
                assert!(!seen[id as usize]);
                seen[id as usize] = true;
            }
        }
        assert!(seen.into_iter().all(|v| v));
        assert_eq!(row_id(959, 255), 245759);
        assert_eq!(row_id(960, 0), 245760);
        assert_eq!(row_id(969, 255), VOCAB - 1);
        for token in 0..4 {
            for slot in 0..STRIDE {
                assert_eq!(
                    (token * GROUPS + slot / 4) * 4 + slot % 4,
                    (token * 485 + slot / 8) * 8 + slot % 8
                );
            }
        }
    }

    // CPU emulation substitutes a scalar fold for the two GPU subgroup
    // reductions, keeping the shader's lane pairing and removal order.
    fn top4(mut candidates: [Pick; 32]) -> [Pick; 4] {
        std::array::from_fn(|_| {
            let win = (0..16)
                .map(|lane| better(candidates[lane], candidates[lane + 16]))
                .fold(EMPTY, better);
            for p in &mut candidates {
                *p = discard(*p, win.1);
            }
            win
        })
    }

    fn check(group: u32, scores: [f32; 256]) {
        let mut local = [EMPTY; 32];
        for sg in 0..8 {
            let ranked = top4(std::array::from_fn(|i| {
                let j = sg * 16 + i % 16 + i / 16 * 128;
                candidate(scores[j], row_id(group, j as u32))
            }));
            for rank in 0..4 {
                local[8 * rank + sg] = ranked[rank];
            }
        }
        let best = top4(local);
        let mut sorted: Vec<_> = (0..256).filter(|&j| scores[j].is_finite()).collect();
        sorted.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
        for rank in 0..4 {
            let expected = sorted.get(rank).or(sorted.first()).copied().unwrap_or(rank);
            let id = valid_id(group, rank as u32, best[rank].1, best[0].1);
            assert_eq!(id, row_id(group, expected as u32));
            assert!(id < VOCAB);
        }
    }

    #[test]
    fn two_stage_top4_matches_finite_sort_even_when_one_lane_wins_twice() {
        for group in [0, 511, 959, 960, 969] {
            let mut v = [f32::NAN; 256];
            check(group, v);
            v[0] = f32::INFINITY;
            v[1] = f32::NEG_INFINITY;
            v[255] = -f32::MAX;
            check(group, v);
            v[127] = 1.;
            v[126] = -0.;
            v[254] = 0.;
            v[255] = 2.;
            check(group, v);
            check(group, [-2.; 256]);
            let mut seed = group;
            for _ in 0..12 {
                check(
                    group,
                    std::array::from_fn(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        f32::from_bits(seed)
                    }),
                );
            }
        }
    }

    #[test]
    fn exact_q6_rerank_matches_each_token_of_the_original_vector_kernel() {
        const ROWS: u32 = 5;
        let mut w: Vec<_> = (0..420 * ROWS)
            .map(|i| i.wrapping_mul(0x9e3779b9).rotate_left(11))
            .collect();
        for j in 0..ROWS * 8 {
            let half = j * 105 + 104;
            let shift = (half & 1) * 16;
            let v = &mut w[(half / 2) as usize];
            *v = (*v & !(0xffff << shift)) | ((0x1800 + j) << shift);
        }
        for n in 2..=4 {
            let p = Multi {
                n,
                count: ROWS,
                cols: HIDDEN,
                format: 4,
                x_stride: HIDDEN,
                y_stride: ROWS,
            };
            let x: Vec<_> = (0..n * HIDDEN / 4)
                .map(|j| Vec4::new(j as f32, j as f32 - 37., 9., -0.25) * 0.001)
                .collect();
            for id in 0..ROWS {
                for lane in 0..16 {
                    let batch = match n {
                        2 => q6::<Vec2>(&p, &w, &x, id, lane).extend(0.).extend(0.),
                        3 => q6::<Vec3>(&p, &w, &x, id, lane).extend(0.),
                        _ => q6::<Vec4>(&p, &w, &x, id, lane),
                    };
                    for token in 0..n {
                        let exact = rerank_lane(&w, &x, id, token, lane);
                        assert_eq!(exact.to_bits(), batch.to_array()[token as usize].to_bits());
                    }
                }
            }
        }
    }
}
