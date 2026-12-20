//! Qwen4 NextN uses Q5_K throughout the draft layer, including the routed
//! experts. Row kernels can use either eight or sixteen SIMD16 subgroups.
use super::{f16_to_f32, input, k45, k6, k_values, word};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{
    arch::{
        subgroup_f_add, subgroup_f_max, subgroup_u_min,
        workgroup_memory_barrier_with_group_sync as sync, IndexUnchecked,
    },
    glam::{UVec3, Vec4},
    spirv,
};

#[inline(always)]
fn store(x: &mut [f32], index: u32, value: f32) {
    unsafe {
        *x.index_unchecked_mut(index as usize) = value;
    }
}

// One 176-byte Q5_K superblock contains 256 coordinates. The four codes
// from each nibble group address vectors eight Vec4s apart.
#[inline(always)]
fn unpack(w: &[u32], base: u32, j: u32) -> (Vec4, Vec4) {
    let b = base + (j >> 5) * 44;
    let sub = (j >> 3) & 3;
    let dm = word(w, b);
    let d = f16_to_f32(dm);
    let m = f16_to_f32(dm >> 16);
    let lo = word(w, b + 12 + (j & 31));
    let hi = word(w, b + 4 + (j & 7)) >> (2 * sub);
    let x = (lo & 0x0f0f0f0f) | ((hi & 0x01010101) << 4);
    let y = ((lo >> 4) & 0x0f0f0f0f) | ((hi & 0x02020202) << 3);
    (
        k_values(w, b, sub * 2, x, d, m),
        k_values(w, b, sub * 2 + 1, y, d, m),
    )
}

#[inline(always)]
fn dot(a: Vec4, b: Vec4, x: &[Vec4], i: u32) -> f32 {
    a.dot(input(x, i)) + b.dot(input(x, i + 8))
}

// One row of eh_proj is [embedding projection | hidden projection].
// Reuse the first contribution and each decoded weight across four streams.
#[spirv(compute(threads(128), entry_point_name = "draft_eh"))]
pub fn draft_eh(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] w: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] e: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] h: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] res: &mut [f32],
) {
    let row = group.x * 8 + sg;
    let mut sum = Vec4::splat(k45(w, e, row * 2, 2048, lane, 16, true));
    let base = (row * 2 + 1) * 8 * 44;
    let mut j = lane;
    while j < 256 {
        let (a, b) = unpack(w, base, j);
        let i = (j >> 3) * 16 + (j & 7);
        sum += Vec4::new(
            dot(a, b, h, i),
            dot(a, b, h, i + 512),
            dot(a, b, h, i + 1024),
            dot(a, b, h, i + 1536),
        );
        j += 16;
    }
    let y = subgroup_f_add(sum);
    if lane == 0 {
        store(res, row, y.x);
        store(res, row + 2048, y.y);
        store(res, row + 4096, y.z);
        store(res, row + 6144, y.w);
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "draft_gate"))]
pub fn draft_gate(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] mid: &mut [f32],
) {
    let slot = group.y;
    let row = group.x * 8 + sg;
    let expert_row = word(route, slot * 2) * 512 + row;
    let g = subgroup_f_add(k45(gate, x, expert_row, 2048, lane, 16, true));
    let u = subgroup_f_add(k45(up, x, expert_row, 2048, lane, 16, true));
    if lane == 0 {
        let weight = f32::from_bits(word(route, slot * 2 + 1));
        store(mid, slot * 512 + row, (g / (1. + (-g).exp())) * u * weight);
    }
}

#[spirv(compute(threads(128), entry_point_name = "draft_down"))]
pub fn draft_down(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] y: &mut [f32],
) {
    let row = group.x * 8 + sg;
    let mut sum = 0.;
    let mut slot = 0;
    while slot < 8 {
        let base = (word(route, slot * 2) * 2048 + row) * 2 * 44;
        let mut j = lane;
        while j < 64 {
            let (a, b) = unpack(down, base, j);
            let i = slot * 128 + (j >> 3) * 16 + (j & 7);
            sum += dot(a, b, mid, i);
            j += 16;
        }
        slot += 1;
    }
    let s = subgroup_f_add(sum);
    if lane == 0 {
        store(y, row, s);
    }
}

// Each half of a WG256 computes one original WG128. Only wrap row kernels
// without workgroup memory or barriers. Keep SIMD width, reduction tree,
// accumulator order and the route slot (group.y) unchanged.
#[inline(always)]
fn half_group(group: UVec3, sg: u32) -> (UVec3, u32) {
    (
        UVec3::new(group.x * 2 + (sg >> 3), group.y, group.z),
        sg & 7,
    )
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256), entry_point_name = "draft_q5_256"))]
pub fn draft_q5_256(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(subgroup_size)] width: u32,
    #[spirv(push_constant)] p: &super::Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let (g, s) = half_group(group, sg);
    // main also guards the final partial group of 260-row HC projections.
    super::main(g, s, lane, width, p, weights, x, y);
}

#[spirv(compute(threads(256), entry_point_name = "draft_eh_256"))]
pub fn draft_eh_256(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] w: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] e: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] h: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] res: &mut [f32],
) {
    let (g, s) = half_group(group, sg);
    draft_eh(g, s, lane, w, e, h, res);
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256), entry_point_name = "draft_gate_256"))]
pub fn draft_gate_256(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] mid: &mut [f32],
) {
    let (g, s) = half_group(group, sg);
    draft_gate(g, s, lane, gate, up, x, route, mid);
}

#[spirv(compute(threads(256), entry_point_name = "draft_down_256"))]
pub fn draft_down_256(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] route: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] y: &mut [f32],
) {
    let (g, s) = half_group(group, sg);
    draft_down(g, s, lane, down, route, mid, y);
}

#[spirv(compute(threads(256), entry_point_name = "draft_screen_score_256"))]
pub fn draft_screen_score_256(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] packed: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] scales: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] logits: &mut [f32],
) {
    let (g, s) = half_group(group, sg);
    super::screen::draft_screen_score(g, s, lane, weights, packed, scales, logits);
}

// Bind the main model's original Q6_K output mapping. Row selection is
// private to the draft. The target continues to evaluate its entire vocabulary.
#[spirv(compute(threads(128), entry_point_name = "draft_logits"))]
pub fn draft_logits(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] output: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] hidden: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ids: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] scores: &mut [f32],
) {
    let i = group.x * 8 + sg;
    let s = subgroup_f_add(k6(output, hidden, word(ids, i), 2048, lane, 16));
    if lane == 0 {
        store(scores, i, s);
    }
}

// Keep candidate indices separate from physical GGUF row indices. This uses
// the same aligned + half-word pair loop as speed_q6 without a second copy
// of output.weight, including for dynamically extended draft vocabularies.
#[inline(always)]
fn logits_lane(output: &[u32], hidden: &[Vec4], ids: &[u32], i: u32, lane: u32) -> f32 {
    super::speed::q6(output, hidden, word(ids, i), 2048, lane)
}

#[spirv(compute(threads(128), entry_point_name = "draft_logits_fast"))]
pub fn draft_logits_fast(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] output: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] hidden: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ids: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] scores: &mut [f32],
) {
    let i = group.x * 8 + sg;
    let s = subgroup_f_add(logits_lane(output, hidden, ids, i, lane));
    if lane == 0 {
        store(scores, i, s);
    }
}

#[repr(C)]
pub struct Pick {
    count: u32,
}

// Sorted candidate IDs allow deterministic ties by candidate index. Read
// back just one u32 per proposal, independent of the size of the vocabulary.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "draft_pick"))]
pub fn draft_pick(
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Pick,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] scores: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ids: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] result: &mut [u32],
    #[spirv(workgroup)] peaks: &mut [f32; 8],
    #[spirv(workgroup)] winners: &mut [u32; 8],
) {
    let mut i = sg * 16 + lane;
    let mut best = f32::NEG_INFINITY;
    let mut winner = u32::MAX;
    while i < p.count {
        let score = unsafe { *scores.index_unchecked(i as usize) };
        if score > best && score < f32::INFINITY {
            best = score;
            winner = i;
        }
        i += 128;
    }
    let peak = subgroup_f_max(best);
    let index = subgroup_u_min(if best == peak { winner } else { u32::MAX });
    if lane == 0 {
        unsafe {
            *peaks.index_unchecked_mut(sg as usize) = peak;
            *winners.index_unchecked_mut(sg as usize) = index;
        }
    }
    sync();
    if sg == 0 {
        let idx = (lane & 7) as usize;
        let score = unsafe { *peaks.index_unchecked(idx) };
        let local = unsafe { *winners.index_unchecked(idx) };
        let maximum = subgroup_f_max(score);
        let id = subgroup_u_min(if score == maximum { local } else { u32::MAX });
        if lane == 0 {
            let token = if id < p.count {
                word(ids, id)
            } else {
                u32::MAX
            };
            unsafe {
                *result.index_unchecked_mut(0) = token;
            }
        }
    }
}

#[inline(always)]
fn top_two(best: &mut f32, second: &mut f32, id: &mut u32, score: f32, i: u32) {
    if score < f32::INFINITY {
        if score > *best {
            *second = *best;
            *best = score;
            *id = i;
        } else if score > *second {
            // Equal top scores are two competing tokens. Their margin is zero.
            *second = score;
        }
    }
}

// Optional margin for deciding how far to extend a draft chain. Reduce
// both scores in one pass. When merging lanes only the winning lane uses
// its runner-up. Every other lane contributes its own highest score.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "draft_pick_margin"))]
pub fn draft_pick_margin(
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Pick,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] scores: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ids: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] result: &mut [u32],
    #[spirv(workgroup)] peaks: &mut [f32; 8],
    #[spirv(workgroup)] runners: &mut [f32; 8],
    #[spirv(workgroup)] winners: &mut [u32; 8],
) {
    let mut i = sg * 16 + lane;
    let mut best = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    let mut winner = u32::MAX;
    while i < p.count {
        let score = unsafe { *scores.index_unchecked(i as usize) };
        top_two(&mut best, &mut second, &mut winner, score, i);
        i += 128;
    }
    let peak = subgroup_f_max(best);
    let index = subgroup_u_min(if best == peak { winner } else { u32::MAX });
    let runner = subgroup_f_max(if winner == index { second } else { best });
    if lane == 0 {
        unsafe {
            *peaks.index_unchecked_mut(sg as usize) = peak;
            *runners.index_unchecked_mut(sg as usize) = runner;
            *winners.index_unchecked_mut(sg as usize) = index;
        }
    }
    sync();
    if sg == 0 {
        let idx = (lane & 7) as usize;
        let score = unsafe { *peaks.index_unchecked(idx) };
        let other = unsafe { *runners.index_unchecked(idx) };
        let local = unsafe { *winners.index_unchecked(idx) };
        let maximum = subgroup_f_max(score);
        let id = subgroup_u_min(if score == maximum { local } else { u32::MAX });
        let next = subgroup_f_max(if local == id { other } else { score });
        if lane == 0 {
            let token = if id < p.count {
                word(ids, id)
            } else {
                u32::MAX
            };
            unsafe {
                *result.index_unchecked_mut(0) = token;
                *result.index_unchecked_mut(1) = (maximum - next).to_bits();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_wg256_covers_original_rows_and_route_slots() {
        for (rows, slots) in [
            (256u32, 1),
            (260, 1),
            (512, 8),
            (2048, 1),
            (8192, 1),
            (32768, 1),
        ] {
            let mut next = 0;
            for slot in 0..slots {
                for x in 0..rows.div_ceil(16) {
                    for sg in 0..16 {
                        let (g, s) = half_group(UVec3::new(x, slot, 0), sg);
                        assert!(s < 8 && g.y == slot && g.z == 0);
                        let row = g.x * 8 + s;
                        if row < rows {
                            assert_eq!(g.y * rows + row, next);
                            next += 1;
                        } else {
                            assert_eq!(rows, 260);
                        }
                    }
                }
            }
            assert_eq!(next, rows * slots);
        }
    }

    #[test]
    fn fast_logits_match_selected_gguf_rows_bitwise() {
        let mut seed = 0x7683_91abu32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        let mut raw = vec![0u8; 37 * 8 * 210];
        for block in raw.chunks_exact_mut(210) {
            for byte in &mut block[..208] {
                *byte = (next() >> 24) as u8;
            }
            let scale = ::half::f16::from_f32(next() as i32 as f32 * 1e-11);
            block[208..].copy_from_slice(&scale.to_le_bytes());
        }
        let output: Vec<_> = raw
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let hidden: Vec<_> = (0..512)
            .map(|_| Vec4::from_array(std::array::from_fn(|_| next() as i32 as f32 * 1e-9)))
            .collect();
        // Two workgroups, sparse IDs, very first and very last row. Change
        // the ordering too, to detect an accidental use of the score index.
        let mut ids = [0, 1, 4, 5, 7, 8, 13, 14, 16, 17, 18, 22, 27, 28, 32, 36];
        for _ in 0..2 {
            for (i, &row) in ids.iter().enumerate() {
                for lane in 0..16 {
                    let got = logits_lane(&output, &hidden, &ids, i as u32, lane);
                    let expected = k6(&output, &hidden, row, 2048, lane, 16);
                    assert_eq!(got.to_bits(), expected.to_bits(), "row={row} lane={lane}");
                }
            }
            ids.rotate_left(5);
        }
    }

    #[test]
    fn margin_ties_and_nonfinite_candidates() {
        let (mut best, mut next, mut id) = (f32::NEG_INFINITY, f32::NEG_INFINITY, u32::MAX);
        for (i, x) in [1., f32::NAN, 4., 3., f32::INFINITY]
            .into_iter()
            .enumerate()
        {
            top_two(&mut best, &mut next, &mut id, x, i as u32);
        }
        assert_eq!((id, best - next), (2, 1.));
        top_two(&mut best, &mut next, &mut id, 4., 128);
        assert_eq!((id, best - next), (2, 0.));
    }
    use ocak_gguf::{quant::dequantize_row, GgmlType};

    #[test]
    fn draft_q5_offsets_match_gguf() {
        // Exercise the hidden half of a 4096-wide eh_proj row and the
        // 512-wide down projection of a nonzero routed expert.
        for (columns, prefix, stream) in [(2048usize, 24usize, 3usize), (512, 6, 7)] {
            let mut raw = vec![0u8; 176 * (prefix + columns / 256)];
            let mut seed = 19u32;
            for block in raw.chunks_exact_mut(176) {
                for b in &mut block[4..] {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *b = (seed >> 24) as u8;
                }
                block[..4].copy_from_slice(&[0, 0x2c, 0, 0x20]);
            }
            let packed = raw
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect::<Vec<_>>();
            let mut exact = vec![0.; columns];
            dequantize_row(GgmlType::Q5K, &raw[prefix * 176..], &mut exact, columns);
            let start = stream * columns / 4;
            let mut x = vec![Vec4::ZERO; start + columns / 4];
            for j in 0..columns / 8 {
                let (a, b) = unpack(&packed, prefix as u32 * 44, j as u32);
                let i = (j >> 3) * 16 + (j & 7);
                for d in [0, 8] {
                    for c in 0..4 {
                        x[start + i + d][c] = 1.;
                        assert_eq!(dot(a, b, &x, (start + i) as u32), exact[(i + d) * 4 + c]);
                        x[start + i + d][c] = 0.;
                    }
                }
            }
        }
    }
}
