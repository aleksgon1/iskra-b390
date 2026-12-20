//! SIMD16 verification batches, with the same planar weights and
//! push constants as soa_q8. The paired entries produce two rows per subgroup.
use super::{
    adjacent::Tile,
    block::{save_planar_down, HcBatch, LO_STRIDE, NORM_STRIDE},
    f16_to_f32,
    multi::{write_row, write_wide, Multi, Tokens},
    signed,
    soa::Batch,
    word,
};
use spirv_std::{
    arch::{subgroup_f_add, workgroup_memory_barrier_with_group_sync as sync, IndexUnchecked},
    glam::{UVec2, UVec3, UVec4, Vec2, Vec3, Vec4},
    spirv,
};

#[inline(always)]
fn unpack(q: u32) -> Vec4 {
    Vec4::new(signed(q), signed(q >> 8), signed(q >> 16), signed(q >> 24))
}

#[inline(always)]
fn partial<T: Tokens, const FOUR: bool>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
) -> T {
    let stride = p.x_stride >> 2;
    let words = p.cols >> 2;
    let base = row * words;
    // One word holds the two FP16 scales for a 64-value step. Every
    // supported row starts on a whole step, including the final row.
    let mut scale = p.count * words + (base >> 4);
    let shift = (lane & 8) << 1;
    let mut i = lane;
    let mut sum = T::ZERO;
    while i < words {
        let q = base + i;
        // Issue independent weight reads together. FOUR is constant for
        // each entry point, so the short version never reads a third step.
        let a = word(w, q);
        let b = word(w, q + 16);
        let c = if FOUR { word(w, q + 32) } else { 0 };
        let d = if FOUR { word(w, q + 48) } else { 0 };
        let da = word(w, scale);
        let db = word(w, scale + 1);
        let dc = if FOUR { word(w, scale + 2) } else { 0 };
        let dd = if FOUR { word(w, scale + 3) } else { 0 };

        // Keep one FP32 accumulator per token. Apply each scale after the
        // dot product, in the same order as the original soa::q8 loop.
        sum = sum + T::terms(unpack(a), x, i, stride) * f16_to_f32(da >> shift);
        sum = sum + T::terms(unpack(b), x, i + 16, stride) * f16_to_f32(db >> shift);
        if FOUR {
            sum = sum + T::terms(unpack(c), x, i + 32, stride) * f16_to_f32(dc >> shift);
            sum = sum + T::terms(unpack(d), x, i + 48, stride) * f16_to_f32(dd >> shift);
        }
        i += if FOUR { 64 } else { 32 };
        scale += if FOUR { 4 } else { 2 };
    }
    sum
}

#[inline(always)]
fn supported(p: &Multi, row: u32) -> bool {
    row < p.count && p.n >= 1 && p.n <= 4 && p.cols != 0 && p.cols & 255 == 0
}

#[inline(always)]
fn project<const FOUR: bool>(p: &Multi, w: &[u32], x: &[Vec4], y: &mut [f32], row: u32, lane: u32) {
    if !supported(p, row) {
        return;
    }
    let value = match p.n {
        1 => {
            let v = subgroup_f_add(partial::<f32, FOUR>(p, w, x, row, lane));
            if lane == 0 {
                unsafe {
                    *y.index_unchecked_mut(row as usize) = v;
                }
            }
            return;
        }
        2 => subgroup_f_add(partial::<Vec2, FOUR>(p, w, x, row, lane))
            .extend(0.)
            .extend(0.),
        3 => subgroup_f_add(partial::<Vec3, FOUR>(p, w, x, row, lane)).extend(0.),
        _ => subgroup_f_add(partial::<Vec4, FOUR>(p, w, x, row, lane)),
    };
    if lane == 0 {
        write_row(p, y, row, value);
    }
}

#[spirv(compute(threads(128), entry_point_name = "prefetch2_q8"))]
pub fn prefetch2_q8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project::<false>(p, weights, x, y, group.x * 8 + sg, lane);
}

#[spirv(compute(threads(128), entry_point_name = "prefetch4_q8"))]
pub fn prefetch4_q8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project::<true>(p, weights, x, y, group.x * 8 + sg, lane);
}

#[inline(always)]
fn hc_shape(batch: &HcBatch) -> Multi {
    Multi {
        n: batch.n,
        count: 260,
        cols: NORM_STRIDE,
        format: 1,
        x_stride: NORM_STRIDE,
        y_stride: LO_STRIDE,
    }
}

// Same bindings, 33 groups and one-word push constant as planar_hc_down.
// The four injection rows contribute to the scale plane address as well.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "prefetch_hc_down"))]
pub fn prefetch_hc_down(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lo: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] inject: &mut [f32],
) {
    let p = hc_shape(batch);
    let row = group.x * 8 + sg;
    if !supported(&p, row) {
        return;
    }
    let values = match p.n {
        1 => Vec4::new(
            subgroup_f_add(partial::<f32, true>(&p, down, norm, row, lane)),
            0.,
            0.,
            0.,
        ),
        2 => subgroup_f_add(partial::<Vec2, true>(&p, down, norm, row, lane))
            .extend(0.)
            .extend(0.),
        3 => subgroup_f_add(partial::<Vec3, true>(&p, down, norm, row, lane)).extend(0.),
        _ => subgroup_f_add(partial::<Vec4, true>(&p, down, norm, row, lane)),
    };
    // The original epilogue scales by 1/4 after subgroup reduction and
    // applies SiLU only to the first 256 rows, preserving the padded strides.
    save_planar_down(lo, inject, p.n, row, lane, 0, (values, Vec4::ZERO));
}

// Four successive SIMD16 loads from one planar Q8 row and its scale plane.
// Keeping the packed codes live costs just one register per step.
#[inline(always)]
fn hc_packet(down: &[u32], q: u32, scale: u32) -> (UVec4, UVec4) {
    let codes = UVec4::new(
        word(down, q),
        word(down, q + 16),
        word(down, q + 32),
        word(down, q + 48),
    );
    let scales = UVec4::new(
        word(down, scale),
        word(down, scale + 1),
        word(down, scale + 2),
        word(down, scale + 3),
    );
    (codes, scales)
}

#[inline(always)]
fn hc_accumulate<T: Tokens>(
    mut sum: T,
    packet: (UVec4, UVec4),
    norm: &[Vec4],
    i: u32,
    shift: u32,
) -> T {
    const STRIDE: u32 = NORM_STRIDE / 4;
    let (q, d) = packet;
    sum = sum + T::terms(unpack(q.x), norm, i, STRIDE) * f16_to_f32(d.x >> shift);
    sum = sum + T::terms(unpack(q.y), norm, i + 16, STRIDE) * f16_to_f32(d.y >> shift);
    sum = sum + T::terms(unpack(q.z), norm, i + 32, STRIDE) * f16_to_f32(d.z >> shift);
    sum = sum + T::terms(unpack(q.w), norm, i + 48, STRIDE) * f16_to_f32(d.w >> shift);
    sum
}

#[inline(always)]
fn hc_packet_lane<T: Tokens, const AHEAD: bool>(
    down: &[u32],
    norm: &[Vec4],
    row: u32,
    lane: u32,
    first: u32,
) -> T {
    const WORDS: u32 = NORM_STRIDE / 4;
    let base = row * WORDS;
    let mut scale = 260 * WORDS + (base >> 4);
    let start = first * WORDS;
    let shift = (lane & 8) << 1;
    let mut sum = T::ZERO;
    let mut i = lane;
    if AHEAD {
        let mut current = hc_packet(down, base + i, scale);
        while i + 64 < WORDS {
            let next = hc_packet(down, base + i + 64, scale + 4);
            sum = hc_accumulate(sum, current, norm, start + i, shift);
            current = next;
            i += 64;
            scale += 4;
        }
        // Drain the last packet without reading beyond row 259.
        hc_accumulate(sum, current, norm, start + i, shift)
    } else {
        while i < WORDS {
            let packet = hc_packet(down, base + i, scale);
            sum = hc_accumulate(sum, packet, norm, start + i, shift);
            i += 64;
            scale += 4;
        }
        sum
    }
}

// [33,1,1], same bindings and push constant as prefetch_hc_down.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "hc_pipeline"))]
pub fn hc_pipeline(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lo: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] inject: &mut [f32],
) {
    let row = group.x * 8 + sg;
    if row >= 260 {
        return;
    }
    let values = match batch.n {
        2 => subgroup_f_add(hc_packet_lane::<Vec2, true>(down, norm, row, lane, 0))
            .extend(0.)
            .extend(0.),
        3 => subgroup_f_add(hc_packet_lane::<Vec3, true>(down, norm, row, lane, 0)).extend(0.),
        4 => subgroup_f_add(hc_packet_lane::<Vec4, true>(down, norm, row, lane, 0)),
        _ => return,
    };
    save_planar_down(lo, inject, batch.n, row, lane, 0, (values, Vec4::ZERO));
}

#[inline(always)]
fn hc_span(n: u32, sg: u32) -> (u32, u32) {
    let mid = (n + 1) >> 1;
    if sg & 1 == 0 {
        (0, mid)
    } else {
        (mid, n - mid)
    }
}

// [65,1,1]. Two adjacent subgroups share a row, each processing a disjoint
// token interval. Each token retains all 128 steps of its original lane sum.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "hc_split_tokens"))]
pub fn hc_split_tokens(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lo: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] inject: &mut [f32],
) {
    let row = group.x * 4 + (sg >> 1);
    if row >= 260 || batch.n < 2 || batch.n > 4 {
        return;
    }
    let (first, count) = hc_span(batch.n, sg);
    let values = if count == 1 {
        let v = subgroup_f_add(hc_packet_lane::<f32, false>(down, norm, row, lane, first));
        Vec4::new(v, 0., 0., 0.)
    } else {
        subgroup_f_add(hc_packet_lane::<Vec2, false>(down, norm, row, lane, first))
            .extend(0.)
            .extend(0.)
    };
    save_planar_down(lo, inject, count, row, lane, first, (values, Vec4::ZERO));
}

// One lane reads both FP16 scales for one 64-channel step, then the
// subgroup broadcasts each lane's word once in increasing K order.
#[inline(always)]
fn hc_scale(w: &[u32], scale: u32, loaded: u32, step: u32) -> u32 {
    #[cfg(target_arch = "spirv")]
    {
        let _ = (w, scale);
        spirv_std::arch::subgroup_shuffle(loaded, step)
    }
    #[cfg(not(target_arch = "spirv"))]
    {
        let _ = loaded;
        word(w, scale + step)
    }
}

#[inline(always)]
fn hc_lane<T: Tokens>(down: &[u32], norm: &[Vec4], row: u32, lane: u32) -> T {
    const WORDS: u32 = NORM_STRIDE / 4;
    let base = row * WORDS;
    let shift = (lane & 8) << 1;
    let mut sum = T::ZERO;
    let mut tile = 0;
    while tile < WORDS {
        let scale = 260 * WORDS + ((base + tile) >> 4);
        let loaded = word(down, scale + lane);
        let mut step = 0;
        while step < 16 {
            let i = tile + step * 16 + lane;
            let q = base + i;
            let a = word(down, q);
            let b = word(down, q + 16);
            let c = word(down, q + 32);
            let d = word(down, q + 48);
            let da = hc_scale(down, scale, loaded, step);
            let db = hc_scale(down, scale, loaded, step + 1);
            let dc = hc_scale(down, scale, loaded, step + 2);
            let dd = hc_scale(down, scale, loaded, step + 3);
            // Retain the prefetch_hc_down accumulator across all eight tiles.
            sum = sum + T::terms(unpack(a), norm, i, WORDS) * f16_to_f32(da >> shift);
            sum = sum + T::terms(unpack(b), norm, i + 16, WORDS) * f16_to_f32(db >> shift);
            sum = sum + T::terms(unpack(c), norm, i + 32, WORDS) * f16_to_f32(dc >> shift);
            sum = sum + T::terms(unpack(d), norm, i + 48, WORDS) * f16_to_f32(dd >> shift);
            step += 4;
        }
        tile += 256;
    }
    sum
}

#[inline(always)]
fn hc_project(
    row: u32,
    lane: u32,
    n: u32,
    down: &[u32],
    norm: &[Vec4],
    lo: &mut [f32],
    inject: &mut [f32],
) {
    if row >= 260 {
        return;
    }
    let values = match n {
        2 => subgroup_f_add(hc_lane::<Vec2>(down, norm, row, lane))
            .extend(0.)
            .extend(0.),
        3 => subgroup_f_add(hc_lane::<Vec3>(down, norm, row, lane)).extend(0.),
        4 => subgroup_f_add(hc_lane::<Vec4>(down, norm, row, lane)),
        _ => return,
    };
    save_planar_down(lo, inject, n, row, lane, 0, (values, Vec4::ZERO));
}

// [33,1,1]. The last four subgroups have no output row.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "hc_shuffle"))]
pub fn hc_shuffle(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lo: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] inject: &mut [f32],
) {
    hc_project(group.x * 8 + sg, lane, batch.n, down, norm, lo, inject);
}

// [130,1,1]. Same computation, two SIMD16 subgroups per workgroup.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(32), entry_point_name = "hc_small"))]
pub fn hc_small(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lo: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] inject: &mut [f32],
) {
    hc_project(group.x * 2 + sg, lane, batch.n, down, norm, lo, inject);
}

#[inline(always)]
fn supported_wide(p: &Multi, row: u32) -> bool {
    row < p.count && p.n >= 5 && p.n <= 8 && p.cols != 0 && p.cols & 255 == 0
}

// Keep the tail narrow through the dot products and subgroup reduction.
// Zero extension happens only after reduction, just as in soa_q8.
#[inline(always)]
fn wide_values<const FOUR: bool>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
) -> (Vec4, Vec4) {
    match p.n {
        5 => {
            let v = partial::<Batch<f32>, FOUR>(p, w, x, row, lane);
            (
                subgroup_f_add(v.0),
                Vec4::new(subgroup_f_add(v.1), 0., 0., 0.),
            )
        }
        6 => {
            let v = partial::<Batch<Vec2>, FOUR>(p, w, x, row, lane);
            (
                subgroup_f_add(v.0),
                subgroup_f_add(v.1).extend(0.).extend(0.),
            )
        }
        7 => {
            let v = partial::<Batch<Vec3>, FOUR>(p, w, x, row, lane);
            (subgroup_f_add(v.0), subgroup_f_add(v.1).extend(0.))
        }
        _ => {
            let v = partial::<Batch<Vec4>, FOUR>(p, w, x, row, lane);
            (subgroup_f_add(v.0), subgroup_f_add(v.1))
        }
    }
}

// Eight accumulators are live for the widest batch. Fetch two steps
// together to keep register usage below the four-step variant.
#[spirv(compute(threads(128), entry_point_name = "prefetch_wide_q8"))]
pub fn prefetch_wide_q8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let row = group.x * 8 + sg;
    if !supported_wide(p, row) {
        return;
    }
    let values = wide_values::<false>(p, weights, x, row, lane);
    if lane == 0 {
        write_wide(p, y, row, values);
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "prefetch_wide_hc_down"))]
pub fn prefetch_wide_hc_down(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lo: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] inject: &mut [f32],
) {
    let p = hc_shape(batch);
    let row = group.x * 8 + sg;
    if !supported_wide(&p, row) {
        return;
    }
    let values = wide_values::<false>(&p, down, norm, row, lane);
    save_planar_down(lo, inject, p.n, row, lane, 0, values);
}

// One eight-token tile per workgroup. The activation offset is encoded
// in Tile, so both groups keep the original full-matrix scale address.
#[inline(always)]
fn adjacent_tile<const FIRST: u32>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
) -> Batch<Vec4> {
    // A pair of steps consumes 128 columns. Keep the single-step reader
    // for any other valid planar Q8 shape the caller may supply.
    if p.cols & 127 == 0 {
        partial::<Tile<FIRST>, false>(p, w, x, row, lane).0
    } else {
        super::soa::q8::<Tile<FIRST>>(p, w, x, row, lane).0
    }
}

#[inline(always)]
fn adjacent_values(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
    first: u32,
) -> (Vec4, Vec4) {
    let v = if first == 0 {
        adjacent_tile::<0>(p, w, x, row, lane)
    } else {
        adjacent_tile::<8>(p, w, x, row, lane)
    };
    (subgroup_f_add(v.0), subgroup_f_add(v.1))
}

#[spirv(compute(threads(128), entry_point_name = "prefetch_adjacent_q8"))]
pub fn prefetch_adjacent_q8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let row = (group.x >> 1) * 8 + sg;
    if p.n != 16 || row >= p.count {
        return;
    }
    let first = (group.x & 1) * 8;
    let eight = Multi { n: 8, ..*p };
    let values = adjacent_values(&eight, weights, x, row, lane, first);
    if lane == 0 {
        write_wide(&eight, y, row + first * p.y_stride, values);
    }
}

// As in adjacent_hc_down, dispatch 66 groups and no push constants.
#[spirv(compute(threads(128), entry_point_name = "prefetch_adjacent_hc_down"))]
pub fn prefetch_adjacent_hc_down(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lo: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] inject: &mut [f32],
) {
    let p = hc_shape(&HcBatch { n: 8 });
    let row = (group.x >> 1) * 8 + sg;
    if row >= p.count {
        return;
    }
    let first = (group.x & 1) * 8;
    let values = adjacent_values(&p, down, norm, row, lane, first);
    save_planar_down(lo, inject, 8, row, lane, first, values);
}

// One SIMD16 load per row supplies all 16 pairs of FP16 scales for the next
// 1024 columns. No host rearrangement or extra weight descriptor is needed.
const TILE_WORDS: u32 = 256;
const SLM_VECTORS: usize = 4 * TILE_WORDS as usize;

#[inline(always)]
fn scale_pair(w: &[u32], first: u32, delta: u32, lane: u32) -> UVec2 {
    UVec2::new(word(w, first + lane), word(w, first + delta + lane))
}

#[inline(always)]
fn select_scales(w: &[u32], first: u32, delta: u32, loaded: UVec2, j: u32) -> UVec2 {
    #[cfg(target_arch = "spirv")]
    {
        let _ = (w, first, delta);
        spirv_std::arch::subgroup_shuffle(loaded, j)
    }
    #[cfg(not(target_arch = "spirv"))]
    {
        // Emulate the value held by lane j on a host without subgroups.
        let _ = loaded;
        scale_pair(w, first, delta, j)
    }
}

// Avoid converting workgroup pointers into storage-buffer slices.
trait PairSource {
    fn read(&self, i: u32) -> Vec4;
}
impl PairSource for [Vec4] {
    #[inline(always)]
    fn read(&self, i: u32) -> Vec4 {
        super::input(self, i)
    }
}
impl PairSource for [Vec4; SLM_VECTORS] {
    #[inline(always)]
    fn read(&self, i: u32) -> Vec4 {
        unsafe { *self.index_unchecked(i as usize) }
    }
}

trait PairWidth: Tokens {
    const N: u32;
    fn products(w: Vec4, x0: Vec4, x1: Vec4, x2: Vec4, x3: Vec4) -> Self;
    fn reduce(self) -> Vec4;
}
impl PairWidth for Vec2 {
    const N: u32 = 2;
    #[inline(always)]
    fn products(w: Vec4, x0: Vec4, x1: Vec4, _: Vec4, _: Vec4) -> Self {
        Vec2::new(w.dot(x0), w.dot(x1))
    }
    #[inline(always)]
    fn reduce(self) -> Vec4 {
        subgroup_f_add(self).extend(0.).extend(0.)
    }
}
impl PairWidth for Vec3 {
    const N: u32 = 3;
    #[inline(always)]
    fn products(w: Vec4, x0: Vec4, x1: Vec4, x2: Vec4, _: Vec4) -> Self {
        Vec3::new(w.dot(x0), w.dot(x1), w.dot(x2))
    }
    #[inline(always)]
    fn reduce(self) -> Vec4 {
        subgroup_f_add(self).extend(0.)
    }
}
impl PairWidth for Vec4 {
    const N: u32 = 4;
    #[inline(always)]
    fn products(w: Vec4, x0: Vec4, x1: Vec4, x2: Vec4, x3: Vec4) -> Self {
        Vec4::new(w.dot(x0), w.dot(x1), w.dot(x2), w.dot(x3))
    }
    #[inline(always)]
    fn reduce(self) -> Vec4 {
        subgroup_f_add(self)
    }
}

#[inline(always)]
fn pair_step<T: PairWidth, X: PairSource + ?Sized>(
    sums: (T, T),
    q: UVec2,
    d: UVec2,
    shift: u32,
    x: &X,
    i: u32,
    stride: u32,
) -> (T, T) {
    let x0 = x.read(i);
    let x1 = x.read(i + stride);
    let x2 = if T::N >= 3 {
        x.read(i + 2 * stride)
    } else {
        Vec4::ZERO
    };
    let x3 = if T::N == 4 {
        x.read(i + 3 * stride)
    } else {
        Vec4::ZERO
    };
    (
        sums.0 + T::products(unpack(q.x), x0, x1, x2, x3) * f16_to_f32(d.x >> shift),
        sums.1 + T::products(unpack(q.y), x0, x1, x2, x3) * f16_to_f32(d.y >> shift),
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pair_tile<T: PairWidth, X: PairSource + ?Sized>(
    p: &Multi,
    w: &[u32],
    x: &X,
    x_start: u32,
    x_stride: u32,
    row: u32,
    lane: u32,
    tile: u32,
    mut sums: (T, T),
) -> (T, T) {
    let words = p.cols >> 2;
    let base = row * words + tile;
    let first = p.count * words + (base >> 4);
    let delta = words >> 4;
    let loaded = scale_pair(w, first, delta, lane);
    let shift = (lane & 8) << 1;
    let mut j = 0;
    while j < 16 {
        let offset = j * 16 + lane;
        let a = base + offset;
        let b = a + words;
        let q0 = UVec2::new(word(w, a), word(w, b));
        let q1 = UVec2::new(word(w, a + 16), word(w, b + 16));
        let d0 = select_scales(w, first, delta, loaded, j);
        let d1 = select_scales(w, first, delta, loaded, j + 1);
        // Carry both original accumulators across tile boundaries. Never
        // reduce a K partition or add its sum to an earlier partition.
        sums = pair_step(sums, q0, d0, shift, x, x_start + offset, x_stride);
        sums = pair_step(sums, q1, d1, shift, x, x_start + offset + 16, x_stride);
        j += 2;
    }
    sums
}

#[inline(always)]
fn stage_x<T: PairWidth>(
    p: &Multi,
    x: &[Vec4],
    local: &mut [Vec4; SLM_VECTORS],
    thread: u32,
    tile: u32,
) {
    let mut token = 0;
    while token < T::N {
        let src = token * (p.x_stride >> 2) + tile + thread;
        let dst = token * TILE_WORDS + thread;
        unsafe {
            *local.index_unchecked_mut(dst as usize) = super::input(x, src);
            *local.index_unchecked_mut((dst + 128) as usize) = super::input(x, src + 128);
        }
        token += 1;
    }
}

#[inline(always)]
fn store_pair<T: PairWidth>(p: &Multi, y: &mut [f32], row: u32, lane: u32, sums: (T, T)) {
    let left = sums.0.reduce();
    let right = sums.1.reduce();
    if lane == 0 {
        write_row(p, y, row, left);
        write_row(p, y, row + 1, right);
    }
}

#[inline(always)]
fn pair_direct<T: PairWidth>(p: &Multi, w: &[u32], x: &[Vec4], y: &mut [f32], row: u32, lane: u32) {
    let mut sums = (T::ZERO, T::ZERO);
    let mut tile = 0;
    while tile < p.cols >> 2 {
        sums = pair_tile(p, w, x, tile, p.x_stride >> 2, row, lane, tile, sums);
        tile += TILE_WORDS;
    }
    store_pair(p, y, row, lane, sums);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pair_shared<T: PairWidth>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    y: &mut [f32],
    row: u32,
    lane: u32,
    thread: u32,
    local: &mut [Vec4; SLM_VECTORS],
) {
    let mut sums = (T::ZERO, T::ZERO);
    let mut tile = 0;
    while tile < p.cols >> 2 {
        if tile != 0 {
            sync();
        }
        stage_x::<T>(p, x, local, thread, tile);
        sync();
        sums = pair_tile(p, w, local, 0, TILE_WORDS, row, lane, tile, sums);
        tile += TILE_WORDS;
    }
    store_pair(p, y, row, lane, sums);
}

// Every group covers 16 complete rows. This guard must be uniform across
// the workgroup because the SLM variant synchronizes all 128 invocations.
#[inline(always)]
fn full_group(p: &Multi, group: u32) -> bool {
    p.cols != 0 && p.cols & 1023 == 0 && group < p.count / 16
}

#[spirv(compute(threads(128), entry_point_name = "paired_q8"))]
pub fn paired_q8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    if !full_group(p, group.x) {
        return;
    }
    let row = group.x * 16 + 2 * sg;
    match p.n {
        2 => pair_direct::<Vec2>(p, weights, x, y, row, lane),
        3 => pair_direct::<Vec3>(p, weights, x, y, row, lane),
        4 => pair_direct::<Vec4>(p, weights, x, y, row, lane),
        _ => {}
    }
}

#[spirv(compute(threads(128), entry_point_name = "slm_q8"))]
pub fn slm_q8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
    #[spirv(workgroup)] local: &mut [Vec4; SLM_VECTORS],
) {
    if !full_group(p, group.x) {
        return;
    }
    let row = group.x * 16 + 2 * sg;
    let thread = sg * 16 + lane;
    match p.n {
        2 => pair_shared::<Vec2>(p, weights, x, y, row, lane, thread, local),
        3 => pair_shared::<Vec3>(p, weights, x, y, row, lane, thread, local),
        4 => pair_shared::<Vec4>(p, weights, x, y, row, lane, thread, local),
        _ => {}
    }
}

// These six original entries use no workgroup memory or barriers. Map
// each slice of 128 threads to one original workgroup without changing
// the subgroup width, the lane index, or any floating-point operation.
#[inline(always)]
fn mapped_group<const THREADS: u32>(group: UVec3, sg: u32) -> (UVec3, u32) {
    (
        UVec3::new(group.x * (THREADS / 128) + (sg >> 3), group.y, group.z),
        sg & 7,
    )
}

macro_rules! hc_group {
    ($threads:tt, $entry:ident, $name:literal, $base:ident) => {
        #[allow(clippy::too_many_arguments)]
        #[spirv(compute(threads($threads), entry_point_name = $name))]
        pub fn $entry(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(subgroup_id)] sg: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            #[spirv(push_constant)] batch: &HcBatch,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lo: &mut [f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] inject: &mut [f32],
        ) {
            let (g, s) = mapped_group::<$threads>(group, sg);
            $base(g, s, lane, batch, down, norm, lo, inject);
        }
    };
}

macro_rules! dense_group {
    ($threads:tt, $entry:ident, $name:literal, $base:ident) => {
        #[spirv(compute(threads($threads), entry_point_name = $name))]
        pub fn $entry(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(subgroup_id)] sg: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            #[spirv(push_constant)] p: &Multi,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
        ) {
            let (g, s) = mapped_group::<$threads>(group, sg);
            $base(g, s, lane, p, weights, x, y);
        }
    };
}

// For 260 rows dispatch 17, 9 or 5 groups. The original guard skips every
// subgroup after the four injection rows in the final group.
hc_group!(256, hc_pipeline256, "hc_pipeline256", hc_pipeline);
hc_group!(256, hc_direct256, "hc_direct256", prefetch_hc_down);
hc_group!(512, hc_direct512, "hc_direct512", prefetch_hc_down);
hc_group!(1024, hc_direct1024, "hc_direct1024", prefetch_hc_down);
hc_group!(
    256,
    prefetch_wide_hc256,
    "prefetch_wide_hc256",
    prefetch_wide_hc_down
);
hc_group!(
    512,
    prefetch_wide_hc512,
    "prefetch_wide_hc512",
    prefetch_wide_hc_down
);
hc_group!(
    1024,
    prefetch_wide_hc1024,
    "prefetch_wide_hc1024",
    prefetch_wide_hc_down
);
// Each SIMD16 subgroup projects one row, or two rows in the paired path.
dense_group!(256, paired256_q8, "paired256_q8", paired_q8);
dense_group!(512, paired512_q8, "paired512_q8", paired_q8);
dense_group!(1024, paired1024_q8, "paired1024_q8", paired_q8);
dense_group!(256, prefetch4_256_q8, "prefetch4_256_q8", prefetch4_q8);
dense_group!(512, prefetch4_512_q8, "prefetch4_512_q8", prefetch4_q8);
dense_group!(1024, prefetch4_1024_q8, "prefetch4_1024_q8", prefetch4_q8);
dense_group!(
    256,
    prefetch_wide256_q8,
    "prefetch_wide256_q8",
    prefetch_wide_q8
);
dense_group!(
    512,
    prefetch_wide512_q8,
    "prefetch_wide512_q8",
    prefetch_wide_q8
);
dense_group!(
    1024,
    prefetch_wide1024_q8,
    "prefetch_wide1024_q8",
    prefetch_wide_q8
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::soa::q8;

    fn check_mapping<const THREADS: u32>(hc_groups: u32) {
        let subgroups = THREADS / 16;
        for (rows, per_sg, groups) in [
            (260, 1, hc_groups),
            (8192, 1, 8192 / subgroups),
            (2048, 1, 2048 / subgroups),
            (8192, 2, 4096 / subgroups),
            (2048, 2, 1024 / subgroups),
        ] {
            let mut visits = vec![0u8; rows as usize];
            let mut skipped = 0;
            for group in 0..groups {
                for sg in 0..subgroups {
                    let (g, s) = mapped_group::<THREADS>(UVec3::new(group, 0, 0), sg);
                    assert!(s < 8);
                    let first = (g.x * 8 + s) * per_sg;
                    assert_eq!(first, (group * subgroups + sg) * per_sg);
                    for row in first..first + per_sg {
                        if row < rows {
                            visits[row as usize] += 1;
                        } else {
                            skipped += 1;
                        }
                    }
                }
            }
            assert_eq!(skipped, if rows == 260 { subgroups - 4 } else { 0 });
            assert!(visits.iter().all(|&count| count == 1));
        }
    }

    #[test]
    fn groups256_cover_each_dense_row_and_all_hc_injections_once() {
        check_mapping::<256>(17);
    }

    #[test]
    fn groups512_and_1024_cover_each_dense_row_and_all_hc_injections_once() {
        check_mapping::<512>(9);
        check_mapping::<1024>(5);
    }

    #[test]
    fn hc512_and_1024_padded_subgroups_do_not_access_any_buffer() {
        for sg in 4..64 {
            for lane in 0..16 {
                for n in 2..=8 {
                    let batch = HcBatch { n };
                    let g = UVec3::new(4, 0, 0);
                    let h = UVec3::new(8, 0, 0);
                    if n <= 4 {
                        hc_direct1024(g, sg, lane, &batch, &[], &[], &mut [], &mut []);
                        if sg < 32 {
                            hc_direct512(h, sg, lane, &batch, &[], &[], &mut [], &mut []);
                        }
                    } else {
                        prefetch_wide_hc1024(g, sg, lane, &batch, &[], &[], &mut [], &mut []);
                        if sg < 32 {
                            prefetch_wide_hc512(h, sg, lane, &batch, &[], &[], &mut [], &mut []);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hc256_padded_subgroups_do_not_access_any_buffer() {
        let group = UVec3::new(16, 0, 0);
        for sg in 4..16 {
            for lane in 0..16 {
                for n in 2..=4 {
                    let batch = HcBatch { n };
                    hc_pipeline256(group, sg, lane, &batch, &[], &[], &mut [], &mut []);
                    hc_direct256(group, sg, lane, &batch, &[], &[], &mut [], &mut []);
                }
                for n in 5..=8 {
                    let batch = HcBatch { n };
                    prefetch_wide_hc256(group, sg, lane, &batch, &[], &[], &mut [], &mut []);
                }
            }
        }
    }

    #[test]
    fn paired_tiles_preserve_prefetch4_lane_sums() {
        fn check<T: PairWidth, const N: usize>(
            p: &Multi,
            w: &[u32],
            x: &[Vec4],
            bits: impl Fn(T) -> [u32; N],
        ) {
            let mut local = [Vec4::splat(f32::NAN); SLM_VECTORS];
            for row in [0, 14, 16, p.count - 2] {
                for lane in 0..16 {
                    let mut direct = (T::ZERO, T::ZERO);
                    let mut shared = direct;
                    let mut tile = 0;
                    while tile < p.cols / 4 {
                        for thread in 0..128 {
                            stage_x::<T>(p, x, &mut local, thread, tile);
                        }
                        direct = pair_tile(p, w, x, tile, p.x_stride / 4, row, lane, tile, direct);
                        shared = pair_tile(p, w, &local, 0, TILE_WORDS, row, lane, tile, shared);
                        tile += TILE_WORDS;
                    }
                    let left = bits(partial::<T, true>(p, w, x, row, lane));
                    let right = bits(partial::<T, true>(p, w, x, row + 1, lane));
                    assert_eq!((bits(direct.0), bits(direct.1)), (left, right));
                    assert_eq!((bits(shared.0), bits(shared.1)), (left, right));
                }
            }
        }
        let mut seed = 0x282c_b349u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for cols in [2048, 4096] {
            let rows = 32;
            let mut w: Vec<u32> = (0..rows * cols / 4).map(|_| next()).collect();
            for _ in 0..rows * cols / 64 {
                w.push((next() & 0x83ff_83ff) | 0x2400_2000);
            }
            for pad in [0, 64] {
                for n in 2..=4 {
                    let p = Multi {
                        n,
                        cols,
                        count: rows,
                        format: 8,
                        x_stride: cols + pad,
                        y_stride: rows + pad,
                    };
                    assert!(full_group(&p, 1) && !full_group(&p, 2));
                    let len = ((n - 1) * p.x_stride + cols) / 4;
                    let x: Vec<_> = (0..len)
                        .map(|_| {
                            Vec4::from_array(std::array::from_fn(|_| next() as i32 as f32 * 1e-9))
                        })
                        .collect();
                    match n {
                        2 => check(&p, &w, &x, |v: Vec2| v.to_array().map(f32::to_bits)),
                        3 => check(&p, &w, &x, |v: Vec3| v.to_array().map(f32::to_bits)),
                        _ => check(&p, &w, &x, |v: Vec4| v.to_array().map(f32::to_bits)),
                    }
                }
            }
        }
    }

    #[test]
    fn adjacent_pairs_match_two_original_views_including_final_hc_rows() {
        for (count, cols, pad) in [(9, 96, 32), (9, 2048, 64), (17, 4096, 0), (260, 8192, 0)] {
            let p = Multi {
                n: 8,
                count,
                cols,
                format: 8,
                x_stride: cols + pad,
                y_stride: 320,
            };
            let mut w: Vec<_> = (0..count * cols / 4)
                .map(|i| i.wrapping_mul(0xf265_924b))
                .collect();
            for i in 0..(count * cols).div_ceil(64) {
                w.push((i.wrapping_mul(0xab83_ce17) & 0x83ff_83ff) | 0x1400_1800);
            }
            let step = (p.x_stride / 4) as usize;
            let x: Vec<_> = (0..16 * step)
                .map(|i| {
                    Vec4::new(
                        (i / step) as f32 * 0.025,
                        (i % 17) as f32 * -0.0625,
                        (i % 23) as f32 * 0.01,
                        -0.5,
                    )
                })
                .collect();
            for row in [0, 1, count - 5, count - 4, count - 3, count - 2, count - 1] {
                for lane in 0..16 {
                    for (tile, view) in x.chunks_exact(step * 8).enumerate() {
                        let v = if tile == 0 {
                            adjacent_tile::<0>(&p, &w, &x, row, lane)
                        } else {
                            adjacent_tile::<8>(&p, &w, &x, row, lane)
                        };
                        let expected = q8::<Batch<Vec4>>(&p, &w, view, row, lane);
                        assert_eq!(
                            v.0.to_array().map(f32::to_bits),
                            expected.0.to_array().map(f32::to_bits)
                        );
                        assert_eq!(
                            v.1.to_array().map(f32::to_bits),
                            expected.1.to_array().map(f32::to_bits)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn wide_batches_use_only_active_token_rows() {
        let mut seed = 8443u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for (count, cols, pad) in [(9, 256, 64), (17, 4096, 0), (260, 8192, 0)] {
            let mut w: Vec<_> = (0..count * cols / 4).map(|_| next()).collect();
            for _ in 0..count * cols / 64 {
                w.push((next() & 0x83ff_83ff) | 0x1800_1c00);
            }
            let stride = (cols + pad) / 4;
            let x: Vec<_> = (0..7 * stride + cols / 4)
                .map(|_| Vec4::from_array(std::array::from_fn(|_| next() as i32 as f32 * 1e-9)))
                .collect();
            for n in 5..=8 {
                let p = Multi {
                    n,
                    count,
                    cols,
                    format: 8,
                    x_stride: stride * 4,
                    y_stride: 320,
                };
                let x = &x[..((n - 1) * stride + cols / 4) as usize];
                assert!(supported_wide(&p, count - 1));
                assert!(!supported_wide(&p, count));
                assert!(!supported(&p, 0));
                for row in [0, 1, count - 5, count - 4, count - 1] {
                    for lane in 0..16 {
                        let expected: Vec<_> = (0..n)
                            .map(|t| {
                                let offset = (t * stride) as usize;
                                q8::<f32>(&p, &w, &x[offset..], row, lane).to_bits()
                            })
                            .collect();
                        macro_rules! check {
                            ($tail:ty, $values:expr) => {{
                                let values = $values;
                                let pair = partial::<Batch<$tail>, false>(&p, &w, x, row, lane);
                                assert_eq!(pair.0.to_array().map(f32::to_bits), expected[..4]);
                                assert_eq!(values(pair.1).map(f32::to_bits), expected[4..]);
                            }};
                        }
                        match n {
                            5 => check!(f32, |v: f32| [v]),
                            6 => check!(Vec2, |v: Vec2| v.to_array()),
                            7 => check!(Vec3, |v: Vec3| v.to_array()),
                            _ => check!(Vec4, |v: Vec4| v.to_array()),
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packet_and_split_hc_preserve_each_token_lane() {
        let mut seed = 0x2e8f_89a9u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        let mut down: Vec<_> = (0..260 * 2048).map(|_| next()).collect();
        down.extend((0..260 * 128).map(|_| (next() & 0x83ff_83ff) | 0x2400_2000));
        let norm: Vec<_> = (0..4 * 2048)
            .map(|_| Vec4::from_array(std::array::from_fn(|_| next() as i32 as f32 * 1e-9)))
            .collect();
        for n in 2..=4 {
            let p = hc_shape(&HcBatch { n });
            let x = &norm[..n as usize * 2048];
            let mut coverage = vec![0; n as usize * 260];
            for group in 0..65 {
                for sg in 0..8 {
                    let row = group * 4 + (sg >> 1);
                    let (first, count) = hc_span(n, sg);
                    for t in first..first + count {
                        coverage[(t * 260 + row) as usize] += 1;
                    }
                }
            }
            assert!(coverage.iter().all(|&v| v == 1));
            for row in [0, 17, 127, 128, 255, 256, 257, 258, 259] {
                for lane in 0..16 {
                    macro_rules! check {
                        ($ty:ty) => {{
                            let ref_lane = partial::<$ty, true>(&p, &down, x, row, lane);
                            let actual = hc_packet_lane::<$ty, true>(&down, x, row, lane, 0);
                            assert_eq!(
                                actual.to_array().map(f32::to_bits),
                                ref_lane.to_array().map(f32::to_bits)
                            );
                            for sg in 0..2 {
                                let (first, count) = hc_span(n, sg);
                                let actual = if count == 1 {
                                    Vec2::new(
                                        hc_packet_lane::<f32, false>(&down, x, row, lane, first),
                                        0.,
                                    )
                                } else {
                                    hc_packet_lane::<Vec2, false>(&down, x, row, lane, first)
                                };
                                for t in 0..count {
                                    assert_eq!(
                                        actual[t as usize].to_bits(),
                                        ref_lane[(first + t) as usize].to_bits()
                                    );
                                }
                            }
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

    #[test]
    fn hc_shuffle_preserves_all_lane_sums_and_injection_tail() {
        let mut seed = 0x870b_f525u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        let mut w: Vec<u32> = (0..260 * 2048).map(|_| next()).collect();
        w.extend((0..260 * 128).map(|_| (next() & 0x83ff_83ff) | 0x2400_2000));
        let norm: Vec<_> = (0..4 * 2048)
            .map(|_| Vec4::from_array(std::array::from_fn(|_| next() as i32 as f32 * 1e-9)))
            .collect();
        for n in 2..=4 {
            let p = hc_shape(&HcBatch { n });
            let x = &norm[..n as usize * 2048];
            for row in [0, 1, 127, 128, 254, 255, 256, 257, 258, 259] {
                for lane in 0..16 {
                    macro_rules! compare {
                        ($ty:ty) => {{
                            let expected = partial::<$ty, true>(&p, &w, x, row, lane);
                            let actual = hc_lane::<$ty>(&w, x, row, lane);
                            assert_eq!(
                                actual.to_array().map(f32::to_bits),
                                expected.to_array().map(f32::to_bits)
                            );
                        }};
                    }
                    match n {
                        2 => compare!(Vec2),
                        3 => compare!(Vec3),
                        _ => compare!(Vec4),
                    }
                }
            }
        }
        // A padded subgroup must not even read either input.
        for row in 260..264 {
            hc_project(row, 0, 4, &[], &[], &mut [], &mut []);
        }
    }

    #[test]
    fn hc_plane_and_injection_rows_match_the_reference() {
        let mut w: Vec<_> = (0..260 * 2048u32)
            .map(|i| i.wrapping_mul(0x97bf_42b5))
            .collect();
        for i in 0..260 * 128 {
            let d = ::half::f16::from_f32(((i * 73) % 103) as f32 * 1e-5);
            let e = ::half::f16::from_f32(-((i * 41) % 113) as f32 * 1e-5);
            w.push(u32::from(d.to_bits()) | (u32::from(e.to_bits()) << 16));
        }
        let norm: Vec<_> = (0..4 * 2048)
            .map(|i| Vec4::new(1., (i % 17) as f32 * 0.003, -0.75, 0.125))
            .collect();
        for n in 1..=4 {
            let p = hc_shape(&HcBatch { n });
            assert_eq!(
                (p.count, p.cols, p.x_stride, p.y_stride),
                (260, 8192, 8192, 320)
            );
            assert!(supported(&p, 259) && !supported(&p, 260));
            let x = &norm[..n as usize * 2048];
            let mut lo = [f32::NAN; 4 * 320];
            let mut inject = [f32::NAN; 4 * 64];
            for row in [0, 1, 127, 255, 256, 257, 258, 259] {
                let mut sum = Vec4::ZERO;
                for lane in 0..16 {
                    let v = match n {
                        1 => Vec4::new(partial::<f32, true>(&p, &w, x, row, lane), 0., 0., 0.),
                        2 => partial::<Vec2, true>(&p, &w, x, row, lane)
                            .extend(0.)
                            .extend(0.),
                        3 => partial::<Vec3, true>(&p, &w, x, row, lane).extend(0.),
                        _ => partial::<Vec4, true>(&p, &w, x, row, lane),
                    };
                    for t in 0..n as usize {
                        let expected = q8::<f32>(&p, &w, &x[t * 2048..], row, lane);
                        assert_eq!(v[t].to_bits(), expected.to_bits());
                    }
                    sum += v;
                }
                for lane in 0..16 {
                    save_planar_down(&mut lo, &mut inject, n, row, lane, 0, (sum, Vec4::ZERO));
                }
                for t in 0..n as usize {
                    let v = sum[t] * 0.25;
                    if row < 256 {
                        let activated = v / (1. + (-v).exp());
                        assert_eq!(lo[t * 320 + row as usize].to_bits(), activated.to_bits());
                    } else {
                        assert_eq!(inject[t * 64 + row as usize - 256].to_bits(), v.to_bits());
                    }
                }
            }
            assert!(lo[n as usize * 320..].iter().all(|v| v.is_nan()));
            assert!(inject[n as usize * 64..].iter().all(|v| v.is_nan()));
        }
    }

    #[test]
    fn guards_partial_groups_and_incomplete_tiles() {
        let mut p = Multi {
            n: 4,
            count: 9,
            cols: 256,
            format: 8,
            x_stride: 256,
            y_stride: 64,
        };
        assert!(supported(&p, 8));
        assert!(!supported(&p, 9));
        for n in [0, 5, 8, 16] {
            p.n = n;
            assert!(!supported(&p, 0));
        }
        p.n = 1;
        for cols in [0, 32, 64, 128, 320] {
            p.cols = cols;
            assert!(!supported(&p, 0));
        }
    }

    #[test]
    fn both_unrolls_match_all_planar_lanes_bitwise() {
        let mut seed = 0xace5_1289u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for cols in [256, 768, 2048, 4096, 8192] {
            let rows = 9;
            let mut w: Vec<_> = (0..rows * cols / 4).map(|_| next()).collect();
            for _ in 0..rows * cols / 64 {
                let mut scale =
                    || u32::from(::half::f16::from_f32(next() as i32 as f32 * 1e-10).to_bits());
                w.push(scale() | (scale() << 16));
            }
            for pad in [0, 64] {
                let stride = (cols + pad) / 4;
                let x: Vec<_> = (0..3 * stride + cols / 4)
                    .map(|_| Vec4::from_array(std::array::from_fn(|_| next() as i32 as f32 * 1e-9)))
                    .collect();
                for n in 1..=4 {
                    let p = Multi {
                        n,
                        count: rows,
                        cols,
                        format: 8,
                        x_stride: stride * 4,
                        y_stride: 64,
                    };
                    // No backing storage for inactive rows or final padding.
                    let x = &x[..((n - 1) * stride + cols / 4) as usize];
                    for row in 0..rows {
                        for lane in 0..16 {
                            macro_rules! compare {
                                ($ty:ty, $bits:expr) => {{
                                    let bits = $bits;
                                    let expected = bits(q8::<$ty>(&p, &w, x, row, lane));
                                    assert_eq!(
                                        bits(partial::<$ty, false>(&p, &w, x, row, lane)),
                                        expected
                                    );
                                    assert_eq!(
                                        bits(partial::<$ty, true>(&p, &w, x, row, lane)),
                                        expected
                                    );
                                }};
                            }
                            match n {
                                1 => compare!(f32, f32::to_bits),
                                2 => compare!(Vec2, |v: Vec2| v.to_array().map(f32::to_bits)),
                                3 => compare!(Vec3, |v: Vec3| v.to_array().map(f32::to_bits)),
                                _ => compare!(Vec4, |v: Vec4| v.to_array().map(f32::to_bits)),
                            }
                        }
                    }
                }
            }
        }
    }
}
