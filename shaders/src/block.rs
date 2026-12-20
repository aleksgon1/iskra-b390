//! Hyper-connections and feed-forward operations on Arc B390.
//! Most workgroups are 128 threads in eight SIMD16 subgroups.
use super::{
    input,
    multi::{partial, project_wide, write_wide, Multi},
};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{
    arch::{
        subgroup_f_add, subgroup_f_max, subgroup_u_min,
        workgroup_memory_barrier_with_group_sync as sync, IndexUnchecked,
    },
    glam::{UVec2, UVec3, Vec2, Vec3, Vec4},
    spirv,
};

#[inline(always)]
fn load(x: &[f32], i: u32) -> f32 {
    unsafe { *x.index_unchecked(i as usize) }
}

#[inline(always)]
fn store(y: &mut [f32], i: u32, x: f32) {
    unsafe {
        *y.index_unchecked_mut(i as usize) = x;
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// One workgroup normalizes one independent stream of 2048 coordinates.
// Retain the original vector in registers across the sum-of-squares reduction.
#[spirv(compute(threads(128), entry_point_name = "block_norm"))]
pub fn block_norm(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] w: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [Vec4],
    #[spirv(workgroup)] partial: &mut [f32; 8],
) {
    let i = group.x * 512 + sg * 16 + lane;
    let a = input(x, i);
    let b = input(x, i + 128);
    let c = input(x, i + 256);
    let d = input(x, i + 384);
    let sum = subgroup_f_add((a.dot(a) + b.dot(b)) + (c.dot(c) + d.dot(d)));
    if lane == 0 {
        unsafe {
            *partial.index_unchecked_mut(sg as usize) = sum;
        }
    }
    sync();
    let v = if lane < 8 {
        unsafe { *partial.index_unchecked(lane as usize) }
    } else {
        0.0
    };
    let scale = 1.0 / (subgroup_f_add(v) * (1.0 / 2048.0) + 1e-6).sqrt();
    unsafe {
        *y.index_unchecked_mut(i as usize) = a * scale * input(w, i);
        *y.index_unchecked_mut(i as usize + 128) = b * scale * input(w, i + 128);
        *y.index_unchecked_mut(i as usize + 256) = c * scale * input(w, i + 256);
        *y.index_unchecked_mut(i as usize + 384) = d * scale * input(w, i + 384);
    }
}

// The final HC down projection has exactly 256 rows. Decoder layers append
// four injection logits, which bypass SiLU and gate the later residual update.
#[repr(C)]
pub struct Activation {
    with_inject: u32,
}

#[spirv(compute(threads(128), entry_point_name = "block_activate"))]
pub fn block_activate(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] p: &Activation,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lo: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] inject: &mut [f32],
) {
    let x = load(lo, id.x) * 0.25;
    store(lo, id.x, x / (1.0 + (-x).exp()));
    if p.with_inject != 0 && id.x < 4 {
        store(inject, id.x, load(lo, 256 + id.x) * 0.25);
    }
}

#[spirv(compute(threads(128), entry_point_name = "block_mix"))]
pub fn block_mix(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gate: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mixed: &mut [f32],
) {
    let mut i = id.x;
    let mut sum = 0.0;
    while i < 8192 {
        sum += load(norm, i) * sigmoid(load(gate, i));
        i += 2048;
    }
    store(mixed, id.x, sum * 0.25);
}

#[spirv(compute(threads(128), entry_point_name = "block_combine"))]
pub fn block_combine(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] res: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] block: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] inject: &[f32],
) {
    let w = 2.0 * sigmoid(load(inject, id.y));
    let i = id.y * 512 + id.x;
    let v = input(res, i) + input(block, id.x) * w;
    unsafe {
        *res.index_unchecked_mut(i as usize) = v;
    }
}

// Both gates are F32 in the GGUF. Include the single shared-expert gate
// as a final row so it needs no additional dispatch.
#[spirv(compute(threads(128), entry_point_name = "block_router"))]
pub fn block_router(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gate: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] shared: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] logits: &mut [f32],
) {
    route_scores(group.x * 8 + sg, lane, 0, x, gate, shared, logits);
}

// Graph views have a 256-byte alignment, i.e. a 64-float pitch multiple.
// The F32 router and the separate shared gate are common to all tokens.
const LOGIT_STRIDE: u32 = 320;
const ROUTE_STRIDE: u32 = 64;

#[spirv(compute(threads(128), entry_point_name = "block_router_multi"))]
pub fn block_router_multi(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gate: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] shared: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] logits: &mut [f32],
) {
    route_scores(group.x * 8 + sg, lane, group.y, x, gate, shared, logits);
}

// The host only chooses this entry for a verified exact BF16 copy. For a
// single input row group.y is always zero, just like block_router.
#[spirv(compute(threads(128), entry_point_name = "block_bf_router"))]
pub fn block_bf_router(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gate: &[UVec2],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] shared: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] logits: &mut [f32],
) {
    route_scores(group.x * 8 + sg, lane, group.y, x, gate, shared, logits);
}

pub(super) trait RouterWord: Copy {
    fn expand(self) -> Vec4;
}

impl RouterWord for Vec4 {
    #[inline(always)]
    fn expand(self) -> Vec4 {
        self
    }
}

impl RouterWord for UVec2 {
    #[inline(always)]
    fn expand(self) -> Vec4 {
        Vec4::new(
            f32::from_bits(self.x << 16),
            f32::from_bits(self.x & 0xffff0000),
            f32::from_bits(self.y << 16),
            f32::from_bits(self.y & 0xffff0000),
        )
    }
}

#[inline(always)]
pub(super) fn router_weight(gate: &[impl RouterWord], shared: &[Vec4], row: u32, j: u32) -> Vec4 {
    if row == 256 {
        input(shared, j)
    } else {
        unsafe { (*gate.index_unchecked((row * 512 + j) as usize)).expand() }
    }
}

#[inline(always)]
fn route_scores(
    row: u32,
    lane: u32,
    token: u32,
    x: &[Vec4],
    gate: &[impl RouterWord],
    shared: &[Vec4],
    logits: &mut [f32],
) {
    if row <= 256 {
        let mut sum = 0.0;
        let mut j = lane;
        while j < 512 {
            let w = router_weight(gate, shared, row, j);
            sum += w.dot(input(x, token * 512 + j));
            j += 16;
        }
        let sum = subgroup_f_add(sum);
        if lane == 0 {
            store(
                logits,
                token * LOGIT_STRIDE + row,
                if row == 256 { sigmoid(sum) } else { sum },
            );
        }
    }
}

// One SIMD16 subgroup ranks 256 probabilities. Tie-break with the smallest
// expert ID, as on CPU. Lanes 0..7 each retain one winner until the final
// renormalization. The resulting pairs feed moe_gate and moe_down directly.
#[spirv(compute(threads(128), entry_point_name = "block_top8"))]
pub fn block_top8(
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] routes: &mut [u32],
) {
    select8(sg, lane, 0, logits, routes);
}

#[inline(always)]
pub(super) fn select8(sg: u32, lane: u32, token: u32, logits: &[f32], routes: &mut [u32]) -> u32 {
    if sg != 0 {
        return u32::MAX;
    }
    let mut values = [0.0f32; 16];
    let mut peak = -f32::MAX;
    let mut j = 0u32;
    while j < 16 {
        let v = load_score(logits, token * LOGIT_STRIDE + lane + 16 * j);
        peak = peak.max(v);
        unsafe {
            *values.index_unchecked_mut(j as usize) = v;
        }
        j += 1;
    }
    let peak = subgroup_f_max(peak);
    j = 0;
    let mut total = 0.0;
    while j < 16 {
        let v = unsafe { values.index_unchecked_mut(j as usize) };
        *v = (*v - peak).exp();
        total += *v;
        j += 1;
    }
    let total = subgroup_f_add(total);
    j = 0;
    while j < 16 {
        unsafe {
            *values.index_unchecked_mut(j as usize) /= total;
        }
        j += 1;
    }
    let mut winner = 0;
    let mut prob = 0.0;
    let mut k = 0;
    while k < 8 {
        let mut local = -1.0;
        let mut which = 0;
        j = 0;
        while j < 16 {
            let score = unsafe { *values.index_unchecked(j as usize) };
            if score > local {
                local = score;
                which = j;
            }
            j += 1;
        }
        let best = subgroup_f_max(local);
        let idx = lane + 16 * which;
        let chosen = subgroup_u_min(if local == best { idx } else { 256 });
        if idx == chosen {
            unsafe {
                *values.index_unchecked_mut(which as usize) = -1.0;
            }
        }
        if lane == k {
            winner = chosen;
            prob = best;
        }
        k += 1;
    }
    let weight = prob / subgroup_f_add(prob);
    if lane < 8 {
        let i = (token * ROUTE_STRIDE + 2 * lane) as usize;
        unsafe {
            *routes.index_unchecked_mut(i) = winner;
            *routes.index_unchecked_mut(i + 1) = weight.to_bits();
        }
    }
    winner
}

// Same softmax and winner order as select8. Keep the sixteen scores in
// registers even after a winner is retired. Split the local max into
// independent four-element trees. Resolve every tie by the lower expert id.
#[inline(always)]
fn lane_max(x: Vec4) -> f32 {
    x.x.max(x.y).max(x.z.max(x.w))
}

#[inline(always)]
fn lanes4(x: Vec4, best: f32, offset: u32) -> u32 {
    if x.x == best {
        offset
    } else if x.y == best {
        offset + 1
    } else if x.z == best {
        offset + 2
    } else {
        offset + 3
    }
}

#[inline(always)]
fn retire(x: &mut Vec4, index: u32, base: u32) {
    if index == base {
        x.x = -1.;
    }
    if index == base + 1 {
        x.y = -1.;
    }
    if index == base + 2 {
        x.z = -1.;
    }
    if index == base + 3 {
        x.w = -1.;
    }
}

#[inline(always)]
fn choose16(a: Vec4, b: Vec4, c: Vec4, d: Vec4) -> (u32, f32) {
    let ma = lane_max(a);
    let mb = lane_max(b);
    let mc = lane_max(c);
    let md = lane_max(d);
    let local = ma.max(mb).max(mc.max(md));
    let which = if local == ma {
        lanes4(a, local, 0)
    } else if local == mb {
        lanes4(b, local, 4)
    } else if local == mc {
        lanes4(c, local, 8)
    } else {
        lanes4(d, local, 12)
    };
    (which, local)
}

#[inline(always)]
fn load_score(logits: &[f32], offset: u32) -> f32 {
    let v = load(logits, offset);
    // A floating comparison can be dropped under fast math on Arc.
    // Use the IEEE exponent so that NaN/inf cannot poison every lane.
    if (v.to_bits() & 0x7f80_0000) != 0x7f80_0000 {
        v
    } else {
        -f32::MAX
    }
}

#[test]
fn invalid_router_scores_are_masked_before_arithmetic() {
    for bits in [
        0,
        0x8000_0000,
        0x007f_ffff,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7f80_0001,
        0xffc0_1900,
    ] {
        let x = f32::from_bits(bits);
        let expected = if x.is_finite() { x } else { -f32::MAX };
        assert_eq!(load_score(&[x], 0).to_bits(), expected.to_bits());
    }
}

#[inline(always)]
fn four_scores(logits: &[f32], offset: u32) -> Vec4 {
    Vec4::new(
        load_score(logits, offset),
        load_score(logits, offset + 16),
        load_score(logits, offset + 32),
        load_score(logits, offset + 48),
    )
}

#[inline(always)]
fn divide_score(v: Vec4, denom: f32) -> Vec4 {
    Vec4::new(v.x / denom, v.y / denom, v.z / denom, v.w / denom)
}

#[inline(always)]
pub(super) fn select8_regs(lane: u32, token: u32, logits: &[f32], routes: &mut [u32]) {
    let offset = token * LOGIT_STRIDE + lane;
    let mut a = four_scores(logits, offset + 16 * 0);
    let mut b = four_scores(logits, offset + 16 * 4);
    let mut c = four_scores(logits, offset + 16 * 8);
    let mut d = four_scores(logits, offset + 16 * 12);
    let peak = subgroup_f_max(
        lane_max(a)
            .max(lane_max(b))
            .max(lane_max(c).max(lane_max(d))),
    );
    let mut total = 0.;
    macro_rules! exp4 {
        ($x:ident) => {{
            $x.x = ($x.x - peak).exp();
            total += $x.x;
            $x.y = ($x.y - peak).exp();
            total += $x.y;
            $x.z = ($x.z - peak).exp();
            total += $x.z;
            $x.w = ($x.w - peak).exp();
            total += $x.w;
        }};
    }
    exp4!(a);
    exp4!(b);
    exp4!(c);
    exp4!(d);
    let denom = subgroup_f_add(total);
    // Vec4::div(f32) can form a reciprocal. Preserve scalar division.
    a = divide_score(a, denom);
    b = divide_score(b, denom);
    c = divide_score(c, denom);
    d = divide_score(d, denom);
    let mut winner = 0;
    let mut prob = 0.;
    let mut k = 0;
    while k < 8 {
        let (which, local) = choose16(a, b, c, d);
        let best = subgroup_f_max(local);
        let chosen = subgroup_u_min(if local == best {
            lane + 16 * which
        } else {
            256
        });
        if lane == (chosen & 15) {
            retire(&mut a, which, 0);
            retire(&mut b, which, 4);
            retire(&mut c, which, 8);
            retire(&mut d, which, 12);
        }
        if lane == k {
            winner = chosen;
            prob = best;
        }
        k += 1;
    }
    let weight = prob / subgroup_f_add(prob);
    if lane < 8 {
        let i = (token * ROUTE_STRIDE + 2 * lane) as usize;
        unsafe {
            *routes.index_unchecked_mut(i) = winner;
            *routes.index_unchecked_mut(i + 1) = weight.to_bits();
        }
    }
}

#[test]
fn register_max_retains_first_tie_through_eight_removals() {
    for phase in 0..16 {
        for modulus in [1, 2, 3, 7, 16] {
            let mut v = core::array::from_fn::<_, 16, _>(|i| ((phase + i * 5) % modulus) as f32);
            let mut a = Vec4::from_slice(&v);
            let mut b = Vec4::from_slice(&v[4..]);
            let mut c = Vec4::from_slice(&v[8..]);
            let mut d = Vec4::from_slice(&v[12..]);
            for _ in 0..8 {
                let (i, score) = choose16(a, b, c, d);
                let mut top = 0;
                for j in 1..16 {
                    if v[j] > v[top] {
                        top = j;
                    }
                }
                assert_eq!((i, score), (top as u32, v[top]));
                v[top] = -1.;
                retire(&mut a, i, 0);
                retire(&mut b, i, 4);
                retire(&mut c, i, 8);
                retire(&mut d, i, 12);
            }
        }
    }
}

#[spirv(compute(threads(128), entry_point_name = "block_swiglu"))]
pub fn block_swiglu(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[f32],
) {
    let g = load(gate, id.x);
    store(gate, id.x, g / (1.0 + (-g).exp()) * load(up, id.x));
}

#[spirv(compute(threads(128), entry_point_name = "block_sum"))]
pub fn block_sum(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] routed: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] shared: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] logits: &[f32],
) {
    let v = input(routed, id.x) + input(shared, id.x) * load(logits, 256);
    unsafe {
        *routed.index_unchecked_mut(id.x as usize) = v;
    }
}

// Optional single-token fusion path. A residual update immediately followed
// by HC normalization has no other readers. Keep its four updated vectors in
// registers, while also storing the exact residual for the next connection.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "block_combine_norm"))]
pub fn block_combine_norm(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] res: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] block: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] inject: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] w: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] norm: &mut [Vec4],
    #[spirv(workgroup)] partial: &mut [f32; 8],
) {
    let weight = 2.0 * sigmoid(load(inject, group.y * 64 + group.x));
    let j = sg * 16 + lane;
    let wi = group.x * 512 + j;
    let i = wi + group.y * 2048;
    let j = j + group.y * 512;
    let a = input(res, i) + input(block, j) * weight;
    let b = input(res, i + 128) + input(block, j + 128) * weight;
    let c = input(res, i + 256) + input(block, j + 256) * weight;
    let d = input(res, i + 384) + input(block, j + 384) * weight;
    unsafe {
        *res.index_unchecked_mut(i as usize) = a;
        *res.index_unchecked_mut(i as usize + 128) = b;
        *res.index_unchecked_mut(i as usize + 256) = c;
        *res.index_unchecked_mut(i as usize + 384) = d;
    }
    let sum = subgroup_f_add((a.dot(a) + b.dot(b)) + (c.dot(c) + d.dot(d)));
    if lane == 0 {
        unsafe {
            *partial.index_unchecked_mut(sg as usize) = sum;
        }
    }
    sync();
    let v = if lane < 8 {
        unsafe { *partial.index_unchecked(lane as usize) }
    } else {
        0.0
    };
    let scale = 1.0 / (subgroup_f_add(v) * (1.0 / 2048.0) + 1e-6).sqrt();
    unsafe {
        *norm.index_unchecked_mut(i as usize) = a * scale * input(w, wi);
        *norm.index_unchecked_mut(i as usize + 128) = b * scale * input(w, wi + 128);
        *norm.index_unchecked_mut(i as usize + 256) = c * scale * input(w, wi + 256);
        *norm.index_unchecked_mut(i as usize + 384) = d * scale * input(w, wi + 384);
    }
}

#[spirv(compute(threads(128), entry_point_name = "block_hc_down"))]
pub fn block_hc_down(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lo: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] inject: &mut [f32],
) {
    let row = group.x * 8 + sg;
    if row < 260 {
        let x = subgroup_f_add(super::q8(down, norm, row, 8192, lane, 16)) * 0.25;
        if lane == 0 {
            if row < 256 {
                store(lo, row, x / (1.0 + (-x).exp()));
            } else {
                store(inject, row - 256, x);
            }
        }
    }
}

// Process the same coordinate of all four streams in the original order.
// The Q6_K projection needs just one 256-element block per row.
#[spirv(compute(threads(128), entry_point_name = "block_hc_mix"))]
pub fn block_hc_mix(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lo: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] mixed: &mut [f32],
) {
    let row = group.x * 8 + sg;
    let mut i = row;
    let mut sum = 0.0;
    while i < 8192 {
        let gate = subgroup_f_add(super::k6(up, lo, i, 256, lane, 16));
        sum += load(norm, i) * sigmoid(gate);
        i += 2048;
    }
    if lane == 0 {
        store(mixed, row, sum * 0.25);
    }
}

// Group zero selects experts. The remaining 64 groups compute the shared
// SwiGLU branch, which only depends on the original FFN input.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "block_top8_shared"))]
pub fn block_top8_shared(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] routes: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] shared_mid: &mut [f32],
) {
    if group.x == 0 {
        block_top8(sg, lane, logits, routes);
    } else {
        let row = (group.x - 1) * 8 + sg;
        let g = subgroup_f_add(super::q8(gate, x, row, 2048, lane, 16));
        let u = subgroup_f_add(super::q8(up, x, row, 2048, lane, 16));
        if lane == 0 {
            store(shared_mid, row, g / (1.0 + (-g).exp()) * u);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "block_top8_shared_multi"))]
pub fn block_top8_shared_multi(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] routes: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] shared_mid: &mut [f32],
) {
    let token = group.y;
    if group.x == 0 {
        select8(sg, lane, token, logits, routes);
    } else {
        let row = (group.x - 1) * 8 + sg;
        let x0 = token * 512;
        let g = subgroup_f_add(super::speed::q8_pairs(gate, x, row, 2048, lane, x0));
        let u = subgroup_f_add(super::speed::q8_pairs(up, x, row, 2048, lane, x0));
        if lane == 0 {
            store(shared_mid, token * 512 + row, g / (1.0 + (-g).exp()) * u);
        }
    }
}

// Each subgroup owns one output coordinate for both projections. The same
// lane that writes the routed sum then adds the shared contribution.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "block_ffn_down"))]
pub fn block_ffn_down(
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
) {
    let row = group.x * 8 + sg;
    let shared = subgroup_f_add(super::q8(shared_down, shared_mid, row, 512, lane, 16));
    super::moe::moe_down(group, sg, lane, 16, down, routes, mid, out);
    if lane == 0 {
        unsafe {
            *out.index_unchecked_mut(row as usize) += shared * load(logits, 256);
        }
    }
}

// Keep the Q4_K order of moe_down. Only the graph's padded route array
// needs special addressing. Each expert still has a dense 512-value row.
#[inline(always)]
pub(super) fn routed_partial(
    down: &[u32],
    routes: &[u32],
    mid: &[Vec4],
    token: u32,
    row: u32,
    lane: u32,
) -> f32 {
    use super::{f16_to_f32, k_values, word};
    let mut sum = 0.0;
    let mut r = 0;
    while r < 8 {
        let slot = token * 8 + r;
        let expert = word(routes, token * ROUTE_STRIDE + 2 * r);
        let base = (expert * 2048 + row) * 72;
        let mut j = lane;
        while j < 64 {
            let b = base + (j >> 5) * 36;
            let i = slot * 128 + (j >> 3) * 16 + (j & 7);
            let sub = (j >> 3) & 3;
            let dm = word(down, b);
            let d = f16_to_f32(dm);
            let m = f16_to_f32(dm >> 16);
            let q = word(down, b + 4 + (j & 31));
            sum += k_values(down, b, sub * 2, q & 0x0f0f0f0f, d, m).dot(input(mid, i))
                + k_values(down, b, sub * 2 + 1, (q >> 4) & 0x0f0f0f0f, d, m)
                    .dot(input(mid, i + 8));
            j += 16;
        }
        r += 1;
    }
    sum
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "block_ffn_down_multi"))]
pub fn block_ffn_down_multi(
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
) {
    let token = group.y;
    let row = group.x * 8 + sg;
    let shared = subgroup_f_add(super::speed::q8_pairs(
        shared_down,
        shared_mid,
        row,
        512,
        lane,
        token * 128,
    ));
    let sum = subgroup_f_add(routed_partial(down, routes, mid, token, row, lane));
    if lane == 0 {
        let gate = load(logits, token * LOGIT_STRIDE + 256);
        store(out, token * 2048 + row, sum + shared * gate);
    }
}

// MTP verification uses the same subgroup reductions as single-token HC,
// with one component per token and a single unpack of each weight tile.
// Each token's scratch slice is padded to a multiple of 64 floats.
#[repr(C)]
pub struct HcBatch {
    pub(super) n: u32,
}

pub(super) const LO_STRIDE: u32 = 320;
const INJECT_STRIDE: u32 = 64;
pub(super) const NORM_STRIDE: u32 = 8192;
const MIX_STRIDE: u32 = 2048;

#[inline(always)]
fn project_hc(p: &Multi, w: &[u32], x: &[Vec4], row: u32, lane: u32) -> Vec4 {
    match p.n {
        2 => subgroup_f_add(partial::<Vec2>(p, w, x, row, lane))
            .extend(0.0)
            .extend(0.0),
        3 => subgroup_f_add(partial::<Vec3>(p, w, x, row, lane)).extend(0.0),
        _ => subgroup_f_add(partial::<Vec4>(p, w, x, row, lane)),
    }
}

#[inline(always)]
fn save_hc_down(lo: &mut [f32], inject: &mut [f32], token: u32, row: u32, x: f32) {
    if row < 256 {
        store(lo, token * LO_STRIDE + row, x / (1.0 + (-x).exp()));
    } else {
        store(inject, token * INJECT_STRIDE + row - 256, x);
    }
}

// The planar Q8 matrix includes all four injection rows in its scale
// offset. The terminal 256-row HC head has a different layout and kernel.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "planar_hc_down"))]
pub fn planar_hc_down(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lo: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] inject: &mut [f32],
) {
    use super::soa::{q8, Batch};
    let row = group.x * 8 + sg;
    if row >= 260 {
        return;
    }
    let p = Multi {
        n: batch.n,
        count: 260,
        cols: NORM_STRIDE,
        format: 1,
        x_stride: NORM_STRIDE,
        y_stride: LO_STRIDE,
    };
    let (a, b) = match p.n {
        1 => {
            let v = subgroup_f_add(q8::<f32>(&p, down, norm, row, lane));
            if lane == 0 {
                save_hc_down(lo, inject, 0, row, v * 0.25);
            }
            return;
        }
        2 => (
            subgroup_f_add(q8::<Vec2>(&p, down, norm, row, lane))
                .extend(0.)
                .extend(0.),
            Vec4::ZERO,
        ),
        3 => (
            subgroup_f_add(q8::<Vec3>(&p, down, norm, row, lane)).extend(0.),
            Vec4::ZERO,
        ),
        4 => (
            subgroup_f_add(q8::<Vec4>(&p, down, norm, row, lane)),
            Vec4::ZERO,
        ),
        5 => {
            let v = q8::<Batch<f32>>(&p, down, norm, row, lane);
            (
                subgroup_f_add(v.0),
                Vec4::new(subgroup_f_add(v.1), 0., 0., 0.),
            )
        }
        6 => {
            let v = q8::<Batch<Vec2>>(&p, down, norm, row, lane);
            (
                subgroup_f_add(v.0),
                subgroup_f_add(v.1).extend(0.).extend(0.),
            )
        }
        7 => {
            let v = q8::<Batch<Vec3>>(&p, down, norm, row, lane);
            (subgroup_f_add(v.0), subgroup_f_add(v.1).extend(0.))
        }
        8 => {
            let v = q8::<Batch<Vec4>>(&p, down, norm, row, lane);
            (subgroup_f_add(v.0), subgroup_f_add(v.1))
        }
        _ => return,
    };
    // Lanes 0..n each activate and write one reduced token. Scaling is
    // deliberately after the subgroup sum, as in block_hc_down_multi.
    save_planar_down(lo, inject, p.n, row, lane, 0, (a, b));
}

#[inline(always)]
pub(super) fn save_planar_down(
    lo: &mut [f32],
    inject: &mut [f32],
    n: u32,
    row: u32,
    lane: u32,
    first: u32,
    values: (Vec4, Vec4),
) {
    if lane >= n {
        return;
    }
    let v = if lane < 4 { values.0 } else { values.1 };
    let x = match lane & 3 {
        0 => v.x,
        1 => v.y,
        2 => v.z,
        _ => v.w,
    };
    save_hc_down(lo, inject, first + lane, row, x * 0.25);
}

// Adjacent workgroups own the same weight rows for tokens 0..8 and 8..16.
// Tile only offsets the activations. Preserve the existing planar Q8 and
// ordinary Q6_K lane sums and perform both reductions before any stores.
#[inline(always)]
fn hc_tile<const PLANAR: bool>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
    first: u32,
) -> (Vec4, Vec4) {
    use super::{adjacent::Tile, soa::q8};
    let v = if PLANAR {
        if first == 0 {
            q8::<Tile<0>>(p, w, x, row, lane).0
        } else {
            q8::<Tile<8>>(p, w, x, row, lane).0
        }
    } else if first == 0 {
        partial::<Tile<0>>(p, w, x, row, lane).0
    } else {
        partial::<Tile<8>>(p, w, x, row, lane).0
    };
    (v.0, v.1)
}

// Exactly 66 groups. Bind the whole 260-row planar matrix even though
// the four injection rows have a separate output and different stride.
#[spirv(compute(threads(128), entry_point_name = "adjacent_hc_down"))]
pub fn adjacent_hc_down(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lo: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] inject: &mut [f32],
) {
    let row = (group.x >> 1) * 8 + sg;
    if row >= 260 {
        return;
    }
    let first = (group.x & 1) * 8;
    let p = Multi {
        n: 8,
        count: 260,
        cols: NORM_STRIDE,
        format: 1,
        x_stride: NORM_STRIDE,
        y_stride: LO_STRIDE,
    };
    let (a, b) = hc_tile::<true>(&p, down, norm, row, lane, first);
    let values = (subgroup_f_add(a), subgroup_f_add(b));
    save_planar_down(lo, inject, 8, row, lane, first, values);
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "block_hc_down_multi"))]
pub fn block_hc_down_multi(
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
    let n = batch.n;
    if row >= 260 || n < 2 || n > 4 {
        return;
    }
    let p = Multi {
        n,
        count: 260,
        cols: 8192,
        format: 1,
        x_stride: NORM_STRIDE,
        y_stride: LO_STRIDE,
    };
    let x = project_hc(&p, down, norm, row, lane) * 0.25;
    if lane == 0 {
        save_hc_down(lo, inject, 0, row, x.x);
        save_hc_down(lo, inject, 1, row, x.y);
        if n >= 3 {
            save_hc_down(lo, inject, 2, row, x.z);
        }
        if n == 4 {
            save_hc_down(lo, inject, 3, row, x.w);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "block_hc_mix_multi"))]
pub fn block_hc_mix_multi(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lo: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] mixed: &mut [f32],
) {
    let row = group.x * 8 + sg;
    let n = batch.n;
    if n < 2 || n > 4 {
        return;
    }
    let p = Multi {
        n,
        count: 8192,
        cols: 256,
        format: 4,
        x_stride: LO_STRIDE,
        y_stride: MIX_STRIDE,
    };
    let mut sum = Vec4::ZERO;
    let mut i = row;
    while i < NORM_STRIDE {
        let gate = project_hc(&p, up, lo, i, lane);
        sum.x += load(norm, i) * sigmoid(gate.x);
        sum.y += load(norm, i + NORM_STRIDE) * sigmoid(gate.y);
        if n >= 3 {
            sum.z += load(norm, i + 2 * NORM_STRIDE) * sigmoid(gate.z);
        }
        if n == 4 {
            sum.w += load(norm, i + 3 * NORM_STRIDE) * sigmoid(gate.w);
        }
        i += MIX_STRIDE;
    }
    if lane == 0 {
        store(mixed, row, sum.x * 0.25);
        store(mixed, row + MIX_STRIDE, sum.y * 0.25);
        if n >= 3 {
            store(mixed, row + 2 * MIX_STRIDE, sum.z * 0.25);
        }
        if n == 4 {
            store(mixed, row + 3 * MIX_STRIDE, sum.w * 0.25);
        }
    }
}

// After the subgroup reduction, lane t owns token t. All 16 lanes still
// participate in every dot product and in the next stream's reduction.
#[inline(always)]
fn short_mix_add(norm: &[f32], i: u32, lane: u32, gate: Vec4, sum: f32) -> f32 {
    let z = match lane {
        0 => gate.x,
        1 => gate.y,
        2 => gate.z,
        _ => gate.w,
    };
    sum + load(norm, i + lane * NORM_STRIDE) * sigmoid(z)
}

#[inline(always)]
fn short_mix_store(mixed: &mut [f32], row: u32, lane: u32, n: u32, sum: f32) {
    if lane < n {
        store(mixed, row + lane * MIX_STRIDE, sum * 0.25);
    }
}

// Same four bindings, [256, 1, 1] groups and [n] as block_hc_mix_multi.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "short_hc_mix"))]
pub fn short_hc_mix(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lo: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] mixed: &mut [f32],
) {
    let row = group.x * 8 + sg;
    let n = batch.n;
    if row >= MIX_STRIDE || n < 2 || n > 4 {
        return;
    }
    let p = Multi {
        n,
        count: NORM_STRIDE,
        cols: 256,
        format: 4,
        x_stride: LO_STRIDE,
        y_stride: MIX_STRIDE,
    };
    let mut sum = 0.;
    let mut i = row;
    while i < NORM_STRIDE {
        let gate = project_hc(&p, up, lo, i, lane);
        if lane < n {
            sum = short_mix_add(norm, i, lane, gate, sum);
        }
        i += MIX_STRIDE;
    }
    short_mix_store(mixed, row, lane, n, sum);
}

// Exactly one 210-byte Q6_K block per HC row. b is the index of the
// word containing the first halfword. Both sides share the scale at +208.
#[inline(always)]
fn hc_q6_partial<T: super::multi::Tokens, const ODD: bool>(
    up: &[u32],
    lo: &[Vec4],
    b: u32,
    lane: u32,
) -> T {
    use super::{f16_to_f32, speed_multi::q6_terms, word};
    let d = f16_to_f32(word(up, b + 52) >> if ODD { 16 } else { 0 });
    let stride = LO_STRIDE >> 2;
    // Keep the loop-carried accumulator and lane-dependent bound from
    // multi::partial_width. On B390, spelling out two terms sharing d
    // changed the rounding when both 128-element halves were nonzero.
    let mut sum = T::ZERO;
    let mut j = lane;
    while j < 32 {
        let side = j >> 4;
        let i = side * 32 + lane;
        sum = sum + q6_terms::<T, ODD>(up, lo, b, i, stride, lane, side) * d;
        j += 16;
    }
    sum
}

#[inline(always)]
fn hc_q6_mix<const N: u32, const ODD: bool>(
    up: &[u32],
    lo: &[Vec4],
    norm: &[f32],
    row: u32,
    lane: u32,
) -> f32 {
    let mut b = (row * 105) >> 1;
    let mut i = row;
    let mut sum = 0.;
    while i < NORM_STRIDE {
        let gate = match N {
            2 => subgroup_f_add(hc_q6_partial::<Vec2, ODD>(up, lo, b, lane))
                .extend(0.)
                .extend(0.),
            3 => subgroup_f_add(hc_q6_partial::<Vec3, ODD>(up, lo, b, lane)).extend(0.),
            _ => subgroup_f_add(hc_q6_partial::<Vec4, ODD>(up, lo, b, lane)),
        };
        if lane < N {
            sum = short_mix_add(norm, i, lane, gate, sum);
        }
        i += MIX_STRIDE;
        b += MIX_STRIDE * 105 / 2;
    }
    sum
}

// Consecutive streams differ by 2048 rows, preserving the start parity.
#[inline(always)]
fn hc_q6_row<const N: u32>(up: &[u32], lo: &[Vec4], norm: &[f32], row: u32, lane: u32) -> f32 {
    if row & 1 == 0 {
        hc_q6_mix::<N, false>(up, lo, norm, row, lane)
    } else {
        hc_q6_mix::<N, true>(up, lo, norm, row, lane)
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "short_hc_mix_q6"))]
pub fn short_hc_mix_q6(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lo: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] mixed: &mut [f32],
) {
    let row = group.x * 8 + sg;
    if row >= MIX_STRIDE {
        return;
    }
    let sum = match batch.n {
        2 => hc_q6_row::<2>(up, lo, norm, row, lane),
        3 => hc_q6_row::<3>(up, lo, norm, row, lane),
        4 => hc_q6_row::<4>(up, lo, norm, row, lane),
        _ => return,
    };
    short_mix_store(mixed, row, lane, batch.n, sum);
}

// The second dimension selects row parity for every subgroup of the
// workgroup. All threads therefore take the same unaligned-load path.
#[spirv(compute(threads(128), entry_point_name = "even128_mix"))]
pub fn even128_mix(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lo: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] mixed: &mut [f32],
) {
    let row = 2 * (group.x * 8 + sg) + group.y;
    if row >= MIX_STRIDE || group.y >= 2 {
        return;
    }
    let sum = match batch.n {
        2 => hc_q6_row::<2>(up, lo, norm, row, lane),
        3 => hc_q6_row::<3>(up, lo, norm, row, lane),
        4 => hc_q6_row::<4>(up, lo, norm, row, lane),
        _ => return,
    };
    short_mix_store(mixed, row, lane, batch.n, sum);
}

#[spirv(compute(threads(256), entry_point_name = "even256_mix"))]
pub fn even256_mix(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lo: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] mixed: &mut [f32],
) {
    let row = 2 * (group.x * 16 + sg) + group.y;
    if row >= MIX_STRIDE || group.y >= 2 {
        return;
    }
    let sum = match batch.n {
        2 => hc_q6_row::<2>(up, lo, norm, row, lane),
        3 => hc_q6_row::<3>(up, lo, norm, row, lane),
        4 => hc_q6_row::<4>(up, lo, norm, row, lane),
        _ => return,
    };
    short_mix_store(mixed, row, lane, batch.n, sum);
}

// Same [n] and four bindings as even256_mix. Dispatch [32,2,1] only
// when 512 invocations per workgroup are supported.
#[spirv(compute(threads(512), entry_point_name = "even512_mix"))]
pub fn even512_mix(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lo: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] mixed: &mut [f32],
) {
    let row = 2 * (group.x * 32 + sg) + group.y;
    if row >= MIX_STRIDE || group.y >= 2 {
        return;
    }
    let sum = match batch.n {
        2 => hc_q6_row::<2>(up, lo, norm, row, lane),
        3 => hc_q6_row::<3>(up, lo, norm, row, lane),
        4 => hc_q6_row::<4>(up, lo, norm, row, lane),
        _ => return,
    };
    short_mix_store(mixed, row, lane, batch.n, sum);
}

// Batch decodes each Q6_K component once for both vectors. Only active
// tail rows of lo are addressed when the second vector is incomplete.
#[inline(always)]
fn hc_q6_wide_partial<const ODD: bool>(
    up: &[u32],
    lo: &[Vec4],
    b: u32,
    lane: u32,
    n: u32,
) -> (Vec4, Vec4) {
    use super::soa::Batch;
    match n {
        5 => {
            let v = hc_q6_partial::<Batch<f32>, ODD>(up, lo, b, lane);
            (v.0, Vec4::new(v.1, 0., 0., 0.))
        }
        6 => {
            let v = hc_q6_partial::<Batch<Vec2>, ODD>(up, lo, b, lane);
            (v.0, v.1.extend(0.).extend(0.))
        }
        7 => {
            let v = hc_q6_partial::<Batch<Vec3>, ODD>(up, lo, b, lane);
            (v.0, v.1.extend(0.))
        }
        _ => {
            let v = hc_q6_partial::<Batch<Vec4>, ODD>(up, lo, b, lane);
            (v.0, v.1)
        }
    }
}

#[inline(always)]
fn wide_lane_add(norm: &[f32], i: u32, lane: u32, a: Vec4, b: Vec4, sum: f32) -> f32 {
    let gate = if lane < 4 { a } else { b };
    short_mix_add(norm, i + (lane & 4) * NORM_STRIDE, lane & 3, gate, sum)
}

#[inline(always)]
fn hc_q6_wide_mix<const ODD: bool>(
    up: &[u32],
    lo: &[Vec4],
    norm: &[f32],
    row: u32,
    lane: u32,
    n: u32,
) -> f32 {
    let mut b = (row * 105) >> 1;
    let mut i = row;
    let mut sum = 0.;
    while i < NORM_STRIDE {
        let (a, c) = hc_q6_wide_partial::<ODD>(up, lo, b, lane, n);
        // All lanes participate in both reductions. Only lanes 0..n
        // evaluate a sigmoid and read their own normalization stream.
        let a = subgroup_f_add(a);
        let c = subgroup_f_add(c);
        if lane < n {
            sum = wide_lane_add(norm, i, lane, a, c, sum);
        }
        i += MIX_STRIDE;
        b += MIX_STRIDE * 105 / 2;
    }
    sum
}

// [64,2,1], [n], same buffers as block_hc_mix_wide. Every row within a
// workgroup has the same parity, including across the four HC streams.
#[spirv(compute(threads(256), entry_point_name = "even256_mix_wide"))]
pub fn even256_mix_wide(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lo: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] mixed: &mut [f32],
) {
    let row = 2 * (group.x * 16 + sg) + group.y;
    let n = batch.n;
    if row >= MIX_STRIDE || group.y >= 2 || n < 5 || n > 8 {
        return;
    }
    let sum = if group.y == 0 {
        hc_q6_wide_mix::<false>(up, lo, norm, row, lane, n)
    } else {
        hc_q6_wide_mix::<true>(up, lo, norm, row, lane, n)
    };
    short_mix_store(mixed, row, lane, n, sum);
}

// Coalesce 2 or 4 consecutive 256-thread tiles into one workgroup.
// These kernels use independent SIMD16 subgroups, no shared storage
// and no workgroup barriers. Preserve the original tile and subgroup
// indices inside each kernel, including all per-lane FP32 operations.
#[inline(always)]
pub(crate) fn tile256(tile: u32, sg: u32, threads: u32) -> (u32, u32) {
    (tile * (threads / 256) + sg / 16, sg & 15)
}

macro_rules! larger_mix {
    ($entry:ident, $name:literal, $threads:tt, $base:ident) => {
        #[allow(clippy::too_many_arguments)]
        #[spirv(compute(threads($threads), entry_point_name = $name))]
        pub fn $entry(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(subgroup_id)] sg: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            #[spirv(push_constant)] batch: &HcBatch,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] up: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lo: &[Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] norm: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] mixed: &mut [f32],
        ) {
            let (tile, sub) = tile256(group.x, sg, $threads);
            let g = UVec3::new(tile, group.y, group.z);
            $base(g, sub, lane, batch, up, lo, norm, mixed);
        }
    };
}

// Keep parity in y. Dispatch [32,2,1] at 512 threads or [16,2,1] at 1024.
larger_mix!(even512_mix_wide, "even512_mix_wide", 512, even256_mix_wide);
larger_mix!(
    even1024_mix_wide,
    "even1024_mix_wide",
    1024,
    even256_mix_wide
);
larger_mix!(even1024_mix, "even1024_mix", 1024, even256_mix);

#[test]
fn larger_workgroups_preserve_gate_down_and_hc_coordinates() {
    for threads in [512, 1024] {
        let subgroups = threads / 16;
        // One row per subgroup for IQ4, two for down. HC writes
        // one row per subgroup for each of two separate parity grids.
        for rows in [512, 1024] {
            let mut next = 0;
            for group in 0..rows / subgroups {
                for sg in 0..subgroups {
                    let (tile, sub) = tile256(group, sg, threads);
                    assert_eq!((tile, sub), (next / 16, next % 16));
                    next += 1;
                }
            }
            assert_eq!(next, rows);
        }
    }
}

// Wide verification keeps the original four-token path separate. The
// second vector holds only tokens 4..n-1, so its tail needs no backing rows.
#[inline(always)]
fn save_down_wide(lo: &mut [f32], inject: &mut [f32], n: u32, row: u32, a: Vec4, b: Vec4) {
    save_hc_down(lo, inject, 0, row, a.x);
    save_hc_down(lo, inject, 1, row, a.y);
    save_hc_down(lo, inject, 2, row, a.z);
    save_hc_down(lo, inject, 3, row, a.w);
    save_hc_down(lo, inject, 4, row, b.x);
    if n >= 6 {
        save_hc_down(lo, inject, 5, row, b.y);
    }
    if n >= 7 {
        save_hc_down(lo, inject, 6, row, b.z);
    }
    if n == 8 {
        save_hc_down(lo, inject, 7, row, b.w);
    }
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "block_hc_down_wide"))]
pub fn block_hc_down_wide(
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
    let n = batch.n;
    if row >= 260 || n < 5 || n > 8 {
        return;
    }
    let p = Multi {
        n,
        count: 260,
        cols: 8192,
        format: 1,
        x_stride: NORM_STRIDE,
        y_stride: LO_STRIDE,
    };
    let (a, b) = project_wide(&p, down, norm, row, lane);
    if lane == 0 {
        save_down_wide(lo, inject, n, row, a * 0.25, b * 0.25);
    }
}

#[inline(always)]
fn mix_wide(norm: &[f32], i: u32, n: u32, gate: (Vec4, Vec4), sum: (Vec4, Vec4)) -> (Vec4, Vec4) {
    let (u, v) = gate;
    let (mut a, mut b) = sum;
    a.x += load(norm, i) * sigmoid(u.x);
    a.y += load(norm, i + NORM_STRIDE) * sigmoid(u.y);
    a.z += load(norm, i + 2 * NORM_STRIDE) * sigmoid(u.z);
    a.w += load(norm, i + 3 * NORM_STRIDE) * sigmoid(u.w);
    b.x += load(norm, i + 4 * NORM_STRIDE) * sigmoid(v.x);
    if n >= 6 {
        b.y += load(norm, i + 5 * NORM_STRIDE) * sigmoid(v.y);
    }
    if n >= 7 {
        b.z += load(norm, i + 6 * NORM_STRIDE) * sigmoid(v.z);
    }
    if n == 8 {
        b.w += load(norm, i + 7 * NORM_STRIDE) * sigmoid(v.w);
    }
    (a, b)
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "block_hc_mix_wide"))]
pub fn block_hc_mix_wide(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] batch: &HcBatch,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lo: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] mixed: &mut [f32],
) {
    let row = group.x * 8 + sg;
    let n = batch.n;
    if n < 5 || n > 8 {
        return;
    }
    let p = Multi {
        n,
        count: 8192,
        cols: 256,
        format: 4,
        x_stride: LO_STRIDE,
        y_stride: MIX_STRIDE,
    };
    let mut sum = (Vec4::ZERO, Vec4::ZERO);
    let mut i = row;
    while i < NORM_STRIDE {
        let gate = project_wide(&p, up, lo, i, lane);
        sum = mix_wide(norm, i, n, gate, sum);
        i += MIX_STRIDE;
    }
    if lane == 0 {
        write_wide(&p, mixed, row, (sum.0 * 0.25, sum.1 * 0.25));
    }
}

// Exactly 512 groups. Both halves process the same four streams in order.
#[spirv(compute(threads(128), entry_point_name = "adjacent_hc_mix"))]
pub fn adjacent_hc_mix(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lo: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] mixed: &mut [f32],
) {
    let row = (group.x >> 1) * 8 + sg;
    let first = (group.x & 1) * 8;
    let p = Multi {
        n: 8,
        count: NORM_STRIDE,
        cols: 256,
        format: 4,
        x_stride: LO_STRIDE,
        y_stride: MIX_STRIDE,
    };
    let mut sum = (Vec4::ZERO, Vec4::ZERO);
    let mut i = row;
    while i < NORM_STRIDE {
        let (a, b) = hc_tile::<false>(&p, up, lo, i, lane, first);
        let gate = (subgroup_f_add(a), subgroup_f_add(b));
        sum = mix_wide(norm, i + first * NORM_STRIDE, 8, gate, sum);
        i += MIX_STRIDE;
    }
    if lane == 0 {
        write_wide(
            &p,
            mixed,
            row + first * MIX_STRIDE,
            (sum.0 * 0.25, sum.1 * 0.25),
        );
    }
}

#[cfg(test)]
#[test]
fn short_hc_q6_preserves_every_lane_before_reduction() {
    let mut seed = 0xdeed_beefu32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut up = (0..NORM_STRIDE * 105 / 2)
        .map(|_| rand())
        .collect::<Vec<_>>();
    for pair in up.chunks_exact_mut(105) {
        // Distinct, finite scales at both row alignments.
        pair[52] = (pair[52] & 0xffff_0000) | (rand() & 0x83ff) | 0x0c00;
        pair[104] = (pair[104] & 0xffff) | (rand() & 0x83ff_0000) | 0x1000_0000;
    }
    let lo = (0..8 * (LO_STRIDE / 4))
        .map(|_| Vec4::from_array(std::array::from_fn(|_| rand() as i32 as f32 * 1e-11)))
        .collect::<Vec<_>>();
    for n in 2..=8 {
        let p = Multi {
            n,
            count: NORM_STRIDE,
            cols: 256,
            format: 4,
            x_stride: LO_STRIDE,
            y_stride: MIX_STRIDE,
        };
        let x = &lo[..(((n - 1) * LO_STRIDE + 256) / 4) as usize];
        for row in [0, 1, 127, 128, 2046, 2047] {
            let mut b = (row * 105) >> 1;
            for stream in 0..4 {
                let i = row + stream * MIX_STRIDE;
                for lane in 0..16 {
                    macro_rules! compare {
                        ($ty:ty) => {{
                            let expected = partial::<$ty>(&p, &up, x, i, lane);
                            let got = if row & 1 == 0 {
                                hc_q6_partial::<$ty, false>(&up, x, b, lane)
                            } else {
                                hc_q6_partial::<$ty, true>(&up, x, b, lane)
                            };
                            assert_eq!(
                                got.to_array().map(f32::to_bits),
                                expected.to_array().map(f32::to_bits)
                            );
                        }};
                    }
                    match n {
                        2 => compare!(Vec2),
                        3 => compare!(Vec3),
                        4 => compare!(Vec4),
                        _ => {
                            let (a, c) = if row & 1 == 0 {
                                hc_q6_wide_partial::<false>(&up, x, b, lane, n)
                            } else {
                                hc_q6_wide_partial::<true>(&up, x, b, lane, n)
                            };
                            for t in 0..8 {
                                let vector = if t < 4 { a } else { c };
                                let actual = vector[(t & 3) as usize];
                                let expected = if t < n {
                                    let start = (t * LO_STRIDE / 4) as usize;
                                    partial::<f32>(&p, &up, &x[start..], i, lane)
                                } else {
                                    0.
                                };
                                assert_eq!(actual.to_bits(), expected.to_bits());
                            }
                        }
                    }
                }
                b += MIX_STRIDE * 105 / 2;
            }
        }
    }
}

#[cfg(test)]
#[test]
fn short_hc_lane_epilogue_matches_four_stream_order() {
    let norm = (0..4 * NORM_STRIDE)
        .map(|i| ((i * 47 % 317) as f32 - 158.) * 0.023)
        .collect::<Vec<_>>();
    for n in 2..=4 {
        let mut mixed = vec![f32::NAN; (4 * MIX_STRIDE) as usize];
        for row in 0..MIX_STRIDE {
            let mut expected = Vec4::ZERO;
            let mut actual = [0.; 16];
            for stream in 0..4 {
                let i = row + stream * MIX_STRIDE;
                let z = ((i * 101 % 157) as f32 - 78.) * 0.02;
                let gate = Vec4::new(z, -z, z + 0.5, z - 0.25);
                expected.x += norm[i as usize] * sigmoid(gate.x);
                expected.y += norm[(i + NORM_STRIDE) as usize] * sigmoid(gate.y);
                if n >= 3 {
                    expected.z += norm[(i + 2 * NORM_STRIDE) as usize] * sigmoid(gate.z);
                }
                if n == 4 {
                    expected.w += norm[(i + 3 * NORM_STRIDE) as usize] * sigmoid(gate.w);
                }
                for lane in 0..n {
                    let v = &mut actual[lane as usize];
                    *v = short_mix_add(&norm, i, lane, gate, *v);
                }
            }
            for lane in 0..16 {
                short_mix_store(&mut mixed, row, lane, n, actual[lane as usize]);
            }
            for token in 0..n {
                assert_eq!(
                    mixed[(row + token * MIX_STRIDE) as usize].to_bits(),
                    (expected[token as usize] * 0.25).to_bits()
                );
            }
        }
        assert!(mixed[(n * MIX_STRIDE) as usize..]
            .iter()
            .all(|v| v.is_nan()));
    }
}

#[cfg(test)]
#[test]
fn adjacent_hc_tiles_match_two_eight_token_views() {
    use super::soa::{q8, Batch};
    let mut seed = 19461u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for (format, cols, x_stride) in [(1, NORM_STRIDE, NORM_STRIDE), (4, 256, LO_STRIDE)] {
        // Two rows exercise both halfword alignments of the Q6_K scale.
        let p = Multi {
            n: 8,
            count: 2,
            cols,
            format,
            x_stride,
            y_stride: MIX_STRIDE,
        };
        let words = if format == 1 { 4352 } else { 105 };
        let mut w = (0..words).map(|_| rand()).collect::<Vec<_>>();
        if format == 1 {
            w[4096..].fill(0x3000_2700);
        } else {
            w[52] = (w[52] & 0xffff_0000) | 0x2a00;
            w[104] = (w[104] & 0xffff) | 0x2000_0000;
        }
        let x = (0..16 * (x_stride / 4))
            .map(|_| Vec4::from_array(std::array::from_fn(|_| rand() as i32 as f32 * 1e-9)))
            .collect::<Vec<_>>();
        let len = 8 * (x_stride / 4) as usize;
        for (tile, view) in x.chunks_exact(len).enumerate() {
            let first = tile as u32 * 8;
            for row in 0..2 {
                for lane in 0..16 {
                    let ((a, b), expected) = if format == 1 {
                        (
                            hc_tile::<true>(&p, &w, &x, row, lane, first),
                            q8::<Batch<Vec4>>(&p, &w, view, row, lane),
                        )
                    } else {
                        (
                            hc_tile::<false>(&p, &w, &x, row, lane, first),
                            partial::<Batch<Vec4>>(&p, &w, view, row, lane),
                        )
                    };
                    assert_eq!(
                        a.to_array().map(f32::to_bits),
                        expected.0.to_array().map(f32::to_bits)
                    );
                    assert_eq!(
                        b.to_array().map(f32::to_bits),
                        expected.1.to_array().map(f32::to_bits)
                    );
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn hc_batch_strides_and_injection() {
    for n in 1..=8 {
        let mut lo = vec![f32::NAN; 8 * 320];
        let mut inject = vec![f32::NAN; 8 * 64];
        let mut planar_lo = vec![f32::NAN; 16 * 320];
        let mut planar_inject = vec![f32::NAN; 16 * 64];
        for row in 0..260 {
            let v = (row as f32 - 127.) / 64.;
            let a = Vec4::new(v, v + 1., v + 2., v + 3.);
            let b = Vec4::new(v + 4., v + 5., v + 6., v + 7.);
            for lane in 0..16 {
                for first in [0, 8] {
                    save_planar_down(
                        &mut planar_lo,
                        &mut planar_inject,
                        n,
                        row,
                        lane,
                        first,
                        (a * 4., b * 4.),
                    );
                }
            }
            if n >= 5 {
                save_down_wide(&mut lo, &mut inject, n, row, a, b);
            } else {
                for t in 0..n {
                    let v = (row as f32 - 127.) / 64. + t as f32;
                    save_hc_down(&mut lo, &mut inject, t, row, v);
                }
            }
        }
        for (full, view) in [(&planar_lo, &lo), (&planar_inject, &inject)] {
            for (got, expected) in full.iter().zip(view.iter().cycle()) {
                assert_eq!(got.to_bits(), expected.to_bits());
            }
        }
        assert!(lo[n as usize * 320..].iter().all(|v| v.is_nan()));
        assert!(inject[n as usize * 64..].iter().all(|v| v.is_nan()));
        for t in 0..n as usize {
            let l = &lo[t * 320..][..320];
            let g = &inject[t * 64..][..64];
            for row in 0..260 {
                let v = (row as f32 - 127.) / 64. + t as f32;
                if row < 256 {
                    assert_eq!(l[row], v / (1. + (-v).exp()));
                } else {
                    assert_eq!(g[row - 256], v);
                }
            }
            assert!(l[256..].iter().chain(&g[4..]).all(|v| v.is_nan()));
        }
    }
}

#[cfg(test)]
#[test]
fn wide_mix_uses_four_streams_in_order() {
    let norm = (0..8 * 8192)
        .map(|i| (i as f32 - 16000.) / 4096.)
        .collect::<Vec<_>>();
    for n in 5..=8 {
        let mut sum = (Vec4::ZERO, Vec4::ZERO);
        let mut expected = [0.0; 8];
        let mut lanes = [0.0; 8];
        for stream in 0..4 {
            let i = stream * MIX_STRIDE + 2047;
            let g = |t: u32| t as f32 * 0.3 - stream as f32;
            let a = Vec4::new(g(0), g(1), g(2), g(3));
            let b = Vec4::new(g(4), g(5), g(6), g(7));
            sum = mix_wide(&norm, i, n, (a, b), sum);
            for t in 0..n {
                let s = &mut lanes[t as usize];
                *s = wide_lane_add(&norm, i, t, a, b, *s);
                expected[t as usize] += norm[(t * 8192 + i) as usize] * sigmoid(g(t));
            }
        }
        assert_eq!(lanes.map(f32::to_bits), expected.map(f32::to_bits));
        assert_eq!(sum.0.to_array(), expected[..4]);
        assert_eq!(sum.1.to_array(), expected[4..]);
    }
}
