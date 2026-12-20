//! Qwen4 linear-attention decode steps. The host validates all shapes
//! and requests full SIMD16 subgroups for each workgroup. Both persistent
//! buffers use the CPU layout so prefill can hand off without transposition.
use super::{input, word};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{
    arch::{subgroup_f_add, workgroup_memory_barrier_with_group_sync as sync, IndexUnchecked},
    glam::{UVec3, Vec3, Vec4},
    spirv,
};

const D: u32 = 128;
const KH: u32 = 16;
const VH: u32 = 32;
const K: u32 = KH * D;
const V: u32 = VH * D;
const C: u32 = 2 * K + V;
const QKV_STRIDE: u32 = C + 2 * VH; // Q, K, V, decay, beta
const QKVZ_STRIDE: u32 = C + V;
const TX_STRIDE: u32 = 64;
const MAX_CHAIN: u32 = 16; // Conv history slots and compact SSM transaction width.
const HISTORY: u32 = 3 * C; // f32 elements
const STATE: u32 = VH * D * D / 4; // Vec4 elements

#[repr(C)]
pub struct GdnParams {
    eps: f32,
}

#[repr(C)]
pub struct ChainParams {
    n: u32,
}

#[repr(C)]
pub struct ConvChainParams {
    eps: f32,
    n: u32,
}

#[inline(always)]
fn get(a: &[f32], i: u32) -> f32 {
    unsafe { *a.index_unchecked(i as usize) }
}

#[inline(always)]
fn put(a: &mut [f32], i: u32, x: f32) {
    unsafe { *a.index_unchecked_mut(i as usize) = x }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// All 128 invocations of a workgroup must enter together. The second
// subgroup reduction broadcasts the same result to every invocation.
#[inline(always)]
fn head_energy<const S: usize>(
    x: f32,
    sg: u32,
    lane: u32,
    scratch: &mut [f32; S],
    token: u32,
) -> f32 {
    // The barrier orders writes before reads for this token. Distinct
    // ranges keep a faster subgroup from overwriting a prior token's sums.
    let base = token * 8;
    let partial = subgroup_f_add(x * x);
    if lane == 0 {
        unsafe { *scratch.index_unchecked_mut((base + sg) as usize) = partial }
    }
    sync();
    let v = if lane < 8 {
        unsafe { *scratch.index_unchecked((base + lane) as usize) }
    } else {
        0.0
    };
    subgroup_f_add(v)
}

// One workgroup per Q, K or V head. Four-tap depthwise convolution
// consumes only the QKV prefix. Z remains intact until the final gate.
// The extra 64 floats in qkv hold one decay and one beta per V head.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "gdn_conv"))]
pub fn gdn_conv(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_index)] local: u32,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] params: &GdnParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] qkvz: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] history: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] beta_alpha: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] dt_bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] qkv: &mut [f32],
    #[spirv(workgroup)] scratch: &mut [f32; 8],
) {
    convolve(
        group, local, sg, lane, params, qkvz, weights, history, beta_alpha, dt_bias, a, qkv,
        scratch, 0, 0,
    );
}

// The verifier provides two slot numbers in 0..16 for this token. The
// input slot can be reused in place: each lane owns one entire channel.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "gdn_conv_tx"))]
pub fn gdn_conv_tx(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_index)] local: u32,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] params: &GdnParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] qkvz: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] history: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] beta_alpha: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] dt_bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] qkv: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] slots: &[u32],
    #[spirv(workgroup)] scratch: &mut [f32; 8],
) {
    let prev = word(slots, 0);
    let next = word(slots, 1);
    if prev < MAX_CHAIN && next < MAX_CHAIN {
        convolve(
            group, local, sg, lane, params, qkvz, weights, history, beta_alpha, dt_bias, a, qkv,
            scratch, prev, next,
        );
    }
}

// Each invocation owns a channel for all tokens. Load the committed
// window and the four coefficients once, even when slot zero is reused.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "gdn_conv_chain"))]
pub fn gdn_conv_chain(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_index)] local: u32,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] params: &ConvChainParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] qkvz: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] history: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] beta_alpha: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] dt_bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] qkv: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] slots: &[u32],
    #[spirv(workgroup)] scratch: &mut [f32; 128],
) {
    let prev = word(slots, 0);
    if prev >= MAX_CHAIN || params.n < 2 || params.n > MAX_CHAIN {
        return;
    }
    let i = group.x * D + local;
    let w = input(weights, i);
    let mut window = load_window(history, prev, i);
    let mut t = 0;
    while t < params.n {
        // prev[t] is next[t-1]. Keep that window live across iterations.
        let next = word(slots, t * TX_STRIDE + 1);
        if next >= MAX_CHAIN {
            return;
        }
        window = conv_update(
            group.x, local, sg, lane, params.eps, qkvz, w, history, beta_alpha, dt_bias, a, qkv,
            scratch, t, next, window,
        );
        t += 1;
    }
}

#[inline(always)]
fn load_window(history: &[f32], prev: u32, i: u32) -> Vec3 {
    let src = prev * HISTORY + 3 * i;
    Vec3::new(
        get(history, src),
        get(history, src + 1),
        get(history, src + 2),
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn convolve(
    group: UVec3,
    local: u32,
    sg: u32,
    lane: u32,
    params: &GdnParams,
    qkvz: &[f32],
    weights: &[Vec4],
    history: &mut [f32],
    beta_alpha: &[f32],
    dt_bias: &[f32],
    a: &[f32],
    qkv: &mut [f32],
    scratch: &mut [f32; 8],
    prev: u32,
    next: u32,
) {
    let i = group.x * D + local;
    let window = load_window(history, prev, i);
    conv_update(
        group.x,
        local,
        sg,
        lane,
        params.eps,
        qkvz,
        input(weights, i),
        history,
        beta_alpha,
        dt_bias,
        a,
        qkv,
        scratch,
        0,
        next,
        window,
    );
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn conv_update<const S: usize>(
    head: u32,
    local: u32,
    sg: u32,
    lane: u32,
    eps: f32,
    qkvz: &[f32],
    w: Vec4,
    history: &mut [f32],
    beta_alpha: &[f32],
    dt_bias: &[f32],
    a: &[f32],
    qkv: &mut [f32],
    scratch: &mut [f32; S],
    token: u32,
    next: u32,
    window: Vec3,
) -> Vec3 {
    let i = head * D + local;
    let x = get(qkvz, token * QKVZ_STRIDE + i);
    let dst = next * HISTORY + 3 * i;
    let dot = window.x * w.x + window.y * w.y + window.z * w.z + x * w.w;
    put(history, dst, window.y);
    put(history, dst + 1, window.z);
    put(history, dst + 2, x);

    let out = token * QKV_STRIDE;
    let mut v = dot / (1.0 + (-dot).exp());
    if head < 2 * KH {
        // Q and K use L2, not RMS. Only Q has the extra 1/sqrt(D).
        let ss = head_energy(v, sg, lane, scratch, token);
        let mut inv = 1.0 / (ss + eps).sqrt();
        if head < KH {
            inv *= 1.0 / (D as f32).sqrt();
        }
        v *= inv;
    } else if local == 0 {
        let h = head - 2 * KH;
        let ba = token * (2 * VH) + h;
        let dt = get(beta_alpha, ba + VH) + get(dt_bias, h);
        let sp = if dt > 20.0 { dt } else { (1.0 + dt.exp()).ln() };
        put(qkv, out + C + h, (sp * get(a, h)).exp());
        put(qkv, out + C + VH + h, sigmoid(get(beta_alpha, ba)));
    }
    put(qkv, out + i, v);
    Vec3::new(window.y, window.z, x)
}

// Each SIMD16 subgroup owns one row of S[head, value, key]. Two
// coalesced vec4 loads per lane keep the decayed row in registers until
// both the rank-one update and output projection have consumed it.
#[spirv(compute(threads(128), entry_point_name = "gdn_step"))]
pub fn gdn_step(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] qkv: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] scalars: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] state: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] core: &mut [f32],
) {
    step(group, sg, lane, qkv, scalars, state, core, 0, 0);
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "gdn_step_tx"))]
pub fn gdn_step_tx(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] qkv: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] scalars: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] state: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] core: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] slots: &[u32],
) {
    let prev = word(slots, 0);
    let next = word(slots, 1);
    if prev < 8 && next < 8 {
        step(group, sg, lane, qkv, scalars, state, core, prev, next);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn step(
    group: UVec3,
    sg: u32,
    lane: u32,
    qkv: &[Vec4],
    scalars: &[f32],
    state: &mut [Vec4],
    core: &mut [f32],
    prev: u32,
    next: u32,
) {
    let row = group.x * 8 + sg;
    let j = row * (D / 4) + lane;
    let src = prev * STATE + j;
    let s0 = input(state, src);
    let s1 = input(state, src + 16);
    update::<false>(qkv, scalars, state, core, row, lane, 0, next, s0, s1);
}

// Each lane owns the same eight state elements for the entire transaction.
// Read the committed slot once, carry both vectors across iterations and
// retain every intermediate state, since any prefix may be accepted.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "gdn_step_chain"))]
pub fn gdn_step_chain(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] params: &ChainParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] qkv: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] scalars: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] state: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] core: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] slots: &[u32],
) {
    let prev = word(slots, 0);
    if prev >= 8 || params.n < 2 || params.n > 8 {
        return;
    }
    let row = group.x * 8 + sg;
    let src = prev * STATE + row * (D / 4) + lane;
    let mut s0 = input(state, src);
    let mut s1 = input(state, src + 16);
    let mut t = 0;
    while t < params.n {
        // For t>0 the host sets prev[t] to next[t-1], already in s0/s1.
        let next = word(slots, t * TX_STRIDE + 1);
        if next >= 8 {
            return;
        }
        (s0, s1) = update::<false>(qkv, scalars, state, core, row, lane, t, next, s0, s1);
        t += 1;
    }
}

// (source slot, first QKV row, exclusive end). A partial acceptance replays
// rows 1..=best from the state immediately after the selected input token.
#[inline(always)]
fn compact_range(n: u32, slots: &[u32]) -> (u32, u32, u32) {
    if n == 0 {
        let best = word(slots, 1);
        if best > 0 && best <= MAX_CHAIN - 2 {
            return (0, 1, best + 1);
        }
    } else if n <= MAX_CHAIN {
        return (word(slots, 0).min(1), 0, n);
    }
    (0, 0, 0)
}

#[inline(always)]
fn compact_slot(t: u32, end: u32) -> u32 {
    if t == 0 {
        0
    } else if t + 1 == end {
        1
    } else {
        2 // Carry this intermediate row in registers only.
    }
}

// Retain only the first and last snapshots. A replay never touches slot 0.
// As in the full chain, a lane owns both vectors for the entire transaction.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "gdn_step_compact"))]
pub fn gdn_step_compact(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] params: &ChainParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] qkv: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] scalars: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] state: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] core: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] slots: &[u32],
) {
    let (prev, mut t, end) = compact_range(params.n, slots);
    if end == 0 {
        return;
    }
    let row = group.x * 8 + sg;
    let src = prev * STATE + row * (D / 4) + lane;
    let mut s0 = input(state, src);
    let mut s1 = input(state, src + 16);
    while t < end {
        let next = compact_slot(t, end);
        (s0, s1) = update::<true>(qkv, scalars, state, core, row, lane, t, next, s0, s1);
        t += 1;
    }
}

// No workgroup storage or barriers are used by the compact update. Reuse
// the same per-lane function and both subgroup sums at every group size.
#[inline(always)]
fn compact_group<const THREADS: u32>(group: UVec3, sg: u32) -> (UVec3, u32) {
    (
        UVec3::new(group.x * (THREADS / 128) + (sg >> 3), group.y, group.z),
        sg & 7,
    )
}

macro_rules! compact_entry {
    ($threads:tt, $entry:ident, $name:literal) => {
        #[allow(clippy::too_many_arguments)]
        #[spirv(compute(threads($threads), entry_point_name = $name))]
        pub fn $entry(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(subgroup_id)] sg: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            #[spirv(push_constant)] params: &ChainParams,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] qkv: &[Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] scalars: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] state: &mut [Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] core: &mut [f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] slots: &[u32],
        ) {
            let (g, s) = compact_group::<$threads>(group, sg);
            gdn_step_compact(g, s, lane, params, qkv, scalars, state, core, slots);
        }
    };
}

// Dispatch [256,1,1], [128,1,1] or [64,1,1] for 4096 state rows.
compact_entry!(256, gdn_step_compact256, "gdn_step_compact256");
compact_entry!(512, gdn_step_compact512, "gdn_step_compact512");
compact_entry!(1024, gdn_step_compact1024, "gdn_step_compact1024");

#[cfg(test)]
#[test]
fn larger_compact_groups_preserve_each_state_row_and_lane() {
    fn check<const THREADS: u32>(groups: u32) {
        let mut next = 0;
        for x in 0..groups {
            for sg in 0..THREADS / 16 {
                let (group, local) = compact_group::<THREADS>(UVec3::new(x, 0, 0), sg);
                let row = group.x * 8 + local;
                assert!(local < 8);
                assert_eq!(next, row);
                for lane in 0..16 {
                    let first = row * (D / 4) + lane;
                    assert_eq!(first, next * 32 + lane);
                    assert!(first + 16 < STATE);
                }
                next += 1;
            }
        }
        assert_eq!(next, V);
    }
    check::<256>(256);
    check::<512>(128);
    check::<1024>(64);
}

// Use the same arithmetic for serial and chained decode. All input and
// output offsets below count scalars except for qkv and state (Vec4).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn update<const COMPACT: bool>(
    qkv: &[Vec4],
    scalars: &[f32],
    state: &mut [Vec4],
    core: &mut [f32],
    row: u32,
    lane: u32,
    token: u32,
    next: u32,
    old0: Vec4,
    old1: Vec4,
) -> (Vec4, Vec4) {
    let h = row / D;
    let off = token * QKV_STRIDE;
    let i = off / 4 + (h % KH) * (D / 4) + lane;
    let g = get(scalars, off + C + h);
    let beta = get(scalars, off + C + VH + h);
    let v = get(scalars, off + 2 * K + row);
    let k0 = input(qkv, K / 4 + i);
    let k1 = input(qkv, K / 4 + i + 16);
    let s0 = old0 * g;
    let s1 = old1 * g;
    let pred = subgroup_f_add(s0.dot(k0) + s1.dot(k1));
    let delta = (v - pred) * beta;
    let next0 = s0 + k0 * delta;
    let next1 = s1 + k1 * delta;
    if !COMPACT || next < 2 {
        let dst = next * STATE + row * (D / 4) + lane;
        unsafe {
            *state.index_unchecked_mut(dst as usize) = next0;
            *state.index_unchecked_mut((dst + 16) as usize) = next1;
        }
    }
    let y = subgroup_f_add(next0.dot(input(qkv, i)) + next1.dot(input(qkv, i + 16)));
    if lane == 0 {
        put(core, token * V + row, y);
    }
    (next0, next1)
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "gdn_norm"))]
pub fn gdn_norm(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_index)] local: u32,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] params: &GdnParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] core: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] qkvz: &[f32],
    #[spirv(workgroup)] scratch: &mut [f32; 8],
) {
    normalize(
        group.x, 0, local, sg, lane, params, core, norm, qkvz, scratch,
    );
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "gdn_norm_multi"))]
pub fn gdn_norm_multi(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_index)] local: u32,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] params: &GdnParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] core: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] qkvz: &[f32],
    #[spirv(workgroup)] scratch: &mut [f32; 8],
) {
    normalize(
        group.x, group.y, local, sg, lane, params, core, norm, qkvz, scratch,
    );
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn normalize(
    head: u32,
    token: u32,
    local: u32,
    sg: u32,
    lane: u32,
    params: &GdnParams,
    core: &mut [f32],
    norm: &[f32],
    qkvz: &[f32],
    scratch: &mut [f32; 8],
) {
    let row = head * D + local;
    let i = token * V + row;
    let x = get(core, i);
    let ss = head_energy(x, sg, lane, scratch, 0);
    let inv = 1.0 / (ss / D as f32 + params.eps).sqrt();
    let y = x * inv * get(norm, local) * sigmoid(get(qkvz, token * QKVZ_STRIDE + C + row));
    put(core, i, y);
}

#[cfg(test)]
#[test]
fn compact_snapshots_and_replay_cover_every_prefix() {
    for n in 1..=16 {
        for prev in 0..16 {
            assert_eq!(compact_range(n, &[prev, 0]), (prev.min(1), 0, n));
        }
        assert_eq!(compact_slot(0, n), 0);
        for t in 1..n {
            assert_eq!(compact_slot(t, n), if t + 1 == n { 1 } else { 2 });
        }
        for best in 1..n - 1 {
            let (src, first, end) = compact_range(0, &[n - 1, best]);
            assert_eq!((src, first, end), (0, 1, best + 1));
            for t in first..end {
                assert_eq!(compact_slot(t, end), if t == best { 1 } else { 2 });
            }
        }
    }
    assert_eq!(compact_range(0, &[0, 0]), (0, 0, 0));
    assert_eq!(compact_range(0, &[1, 15]), (0, 0, 0));
    assert_eq!(compact_range(17, &[1, 0]), (0, 0, 0));
}

// V heads do not need subgroup instructions, so both entry points can run
// directly on the host. Compare every rollback slot, including in-place
// first steps and an initially committed slot overwritten by the last step.
#[cfg(test)]
#[test]
fn conv_chain_retains_each_prefix() {
    let weights = vec![Vec4::new(-0.75, 0.5, 0.25, -0.125); C as usize];
    let bias = [0.5; VH as usize];
    let a = [-0.25; VH as usize];
    let qkvz: Vec<_> = (0..16 * QKVZ_STRIDE)
        .map(|i| (i % 73) as f32 / 16.)
        .collect();
    let ba: Vec<_> = (0..16 * 2 * VH).map(|i| (i % 49) as f32 - 12.).collect();
    let mut slots = [u32::MAX; 16 * TX_STRIDE as usize];
    let eps = 1e-6;
    let group = UVec3::new(2 * KH + VH - 1, 0, 0);
    for n in 2..=16 {
        // A shorter batch may follow a fully accepted 16-row batch.
        for prev in [0, n - 1, 15] {
            for t in 0..n {
                let offset = (t * TX_STRIDE) as usize;
                slots[offset] = if t == 0 { prev } else { t - 1 };
                slots[offset + 1] = t;
            }
            let mut history = vec![0.; (16 * HISTORY) as usize];
            let mut out = vec![0.; (n * QKV_STRIDE) as usize];
            for local in [0, D - 1] {
                let src = (prev * HISTORY + 3 * (group.x * D + local)) as usize;
                history[src..src + 3].copy_from_slice(&[1.0, -2.0, 3.0]);
            }
            let mut serial = history.clone();
            let mut expected = out.clone();
            for local in [0, D - 1] {
                gdn_conv_chain(
                    group,
                    local,
                    local / 16,
                    local % 16,
                    &ConvChainParams { eps, n },
                    &qkvz,
                    &weights,
                    &mut history,
                    &ba,
                    &bias,
                    &a,
                    &mut out,
                    &slots,
                    &mut [0.; 128],
                );
                for t in 0..n {
                    let channel = group.x * D + local;
                    assert_eq!(
                        history[(t * HISTORY + 3 * channel + 2) as usize],
                        qkvz[(t * QKVZ_STRIDE + channel) as usize],
                        "channel={channel} t={t} n={n} prev={prev}"
                    );
                    gdn_conv_tx(
                        group,
                        local,
                        local / 16,
                        local % 16,
                        &GdnParams { eps },
                        &qkvz[(t * QKVZ_STRIDE) as usize..],
                        &weights,
                        &mut serial,
                        &ba[(t * 2 * VH) as usize..],
                        &bias,
                        &a,
                        &mut expected[(t * QKV_STRIDE) as usize..],
                        &slots[(t * TX_STRIDE) as usize..],
                        &mut [0.; 8],
                    );
                }
            }
            assert!(out == expected, "output n={n} prev={prev}");
            assert!(history == serial, "history n={n} prev={prev}");
        }
    }
}
