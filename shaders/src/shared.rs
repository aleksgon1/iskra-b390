//! SIMD16 router and shared expert for 2..8 verifier rows. Each subgroup
//! processes the same projection coordinate across all active tokens.
use super::{
    block::{router_weight, RouterWord},
    f16_to_f32, input,
    multi::Tokens,
    signed, word,
};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{
    arch::{subgroup_f_add, workgroup_memory_barrier_with_group_sync as sync, IndexUnchecked},
    glam::{UVec2, UVec3, Vec2, Vec3, Vec4},
    spirv,
};

const X: u32 = 512; // 2048 f32 elements per input, indexed in Vec4s
const LOGITS: u32 = 320; // 256 routed + one shared + graph padding
const MID: u32 = 512;
type Batch = (Vec4, Vec4);

#[repr(C)]
pub struct Width {
    n: u32,
}

// Specialize outside the K loop. No load, even a zero-multiplied one,
// may refer to a token after the final row in the graph's input buffer.
macro_rules! dispatch {
    ($n:expr, $f:ident($($a:expr),*)) => {
        match $n {
            2 => $f::<2>($($a),*),
            3 => $f::<3>($($a),*),
            4 => $f::<4>($($a),*),
            5 => $f::<5>($($a),*),
            6 => $f::<6>($($a),*),
            7 => $f::<7>($($a),*),
            8 => $f::<8>($($a),*),
            _ => return,
        }
    };
}

#[inline(always)]
fn terms<const N: u32>(w: Vec4, x: &[Vec4], j: u32) -> Batch {
    let lo = match N {
        2 => Vec2::terms(w, x, j, X).extend(0.).extend(0.),
        3 => Vec3::terms(w, x, j, X).extend(0.),
        _ => Vec4::terms(w, x, j, X),
    };
    let j = j + 4 * X;
    let hi = match N {
        5 => Vec4::new(w.dot(input(x, j)), 0., 0., 0.),
        6 => Vec2::terms(w, x, j, X).extend(0.).extend(0.),
        7 => Vec3::terms(w, x, j, X).extend(0.),
        8 => Vec4::terms(w, x, j, X),
        _ => Vec4::ZERO,
    };
    (lo, hi)
}

#[inline(always)]
fn router<const N: u32>(
    x: &[Vec4],
    gate: &[impl RouterWord],
    shared: &[Vec4],
    row: u32,
    lane: u32,
) -> Batch {
    let mut sum = (Vec4::ZERO, Vec4::ZERO);
    let mut j = lane;
    while j < X {
        let w = router_weight(gate, shared, row, j);
        let v = terms::<N>(w, x, j);
        sum.0 += v.0;
        sum.1 += v.1;
        j += 16;
    }
    sum
}

// Follow speed::q8_pairs exactly. Keep d separate from the four signed
// values: applying it before the dot would round at different positions.
#[inline(always)]
fn q8(w: &[u32], b: u32, lane: u32) -> (Vec4, f32) {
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
    (
        Vec4::new(signed(q), signed(q >> 8), signed(q >> 16), signed(q >> 24)),
        d,
    )
}

#[inline(always)]
fn gate_up<const N: u32>(
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
) -> (Batch, Batch) {
    let mut g = (Vec4::ZERO, Vec4::ZERO);
    let mut u = (Vec4::ZERO, Vec4::ZERO);
    let mut pair = 0;
    while pair < X / 16 {
        let b = (row * (X / 16) + pair) * 17;
        let (wg, dg) = q8(gate, b, lane);
        let (wu, du) = q8(up, b, lane);
        let j = pair * 16 + lane;
        let tg = terms::<N>(wg, x, j);
        let tu = terms::<N>(wu, x, j);
        g.0 += tg.0 * dg;
        g.1 += tg.1 * dg;
        u.0 += tu.0 * du;
        u.1 += tu.1 * du;
        pair += 1;
    }
    (g, u)
}

// All lanes participate. Once reduced, lane t performs the nonlinear
// operation and store for token t in parallel with the other tokens.
#[inline(always)]
fn reduce(v: Batch, n: u32) -> Batch {
    let lo = subgroup_f_add(v.0);
    let hi = if n > 4 {
        subgroup_f_add(v.1)
    } else {
        Vec4::ZERO
    };
    (lo, hi)
}

#[inline(always)]
fn component(v: Batch, token: u32) -> f32 {
    let a = if token < 4 { v.0 } else { v.1 };
    match token & 3 {
        0 => a.x,
        1 => a.y,
        2 => a.z,
        _ => a.w,
    }
}

// 33 groups, bindings as in block_router_multi. Push one u32 for n.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "shared_router"))]
pub fn shared_router(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Width,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gate: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] shared: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] logits: &mut [f32],
) {
    run_router(group.x * 8 + sg, lane, p, x, gate, shared, logits);
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "shared_bf_router"))]
pub fn shared_bf_router(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Width,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gate: &[UVec2],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] shared: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] logits: &mut [f32],
) {
    run_router(group.x * 8 + sg, lane, p, x, gate, shared, logits);
}

#[inline(always)]
fn run_router(
    row: u32,
    lane: u32,
    p: &Width,
    x: &[Vec4],
    gate: &[impl RouterWord],
    shared: &[Vec4],
    logits: &mut [f32],
) {
    if row > 256 {
        return;
    }
    let sum = dispatch!(p.n, router(x, gate, shared, row, lane));
    let scores = reduce(sum, p.n);
    if lane < p.n {
        let v = component(scores, lane);
        let y = if row == 256 {
            1.0 / (1.0 + (-v).exp())
        } else {
            v
        };
        unsafe {
            *logits.index_unchecked_mut((lane * LOGITS + row) as usize) = y;
        }
    }
}

// 65 groups. Group zero reuses the original top-8 selection with logical
// subgroup zero for each token. Groups 1..64 compute the shared SwiGLU.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "shared_top8"))]
pub fn shared_top8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Width,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] routes: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] shared_mid: &mut [f32],
) {
    if group.x == 0 {
        if p.n >= 2 && p.n <= 8 && sg < p.n {
            super::block::block_top8_shared_multi(
                UVec3::new(0, sg, 0),
                0,
                lane,
                logits,
                routes,
                gate,
                up,
                x,
                shared_mid,
            );
        }
        return;
    }
    shared_swiglu((group.x - 1) * 8 + sg, lane, p, gate, up, x, shared_mid);
}

// Same push constant, strides and bindings as the 128-thread entries.
// The final router group contains only the sigmoid row.
macro_rules! router_grid {
    ($name:ident, $threads:literal, $entry:literal) => {
        #[allow(clippy::too_many_arguments)]
        #[spirv(compute(threads($threads), entry_point_name = $entry))]
        pub fn $name(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(subgroup_id)] sg: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            #[spirv(push_constant)] p: &Width,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gate: &[UVec2],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] shared: &[Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] logits: &mut [f32],
        ) {
            run_router(
                group.x * ($threads / 16) + sg,
                lane,
                p,
                x,
                gate,
                shared,
                logits,
            );
        }
    };
}
macro_rules! gate_grid {
    ($name:ident, $threads:literal, $entry:literal, $regs:literal) => {
        #[allow(clippy::too_many_arguments)]
        #[spirv(compute(threads($threads), entry_point_name = $entry))]
        pub fn $name(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(subgroup_id)] sg: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            #[spirv(push_constant)] p: &Width,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] logits: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] routes: &mut [u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] gate: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] up: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] x: &[Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] shared_mid: &mut [f32],
        ) {
            if group.x == 0 {
                if p.n >= 2 && p.n <= 8 && sg < p.n {
                    if $regs {
                        super::block::select8_regs(lane, sg, logits, routes);
                    } else {
                        super::block::select8(0, lane, sg, logits, routes);
                    }
                }
            } else {
                shared_swiglu(
                    (group.x - 1) * ($threads / 16) + sg,
                    lane,
                    p,
                    gate,
                    up,
                    x,
                    shared_mid,
                );
            }
        }
    };
}
router_grid!(bf256_router, 256, "bf256_router");
router_grid!(bf512_router, 512, "bf512_router");
gate_grid!(shared256_top8, 256, "shared256_top8", false);
gate_grid!(shared512_top8, 512, "shared512_top8", false);
gate_grid!(regs128_top8, 128, "regs128_top8", true);
gate_grid!(regs256_top8, 256, "regs256_top8", true);
gate_grid!(regs512_top8, 512, "regs512_top8", true);
gate_grid!(regs1024_top8, 1024, "regs1024_top8", true);
router_grid!(bf1024_router, 1024, "bf1024_router");

// Same 65 groups, bindings and [n] as shared_top8. For n <= 4 a single
// group can assign every expert to its earliest slot before the gate pass.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "shared_top8_quad"))]
pub fn shared_top8_quad(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Width,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] routes: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] gate: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] up: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] shared_mid: &mut [f32],
    #[spirv(workgroup)] winners: &mut [u32; 32],
) {
    if p.n < 2 || p.n > 4 {
        return;
    }
    if group.x != 0 {
        shared_swiglu((group.x - 1) * 8 + sg, lane, p, gate, up, x, shared_mid);
        return;
    }
    let slot = sg * 8 + lane;
    if sg < p.n {
        let expert = super::block::select8(0, lane, sg, logits, routes);
        if lane < 8 {
            unsafe {
                *winners.index_unchecked_mut(slot as usize) = expert;
            }
        }
    }
    // All 128 invocations of group zero must rendezvous, including idle
    // subgroups. Only local memory is shared here, no SSBO readback.
    sync();
    if sg < p.n && lane < 8 {
        super::moe::iq_quad::prepare_small(winners, p.n, slot, routes);
    }
}

#[inline(always)]
fn shared_swiglu(
    row: u32,
    lane: u32,
    p: &Width,
    gate: &[u32],
    up: &[u32],
    x: &[Vec4],
    shared_mid: &mut [f32],
) {
    let (g, u) = dispatch!(p.n, gate_up(gate, up, x, row, lane));
    let g = reduce(g, p.n);
    let u = reduce(u, p.n);
    if lane < p.n {
        let g = component(g, lane);
        let u = component(u, lane);
        let y = g / (1.0 + (-g).exp()) * u;
        unsafe {
            *shared_mid.index_unchecked_mut((lane * MID + row) as usize) = y;
        }
    }
}

#[cfg(test)]
#[test]
fn exact_bf_router_matches_f32_words_and_batch_lanes() {
    let mut seed = 94213u32;
    let mut bits = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed & 0x807f) | 0x3b00
    };
    let mut packed = Vec::new();
    let mut f32_gate = Vec::new();
    for _ in 0..256 * X {
        let a = [bits(), bits(), bits(), bits()];
        let w = UVec2::new(a[0] | (a[1] << 16), a[2] | (a[3] << 16));
        let v = Vec4::from_array(a.map(|x| f32::from_bits(x << 16)));
        assert_eq!(w.expand(), v);
        packed.push(w);
        f32_gate.push(v);
    }
    let x = (0..8 * X)
        .map(|i| Vec4::splat(i as f32 * 0.0035 - 0.4))
        .collect::<Vec<_>>();
    let shared = &x[..X as usize];
    for row in [0, 1, 127, 255, 256] {
        for j in 0..X {
            assert_eq!(
                router_weight(&packed, shared, row, j),
                router_weight(&f32_gate, shared, row, j)
            );
        }
        for lane in 0..16 {
            for n in 2..=8 {
                let got = dispatch!(n, router(&x, &packed, shared, row, lane));
                let expected = dispatch!(n, router(&x, &f32_gate, shared, row, lane));
                for t in 0..8 {
                    assert_eq!(
                        component(got, t).to_bits(),
                        component(expected, t).to_bits()
                    );
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn rows_match_single_projection_lanes() {
    let mut seed = 42931u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut vectors = |len: u32| {
        (0..len)
            .map(|_| Vec4::from_array(std::array::from_fn(|_| random() as i32 as f32 * 1e-9)))
            .collect::<Vec<_>>()
    };
    let x = vectors(8 * X);
    let router_weights = vectors(256 * X);
    let shared = vectors(X);
    let mut weights = || {
        let mut w = (0..MID * (X / 16) * 17)
            .map(|_| random())
            .collect::<Vec<_>>();
        for pair in w.chunks_exact_mut(17) {
            pair[0] = (pair[0] & 0xffff0000) | 0x1a35;
            pair[8] = (pair[8] & 0xffff) | 0xa1f30000;
        }
        w
    };
    let gate = weights();
    let up = weights();
    for n in 2..=8 {
        for lane in 0..16 {
            for row in [0, 1, 255, 256] {
                let scores = dispatch!(n, router(&x, &router_weights, &shared, row, lane));
                for t in 0..8 {
                    let mut ref_score = 0f32;
                    if t < n {
                        for j in (lane..X).step_by(16) {
                            let w = if row == 256 {
                                shared[j as usize]
                            } else {
                                router_weights[(row * X + j) as usize]
                            };
                            ref_score += w.dot(x[(t * X + j) as usize]);
                        }
                    }
                    assert_eq!(component(scores, t).to_bits(), ref_score.to_bits());
                }
            }
            for row in [0, 7, 511] {
                let (g, u) = dispatch!(n, gate_up(&gate, &up, &x, row, lane));
                for t in 0..8 {
                    for (v, w) in [(g, &gate), (u, &up)] {
                        let expected = if t < n {
                            super::speed::q8_pairs(w, &x, row, 2048, lane, t * X)
                        } else {
                            0.
                        };
                        assert_eq!(component(v, t).to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }
}
