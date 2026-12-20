//! Qwen4 per-layer embedding gate and dilated convolution for one token.
use super::{input, word};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{
    arch::{subgroup_f_add, workgroup_memory_barrier_with_group_sync as sync, IndexUnchecked},
    glam::{UVec3, Vec4},
    spirv,
};

// Key and query have already passed through the same grouped RMSNorm as
// the hyper-connections. A single value vector feeds all four stream gates.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "ple_gate"))]
pub fn ple_gate(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] key: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] query: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] value: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] gated: &mut [Vec4],
    #[spirv(workgroup)] partial: &mut [f32; 8],
) {
    let base = group.x * 512;
    let thread = sg * 16 + lane;
    let mut dot = 0.0;
    let mut j = thread;
    while j < 512 {
        dot += input(key, base + j).dot(input(query, base + j));
        j += 128;
    }
    let dot = subgroup_f_add(dot);
    if lane == 0 {
        unsafe {
            *partial.index_unchecked_mut(sg as usize) = dot;
        }
    }
    sync();
    let v = if lane < 8 {
        unsafe { *partial.index_unchecked(lane as usize) }
    } else {
        0.0
    };
    let score = subgroup_f_add(v) / 2048.0f32.sqrt();
    let mag = score.abs().max(1e-6).sqrt();
    let signed = f32::from_bits(mag.to_bits() | (score.to_bits() & 0x8000_0000));
    let gate = 1.0 / (1.0 + (-signed).exp());
    j = thread;
    while j < 512 {
        unsafe {
            *gated.index_unchecked_mut((base + j) as usize) = input(value, j) * gate;
        }
        j += 128;
    }
}

#[inline(always)]
fn load(x: &[f32], i: u32) -> f32 {
    unsafe { *x.index_unchecked(i as usize) }
}

const RING: u32 = 16;

// Each invocation owns one channel. The ring accommodates a full verifier
// batch, but the convolution still needs exactly nine prior rows. A handoff
// may leave all other slots dirty, including those before session start.
#[spirv(compute(threads(128), entry_point_name = "ple_conv"))]
pub fn ple_conv(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] res: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gated: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] taps: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] history: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] position: &[u32],
) {
    let pos = word(position, 0);
    let c = id.x;
    let dst = (pos % RING) * 8192 + c;
    let w = input(taps, c);
    let mut sum = 0.0;
    if pos >= 9 {
        sum += w.x * load(history, ((pos - 9) % RING) * 8192 + c);
    }
    if pos >= 6 {
        sum += w.y * load(history, ((pos - 6) % RING) * 8192 + c);
    }
    if pos >= 3 {
        sum += w.z * load(history, ((pos - 3) % RING) * 8192 + c);
    }
    let now = load(norm, c);
    sum += w.w * now;
    let act = sum / (1.0 + (-sum).exp());
    unsafe {
        *history.index_unchecked_mut(dst as usize) = now;
        *res.index_unchecked_mut(c as usize) += load(gated, c) + act;
    }
}

#[cfg(test)]
#[test]
fn causal_ring_matches_dilated_history() {
    let mut history = vec![f32::NAN; 16 * 8192];
    let weights = [Vec4::new(0.17, 0.31, -0.09, -0.27)];
    // Reuse dirty backing storage for a second, shorter session.
    for len in [49u32, 12] {
        let mut rows = Vec::new();
        for pos in 0..len {
            let mut res = [-0.35];
            let now = (pos as f32 - 9.0) * 0.27;
            let before: [u32; 16] = core::array::from_fn(|i| history[i * 8192].to_bits());
            ple_conv(
                UVec3::ZERO,
                &mut res,
                &[0.21],
                &[now],
                &weights,
                &mut history,
                &[pos],
            );
            rows.push(now);
            let mut sum = 0.0;
            for (tap, delay) in weights[0].to_array().into_iter().zip([9, 6, 3, 0]) {
                if let Some(i) = pos.checked_sub(delay) {
                    sum += tap * rows[i as usize];
                }
            }
            let reference = -0.35 + (0.21 + sum / (1.0 + (-sum).exp()));
            assert!((res[0] - reference).abs() < 1e-6, "position {pos}");
            for (slot, bits) in before.into_iter().enumerate() {
                let expected = if slot == pos as usize % 16 {
                    now.to_bits()
                } else {
                    bits
                };
                assert_eq!(history[slot * 8192].to_bits(), expected);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn imported_nine_rows_suffice_for_a_full_verifier_batch() {
    let weights = [Vec4::new(1., 2., 3., 4.)];
    for start in 16u32..32 {
        let mut history = vec![f32::NAN; 16 * 8192];
        for pos in start - 9..start {
            history[(pos as usize % 16) * 8192] = pos as f32;
        }
        for pos in start..start + 16 {
            let mut res = [0.];
            ple_conv(
                UVec3::ZERO,
                &mut res,
                &[0.],
                &[pos as f32],
                &weights,
                &mut history,
                &[pos],
            );
            let sum = 10. * pos as f32 - 30.;
            assert_eq!(res[0], sum / (1. + (-sum).exp()));
        }
    }
}
