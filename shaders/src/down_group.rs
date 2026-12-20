//! FFN down for one complete tile of 16 tokens. Keep a single output
//! coordinate local to a workgroup, so repeated routes can reuse the same
//! Q4_K lines on one Xe core even when the expert's rank differs. Every
//! subgroup also requests the identical Q8_0 row of the shared expert.
use crate::speed::speed_ffn_down_multi;
use spirv_std::{
    glam::{UVec3, Vec4},
    spirv,
};

// The original kernel's row is group.x * 8 + sg and group.y is its token.
// Only the mapping changes. Keep the same register footprint, order of
// additions across all eight routes and final shared contribution.
#[inline(always)]
fn projection(row: u32, token: u32) -> (UVec3, u32) {
    (UVec3::new(row >> 3, token, 0), row & 7)
}

// Dispatch [2048, 1, 1], full SIMD16, no push constants. Bind all 16
// rows of each activation buffer rather than the two eight-row views.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256), entry_point_name = "down_group16"))]
pub fn down_group16(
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
    let (tile, offset) = projection(group.x, sg);
    speed_ffn_down_multi(
        tile,
        offset,
        lane,
        down,
        routes,
        mid,
        shared_down,
        shared_mid,
        logits,
        out,
    );
}

#[cfg(test)]
#[test]
fn all_positions_share_the_weight_row_and_write_once() {
    let mut writes = vec![0u8; 16 * 2048];
    for group in 0..2048 {
        for sg in 0..16 {
            let (tile, offset) = projection(group, sg);
            let row = tile.x * 8 + offset;
            assert_eq!(row, group);
            assert_eq!(tile.y, sg);
            writes[(tile.y * 2048 + row) as usize] += 1;
        }
    }
    assert!(writes.iter().all(|&n| n == 1));
}

#[cfg(test)]
#[test]
fn full_tile_and_two_views_have_identical_down_partials() {
    use crate::{block::routed_partial, speed::q8_pairs};
    let rows = [0, 7, 8, 2047];
    let mut seed = 739u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut down = vec![0u32; 8 * 2048 * 72];
    for expert in down.chunks_exact_mut(2048 * 72) {
        for row in rows {
            for block in expert[row * 72..][..72].chunks_exact_mut(36) {
                block[0] = 0x2000_2600;
                for q in &mut block[1..] {
                    *q = rand();
                }
            }
        }
    }
    let mut shared = vec![0u32; 2048 * 136];
    for row in rows {
        for pair in shared[row * 136..][..136].chunks_exact_mut(17) {
            for q in &mut *pair {
                *q = rand();
            }
            pair[0] = (pair[0] & 0xffff_0000) | 0x2800;
            pair[8] = (pair[8] & 0x0000_ffff) | 0x2400_0000;
        }
    }
    let mut activations = |n| {
        (0..n)
            .map(|_| Vec4::from_array(std::array::from_fn(|_| rand() as i32 as f32 * 1e-9)))
            .collect::<Vec<_>>()
    };
    let mid = activations(16 * 1024);
    let shared_mid = activations(16 * 128);
    let mut routes = [0u32; 16 * 64];
    for token in 0..16 {
        for rank in 0..8 {
            // Rotate expert order, including between the two halves.
            routes[token * 64 + rank * 2] = ((rank + 3 * token + token / 8) % 8) as u32;
        }
    }
    for group in rows {
        for sg in 0..16 {
            let (tile, offset) = projection(group as u32, sg);
            let row = tile.x * 8 + offset;
            let token = tile.y;
            let base = (sg as usize / 8) * 8;
            let local = sg % 8;
            let route_view = &routes[base * 64..][..8 * 64];
            let mid_view = &mid[base * 1024..][..8 * 1024];
            let shared_view = &shared_mid[base * 128..][..8 * 128];
            for lane in 0..16 {
                let routed = routed_partial(&down, &routes, &mid, token, row, lane);
                let old = routed_partial(&down, route_view, mid_view, local, group as u32, lane);
                assert_eq!(routed.to_bits(), old.to_bits());
                let common = q8_pairs(&shared, &shared_mid, row, 512, lane, token * 128);
                let old = q8_pairs(&shared, shared_view, group as u32, 512, lane, local * 128);
                assert_eq!(common.to_bits(), old.to_bits());
            }
        }
    }
}
