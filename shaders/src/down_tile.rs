//! FFN down with neighbouring tokens assigned to subgroups of the same
//! workgroup. On SIMD16, dispatch [tokens, 256, 1] for down_tile and
//! [tokens, 128, 1] for down_tile_pair, which computes twice as many rows.
use crate::fast_down::{fast_down_tiled, Block};
use crate::speed::speed_ffn_down_multi;
use spirv_std::{
    glam::{UVec3, Vec4},
    spirv,
};

// Number the 8*n subgroups of a strip in row-major order, token varying
// fastest. For n=2/4/8 all tokens of each row stay in one workgroup. At
// other widths only rows straddling two groups lose some cache locality.
// The divisor is constant on each path; no padding or inactive subgroups.
#[inline(always)]
fn projection(group: UVec3, n: u32, sg: u32) -> (UVec3, u32) {
    let index = (group.x << 3) + sg;
    let offset = match n {
        2 => index >> 1,
        3 => index / 3,
        4 => index >> 2,
        5 => index / 5,
        6 => index / 6,
        7 => index / 7,
        8 => index >> 3,
        16 => index >> 4,
        _ => index,
    };
    let token = index - offset * n;
    (UVec3::new(group.y, token, 0), offset)
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "down_tile"))]
pub fn down_tile(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(num_workgroups)] counts: UVec3,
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
    if counts.x > 8 && counts.x != 16 {
        return;
    }
    // Pass the original logical coordinates. The Q4_K accumulation,
    // shared Q8_0 dot, gate and final write are unchanged.
    let (tile, offset) = projection(group, counts.x, sg);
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

// Treat each output coordinate of projection() as a pair of rows.
// fast_down_tiled takes the token on X and four pairs per logical Y.
#[inline(always)]
fn pair_projection(group: UVec3, n: u32, sg: u32) -> (UVec3, u32) {
    let (tile, pair) = projection(group, n, sg);
    (UVec3::new(tile.y, tile.x * 2 + (pair >> 2), 0), pair & 3)
}

#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "down_tile_pair"))]
pub fn down_tile_pair(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(num_workgroups)] counts: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] down: &[Block],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] routes: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] shared_down: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] shared_mid: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] logits: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out: &mut [f32],
) {
    if counts.x > 8 && counts.x != 16 {
        return;
    }
    let (tile, offset) = pair_projection(group, counts.x, sg);
    fast_down_tiled(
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
mod tests {
    use super::*;

    #[test]
    fn paired_tiles_cover_each_token_and_both_rows_exactly_once() {
        for n in (2..=8).chain([16]) {
            let mut writes = vec![0u8; (n * 2048) as usize];
            for y in 0..128 {
                for x in 0..n {
                    for sg in 0..8 {
                        let (tile, offset) = pair_projection(UVec3::new(x, y, 0), n, sg);
                        let token = tile.x;
                        let row = tile.y * 8 + 2 * offset;
                        assert!(token < n && tile.y < 256 && offset < 4 && row + 1 < 2048);
                        assert_eq!(row / 2 * n + token, (y * n + x) * 8 + sg);
                        let at = (token * 2048 + row) as usize;
                        writes[at] += 1;
                        writes[at + 1] += 1;
                    }
                }
            }
            assert!(writes.iter().all(|&count| count == 1));
        }
    }

    #[test]
    fn all_widths_cover_the_original_output_once_without_padding() {
        for n in (1..=8).chain([16]) {
            let mut writes = vec![0u8; (n * 2048) as usize];
            for y in 0..256 {
                for x in 0..n {
                    for sg in 0..8 {
                        let (tile, offset) = projection(UVec3::new(x, y, 0), n, sg);
                        let row = tile.x * 8 + offset;
                        let token = tile.y;
                        assert!(offset < 8 && row < 2048 && token < n);
                        assert_eq!(row * n + token, (y * n + x) * 8 + sg);
                        writes[(token * 2048 + row) as usize] += 1;
                    }
                }
            }
            assert!(writes.iter().all(|&count| count == 1));
        }
    }

    #[test]
    fn power_of_two_widths_keep_complete_rows_local() {
        for n in [2, 4, 8] {
            for x in 0..n {
                let group = UVec3::new(x, 255, 0);
                for row in 0..8 / n {
                    for token in 0..n {
                        let (tile, offset) = projection(group, n, row * n + token);
                        assert_eq!(tile, UVec3::new(255, token, 0));
                        assert_eq!(offset, x * (8 / n) + row);
                    }
                }
            }
        }
    }
}
