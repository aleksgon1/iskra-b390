//! Two adjacent workgroups project the same block of output coordinates for
//! tokens 0..8 and 8..16. Bind the full 16-token buffers and dispatch
//! [2 * ceil(rows / ROWS), 1, 1] with the normal Multi strides in f32 units.
//! ROWS is the workgroup size divided by 16 (one row per SIMD16 subgroup).
use super::{
    multi::{write_wide, Multi, Tokens},
    soa::{self, Batch},
    speed_multi,
};
use core::ops::{Add, Mul};
use spirv_std::{
    arch::subgroup_f_add,
    glam::{UVec3, Vec4},
    spirv,
};

// Shift the base index into the same storage buffer instead of creating
// a dynamic subslice. Each tile has the original eight-token accumulator.
#[derive(Clone, Copy)]
pub(super) struct Tile<const FIRST: u32>(pub(super) Batch<Vec4>);

impl<const FIRST: u32> Add for Tile<FIRST> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl<const FIRST: u32> Mul<f32> for Tile<FIRST> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: f32) -> Self {
        Self(self.0 * rhs)
    }
}

impl<const FIRST: u32> Tokens for Tile<FIRST> {
    const ZERO: Self = Self(Batch::<Vec4>::ZERO);
    #[inline(always)]
    fn terms(w: Vec4, x: &[Vec4], i: u32, stride: u32) -> Self {
        Self(Batch::<Vec4>::terms(w, x, i + FIRST * stride, stride))
    }
}

#[inline(always)]
fn partial<const FORMAT: u32, const FIRST: u32>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
) -> Batch<Vec4> {
    let tile: Tile<FIRST> = match FORMAT {
        1 => soa::q8(p, w, x, row, lane),
        3 => speed_multi::q5(p, w, x, row, lane),
        _ => speed_multi::q6(p, w, x, row, lane),
    };
    tile.0
}

#[inline(always)]
fn tile_row<const ROWS: u32>(group: u32, sg: u32) -> (u32, u32) {
    (group & 1, (group >> 1) * ROWS + sg)
}

#[inline(always)]
fn project<const FORMAT: u32, const ROWS: u32>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    y: &mut [f32],
    group: u32,
    sg: u32,
    lane: u32,
) {
    let (tile, row) = tile_row::<ROWS>(group, sg);
    if p.n != 16 || row >= p.count {
        return;
    }
    // n=8 also tells write_wide to store the final component of the
    // second Vec4. The planar scale offset uses the full matrix count.
    let eight = Multi { n: 8, ..*p };
    let v = if tile == 0 {
        partial::<FORMAT, 0>(&eight, w, x, row, lane)
    } else {
        partial::<FORMAT, 8>(&eight, w, x, row, lane)
    };
    let reduced = (subgroup_f_add(v.0), subgroup_f_add(v.1));
    if lane == 0 {
        write_wide(&eight, y, row + tile * 8 * p.y_stride, reduced);
    }
}

#[spirv(compute(threads(128), entry_point_name = "adjacent_q5"))]
pub fn adjacent_q5(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project::<3, 8>(p, weights, x, y, group.x, sg, lane);
}

#[spirv(compute(threads(128), entry_point_name = "adjacent_q6"))]
pub fn adjacent_q6(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project::<4, 8>(p, weights, x, y, group.x, sg, lane);
}

#[spirv(compute(threads(128), entry_point_name = "adjacent_q8"))]
pub fn adjacent_q8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    project::<1, 8>(p, weights, x, y, group.x, sg, lane);
}

macro_rules! adjacent_group {
    ($threads:tt, $entry:ident, $name:literal) => {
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
            project::<1, { $threads / 16 }>(p, weights, x, y, group.x, sg, lane);
        }
    };
}

adjacent_group!(256, adjacent_q8_256, "adjacent_q8_256");
adjacent_group!(512, adjacent_q8_512, "adjacent_q8_512");
adjacent_group!(1024, adjacent_q8_1024, "adjacent_q8_1024");

#[cfg(test)]
fn check_tiles<const ROWS: u32>() {
    for count in [
        1u32, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 2048, 4096, 8192,
    ] {
        let mut next = [0; 2];
        for group in 0..2 * count.div_ceil(ROWS) {
            for sg in 0..ROWS {
                let (tile, row) = tile_row::<ROWS>(group, sg);
                let old_group = (group / 2) * (ROWS / 8) * 2 + (sg / 8) * 2 + group % 2;
                assert_eq!((tile, row), tile_row::<8>(old_group, sg % 8));
                if row < count {
                    assert_eq!(next[tile as usize], row);
                    next[tile as usize] += 1;
                }
            }
        }
        assert_eq!(next, [count; 2]);
    }
}

#[test]
fn adjacent_q8_256_dispatch_preserves_both_token_halves() {
    check_tiles::<16>();
}

#[test]
fn adjacent_q8_512_and_1024_dispatch_preserves_both_token_halves() {
    check_tiles::<32>();
    check_tiles::<64>();
}
