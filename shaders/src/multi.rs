//! One SIMD16 or SIMD32 subgroup per matrix row. Decode a weight tile once and
//! accumulate two to eight independent verification tokens.
use super::{bytes, f16_to_f32, half, input, k_values, signed, unaligned, word};
use core::ops::{Add, Mul};
use spirv_std::{
    arch::{subgroup_f_add, IndexUnchecked},
    glam::{UVec3, Vec2, Vec3, Vec4},
    spirv,
};

#[repr(C)]
pub struct Multi {
    pub(super) n: u32,
    pub(super) count: u32,
    pub(super) cols: u32,
    pub(super) format: u32,
    // Both strides count f32 elements. Input rows start at vec4 boundaries.
    pub(super) x_stride: u32,
    pub(super) y_stride: u32,
}

// Monomorphize the token count so the inner loops have no tail branches
// and a two-token dispatch loads exactly two activation vectors per tile.
pub(super) trait Tokens: Copy + Add<Output = Self> + Mul<f32, Output = Self> {
    const ZERO: Self;
    fn terms(w: Vec4, x: &[Vec4], i: u32, stride: u32) -> Self;
}

impl Tokens for Vec2 {
    const ZERO: Self = Vec2::ZERO;
    #[inline(always)]
    fn terms(w: Vec4, x: &[Vec4], i: u32, stride: u32) -> Self {
        Self::new(w.dot(input(x, i)), w.dot(input(x, i + stride)))
    }
}

impl Tokens for Vec3 {
    const ZERO: Self = Vec3::ZERO;
    #[inline(always)]
    fn terms(w: Vec4, x: &[Vec4], i: u32, stride: u32) -> Self {
        Vec2::terms(w, x, i, stride).extend(w.dot(input(x, i + 2 * stride)))
    }
}

impl Tokens for Vec4 {
    const ZERO: Self = Vec4::ZERO;
    #[inline(always)]
    fn terms(w: Vec4, x: &[Vec4], i: u32, stride: u32) -> Self {
        Vec3::terms(w, x, i, stride).extend(w.dot(input(x, i + 3 * stride)))
    }
}

// A single unpacked tile feeds both halves. N is fixed outside the weight
// loop so a partial second vector does not access any absent input rows.
#[derive(Clone, Copy)]
struct Wide<const N: u32>(Vec4, Vec4);

impl<const N: u32> Add for Wide<N> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0, self.1 + rhs.1)
    }
}

impl<const N: u32> Mul<f32> for Wide<N> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: f32) -> Self {
        Self(self.0 * rhs, self.1 * rhs)
    }
}

impl<const N: u32> Tokens for Wide<N> {
    const ZERO: Self = Self(Vec4::ZERO, Vec4::ZERO);
    #[inline(always)]
    fn terms(w: Vec4, x: &[Vec4], i: u32, stride: u32) -> Self {
        let a = Vec4::terms(w, x, i, stride);
        let j = i + 4 * stride;
        let b = match N {
            5 => Vec4::new(w.dot(input(x, j)), 0., 0., 0.),
            6 => Vec2::terms(w, x, j, stride).extend(0.).extend(0.),
            7 => Vec3::terms(w, x, j, stride).extend(0.),
            _ => Vec4::terms(w, x, j, stride),
        };
        Self(a, b)
    }
}

// Match the single-token shader's per-lane order of operations, including
// the placement of the scale outside the dot products in Q8_0 and Q6_K.
#[inline(always)]
pub(super) fn partial<T: Tokens>(p: &Multi, w: &[u32], x: &[Vec4], row: u32, lane: u32) -> T {
    partial_width::<T, 16>(p, w, x, row, lane)
}

#[inline(always)]
fn partial_width<T: Tokens, const WIDTH: u32>(
    p: &Multi,
    w: &[u32],
    x: &[Vec4],
    row: u32,
    lane: u32,
) -> T {
    let stride = p.x_stride / 4;
    let mut sum = T::ZERO;
    let mut j = lane;
    if p.format == 1 {
        let start = row * (p.cols >> 5);
        while j < p.cols / 4 {
            let b = (start + (j >> 3)) * 34;
            let q = unaligned(w, b + 2 + (j & 7) * 4);
            let v = Vec4::new(signed(q), signed(q >> 8), signed(q >> 16), signed(q >> 24));
            sum = sum + T::terms(v, x, j, stride) * half(w, b);
            j += WIDTH;
        }
    } else if p.format == 3 {
        let start = row * (p.cols >> 8);
        while j < p.cols / 8 {
            let b = (start + (j >> 5)) * 44;
            let sub = ((j >> 3) & 3) * 2;
            let i = (j >> 3) * 16 + (j & 7);
            let dm = word(w, b);
            let d = f16_to_f32(dm);
            let m = f16_to_f32(dm >> 16);
            let low = word(w, b + 12 + (j & 31));
            let high = word(w, b + 4 + (j & 7)) >> sub;
            let qa = (low & 0x0f0f0f0f) | ((high & 0x01010101) << 4);
            let qb = ((low >> 4) & 0x0f0f0f0f) | ((high & 0x02020202) << 3);
            let a = k_values(w, b, sub, qa, d, m);
            let c = k_values(w, b, sub + 1, qb, d, m);
            sum = sum + (T::terms(a, x, i, stride) + T::terms(c, x, i + 8, stride));
            j += WIDTH;
        }
    } else if p.format == 4 {
        let start = row * (p.cols >> 8);
        while j < p.cols / 8 {
            let b = (start + (j >> 5)) * 210;
            let side = (j >> 4) & 1;
            let i = (j >> 4) * 32 + (j & 15);
            let ql = unaligned(w, b + side * 64 + (j & 15) * 4);
            let qh = unaligned(w, b + 128 + side * 32 + (j & 7) * 4) >> (((j >> 3) & 1) * 2);
            let a = (ql & 0x0f0f0f0f) | ((qh & 0x03030303) << 4);
            let c = ((ql >> 4) & 0x0f0f0f0f) | (qh & 0x30303030);
            let scales = b + 192 + side * 8;
            let shift = ((j >> 2) & 3) * 8;
            let sa = signed(unaligned(w, scales) >> shift);
            let sc = signed(unaligned(w, scales + 4) >> shift);
            let bias = Vec4::splat(32.);
            let lo = T::terms(bytes(a) - bias, x, i, stride) * sa;
            let hi = T::terms(bytes(c) - bias, x, i + 16, stride) * sc;
            sum = sum + (lo + hi) * half(w, b + 208);
            j += WIDTH;
        }
    } else {
        let start = row * (p.cols >> 2);
        while j < p.cols / 4 {
            let a = (start + j) * 2;
            let v = if p.format == 7 {
                Vec4::new(
                    f32::from_bits(word(w, a * 2)),
                    f32::from_bits(word(w, a * 2 + 1)),
                    f32::from_bits(word(w, a * 2 + 2)),
                    f32::from_bits(word(w, a * 2 + 3)),
                )
            } else {
                let b = word(w, a);
                let c = word(w, a + 1);
                if p.format == 5 {
                    Vec4::new(
                        f32::from_bits(b << 16),
                        f32::from_bits(b & 0xffff0000),
                        f32::from_bits(c << 16),
                        f32::from_bits(c & 0xffff0000),
                    )
                } else {
                    Vec4::new(
                        f16_to_f32(b),
                        f16_to_f32(b >> 16),
                        f16_to_f32(c),
                        f16_to_f32(c >> 16),
                    )
                }
            };
            sum = sum + T::terms(v, x, j, stride);
            j += WIDTH;
        }
    }
    sum
}

#[inline(always)]
pub(super) fn write_row(p: &Multi, y: &mut [f32], row: u32, v: Vec4) {
    unsafe {
        *y.index_unchecked_mut(row as usize) = v.x;
        *y.index_unchecked_mut((row + p.y_stride) as usize) = v.y;
        if p.n >= 3 {
            *y.index_unchecked_mut((row + 2 * p.y_stride) as usize) = v.z;
        }
        if p.n >= 4 {
            *y.index_unchecked_mut((row + 3 * p.y_stride) as usize) = v.w;
        }
    }
}

#[inline(always)]
fn partial_wide(p: &Multi, w: &[u32], x: &[Vec4], row: u32, lane: u32) -> (Vec4, Vec4) {
    #[inline(always)]
    fn pair<const N: u32>(v: Wide<N>) -> (Vec4, Vec4) {
        (v.0, v.1)
    }
    match p.n {
        5 => pair(partial::<Wide<5>>(p, w, x, row, lane)),
        6 => pair(partial::<Wide<6>>(p, w, x, row, lane)),
        7 => pair(partial::<Wide<7>>(p, w, x, row, lane)),
        8 => pair(partial::<Wide<8>>(p, w, x, row, lane)),
        _ => (Vec4::ZERO, Vec4::ZERO),
    }
}

// All SIMD16 lanes participate in both reductions, including for n=5.
#[inline(always)]
pub(super) fn project_wide(p: &Multi, w: &[u32], x: &[Vec4], row: u32, lane: u32) -> (Vec4, Vec4) {
    let (a, b) = partial_wide(p, w, x, row, lane);
    (subgroup_f_add(a), subgroup_f_add(b))
}

#[inline(always)]
pub(super) fn write_wide(p: &Multi, y: &mut [f32], row: u32, v: (Vec4, Vec4)) {
    write_row(p, y, row, v.0);
    unsafe {
        *y.index_unchecked_mut((row + 4 * p.y_stride) as usize) = v.1.x;
        if p.n >= 6 {
            *y.index_unchecked_mut((row + 5 * p.y_stride) as usize) = v.1.y;
        }
        if p.n >= 7 {
            *y.index_unchecked_mut((row + 6 * p.y_stride) as usize) = v.1.z;
        }
        if p.n == 8 {
            *y.index_unchecked_mut((row + 7 * p.y_stride) as usize) = v.1.w;
        }
    }
}

#[spirv(compute(threads(128), entry_point_name = "multi_mv8"))]
pub fn multi_mv8(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let row = group.x * 8 + subgroup;
    if row >= p.count || p.n < 5 || p.n > 8 {
        return;
    }
    let v = project_wide(p, weights, x, row, lane);
    if lane == 0 {
        write_wide(p, y, row, v);
    }
}

#[spirv(compute(threads(128), entry_point_name = "multi_mv"))]
pub fn multi_mv(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let row = group.x * 8 + subgroup;
    if row >= p.count {
        return;
    }
    let result = match p.n {
        2 => subgroup_f_add(partial::<Vec2>(p, weights, x, row, lane))
            .extend(0.)
            .extend(0.),
        3 => subgroup_f_add(partial::<Vec3>(p, weights, x, row, lane)).extend(0.),
        4 => subgroup_f_add(partial::<Vec4>(p, weights, x, row, lane)),
        _ => return,
    };
    if lane == 0 {
        write_row(p, y, row, result);
    }
}

// Small projections can run out of workgroups well before saturation.
// Keep the original 16-lane arithmetic for either verification width.
macro_rules! small_projection {
    ($threads:tt, $entry:ident, $name:literal, $base:ident) => {
        #[spirv(compute(threads($threads), entry_point_name = $name))]
        pub fn $entry(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(subgroup_id)] subgroup: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            #[spirv(push_constant)] p: &Multi,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
        ) {
            let row = group.x * ($threads / 16) + subgroup;
            let g = UVec3::new(row >> 3, group.y, group.z);
            $base(g, row & 7, lane, p, weights, x, y);
        }
    };
}

small_projection!(64, small_mv64, "small_mv64", multi_mv);
small_projection!(256, small_mv256, "small_mv256", multi_mv);
small_projection!(64, small_wide64, "small_wide64", multi_mv8);
small_projection!(256, small_wide256, "small_wide256", multi_mv8);

// Host must select full 32-wide subgroups and ceil(count / 4) groups.
#[spirv(compute(threads(128), entry_point_name = "multi_mv32"))]
pub fn multi_mv32(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] subgroup: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
) {
    let row = group.x * 4 + subgroup;
    if row >= p.count {
        return;
    }
    let result = match p.n {
        2 => subgroup_f_add(partial_width::<Vec2, 32>(p, weights, x, row, lane))
            .extend(0.)
            .extend(0.),
        3 => subgroup_f_add(partial_width::<Vec3, 32>(p, weights, x, row, lane)).extend(0.),
        4 => subgroup_f_add(partial_width::<Vec4, 32>(p, weights, x, row, lane)),
        _ => return,
    };
    if lane == 0 {
        write_row(p, y, row, result);
    }
}

// Check the individual lanes before any driver-dependent subgroup reduction.
// A partial workgroup and padding between tokens exercise both strides.
#[cfg(test)]
#[test]
fn multi_matches_single_lanes() {
    check_lanes::<16>(2..=4);
}

#[cfg(test)]
#[test]
fn multi_mv32_matches_single_lanes() {
    check_lanes::<32>(2..=4);
}

#[cfg(test)]
#[test]
fn multi_mv8_matches_single_lanes() {
    check_lanes::<16>(5..=8);
}

#[cfg(test)]
fn check_lanes<const WIDTH: u32>(sizes: core::ops::RangeInclusive<usize>) {
    use ocak_gguf::{quant::dequantize_row, GgmlType::*};
    const ROWS: usize = 9;
    const COLS: usize = 768;
    const X: usize = COLS / 4 + 1;
    const Y: usize = ROWS + 2;
    let mut seed = 12233u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut x = vec![Vec4::splat(f32::NAN); 8 * X];
    for token in x.chunks_exact_mut(X) {
        for v in &mut token[..COLS / 4] {
            *v = Vec4::from_array(std::array::from_fn(|_| {
                random() as i32 as f32 / 2147483648.
            }));
        }
    }
    for (format, ty) in [(1, Q8_0), (3, Q5K), (4, Q6K), (5, BF16), (6, F16), (7, F32)] {
        let rb = ty.row_bytes(COLS).unwrap();
        let mut raw = vec![0u8; ROWS * rb];
        for b in raw.chunks_exact_mut(ty.block().unwrap().1) {
            let v = random() as i32 as f32 / 2147483648.;
            match ty {
                BF16 => b.copy_from_slice(&::half::bf16::from_f32(v).to_le_bytes()),
                F16 => b.copy_from_slice(&::half::f16::from_f32(v).to_le_bytes()),
                F32 => b.copy_from_slice(&v.to_le_bytes()),
                _ => {
                    for byte in &mut *b {
                        *byte = (random() >> 24) as u8;
                    }
                    let offset = if ty == Q6K { 208 } else { 0 };
                    b[offset..offset + 2]
                        .copy_from_slice(&::half::f16::from_f32(v * 0.1).to_le_bytes());
                    if ty == Q5K {
                        b[2..4].copy_from_slice(&0x2300u16.to_le_bytes());
                    }
                }
            }
        }
        // A final odd Q6_K block ends on a half word. Vulkan Buffer::new
        // rounds its allocation up to a full u32, including the last scale.
        raw.resize(raw.len().next_multiple_of(4), 0);
        let w = raw
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>();
        for n in sizes.clone() {
            let p = Multi {
                n: n as u32,
                count: ROWS as u32,
                cols: COLS as u32,
                format,
                x_stride: (4 * X) as u32,
                y_stride: Y as u32,
            };
            let mut out = vec![f32::NAN; Y * 8];
            for r in 0..ROWS {
                let row = r as u32;
                let mut weights = [0.; COLS];
                dequantize_row(ty, &raw[r * rb..][..rb], &mut weights, COLS);
                let mut total = [Vec4::ZERO; 2];
                for lane in 0..WIDTH {
                    let terms = if n >= 5 {
                        let (a, b) = partial_wide(&p, &w, &x, row, lane);
                        [a, b]
                    } else {
                        let a = match n {
                            2 => partial_width::<Vec2, WIDTH>(&p, &w, &x, row, lane)
                                .extend(0.)
                                .extend(0.),
                            3 => partial_width::<Vec3, WIDTH>(&p, &w, &x, row, lane).extend(0.),
                            _ => partial_width::<Vec4, WIDTH>(&p, &w, &x, row, lane),
                        };
                        [a, Vec4::ZERO]
                    };
                    for t in 0..n {
                        let token = &x[t * X..][..COLS / 4];
                        let expected = match ty {
                            Q8_0 => super::q8(&w, token, row, p.cols, lane, WIDTH),
                            Q5K => super::k45(&w, token, row, p.cols, lane, WIDTH, true),
                            Q6K => super::k6(&w, token, row, p.cols, lane, WIDTH),
                            _ => (lane as usize..COLS / 4)
                                .step_by(WIDTH as usize)
                                .map(|j| Vec4::from_slice(&weights[j * 4..]).dot(token[j]))
                                .sum(),
                        };
                        assert_eq!(
                            terms[t / 4][t % 4],
                            expected,
                            "{ty:?}, token {t}, row {r}, lane {lane}"
                        );
                    }
                    for t in n..8 {
                        assert_eq!(terms[t / 4][t % 4], 0.);
                    }
                    total[0] += terms[0];
                    total[1] += terms[1];
                }
                if n >= 5 {
                    write_wide(&p, &mut out, row, (total[0], total[1]));
                } else {
                    write_row(&p, &mut out, row, total[0]);
                }
                for t in 0..n {
                    assert_eq!(out[t * Y + r], total[t / 4][t % 4]);
                }
            }
            assert!(out[n * Y..].iter().all(|x| x.is_nan()));
            assert!(out
                .chunks_exact(Y)
                .all(|v| v[ROWS..].iter().all(|x| x.is_nan())));
        }
    }
}
