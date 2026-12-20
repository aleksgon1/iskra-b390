//! Approximate Q2 x Q8 screening of the target output, SIMD16.
//! These scores select candidates only. The exact head uses the original Q6_K rows.
use super::{input, word};
use spirv_std::{
    arch::{
        subgroup_f_add, subgroup_f_max, workgroup_memory_barrier_with_group_sync as sync,
        IndexUnchecked,
    },
    glam::{UVec3, UVec4, Vec4},
    spirv,
};

const VOCAB: u32 = 248320;
const BLOCKS: u32 = 8;
const X_WORDS: u32 = BLOCKS * 64;
const W_WORDS: u32 = BLOCKS * 16;
const DRAFT_ROWS: u32 = 32_768;
const DRAFT_PICKS: u32 = DRAFT_ROWS / 256 * 4;

#[repr(C)]
pub struct Screen {
    n: u32,
}

#[inline(always)]
fn encode(x: f32, inv: f32) -> u32 {
    // Round magnitudes to the nearest integer, breaking ties away from zero.
    let q = (x.abs() * inv + 0.5).min(127.) as i32;
    (if x < 0. { -q } else { q }) as u32 & 255
}

#[inline(always)]
fn pack(v: Vec4, scale: f32) -> u32 {
    let inv = if scale > 0. { 1. / scale } else { 0. };
    encode(v.x, inv) | (encode(v.y, inv) << 8) | (encode(v.z, inv) << 16) | (encode(v.w, inv) << 24)
}

// [8,n,1]. Four subgroups load 64 contiguous float4 values. All threads
// participate in the barrier, then each active subgroup reduces the four peaks.
#[spirv(compute(threads(128), entry_point_name = "screen_hidden"))]
pub fn screen_hidden(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] hidden: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] packed: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] scales: &mut [f32],
    #[spirv(workgroup)] peaks: &mut [f32; 4],
) {
    let block = group.y * BLOCKS + group.x;
    let i = block * 64 + sg * 16 + lane;
    let mut v = Vec4::ZERO;
    if sg < 4 {
        v = input(hidden, i);
        let peak = subgroup_f_max(v.x.abs().max(v.y.abs()).max(v.z.abs().max(v.w.abs())));
        if lane == 0 {
            unsafe {
                *peaks.index_unchecked_mut(sg as usize) = peak;
            }
        }
    }
    sync();
    if sg < 4 {
        let peak = unsafe { *peaks.index_unchecked((lane & 3) as usize) };
        let scale = subgroup_f_max(peak) / 127.;
        unsafe {
            *packed.index_unchecked_mut(i as usize) = pack(v, scale);
            if sg == 0 && lane == 0 {
                *scales.index_unchecked_mut(block as usize) = scale;
            }
        }
    }
}

#[cfg(target_arch = "spirv")]
#[inline(always)]
fn dot4(a: u32, b: u32) -> i32 {
    let a = a as i32;
    let b = b as i32;
    let mut result = 0i32;
    unsafe {
        core::arch::asm!(
            "%a = OpLoad _ {a}",
            "%b = OpLoad _ {b}",
            "%d = OpSDot typeof* {out} %a %b PackedVectorFormat4x8Bit",
            "OpStore {out} %d",
            a = in(reg) &a,
            b = in(reg) &b,
            out = in(reg) &mut result,
        );
    }
    result
}

#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
fn dot4(a: u32, b: u32) -> i32 {
    let a = a.to_le_bytes();
    let b = b.to_le_bytes();
    (0..4)
        .map(|i| (a[i] as i8 as i32) * (b[i] as i8 as i32))
        .sum()
}

#[inline(always)]
fn decode(q: u32, shift: u32) -> u32 {
    // Even the greatest byte, 125+2*3, cannot carry into its neighbour.
    (((q >> shift) & 0x03030303) * 2 + 0x7d7d7d7d) ^ 0x80808080
}

#[inline(always)]
fn term(w: UVec4, x: &[u32], scales: &[f32], token: u32, block: u32, lane: u32) -> f32 {
    let base = token * X_WORDS + block * 64 + lane;
    let sum = dot4(w.x, word(x, base))
        + dot4(w.y, word(x, base + 16))
        + dot4(w.z, word(x, base + 32))
        + dot4(w.w, word(x, base + 48));
    let sx = unsafe { *scales.index_unchecked((token * BLOCKS + block) as usize) };
    sum as f32 * sx
}

#[inline(always)]
fn partial<const N: u32>(
    weights: &[u32],
    scale_base: u32,
    x: &[u32],
    scales: &[f32],
    row: u32,
    lane: u32,
) -> Vec4 {
    bounded::<N>(weights, scale_base, x, scales, row, lane, BLOCKS)
}

#[inline(always)]
fn bounded<const N: u32>(
    weights: &[u32],
    scale_base: u32,
    x: &[u32],
    scales: &[f32],
    row: u32,
    lane: u32,
    blocks: u32,
) -> Vec4 {
    let mut sum = Vec4::ZERO;
    let mut block = 0;
    while block < blocks {
        let q = word(weights, row * W_WORDS + block * 16 + lane);
        let sw = f32::from_bits(word(weights, scale_base + row * BLOCKS + block));
        let w = UVec4::new(decode(q, 0), decode(q, 2), decode(q, 4), decode(q, 6));
        sum.x += term(w, x, scales, 0, block, lane) * sw;
        if N >= 2 {
            sum.y += term(w, x, scales, 1, block, lane) * sw;
        }
        if N >= 3 {
            sum.z += term(w, x, scales, 2, block, lane) * sw;
        }
        if N == 4 {
            sum.w += term(w, x, scales, 3, block, lane) * sw;
        }
        block += 1;
    }
    sum
}

// [31040,1,1]. Each subgroup shares a single weight row across all tokens.
#[spirv(compute(threads(128), entry_point_name = "screen_score"))]
pub fn screen_score(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] p: &Screen,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] packed: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] scales: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] logits: &mut [f32],
) {
    let row = group.x * 8 + sg;
    let base = VOCAB * W_WORDS;
    let parts = match p.n {
        2 => partial::<2>(weights, base, packed, scales, row, lane),
        3 => partial::<3>(weights, base, packed, scales, row, lane),
        4 => partial::<4>(weights, base, packed, scales, row, lane),
        _ => return,
    };
    let result = subgroup_f_add(parts);
    if lane == 0 {
        unsafe {
            *logits.index_unchecked_mut(row as usize) = result.x;
            *logits.index_unchecked_mut((row + VOCAB) as usize) = result.y;
            if p.n >= 3 {
                *logits.index_unchecked_mut((row + 2 * VOCAB) as usize) = result.z;
            }
            if p.n == 4 {
                *logits.index_unchecked_mut((row + 3 * VOCAB) as usize) = result.w;
            }
        }
    }
}

// Compile one projection per group size. A runtime bound of 8 in the
// loop variants prevents a forced expansion of the full inner dot product.
#[inline(always)]
fn finish<const N: u32>(parts: Vec4, row: u32, lane: u32, logits: &mut [f32]) {
    let result = subgroup_f_add(parts);
    if lane == 0 {
        unsafe {
            *logits.index_unchecked_mut(row as usize) = result.x;
            *logits.index_unchecked_mut((row + VOCAB) as usize) = result.y;
            if N >= 3 {
                *logits.index_unchecked_mut((row + 2 * VOCAB) as usize) = result.z;
            }
            if N == 4 {
                *logits.index_unchecked_mut((row + 3 * VOCAB) as usize) = result.w;
            }
        }
    }
}

macro_rules! project {
    ($entry:ident,$name:literal,$n:literal,$blocks:expr, $($pc:ident)?) => {
        #[spirv(compute(threads(128), entry_point_name = $name))]
        pub fn $entry(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(subgroup_id)] sg: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            $(#[spirv(push_constant)] $pc: &Screen,)?
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] packed: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] scales: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] logits: &mut [f32],
        ) {
            let row = group.x * 8 + sg;
            let parts=bounded::<$n>(weights, VOCAB*W_WORDS,packed,scales,row,lane,$blocks);
            finish::<$n>(parts,row,lane,logits);
        }
    };
}
project!(screen_fixed2, "screen_fixed2", 2, BLOCKS,);
project!(screen_fixed3, "screen_fixed3", 3, BLOCKS,);
project!(screen_fixed4, "screen_fixed4", 4, BLOCKS,);
project!(screen_loop2, "screen_loop2", 2, p.n, p);
project!(screen_loop3, "screen_loop3", 3, p.n, p);
project!(screen_loop4, "screen_loop4", 4, p.n, p);

// [4096,1,1]. NextN's static vocabulary is already in local row order.
// Only a single hidden vector and its eight scales are bound.
#[spirv(compute(threads(128), entry_point_name = "draft_screen_score"))]
pub fn draft_screen_score(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] packed: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] scales: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] logits: &mut [f32],
) {
    let row = group.x * 8 + sg;
    let parts = partial::<1>(weights, DRAFT_ROWS * W_WORDS, packed, scales, row, lane);
    let score = subgroup_f_add(parts.x);
    if lane == 0 {
        unsafe {
            *logits.index_unchecked_mut(row as usize) = score;
        }
    }
}

#[inline(always)]
fn draft_id(vocab: &[u32], selected: &[u32], k: u32) -> u32 {
    let row = if k < DRAFT_PICKS {
        word(selected, k)
    } else {
        DRAFT_ROWS + (k - DRAFT_PICKS)
    };
    word(vocab, row)
}

// [6,1,1]. screen_select [128,1,1] covers the first 128 full stripes,
// so it returns 512 local indices. Keep all 256 extension slots verbatim.
#[spirv(compute(threads(128), entry_point_name = "draft_screen_ids"))]
pub fn draft_screen_ids(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] vocab: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] selected: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ids: &mut [u32],
) {
    let token = draft_id(vocab, selected, id.x);
    unsafe {
        *ids.index_unchecked_mut(id.x as usize) = token;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_codes_and_rounding() {
        assert_eq!(pack(Vec4::ZERO, 0.), 0);
        assert_eq!(pack(Vec4::new(-200., -0.5, 0.5, 200.), 1.), 0x7f01ff81);
        assert_eq!(pack(Vec4::new(-0.1, 0.1, -3., 6.), 2.), 0x03fe0000);
        for byte in 0..256u32 {
            let q = byte | ((255 - byte) << 8) | (byte << 16) | ((255 - byte) << 24);
            for shift in [0, 2, 4, 6] {
                let a = (((byte >> shift) & 3) as i32) * 2 - 3;
                let w = decode(q, shift);
                assert_eq!(w.to_le_bytes().map(|x| x as i8 as i32), [a, -a, a, -a]);
                assert_eq!(dot4(w, 0x807f00ff), a * (-1 + 127 + 128));
            }
        }
    }

    fn verify<const N: u32>() {
        const ROWS: u32 = 3;
        let base = ROWS * W_WORDS;
        let mut w = vec![0; (base + ROWS * BLOCKS) as usize];
        let mut x = vec![0; (N * X_WORDS) as usize];
        let mut scales = vec![0.; (N * BLOCKS) as usize];
        // Generate each original scalar independently of the shader's decoding.
        let code = |r: u32, i: u32| ((i * 173 + r * 271 + i * i) >> 5) & 3;
        let act = |t: u32, i: u32| ((i * 37 + t * 13) % 255) as i32 - 127;
        // Dyadic scales keep the worst-case scaled integer sum below 2^24,
        // so changing the reduction order cannot hide an indexing error.
        let sw = |r: u32, b: u32| ((r + b) % 3 + 1) as f32 / 256.;
        let sx = |t: u32, b: u32| ((t + 2 * b) % 5 + 1) as f32 / 128.;
        for r in 0..ROWS {
            for b in 0..BLOCKS {
                w[(base + r * BLOCKS + b) as usize] = sw(r, b).to_bits();
                for i in 0..256 {
                    let slot = r * W_WORDS + b * 16 + (i % 64) / 4;
                    let shift = 8 * (i % 4) + 2 * (i / 64);
                    w[slot as usize] |= code(r, b * 256 + i) << shift;
                }
            }
        }
        for t in 0..N {
            for b in 0..BLOCKS {
                let s = sx(t, b);
                scales[(t * BLOCKS + b) as usize] = s;
                for j in 0..64 {
                    let i = b * 256 + j * 4;
                    let v = Vec4::new(
                        act(t, i) as f32,
                        act(t, i + 1) as f32,
                        act(t, i + 2) as f32,
                        act(t, i + 3) as f32,
                    );
                    x[(t * X_WORDS + b * 64 + j) as usize] = pack(v * s, s);
                }
            }
        }
        for r in 0..ROWS {
            let mut values = Vec4::ZERO;
            for lane in 0..16 {
                values += partial::<N>(&w, base, &x, &scales, r, lane);
            }
            for t in 0..N {
                let mut reference = 0f32;
                for b in 0..BLOCKS {
                    let dot: i32 = (b * 256..(b + 1) * 256)
                        .map(|i| act(t, i) * (2 * code(r, i) as i32 - 3))
                        .sum();
                    reference += dot as f32 * sx(t, b) * sw(r, b);
                }
                assert_eq!(values[t as usize], reference);
            }
            assert!(values.to_array()[N as usize..].iter().all(|&v| v == 0.));
        }
    }

    #[test]
    fn all_blocks_and_batch_widths_match_scalar_dot() {
        verify::<1>();
        verify::<2>();
        verify::<3>();
        verify::<4>();
    }

    #[test]
    fn draft_maps_local_rows_then_copies_the_extension_in_order() {
        let vocab: Vec<u32> = (0..33024).map(|i| 200_000 - i).collect();
        let mut selected: Vec<u32> = (0..512).map(|i| i * 63).collect();
        selected[511] = 32767;
        for k in 0..512 {
            let expected = vocab[selected[k as usize] as usize];
            assert_eq!(draft_id(&vocab, &selected, k), expected);
        }
        // Extension indices must not even look at the shortlist buffer.
        for k in 512..768 {
            assert_eq!(draft_id(&vocab, &[], k), vocab[32768 + (k - 512) as usize]);
        }
    }
}
