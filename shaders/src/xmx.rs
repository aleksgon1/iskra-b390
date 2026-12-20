//! Rust cooperative matrix kernels for Xe3 prefill and verification.
#![cfg(target_arch = "spirv")]

use super::multi::Multi;
use super::{bytes, half, input, k_values, signed, unaligned, word, Params};
use spirv_std::{
    arch::{workgroup_memory_barrier_with_group_sync as sync, IndexUnchecked},
    cooperative_matrix::{mul_add, CooperativeMatrix, MATRIX_A, MATRIX_ACCUMULATOR, MATRIX_B},
    glam::{UVec3, Vec4},
    spirv,
};

type A = CooperativeMatrix<f16, MATRIX_A, 8, 16>;
type B = CooperativeMatrix<f16, MATRIX_B, 16, 16>;
type Acc = CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 8, 16>;

// rust-gpu 0.10 rejects the cast from *[T; N] in Workgroup memory to
// *[T] required by CooperativeMatrix::load/store. Use the fixed-array
// form of those two intrinsics, retaining the exact native scalar pointer.
// The tile must span M*N contiguous scalars. Stride is 16. All calls are
// subgroup-uniform and use either row-major (0) or column-major (1).
#[inline(always)]
unsafe fn load_tile<M, T, const N: usize, const LAYOUT: u32>(a: &[T; N]) -> M {
    let mut out = core::mem::MaybeUninit::<M>::uninit();
    core::arch::asm!(
        "%u = OpTypeInt 32 0",
        "%k = OpConstant %u 16",
        "%layout = OpConstant %u {layout}",
        "%r = OpCooperativeMatrixLoadKHR typeof* {out} {base} %layout %k",
        "OpStore {out} %r",
        layout=const LAYOUT,
        base=in(reg) a.index_unchecked(0),
        out=in(reg) out.as_mut_ptr(),
    );
    out.assume_init()
}

#[inline(always)]
unsafe fn store_tile(a: &mut [f32; 128], acc: Acc) {
    core::arch::asm!(
        "%u = OpTypeInt 32 0",
        "%k = OpConstant %u 16",
        "%layout = OpConstant %u 0",
        "%a = OpLoad _ {acc}",
        "OpCooperativeMatrixStoreKHR {base} %a %layout %k",
        base=in(reg) a.index_unchecked_mut(0),
        acc=in(reg) &acc,
    );
}

// Unpack four adjacent values in a quantized GGUF row. Coordinates are
// multiples of four; a K tile is always exactly 64 elements.
#[inline(always)]
fn unpack(w: &[u32], fmt: u32, row: u32, k: u32, cols: u32, rows: u32) -> Vec4 {
    let pos = row * cols + k;
    if fmt == 8 {
        let q = word(w, pos >> 2);
        let d = half(w, rows * cols + (pos >> 5) * 2);
        return Vec4::new(signed(q), signed(q >> 8), signed(q >> 16), signed(q >> 24)) * d;
    }
    if fmt == 1 {
        let b = (pos >> 5) * 34;
        let q = unaligned(w, b + 2 + (k & 31));
        return Vec4::new(signed(q), signed(q >> 8), signed(q >> 16), signed(q >> 24)) * half(w, b);
    }
    if fmt == 3 {
        let b = (pos >> 8) * 44;
        let sub = (k >> 5) & 7;
        let off = (k >> 2) & 7;
        let low = word(w, b + 12 + (sub >> 1) * 8 + off) >> ((sub & 1) * 4);
        let high = word(w, b + 4 + off) >> sub;
        let q = (low & 0x0f0f0f0f) | ((high & 0x01010101) << 4);
        return k_values(w, b, sub, q, half(w, b * 4), half(w, b * 4 + 2));
    }
    let b = (pos >> 8) * 210;
    let side = (k >> 7) & 1;
    let part = (k >> 5) & 3;
    let ql = unaligned(w, b + side * 64 + (k & 63)) >> ((part >> 1) * 4);
    let qh = unaligned(w, b + 128 + side * 32 + (k & 31)) >> (part * 2);
    let q = (ql & 0x0f0f0f0f) | ((qh & 0x03030303) << 4);
    let sc = signed(unaligned(w, b + 192 + ((k >> 4) & 12)) >> (((k >> 4) & 3) * 8));
    (bytes(q) - Vec4::splat(32.0)) * (half(w, b + 208) * sc)
}

#[inline(always)]
fn scatter<const N: usize>(dst: &mut [f16; N], off: u32, v: Vec4) {
    unsafe {
        *dst.index_unchecked_mut(off as usize) = v.x as f16;
        *dst.index_unchecked_mut(off as usize + 1) = v.y as f16;
        *dst.index_unchecked_mut(off as usize + 2) = v.z as f16;
        *dst.index_unchecked_mut(off as usize + 3) = v.w as f16;
    }
}

// 128 threads = eight full Xe3 subgroups of width 16. Each owns 16 token
// rows by 16 output channels, using two hardware 8x16x16 accumulators. The
// workgroup covers 32 tokens by 64 channels. K tiles are staged once in
// 12 KiB of shared memory, and only the valid output tail is committed.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(128), entry_point_name = "xmx"))]
pub fn xmx(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(local_invocation_index)] lane: u32,
    #[spirv(push_constant)] p: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] w: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
    #[spirv(workgroup)] sa: &mut [[f16; 128]; 16],
    #[spirv(workgroup)] sb: &mut [[f16; 256]; 16],
    #[spirv(workgroup)] sc: &mut [[f32; 128]; 16],
    #[spirv(workgroup)] zeros: &mut [f32; 128],
) {
    let rows = p.count;
    let tokens = p.first;
    let cols = p.cols;
    let out0 = group.x * 64;
    let token0 = group.y * 32;
    let a0 = (sg >> 2) * 8;
    let b0 = (sg & 3) * 4;
    unsafe {
        *zeros.index_unchecked_mut(lane as usize) = 0.0;
    }
    sync();
    let mut sum0 = unsafe { load_tile::<Acc, _, _, 0>(zeros) };
    let mut sum1 = sum0;
    let mut base = 0;
    while base < cols {
        let k = (lane & 15) * 4;
        let mut r = lane >> 4;
        while r < 64 {
            let val = if out0 + r < rows {
                unpack(w, p.format, out0 + r, base + k, cols, p.count)
            } else {
                Vec4::ZERO
            };
            let tile = (r >> 4) * 4 + (k >> 4);
            let idx = (r & 15) * 16 + (k & 15);
            scatter(unsafe { sb.index_unchecked_mut(tile as usize) }, idx, val);
            if r < 32 {
                let a = if token0 + r < tokens {
                    input(x, ((token0 + r) * cols + base + k) >> 2)
                } else {
                    Vec4::ZERO
                };
                let tile = (r >> 3) * 4 + (k >> 4);
                let idx = (r & 7) * 16 + (k & 15);
                scatter(unsafe { sa.index_unchecked_mut(tile as usize) }, idx, a);
            }
            r += 8;
        }
        sync();
        let mut part = 0;
        while part < 4 {
            unsafe {
                let b = load_tile::<B, _, _, 1>(sb.index_unchecked((b0 + part) as usize));
                let lo = load_tile::<A, _, _, 0>(sa.index_unchecked((a0 + part) as usize));
                let hi = load_tile::<A, _, _, 0>(sa.index_unchecked((a0 + 4 + part) as usize));
                sum0 = mul_add(lo, b, sum0);
                sum1 = mul_add(hi, b, sum1);
            }
            part += 1;
        }
        sync();
        base += 64;
    }
    unsafe {
        store_tile(sc.index_unchecked_mut((sg * 2) as usize), sum0);
        store_tile(sc.index_unchecked_mut((sg * 2 + 1) as usize), sum1);
    }
    sync();
    let mut i = 0;
    while i < 16 {
        let t = token0 + (i >> 3) * 16 + (i & 1) * 8 + (lane >> 4);
        let col = out0 + ((i >> 1) & 3) * 16 + (lane & 15);
        if t < tokens && col < rows {
            unsafe {
                *y.index_unchecked_mut((t * rows + col) as usize) = *sc
                    .index_unchecked(i as usize)
                    .index_unchecked(lane as usize);
            }
        }
        i += 1;
    }
}

// One 8x64 tile per workgroup, one 8x16 accumulator per SIMD16 subgroup.
// There is no second token tile. Each thread stages two 4-element chunks
// from different tokens, filling absent rows with zero before the barrier.
// The host provides the same pitched buffers as multi_mv. Only x is Vec4.
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(64), entry_point_name = "xmx_verify"))]
pub fn xmx_verify(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(subgroup_id)] sg: u32,
    #[spirv(local_invocation_index)] local: u32,
    #[spirv(push_constant)] p: &Multi,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] w: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] y: &mut [f32],
    #[spirv(workgroup)] sa: &mut [[f16; 128]; 4],
    #[spirv(workgroup)] sb: &mut [[f16; 256]; 16],
    #[spirv(workgroup)] sc: &mut [[f32; 128]; 4],
    #[spirv(workgroup)] zeros: &mut [f32; 128],
) {
    let out0 = group.x * 64;
    let cols = p.cols;
    if p.n < 2
        || p.n > 8
        || out0 >= p.count
        || cols == 0
        || cols & 63 != 0
        || p.x_stride < cols
        || p.x_stride & 3 != 0
        || p.y_stride < p.count
        || (p.format != 1 && ((p.format != 3 && p.format != 4) || cols & 255 != 0))
    {
        return;
    }
    unsafe {
        *zeros.index_unchecked_mut(local as usize) = 0.;
        *zeros.index_unchecked_mut(local as usize + 64) = 0.;
    }
    sync();
    let mut sum = unsafe { load_tile::<Acc, _, _, 0>(zeros) };
    let k = (local & 15) * 4;
    let part = k >> 4;
    let r0 = local >> 4;
    let mut base = 0;
    while base < cols {
        let mut t = r0;
        while t < 8 {
            let a = if t < p.n {
                input(x, t * (p.x_stride >> 2) + ((base + k) >> 2))
            } else {
                Vec4::ZERO
            };
            scatter(
                unsafe { sa.index_unchecked_mut(part as usize) },
                t * 16 + (k & 15),
                a,
            );
            t += 4;
        }
        let mut r = r0;
        while r < 64 {
            let b = if out0 + r < p.count {
                unpack(w, p.format, out0 + r, base + k, cols, p.count)
            } else {
                Vec4::ZERO
            };
            let tile = (r >> 4) * 4 + part;
            let offset = (r & 15) * 16 + (k & 15);
            scatter(unsafe { sb.index_unchecked_mut(tile as usize) }, offset, b);
            r += 4;
        }
        sync();
        let mut j = 0;
        while j < 4 {
            unsafe {
                let a = load_tile::<A, _, _, 0>(sa.index_unchecked(j as usize));
                let b = load_tile::<B, _, _, 1>(sb.index_unchecked((sg * 4 + j) as usize));
                sum = mul_add(a, b, sum);
            }
            j += 1;
        }
        sync();
        base += 64;
    }
    unsafe { store_tile(sc.index_unchecked_mut(sg as usize), sum) };
    sync();
    // Read all four subgroup tiles in output-channel order. One contiguous
    // group store per token, leaving any inter-row padding untouched.
    let row = out0 + local;
    if row < p.count {
        let tile = unsafe { sc.index_unchecked((local >> 4) as usize) };
        let mut t = 0;
        while t < p.n {
            unsafe {
                *y.index_unchecked_mut((t * p.y_stride + row) as usize) =
                    *tile.index_unchecked((t * 16 + (local & 15)) as usize);
            }
            t += 1;
        }
    }
}
