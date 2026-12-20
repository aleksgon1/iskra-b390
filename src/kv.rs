//! Qwen4 grouped-query attention over the positions chosen by the QSA indexer.
use half::f16;
use rayon::prelude::*;

const PAGE: usize = 128;
const D: usize = 256;
const KV_HEADS: usize = 2;
const GROUP: usize = 8;
const BLOCK: usize = 32;
const HEAD_BLOCKS: usize = D / BLOCK;
type Row = [Q8; KV_HEADS * HEAD_BLOCKS];

#[derive(Clone, Copy)]
#[repr(C)]
struct Q8 {
    scale: f16,
    codes: [i8; BLOCK],
}
const _: () = assert!(size_of::<Q8>() == 34);

impl Q8 {
    #[inline]
    fn encode(x: &[f32]) -> Self {
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { d.recip() } else { 0.0 };
        Self {
            scale: f16::from_f32(d),
            codes: std::array::from_fn(|i| (x[i] * inv).round() as i8),
        }
    }
}

#[derive(Default)]
pub struct Kv {
    pages: Vec<Vec<Row>>,
    len: usize,
}

impl Kv {
    #[cfg(feature = "vulkan")]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    // Store only populated rows. Convert one page at a time, explicitly
    // encoding the fp16 scale and signed bytes without transmuting structs.
    pub(crate) fn write_pages(
        &self,
        w: &mut impl std::io::Write,
        rows: usize,
    ) -> std::io::Result<()> {
        if self.len != rows {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "KV length",
            ));
        }
        let mut buf = Vec::with_capacity(PAGE * size_of::<Row>());
        for page in &self.pages {
            buf.clear();
            for b in page.iter().flatten() {
                buf.extend_from_slice(&b.scale.to_bits().to_le_bytes());
                buf.extend_from_slice(&b.codes.map(|x| x as u8));
            }
            w.write_all(&buf)?;
        }
        Ok(())
    }

    pub(crate) fn read_pages(r: &mut impl std::io::Read, rows: usize) -> std::io::Result<Self> {
        let mut kv = Self::default();
        let mut buf = vec![0u8; PAGE * size_of::<Row>()];
        for start in (0..rows).step_by(PAGE) {
            let n = (rows - start).min(PAGE);
            let bytes = &mut buf[..n * size_of::<Row>()];
            r.read_exact(bytes)?;
            let mut page = Vec::with_capacity(PAGE);
            for data in bytes.chunks_exact(size_of::<Row>()) {
                let row: Row = std::array::from_fn(|i| {
                    let b = &data[i * size_of::<Q8>()..];
                    Q8 {
                        scale: f16::from_bits(u16::from_le_bytes([b[0], b[1]])),
                        codes: std::array::from_fn(|j| b[j + 2] as i8),
                    }
                });
                if row
                    .iter()
                    .any(|b| !b.scale.is_finite() || b.scale < f16::ZERO)
                {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "KV scale",
                    ));
                }
                page.push(row);
            }
            kv.pages.push(page);
        }
        kv.len = rows;
        Ok(kv)
    }

    pub(crate) fn synthetic_prefix(&mut self, n: usize, marker: usize, scale: f32) {
        self.clear();
        let blank = [Q8 {
            scale: f16::ZERO,
            codes: [0; BLOCK],
        }; KV_HEADS * HEAD_BLOCKS];
        for start in (0..n).step_by(PAGE) {
            let mut page = Vec::with_capacity(PAGE);
            page.resize((n - start).min(PAGE), blank);
            self.pages.push(page);
        }
        self.len = n;
        self.pages[marker / PAGE][marker % PAGE].fill(Q8::encode(&[scale; BLOCK]));
    }
    pub(crate) fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        self.pages.truncate(len.div_ceil(PAGE));
        if !len.is_multiple_of(PAGE) {
            self.pages.last_mut().unwrap().truncate(len % PAGE);
        }
        self.len = len;
    }

    pub fn push(&mut self, row: &[f32]) {
        assert_eq!(row.len(), KV_HEADS * D);
        if self.len.is_multiple_of(PAGE) {
            self.pages.push(Vec::with_capacity(PAGE));
        }
        let encoded = std::array::from_fn(|i| Q8::encode(&row[i * BLOCK..(i + 1) * BLOCK]));
        self.pages[self.len / PAGE].push(encoded);
        self.len += 1;
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn export(&self, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.len * 512);
        for (t, row) in dst.chunks_exact_mut(512).enumerate() {
            for (h, head) in row.as_chunks_mut::<256>().0.iter_mut().enumerate() {
                self.decode(t, h, head);
            }
        }
    }
    pub fn clear(&mut self) {
        self.pages.clear();
        self.len = 0;
    }

    #[inline]
    fn decode(&self, t: usize, head: usize, out: &mut [f32; D]) {
        let row = &self.pages[t / PAGE][t % PAGE];
        let blocks = &row[head * HEAD_BLOCKS..(head + 1) * HEAD_BLOCKS];
        for (dst, b) in out.chunks_exact_mut(BLOCK).zip(blocks) {
            let scale = b.scale.to_f32();
            for (y, &x) in dst.iter_mut().zip(&b.codes) {
                *y = scale * f32::from(x);
            }
        }
    }
}

// Independent lanes permit SIMD without reassociating floating-point expressions
// across tokens. With D=256 the usual 1/sqrt(D) factor is exactly 1/16.
#[inline]
fn score(q: &[f32; D], k: &[f32; D]) -> f32 {
    let mut acc = [0f32; 8];
    for i in (0..D).step_by(8) {
        for j in 0..8 {
            acc[j] = q[i + j].mul_add(k[i + j], acc[j]);
        }
    }
    acc.into_iter().sum::<f32>() * (1.0 / 16.0)
}

struct Tile {
    max: [f32; GROUP],
    sum: [f32; GROUP],
    weighted: [[f32; D]; GROUP],
}

// One K or V head is unpacked once per selected position, then shared by
// eight query heads. The only score matrix lives on the stack for this tile.
fn tile(q: &[[f32; D]], ts: &[usize], head: usize, k: &Kv, v: &Kv) -> Tile {
    let mut part = Tile {
        max: [f32::NEG_INFINITY; GROUP],
        sum: [0.0; GROUP],
        weighted: [[0.0; D]; GROUP],
    };
    let mut scores = [[0.0; GROUP]; PAGE];
    let mut row = [0.0; D];
    for (&t, s) in ts.iter().zip(&mut scores) {
        k.decode(t, head, &mut row);
        for h in 0..GROUP {
            s[h] = score(&q[h], &row);
            part.max[h] = part.max[h].max(s[h]);
        }
    }
    for (&t, s) in ts.iter().zip(&scores) {
        v.decode(t, head, &mut row);
        for h in 0..GROUP {
            let w = (s[h] - part.max[h]).exp();
            part.sum[h] += w;
            for (y, &x) in part.weighted[h].iter_mut().zip(&row) {
                *y = w.mul_add(x, *y);
            }
        }
    }
    part
}

// Interleave heads without interleaving terms of the same dot product.
// This is the same Q8 storage, scale, per-lane FMA and scalar exp as tile().
#[cfg(target_arch = "x86_64")]
mod simd {
    use super::*;
    use std::arch::x86_64::*;

    const _: () = assert!(GROUP == 8 && BLOCK == 32 && D == 256);
    type Blocks = [Q8; HEAD_BLOCKS];

    #[inline]
    pub(super) fn available() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }

    #[inline]
    fn blocks(cache: &Kv, t: usize, head: usize) -> &Blocks {
        let row = &cache.pages[t / PAGE][t % PAGE];
        &row.as_chunks::<HEAD_BLOCKS>().0[head]
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn unpack(codes: &[i8; 8], scale: __m256) -> __m256 {
        // SAFETY: loadl reads exactly eight bytes, with no alignment requirement.
        let bytes = unsafe { _mm_loadl_epi64(codes.as_ptr().cast()) };
        _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn transpose(a: __m256, b: __m256, c: __m256, d: __m256) -> [__m256; 4] {
        // Two independent 4x4 transposes in the 128-bit halves.
        let ab0 = _mm256_unpacklo_ps(a, b);
        let ab1 = _mm256_unpackhi_ps(a, b);
        let cd0 = _mm256_unpacklo_ps(c, d);
        let cd1 = _mm256_unpackhi_ps(c, d);
        [
            _mm256_shuffle_ps::<0x44>(ab0, cd0),
            _mm256_shuffle_ps::<0xee>(ab0, cd0),
            _mm256_shuffle_ps::<0x44>(ab1, cd1),
            _mm256_shuffle_ps::<0xee>(ab1, cd1),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn scores(q: &[[f32; D]; GROUP], key: &Blocks) -> [f32; GROUP] {
        let mut acc = [_mm256_setzero_ps(); GROUP];
        for (i, block) in key.iter().enumerate() {
            let scale = _mm256_set1_ps(block.scale.to_f32());
            for (j, codes) in block.codes.as_chunks::<8>().0.iter().enumerate() {
                let x = unpack(codes, scale);
                let offset = i * BLOCK + j * 8;
                for h in 0..GROUP {
                    // SAFETY: i < D/32 and j < 4. The final load ends at D.
                    let query = unsafe { _mm256_loadu_ps(q[h].as_ptr().add(offset)) };
                    acc[h] = _mm256_fmadd_ps(query, x, acc[h]);
                }
            }
        }
        // Sum lanes 0,1,...,7 separately for all eight heads. A horizontal
        // reduction tree would round differently from score().sum::<f32>().
        let a = transpose(acc[0], acc[1], acc[2], acc[3]);
        let b = transpose(acc[4], acc[5], acc[6], acc[7]);
        let mut sum = _mm256_set1_ps(-0.0);
        for i in 0..4 {
            sum = _mm256_add_ps(sum, _mm256_permute2f128_ps::<0x20>(a[i], b[i]));
        }
        for i in 0..4 {
            sum = _mm256_add_ps(sum, _mm256_permute2f128_ps::<0x31>(a[i], b[i]));
        }
        let mut result = [0.0; GROUP];
        let scaled = _mm256_mul_ps(sum, _mm256_set1_ps(1.0 / 16.0));
        // SAFETY: result holds eight floats.
        unsafe { _mm256_storeu_ps(result.as_mut_ptr(), scaled) };
        result
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn unpack_block(block: &Q8) -> [__m256; 4] {
        let scale = _mm256_set1_ps(block.scale.to_f32());
        let chunks = block.codes.as_chunks::<8>().0;
        [
            unpack(&chunks[0], scale),
            unpack(&chunks[1], scale),
            unpack(&chunks[2], scale),
            unpack(&chunks[3], scale),
        ]
    }

    // Decode two V blocks once and share both across the eight heads.
    // A single load/store of each accumulator covers two consecutive FMAs.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn add_pair(
        dst: &mut [[f32; D]; GROUP],
        v0: &Blocks,
        v1: &Blocks,
        w0: &[f32; GROUP],
        w1: &[f32; GROUP],
    ) {
        for i in 0..HEAD_BLOCKS {
            let x0 = unpack_block(&v0[i]);
            let x1 = unpack_block(&v1[i]);
            for h in 0..GROUP {
                let a = _mm256_set1_ps(w0[h]);
                let b = _mm256_set1_ps(w1[h]);
                for j in 0..4 {
                    // SAFETY: this is a disjoint group of eight floats in
                    // block i of head h. The pointer is never assumed aligned.
                    unsafe {
                        let y = dst[h].as_mut_ptr().add(i * BLOCK + j * 8);
                        let first = _mm256_fmadd_ps(a, x0[j], _mm256_loadu_ps(y));
                        _mm256_storeu_ps(y, _mm256_fmadd_ps(b, x1[j], first));
                    }
                }
            }
        }
    }

    const STRIPE_ROWS: usize = 16;

    // Keep eight independent heads in registers for one eight-channel
    // stripe. Resolve each sparse row once. A 32-channel Q8 scale is shared
    // by its four stripes, even when the rows come from different KV pages.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn add_stripe(
        dst: &mut [[f32; D]; GROUP],
        values: &Kv,
        head: usize,
        positions: &[usize; STRIPE_ROWS],
        weights: &[[f32; GROUP]; STRIPE_ROWS],
    ) {
        let rows: [&Blocks; STRIPE_ROWS] =
            std::array::from_fn(|r| blocks(values, positions[r], head));
        for i in 0..HEAD_BLOCKS {
            let scales: [f32; STRIPE_ROWS] = std::array::from_fn(|r| rows[r][i].scale.to_f32());
            for j in 0..BLOCK / 8 {
                let offset = i * BLOCK + j * 8;
                let mut acc = [_mm256_setzero_ps(); GROUP];
                for h in 0..GROUP {
                    // SAFETY: offset + 8 <= HEAD_BLOCKS * BLOCK == D.
                    acc[h] = unsafe { _mm256_loadu_ps(dst[h].as_ptr().add(offset)) };
                }
                // No horizontal reduction or reassociation. For every
                // channel the FMAs consume selected positions in order.
                for r in 0..STRIPE_ROWS {
                    let codes = &rows[r][i].codes.as_chunks::<8>().0[j];
                    let x = unpack(codes, _mm256_set1_ps(scales[r]));
                    for h in 0..GROUP {
                        acc[h] = _mm256_fmadd_ps(_mm256_set1_ps(weights[r][h]), x, acc[h]);
                    }
                }
                for h in 0..GROUP {
                    // SAFETY: same eight valid, disjoint elements as above.
                    unsafe { _mm256_storeu_ps(dst[h].as_mut_ptr().add(offset), acc[h]) };
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn tile<const STRIPED: bool>(
        q: &[[f32; D]],
        ts: &[usize],
        head: usize,
        k: &Kv,
        v: &Kv,
    ) -> Tile {
        let q = q.first_chunk::<GROUP>().expect("query group");
        let mut part = Tile {
            max: [f32::NEG_INFINITY; GROUP],
            sum: [0.0; GROUP],
            weighted: [[0.0; D]; GROUP],
        };
        let mut weights = [[0.0; GROUP]; PAGE];
        let weights = &mut weights[..ts.len()];
        for (&t, row) in ts.iter().zip(weights.iter_mut()) {
            *row = scores(q, blocks(k, t, head));
            for h in 0..GROUP {
                part.max[h] = part.max[h].max(row[h]);
            }
        }
        for row in weights.iter_mut() {
            for h in 0..GROUP {
                row[h] = (row[h] - part.max[h]).exp();
                part.sum[h] += row[h];
            }
        }
        let processed = if STRIPED {
            let chunks = ts.as_chunks::<STRIPE_ROWS>().0;
            for (positions, w) in chunks.iter().zip(weights.as_chunks::<STRIPE_ROWS>().0) {
                add_stripe(&mut part.weighted, v, head, positions, w);
            }
            chunks.len() * STRIPE_ROWS
        } else {
            0
        };
        for (pair, w) in ts[processed..]
            .chunks_exact(2)
            .zip(weights[processed..].chunks_exact(2))
        {
            add_pair(
                &mut part.weighted,
                blocks(v, pair[0], head),
                blocks(v, pair[1], head),
                &w[0],
                &w[1],
            );
        }
        if ts.len() % 2 != 0 {
            // A partial QSA block can leave one real token. Do not append a
            // zero-weight FMA: even +0 could change a negative zero bit.
            let end = ts.len() - 1;
            let mut value = [0.0; D];
            v.decode(ts[end], head, &mut value);
            for h in 0..GROUP {
                for (y, &x) in part.weighted[h].iter_mut().zip(&value) {
                    *y = weights[end][h].mul_add(x, *y);
                }
            }
        }
        part
    }
}

pub fn attention(qh: &[f32], ts: &[usize], k: &Kv, v: &Kv, nkv: usize, hd: usize) -> Vec<f32> {
    assert_eq!((nkv, hd, qh.len()), (KV_HEADS, D, KV_HEADS * GROUP * D));
    // One selection for the whole attention call, never per Rayon task.
    let grouped = ts.len() > 32 && std::env::var_os("ISKRA_KV_SIMD").is_none_or(|v| v == "1");
    #[cfg(target_arch = "x86_64")]
    if grouped && std::env::var_os("ISKRA_KV_STRIPE").is_some_and(|v| v == "1") {
        return attention_impl::<true>(qh, ts, k, v, grouped);
    }
    attention_impl::<false>(qh, ts, k, v, grouped)
}

fn attention_impl<const STRIPED: bool>(
    qh: &[f32],
    ts: &[usize],
    k: &Kv,
    v: &Kv,
    grouped: bool,
) -> Vec<f32> {
    assert_eq!(k.len, v.len);
    let mut out = vec![0.0; qh.len()];
    if ts.is_empty() {
        return out;
    }
    let (queries, _) = qh.as_chunks::<D>();
    let n = ts.len().div_ceil(PAGE);
    #[cfg(target_arch = "x86_64")]
    let grouped = grouped && simd::available();
    #[cfg(not(target_arch = "x86_64"))]
    let _ = grouped;
    let compute = |task: usize| {
        let head = task / n;
        let start = (task % n) * PAGE;
        let selected = &ts[start..(start + PAGE).min(ts.len())];
        let q = &queries[head * GROUP..][..GROUP];
        #[cfg(target_arch = "x86_64")]
        if grouped {
            // SAFETY: simd::available checked AVX2 and FMA before dispatch.
            return unsafe { simd::tile::<STRIPED>(q, selected, head, k, v) };
        }
        tile(q, selected, head, k, v)
    };
    // Keep the short-prompt path free of Rayon dispatch and tile allocations.
    if ts.len() <= 32 {
        for head in 0..KV_HEADS {
            let part = compute(head);
            for h in 0..GROUP {
                let start = (head * GROUP + h) * D;
                let inv = part.sum[h].recip();
                for (y, &x) in out[start..start + D].iter_mut().zip(&part.weighted[h]) {
                    *y = x * inv;
                }
            }
        }
        return out;
    }
    // Ordered collection makes the reduction independent of Rayon scheduling.
    let parts: Vec<Tile> = (0..n * KV_HEADS).into_par_iter().map(compute).collect();
    for (head, group) in parts.chunks_exact(n).enumerate() {
        for h in 0..GROUP {
            let start = (head * GROUP + h) * D;
            let dst = &mut out[start..start + D];
            let max = group
                .iter()
                .map(|p| p.max[h])
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for p in group {
                // Renormalize both numerator and denominator to the global max.
                let scale = (p.max[h] - max).exp();
                sum += scale * p.sum[h];
                for (y, &x) in dst.iter_mut().zip(&p.weighted[h]) {
                    *y = scale.mul_add(x, *y);
                }
            }
            let inv = sum.recip();
            for y in dst {
                *y *= inv;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    fn simd_fixture(rows: usize) -> (Vec<f32>, Kv, Kv) {
        // Nonuniform scales, both signs, zero blocks and fp16 subnormal scales.
        let mut seed = 0x6f2d9b37_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32) as f32 * (1.0 / 2147483648.0)
        };
        let q = (0..KV_HEADS * GROUP * D).map(|_| next()).collect();
        let (mut k, mut v) = (Kv::default(), Kv::default());
        let scales = [0., 0.00002, 0.03125, 0.5, 1.5, 2.25, 5.5, 12.];
        for t in 0..rows {
            for cache in [&mut k, &mut v] {
                let values: [f32; KV_HEADS * D] =
                    std::array::from_fn(|i| next() * scales[(t + i / BLOCK) % scales.len()]);
                cache.push(&values);
            }
        }
        (q, k, v)
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn kv_simd_matches_tile() {
        if !simd::available() {
            return;
        }
        let (q, k, v) = simd_fixture(3 * PAGE + 1);
        let (heads, _) = q.as_chunks::<D>();
        let mut selected: Vec<_> = (0..k.len).map(|i| (i * 67 + 3) % k.len).collect();
        selected[..6].copy_from_slice(&[PAGE, PAGE - 1, PAGE, 0, 3 * PAGE, 1]);
        for head in 0..KV_HEADS {
            let queries = &heads[head * GROUP..][..GROUP];
            for size in [1, 2, 3, 7, 32, 33, 63, 64, PAGE - 1, PAGE] {
                let ts = &selected[..size];
                let old = tile(queries, ts, head, &k, &v);
                // SAFETY: checked both target features above.
                let new = unsafe { simd::tile::<false>(queries, ts, head, &k, &v) };
                assert_eq!(old.max.map(f32::to_bits), new.max.map(f32::to_bits));
                assert_eq!(old.sum.map(f32::to_bits), new.sum.map(f32::to_bits));
                for h in 0..GROUP {
                    for j in 0..D {
                        assert_eq!(
                            old.weighted[h][j].to_bits(),
                            new.weighted[h][j].to_bits(),
                            "positions={size} head={head}/{h} dimension={j}"
                        );
                    }
                }
            }
        }
        for size in [0, 1, 32, 33, PAGE, PAGE + 1, 2 * PAGE + 3, selected.len()] {
            let ts = &selected[..size];
            let old = attention_impl::<false>(&q, ts, &k, &v, false);
            let new = attention_impl::<false>(&q, ts, &k, &v, true);
            for i in 0..old.len() {
                assert_eq!(old[i].to_bits(), new[i].to_bits(), "positions={size} i={i}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn kv_stripe_matches_pair() {
        if !simd::available() {
            return;
        }
        let (q, k, v) = simd_fixture(4096 + 3);
        let heads = q.as_chunks::<D>().0;
        // Nonmonotonic selections and repeats catch any accidental reordering.
        let mut ts: Vec<_> = (0..PAGE).map(|i| (i * 139 + 7) % k.len).collect();
        ts[14..19].copy_from_slice(&[PAGE - 1, PAGE, PAGE - 1, 0, k.len - 1]);
        for head in 0..KV_HEADS {
            let queries = &heads[head * GROUP..][..GROUP];
            for size in (15..=33).chain([1, 2, 63, 96, 127, 128]) {
                // SAFETY: both AVX2 and FMA were detected above.
                let (pair, stripe) = unsafe {
                    (
                        simd::tile::<false>(queries, &ts[..size], head, &k, &v),
                        simd::tile::<true>(queries, &ts[..size], head, &k, &v),
                    )
                };
                assert_eq!(pair.max.map(f32::to_bits), stripe.max.map(f32::to_bits));
                assert_eq!(pair.sum.map(f32::to_bits), stripe.sum.map(f32::to_bits));
                for h in 0..GROUP {
                    assert_eq!(
                        pair.weighted[h].map(f32::to_bits),
                        stripe.weighted[h].map(f32::to_bits),
                        "positions={size} head={head}/{h}"
                    );
                }
            }
        }
        // 512 complete four-token pools plus the unpooled suffix.
        let selected: Vec<_> = (0..2051).map(|i| i / 4 * 8 + i % 4).collect();
        for size in [0, 33, 128, 129, 143, 144, 145, 2048, 2049, 2050, 2051] {
            let ts = &selected[..size];
            let pair = attention_impl::<false>(&q, ts, &k, &v, true);
            let stripe = attention_impl::<true>(&q, ts, &k, &v, true);
            for i in 0..pair.len() {
                assert_eq!(
                    pair[i].to_bits(),
                    stripe[i].to_bits(),
                    "positions={size} i={i}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "CPU-only Q8 tile and grouped attention microbenchmark; run in release mode"]
    fn kv_simd_bench() {
        bench_grouped::<false>();
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "CPU-only paired vs striped AVX2 Q8 attention; run in release mode"]
    fn kv_stripe_bench() {
        bench_grouped::<true>();
    }

    #[cfg(target_arch = "x86_64")]
    fn bench_grouped<const STRIPED: bool>() {
        use std::hint::black_box;
        use std::time::Instant;

        assert!(simd::available(), "requires AVX2 + FMA");
        let (q, k, v) = simd_fixture(if STRIPED { 65536 } else { 16384 });
        let heads = q.as_chunks::<D>().0;
        let (baseline, candidate) = if STRIPED {
            ("simd", "stripe")
        } else {
            ("old", "simd")
        };
        let strides: &[usize] = if STRIPED { &[4, 32, 128] } else { &[4, 32] };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(12)
            .build()
            .unwrap();
        for &stride in strides {
            // Same selected length and four-token groups. Compare compact
            // history with sparse accesses over a larger set of KV pages.
            let ts: Vec<usize> = (0..2048).map(|i| i / 4 * stride + i % 4).collect();
            // The existing SIMD benchmark uses the scalar baseline; the
            // stripe experiment compares against add_pair on the same data.
            let evaluate = |trial| {
                if trial {
                    attention_impl::<STRIPED>(black_box(&q), black_box(&ts), &k, &v, true)
                } else {
                    attention_impl::<false>(black_box(&q), black_box(&ts), &k, &v, STRIPED)
                }
            };
            let old = evaluate(false);
            let new = evaluate(true);
            assert!(
                old.iter()
                    .zip(&new)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            for full in [false, true] {
                let name = if full { "attention_12t" } else { "tile_1t" };
                let repeats = if full { 24usize } else { 6 };
                let measure = |trial: bool| {
                    let start = Instant::now();
                    for _ in 0..repeats {
                        if full {
                            black_box(evaluate(trial));
                        } else {
                            for g in 0..KV_HEADS {
                                let query = black_box(&heads[g * GROUP..][..GROUP]);
                                for positions in black_box(&ts).chunks(PAGE) {
                                    let part = if trial {
                                        // SAFETY: feature check at the start of the benchmark.
                                        unsafe {
                                            simd::tile::<STRIPED>(query, positions, g, &k, &v)
                                        }
                                    } else if STRIPED {
                                        // SAFETY: feature check at the start of the benchmark.
                                        unsafe { simd::tile::<false>(query, positions, g, &k, &v) }
                                    } else {
                                        tile(query, positions, g, &k, &v)
                                    };
                                    black_box(&part);
                                }
                            }
                        }
                    }
                    let calls = if full {
                        1
                    } else {
                        KV_HEADS * ts.len().div_ceil(PAGE)
                    };
                    start.elapsed().as_secs_f64() * 1e6 / (repeats * calls) as f64
                };
                let sample = |trial| {
                    if full {
                        pool.install(|| measure(trial))
                    } else {
                        measure(trial)
                    }
                };
                // Untimed setup and a warm-up per variant. Balance clock
                // drift with alternating orders within the same process.
                sample(false);
                sample(true);
                let mut us = [0.; 2];
                for _ in 0..2 {
                    for trial in [false, true, true, false, true, false, false, true] {
                        us[usize::from(trial)] += sample(trial) / 8.;
                    }
                }
                eprintln!(
                    "Q8 {name} selected=2048 stride={stride} {baseline}={:.3} us {candidate}={:.3} us speedup={:.3}x",
                    us[0],
                    us[1],
                    us[0] / us[1]
                );
            }
        }
    }

    #[test]
    fn q8_cache_roundtrip_and_corruption() {
        let mut kv = Kv::default();
        for i in 0..=PAGE {
            kv.push(&std::array::from_fn::<_, 512, _>(|j| (i + j) as f32 - 350.));
        }
        let mut bytes = Vec::new();
        kv.write_pages(&mut bytes, PAGE + 1).unwrap();
        assert_eq!(bytes.len(), (PAGE + 1) * 544);
        let mut restored = Kv::read_pages(&mut &bytes[..], PAGE + 1).unwrap();
        let mut actual = Vec::new();
        restored.write_pages(&mut actual, PAGE + 1).unwrap();
        assert_eq!(actual, bytes);
        restored.push(&[0.; 512]);
        assert_eq!(restored.len, PAGE + 2);
        assert!(Kv::read_pages(&mut &bytes[..bytes.len() - 1], PAGE + 1).is_err());
        bytes[..2].copy_from_slice(&f16::NAN.to_bits().to_le_bytes());
        assert!(Kv::read_pages(&mut &bytes[..], PAGE + 1).is_err());
    }

    #[test]
    fn q8_page_boundary_and_clear() {
        let mut kv = Kv::default();
        for i in 0..=PAGE {
            let mut row = [0.0; KV_HEADS * D];
            row[D] = i as f32;
            row[D + 1] = -(i as f32) / 3.0;
            kv.push(&row);
        }
        assert_eq!(kv.pages.len(), 2);
        assert_eq!(kv.pages[0].len(), PAGE);
        assert_eq!(kv.pages[1].len(), 1);
        let mut x = [1.0; D];
        for i in [0, PAGE - 1, PAGE] {
            kv.decode(i, 1, &mut x);
            assert!((x[0] - i as f32).abs() < 0.07);
            assert!((x[1] + i as f32 / 3.0).abs() < 0.55);
            assert!(x[2..].iter().all(|&v| v == 0.0));
        }
        kv.clear();
        assert!(kv.pages.is_empty());
        kv.push(&[0.0; KV_HEADS * D]);
        assert_eq!(kv.len, 1);
        kv.decode(0, 1, &mut x);
        assert_eq!(x, [0.0; D]);
    }

    #[test]
    fn payload_262144_positions() {
        let positions = 262_144usize;
        let pages = positions.div_ceil(PAGE);
        assert_eq!(pages, 2048);
        assert_eq!(size_of::<Row>(), 544);
        let per_cache = pages * PAGE * size_of::<Row>();
        assert_eq!(per_cache, 136 * 1024 * 1024);
        assert_eq!(2 * 10 * per_cache, 2720 * 1024 * 1024);
    }

    #[test]
    fn sparse_grouped_softmax_matches_scalar_reference() {
        let (mut k, mut v) = (Kv::default(), Kv::default());
        for t in 0..300 {
            let keys: [f32; 512] = std::array::from_fn(|i| ((i + 7 * t) as f32 * 0.024).cos());
            let vals: [f32; 512] = std::array::from_fn(|i| ((3 * i + t) as f32 * 0.013).sin());
            k.push(&keys);
            v.push(&vals);
        }
        let q: [f32; 4096] = std::array::from_fn(|i| (i as f32 * 0.025).sin());
        let selected: Vec<_> = (0..300).rev().filter(|t| t % 5 != 0).collect();
        for ts in [&selected[..5], &selected[..128], &selected[..]] {
            let actual = attention(&q, ts, &k, &v, 2, D);
            for h in 0..16 {
                let mut row = [0.0; D];
                let query = &q[h * D..(h + 1) * D];
                let scores: Vec<_> = ts
                    .iter()
                    .map(|&t| {
                        k.decode(t, h / GROUP, &mut row);
                        query
                            .iter()
                            .zip(&row)
                            .map(|(&x, &y)| x as f64 * y as f64)
                            .sum::<f64>()
                            / 16.0
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut denom = 0.0;
                let mut expected = [0.0; D];
                for (&t, s) in ts.iter().zip(scores) {
                    let w = (s - max).exp();
                    denom += w;
                    v.decode(t, h / GROUP, &mut row);
                    for i in 0..D {
                        expected[i] += w * row[i] as f64;
                    }
                }
                for i in 0..D {
                    assert!((actual[h * D + i] as f64 - expected[i] / denom).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn extreme_logits_in_second_tile() {
        let (mut k, mut v) = (Kv::default(), Kv::default());
        for i in 0..=PAGE {
            k.push(&[if i < PAGE { -127.0 } else { 127.0 }; 512]);
            v.push(&[if i < PAGE { -127.0 } else { 63.5 }; 512]);
        }
        let ts: Vec<_> = (0..=PAGE).collect();
        let y = attention(&[100.0; 4096], &ts, &k, &v, 2, D);
        assert!(y.iter().all(|&v| v == 63.5));
    }
}
