//! Layer-major prefill. Each linear projection sees all rows of the chunk.
//! The recurrent and attention updates remain causal across chunk boundaries.
use super::*;

impl Qwen4Exec {
    pub(super) fn mm(&self, m: &Mat, x: &[f32], n: usize) -> Vec<f32> {
        let _profile = crate::profile::matrix("mm", &m.info.name, n);
        assert_eq!(x.len(), m.k() * n);
        let mut y = vec![0.; m.rows() * n];
        #[cfg(feature = "vulkan")]
        if let Some(dev) = &self.gpu {
            match dev.try_mm(&m.info, x, &mut y) {
                Ok(true) => return y,
                Ok(false) => {}
                Err(e) => dev.disable_after_error(e),
            }
        }
        gemv::gemm(m.info.ty, self.data(m), x, &mut y, m.k(), m.rows(), n);
        y
    }

    pub(super) fn hc_batch(&self, h: &Hc, res: &[Vec<f32>]) -> (Vec<f32>, Vec<f32>) {
        let (n, d, c) = (res.len(), self.n_embd, self.hc);
        let r = c * d;
        let mut norm = vec![0.; n * r];
        norm.par_chunks_exact_mut(r)
            .zip(res.par_iter())
            .for_each(|(to, v)| {
                for ((src, w), dst) in v
                    .chunks_exact(d)
                    .zip(h.norm.chunks_exact(d))
                    .zip(to.chunks_exact_mut(d))
                {
                    ops::rms_norm(src, w, dst, self.eps);
                }
            });
        let down = h.down_inject.as_ref().expect("body mixer");
        let hidden = h.up.k();
        let mut lo = self.mm(down, &norm, n);
        let inv = (c as f32).recip();
        let mut inject = Vec::with_capacity(n * c);
        for i in 0..n {
            let off = i * (hidden + c);
            inject.extend(lo[off + hidden..off + hidden + c].iter().map(|v| v * inv));
            for j in 0..hidden {
                lo[i * hidden + j] = silu(lo[off + j] * inv);
            }
        }
        lo.truncate(n * hidden);
        let gate = self.mm(&h.up, &lo, n);
        let mut mixed = vec![0.; n * d];
        mixed
            .par_chunks_exact_mut(d)
            .enumerate()
            .for_each(|(i, dst)| {
                for s in 0..c {
                    let off = i * r + s * d;
                    for ((a, &b), &v) in dst
                        .iter_mut()
                        .zip(&norm[off..off + d])
                        .zip(&gate[off..off + d])
                    {
                        *a += b * sigmoid(v);
                    }
                }
                dst.iter_mut().for_each(|v| *v *= inv);
            });
        (mixed, inject)
    }

    pub(super) fn linear_batch(&mut self, il: usize, input: &[f32], n: usize) -> Vec<f32> {
        let Mixer::Linear {
            qkvz,
            beta_alpha,
            conv1d,
            dt_bias,
            a,
            norm,
            out,
        } = &self.layers[il].mixer
        else {
            unreachable!()
        };
        let (kh, vh, d) = (self.ssm_k_heads, self.ssm_v_heads, self.ssm_dim);
        let (kc, vc) = (kh * d, vh * d);
        let channels = 2 * kc + vc;
        let combined = self.mm(qkvz, input, n);
        let ba = self.mm(beta_alpha, input, n);
        let timer = crate::profile::measure("batch.conv");
        let mut conv = vec![0.; channels * n];
        conv::run(
            &combined,
            conv1d,
            &mut self.st.conv[il],
            &mut conv,
            channels,
            self.ssm_conv,
            channels + vc,
        );
        drop(timer);
        let timer = crate::profile::measure("batch.gdn");
        // A worker retains its entire 64-KiB state for all tokens in this chunk.
        let mut heads = vec![0.; n * vc];
        let eps = self.eps;
        self.st.ssm[il]
            .par_chunks_exact_mut(d * d)
            .zip(heads.par_chunks_exact_mut(n * d))
            .enumerate()
            .for_each(|(h, (state, outputs))| {
                let key = (h % kh) * d;
                let mut q = vec![0.; d];
                let mut k = vec![0.; d];
                for t in 0..n {
                    let x = &conv[t * channels..(t + 1) * channels];
                    let q0 = &x[key..key + d];
                    let k0 = &x[kc + key..kc + key + d];
                    let v = &x[2 * kc + h * d..2 * kc + (h + 1) * d];
                    let qs = (q0.iter().map(|v| v * v).sum::<f32>() + eps).sqrt().recip()
                        * (d as f32).sqrt().recip();
                    let ks = (k0.iter().map(|v| v * v).sum::<f32>() + eps).sqrt().recip();
                    for j in 0..d {
                        q[j] = q0[j] * qs;
                        k[j] = k0[j] * ks;
                    }
                    let ab = ba[t * 2 * vh + vh + h] + dt_bias[h];
                    let sp = if ab > 20. { ab } else { (1. + ab.exp()).ln() };
                    let g = (sp * a[h]).exp();
                    let b = sigmoid(ba[t * 2 * vh + h]);
                    let y = &mut outputs[t * d..(t + 1) * d];
                    for ((row, yy), &vv) in state.chunks_exact_mut(d).zip(y.iter_mut()).zip(v) {
                        *yy = delta_row(row, &q, &k, vv, g, b);
                    }
                    let z = t * (channels + vc) + channels + h * d;
                    let sc = (y.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps)
                        .sqrt()
                        .recip();
                    for j in 0..d {
                        y[j] = y[j] * sc * norm[j] * sigmoid(combined[z + j]);
                    }
                }
            });
        drop(timer);
        let mut mixed = vec![0.; n * vc];
        for t in 0..n {
            for h in 0..vh {
                let dst = t * vc + h * d;
                let src = (h * n + t) * d;
                mixed[dst..dst + d].copy_from_slice(&heads[src..src + d]);
            }
        }
        self.mm(out, &mixed, n)
    }

    pub(super) fn attention_batch(
        &mut self,
        il: usize,
        input: &[f32],
        start: usize,
        n: usize,
    ) -> Vec<f32> {
        let (nh, nkv, d) = (self.n_head, self.n_head_kv, self.head_dim);
        let qd = nh * d;
        let kd = nkv * d;
        let Mixer::Full {
            q,
            k,
            v,
            q_norm,
            k_norm,
            idx,
            ..
        } = &self.layers[il].mixer
        else {
            unreachable!()
        };
        let raw = self.mm(q, input, n);
        let mut keys = self.mm(k, input, n);
        let values = self.mm(v, input, n);
        let index_keys = idx.as_ref().map(|w| self.mm(&w.k_proj, input, n));
        let index_queries = idx
            .as_ref()
            .filter(|_| start + n > self.idx_top_k)
            .map(|w| self.mm(&w.q_proj, input, n));
        let mut queries = vec![0.; qd * n];
        for t in 0..n {
            let query = &mut queries[t * qd..(t + 1) * qd];
            for h in 0..nh {
                let p = (t * nh + h) * 2 * d;
                query[h * d..(h + 1) * d].copy_from_slice(&raw[p..p + d]);
            }
            let key = &mut keys[t * kd..(t + 1) * kd];
            ops::rms_norm_heads(query, q_norm, nh, d, self.eps);
            ops::rms_norm_heads(key, k_norm, nkv, d, self.eps);
            let pos = self.st.rope_pos[start + t];
            self.rope_at(query, nh, d, pos);
            self.rope_at(key, nkv, d, pos);
        }
        let mut mixed = Vec::with_capacity(n * qd);
        let id = self.idx_dim;
        let iq = id * self.idx_heads;
        let timer = crate::profile::measure("batch.qsa");
        let mut selections = Vec::with_capacity(n);
        for t in 0..n {
            let pos = start + t;
            let sel = self.indexer_inner(
                il,
                &input[t * self.n_embd..(t + 1) * self.n_embd],
                pos,
                index_keys.as_ref().map(|ks| &ks[t * id..(t + 1) * id]),
                index_queries.as_ref().map(|qs| &qs[t * iq..(t + 1) * iq]),
            );
            self.st.kv_k[il].push(&keys[t * kd..(t + 1) * kd]);
            self.st.kv_v[il].push(&values[t * kd..(t + 1) * kd]);
            selections.push(sel.unwrap_or_else(|| (0..=pos).collect()));
        }
        // The indexer only produced positions up to each query's own position.
        let (kc, vc) = (&self.st.kv_k[il], &self.st.kv_v[il]);
        mixed.resize(n * qd, 0.);
        mixed
            .par_chunks_exact_mut(qd)
            .enumerate()
            .for_each(|(t, dst)| {
                let q = &queries[t * qd..(t + 1) * qd];
                let att = crate::kv::attention(q, &selections[t], kc, vc, nkv, d);
                for h in 0..nh {
                    let p = (t * nh + h) * 2 * d + d;
                    for j in 0..d {
                        dst[h * d + j] = att[h * d + j] * sigmoid(raw[p + j]);
                    }
                }
            });
        drop(timer);
        let Mixer::Full { o, .. } = &self.layers[il].mixer else {
            unreachable!()
        };
        self.mm(o, &mixed, n)
    }
}

/// SIMD-friendly parallel partial sums. The same update is used by decode and prefill.
#[inline]
pub(super) fn delta_row(row: &mut [f32], q: &[f32], k: &[f32], v: f32, g: f32, b: f32) -> f32 {
    debug_assert_eq!(row.len(), 128);
    let row: &mut [f32; 128] = row.try_into().unwrap();
    let k: &[f32; 128] = k.try_into().unwrap();
    let q: &[f32; 128] = q.try_into().unwrap();
    let mut dot = [0f32; 8];
    for i in (0..128).step_by(8) {
        for j in 0..8 {
            row[i + j] *= g;
            dot[j] += row[i + j] * k[i + j];
        }
    }
    let diff = (v - dot.into_iter().sum::<f32>()) * b;
    let mut z = [0f32; 8];
    for i in (0..128).step_by(8) {
        for j in 0..8 {
            row[i + j] += k[i + j] * diff;
            z[j] += row[i + j] * q[i + j];
        }
    }
    z.into_iter().sum()
}
