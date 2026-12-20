//! Qwen4 inference for Iskra. Adapted from Mechres/Ocak, commit
//! 68f84bd8fc7405d7e097debc6383a39dda4b3807. See vendor/LICENSE-OCAK.
//! Changes include a paged Q8 KV store, bounded raw index keys, dispatch to
//! Rust Vulkan kernels, CPU expert batching and incremental text sessions.
#[cfg(feature = "vulkan")]
use crate::device::Offload;
use crate::kv::Kv;
mod activation;
mod batch;
mod cache;
mod context;
mod conv;
pub(crate) mod resident;
#[cfg(feature = "vulkan")]
pub(crate) mod graph;
pub mod mtp;

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("{0}")]
    Unsupported(String),
    #[error("{0}")]
    Context(String),
    #[cfg(feature = "vulkan")]
    #[error("GPU: {0}")]
    Device(String),
}
use ocak_cpu::{gemv, ops};
use ocak_gguf::quant::dequantize_row;
use ocak_gguf::{GgufFile, TensorInfo};
use rayon::prelude::*;
use std::sync::Arc;

fn gemv_serial(ty: ocak_gguf::GgmlType, w: &[u8], x: &[f32], y: &mut [f32], k: usize, m: usize) {
    gemv::gemm_serial(ty, w, x, y, k, m, 1)
}
fn unsupported(msg: impl Into<String>) -> EngineError {
    EngineError::Unsupported(msg.into())
}

// A restored prefix normally fills the entire allocation. Keep amortized
// growth but never ask Vec to double past the final pooled key count.
fn append_pool(index: &mut Vec<f32>, row: &[f32], max_rows: usize) {
    let needed = index.len() + row.len();
    if needed > index.capacity() {
        let target = needed
            .max(index.capacity().saturating_mul(2))
            .min(max_rows * row.len());
        debug_assert!(target >= needed);
        index.reserve_exact(target - index.len());
    }
    index.extend_from_slice(row);
}

#[test]
fn restored_pool_reserves_no_more_than_its_window() {
    let mut index = vec![0.; 127 * 128];
    append_pool(&mut index, &[1.; 128], 129);
    assert_eq!(index.len(), 128 * 128);
    assert!(index.capacity() <= 129 * 128);
    append_pool(&mut index, &[2.; 128], 129);
    assert_eq!(index.len(), 129 * 128);
    assert_eq!(index[128 * 128], 2.);
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + activation::exp(-x))
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + activation::exp(-x))
}

/// A weight matrix (or a stack of them, for experts) living in the mmapped GGUF.
pub(crate) struct Mat {
    pub(crate) info: TensorInfo,
}

impl Mat {
    fn k(&self) -> usize {
        self.info.ne[0] as usize
    }
    fn rows(&self) -> usize {
        self.info.ne[1] as usize
    }
}

pub(crate) struct Hc {
    pub(crate) norm: Vec<f32>,
    pub(crate) down_inject: Option<Mat>,
    pub(crate) down: Option<Mat>,
    pub(crate) up: Mat,
}

pub(crate) struct Ple {
    pub(crate) key: Mat,
    pub(crate) value: Mat,
    pub(crate) norm_key: Vec<f32>,
    pub(crate) norm_query: Vec<f32>,
    pub(crate) norm_conv: Vec<f32>,
    /// `[channel][kernel]`.
    pub(crate) conv: Vec<f32>,
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum Mixer {
    Linear {
        qkvz: Mat,
        conv1d: Vec<f32>,
        dt_bias: Vec<f32>,
        a: Vec<f32>,
        beta_alpha: Mat,
        norm: Vec<f32>,
        out: Mat,
    },
    Full {
        q: Mat,
        k: Mat,
        v: Mat,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        o: Mat,
        idx: Option<IdxW>,
    },
}

/// Sparse-attention indexer of a full-attention layer (Qwen sparse attention): scores blocks of `kpool` tokens
/// by pooled indexer keys and keeps the best `top_k / kpool` of them (plus the token's own partial block).
pub(crate) struct IdxW {
    pub(crate) q_proj: Mat,
    pub(crate) k_proj: Mat,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
}

pub(crate) struct Ffn {
    pub(crate) router: Mat,
    pub(crate) gate_exps: Mat,
    pub(crate) up_exps: Mat,
    pub(crate) down_exps: Mat,
    pub(crate) gate_sh: Mat,
    pub(crate) up_sh: Mat,
    pub(crate) down_sh: Mat,
    pub(crate) gate_sh_inp: Vec<f32>,
}

pub(crate) struct Layer {
    pub(crate) hc_attn: Hc,
    pub(crate) hc_ffn: Hc,
    pub(crate) mixer: Mixer,
    pub(crate) ffn: Ffn,
    pub(crate) ple: Option<Ple>,
}

struct PleHash {
    ngram: usize,
    per_gram: usize,
    conv_kernel: usize,
    eos: u32,
    multipliers: Vec<u64>,
    offsets: Vec<u64>,
    vocab: Vec<u64>,
}

#[derive(Default)]
pub(crate) struct State {
    pub(crate) conv: Vec<Vec<f32>>,
    pub(crate) ssm: Vec<Vec<f32>>,
    pub(crate) kv_k: Vec<Kv>,
    pub(crate) kv_v: Vec<Kv>,
    /// Raw indexer keys per position and pooled (normed, rotated) keys per complete block, per full layer.
    pub(crate) idx_k: Vec<Vec<f32>>,
    pub(crate) idx_p: Vec<Vec<f32>>,
    pub(crate) toks: Vec<u32>,
    /// Multimodal RoPE position triple (t, h, w) of every cached position.
    pub(crate) rope_pos: Vec<[i32; 3]>,
    /// Last `(conv_kernel - 1) * ngram` normalized PLE vectors, oldest first.
    pub(crate) ple_hist: std::collections::VecDeque<Vec<f32>>,
}

pub struct Qwen4Exec {
    #[cfg(feature = "vulkan")]
    pending228: Option<cache::warm228::Pending>,
    #[cfg(feature = "vulkan")]
    bg_read228: Option<f64>,
    mtp_residual: Vec<f32>,
    verify_rows: Option<Vec<Vec<f32>>>,
    #[cfg(feature = "vulkan")]
    draft_prefix: Option<mtp::PromptTail>,
    #[cfg(feature = "vulkan")]
    gpu: Option<Offload>,
    #[cfg(feature = "vulkan")]
    mtp_cache: Option<Box<mtp::Draft>>,
    prof: [f64; 6],
    g: Arc<GgufFile>,
    layers: Vec<Layer>,
    tok_embd: Mat,
    output: Mat,
    ple_table: Option<Mat>,
    ple_hash: Option<PleHash>,
    head: Hc,
    st: State,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    n_embd: usize,
    hc: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_rot: usize,
    rope_base: f32,
    eps: f32,
    // linear attention
    ssm_k_heads: usize,
    ssm_v_heads: usize,
    ssm_dim: usize,
    ssm_conv: usize,
    // moe
    n_expert: usize,
    n_used: usize,
    n_ff_sh: usize,
    max_ctx: usize,
    idx_heads: usize,
    idx_dim: usize,
    idx_top_k: usize,
    kpool: usize,
    rope_delta: i64,
    rope_sections: [usize; 4],
}

impl Qwen4Exec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let req = |s: &str| {
            g.arch_u64(s)
                .ok_or_else(|| unsupported(format!("qwen4exp: missing {s}")))
        };
        let n_layer =
            main_layers(&g).ok_or_else(|| unsupported("qwen4exp: missing block_count"))?;
        let n_embd = req("embedding_length")? as usize;
        let hc = req("hyper_connection.count")? as usize;
        let hc_rank = req("hyper_connection.low_rank")? as usize;
        let n_head = req("attention.head_count")? as usize;
        let n_head_kv = req("attention.head_count_kv")? as usize;
        let head_dim = req("attention.key_length")? as usize;
        let n_rot = req("rope.dimension_count")? as usize;
        let ssm_dim = req("ssm.state_size")? as usize;
        if ssm_dim != 128
            || n_embd != 2048
            || n_layer != 40
            || hc != 4
            || n_head != 16
            || n_head_kv != 2
            || head_dim != 256
        {
            return Err(unsupported("неподдерживаемая конфигурация слоёв Qwen4"));
        }
        let ssm_k_heads = req("ssm.group_count")? as usize;
        let ssm_v_heads = req("ssm.time_step_rank")? as usize;
        let ssm_conv = req("ssm.conv_kernel")? as usize;
        let n_expert = req("expert_count")? as usize;
        let n_used = req("expert_used_count")? as usize;
        let n_ff_sh = req("expert_shared_feed_forward_length")? as usize;
        let idx_heads = g.arch_u64("attention.indexer.head_count").unwrap_or(0) as usize;
        let idx_dim = g.arch_u64("attention.indexer.key_length").unwrap_or(0) as usize;
        let idx_top_k = g.arch_u64("attention.indexer.top_k").unwrap_or(0) as usize;
        let kpool = g
            .ints("qwen4exp.attention.compress_ratios")
            .and_then(|v| v.iter().copied().find(|&r| r > 0))
            .unwrap_or(0) as usize;
        let rope_sections = g
            .ints("qwen4exp.rope.dimension_sections")
            .filter(|v| v.len() == 4)
            .map(|v| [v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize])
            .unwrap_or([0, 0, 0, 0]);
        let eps = g
            .arch_f64("attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6) as f32;
        let rope_base = g.arch_f64("rope.freq_base").unwrap_or(1e7) as f32;
        let interval = g.arch_u64("full_attention_interval").unwrap_or(4).max(1) as usize;
        // Linear attention everywhere except every `full_attention_interval`-th layer (matches the
        // `attention.recurrent_layers` array the converter writes).
        let is_recr = |i: usize| !(i + 1).is_multiple_of(interval);

        let mat = |name: &str| -> Result<Mat, EngineError> {
            let info = g
                .tensor(name)
                .ok_or_else(|| unsupported(format!("qwen4exp: missing tensor {name}")))?
                .clone();
            if !gemv::supported(info.ty) {
                return Err(unsupported(format!(
                    "qwen4exp: tensor {name} has type {}",
                    info.ty.name()
                )));
            }
            Ok(Mat { info })
        };
        let vecf = |name: &str| -> Result<Vec<f32>, EngineError> {
            let t = g
                .tensor(name)
                .ok_or_else(|| unsupported(format!("qwen4exp: missing tensor {name}")))?;
            g.try_tensor_to_f32(t)
                .map_err(|e| unsupported(format!("qwen4exp: {name}: {e}")))
        };
        let load_hc = |pfx: &str, with_inject: bool| -> Result<Hc, EngineError> {
            Ok(Hc {
                norm: vecf(&format!("{pfx}_norm.weight"))?,
                down_inject: if with_inject {
                    Some(mat(&format!("{pfx}_down_inject.weight"))?)
                } else {
                    None
                },
                down: if with_inject {
                    None
                } else {
                    Some(mat(&format!("{pfx}_down.weight"))?)
                },
                up: mat(&format!("{pfx}_up.weight"))?,
            })
        };

        let ple_layers: Vec<usize> = g
            .ints("qwen4exp.ple.layers")
            .map(|v| v.iter().map(|&x| x as usize).collect())
            .unwrap_or_default();
        let ple_hash = if ple_layers.is_empty() {
            None
        } else {
            let ngram = req("ple.ngram_size")? as usize;
            let per_gram = req("ple.heads_per_ngram")? as usize;
            let ints = |k: &str| -> Result<Vec<u64>, EngineError> {
                g.ints(&format!("qwen4exp.{k}"))
                    .map(|v| v.iter().map(|&x| x as u64).collect())
                    .ok_or_else(|| unsupported(format!("qwen4exp: missing {k}")))
            };
            let h = PleHash {
                ngram,
                per_gram,
                conv_kernel: req("ple.conv_kernel")? as usize,
                eos: req("ple.eos_token_id")? as u32,
                multipliers: ints("ple.layer_multipliers")?,
                offsets: ints("ple.head_offsets")?,
                vocab: ints("ple.head_vocab_sizes")?,
            };
            let n_heads = (ngram - 1) * per_gram;
            if h.multipliers.len() < ngram || h.offsets.len() < n_heads || h.vocab.len() < n_heads {
                return Err(unsupported("qwen4exp: PLE hash arrays too short"));
            }
            Some(h)
        };

        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = format!("blk.{i}");
            let mixer = if is_recr(i) {
                Mixer::Linear {
                    qkvz: mat(&format!("{p}.attn_qkv_gate.weight"))?,
                    conv1d: vecf(&format!("{p}.ssm_conv1d.weight"))?,
                    dt_bias: vecf(&format!("{p}.ssm_dt.bias"))?,
                    a: vecf(&format!("{p}.ssm_a"))?,
                    beta_alpha: mat(&format!("{p}.ssm_beta_alpha.weight"))?,
                    norm: vecf(&format!("{p}.ssm_norm.weight"))?,
                    out: mat(&format!("{p}.ssm_out.weight"))?,
                }
            } else {
                Mixer::Full {
                    q: mat(&format!("{p}.attn_q.weight"))?,
                    k: mat(&format!("{p}.attn_k.weight"))?,
                    v: mat(&format!("{p}.attn_v.weight"))?,
                    q_norm: vecf(&format!("{p}.attn_q_norm.weight"))?,
                    k_norm: vecf(&format!("{p}.attn_k_norm.weight"))?,
                    o: mat(&format!("{p}.attn_output.weight"))?,
                    idx: if g.tensor(&format!("{p}.indexer.q_proj.weight")).is_some() && kpool > 0 {
                        Some(IdxW {
                            q_proj: mat(&format!("{p}.indexer.q_proj.weight"))?,
                            k_proj: mat(&format!("{p}.indexer.k_proj.weight"))?,
                            q_norm: vecf(&format!("{p}.indexer.q_norm.weight"))?,
                            k_norm: vecf(&format!("{p}.indexer.k_norm.weight"))?,
                        })
                    } else {
                        None
                    },
                }
            };
            let ple = if ple_layers.contains(&i) {
                Some(Ple {
                    key: mat(&format!("{p}.ple_key.weight"))?,
                    value: mat(&format!("{p}.ple_value.weight"))?,
                    norm_key: vecf(&format!("{p}.ple_norm_key.weight"))?,
                    norm_query: vecf(&format!("{p}.ple_norm_query.weight"))?,
                    norm_conv: vecf(&format!("{p}.ple_norm_conv.weight"))?,
                    conv: vecf(&format!("{p}.ple_conv1d.weight"))?,
                })
            } else {
                None
            };
            layers.push(Layer {
                hc_attn: load_hc(&format!("{p}.hc_attn"), true)?,
                hc_ffn: load_hc(&format!("{p}.hc_ffn"), true)?,
                mixer,
                ffn: Ffn {
                    router: mat(&format!("{p}.ffn_gate_inp.weight"))?,
                    gate_exps: mat(&format!("{p}.ffn_gate_exps.weight"))?,
                    up_exps: mat(&format!("{p}.ffn_up_exps.weight"))?,
                    down_exps: mat(&format!("{p}.ffn_down_exps.weight"))?,
                    gate_sh: mat(&format!("{p}.ffn_gate_shexp.weight"))?,
                    up_sh: mat(&format!("{p}.ffn_up_shexp.weight"))?,
                    down_sh: mat(&format!("{p}.ffn_down_shexp.weight"))?,
                    gate_sh_inp: vecf(&format!("{p}.ffn_gate_inp_shexp.weight"))?,
                },
                ple,
            });
        }
        let ple_table = if ple_hash.is_some() {
            Some(mat("per_layer_token_embd.weight")?)
        } else {
            None
        };
        let head = load_hc("output_hc", false)?;
        let tok_embd = mat("token_embd.weight")?;
        let output = mat("output.weight")?;
        if tok_embd.k() != n_embd
            || head.up.rows() != hc * n_embd
            || head.down.as_ref().is_some_and(|d| d.rows() != hc_rank)
        {
            return Err(unsupported("qwen4exp: unexpected tensor shapes"));
        }
        let n_vocab = output.rows();

        let mut st = State::default();
        for l in &layers {
            match &l.mixer {
                Mixer::Linear { .. } => {
                    let ch = 2 * ssm_k_heads * ssm_dim + ssm_v_heads * ssm_dim;
                    st.conv.push(vec![0.0; ch * (ssm_conv - 1)]);
                    st.ssm.push(vec![0.0; ssm_v_heads * ssm_dim * ssm_dim]);
                    st.kv_k.push(Kv::default());
                    st.kv_v.push(Kv::default());
                    st.idx_k.push(Vec::new());
                    st.idx_p.push(Vec::new());
                }
                Mixer::Full { .. } => {
                    st.conv.push(Vec::new());
                    st.ssm.push(Vec::new());
                    st.kv_k.push(Kv::default());
                    st.kv_v.push(Kv::default());
                    st.idx_k.push(Vec::new());
                    st.idx_p.push(Vec::new());
                }
            }
        }
        Ok(Self {
            #[cfg(feature = "vulkan")]
            pending228: None,
            #[cfg(feature = "vulkan")]
            bg_read228: None,
            mtp_residual: Vec::new(),
            verify_rows: None,
            #[cfg(feature = "vulkan")]
            draft_prefix: None,
            #[cfg(feature = "vulkan")]
            gpu: None,
            #[cfg(feature = "vulkan")]
            mtp_cache: None,
            prof: [0.0; 6],
            g,
            layers,
            tok_embd,
            output,
            ple_table,
            ple_hash,
            head,
            st,
            logits: vec![0.0; n_vocab],
            hidden: vec![0.0; n_embd],
            n_embd,
            hc,
            n_head,
            n_head_kv,
            head_dim,
            n_rot,
            rope_base,
            eps,
            ssm_k_heads,
            ssm_v_heads,
            ssm_dim,
            ssm_conv,
            n_expert,
            n_used,
            n_ff_sh,
            max_ctx,
            idx_heads,
            idx_dim,
            idx_top_k,
            kpool,
            rope_delta: 0,
            rope_sections,
        })
    }

    fn data(&self, m: &Mat) -> &[u8] {
        self.g.tensor_data(&m.info)
    }

    fn mv(&self, m: &Mat, x: &[f32], y: &mut [f32]) {
        let _profile = crate::profile::matrix("mv", &m.info.name, 1);
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &self.gpu {
            match gpu.try_mv(&m.info, x, y) {
                Ok(true) => return,
                Ok(false) => {}
                Err(e) => gpu.disable_after_error(e),
            }
        }
        gemv::gemv(m.info.ty, self.data(m), x, y, m.k(), m.rows());
    }

    /// Hyper-connection mixer: grouped RMS norm, low-rank gate, mean over the streams.
    /// Returns `(mixed [n_embd], inject [hc])`; `inject` is empty for the head mixer.
    fn hc_mix(&self, hcw: &Hc, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (n, hc) = (self.n_embd, self.hc);
        let mut xn = vec![0f32; hc * n];
        for s in 0..hc {
            ops::rms_norm(
                &x[s * n..(s + 1) * n],
                &hcw.norm[s * n..(s + 1) * n],
                &mut xn[s * n..(s + 1) * n],
                self.eps,
            );
        }
        let inv = 1.0 / hc as f32;
        let (mut lo, inject) = match (&hcw.down_inject, &hcw.down) {
            (Some(di), _) => {
                let mut li = vec![0f32; di.rows()];
                self.mv(di, &xn, &mut li);
                for v in &mut li {
                    *v *= inv;
                }
                let n_lo = li.len() - hc;
                let inject = li[n_lo..].to_vec();
                li.truncate(n_lo);
                (li, inject)
            }
            (None, Some(d)) => {
                let mut li = vec![0f32; d.rows()];
                self.mv(d, &xn, &mut li);
                for v in &mut li {
                    *v *= inv;
                }
                (li, Vec::new())
            }
            _ => unreachable!(),
        };
        for v in &mut lo {
            *v = silu(*v);
        }
        let mut gate = vec![0f32; hc * n];
        self.mv(&hcw.up, &lo, &mut gate);
        let mut mixed = vec![0f32; n];
        for s in 0..hc {
            for d in 0..n {
                mixed[d] += xn[s * n + d] * sigmoid(gate[s * n + d]);
            }
        }
        for v in &mut mixed {
            *v *= inv;
        }
        (mixed, inject)
    }

    fn hc_combine(&self, res: &mut [f32], block: &[f32], inject: &[f32]) {
        let n = self.n_embd;
        for s in 0..self.hc {
            let w = 2.0 * sigmoid(inject[s]);
            for d in 0..n {
                res[s * n + d] += block[d] * w;
            }
        }
    }

    /// Hash rows of the n-gram table for the token at the end of `toks`.
    fn ple_embedding(&self, toks: &[u32]) -> Vec<f32> {
        let _profile = crate::profile::measure("ple.rows");
        let (h, table) = (
            self.ple_hash.as_ref().unwrap(),
            self.ple_table.as_ref().unwrap(),
        );
        let pos = toks.len() - 1;
        let mut ctx = vec![0u64; h.ngram];
        ctx[0] = toks[pos] as u64;
        let mut cut = false;
        for s in 1..h.ngram {
            let t = if cut || pos < s {
                None
            } else {
                Some(toks[pos - s])
            };
            cut = cut || t.is_none() || t == Some(h.eos);
            ctx[s] = if cut { h.eos as u64 } else { t.unwrap() as u64 };
        }
        let dim = table.k();
        let rb = table.info.ty.row_bytes(dim).unwrap_or(0);
        let data = self.data(table);
        // The 16 table rows are independent random reads from a table far larger than RAM: fetch them in parallel so
        // the page faults overlap (sequentially they cost ~16 disk round trips per token).
        let mut rows = Vec::with_capacity((h.ngram - 1) * h.per_gram);
        for n in 2..=h.ngram {
            let mut mixed = ctx[0].wrapping_mul(h.multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(h.multipliers[j]);
            }
            let base = (n - 2) * h.per_gram;
            for gi in 0..h.per_gram {
                let hi = base + gi;
                rows.push((mixed % h.vocab[hi] + h.offsets[hi]) as usize);
            }
        }
        let mut out = vec![0f32; dim * rows.len()];
        let ty = table.info.ty;
        out.par_chunks_mut(dim)
            .zip(rows.par_iter())
            .for_each(|(dst, &row)| {
                dequantize_row(ty, &data[row * rb..(row + 1) * rb], dst, dim);
            });
        out
    }

    fn grouped_norm(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        let n = self.n_embd;
        let mut out = vec![0f32; self.hc * n];
        for s in 0..self.hc {
            ops::rms_norm(
                &x[s * n..(s + 1) * n],
                &w[s * n..(s + 1) * n],
                &mut out[s * n..(s + 1) * n],
                self.eps,
            );
        }
        out
    }

    fn ple_apply(&mut self, il: usize, res: &mut [f32], emb: &[f32]) {
        let (n, hc) = (self.n_embd, self.hc);
        let hash = self.ple_hash.as_ref().unwrap();
        let (kern, dil) = (hash.conv_kernel, hash.ngram);
        let hist_len = (kern - 1) * dil;
        let (gated, normalized, conv_w);
        {
            let p = self.layers[il].ple.as_ref().unwrap();
            let mut key = vec![0f32; hc * n];
            self.mv(&p.key, emb, &mut key);
            let mut value = vec![0f32; n];
            self.mv(&p.value, emb, &mut value);
            let key = self.grouped_norm(&key, &p.norm_key);
            let query = self.grouped_norm(res, &p.norm_query);
            let mut g = vec![0f32; hc * n];
            for s in 0..hc {
                let mut dot = 0f32;
                for d in 0..n {
                    dot += key[s * n + d] * query[s * n + d];
                }
                let sc = dot / (n as f32).sqrt();
                let mag = sc.abs().max(1e-6).sqrt();
                let gate = sigmoid(sc.signum() * mag);
                for d in 0..n {
                    g[s * n + d] = value[d] * gate;
                }
            }
            normalized = self.grouped_norm(&g, &p.norm_conv);
            gated = g;
            conv_w = p.conv.clone();
        }
        // History of earlier normalized vectors, oldest first; missing entries are zero.
        let ch = hc * n;
        let mut conv_out = vec![0f32; ch];
        for k in 0..kern {
            // x[t - (kern-1-k) * dil]
            let back = (kern - 1 - k) * dil;
            if back == 0 {
                for c in 0..ch {
                    conv_out[c] += conv_w[c * kern + k] * normalized[c];
                }
            } else if back <= self.st.ple_hist.len() {
                let h = &self.st.ple_hist[self.st.ple_hist.len() - back];
                for c in 0..ch {
                    conv_out[c] += conv_w[c * kern + k] * h[c];
                }
            }
        }
        for v in &mut conv_out {
            *v = silu(*v);
        }
        self.st.ple_hist.push_back(normalized);
        while self.st.ple_hist.len() > hist_len {
            self.st.ple_hist.pop_front();
        }
        for i in 0..ch {
            res[i] += gated[i] + conv_out[i];
        }
    }

    fn linear_attn(&mut self, il: usize, x: &[f32]) -> Vec<f32> {
        let (kh, vh, dim) = (self.ssm_k_heads, self.ssm_v_heads, self.ssm_dim);
        let key_dim = kh * dim;
        let value_dim = vh * dim;
        let conv_ch = 2 * key_dim + value_dim;
        let (qkv_raw, z, ba) = {
            let Mixer::Linear {
                qkvz, beta_alpha, ..
            } = &self.layers[il].mixer
            else {
                unreachable!()
            };
            let mut qkvz_o = vec![0f32; qkvz.rows()];
            self.mv(qkvz, x, &mut qkvz_o);
            let mut ba = vec![0f32; beta_alpha.rows()];
            self.mv(beta_alpha, x, &mut ba);
            let z = qkvz_o.split_off(conv_ch);
            (qkvz_o, z, ba)
        };
        let Mixer::Linear {
            conv1d,
            dt_bias,
            a,
            norm,
            out,
            ..
        } = &self.layers[il].mixer
        else {
            unreachable!()
        };
        let mut qkv = vec![0f32; conv_ch];
        let timer = crate::profile::measure("decode.conv");
        conv::run(
            &qkv_raw,
            conv1d,
            &mut self.st.conv[il],
            &mut qkv,
            conv_ch,
            self.ssm_conv,
            conv_ch,
        );
        drop(timer);
        let timer = crate::profile::measure("decode.gdn");
        let (beta, alpha) = ba.split_at(vh);
        let mut core = vec![0f32; value_dim];
        delta_net_step(
            &qkv,
            alpha,
            beta,
            dt_bias,
            a,
            &mut self.st.ssm[il],
            &mut core,
            kh,
            vh,
            dim,
            self.eps,
        );
        drop(timer);
        // Gated RMS norm per head with a sigmoid output gate (Qwen3.5 uses silu here).
        let mut normed = vec![0f32; value_dim];
        for h in 0..vh {
            let base = h * dim;
            let ss: f32 = core[base..base + dim].iter().map(|v| v * v).sum::<f32>() / dim as f32;
            let sc = 1.0 / (ss + self.eps).sqrt();
            for d in 0..dim {
                normed[base + d] = core[base + d] * sc * norm[d] * sigmoid(z[base + d]);
            }
        }
        let mut o = vec![0f32; out.rows()];
        self.mv(out, &normed, &mut o);
        o
    }

    /// Rotary embedding at cache position `pos`: plain split-half rope while the (t, h, w) triple is uniform (all text),
    /// interleaved multimodal rope for image positions.
    fn rope_at(&self, v: &mut [f32], n_heads: usize, head_dim: usize, triple: [i32; 3]) {
        if triple[0] == triple[1] && triple[1] == triple[2] {
            ops::rope(
                v,
                n_heads,
                head_dim,
                self.n_rot,
                triple[0].max(0) as usize,
                self.rope_base,
                1,
            );
        } else {
            let sec = self.rope_sections;
            ops::rope_imrope(
                v,
                n_heads,
                head_dim,
                self.n_rot,
                [triple[0], triple[1], triple[2], 0],
                sec,
                self.rope_base,
            );
        }
    }

    fn full_attn(&mut self, il: usize, x: &[f32], pos: usize) -> Vec<f32> {
        let (nh, nkv, hd) = (self.n_head, self.n_head_kv, self.head_dim);
        // Sparse attention: past ~2050 tokens only the blocks the indexer picks (plus the token's own block) are attended.
        let sel = self.indexer_select(il, x, pos);
        let Mixer::Full {
            q,
            k,
            v,
            q_norm,
            k_norm,
            o,
            ..
        } = &self.layers[il].mixer
        else {
            unreachable!()
        };
        let mut qfull = vec![0f32; q.rows()];
        self.mv(q, x, &mut qfull);
        let mut qh = vec![0f32; nh * hd];
        let mut gate = vec![0f32; nh * hd];
        for h in 0..nh {
            qh[h * hd..(h + 1) * hd].copy_from_slice(&qfull[h * 2 * hd..h * 2 * hd + hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qfull[h * 2 * hd + hd..(h + 1) * 2 * hd]);
        }
        ops::rms_norm_heads(&mut qh, q_norm, nh, hd, self.eps);
        let mut kc = vec![0f32; nkv * hd];
        self.mv(k, x, &mut kc);
        let mut vc = vec![0f32; nkv * hd];
        self.mv(v, x, &mut vc);
        ops::rms_norm_heads(&mut kc, k_norm, nkv, hd, self.eps);
        let triple = self.st.rope_pos[pos];
        self.rope_at(&mut qh, nh, hd, triple);
        self.rope_at(&mut kc, nkv, hd, triple);

        self.st.kv_k[il].push(&kc);
        self.st.kv_v[il].push(&vc);
        let ts = sel.unwrap_or_else(|| (0..=pos).collect());
        let mut att = crate::kv::attention(&qh, &ts, &self.st.kv_k[il], &self.st.kv_v[il], nkv, hd);
        ops::mul_sigmoid_inplace(&mut att, &gate);
        let mut out = vec![0f32; o.rows()];
        self.mv(o, &att, &mut out);
        out
    }

    /// Updates the indexer caches for the token at `pos` and returns the positions to attend to, or `None` while
    /// every position is kept (at most `top_k / kpool` complete blocks, so contexts up to ~`top_k` tokens).
    fn indexer_select(&mut self, il: usize, x: &[f32], pos: usize) -> Option<Vec<usize>> {
        self.indexer_inner(il, x, pos, None, None)
    }

    fn indexer_inner(
        &mut self,
        il: usize,
        x: &[f32],
        pos: usize,
        projected_k: Option<&[f32]>,
        projected_q: Option<&[f32]>,
    ) -> Option<Vec<usize>> {
        let q = self.indexer_query(il, x, pos, projected_k, projected_q)?;
        Some(context::select(
            &q,
            &self.st.idx_p[il],
            self.idx_dim,
            self.kpool,
            self.idx_top_k / self.kpool,
            pos + 1,
        ))
    }

    // Append in token order, including the pool completed by this row.
    // The normalized, rotated query can then be scored independently.
    // None means that every position in this prefix is still visible.
    fn indexer_query(
        &mut self,
        il: usize,
        x: &[f32],
        pos: usize,
        projected_k: Option<&[f32]>,
        projected_q: Option<&[f32]>,
    ) -> Option<Vec<f32>> {
        let Mixer::Full { idx: Some(w), .. } = &self.layers[il].mixer else {
            return None;
        };
        let (kpool, idim, nih) = (self.kpool, self.idx_dim, self.idx_heads);
        let top_pool = self.idx_top_k / kpool;
        // Raw key of this position; the pooled key of a block is built once its last member arrives.
        let mut k_raw = vec![0f32; idim];
        if let Some(ks) = projected_k {
            k_raw.copy_from_slice(ks);
        } else {
            self.mv(&w.k_proj, x, &mut k_raw);
        }
        self.st.idx_k[il].truncate((pos % kpool) * idim);
        self.st.idx_k[il].extend_from_slice(&k_raw);
        self.st.idx_p[il].truncate((pos / kpool) * idim);
        let nv = (pos + 1) / kpool;
        if (pos + 1).is_multiple_of(kpool) {
            let b = nv - 1;
            let mut pooled = vec![0f32; idim];
            for m in 0..kpool {
                let row = &self.st.idx_k[il][m * idim..(m + 1) * idim];
                for d in 0..idim {
                    pooled[d] += row[d] / kpool as f32;
                }
            }
            let mut normed = vec![0f32; idim];
            ops::rms_norm(&pooled, &w.k_norm, &mut normed, self.eps);
            let first = self.st.rope_pos[b * kpool];
            self.rope_at(&mut normed, 1, idim, first);
            append_pool(&mut self.st.idx_p[il], &normed, self.max_ctx / kpool);
        }
        if nv <= top_pool {
            return None;
        }
        let mut q = vec![0f32; nih * idim];
        if let Some(qs) = projected_q {
            q.copy_from_slice(qs);
        } else {
            self.mv(&w.q_proj, x, &mut q);
        }
        ops::rms_norm_heads(&mut q, &w.q_norm, nih, idim, self.eps);
        let own = self.st.rope_pos[pos];
        self.rope_at(&mut q, nih, idim, own);

        Some(q)
    }

    fn ffn(&self, il: usize, x: &[f32]) -> Vec<f32> {
        let f = &self.layers[il].ffn;
        let mut logits = vec![0f32; self.n_expert];
        self.mv(&f.router, x, &mut logits);
        let (mut out, sh) = rayon::join(
            || self.routed_experts(il, x, &logits),
            || self.shared_expert(il, x),
        );
        for (o, s) in out.iter_mut().zip(&sh) {
            *o += s;
        }
        out
    }

    fn routed_experts(&self, il: usize, x: &[f32], logits: &[f32]) -> Vec<f32> {
        let _timer = crate::profile::measure("decode.experts");
        let f = &self.layers[il].ffn;
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
        let sum: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }
        let mut idx: Vec<usize> = (0..self.n_expert).collect();
        idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        idx.truncate(self.n_used);
        let wsum: f32 = idx.iter().map(|&e| probs[e]).sum();
        let n = self.n_embd;
        let mut out = vec![0f32; n];
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &self.gpu {
            let coeffs: Vec<f32> = idx.iter().map(|&e| probs[e] / wsum).collect();
            match gpu.try_experts(&self.g, il, x, &idx, &coeffs, &mut out) {
                Ok(true) => return out,
                Ok(false) => {}
                Err(e) => gpu.disable_after_error(e),
            }
        }
        let (rows_gu, rows_d) = (f.gate_exps.rows(), f.down_exps.rows());
        let (rb_gu, rb_d) = (
            f.gate_exps.info.ty.row_bytes(f.gate_exps.k()).unwrap_or(0),
            f.down_exps.info.ty.row_bytes(f.down_exps.k()).unwrap_or(0),
        );
        let (gate_all, up_all, down_all) = (
            self.data(&f.gate_exps),
            self.data(&f.up_exps),
            self.data(&f.down_exps),
        );
        let (ty_g, ty_u, ty_d) = (f.gate_exps.info.ty, f.up_exps.info.ty, f.down_exps.info.ty);
        let (k_gu, k_d) = (f.gate_exps.k(), f.down_exps.k());
        let parts: Vec<Vec<f32>> = idx
            .par_iter()
            .map(|&e| {
                let mut gate = vec![0f32; rows_gu];
                let mut up = vec![0f32; rows_gu];
                gemv_serial(
                    ty_g,
                    &gate_all[e * rows_gu * rb_gu..(e + 1) * rows_gu * rb_gu],
                    x,
                    &mut gate,
                    k_gu,
                    rows_gu,
                );
                gemv_serial(
                    ty_u,
                    &up_all[e * rows_gu * rb_gu..(e + 1) * rows_gu * rb_gu],
                    x,
                    &mut up,
                    k_gu,
                    rows_gu,
                );
                let mut mid = vec![0f32; rows_gu];
                activation::swiglu(&gate, &up, &mut mid);
                let mut down = vec![0f32; rows_d];
                gemv_serial(
                    ty_d,
                    &down_all[e * rows_d * rb_d..(e + 1) * rows_d * rb_d],
                    &mid,
                    &mut down,
                    k_d,
                    rows_d,
                );
                let w = probs[e] / wsum;
                for v in &mut down {
                    *v *= w;
                }
                down
            })
            .collect();
        for part in &parts {
            for d in 0..n {
                out[d] += part[d];
            }
        }
        out
    }

    // Layer-major prefill: reuse the same expert weights for tokens routed
    // to them, while preserving the serial recurrence order inside each layer.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        self.input_chunk(ids, false)
    }

    pub fn input_chunk(&mut self, ids: &[u32], final_logits: bool) -> Result<(), EngineError> {
        let start = self.st.toks.len();
        let n = ids.len();
        if n == 0
            || n > 128
            || start + n > self.max_ctx
            || ids.iter().any(|&t| t as usize >= self.tok_embd.rows())
        {
            return Err(EngineError::Context("invalid prefill range".into()));
        }
        if n == 1 {
            return self.eval(ids[0], final_logits);
        }
        #[cfg(feature = "vulkan")]
        {
            if self
                .gpu
                .as_ref()
                .and_then(|g| g.graph.as_ref())
                .is_some_and(|g| g.enabled)
            {
                self.end_fast_decode();
            }
            self.prepare_draft_memory(start + n);
        }
        let d = self.n_embd;
        let mut residuals = Vec::with_capacity(n);
        let mut ple = Vec::with_capacity(n);
        for (i, &tok) in ids.iter().enumerate() {
            self.st.toks.push(tok);
            self.st.rope_pos.push([(start + i) as i32; 3]);
            residuals.push(self.embed_row(tok).repeat(self.hc));
            if self.ple_hash.is_some() {
                ple.push(self.ple_embedding(&self.st.toks));
            }
        }
        for il in 0..self.layers.len() {
            if self.layers[il].ple.is_some() {
                for (r, p) in residuals.iter_mut().zip(&ple) {
                    self.ple_apply(il, r, p);
                }
            }
            let t = std::time::Instant::now();
            let (att, injection) = self.hc_batch(&self.layers[il].hc_attn, &residuals);
            self.prof[0] += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let mix = match self.layers[il].mixer {
                Mixer::Linear { .. } => self.linear_batch(il, &att, n),
                Mixer::Full { .. } => self.attention_batch(il, &att, start, n),
            };
            self.prof[1] += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            for ((r, block), coeff) in residuals
                .iter_mut()
                .zip(mix.chunks_exact(d))
                .zip(injection.chunks_exact(self.hc))
            {
                self.hc_combine(r, block, coeff);
            }
            let (inputs, injects) = self.hc_batch(&self.layers[il].hc_ffn, &residuals);
            self.prof[2] += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let f = &self.layers[il].ffn;
            let logits = self.mm(&f.router, &inputs, n);
            let mut routed = self.routed_experts_batch(il, &inputs, &logits, n);
            let gate = self.mm(&f.gate_sh, &inputs, n);
            let up = self.mm(&f.up_sh, &inputs, n);
            let mut mid = vec![0.; gate.len()];
            activation::swiglu(&gate, &up, &mut mid);
            let shared = self.mm(&f.down_sh, &mid, n);
            for (i, res) in residuals.iter_mut().enumerate() {
                let r = i * d..(i + 1) * d;
                let a = sigmoid(
                    inputs[r.clone()]
                        .iter()
                        .zip(&f.gate_sh_inp)
                        .map(|(x, y)| x * y)
                        .sum(),
                );
                for (x, y) in routed[r.clone()].iter_mut().zip(&shared[r.clone()]) {
                    *x += a * y;
                }
                self.hc_combine(res, &routed[r], &injects[i * self.hc..(i + 1) * self.hc]);
            }
            self.prof[3] += t.elapsed().as_secs_f64();
        }
        if final_logits {
            self.finish_row(residuals.last().unwrap(), true)?;
        }
        #[cfg(feature = "vulkan")]
        if let Some(prefix) = &mut self.draft_prefix {
            for (j, row) in residuals.iter().enumerate() {
                prefix.push(start + j, row);
            }
        }
        if let Some(rows) = &mut self.verify_rows {
            *rows = residuals;
        }
        Ok(())
    }
    /// Routed experts for `n` tokens at once: route every token, group the (token, slot) pairs by expert and run each
    /// expert's three matrices once over its tokens (`gemm`), so the weights are read once per chunk instead of once
    /// per token. `xs` holds `n` rows of `n_embd`, `logits` `n` rows of `n_expert`; each token's output is the same
    /// rank-ordered, weight-scaled sum `routed_experts` produces.
    fn routed_experts_batch(&self, il: usize, xs: &[f32], logits: &[f32], n: usize) -> Vec<f32> {
        let _timer = crate::profile::measure("batch.experts");
        let f = &self.layers[il].ffn;
        let (ne, nu, e) = (self.n_expert, self.n_used, self.n_embd);
        let mut wts = vec![0f32; n * nu];
        let mut choices = Vec::with_capacity(n * nu);
        let mut lists: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
        for t in 0..n {
            let lg = &logits[t * ne..(t + 1) * ne];
            let mx = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = lg.iter().map(|l| (l - mx).exp()).collect();
            let sum: f32 = probs.iter().sum();
            for p in &mut probs {
                *p /= sum;
            }
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
            idx.truncate(nu);
            let wsum: f32 = idx.iter().map(|&x| probs[x]).sum();
            for (slot, &ex) in idx.iter().enumerate() {
                wts[t * nu + slot] = probs[ex] / wsum;
                choices.push(ex);
                lists[ex].push((t, slot));
            }
        }
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &self.gpu {
            let mut out = vec![0.; n * e];
            match gpu.try_experts(&self.g, il, xs, &choices, &wts, &mut out) {
                Ok(true) => return out,
                Ok(false) => {}
                Err(e) => gpu.disable_after_error(e),
            }
        }
        let (rows_gu, rows_d) = (f.gate_exps.rows(), f.down_exps.rows());
        let (rb_gu, rb_d) = (
            f.gate_exps.info.ty.row_bytes(f.gate_exps.k()).unwrap_or(0),
            f.down_exps.info.ty.row_bytes(f.down_exps.k()).unwrap_or(0),
        );
        let (gate_all, up_all, down_all) = (
            self.data(&f.gate_exps),
            self.data(&f.up_exps),
            self.data(&f.down_exps),
        );
        let (ty_g, ty_u, ty_d) = (f.gate_exps.info.ty, f.up_exps.info.ty, f.down_exps.info.ty);
        let (k_gu, k_d) = (f.gate_exps.k(), f.down_exps.k());
        // One expert per task: each runs its three matrices serially over its tokens, so the weights are read once.
        let done: Vec<(usize, Vec<f32>)> = lists
            .par_iter()
            .enumerate()
            .filter(|(_, list)| !list.is_empty())
            .map(|(ex, list)| {
                let cnt = list.len();
                let mut x = vec![0f32; cnt * k_gu];
                for (i, &(t, _)) in list.iter().enumerate() {
                    x[i * k_gu..(i + 1) * k_gu].copy_from_slice(&xs[t * k_gu..(t + 1) * k_gu]);
                }
                let mut g = vec![0f32; cnt * rows_gu];
                let mut u = vec![0f32; cnt * rows_gu];
                gemv::gemm_serial(
                    ty_g,
                    &gate_all[ex * rows_gu * rb_gu..(ex + 1) * rows_gu * rb_gu],
                    &x,
                    &mut g,
                    k_gu,
                    rows_gu,
                    cnt,
                );
                gemv::gemm_serial(
                    ty_u,
                    &up_all[ex * rows_gu * rb_gu..(ex + 1) * rows_gu * rb_gu],
                    &x,
                    &mut u,
                    k_gu,
                    rows_gu,
                    cnt,
                );
                let mut mid = vec![0f32; cnt * rows_gu];
                for i in 0..cnt {
                    let r = i * rows_gu..(i + 1) * rows_gu;
                    activation::swiglu(&g[r.clone()], &u[r.clone()], &mut mid[r]);
                }
                let mut d = vec![0f32; cnt * rows_d];
                gemv::gemm_serial(
                    ty_d,
                    &down_all[ex * rows_d * rb_d..(ex + 1) * rows_d * rb_d],
                    &mid,
                    &mut d,
                    k_d,
                    rows_d,
                    cnt,
                );
                (ex, d)
            })
            .collect();
        let mut slot_out = vec![0f32; n * nu * e];
        for (ex, d) in &done {
            for (i, &(t, slot)) in lists[*ex].iter().enumerate() {
                let w = wts[t * nu + slot];
                let dst = (t * nu + slot) * e;
                for (o, v) in slot_out[dst..dst + e]
                    .iter_mut()
                    .zip(&d[i * rows_d..i * rows_d + e])
                {
                    *o = v * w;
                }
            }
        }
        let mut out = vec![0f32; n * e];
        for t in 0..n {
            let o = &mut out[t * e..(t + 1) * e];
            for slot in 0..nu {
                let so = &slot_out[(t * nu + slot) * e..(t * nu + slot + 1) * e];
                for (ov, v) in o.iter_mut().zip(so) {
                    *ov += v;
                }
            }
        }
        out
    }

    fn shared_expert(&self, il: usize, x: &[f32]) -> Vec<f32> {
        let f = &self.layers[il].ffn;
        let n = self.n_embd;
        let mut gs = vec![0f32; self.n_ff_sh];
        let mut us = vec![0f32; self.n_ff_sh];
        let project = |m: &Mat, input: &[f32], out: &mut [f32]| {
            gemv_serial(m.info.ty, self.data(m), input, out, m.k(), m.rows());
        };
        project(&f.gate_sh, x, &mut gs);
        project(&f.up_sh, x, &mut us);
        let mut mids = vec![0f32; self.n_ff_sh];
        activation::swiglu(&gs, &us, &mut mids);
        let mut sh = vec![0f32; n];
        project(&f.down_sh, &mids, &mut sh);
        let sg = sigmoid(
            x.iter()
                .zip(&f.gate_sh_inp)
                .map(|(a, b)| a * b)
                .sum::<f32>(),
        );
        for d in 0..n {
            sh[d] *= sg;
        }
        sh
    }

    fn step(&mut self, token: u32, pos: usize, want_logits: bool) -> Result<(), EngineError> {
        if token as usize >= self.tok_embd.rows() {
            return Err(EngineError::Context(format!(
                "token id {token} out of range"
            )));
        }
        let emb = self.embed_row(token);
        let p = (pos as i64 + self.rope_delta) as i32;
        self.step_emb(emb, token, pos, [p; 3], want_logits)
    }

    /// One position from an input embedding. `hist_tok` is the token the PLE n-gram hash sees (the image stand-in token
    /// for image positions) and `rope` the multimodal RoPE position triple.
    fn step_emb(
        &mut self,
        emb: Vec<f32>,
        hist_tok: u32,
        pos: usize,
        rope: [i32; 3],
        want_logits: bool,
    ) -> Result<(), EngineError> {
        if pos != self.st.toks.len() || pos >= self.max_ctx {
            return Err(EngineError::Context("qwen4exp: position gap".into()));
        }
        // A rewind is only valid for the KV cache (recurrent state cannot rewind): the engine resets first.
        self.st.toks.truncate(pos);
        self.st.toks.push(hist_tok);
        self.st.rope_pos.truncate(pos);
        self.st.rope_pos.push(rope);
        if pos >= self.max_ctx {
            return Err(EngineError::Context(
                "qwen4exp: context window exceeded".into(),
            ));
        }
        let n = self.n_embd;
        let mut res = Vec::with_capacity(self.hc * n);
        for _ in 0..self.hc {
            res.extend_from_slice(&emb);
        }
        let ple_emb = if self.ple_hash.is_some() {
            Some(self.ple_embedding(&self.st.toks))
        } else {
            None
        };

        for il in 0..self.layers.len() {
            #[cfg(feature = "vulkan")]
            if let Some(gpu) = &mut self.gpu
                && let Some(g) = &mut gpu.graph
                && g.enabled
                && g.first == il
            {
                g.step(
                    &gpu.device,
                    pos,
                    &mut res,
                    ple_emb.as_deref(),
                    &mut self.hidden,
                    &mut self.logits,
                )
                .map_err(|e| EngineError::Device(format!("{e:#}")))?;
                self.mtp_residual = res;
                return Ok(());
            }
            if self.layers[il].ple.is_some() {
                let pe = ple_emb.as_ref().unwrap();
                self.ple_apply(il, &mut res, pe);
            }
            let t0 = std::time::Instant::now();
            let (cur, inject) = self.hc_mix(&self.layers[il].hc_attn, &res);
            let t1 = std::time::Instant::now();
            let block = match self.layers[il].mixer {
                Mixer::Linear { .. } => self.linear_attn(il, &cur),
                Mixer::Full { .. } => self.full_attn(il, &cur, pos),
            };
            let t2 = std::time::Instant::now();
            self.hc_combine(&mut res, &block, &inject);
            let (cur, inject) = self.hc_mix(&self.layers[il].hc_ffn, &res);
            let t3 = std::time::Instant::now();
            let block = self.ffn(il, &cur);
            let t4 = std::time::Instant::now();
            self.prof[0] += (t1 - t0).as_secs_f64();
            self.prof[1] += (t2 - t1).as_secs_f64();
            self.prof[2] += (t3 - t2).as_secs_f64();
            self.prof[3] += (t4 - t3).as_secs_f64();
            self.hc_combine(&mut res, &block, &inject);
        }
        self.finish_row(&res, want_logits)
    }
    fn finish_row(&mut self, res: &Vec<f32>, want_logits: bool) -> Result<(), EngineError> {
        self.mtp_residual.clone_from(res);
        let (cur, _) = self.hc_mix(&self.head, res);
        self.hidden.copy_from_slice(&cur);
        if want_logits {
            #[cfg(feature = "vulkan")]
            if let Some(device) = &self.gpu {
                if device
                    .try_mv(&self.output.info, &cur, &mut self.logits)
                    .map_err(|e| EngineError::Device(e.to_string()))?
                {
                    return Ok(());
                }
            }
            let out = &self.output;
            gemv::gemv(
                out.info.ty,
                self.g.tensor_data(&out.info),
                &cur,
                &mut self.logits,
                out.k(),
                out.rows(),
            );
        }
        Ok(())
    }
    #[cfg(feature = "vulkan")]
    pub fn enable_gpu(&mut self, gpu: Offload) {
        self.mtp_cache = None;
        self.gpu = Some(gpu);
    }
    pub fn history(&self) -> &[u32] {
        &self.st.toks
    }
    pub fn gpu_metrics(&self) -> Option<serde_json::Value> {
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &self.gpu {
            return Some(gpu.metrics());
        }
        None
    }
    pub fn eval(&mut self, id: u32, last: bool) -> Result<(), EngineError> {
        #[cfg(feature = "vulkan")]
        if self.st.toks.len() >= 2048 && last && self.try_sparse_step(id)? {
            return Ok(());
        }
        #[cfg(feature = "vulkan")]
        if self.st.toks.len() >= 2048
            && self.gpu.as_ref().is_some_and(|off| {
                off.needs_retirement() || off.graph.as_ref().is_some_and(|g| g.enabled)
            })
        {
            self.end_fast_decode();
        }
        let pos = self.st.toks.len();
        self.step(id, pos, last)?;
        #[cfg(feature = "vulkan")]
        if let Some(prefix) = &mut self.draft_prefix {
            prefix.push(pos, &self.mtp_residual);
        }
        Ok(())
    }
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }
    pub fn breakdown(&self) -> &[f64; 6] {
        &self.prof
    }
    pub fn reset_turn_counters(&mut self) {
        self.prof = [0.; 6];
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &mut self.gpu {
            gpu.reset_turn_counters();
        }
    }
    pub fn reset(&mut self) {
        #[cfg(feature = "vulkan")]
        {
            self.draft_prefix = None;
        }
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &mut self.gpu {
            gpu.reset_metrics();
        }
        self.verify_rows = None;
        self.mtp_residual.clear();
        self.prof = [0.; 6];
        for c in &mut self.st.conv {
            c.fill(0.0);
        }
        for s in &mut self.st.ssm {
            s.fill(0.0);
        }
        for k in &mut self.st.kv_k {
            k.clear();
        }
        for v in &mut self.st.kv_v {
            v.clear();
        }
        for v in self.st.idx_k.iter_mut().chain(self.st.idx_p.iter_mut()) {
            v.clear();
            if v.capacity() > 1 << 18 {
                *v = Vec::new();
            }
        }
        self.st.toks.clear();
        self.st.rope_pos.clear();
        self.st.ple_hist.clear();
    }
    /// Dequantised embedding row of `token`.
    pub(crate) fn embed_row(&self, token: u32) -> Vec<f32> {
        let n = self.n_embd;
        let mut emb = vec![0f32; n];
        let rb = self.tok_embd.info.ty.row_bytes(n).unwrap_or(0);
        let data = self.data(&self.tok_embd);
        dequantize_row(
            self.tok_embd.info.ty,
            &data[token as usize * rb..(token as usize + 1) * rb],
            &mut emb,
            n,
        );
        emb
    }
}

/// True when the file carries its own MTP block after the main layers (the layout llama.cpp converters write:
/// `block_count` counts it and `nextn_predict_layers` is 1), not in a separate `mtp-*.gguf`.
pub(crate) fn has_embedded_mtp(g: &GgufFile) -> bool {
    let (Some(bc), Some(nextn)) = (
        g.arch_u64("block_count"),
        g.arch_u64("nextn_predict_layers"),
    ) else {
        return false;
    };
    nextn == 1
        && bc > 0
        && g.tensor(&format!("blk.{}.nextn.eh_proj.weight", bc - 1))
            .is_some()
}

/// Number of main layers: `block_count` without an embedded MTP block.
pub(crate) fn main_layers(g: &GgufFile) -> Option<usize> {
    let bc = g.arch_u64("block_count")? as usize;
    Some(if has_embedded_mtp(g) { bc - 1 } else { bc })
}

/// Gated DeltaNet decode step with the value heads processed in parallel (same maths as
/// `ops::deltanet_step`; `state` is `[v_head][dv][dk]`).
#[allow(clippy::too_many_arguments)]
fn delta_net_step(
    qkv: &[f32],
    alpha: &[f32],
    beta: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    n_k_heads: usize,
    n_v_heads: usize,
    dim: usize,
    eps: f32,
) {
    let k_total = n_k_heads * dim;
    let q_all = &qkv[0..k_total];
    let k_all = &qkv[k_total..2 * k_total];
    let v_all = &qkv[2 * k_total..2 * k_total + n_v_heads * dim];
    let q_scale = 1.0 / (dim as f32).sqrt();
    state[..n_v_heads * dim * dim]
        .par_chunks_mut(dim * dim)
        .zip(out[..n_v_heads * dim].par_chunks_mut(dim))
        .enumerate()
        .for_each(|(h, (sh, oh))| {
            let kh = h % n_k_heads;
            let qh = &q_all[kh * dim..(kh + 1) * dim];
            let kv = &k_all[kh * dim..(kh + 1) * dim];
            let q_inv = 1.0 / (qh.iter().map(|v| v * v).sum::<f32>() + eps).sqrt() * q_scale;
            let k_inv = 1.0 / (kv.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
            let qn: Vec<f32> = qh.iter().map(|v| v * q_inv).collect();
            let kn: Vec<f32> = kv.iter().map(|v| v * k_inv).collect();
            let ab = alpha[h] + dt_bias[h];
            let sp = if ab > 20.0 { ab } else { (1.0 + ab.exp()).ln() };
            let g = (sp * ssm_a[h]).exp();
            let b = 1.0 / (1.0 + (-beta[h]).exp());
            let vh = &v_all[h * dim..(h + 1) * dim];
            for j in 0..dim {
                let row = &mut sh[j * dim..(j + 1) * dim];
                oh[j] = batch::delta_row(row, &qn, &kn, vh[j], g, b);
            }
        });
}
