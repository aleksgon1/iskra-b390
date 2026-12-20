//! Qwen4 embedded NextN, greedy drafts with target verification.
//!
//! The layer loader and the four-stream projection follow Ocak's
//! qwen4_exec.rs and qwen4_vk.rs (Mechres, 68f84bd8, MIT, vendor/LICENSE-OCAK).
//! No Vulkan shaders or host state from the external engine are needed.
use super::*;
use ocak_cpu::q8;
use std::time::Instant;
#[cfg(feature = "vulkan")]
mod arc;
#[cfg(feature = "vulkan")]
mod auto;
#[cfg(feature = "vulkan")]
mod lookup;

const MAX_CPU_DRAFT: usize = 5;
const MAX_ARC_DRAFT: usize = 7;
const MAX_LOOKUP: usize = 15;
const LEGACY_ARC_DRAFT: usize = 3;
// The draft carries only a short suffix of *this* answer. At most 512 pooled
// blocks of four tokens are visible, so full attention is exact for that
// suffix. It has no effect on the size of the target's context.
const DRAFT_CTX: usize = 2048;

// The vocabulary refresh and suffix index are draft helpers with a strict
// limit of DRAFT_CTX - 1 history entries. Keep their prefix stable for
// 1024 new positions at a time. The target KV, PLE and rotary positions
// still use the entire absolute history.
#[cfg(any(feature = "vulkan", test))]
fn draft_history(history: &[u32]) -> &[u32] {
    let stride = DRAFT_CTX / 2;
    let skipped = (history.len() / stride).saturating_sub(1) * stride;
    &history[skipped..]
}

#[test]
fn draft_window_keeps_newest_ids_and_is_append_only_between_shifts() {
    let ids = (0..262144).collect::<Vec<u32>>();
    for n in [0, 1024, 2047, 2048, 2049, 3071, 3072, 64000, 262143, 262144] {
        let h = draft_history(&ids[..n]);
        assert!(h.len() < DRAFT_CTX);
        assert!(h.len() >= n.min(DRAFT_CTX / 2));
        assert_eq!(h, &ids[n - h.len()..n]);
        if n > 0 && n % (DRAFT_CTX / 2) != 0 {
            assert_eq!(&h[..h.len() - 1], draft_history(&ids[..n - 1]));
        }
    }
}

// Both MTP and prompt lookup need a target row for the already selected
// token. The caller also owns the last output slot for EOS/length handling.
// A sweep may request fewer candidates than the graph was compiled for.
#[cfg(any(feature = "vulkan", test))]
fn graph_capacity(
    requested: usize,
    rows: usize,
    remaining: usize,
    history: usize,
    ctx: usize,
) -> usize {
    requested
        .min(MAX_ARC_DRAFT)
        .min(rows.saturating_sub(1))
        .min(remaining.saturating_sub(1))
        .min(ctx.min(DRAFT_CTX).saturating_sub(history.saturating_add(1)))
}

// Only a history lookup may use the optional 16-row graph. A partial
// wide packet is not executable, so fall back to the regular graph limit.
#[cfg(any(feature = "vulkan", test))]
fn lookup_capacity(
    requested: usize,
    rows: usize,
    remaining: usize,
    history: usize,
    ctx: usize,
) -> usize {
    if requested == MAX_ARC_DRAFT
        && rows == MAX_LOOKUP + 1
        && remaining >= rows
        && ctx.min(DRAFT_CTX).saturating_sub(history) >= rows
    {
        MAX_LOOKUP
    } else {
        graph_capacity(requested, rows, remaining, history, ctx)
    }
}

fn eos(token: u32) -> bool {
    matches!(token, 248044 | 248046)
}

// Match only the current answer. A mismatch is never a reason to emit
// the candidate. The regular lookup or neural draft can take over.
#[cfg(any(feature = "vulkan", test))]
fn edit_tail<'a>(
    candidate: &'a [u32],
    committed: &[u32],
    current: u32,
    limit: usize,
) -> Option<&'a [u32]> {
    if candidate.get(committed.len()) != Some(&current)
        || eos(current)
        || !candidate.starts_with(committed)
    {
        return None;
    }
    let tail = &candidate[committed.len() + 1..];
    Some(verified_width(tail, limit))
}

#[cfg(any(feature = "vulkan", test))]
fn verified_width(tail: &[u32], limit: usize) -> &[u32] {
    let n = tail
        .iter()
        .take(limit.min(MAX_LOOKUP))
        .take_while(|&&id| !eos(id))
        .count();
    // The graph has pipelines for 1..=8 and 16 rows, including current.
    &tail[..if n == MAX_LOOKUP {
        n
    } else {
        n.min(MAX_ARC_DRAFT)
    }]
}

#[test]
fn edit_respects_stops_context_prefix_and_graph_width() {
    let ids: Vec<_> = (0..30).collect();
    assert_eq!(edit_tail(&ids, &[0], 1, 15), Some(&ids[2..17]));
    assert_eq!(edit_tail(&ids, &[0], 1, 14), Some(&ids[2..9]));
    assert_eq!(edit_tail(&ids, &[0], 1, 2), Some(&ids[2..4]));
    assert_eq!(edit_tail(&ids, &ids[..29], 29, 15), Some(&ids[30..]));
    assert_eq!(edit_tail(&ids, &[0], 2, 15), None);
    assert_eq!(edit_tail(&ids, &[4], 1, 15), None);
    assert_eq!(edit_tail(&[5, 6, 248046, 7], &[], 5, 15), Some(&[6][..]));
    assert_eq!(edit_tail(&[248044, 7], &[], 248044, 15), None);
}

pub(crate) fn argmax(logits: &[f32]) -> Result<u32, EngineError> {
    // Monotone integer keys let LLVM reduce 16 independent maxima with SIMD.
    // The first exact bitwise match preserves earlier total_cmp tie breaking.
    #[inline(always)]
    fn key(x: f32) -> i32 {
        let b = x.to_bits() as i32;
        if (b & i32::MAX) < 0x7f800000 {
            b ^ (((b >> 31) as u32 >> 1) as i32)
        } else {
            i32::MIN
        }
    }
    let mut lanes = [i32::MIN; 16];
    let mut blocks = logits.chunks_exact(16);
    for b in &mut blocks {
        for i in 0..16 {
            lanes[i] = lanes[i].max(key(b[i]));
        }
    }
    let best = blocks
        .remainder()
        .iter()
        .fold(*lanes.iter().max().unwrap(), |m, &x| m.max(key(x)));
    if best == i32::MIN {
        return Err(unsupported("MTP: no finite logits"));
    }
    let bits = best ^ (((best >> 31) as u32 >> 1) as i32);
    Ok(logits
        .iter()
        .position(|x| x.to_bits() == bits as u32)
        .unwrap() as u32)
}

// Copy a fixed amount of recurrent state, independent of context length.
// QSA keys/values, pooled indices, token and position histories are append-only.
// Only the current unpooled block and the convolution history can be overwritten.
#[derive(Default)]
struct Checkpoint {
    conv: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
    raw: Vec<Vec<f32>>,
    pooled_lengths: Vec<usize>,
    ple: std::collections::VecDeque<Vec<f32>>,
    tokens: usize,
    residual: Vec<f32>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
}

impl Checkpoint {
    fn record(&mut self, model: &Qwen4Exec) {
        let st = &model.st;
        self.tokens = st.toks.len();
        self.conv.clone_from(&st.conv);
        self.ssm.clone_from(&st.ssm);
        self.raw.clone_from(&st.idx_k);
        self.pooled_lengths.clear();
        self.pooled_lengths.extend(st.idx_p.iter().map(Vec::len));
        self.ple.clone_from(&st.ple_hist);
        self.residual.clone_from(&model.mtp_residual);
        self.hidden.clone_from(&model.hidden);
        self.logits.clone_from(&model.logits);
    }

    fn restore(&mut self, model: &mut Qwen4Exec) {
        use std::mem::swap;
        let st = &mut model.st;
        swap(&mut st.conv, &mut self.conv);
        swap(&mut st.ssm, &mut self.ssm);
        swap(&mut st.idx_k, &mut self.raw);
        swap(&mut st.ple_hist, &mut self.ple);
        swap(&mut model.hidden, &mut self.hidden);
        swap(&mut model.logits, &mut self.logits);
        swap(&mut model.mtp_residual, &mut self.residual);
        for (i, l) in model.layers.iter().enumerate() {
            if matches!(l.mixer, Mixer::Full { .. }) {
                st.kv_k[i].truncate(self.tokens);
                st.kv_v[i].truncate(self.tokens);
                st.idx_p[i].truncate(self.pooled_lengths[i]);
            }
        }
        st.rope_pos.truncate(self.tokens);
        st.toks.truncate(self.tokens);
    }
}

pub(super) struct Draft {
    // The executor shares the GGUF mappings. Its single full-attention layer
    // has private K/V pages. It never writes into target caches.
    net: Qwen4Exec,
    eh: Mat,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    subset: Vec<u32>,
    #[cfg(feature = "vulkan")]
    arc: Option<arc::ArcDraft>,
}

#[cfg(feature = "vulkan")]
pub(crate) struct PreparedRank {
    pub ids: Vec<u32>,
    pub weights: Vec<u8>,
}

#[cfg(feature = "vulkan")]
pub(crate) fn prepare_rank(file: &GgufFile, raw: &[u8]) -> anyhow::Result<PreparedRank> {
    let ids = subset(file, 248320);
    anyhow::ensure!(ids.len() == 32768, "expected a fixed 32768-token shortlist");
    let weights = super::graph::screen_pack::pack_rows(raw, 248320, Some(&ids))?;
    Ok(PreparedRank { ids, weights })
}

fn subset(g: &GgufFile, vocab: usize) -> Vec<u32> {
    let limit = match crate::tuning::setting("ISKRA_DRAFT_VOCAB").as_deref() {
        Some("8192") => 8192,
        Some("16384") => 16384,
        Some("32768") => 32768,
        Some("40960") => 40960,
        Some("49152") => 49152,
        Some("57344") => 57344,
        _ => 65536,
    };
    subset_size(g, vocab, limit)
}

fn subset_size(g: &GgufFile, vocab: usize, limit: usize) -> Vec<u32> {
    let Some(path) = g.path.ancestors().nth(3).map(|d| d.join("mtp-ru-code.txt")) else {
        return Vec::new();
    };
    // Use the existing local Russian/code vocabulary only for proposals.
    // The main model always scores all rows, including EOS.
    let Ok(meta) = path.metadata() else {
        return Vec::new();
    };
    if !meta.is_file() || meta.len() > 1024 * 1024 {
        return Vec::new();
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(ids) = text
        .split_whitespace()
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()
    else {
        return Vec::new();
    };
    ranked_subset(ids, vocab, limit)
}

// Rank in the supplied list determines membership. Sorted rows make
// access to the shared Q6 matrix coherent and ties deterministic. Validate
// even the unused tail. An invalid list falls back to the full output.
fn ranked_subset(mut ids: Vec<u32>, vocab: usize, limit: usize) -> Vec<u32> {
    if ids.len() != 65536 || limit == 0 || limit > 65536 || !limit.is_multiple_of(8) {
        return Vec::new();
    }
    let mut seen = std::collections::HashSet::with_capacity(ids.len());
    for &id in &ids {
        if id as usize >= vocab || !seen.insert(id) {
            return Vec::new();
        }
    }
    ids.truncate(limit);
    ids.sort_unstable();
    ids
}

#[test]
fn draft_ranking_precedes_sort_and_checks_tail() {
    let mut ids: Vec<u32> = (0..65536).rev().collect();
    assert_eq!(
        ranked_subset(ids.clone(), 248320, 8),
        (65528..65536).collect::<Vec<_>>()
    );
    assert_eq!(ranked_subset(ids.clone(), 248320, 65536).len(), 65536);
    assert!(ranked_subset(ids.clone(), 248320, 8193).is_empty());
    ids[65535] = 65535;
    assert!(ranked_subset(ids.clone(), 248320, 8192).is_empty());
    ids[65535] = 248320;
    assert!(ranked_subset(ids, 248320, 8192).is_empty());
}

impl Draft {
    fn new(main: &Qwen4Exec) -> Result<Self, EngineError> {
        if !has_embedded_mtp(&main.g) || main.layers.len() != 40 {
            return Err(unsupported("Требуется встроенный слой MTP Qwen4"));
        }
        let g = &main.g;
        let mat =
            |name: &str, cols: usize, rows: usize, count: usize| -> Result<Mat, EngineError> {
                let t = g
                    .tensor(&format!("blk.40.{name}.weight"))
                    .ok_or_else(|| unsupported(format!("MTP: missing {name}")))?;
                if !gemv::supported(t.ty) || t.ne != [cols as u64, rows as u64, count as u64, 1] {
                    return Err(unsupported(format!("MTP: unsupported tensor {name}")));
                }
                Ok(Mat { info: t.clone() })
            };
        let vecf = |name: &str, n: usize| -> Result<Vec<f32>, EngineError> {
            let t = g
                .tensor(&format!("blk.40.{name}.weight"))
                .ok_or_else(|| unsupported(format!("MTP: missing {name}")))?;
            if t.n_elems() != n as u64 {
                return Err(unsupported(format!("MTP: width of {name}")));
            }
            g.try_tensor_to_f32(t)
                .map_err(|e| unsupported(e.to_string()))
        };
        let d = main.n_embd;
        let w = main.hc * d;
        let e = main.n_expert;
        let h = main.n_ff_sh;
        let hc = |name: &str, inj: bool| -> Result<Hc, EngineError> {
            Ok(Hc {
                norm: vecf(&format!("{name}_norm"), w)?,
                down_inject: if inj {
                    Some(mat(&format!("{name}_down_inject"), w, 256 + main.hc, 1)?)
                } else {
                    None
                },
                down: if inj {
                    None
                } else {
                    Some(mat(&format!("{name}_down"), w, 256, 1)?)
                },
                up: mat(&format!("{name}_up"), 256, w, 1)?,
            })
        };
        let layer = Layer {
            hc_attn: hc("hc_attn", true)?,
            hc_ffn: hc("hc_ffn", true)?,
            mixer: Mixer::Full {
                q: mat("attn_q", d, 8192, 1)?,
                k: mat("attn_k", d, 512, 1)?,
                v: mat("attn_v", d, 512, 1)?,
                o: mat("attn_output", 4096, d, 1)?,
                q_norm: vecf("attn_q_norm", 256)?,
                k_norm: vecf("attn_k_norm", 256)?,
                idx: None, // The bounded suffix always fits the QSA budget.
            },
            ffn: Ffn {
                router: mat("ffn_gate_inp", d, e, 1)?,
                gate_exps: mat("ffn_gate_exps", d, 512, e)?,
                up_exps: mat("ffn_up_exps", d, 512, e)?,
                down_exps: mat("ffn_down_exps", 512, d, e)?,
                gate_sh: mat("ffn_gate_shexp", d, h, 1)?,
                up_sh: mat("ffn_up_shexp", d, h, 1)?,
                down_sh: mat("ffn_down_shexp", h, d, 1)?,
                gate_sh_inp: vecf("ffn_gate_inp_shexp", d)?,
            },
            ple: None,
        };
        // Borrow the main model's shapes and mappings. Constructing another
        // full executor first would reload all 40 layers' scalar weights and
        // allocate their recurrent matrices on every first proposal.
        let net = Qwen4Exec {
            #[cfg(feature = "vulkan")]
            pending228: None,
            #[cfg(feature = "vulkan")]
            bg_read228: None,
            g: Arc::clone(g),
            layers: vec![layer],
            tok_embd: Mat {
                info: main.tok_embd.info.clone(),
            },
            output: Mat {
                info: main.output.info.clone(),
            },
            head: hc("nextn.hc_head", false)?,
            st: State {
                kv_k: vec![Kv::default()],
                kv_v: vec![Kv::default()],
                ..Default::default()
            },
            mtp_residual: Vec::new(),
            verify_rows: None,
            #[cfg(feature = "vulkan")]
            draft_prefix: None,
            #[cfg(feature = "vulkan")]
            gpu: None,
            #[cfg(feature = "vulkan")]
            mtp_cache: None,
            prof: [0.; 6],
            ple_table: None,
            ple_hash: None,
            logits: Vec::new(),
            hidden: Vec::new(),
            n_embd: d,
            hc: main.hc,
            n_head: main.n_head,
            n_head_kv: main.n_head_kv,
            head_dim: main.head_dim,
            n_rot: main.n_rot,
            rope_base: main.rope_base,
            eps: main.eps,
            ssm_k_heads: main.ssm_k_heads,
            ssm_v_heads: main.ssm_v_heads,
            ssm_dim: main.ssm_dim,
            ssm_conv: main.ssm_conv,
            n_expert: e,
            n_used: main.n_used,
            n_ff_sh: h,
            max_ctx: DRAFT_CTX,
            idx_heads: main.idx_heads,
            idx_dim: main.idx_dim,
            idx_top_k: main.idx_top_k,
            kpool: main.kpool,
            rope_delta: main.rope_delta,
            rope_sections: main.rope_sections,
        };
        let draft = Self {
            net,
            eh: mat("nextn.eh_proj", d * 2, d, 1)?,
            enorm: vecf("nextn.enorm", d)?,
            hnorm: vecf("nextn.hnorm", w)?,
            subset: subset(g, main.output.rows()),
            #[cfg(feature = "vulkan")]
            arc: None,
        };
        #[cfg(feature = "vulkan")]
        let draft = {
            let mut draft = draft;
            draft.try_setup_gpu(main);
            draft
        };
        Ok(draft)
    }

    fn arc_metrics(&self, requested: usize) -> Option<serde_json::Value> {
        #[cfg(feature = "vulkan")]
        if let Some(g) = &self.arc {
            return Some(g.metrics(requested));
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = requested;
        None
    }

    fn propose_for(
        &mut self,
        model: &Qwen4Exec,
        id: u32,
        count: usize,
        arc_limit: usize,
        #[cfg(feature = "vulkan")] policy: Option<&mut auto::Policy>,
    ) -> Result<(Vec<u32>, usize, bool), EngineError> {
        #[cfg(feature = "vulkan")]
        if let Some(arc) = &self.arc
            && let Some(gpu) = &model.gpu
        {
            let adaptive = arc.adaptive(arc_limit) && gpu.graph.as_ref().is_some_and(|g| g.enabled);
            let budget = if adaptive { arc_limit } else { count };
            match self.propose_gpu(&gpu.device, id, model, budget, adaptive, policy) {
                Ok((ids, steps)) => return Ok((ids, steps, adaptive)),
                Err(err) => {
                    eprintln!("MTP Arc · переход на CPU · {err:#}");
                    self.arc = None;
                    self.clear();
                }
            }
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = arc_limit;
        let ids = self.propose(id, &model.mtp_residual, count)?;
        let steps = ids.len() + usize::from(ids.len() < count);
        Ok((ids, steps, false))
    }

    fn clear(&mut self) {
        self.rewind(0);
    }

    fn rewind(&mut self, pos: usize) {
        #[cfg(feature = "vulkan")]
        if let Some(arc) = &mut self.arc {
            arc.rewind(pos);
        }
        self.net.st.kv_k[0].truncate(pos);
        self.net.st.kv_v[0].truncate(pos);
        self.net.st.rope_pos.truncate(pos);
    }

    fn project(&self, token: u32, hidden: &[f32]) -> Vec<f32> {
        let d = self.net.n_embd;
        let n = self.net.hc;
        let emb = self.net.embed_row(token);
        let mut norm = vec![0.; d];
        ops::rms_norm(&emb, &self.enorm, &mut norm, self.net.eps);
        let mut pairs = vec![0.; 2 * d * n];
        for (i, pair) in pairs.chunks_exact_mut(d * 2).enumerate() {
            let r = i * d..(i + 1) * d;
            pair[..d].copy_from_slice(&norm);
            ops::rms_norm(
                &hidden[r.clone()],
                &self.hnorm[r],
                &mut pair[d..],
                self.net.eps,
            );
        }
        let mut res = vec![0.; n * d];
        gemv::gemm(
            self.eh.info.ty,
            self.net.data(&self.eh),
            &pairs,
            &mut res,
            d * 2,
            d,
            n,
        );
        res
    }

    fn top(&self, hidden: &[f32]) -> Result<u32, EngineError> {
        let out = &self.net.output;
        let ty = out.info.ty;
        let data = self.net.data(out);
        let row = out.info.row_bytes();
        if self.subset.is_empty() {
            let mut logits = vec![0.; out.rows()];
            self.net.mv(out, hidden, &mut logits);
            return argmax(&logits);
        }
        let mut a = q8::Q8Act::default();
        let use_q8 = q8::enabled() && q8::supported(ty);
        if use_q8 {
            a.quantize(hidden);
        }
        self.subset
            .par_iter()
            .with_min_len(512)
            .map(|&id| {
                let off = id as usize * row;
                let r = &data[off..off + row];
                let z = if use_q8 {
                    q8::row_dot_q8(ty, r, &a)
                } else {
                    gemv::row_dot(ty, r, hidden)
                };
                (id, z)
            })
            .filter(|(_, z)| z.is_finite())
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
            .map(|(id, _)| id)
            .ok_or_else(|| unsupported("MTP: no finite draft logits"))
    }

    fn propose(
        &mut self,
        first: u32,
        residual: &[f32],
        count: usize,
    ) -> Result<Vec<u32>, EngineError> {
        if self.net.st.rope_pos.len() + count + 1 > DRAFT_CTX {
            self.clear();
        }
        let mut result = Vec::with_capacity(count);
        let mut token = first;
        let mut h = residual.to_vec();
        for _ in 0..count {
            let pos = self.net.st.rope_pos.len();
            self.net.st.rope_pos.push([pos as i32; 3]);
            let mut res = self.project(token, &h);
            let (att, inj) = self.net.hc_mix(&self.net.layers[0].hc_attn, &res);
            let block = self.net.full_attn(0, &att, pos);
            self.net.hc_combine(&mut res, &block, &inj);
            let (ffn, inj) = self.net.hc_mix(&self.net.layers[0].hc_ffn, &res);
            let block = self.net.ffn(0, &ffn);
            self.net.hc_combine(&mut res, &block, &inj);
            let (head, _) = self.net.hc_mix(&self.net.head, &res);
            token = self.top(&head)?;
            if eos(token) {
                break;
            }
            result.push(token);
            h = res;
        }
        Ok(result)
    }

    // Fill an accepted pair using the target's actual residual, without
    // computing attention, experts or the output head. This also keeps past
    // draft keys visible while the adaptive controller pauses speculation.
    fn warm_last(&mut self, token: u32, hidden: &[f32]) {
        if self.net.st.rope_pos.len() == DRAFT_CTX {
            self.clear();
        }
        let pos = self.net.st.rope_pos.len();
        #[cfg(feature = "vulkan")]
        if let Some(arc) = &mut self.arc {
            arc.queue(pos, token, hidden);
            self.net.st.rope_pos.push([pos as i32; 3]);
            return;
        }
        let res = self.project(token, hidden);
        let (cur, _) = self.net.hc_mix(&self.net.layers[0].hc_attn, &res);
        let Mixer::Full { k, v, k_norm, .. } = &self.net.layers[0].mixer else {
            unreachable!()
        };
        let mut kc = vec![0.; k.rows()];
        let mut vc = vec![0.; v.rows()];
        self.net.mv(k, &cur, &mut kc);
        self.net.mv(v, &cur, &mut vc);
        let (nkv, hd) = (self.net.n_head_kv, self.net.head_dim);
        ops::rms_norm_heads(&mut kc, k_norm, nkv, hd, self.net.eps);
        self.net.rope_at(&mut kc, nkv, hd, [pos as i32; 3]);
        self.net.st.kv_k[0].push(&kc);
        self.net.st.kv_v[0].push(&vc);
        self.net.st.rope_pos.push([pos as i32; 3]);
    }
}

#[derive(Default)]
struct Controller {
    #[cfg(feature = "vulkan")]
    edit: Option<(usize, Vec<u32>)>,
    edit_proposed: usize,
    edit_accepted: usize,
    #[cfg(feature = "vulkan")]
    rows: Option<Vec<u32>>,
    row_proposed: usize,
    row_accepted: usize,
    draft_delay: usize,
    #[cfg(feature = "vulkan")]
    auto: Option<auto::Policy>,
    // Deliberately outside Draft: only the latter survives between answers.
    #[cfg(feature = "vulkan")]
    suffix: Option<Box<lookup::Index>>,
    #[cfg(feature = "vulkan")]
    prompt231: Option<lookup::Prompt>,
    limit: usize,
    depth: usize,
    pause: usize,
    misses: usize,
    slow: usize,
    serial_s: f64,
    sequential: usize,
    rounds: usize,
    proposed: usize,
    accepted: usize,
    rollbacks: usize,
    draft_s: f64,
    verify_s: f64,
    lookup_proposed: usize,
    lookup_accepted: usize,
    lookup_depth: [usize; MAX_LOOKUP + 1],
    lookup_accepted_depth: [usize; MAX_LOOKUP + 1],
}

impl Controller {
    #[cfg(feature = "vulkan")]
    fn finish_edit(
        &mut self,
        draft: Option<&mut Draft>,
        model: &mut Qwen4Exec,
        id: u32,
    ) -> Result<(), EngineError> {
        self.edit = None;
        // The final edit token has not been consumed yet. Keep its pair
        // before eval replaces the preceding target residual. A subsequent
        // neural continuation then sees the same positions as the target.
        if let Some(d) = draft {
            let start = Instant::now();
            d.warm_last(id, &model.mtp_residual);
            self.draft_s += start.elapsed().as_secs_f64();
        }
        let start = Instant::now();
        model.eval(id, true)?;
        self.serial(start.elapsed().as_secs_f64());
        Ok(())
    }

    fn choose(&self, remaining: usize, capacity: usize) -> usize {
        if self.pause > 0 {
            return 0;
        }
        self.depth
            .min(self.limit)
            .min(remaining.saturating_sub(1))
            .min(capacity.saturating_sub(1))
    }
    fn serial(&mut self, elapsed: f64) {
        self.pause = self.pause.saturating_sub(1);
        self.sequential += 1;
        self.serial_s = if self.serial_s > 0. {
            0.8 * self.serial_s + 0.2 * elapsed
        } else {
            elapsed
        };
    }
    // Adaptive Arc already rejects weak drafts before target inference.
    // Retry promptly at a potential transition to a predictable sequence.
    fn shorten_pause(&mut self, accepted: usize) {
        if accepted > 0 {
            self.pause = self.pause.min(1);
        } else {
            self.pause = (self.misses / 2).min(2);
        }
    }
    fn observe(&mut self, n: usize, accepted: usize, draft: f64, verify: f64) {
        self.rounds += 1;
        self.proposed += n;
        self.accepted += accepted;
        self.draft_s += draft;
        self.verify_s += verify;
        let per_token = (draft + verify) / (accepted + 1) as f64;
        if n == 0 || accepted < n {
            self.misses += 1;
            self.depth = accepted.clamp(1, self.limit);
            if accepted == 0 {
                self.pause = 1 << self.misses.min(4);
            }
        } else {
            self.misses = 0;
            self.depth = (self.depth + 1).min(self.limit);
        }
        if self.serial_s == 0.0 && self.rounds == 2 {
            // Collect an actual local decode latency before increasing depth.
            self.pause = self.pause.max(1);
        } else if self.serial_s > 0.0 && per_token > self.serial_s * 1.05 {
            self.slow += 1;
            if self.slow >= 2 {
                self.pause = self.pause.max(8);
                self.depth = 1;
                self.slow = 0;
            }
        } else {
            self.slow = 0;
        }
    }
}

impl Qwen4Exec {
    #[cfg(feature = "vulkan")]
    pub fn prepare_draft_memory(&mut self, prompt_len: usize) {
        // Called before loading a cached prefix or adding KV pages.
        if prompt_len >= DRAFT_CTX {
            if self.gpu.as_ref().is_some_and(|g| g.needs_retirement())
                && !self.keep_sparse(prompt_len)
            {
                // Recheck the full pending input after exporting the state.
                // A successful retry must not be followed by a second,
                // unconditional release of the now affordable graph.
                self.end_fast_decode_for(prompt_len);
            }
            if let Some(off) = &self.gpu {
                off.discard_prepared_draft();
            }
            if !self.sparse_mtp() || !self.keep_sparse(prompt_len) {
                self.mtp_cache = None;
            }
        }
    }
    #[cfg(feature = "vulkan")]
    pub fn capture_draft_prefix(&mut self, prompt_len: usize) {
        let limit = crate::tuning::setting("ISKRA_DRAFT_PREFIX")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        self.capture_prefix_rows(prompt_len, limit);
    }
    #[cfg(feature = "vulkan")]
    pub(super) fn capture_prefix_rows(&mut self, prompt_len: usize, limit: usize) {
        self.draft_prefix = None;
        let history = self.history().len();
        if limit == 0 || prompt_len >= DRAFT_CTX || history >= prompt_len {
            return;
        }
        // A still-active decoder may retain the true preceding rows, never
        // rows from rejected positions. A restored prefix has only its last
        // residual. It belongs to the first new token, including a pending
        // length-limited token.
        let previous = history > 0 && self.mtp_residual.len() == self.hc * self.n_embd;
        let recent = self
            .gpu
            .as_ref()
            .and_then(|off| off.graph.as_ref())
            .and_then(|g| g.previous_residuals(history));
        let first = history - recent.map_or(usize::from(previous), |rows| rows.len());
        if let Some(mut tail) = PromptTail::new(prompt_len, first, limit) {
            if let Some(rows) = recent {
                for (j, row) in rows.iter().enumerate().skip(tail.first - first) {
                    tail.push(first + j, row);
                }
            } else if previous {
                tail.push(first, &self.mtp_residual);
            }
            self.draft_prefix = Some(tail);
        }
    }
}

// Capture residuals by absolute position, independent of input tile widths.
// At most 127 rows (just under 4 MiB) are retained. The final prompt row
// belongs to the first generated token, so it must never be warmed here.
#[cfg(any(feature = "vulkan", test))]
pub(super) struct PromptTail {
    first: usize,
    end: usize,
    rows: Vec<Vec<f32>>,
}
#[cfg(any(feature = "vulkan", test))]
impl PromptTail {
    fn new(prompt_len: usize, available_from: usize, limit: usize) -> Option<Self> {
        let end = prompt_len.checked_sub(1)?;
        let first = available_from.max(end.saturating_sub(limit.min(127)));
        (first < end).then(|| Self {
            first,
            end,
            rows: Vec::with_capacity(end - first),
        })
    }

    pub(super) fn push(&mut self, pos: usize, row: &[f32]) {
        if pos < self.end && pos == self.first + self.rows.len() {
            self.rows.push(row.to_vec());
        }
    }

    pub(super) fn pairs(self, ids: &[u32]) -> Vec<(u32, Vec<f32>)> {
        if self.end + 1 != ids.len() || self.first + self.rows.len() != self.end {
            // A partial capture must never shift token / residual alignment.
            return Vec::new();
        }
        ids[self.first + 1..]
            .iter()
            .copied()
            .zip(self.rows)
            .collect()
    }
}
pub struct Speculator {
    #[cfg(feature = "vulkan")]
    prompt: Vec<(u32, Vec<f32>)>,
    primed: usize,
    draft: Option<Box<Draft>>,
    checkpoint: Checkpoint,
    ctrl: Controller,
}

impl Speculator {
    /// Avoid constructing a cold draft graph for a very short exchange.
    /// Retain the actual target residuals in case the answer continues.
    #[cfg(feature = "vulkan")]
    pub fn begin_conversation(&mut self) {
        if self.draft.is_none() && self.ctrl.auto.is_some() && !self.prompt.is_empty() {
            self.ctrl.draft_delay = crate::tuning::setting("ISKRA_COLD_TOKENS")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(6)
                .min(32);
        }
    }

    // Loading the neural draft can cost more than generating several rows
    // serially. Keep the option to start it if no pattern emerges, and
    // always reuse an existing warm draft.
    #[cfg(feature = "vulkan")]
    pub fn begin_table(&mut self) {
        if self.draft.is_none() && self.prompt.is_empty() {
            self.ctrl.draft_delay = std::env::var("ISKRA_TABLE_DELAY")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(64)
                .min(128);
        }
    }

    /// Applies to the coming verification only. Never reuse a rejected suffix.
    #[cfg(feature = "vulkan")]
    pub fn suggest_rows(&mut self, ids: Vec<u32>) {
        self.ctrl.rows = Some(ids);
    }

    #[cfg(feature = "vulkan")]
    pub fn attach_edit(&mut self, base: usize, ids: Vec<u32>) {
        if ids.len() > 1 && self.ctrl.limit == MAX_ARC_DRAFT {
            self.ctrl.edit = Some((base, ids));
        }
    }

    pub fn new(model: &mut Qwen4Exec, limit: usize) -> Result<Self, EngineError> {
        let capacity = MAX_CPU_DRAFT;
        #[cfg(feature = "vulkan")]
        let limit = if model.gpu.as_ref().is_some_and(|g| g.retired) {
            0
        } else {
            limit
        };
        #[cfg(feature = "vulkan")]
        let capacity = model
            .gpu
            .as_ref()
            .and_then(|g| g.graph.as_ref())
            .map_or(capacity, |g| {
                if g.first == 0 {
                    g.max_n.saturating_sub(1).min(MAX_ARC_DRAFT)
                } else {
                    0
                }
            });
        if limit > capacity {
            return Err(unsupported(format!(
                "MTP: глубина должна быть от 0 до {capacity}"
            )));
        }
        if limit > 0 && !has_embedded_mtp(&model.g) {
            return Err(unsupported("MTP: слой 40 отсутствует"));
        }
        // Cache only resident Vulkan resources. A new answer always starts
        // with a fresh suffix, position zero, and independent measurements.
        #[cfg(feature = "vulkan")]
        let draft = model.mtp_cache.take().filter(|_| {
            limit > 0
                && (model.history().len() < DRAFT_CTX || model.sparse_mtp())
                && model
                    .gpu
                    .as_ref()
                    .is_some_and(|off| off.graph.is_some() && off.suffix_start() == 0)
        });
        #[cfg(not(feature = "vulkan"))]
        let draft = None;
        #[cfg(feature = "vulkan")]
        let resident = limit > 0
            && (model.history().len() < DRAFT_CTX || model.sparse_mtp())
            && model
                .gpu
                .as_ref()
                .and_then(|g| g.graph.as_ref())
                .is_some_and(|g| g.first == 0);
        #[cfg(feature = "vulkan")]
        let prompt = model
            .draft_prefix
            .take()
            .filter(|_| resident)
            .map(|tail| tail.pairs(model.history()))
            .unwrap_or_default();
        #[cfg(feature = "vulkan")]
        let spec231 = if resident && crate::device::long224() && model.history().len() >= DRAFT_CTX
        {
            std::env::var("ISKRA_SPEC231").ok()
        } else {
            None
        };
        Ok(Self {
            #[cfg(feature = "vulkan")]
            prompt,
            primed: 0,
            draft,
            checkpoint: Checkpoint::default(),
            ctrl: Controller {
                #[cfg(feature = "vulkan")]
                suffix: lookup::Index::new(resident),
                #[cfg(feature = "vulkan")]
                prompt231: if matches!(spec231.as_deref(), Some("1" | "2"))
                    && std::env::var_os("ISKRA_NO_LOOKUP").is_none()
                {
                    lookup::Prompt::new(model.history())
                } else {
                    None
                },
                #[cfg(feature = "vulkan")]
                auto: (resident && auto::enabled()).then(|| {
                    let mut p = auto::Policy::runtime();
                    if matches!(spec231.as_deref(), Some("1" | "3")) && p.reach_limit.is_some() {
                        p.adaptive231 = Some(auto::Adaptive231::default());
                    }
                    p.request228(
                        crate::device::long224(),
                        std::env::var("ISKRA_MTP228").ok().as_deref(),
                    );
                    if let Some(trial) = model
                        .gpu
                        .as_ref()
                        .and_then(|o| o.graph.as_ref())
                        .and_then(|g| g.staged_trial)
                    {
                        p.staged = trial;
                    }
                    p
                }),
                limit,
                depth: limit.min(1),
                ..Default::default()
            },
        })
    }

    pub fn finish(self, model: &mut Qwen4Exec) {
        #[cfg(feature = "vulkan")]
        if let Some(mut draft) = self.draft
            && draft.arc.is_some()
            && (model.history().len() < DRAFT_CTX || model.sparse_mtp())
        {
            draft.clear();
            draft.arc.as_mut().unwrap().restart();
            model.mtp_cache = Some(draft);
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = model;
    }

    pub fn metrics(&self) -> serde_json::Value {
        let c = &self.ctrl;
        let bins = if c.lookup_depth[MAX_LOOKUP] != 0 {
            MAX_LOOKUP + 1
        } else if c.limit <= LEGACY_ARC_DRAFT {
            LEGACY_ARC_DRAFT + 1
        } else {
            MAX_ARC_DRAFT + 1
        };
        let report = serde_json::json!({
            "prompt_pairs":self.primed,
            "lookup_proposed":c.lookup_proposed,"lookup_accepted":c.lookup_accepted,
            "edit_proposed":c.edit_proposed,"edit_accepted":c.edit_accepted,
            "row_proposed":c.row_proposed,"row_accepted":c.row_accepted,
            "draft_delay":c.draft_delay,
            "lookup_depth":&c.lookup_depth[..bins],"lookup_accepted_depth":&c.lookup_accepted_depth[..bins],
            "max_depth":c.limit,"rounds":c.rounds,"proposed":c.proposed,"accepted":c.accepted,
            "acceptance":if c.proposed>0 {Some(c.accepted as f64/c.proposed as f64)}else{None},
            "rollbacks":c.rollbacks,"serial_steps":c.sequential,
            "draft_s":c.draft_s,"verify_replay_s":c.verify_s,
            "draft_arc":self.draft.as_deref().and_then(|d| d.arc_metrics(c.limit)),
            "draft_vocab":self.draft.as_ref().map(|d| if d.subset.is_empty(){d.net.output.rows()}else{d.subset.len()}),
        });
        #[cfg(feature = "vulkan")]
        let report = {
            let mut active = report;
            if let Some(size) = active["draft_arc"]["local_vocab"].as_u64() {
                active["draft_vocab"] = size.into();
            } else if let (Some(size), Some(extra)) = (
                active["draft_vocab"].as_u64(),
                active["draft_arc"]["extend_slots"].as_u64(),
            ) {
                active["draft_vocab"] = (size + extra).into();
            }
            active
        };
        #[cfg(feature = "vulkan")]
        let report = if let Some(index) = &c.suffix {
            let mut report = report;
            report["suffix"] = serde_json::json!({
                "queries":index.queries, "indexed_branches":index.branch_count(),
                "draft_proposed":index.draft_proposed, "draft_accepted":index.draft_accepted,
                "rejoin_proposed":index.rejoin_proposed,"rejoin_accepted":index.rejoin_accepted,
            });
            report
        } else {
            report
        };
        #[cfg(feature = "vulkan")]
        let report = if let Some(index) = &c.prompt231 {
            let mut report = report;
            report["prompt231"] = index.metrics();
            report
        } else {
            report
        };
        #[cfg(feature = "vulkan")]
        if let Some(policy) = &c.auto {
            let mut report = report;
            report["auto"] = serde_json::json!({
                "checked_links":policy.checked, "pauses":policy.pauses,
                "reach_limit":policy.reach_limit,
                "staged":policy.staged,
                "draft_step_ms":policy.draft_ms,
                "target_ms":(0..=c.limit).map(|n|policy.target_ms(n)).collect::<Vec<_>>(),
            });
            if let Some(state) = &policy.adaptive231 {
                report["auto"]["spec231"] = state.metrics();
            }
            if policy.mode228() != 0 {
                report["auto"]["sparse228"] = serde_json::json!({
                    "mode":policy.mode228(), "rounds":policy.rounds228,
                    "suppressed_pauses":policy.suppressed228,
                    "samples_above_old_cap":policy.slow_samples228,
                });
            }
            return report;
        }
        report
    }

    /// Commit the already selected token. Return extra tokens accepted by
    /// the main model and leave its next-token logits ready for the caller.
    /// The last possible output slot is always left for the outer loop so
    /// normal EOS and truncation handling apply unchanged.
    pub fn advance(
        &mut self,
        model: &mut Qwen4Exec,
        id: u32,
        remaining: usize,
    ) -> Result<Vec<u32>, EngineError> {
        #[cfg(feature = "vulkan")]
        let sparse = self.ctrl.limit > 0 && model.begin_sparse_mtp();
        #[cfg(feature = "vulkan")]
        if let Some(policy) = &mut self.ctrl.auto {
            policy.enter228(sparse);
        }
        #[cfg(feature = "vulkan")]
        if !sparse
            && model.history().len() >= DRAFT_CTX
            && model.keep_sparse(model.history().len() + 1)
        {
            self.draft = None;
            self.prompt.clear();
            self.ctrl.auto = None;
            self.ctrl.suffix = None;
            self.ctrl.limit = 0;
            self.ctrl.depth = 0;
            let t = Instant::now();
            model.eval(id, true)?;
            self.ctrl.serial(t.elapsed().as_secs_f64());
            return Ok(Vec::new());
        }
        #[cfg(feature = "vulkan")]
        if !sparse
            && model.history().len() >= DRAFT_CTX
            && model
                .gpu
                .as_ref()
                .is_some_and(|off| off.retired || off.needs_retirement())
        {
            if self.ctrl.limit != 0 || self.draft.is_some() {
                self.draft = None;
                self.ctrl.limit = 0;
                self.ctrl.depth = 0;
                self.ctrl.auto = None;
                self.ctrl.suffix = None;
                self.prompt.clear();
                self.checkpoint = Checkpoint::default();
            }
            model.end_fast_decode();
        }
        #[cfg(feature = "vulkan")]
        if !sparse
            && model.history().len() >= DRAFT_CTX
            && self.draft.as_ref().is_some_and(|d| d.arc.is_some())
        {
            // The draft owns no target state. Flush the target exactly once
            // and let subsequent hybrid steps create a CPU-only draft.
            self.draft = None;
            model.end_fast_decode();
            self.ctrl.auto = None;
            self.ctrl.suffix = None;
        }
        #[cfg(feature = "vulkan")]
        if !self.prompt.is_empty() && self.ctrl.sequential < self.ctrl.draft_delay {
            let t = Instant::now();
            if model.history().len() + 1 < DRAFT_CTX
                && model.mtp_residual.len() == model.hc * model.n_embd
            {
                self.prompt.push((id, model.mtp_residual.clone()));
            } else {
                self.prompt.clear();
            }
            model.eval(id, true)?;
            let elapsed = t.elapsed().as_secs_f64();
            self.ctrl.serial(elapsed);
            if let Some(policy) = &mut self.ctrl.auto {
                policy.observe_target(0, elapsed);
            }
            return Ok(Vec::new());
        }
        #[cfg(feature = "vulkan")]
        if !self.prompt.is_empty() {
            let t = Instant::now();
            if self.draft.is_none() {
                self.draft = Some(Box::new(Draft::new(model)?));
            }
            let d = self.draft.as_mut().unwrap();
            if d.arc.is_some() {
                self.primed = self.prompt.len();
                for (token, residual) in self.prompt.drain(..) {
                    d.warm_last(token, &residual);
                }
            } else {
                self.prompt.clear();
            }
            self.ctrl.draft_s += t.elapsed().as_secs_f64();
        }
        let c = &mut self.ctrl;
        let depth = c
            .choose(
                remaining,
                model.max_ctx.saturating_sub(model.history().len()),
            )
            .min(MAX_CPU_DRAFT);
        let arc_limit = 0;
        // The fallback remains bounded by its original policy. Only a
        // confidence-scored resident draft may request more than three rows.
        #[cfg(feature = "vulkan")]
        let (depth, arc_limit, lookup_limit) =
            match model.gpu.as_ref().and_then(|off| off.graph.as_ref()) {
                Some(g) if g.enabled && g.first == 0 => {
                    // Draft KV positions are relative to the current
                    // suffix. The target's absolute position is not a
                    // draft offset. Its remaining slots still bound n.
                    let (history, ctx) = if sparse {
                        (0, model.max_ctx - model.history().len())
                    } else {
                        (model.history().len(), model.max_ctx)
                    };
                    let lookup_limit = lookup_capacity(c.limit, g.max_n, remaining, history, ctx);
                    let cap = lookup_limit.min(MAX_ARC_DRAFT);
                    (depth.min(LEGACY_ARC_DRAFT).min(cap), cap, lookup_limit)
                }
                Some(_) => (depth.min(LEGACY_ARC_DRAFT), arc_limit, 0),
                None => (depth, arc_limit, 0),
            };
        #[cfg(feature = "vulkan")]
        let rows = c.rows.take();
        #[cfg(feature = "vulkan")]
        if lookup_limit > 0 && std::env::var_os("ISKRA_NO_LOOKUP").is_none() {
            let edit = c.edit.as_ref().and_then(|(base, ids)| {
                edit_tail(ids, model.history().get(*base..)?, id, lookup_limit)
            });
            if edit.is_some_and(|tail| tail.is_empty()) {
                // The target, not the proposal, determines whether to stop.
                c.finish_edit(self.draft.as_deref_mut(), model, id)?;
                return Ok(Vec::new());
            }
            let from_edit = edit.is_some();
            let row_tail = verified_width(rows.as_deref().unwrap_or_default(), lookup_limit);
            let from_rows = !from_edit && !row_tail.is_empty();
            let guess = if let Some(ids) = edit {
                ids
            } else if from_rows {
                row_tail
            } else if let Some(index) = &mut c.suffix {
                index.query(draft_history(model.history()), id, lookup_limit)
            } else if c.auto.is_some() {
                lookup::vetted(draft_history(model.history()), id, lookup_limit)
            } else {
                lookup::continuation(draft_history(model.history()), id, lookup_limit)
            };
            let from_prompt = guess.is_empty() && sparse && c.prompt231.is_some();
            let guess = if from_prompt {
                let cold = self.draft.is_none() && remaining <= 48;
                c.prompt231
                    .as_mut()
                    .unwrap()
                    .query(model.history(), id, lookup_limit, cold)
            } else {
                guess
            };
            if !guess.is_empty() {
                let mut batch = vec![id];
                batch.extend_from_slice(guess);
                let n = batch.len() - 1;
                let t = Instant::now();
                if let Some(d) = &mut self.draft {
                    d.warm_last(id, &model.mtp_residual);
                }
                let accepted = model
                    .try_graph_verify(&batch)?
                    .ok_or_else(|| unsupported("Проверка продолжения недоступна"))?;
                if let Some(d) = &mut self.draft {
                    let g = model.gpu.as_mut().unwrap().graph.as_mut().unwrap();
                    for (j, &token) in batch[1..1 + accepted].iter().enumerate() {
                        d.warm_last(token, g.verified_residual(j));
                    }
                }
                c.lookup_proposed += n;
                c.lookup_accepted += accepted;
                if from_edit {
                    c.edit_proposed += n;
                    c.edit_accepted += accepted;
                    if accepted < n {
                        c.edit = None;
                    }
                } else if from_rows {
                    c.row_proposed += n;
                    c.row_accepted += accepted;
                } else if from_prompt {
                    c.prompt231.as_mut().unwrap().outcome(n, accepted);
                } else if let Some(index) = &mut c.suffix {
                    index.outcome(n, accepted);
                }
                c.lookup_depth[n] += 1;
                c.lookup_accepted_depth[accepted] += 1;
                c.rollbacks += usize::from(n > accepted);
                let elapsed = t.elapsed().as_secs_f64();
                c.observe(n, accepted, 0., elapsed);
                c.shorten_pause(accepted);
                if let Some(policy) = &mut c.auto {
                    // Neural timing bins only represent widths 1..8.
                    if n <= MAX_ARC_DRAFT {
                        policy.observe_target(n, elapsed);
                    }
                    // A lookup miss is not a failed neural proposal.
                    c.pause = 0;
                }
                return Ok(batch[1..1 + accepted].to_vec());
            }
        }
        // The first sparse draft upload costs about 0.95 s. A small
        // remaining budget cannot recover it. Cheap verified lookups
        // above this point remain eligible, as does a warm draft.
        #[cfg(feature = "vulkan")]
        let cold_short = sparse && self.draft.is_none() && remaining <= 48;
        #[cfg(not(feature = "vulkan"))]
        let cold_short = false;
        if depth == 0 || c.sequential < c.draft_delay || cold_short {
            if let Some(d) = &mut self.draft
                && remaining > 2
                && remaining > c.pause + 1
            {
                let t = Instant::now();
                d.warm_last(id, &model.mtp_residual);
                c.draft_s += t.elapsed().as_secs_f64();
            }
            let t = Instant::now();
            model.eval(id, true)?;
            let elapsed = t.elapsed().as_secs_f64();
            c.serial(elapsed);
            #[cfg(feature = "vulkan")]
            if arc_limit > 0
                && let Some(policy) = &mut c.auto
            {
                policy.observe_target(0, elapsed);
            }
            return Ok(Vec::new());
        }
        let t = Instant::now();
        if model.mtp_residual.len() != model.hc * model.n_embd {
            return Err(unsupported(
                "MTP: отсутствует остаточное состояние последнего токена",
            ));
        }
        if self.draft.is_none() {
            self.draft = Some(Box::new(Draft::new(model)?));
        }
        let draft = self.draft.as_mut().unwrap();
        // Keep graph creation in the public total, but out of the per-step
        // cost used for deciding whether to extend a chain.
        #[cfg(feature = "vulkan")]
        let started = c.auto.as_ref().map(|_| Instant::now());
        let (proposals, attempts, adaptive) = draft.propose_for(
            model,
            id,
            depth,
            arc_limit,
            #[cfg(feature = "vulkan")]
            c.auto.as_mut(),
        )?;
        let draft_s = t.elapsed().as_secs_f64();
        #[cfg(feature = "vulkan")]
        let step_time = started.map(|t| t.elapsed().as_secs_f64());
        let t = Instant::now();
        let n = proposals.len();
        // The verifier consumes the proposals. Preserve only chains with
        // a possible successor after a mismatch, and only for this answer.
        #[cfg(feature = "vulkan")]
        let staged = (arc_limit > 0 && n >= 2 && c.suffix.is_some()).then(|| proposals.clone());
        let (accepted, rolled_back) = if n == 0 {
            // An EOS or skipped weak proposal has still cached the current
            // input pair. Never treat the draft as a selected output.
            model.eval(id, true)?;
            (Vec::new(), false)
        } else {
            commit_batch(&mut self.checkpoint, draft, model, id, proposals, attempts)?
        };
        c.rollbacks += usize::from(rolled_back);
        #[cfg(feature = "vulkan")]
        if let (Some(index), Some(ids)) = (&mut c.suffix, staged) {
            index.rejected(draft_history(model.history()), &ids[accepted.len()..]);
        }
        let verify_s = t.elapsed().as_secs_f64();
        c.observe(n, accepted.len(), draft_s, verify_s);
        if adaptive {
            c.shorten_pause(accepted.len());
            #[cfg(feature = "vulkan")]
            if let (Some(policy), Some(draft_s)) = (&mut c.auto, step_time) {
                c.pause = policy.complete(n, accepted.len(), attempts, draft_s, verify_s);
            }
        }
        #[cfg(feature = "vulkan")]
        if let Some(arc) = &mut draft.arc
            && n <= MAX_ARC_DRAFT
        {
            arc.outcome(n, accepted.len());
        }
        Ok(accepted)
    }
}

// The proposal loop appends a pair *before* predicting each next token.
// EOS or a filtered candidate still consumes one pair. A confidence cut
// after including a candidate does not. Use the actual number of steps.
fn keep_first_pair(len: usize, attempts: usize) -> usize {
    len.saturating_sub(attempts.saturating_sub(1))
}

fn commit_batch(
    checkpoint: &mut Checkpoint,
    draft: &mut Draft,
    model: &mut Qwen4Exec,
    id: u32,
    proposals: Vec<u32>,
    attempts: usize,
) -> Result<(Vec<u32>, bool), EngineError> {
    debug_assert!(attempts == proposals.len() || attempts == proposals.len() + 1);
    let mut batch = Vec::with_capacity(proposals.len() + 1);
    batch.push(id);
    batch.extend_from_slice(&proposals);
    #[cfg(feature = "vulkan")]
    if let Some(accepted) = model.try_graph_verify(&batch)? {
        let rolled_back = accepted < proposals.len();
        // The target has already discarded all rejected rows. Use its
        // preceding residual for each accepted token, including the last
        // one that was never fed back to the proposal loop.
        draft.rewind(keep_first_pair(draft.net.st.rope_pos.len(), attempts));
        let graph = model
            .gpu
            .as_mut()
            .and_then(|off| off.graph.as_mut())
            .ok_or_else(|| unsupported("MTP: отсутствует граф проверки"))?;
        for (j, &token) in proposals[..accepted].iter().enumerate() {
            draft.warm_last(token, graph.verified_residual(j));
        }
        return Ok((proposals[..accepted].to_vec(), rolled_back));
    }
    checkpoint.record(model);
    let verdict = verify(model, &batch);
    let result = match verdict {
        Ok(Verification::All { preceding }) => {
            // Even when every ID matches, the draft's intermediate hidden
            // states are approximations. Keep the first true pair and
            // replace every following slot, including a step predicting EOS.
            draft.rewind(keep_first_pair(draft.net.st.rope_pos.len(), attempts));
            debug_assert_eq!(proposals.len(), preceding.len());
            for (&token, row) in proposals.iter().zip(&preceding) {
                draft.warm_last(token, row);
            }
            (proposals, false)
        }
        Ok(Verification::Partial(n)) => {
            checkpoint.restore(model);
            // Each draft step stores the input pair before scoring a token.
            // Keep only the first pair (id, last target residual), discard
            // all tentative pairs, including any step that predicted EOS.
            draft.rewind(keep_first_pair(draft.net.st.rope_pos.len(), attempts));
            // Recompute only the committed prefix. For a partial match
            // recheck greedy decisions against the single-token executor
            // as well, since batched matmuls may round differently.
            model.eval(id, true)?;
            let mut retained = Vec::with_capacity(n);
            for &tok in &proposals[..n] {
                if argmax(&model.logits)? != tok {
                    break;
                }
                draft.warm_last(tok, &model.mtp_residual);
                model.eval(tok, true)?;
                retained.push(tok);
            }
            (retained, true)
        }
        Err(e) => {
            checkpoint.restore(model);
            draft.clear();
            return Err(e);
        }
    };
    Ok(result)
}

enum Verification {
    All { preceding: Vec<Vec<f32>> },
    Partial(usize),
}

fn verify(model: &mut Qwen4Exec, batch: &[u32]) -> Result<Verification, EngineError> {
    debug_assert!((2..=MAX_CPU_DRAFT + 1).contains(&batch.len()));
    model.verify_rows = Some(Vec::new());
    let forward = model.prefill(batch);
    let mut residuals = model.verify_rows.take().unwrap_or_default();
    forward?;
    if residuals.len() != batch.len()
        || residuals.iter().any(|r| r.len() != model.hc * model.n_embd)
    {
        return Err(unsupported(
            "MTP: проверка не вернула остаточные состояния для всех токенов",
        ));
    }
    // The proposal vocabulary is deliberately ignored here. A match must
    // win a full-vocabulary argmax of the target at the preceding position.
    let mut heads = Vec::with_capacity(batch.len() * model.n_embd);
    for res in &residuals {
        let (head, _) = model.hc_mix(&model.head, res);
        heads.extend_from_slice(&head);
    }
    let scores = score_batch(model, &heads, batch.len());
    let mut rows = scores.chunks_exact(model.output.rows());
    for (i, &proposed) in batch[1..].iter().enumerate() {
        if argmax(rows.next().unwrap())? != proposed {
            return Ok(Verification::Partial(i));
        }
    }
    model.logits.copy_from_slice(rows.next().unwrap());
    model
        .hidden
        .copy_from_slice(&heads[heads.len() - model.n_embd..]);
    model.mtp_residual = residuals.pop().unwrap();
    Ok(Verification::All {
        preceding: residuals,
    })
}

fn score_batch(model: &Qwen4Exec, heads: &[f32], n: usize) -> Vec<f32> {
    // On Vulkan keep the same GEMV kernel and precision as the normal
    // decoder. CPU GEMM reuses each Q6_K row across the entire small batch,
    // avoiding repeated scans of the full 248k-row output tensor.
    #[cfg(feature = "vulkan")]
    if model.gpu.is_some() {
        let mut logits = vec![0.; n * model.output.rows()];
        for (x, y) in heads
            .chunks_exact(model.n_embd)
            .zip(logits.chunks_exact_mut(model.output.rows()))
        {
            model.mv(&model.output, x, y);
        }
        return logits;
    }
    model.mm(&model.output, heads, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draft_kv(draft: &Draft) -> std::io::Result<Vec<u8>> {
        let st = &draft.net.st;
        let mut bytes = Vec::new();
        for kv in [&st.kv_k[0], &st.kv_v[0]] {
            kv.write_pages(&mut bytes, st.rope_pos.len())?;
        }
        Ok(bytes)
    }

    // Real Qwen4 tensors, only the first four target layers and 64 output
    // rows. The fake prefix exercises the 128-token page boundary and a
    // four-token indexer boundary without running 128 actual forward passes.
    #[test]
    #[ignore = "set ISKRA_MODEL to the first UD-IQ4_XS shard"]
    fn embedded_layer_and_partial_rollback_across_page() -> anyhow::Result<()> {
        let path = std::env::var_os("ISKRA_MODEL").ok_or_else(|| unsupported("set ISKRA_MODEL"))?;
        let g = Arc::new(GgufFile::open(path)?);
        let mut model = Qwen4Exec::new(g, 256)?;
        let mut draft = Draft::new(&model)?;
        assert!(matches!(
            draft.subset.len(),
            0 | 8192 | 16384 | 32768 | 40960 | 49152 | 57344 | 65536
        ));
        draft.subset = (0..64).collect();
        let h = model.embed_row(42).repeat(4);
        let trial = draft.propose(42, &h, 2)?;
        assert_eq!(trial.len(), 2);
        assert!(trial.iter().all(|&id| id < 64));
        draft.clear();

        model.layers.truncate(4);
        model.st.ssm.truncate(4);
        model.st.conv.truncate(4);
        model.output.info.ne[1] = 64;
        model.output.info.n_bytes = 64 * model.output.info.row_bytes() as u64;
        model.logits.truncate(64);
        // Include the four-row Q8 CPU kernel and a remainder. The verifier
        // must make the same decision as a separate GEMV for each row.
        let cases = (0..MAX_CPU_DRAFT + 1)
            .flat_map(|i| model.embed_row(i as u32 + 61))
            .collect::<Vec<f32>>();
        let scores = score_batch(&model, &cases, MAX_CPU_DRAFT + 1);
        let mut single = vec![0.; 64];
        for (x, y) in cases
            .chunks_exact(model.n_embd)
            .zip(scores.chunks_exact(64))
        {
            model.mv(&model.output, x, &mut single);
            assert_eq!(y, single);
        }
        model.st.toks = vec![1; 127];
        model.st.rope_pos = (0..127).map(|p| [p; 3]).collect();
        model.st.idx_p[3] = vec![0.; 31 * model.idx_dim];
        model.st.idx_k[3] = vec![0.1; 3 * model.idx_dim];
        for _ in 0..127 {
            model.st.kv_k[3].push(&[0.; 512]);
            model.st.kv_v[3].push(&[0.; 512]);
        }
        let mut before = Checkpoint::default();
        before.record(&model);
        model.eval(42, true)?;
        let good = argmax(&model.logits)?;
        model.eval(good, true)?;
        let bad = (argmax(&model.logits)? + 1) % 64;
        let serial_logits = model.logits.clone();
        let serial_raw = model.st.idx_k.clone();
        let serial_pooled = model.st.idx_p.clone();
        let serial_ple = model.st.ple_hist.clone();
        let serial_state = model.st.ssm.clone();
        let serial_res = model.mtp_residual.clone();
        before.restore(&mut model);
        assert_eq!(model.history().len(), 127);
        let mut cp = Checkpoint::default();
        // Seed the private draft cache with a previous pair and the two
        // speculative steps. Only the latter's inputs may be rewound.
        draft.warm_last(17, &h);
        draft.propose(42, &h, 2)?;
        let (accepted, rolled) =
            commit_batch(&mut cp, &mut draft, &mut model, 42, vec![good, bad], 2)?;
        assert!(rolled);
        assert_eq!(accepted, &[good]);
        assert_eq!(draft.net.st.rope_pos.len(), 3);
        assert_eq!(&model.history()[127..], &[42, good]);
        assert_eq!(model.st.rope_pos.len(), 129);
        assert_eq!(model.logits, serial_logits);
        assert_eq!(model.st.idx_p, serial_pooled);
        assert_eq!(model.st.idx_k, serial_raw);
        assert_eq!(model.st.ple_hist, serial_ple);
        assert_eq!(model.st.ssm, serial_state);
        assert_eq!(model.mtp_residual, serial_res);
        // Rejection of the first draft must not commit any speculative IDs.
        let start = model.history().len();
        before.record(&model);
        model.eval(37, true)?;
        let expected = argmax(&model.logits)?;
        let serial_logits = model.logits.clone();
        before.restore(&mut model);
        draft.propose(37, &model.mtp_residual, 1)?;
        let (accepted, rolled) = commit_batch(
            &mut cp,
            &mut draft,
            &mut model,
            37,
            vec![(expected + 1) % 64],
            1,
        )?;
        assert!(rolled && accepted.is_empty());
        assert_eq!(draft.net.st.rope_pos.len(), 4);
        assert_eq!(&model.history()[start..], &[37]);
        assert_eq!(model.logits, serial_logits);
        // A complete match keeps the extra row and returns ready logits.
        before.record(&model);
        model.eval(17, true)?;
        let expected = argmax(&model.logits)?;
        model.eval(expected, true)?;
        let next = argmax(&model.logits)?;
        before.restore(&mut model);
        // Build an independent reference from the actual preceding target
        // rows. Poison all tentative pairs after the first one below: a
        // correct ID does not imply a correct hidden state.
        before.record(&model);
        draft.warm_last(17, &model.mtp_residual);
        model.verify_rows = Some(Vec::new());
        model.prefill(&[17, expected, next])?;
        let reference = model.verify_rows.take().unwrap();
        draft.warm_last(expected, &reference[0]);
        draft.warm_last(next, &reference[1]);
        let target_kv = draft_kv(&draft)?;
        before.restore(&mut model);
        draft.rewind(4);
        for attempts in [2, 3] {
            draft.warm_last(17, &model.mtp_residual);
            draft.warm_last(expected, &h);
            if attempts == 3 {
                // An extra attempt predicted EOS and left a tentative row.
                draft.warm_last(next, &h);
            }
            let (accepted, rolled) = commit_batch(
                &mut cp,
                &mut draft,
                &mut model,
                17,
                vec![expected, next],
                attempts,
            )?;
            assert!(!rolled);
            assert_eq!(accepted, &[expected, next]);
            assert_eq!(draft.net.st.rope_pos.len(), 7);
            assert!(draft_kv(&draft)? == target_kv);
            cp.restore(&mut model);
            draft.rewind(4);
        }
        draft.propose(17, &model.mtp_residual, 1)?;
        let (accepted, rolled) =
            commit_batch(&mut cp, &mut draft, &mut model, 17, vec![expected], 1)?;
        assert!(!rolled);
        assert_eq!(accepted, &[expected]);
        assert_eq!(draft.net.st.rope_pos.len(), 6);
        assert_eq!(argmax(&model.logits)?, next);
        assert_eq!(&model.history()[start..], &[37, 17, expected]);
        // A bad input must not poison the next decode or leave verification
        // active for normal prefill.
        let old_logits = model.logits.clone();
        let old_history = model.history().to_vec();
        assert!(commit_batch(&mut cp, &mut draft, &mut model, 3, vec![u32::MAX], 1).is_err());
        assert!(model.verify_rows.is_none());
        assert_eq!(model.logits, old_logits);
        assert_eq!(model.history(), old_history);
        assert!(draft.net.st.rope_pos.is_empty());
        #[cfg(feature = "vulkan")]
        {
            // A neural continuation after a complete edit must see the
            // final edit token paired with the state from before its eval.
            let mut control = Controller {
                edit: Some((model.history().len() - 1, vec![expected, 38])),
                ..Default::default()
            };
            draft.warm_last(38, &model.mtp_residual);
            let final_edit_kv = draft_kv(&draft)?;
            draft.clear();
            control.finish_edit(Some(&mut draft), &mut model, 38)?;
            assert!(control.edit.is_none());
            assert_eq!(control.sequential, 1);
            assert_eq!(model.history().last(), Some(&38));
            assert_eq!(draft.net.st.rope_pos.len(), 1);
            assert!(draft_kv(&draft)? == final_edit_kv);
            draft.clear();
            // A mixed prefill must preserve rows across chunks, including a
            // single intermediate row without logits and a one-token tail.
            let prior = model.mtp_residual.clone();
            model.capture_prefix_rows(model.history().len() + 4, 127);
            model.input_chunk(&[23, 24], false)?;
            model.input_chunk(&[25], false)?;
            let before_last = model.mtp_residual.clone();
            model.input_chunk(&[26], true)?;
            let pairs = model.draft_prefix.take().unwrap().pairs(model.history());
            assert_eq!(pairs.len(), 4);
            assert_eq!(pairs[0], (23, prior));
            assert_eq!(pairs[3], (26, before_last));
            assert!(model.verify_rows.is_none());
        }
        Ok(())
    }

    #[test]
    fn greedy_ties_and_nonfinite_values() {
        assert_eq!(argmax(&[f32::NAN, 2., 2., 1.]).unwrap(), 1);
        assert!(argmax(&[f32::INFINITY, f32::NAN]).is_err());
        assert!(eos(248044) && eos(248046) && !eos(248045));
    }

    #[test]
    fn draft_rebuilds_only_confirmed_rows_even_after_early_eos() {
        for start in [0, 127, 128, DRAFT_CTX - MAX_ARC_DRAFT - 1] {
            for depth in 1..=MAX_ARC_DRAFT {
                for proposed in 0..=depth {
                    let attempted = if proposed == depth {
                        depth
                    } else {
                        proposed + 1
                    };
                    let keep = keep_first_pair(start + attempted, attempted);
                    assert_eq!(keep, start + 1);
                    for accepted in 0..=proposed {
                        // The last accepted input is fed with the preceding
                        // row's target hidden state, never with its own.
                        let mut slots = vec![None; keep];
                        slots.extend((0..accepted).map(Some));
                        assert_eq!(slots.len(), start + accepted + 1);
                        assert_eq!(slots.last().copied().flatten(), accepted.checked_sub(1));
                        assert!(slots.len() <= DRAFT_CTX);
                    }
                }
            }
        }
    }

    #[test]
    fn respects_reserve_and_adapts_after_misses() {
        let mut c = Controller {
            limit: 5,
            depth: 1,
            ..Default::default()
        };
        assert_eq!(c.choose(1, 99), 0);
        assert_eq!(c.choose(99, 1), 0);
        c.observe(1, 1, 0.02, 0.06);
        assert_eq!(c.choose(4, 8), 2);
        assert_eq!(c.choose(2, 8), 1);
        c.observe(2, 0, 0.05, 0.15);
        assert_eq!(c.choose(10, 10), 0);
        c.serial(0.04);
        c.serial(0.04);
        assert_eq!(c.choose(10, 10), 1);
        assert_eq!((c.proposed, c.accepted), (3, 1));
    }

    #[test]
    fn graph_depth_reserves_current_token_and_last_output_slot() {
        for requested in 0..=MAX_ARC_DRAFT {
            for rows in 1..=9 {
                let n = graph_capacity(requested, rows, 99, 0, 4096);
                assert_eq!(n, requested.min(rows - 1));
            }
            for remaining in 0..=9 {
                assert_eq!(
                    graph_capacity(requested, 8, remaining, 0, 4096),
                    requested.min(remaining.saturating_sub(1))
                );
            }
        }
        assert_eq!(graph_capacity(7, 32, 99, 2040, 262144), 7);
        assert_eq!(graph_capacity(7, 8, 99, 2041, 262144), 6);
        assert_eq!(graph_capacity(7, 8, 99, 2044, 262144), 3);
        assert_eq!(graph_capacity(7, 8, 99, 2047, 262144), 0);
        assert_eq!(graph_capacity(7, 8, 99, 2048, 262144), 0);
        assert_eq!(graph_capacity(7, 8, 99, 262143, 262144), 0);
        assert_eq!(graph_capacity(7, 8, 99, 124, 128), 3);
        assert_eq!(graph_capacity(7, 8, 3, 12, 128), 2);
    }

    #[test]
    fn long_lookup_requires_all_sixteen_positions() {
        for rows in 1..=16 {
            for requested in 0..=7 {
                let regular = graph_capacity(requested, rows, 16, 2032, 2048);
                let wide = lookup_capacity(requested, rows, 16, 2032, 2048);
                assert_eq!(
                    wide,
                    if rows == 16 && requested == 7 {
                        15
                    } else {
                        regular
                    }
                );
                assert_eq!(wide.min(MAX_ARC_DRAFT), regular);
            }
        }
        for available in 0usize..16 {
            let expected = available.saturating_sub(1).min(MAX_ARC_DRAFT);
            assert_eq!(lookup_capacity(7, 16, available, 0, 2048), expected);
            assert_eq!(
                lookup_capacity(7, 16, 64, 2048 - available, 262144),
                expected
            );
            assert_eq!(lookup_capacity(7, 16, 64, 100, 100 + available), expected);
        }
        assert_eq!(lookup_capacity(7, 16, 16, 100, 116), 15);
        assert_eq!(lookup_capacity(7, 16, 16, usize::MAX, usize::MAX), 0);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn lookup_accepts_seven_candidates_but_obeys_the_sweep_and_window() {
        let history = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3];
        let expected = [5, 6, 7, 8, 9, 10, 11];
        for requested in 0..=7 {
            let cap = graph_capacity(requested, 8, 16, history.len(), 2048);
            assert_eq!(
                lookup::continuation(&history, 4, cap),
                &expected[..requested]
            );
        }
        let cap = graph_capacity(7, 8, 16, 2045, 2048);
        assert_eq!(lookup::continuation(&history, 4, cap), &[5, 6]);
    }

    #[test]
    fn lookup_metrics_include_depth_seven_and_keep_legacy_bins() {
        let mut spec = Speculator {
            #[cfg(feature = "vulkan")]
            prompt: vec![],
            primed: 0,
            draft: None,
            checkpoint: Checkpoint::default(),
            ctrl: Controller {
                limit: 3,
                ..Default::default()
            },
        };
        assert_eq!(spec.metrics()["lookup_depth"].as_array().unwrap().len(), 4);
        spec.ctrl.limit = 7;
        spec.ctrl.lookup_depth[7] += 1;
        spec.ctrl.lookup_accepted_depth[6] += 1;
        assert_eq!(spec.metrics()["lookup_depth"][7], 1);
        assert_eq!(spec.metrics()["lookup_accepted_depth"][6], 1);
        assert_eq!(spec.metrics()["lookup_depth"].as_array().unwrap().len(), 8);
        spec.ctrl.lookup_depth[15] = 2;
        spec.ctrl.lookup_accepted_depth[11] = 1;
        spec.ctrl.lookup_accepted_depth[15] = 1;
        let report = spec.metrics();
        assert_eq!(report["lookup_depth"][15], 2);
        assert_eq!(report["lookup_accepted_depth"][11], 1);
        assert_eq!(report["lookup_accepted_depth"][15], 1);
        assert_eq!(report["max_depth"], 7);
    }

    #[test]
    fn experimental_pause_is_short_and_distinct_from_default() {
        let mut default = Controller {
            limit: 3,
            depth: 1,
            ..Default::default()
        };
        let mut arc = Controller {
            limit: 3,
            depth: 1,
            ..Default::default()
        };
        for _ in 0..8 {
            default.observe(1, 0, 0.002, 0.04);
            arc.observe(1, 0, 0.002, 0.04);
            arc.shorten_pause(0);
            assert!(arc.pause <= 2);
        }
        assert_eq!(default.pause, 16);
        assert_eq!(arc.pause, 2);
        arc.shorten_pause(1);
        assert!(arc.pause <= 1);
    }

    #[test]
    fn confidence_cut_preserves_previous_draft_history() {
        // A two-token chain may have run two steps (stop after token 2)
        // or three (omit the weak third candidate). Both keep row 127.
        assert_eq!(keep_first_pair(127 + 2, 2), 128);
        assert_eq!(keep_first_pair(127 + 3, 3), 128);
    }

    #[test]
    fn excessive_cost_throttles_even_fully_accepted_drafts() {
        let mut c = Controller {
            limit: 3,
            depth: 1,
            ..Default::default()
        };
        c.serial(0.02);
        c.observe(1, 1, 0.04, 0.02);
        c.observe(2, 2, 0.06, 0.04);
        assert_eq!(c.choose(5, 5), 0);
        assert_eq!(c.pause, 8);
    }
}

#[test]
fn greedy_matches_total_cmp_on_all_lanes() {
    let mut x = 12345678u32;
    let mut row = vec![f32::INFINITY, f32::NAN, f32::NEG_INFINITY, -0., 0., 0.];
    assert_eq!(argmax(&row).unwrap(), 4);
    for _ in 0..512 {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        row.push(f32::from_bits(x));
        let expected = row
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
            .unwrap()
            .0;
        assert_eq!(argmax(&row).unwrap(), expected as u32);
    }
}

#[test]
fn warm_pairs_are_aligned_to_the_end_of_input() {
    let ids = [77, 88, 11, 12, 13, 14];
    for width in 1..=6 {
        let mut tail = PromptTail::new(ids.len(), 2, 2).unwrap();
        for (chunk, rows) in ids.chunks(width).enumerate() {
            for (j, &token) in rows.iter().enumerate() {
                let pos = chunk * width + j;
                tail.push(pos, &[token as f32]);
                tail.push(pos, &[-1.]); // overlapping chunks must not duplicate a pair
            }
        }
        assert_eq!(tail.pairs(&ids), vec![(13, vec![12.]), (14, vec![13.])]);
    }
    assert!(PromptTail::new(ids.len(), 0, 0).is_none());
    assert!(PromptTail::new(1, 0, 1).is_none());
    assert!(PromptTail::new(ids.len(), ids.len() - 1, 7).is_none());
    let mut gap = PromptTail::new(ids.len(), 2, 20).unwrap();
    gap.push(2, &[11.]);
    gap.push(4, &[13.]);
    assert!(gap.pairs(&ids).is_empty());
}

#[test]
fn warm_prefix_is_bounded_and_excludes_the_first_decode_pair() {
    let ids: Vec<u32> = (0..2047).collect();
    let mut tail = PromptTail::new(ids.len(), 0, usize::MAX).unwrap();
    for (pos, &token) in ids.iter().enumerate() {
        tail.push(pos, &[token as f32]);
    }
    let pairs = tail.pairs(&ids);
    assert_eq!(pairs.len(), 127);
    assert_eq!(pairs.first(), Some(&(1920, vec![1919.])));
    assert_eq!(pairs.last(), Some(&(2046, vec![2045.])));
}
