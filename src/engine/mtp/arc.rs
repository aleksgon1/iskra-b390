//! A separate, pre-recorded NextN graph. Only the read-only output matrix
//! is shared with the target. All states, scratch and selected rows are private.
use super::auto::{self, Action};
use super::{
    DRAFT_CTX, Draft, Hc, LEGACY_ARC_DRAFT, MAX_ARC_DRAFT, Mat, Mixer, Offload, Qwen4Exec, eos,
};
use crate::device::prepare;
use crate::gpu::{
    Format, Gpu, Matrix,
    sequence::{Op, Resource, Sequence, Slot},
};
use anyhow::{Context, Result, ensure};
use ocak_gguf::GgmlType;
use std::collections::VecDeque;
use std::time::Instant;
mod copy;
mod extend_vocab;
mod local_vocab;
mod screen;
mod workgroup;
use extend_vocab::ExtendedVocab;
use local_vocab::LocalVocab;

const MIB: u64 = 1 << 20;
const HIDDEN: usize = 2048;
const STREAMS: usize = 4;
const WIDTH: usize = STREAMS * HIDDEN;
const F32_PREPARE: &str = "draft_gqa_prepare_f32";
const EXPERTS: usize = 256;
const SELECTED: usize = 8;
// Each Q5_K expert contains 2048 * 512 weights in 176-byte blocks of 256.
const EXPERT_BYTES: usize = HIDDEN * 512 / 256 * 176;
const SLOT_BYTES: u64 = (3 * EXPERT_BYTES) as u64;
const STREAM_BYTES: u64 = SELECTED as u64 * SLOT_BYTES;
const RESIDENT_BYTES: u64 = EXPERTS as u64 * SLOT_BYTES;
const MIN_STREAM_MIB: u64 = 76;
// 32768 rows of 544 bytes, plus the scores and rerank scratch buffers.
const SCREEN_MIB: u64 = 18;
fn cache_budget(budget: u64, screened: bool) -> u64 {
    if screened {
        budget.saturating_sub(SCREEN_MIB)
    } else {
        budget
    }
}
#[test]
fn screened_stream_preserves_reserved_memory() {
    assert_eq!(cache_budget(16, true), 0);
    assert!(stream_capacity(cache_budget(93, true), None).is_err());
    assert_eq!(stream_capacity(cache_budget(94, true), None).unwrap(), 8);
    assert_eq!(cache_budget(76, false), 76);
    for budget in 94..=620 {
        let n = stream_capacity(cache_budget(budget, true), None).unwrap();
        assert!((n as u64 * SLOT_BYTES).div_ceil(MIB) + 48 + SCREEN_MIB <= budget);
    }
}
const CACHE_SIZES: [usize; 7] = [8, 16, 32, 64, 96, 128, 192];

fn stream_capacity(budget: u64, requested: Option<usize>) -> Result<usize> {
    ensure!(
        budget >= MIN_STREAM_MIB,
        "доступно {budget} МиБ, нужно {MIN_STREAM_MIB} МиБ"
    );
    let limit = requested.unwrap_or(128);
    ensure!(
        CACHE_SIZES.contains(&limit),
        "ISKRA_DRAFT_SLOTS: ожидается одно из {CACHE_SIZES:?}"
    );
    // Eight slots use the original small graph (~48 + 16.5 MiB). For larger
    // caches allow 60 MiB for the graph and keep extra headroom in auto mode.
    let overhead = 60 + if requested.is_none() { 128 } else { 0 };
    Ok(CACHE_SIZES
        .into_iter()
        .rev()
        .find(|&n| n <= limit && overhead + (n as u64 * SLOT_BYTES).div_ceil(MIB) <= budget)
        .unwrap_or(SELECTED))
}

#[derive(Clone, Copy)]
struct StreamSlots {
    routes: Slot,
    weights: StreamWeights,
}

#[derive(Clone, Copy)]
enum StreamWeights {
    Serial([Slot; 3]),
    Parallel { arena: Slot, threads: usize },
}

struct Stream {
    slots: StreamSlots,
    suffix: usize,
    cache: ExpertCache,
    stats: StreamStats,
}

#[derive(Default)]
struct StreamStats {
    hits: u64,
    misses: u64,
    copy_s: f64,
}

struct ExpertCache {
    capacity: usize,
    bypass: bool,
    // (global ID, physical slot), oldest first. All three matrices use
    // the same slot map. Valid slots are dense until the first eviction.
    lru: VecDeque<(usize, usize)>,
}

struct Routes {
    ids: [usize; SELECTED],
    local: [usize; SELECTED],
    upload: [bool; SELECTED],
    capacity: usize,
}

// The mapped state holds raw ID bits alternating with FP32 coefficients.
// Validate the entire row before changing anything. Rank order and all
// coefficient bits stay intact, including signed zero.
fn route_ids(routes: &[f32]) -> Result<[usize; SELECTED]> {
    ensure!(routes.len() == 2 * SELECTED, "MTP: invalid route buffer");
    let mut ids = [0; SELECTED];
    for (slot, pair) in routes.chunks_exact(2).enumerate() {
        let id = pair[0].to_bits() as usize;
        ensure!(
            id < EXPERTS && !ids[..slot].contains(&id),
            "MTP: invalid routed expert {id}"
        );
        ensure!(
            pair[1].is_finite() && pair[1] >= 0.,
            "MTP: invalid route weight"
        );
        ids[slot] = id;
    }
    Ok(ids)
}

impl ExpertCache {
    fn new(capacity: usize) -> Self {
        assert!(CACHE_SIZES.contains(&capacity));
        Self {
            capacity,
            bypass: false,
            lru: VecDeque::with_capacity(capacity),
        }
    }

    fn local_routes(&mut self, routes: &mut [f32]) -> Result<Routes> {
        let ids = route_ids(routes)?;
        let mut local = std::array::from_fn(|i| i);
        let mut upload = [true; SELECTED];
        // Pin all retained IDs before evicting any slot. Even at capacity
        // eight each miss has one corresponding unused victim from the
        // previous step. A cold slot is consumed before evicting a victim.
        if self.bypass {
            self.lru.clear();
        } else {
            let mut next_free = self.lru.len();
            // Pin every hit first, even if a miss precedes it in router order.
            // Removing hits from the victim list keeps later ranks protected.
            for (i, &id) in ids.iter().enumerate() {
                if let Some(pos) = self.lru.iter().position(|&(key, _)| key == id) {
                    local[i] = self.lru.remove(pos).unwrap().1;
                    upload[i] = false;
                }
            }
            for i in 0..SELECTED {
                if upload[i] {
                    local[i] = if next_free < self.capacity {
                        next_free += 1;
                        next_free - 1
                    } else {
                        // At most SELECTED distinct slots are needed in total.
                        self.lru.pop_front().expect("unselected MTP slot").1
                    };
                }
            }
            self.lru.extend(ids.into_iter().zip(local));
        }
        for (pair, slot) in routes.chunks_exact_mut(2).zip(local) {
            pair[0] = f32::from_bits(slot as u32);
        }
        Ok(Routes {
            ids,
            local,
            upload,
            capacity: self.capacity,
        })
    }
}

fn state_bytes(dst: &mut [f32]) -> &mut [u8] {
    // SAFETY: f32 has no padding and admits every bit pattern. The byte
    // view covers exactly the borrowed slice and is exclusively used here.
    unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), size_of_val(dst)) }
}

// The source is a borrowed GGUF mapping. Only selected, nonresident ranges
// are read, and the destination is a coherent State buffer owned by Sequence.
fn fill_experts<const BYTES: usize>(src: &[u8], dst: &mut [f32], routes: &Routes) -> Result<()> {
    let dst_bytes = size_of_val(dst);
    ensure!(
        BYTES > 0
            && BYTES.is_multiple_of(4)
            && BYTES.checked_mul(EXPERTS) == Some(src.len())
            && BYTES.checked_mul(routes.capacity) == Some(dst_bytes)
            && routes.ids.iter().all(|&id| id < EXPERTS)
            && routes.local.iter().all(|&slot| slot < routes.capacity),
        "MTP: invalid streamed expert range"
    );
    let dst = state_bytes(dst);
    for i in 0..SELECTED {
        if routes.upload[i] {
            let start = routes.ids[i] * BYTES;
            let out = routes.local[i] * BYTES;
            dst[out..out + BYTES].copy_from_slice(&src[start..start + BYTES]);
        }
    }
    Ok(())
}

fn warm_rows(graph_rows: usize) -> usize {
    if graph_rows <= LEGACY_ARC_DRAFT + 1 {
        LEGACY_ARC_DRAFT
    } else {
        // Prompt lookup can contribute both the first token and all seven
        // extra IDs without executing a single draft step.
        graph_rows.min(MAX_ARC_DRAFT + 1)
    }
}

#[derive(Default)]
struct Adaptation {
    enabled: bool,
    cuts: usize,
    skipped: usize,
    proposed: [usize; MAX_ARC_DRAFT + 1],
    accepted: [usize; MAX_ARC_DRAFT + 1],
}

// Margins are measured in draft logits, not calibrated probabilities.
// Later links need stronger evidence because preceding links may be wrong.
// This decision only changes the batch submitted to target verification.
fn decide(index: usize, margin: f32, budget: usize) -> Action {
    debug_assert!(index < budget && budget <= MAX_ARC_DRAFT);
    // Preserve the 1..3 acceptance gates and only extend a confident
    // third step on graphs that actually have room for another row.
    let omit = [0.25, 0.45, 0.70, 0.90, 1.10, 1.30, 1.50][index];
    let extend = [1.10, 1.50, 1.90, 2.10, 2.30, 2.50, f32::INFINITY][index];
    if !margin.is_finite() || margin < omit {
        Action::Omit
    } else if index + 1 == budget || margin < extend {
        Action::Verify
    } else {
        Action::Extend
    }
}

#[derive(Clone, Copy)]
struct Inputs {
    pos: Slot,
    res: Slot,
    embedding: Slot,
}

struct Pair {
    pos: usize,
    token: u32,
    hidden: Box<[f32]>,
}

// Until gqa_prepare, all persistent writes are to the new K/V row. Only
// the query projection can be dropped. Reuse the existing preparation
// kernel with a separate initialized zero query and omit attention/FFN.
fn warm_ops(full: &[Op], input: Inputs, warm: Inputs, zero_query: Slot) -> Result<Vec<Op>> {
    let end = full
        .iter()
        .position(|op| matches!(op.kernel, "gqa_prepare" | F32_PREPARE))
        .context("no GQA preparation")?;
    let q = full[end].inputs[0];
    let mut ops = Vec::new();
    for mut op in full[..=end].iter().cloned() {
        if matches!(op.kernel, "main" | "speed_q5") && op.inputs[2] == q {
            continue;
        }
        for s in &mut op.inputs {
            if *s == input.pos {
                *s = warm.pos;
            } else if *s == input.res {
                *s = warm.res;
            } else if *s == input.embedding {
                *s = warm.embedding;
            } else if *s == q {
                *s = zero_query;
            }
        }
        ops.push(op);
    }
    Ok(ops)
}

struct Builder<'a> {
    fast_q5: bool,
    net: &'a Qwen4Exec,
    resources: Vec<Resource<'a>>,
    ops: Vec<Op>,
}

impl<'a> Builder<'a> {
    fn inputs(&mut self) -> Inputs {
        Inputs {
            pos: self.add(Resource::State(1)),
            res: self.add(Resource::State(WIDTH)),
            embedding: self.add(Resource::State(HIDDEN)),
        }
    }
    fn add(&mut self, resource: Resource<'a>) -> Slot {
        let slot = Slot(self.resources.len());
        self.resources.push(resource);
        slot
    }
    fn scratch(&mut self, n: usize) -> Slot {
        self.add(Resource::Scratch(n))
    }
    fn op(&mut self, kernel: &'static str, x: u32, y: u32, slots: &[Slot], push: &[u32]) {
        self.ops.push(Op {
            kernel,
            groups: [x, y, 1],
            inputs: slots.to_vec(),
            push: push.to_vec(),
        });
    }
    fn q5(&mut self, m: &Mat) -> Result<Slot> {
        ensure!(
            m.info.ty == GgmlType::Q5K
                && m.info.n_rows() == m.rows()
                && m.info.n_bytes == (m.rows() * m.info.row_bytes()) as u64,
            "MTP: ожидался Q5_K для {}",
            m.info.name
        );
        Ok(self.add(Resource::Bytes(self.net.data(m))))
    }
    fn mv(&mut self, m: &Mat, input: Slot, out: Slot) -> Result<()> {
        let weights = self.q5(m)?;
        self.op(
            if self.fast_q5 { "speed_q5" } else { "main" },
            (m.rows() as u32).div_ceil(8),
            1,
            &[weights, input, out],
            &[0, m.rows() as u32, m.k() as u32, Format::Q5K as u32],
        );
        Ok(())
    }
    fn hc(&mut self, h: &'a Hc, res: Slot, mixed: Slot, inject: Slot) -> Result<()> {
        let weight = self.add(Resource::Floats(&h.norm));
        let norm = self.scratch(WIDTH);
        let lo = self.scratch(260);
        let gate = self.scratch(WIDTH);
        let down = h
            .down_inject
            .as_ref()
            .or(h.down.as_ref())
            .context("MTP HC down")?;
        self.op("block_norm", 4, 1, &[res, weight, norm], &[]);
        self.mv(down, norm, lo)?;
        self.op(
            "block_activate",
            2,
            1,
            &[lo, inject],
            &[u32::from(h.down_inject.is_some())],
        );
        self.mv(&h.up, lo, gate)?;
        self.op("block_mix", 16, 1, &[norm, gate, mixed], &[]);
        Ok(())
    }
    fn attention(
        &mut self,
        input: Slot,
        out: Slot,
        pos: Slot,
        norm: Slot,
        angles: Slot,
        f32_kv: bool,
    ) -> Result<()> {
        let Mixer::Full { q, k, v, o, .. } = &self.net.layers[0].mixer else {
            anyhow::bail!("MTP: expected GQA");
        };
        let query = self.scratch(8192);
        let key = self.scratch(512);
        let value = self.scratch(512);
        let keys = self.scratch(DRAFT_CTX * 512);
        let values = self.scratch(DRAFT_CTX * 512);
        let part = self.scratch(16 * 64 * 260);
        let att = self.scratch(4096);
        // The private context fits the dense QSA budget. The shared GQA
        // kernel also writes an index row, unused by this draft.
        let zero = self.add(Resource::Floats(&[0.; 128]));
        let unused_index = self.scratch(DRAFT_CTX * 128);
        self.mv(q, input, query)?;
        self.mv(k, input, key)?;
        self.mv(v, input, value)?;
        self.op(
            if f32_kv { F32_PREPARE } else { "gqa_prepare" },
            18,
            1,
            &[query, key, value, norm, angles, keys, values, pos],
            &[self.net.eps.to_bits()],
        );
        self.op(
            "gqa_tiles",
            2,
            64,
            &[query, keys, values, part, pos, zero, unused_index],
            &[],
        );
        self.op("gqa_merge", 16, 1, &[part, query, att, pos], &[]);
        self.mv(o, att, out)
    }
    fn ffn(
        &mut self,
        experts: Option<&'a [Matrix; 3]>,
        capacity: usize,
        input: Slot,
        out: Slot,
    ) -> Result<Option<StreamSlots>> {
        let net = self.net;
        let f = &net.layers[0].ffn;
        ensure!(f.router.info.ty == GgmlType::F32 && f.gate_sh_inp.len() == HIDDEN);
        let router = self.add(Resource::Bytes(net.data(&f.router)));
        let shared_gate = self.add(Resource::Floats(&f.gate_sh_inp));
        let logits = self.scratch(257);
        let (routes, weights, stream) = if let Some(experts) = experts {
            (
                self.scratch(2 * SELECTED),
                std::array::from_fn(|i| self.add(Resource::Matrix(&experts[i]))),
                None,
            )
        } else {
            let routes = self.add(Resource::State(2 * SELECTED));
            let words = capacity * EXPERT_BYTES / 4;
            let threads =
                copy::threads(crate::tuning::setting("ISKRA_DRAFT_COPY_THREADS").as_deref())?;
            if threads > 1 {
                // The host borrows one contiguous arena. Each kernel sees
                // exactly its original Q5_K tensor via a descriptor view.
                let arena = self.add(Resource::State(3 * words));
                let views =
                    std::array::from_fn(|i| self.add(Resource::View(arena, i * words, words)));
                (
                    routes,
                    views,
                    Some(StreamWeights::Parallel { arena, threads }),
                )
            } else {
                let slots = std::array::from_fn(|_| self.add(Resource::State(words)));
                (routes, slots, Some(StreamWeights::Serial(slots)))
            }
        };
        let [gate, up, down] = weights;
        let mid = self.scratch(8 * 512);
        let g = self.scratch(512);
        let u = self.scratch(512);
        let shared = self.scratch(HIDDEN);
        self.op(
            "block_router",
            33,
            1,
            &[input, router, shared_gate, logits],
            &[],
        );
        self.op("block_top8", 1, 1, &[logits, routes], &[]);
        self.op("draft_gate", 64, 8, &[gate, up, input, routes, mid], &[]);
        self.op("draft_down", 256, 1, &[down, routes, mid, out], &[]);
        self.mv(&f.gate_sh, input, g)?;
        self.mv(&f.up_sh, input, u)?;
        self.op("block_swiglu", 4, 1, &[g, u], &[]);
        self.mv(&f.down_sh, g, shared)?;
        self.op("block_sum", 4, 1, &[out, shared, logits], &[]);
        Ok(stream.map(|weights| StreamSlots { routes, weights }))
    }
}

pub(super) struct ArcDraft {
    screen: Option<screen::Screen>,
    workgroups: Option<workgroup::Workgroups>,
    control_offset: Option<usize>,
    use_control: bool,
    fast_q5: bool,
    fast_q6: bool,
    seq: Sequence,
    f32_kv: bool,
    local_vocab: Option<LocalVocab>,
    extended_vocab: Option<ExtendedVocab>,
    stream: Option<Stream>,
    adapt: Adaptation,
    current: Inputs,
    warm: Vec<Inputs>,
    pending: VecDeque<Pair>,
    warm_pairs: usize,
    warm_submits: usize,
    dispatches: usize,
    reused: bool,
    result: Slot,
    #[cfg(all(test, feature = "calibration"))]
    trace_scores: Slot,
    bytes: u64,
    setup_s: f64,
    prepared_experts: bool,
}

impl ArcDraft {
    fn new(draft: &Draft, off: &Offload) -> Result<Self> {
        let start = Instant::now();
        let net = &draft.net;
        ensure!(
            net.n_embd == HIDDEN
                && net.hc == STREAMS
                && net.n_rot == 64
                && net.idx_top_k >= DRAFT_CTX
                && net.n_ff_sh == 512
                && net.layers.len() == 1
                && net.n_used == SELECTED
                && net.n_expert == EXPERTS
                && net.eps == 1e-6
                && net.output.info.ty == GgmlType::Q6K
                && net.output.k() == HIDDEN
                && net.output.rows() <= 262144,
            "MTP: неподдерживаемая конфигурация"
        );
        let output = off
            .resident("output.weight")
            .context("output.weight не загружена на GPU")?;
        let mode = std::env::var("ISKRA_STREAM_DRAFT").unwrap_or_else(|_| "auto".into());
        ensure!(
            matches!(mode.as_str(), "0" | "1" | "auto"),
            "ISKRA_STREAM_DRAFT: ожидается 0, 1 или auto"
        );
        let rank_mode = std::env::var("ISKRA_DRAFT_SCREEN").ok();
        let mut prepared = None;
        let (streaming, budget) = if mode == "1" {
            // Avoid a global GGUF working-set trim in forced streaming mode.
            off.discard_prepared_draft();
            (true, off.draft_budget_mib())
        } else {
            let required =
                prepare::required_mib(&net.g) + if rank_mode.is_some() { SCREEN_MIB } else { 0 };
            // Check reclaimable file pages before losing already uploaded
            // experts. The ordinary live budget is still checked after trim.
            #[cfg(windows)]
            if off.prepared_pending()
                && off.draft_budget_mib().saturating_add(RESIDENT_BYTES / MIB) < required
            {
                off.refresh_draft_budget(&net.g, required);
            }
            let budget = if let Some((experts, budget)) = off.take_prepared_draft(required) {
                prepared = Some(experts);
                budget
            } else {
                #[cfg(windows)]
                let budget = off.refresh_draft_budget(&net.g, required);
                #[cfg(not(windows))]
                let budget = off.draft_budget_mib();
                budget
            };
            ensure!(
                mode != "0" || budget >= required,
                "доступно {budget} МиБ, нужно {required} МиБ"
            );
            (budget < required, budget)
        };
        let capacity = if streaming {
            let requested = std::env::var("ISKRA_DRAFT_SLOTS")
                .ok()
                .map(|s| s.parse::<usize>())
                .transpose()
                .context("ISKRA_DRAFT_SLOTS: ожидается число слотов")?;
            let capacity = stream_capacity(cache_budget(budget, rank_mode.is_some()), requested)?;
            if requested.is_some_and(|n| n > capacity) {
                eprintln!("MTP Arc · при бюджете {budget} МиБ доступно {capacity} слотов");
            }
            capacity
        } else {
            0
        };

        let layer = &net.layers[0];
        let Mixer::Full { q_norm, k_norm, .. } = &layer.mixer else {
            anyhow::bail!("MTP: expected GQA");
        };
        let norm = [q_norm.as_slice(), k_norm.as_slice()].concat();
        let step = (net.rope_base as f64).powf(-2. / 64.);
        let mut table = Vec::with_capacity(DRAFT_CTX * 64);
        for pos in 0..DRAFT_CTX {
            let mut freq = 1.0f64;
            for _ in 0..32 {
                let (s, c) = ((pos as f64 * freq) as f32).sin_cos();
                table.extend_from_slice(&[s, c]);
                freq *= step;
            }
        }
        let ids: Vec<f32> = if draft.subset.is_empty() {
            (0..net.output.rows() as u32).map(f32::from_bits).collect()
        } else {
            draft.subset.iter().copied().map(f32::from_bits).collect()
        };
        ensure!(!ids.is_empty() && ids.len().is_multiple_of(8));
        // Each 176 MiB tensor is its own Vulkan allocation and descriptor.
        // Gpu::upload checks each one against maxStorageBufferRange. Sequence
        // retains the matrix buffers by Arc, so no second GGUF copy is made.
        let f = &layer.ffn;
        let upload = |m: &Mat| prepare::upload(&off.device, &net.g, &m.info);
        let prepared_experts = prepared.is_some();
        let experts = if streaming {
            for (m, cols, rows) in [
                (&f.gate_exps, HIDDEN, 512),
                (&f.up_exps, HIDDEN, 512),
                (&f.down_exps, 512, HIDDEN),
            ] {
                let t = &m.info;
                ensure!(
                    t.ty == GgmlType::Q5K
                        && t.ne == [cols as u64, rows as u64, EXPERTS as u64, 1]
                        && t.row_bytes() * rows == EXPERT_BYTES
                        && t.n_bytes == (EXPERT_BYTES * EXPERTS) as u64,
                    "MTP: invalid streamed tensor {}",
                    t.name
                );
            }
            None
        } else if prepared_experts {
            prepared
        } else {
            Some([
                upload(&f.gate_exps)?,
                upload(&f.up_exps)?,
                upload(&f.down_exps)?,
            ])
        };
        let fast = crate::tuning::setting("ISKRA_DRAFT_FAST");
        let fast_q5 = matches!(fast.as_deref(), Some("q5" | "1"));
        let fast_q6 = matches!(fast.as_deref(), Some("q6" | "1"));
        let wg256 = crate::tuning::setting("ISKRA_DRAFT_WG").as_deref() == Some("256");
        ensure!(
            !wg256 || off.device.supports_group(256),
            "ISKRA_DRAFT_WG=256 requires support for 256-thread groups"
        );
        // Reuse the benchmark's existing per-answer fast_trial selector.
        // The screen stays enabled on both sides of a workgroup comparison.
        let compare = std::env::var("ISKRA_COMPARE_DRAFT").as_deref() == Ok("fast");
        let compare_wg = compare && wg256 && !fast_q5 && !fast_q6;
        let compare_fast = compare && !compare_wg;
        ensure!(
            !compare_wg || rank_mode.as_deref() != Some("paired"),
            "use ISKRA_DRAFT_SCREEN=trial for the workgroup comparison"
        );
        let mut p = Builder {
            fast_q5,
            net,
            resources: Vec::new(),
            ops: Vec::new(),
        };
        let current = p.inputs();
        let Inputs {
            pos,
            res,
            embedding,
        } = current;
        let adaptive =
            auto::enabled() || std::env::var_os("ISKRA_MTP_ADAPT").is_none_or(|x| x != "0");
        let graph_rows = off.graph.as_ref().context("MTP: нет графа")?.max_n;
        // A single cached graph can serve multiple sweep depths. Record
        // margin extraction for the largest supported width but honor the
        // legacy adapt=0 behavior at requested depths of three or less.
        let collect_margin = adaptive || graph_rows > LEGACY_ARC_DRAFT + 1;
        let result = p.add(Resource::State(if collect_margin { 2 } else { 1 }));
        let en = p.add(Resource::Floats(&draft.enorm));
        let hn = p.add(Resource::Floats(&draft.hnorm));
        let e = p.scratch(HIDDEN);
        let h = p.scratch(WIDTH);
        let eh = p.q5(&draft.eh)?;
        let norm = p.add(Resource::Floats(&norm));
        let angles = p.add(Resource::Floats(&table));
        let mixed = p.scratch(HIDDEN);
        let block = p.scratch(HIDDEN);
        let inject = p.scratch(STREAMS);
        let output = p.add(Resource::Matrix(output));
        let local_size = std::env::var("ISKRA_DRAFT_LOCAL")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| {
                matches!(n, 4096 | 8192 | 16384 | 32768 | 65536) && n <= net.output.rows()
            });
        // The separate logits-ranked experiment has priority. A full
        // vocabulary is already exhaustive and needs no expansion.
        let extend = local_size.is_none()
            && !draft.subset.is_empty()
            && draft.subset.len() + extend_vocab::EXTRA <= net.output.rows()
            && crate::tuning::setting("ISKRA_DRAFT_EXTEND").is_some_and(|v| v == "1");
        let count = local_size.unwrap_or(ids.len()) + usize::from(extend) * extend_vocab::EXTRA;
        let vocab = p.add(if local_size.is_some() || extend {
            Resource::State(count)
        } else {
            Resource::Floats(&ids)
        });
        let local_vocab = local_size.map(|n| LocalVocab::new(vocab, n, net.output.rows()));
        let mut extended_vocab = extend
            .then(|| ExtendedVocab::new(vocab, &draft.subset, net.output.rows()))
            .transpose()?;
        if let Some(v) = &mut extended_vocab {
            v.hints = crate::tuning::setting("ISKRA_DRAFT_HINTS").as_deref() == Some("1");
        }
        #[cfg(all(test, feature = "calibration"))]
        let scores = p.add(Resource::State(count));
        #[cfg(not(all(test, feature = "calibration")))]
        let scores = p.scratch(count);
        p.op("block_norm", 1, 1, &[embedding, en, e], &[]);
        p.op("block_norm", 4, 1, &[res, hn, h], &[]);
        p.op("draft_eh", 256, 1, &[eh, e, h, res], &[]);
        p.hc(&layer.hc_attn, res, mixed, inject)?;
        // Both modes use the same two private 2048 x 512 f32 buffers.
        // Only the draft may bypass the target's Q8 rounding convention.
        let f32_kv = crate::tuning::setting("ISKRA_DRAFT_F32_KV").as_deref() == Some("1");
        p.attention(mixed, block, pos, norm, angles, f32_kv)?;
        p.op("block_combine", 4, 4, &[res, block, inject], &[]);
        p.hc(&layer.hc_ffn, res, mixed, inject)?;
        let stream_slots = p.ffn(experts.as_ref(), capacity, mixed, block)?;
        p.op("block_combine", 4, 4, &[res, block, inject], &[]);
        p.hc(&net.head, res, mixed, inject)?;
        p.op(
            if fast_q6 {
                "draft_logits_fast"
            } else {
                "draft_logits"
            },
            count as u32 / 8,
            1,
            &[output, mixed, vocab, scores],
            &[],
        );
        p.op(
            if collect_margin {
                "draft_pick_margin"
            } else {
                "draft_pick"
            },
            1,
            1,
            &[scores, vocab, result],
            &[count as u32],
        );
        let packed;
        let screen = if let Some(mode) = rank_mode {
            ensure!(
                (!streaming || mode == "trial")
                    && !compare_fast
                    && !fast_q6
                    && !fast_q5
                    && collect_margin
                    && !cfg!(all(test, feature = "calibration"))
                    && count == 33024
                    && extended_vocab.as_ref().is_some_and(|v| !v.hints),
                "draft ranking requires fixed 32768 + 256 vocabulary and resident experts for comparison modes"
            );
            let begin = Instant::now();
            let staged = off
                .prepared_rank
                .lock()
                .unwrap()
                .take()
                .filter(|r| r.ids == draft.subset);
            packed = match staged {
                Some(rank) => {
                    eprintln!("MTP Arc · использован подготовленный словарь");
                    rank.weights
                }
                None => screen::pack(net, &draft.subset)?,
            };
            eprintln!(
                "MTP Arc · отбор черновика · 33024 → 768 · {:.3} с",
                begin.elapsed().as_secs_f64()
            );
            Some(screen::Screen::build(
                &mut p, mode, &packed, output, mixed, result,
            )?)
        } else {
            None
        };
        // Streamed graphs end the first submit at top8. The one suffix
        // program is shared by every warm-prefix length, including zero.
        let dispatches = p.ops.len();
        let suffix = if let Some(slots) = stream_slots {
            let cut = p
                .ops
                .iter()
                .position(|op| op.kernel == "draft_gate")
                .context("MTP: no draft gate")?;
            ensure!(
                cut > 0
                    && p.ops[cut - 1].kernel == "block_top8"
                    && p.ops[cut - 1].inputs.get(1) == Some(&slots.routes)
                    && p.ops[cut].inputs.get(3) == Some(&slots.routes),
                "MTP: invalid split after draft top8"
            );
            p.ops.split_off(cut)
        } else {
            Vec::new()
        };
        let full = p.ops.clone();
        let zero_query = p.add(Resource::State(8192));
        let warm: Vec<_> = (0..warm_rows(graph_rows)).map(|_| p.inputs()).collect();
        let mut prefix = Vec::new();
        let mut starts = vec![0];
        for &slots in &warm {
            prefix.extend(warm_ops(&full, current, slots, zero_query)?);
            starts.push(p.ops.len());
            p.ops.extend_from_slice(&prefix);
            p.ops.extend_from_slice(&full);
        }
        starts.push(p.ops.len());
        p.ops.extend(prefix);
        // Leave the warm-only command at warm.len()+1. It writes K/V
        // only, never invokes the router and needs no expert transfer.
        let stream = stream_slots.map(|slots| {
            let index = starts.len();
            starts.push(p.ops.len());
            p.ops.extend(suffix);
            Stream {
                slots,
                suffix: index,
                cache: ExpertCache::new(capacity),
                stats: StreamStats::default(),
            }
        });
        // A/B only. Both programs address the same resources. Switch between
        // answers, after the proposal history and all timings are reset.
        let control_offset = if let Some(s) = screen.as_ref().filter(|s| s.mode == "paired") {
            Some(s.alternate(&mut p.ops, &mut starts)?)
        } else if compare_fast {
            ensure!(
                !streaming && fast_q5 && fast_q6,
                "fast comparison needs resident MTP and ISKRA_DRAFT_FAST=1"
            );
            let offset = starts.len();
            let len = p.ops.len();
            for i in 0..offset {
                starts.push(len + starts[i]);
            }
            p.ops.extend_from_within(..);
            for op in &mut p.ops[len..] {
                op.kernel = match op.kernel {
                    "speed_q5" => "main",
                    "draft_logits_fast" => "draft_logits",
                    k => k,
                };
            }
            Some(offset)
        } else {
            None
        };
        let workgroups = wg256
            .then(|| workgroup::Workgroups::build(&mut p.ops, &mut starts, compare_wg))
            .transpose()?;
        let seq = Sequence::record(&off.device, p.resources, &p.ops, &starts)?;
        let bytes = seq.allocated as u64 + if streaming { 0 } else { RESIDENT_BYTES };
        ensure!(bytes <= budget * MIB, "MTP: превышен лимит памяти");
        Ok(Self {
            seq,
            screen,
            workgroups,
            control_offset,
            use_control: false,
            f32_kv,
            fast_q5,
            fast_q6,
            local_vocab,
            extended_vocab,
            stream,
            adapt: Adaptation {
                enabled: adaptive,
                ..Default::default()
            },
            current,
            warm,
            pending: VecDeque::new(),
            warm_pairs: 0,
            warm_submits: 0,
            dispatches,
            reused: false,
            result,
            #[cfg(all(test, feature = "calibration"))]
            trace_scores: scores,
            bytes,
            setup_s: start.elapsed().as_secs_f64(),
            prepared_experts,
        })
    }

    pub(super) fn metrics(&self, requested: usize) -> serde_json::Value {
        let bins = if requested <= LEGACY_ARC_DRAFT {
            LEGACY_ARC_DRAFT + 1
        } else {
            MAX_ARC_DRAFT + 1
        };
        let stream = self.stream.as_ref();
        let hits = stream.map_or(0, |s| s.stats.hits);
        let misses = stream.map_or(0, |s| s.stats.misses);
        let total = hits + misses;
        let streamed = misses * SLOT_BYTES;
        let mut metrics = serde_json::json!({
            "local_vocab": self.local_vocab.as_ref().map(|v| v.count),
            "local_updates": self.local_vocab.as_ref().map_or(0,|v|v.updates),
            "local_seconds": self.local_vocab.as_ref().map_or(0.,|v|v.seconds),
            "extend_slots": self.extended_vocab.as_ref().map_or(0, |_|extend_vocab::EXTRA),
            "extend_ids": self.extended_vocab.as_ref().map_or(0, |v|v.active),
            "extend_updates": self.extended_vocab.as_ref().map_or(0, |v|v.updates),
            "extend_seconds": self.extended_vocab.as_ref().map_or(0., |v|v.seconds),
            "adaptive":self.adaptive(requested), "margin_cuts":self.adapt.cuts, "weak_omitted":self.adapt.skipped,
            "proposed_depth":&self.adapt.proposed[..bins], "accepted_depth":&self.adapt.accepted[..bins],
            "bytes":self.bytes, "setup_s":self.setup_s, "dispatches":self.dispatches,
            "compile_s":if self.reused {0.} else {self.seq.compile_s},
            "compile_threads":self.seq.compile_threads,
            "f32_kv":self.f32_kv, "stream":self.stream.is_some(),
            "stream_slots":stream.map_or(0, |s|s.cache.capacity),
            "stream_reuse":stream.is_some_and(|s| !s.cache.bypass),
            "stream_copy_threads":stream.map_or(0, |s|match s.slots.weights {
                StreamWeights::Serial(_) => 1,
                StreamWeights::Parallel { threads, .. } => threads,
            }),
            "stream_hits":hits,
            "stream_misses":misses,
            "stream_hit_rate":hits as f64 / total.max(1) as f64,
            "stream_bytes_per_step":if self.stream.is_some() { STREAM_BYTES } else { 0 },
            "stream_mean_bytes_per_step":streamed as f64 / (total / SELECTED as u64).max(1) as f64,
            "streamed_bytes":streamed,
            "stream_copy_s":stream.map_or(0., |s|s.stats.copy_s),
            "reused":self.reused, "warm_pairs":self.warm_pairs, "warm_only_submits":self.warm_submits,
            "submits":self.seq.submitted, "submit_s":self.seq.seconds
        });
        metrics["target_hints"] = self.extended_vocab.as_ref().is_some_and(|v| v.hints).into();
        metrics["hint_count"] = self
            .extended_vocab
            .as_ref()
            .map_or(0, |v| v.hint_count)
            .into();
        metrics["fast_q5"] = (self.fast_q5 && !self.use_control).into();
        metrics["fast_q6"] = (self.fast_q6 && !self.use_control).into();
        metrics["compare_fast"] = (self.control_offset.is_some() && self.screen.is_none()).into();
        if let Some(s) = &self.screen {
            metrics["screen"] = s.metrics(!self.use_control);
        }
        if let Some(wg) = &self.workgroups {
            metrics["wg"] = wg.metrics();
        }
        if self.prepared_experts {
            metrics["prepared_experts"] = true.into();
        }
        metrics
    }
    pub(super) fn restart(&mut self) {
        if let Some(wg) = &mut self.workgroups {
            wg.reset();
        }
        if let Some(s) = &mut self.screen {
            s.reset();
        }
        if let Some(v) = &mut self.local_vocab {
            v.clear();
        }
        if let Some(v) = &mut self.extended_vocab {
            v.clear(self.seq.state(v.slot));
        }
        self.adapt = Adaptation {
            enabled: self.adapt.enabled,
            ..Default::default()
        };
        self.pending.clear();
        self.seq.seconds = 0.;
        self.seq.submitted = 0;
        self.warm_pairs = 0;
        self.warm_submits = 0;
        if let Some(stream) = &mut self.stream {
            // The mapped weights and their LRU map belong to this same
            // immutable model. Start both arms of a cache A/B cold.
            if std::env::var("ISKRA_COMPARE_DRAFT").as_deref() == Ok("cache") {
                stream.cache.lru.clear();
            }
            stream.stats = StreamStats::default();
        }
        self.setup_s = 0.;
        self.reused = true;
    }
    pub(super) fn adaptive(&self, requested: usize) -> bool {
        self.adapt.enabled || requested > LEGACY_ARC_DRAFT
    }
    pub(super) fn outcome(&mut self, n: usize, accepted: usize) {
        debug_assert!(accepted <= n && n <= MAX_ARC_DRAFT);
        self.adapt.proposed[n] += 1;
        self.adapt.accepted[accepted] += 1;
    }
    pub(super) fn rewind(&mut self, pos: usize) {
        self.pending.retain(|p| p.pos < pos);
    }
    pub(super) fn queue(&mut self, pos: usize, token: u32, hidden: &[f32]) {
        self.pending.push_back(Pair {
            pos,
            token,
            hidden: hidden.into(),
        });
    }
    fn run_program(&mut self, gpu: &Gpu, index: usize) -> Result<()> {
        let program = index + self.workgroups.as_ref().map_or(0, |wg| wg.base);
        self.seq.run_at(gpu, program)?;
        if let Some(wg) = &mut self.workgroups {
            wg.record(program);
        }
        Ok(())
    }
    fn step(&mut self, gpu: &Gpu, net: &Qwen4Exec, pos: usize, token: u32) -> Result<(u32, f32)> {
        ensure!(pos < DRAFT_CTX && (token as usize) < net.tok_embd.rows());
        self.seq.state(self.current.pos)[0] = f32::from_bits(pos as u32);
        self.seq
            .state(self.current.embedding)
            .copy_from_slice(&net.embed_row(token));
        loop {
            let count = self.pending.len().min(self.warm.len());
            for &slots in &self.warm[..count] {
                let pair = self.pending.pop_front().unwrap();
                ensure!(
                    pair.pos < pos
                        && pair.hidden.len() == WIDTH
                        && (pair.token as usize) < net.tok_embd.rows()
                );
                self.seq.state(slots.pos)[0] = f32::from_bits(pair.pos as u32);
                self.seq.state(slots.res).copy_from_slice(&pair.hidden);
                self.seq
                    .state(slots.embedding)
                    .copy_from_slice(&net.embed_row(pair.token));
            }
            self.warm_pairs += count;
            let program_base = if self.use_control {
                self.control_offset
                    .context("missing draft control program")?
            } else {
                0
            };
            if self.pending.is_empty() {
                self.run_program(gpu, count + program_base)?;
                break;
            }
            self.run_program(gpu, self.warm.len() + 1 + program_base)?;
            self.warm_submits += 1;
        }
        if let Some(stream) = &mut self.stream {
            // run_at waits for its fence and makes shader writes visible to
            // the host. No mapped borrow survives into the next submit, whose
            // initial HOST_WRITE barrier publishes these exact Q5_K bytes.
            let start = Instant::now();
            let routes = stream
                .cache
                .local_routes(self.seq.state(stream.slots.routes))?;
            let misses = routes.upload.iter().filter(|&&copy| copy).count();
            if misses != 0 {
                let f = &net.layers[0].ffn;
                let tensors = [&f.gate_exps, &f.up_exps, &f.down_exps];
                match stream.slots.weights {
                    StreamWeights::Serial(slots) => {
                        for (slot, tensor) in slots.into_iter().zip(tensors) {
                            fill_experts::<EXPERT_BYTES>(
                                net.data(tensor),
                                self.seq.state(slot),
                                &routes,
                            )?;
                        }
                    }
                    StreamWeights::Parallel { arena, threads } => copy::fill::<EXPERT_BYTES>(
                        tensors.map(|tensor| net.data(tensor)),
                        self.seq.state(arena),
                        &routes,
                        threads,
                    )?,
                }
            }
            stream.stats.copy_s += start.elapsed().as_secs_f64();
            stream.stats.hits += (SELECTED - misses) as u64;
            stream.stats.misses += misses as u64;
            let suffix = stream.suffix;
            self.run_program(gpu, suffix)?;
        }
        if !self.use_control
            && let Some(s) = &mut self.screen
        {
            s.record(&mut self.seq, self.result)?;
        }
        let result = self.seq.state(self.result);
        Ok((result[0].to_bits(), result.get(1).copied().unwrap_or(0.)))
    }
}

impl Draft {
    pub(super) fn try_setup_gpu(&mut self, main: &Qwen4Exec) {
        let Some(off) = main.gpu.as_ref() else {
            return;
        };
        if (main.history().len() >= DRAFT_CTX && !main.sparse_mtp())
            || off.suffix_start() != 0
            || !off.graph.as_ref().is_some_and(|g| g.enabled)
        {
            return;
        }
        match ArcDraft::new(self, off) {
            Ok(graph) => {
                eprintln!(
                    "MTP Arc · слой 40{} · {} МиБ · {:.3} с",
                    graph
                        .stream
                        .as_ref()
                        .map(|s| format!(" · подгрузка экспертов, {} слотов", s.cache.capacity))
                        .unwrap_or_default(),
                    graph.bytes.div_ceil(MIB),
                    graph.setup_s
                );
                self.arc = Some(graph);
            }
            Err(err) => eprintln!("MTP на CPU · {err:#}"),
        }
    }

    pub(super) fn propose_gpu(
        &mut self,
        gpu: &Gpu,
        first: u32,
        model: &Qwen4Exec,
        count: usize,
        adaptive: bool,
        mut policy: Option<&mut auto::Policy>,
    ) -> Result<(Vec<u32>, usize)> {
        if self.net.st.rope_pos.len() + count + 1 > DRAFT_CTX {
            self.clear();
        }
        let arc = self.arc.as_mut().context("MTP graph unavailable")?;
        if let Some(stream) = &mut arc.stream {
            stream.cache.bypass = stream.cache.capacity == SELECTED
                && model
                    .gpu
                    .as_ref()
                    .and_then(|o| o.graph.as_ref())
                    .and_then(|g| g.cache_trial)
                    == Some(false);
        }
        if arc.control_offset.is_some() || arc.workgroups.is_some() {
            let trial = model
                .gpu
                .as_ref()
                .and_then(|o| o.graph.as_ref())
                .and_then(|g| g.fast_trial);
            arc.use_control = arc.control_offset.is_some() && trial == Some(false);
            if let Some(wg) = &mut arc.workgroups {
                wg.select(trial);
            }
        }
        let residual = &model.mtp_residual;
        let history = super::draft_history(model.history());
        if let Some(local) = &mut arc.local_vocab {
            local.refresh(arc.seq.state(local.slot), history, model.logits(), first)?;
        }
        if let Some(v) = &mut arc.extended_vocab {
            if let Some(trial) = model
                .gpu
                .as_ref()
                .and_then(|o| o.graph.as_ref())
                .and_then(|g| g.hints_trial)
            {
                v.hints = trial;
            }
            let hints = v.hints.then(|| model.logits());
            let updates = v.updates;
            v.refresh_scored(arc.seq.state(v.slot), history, first, hints)?;
            if let Some(s) = &arc.screen
                && !arc.use_control
                && v.updates != updates
            {
                v.write_screen(arc.seq.state(s.vocab))?;
            }
        }
        ensure!(
            residual.len() == WIDTH
                && count > 0
                && count <= MAX_ARC_DRAFT
                && (adaptive || count <= LEGACY_ARC_DRAFT)
                && (!adaptive || arc.adaptive(count))
        );
        // Consecutive proposals consume the previous draft residual in place.
        arc.seq.state(arc.current.res).copy_from_slice(residual);
        let mut token = first;
        let mut result = Vec::with_capacity(count);
        let mut steps = 0;
        for i in 0..count {
            let pos = self.net.st.rope_pos.len();
            let (candidate, margin) = arc.step(gpu, &self.net, pos, token)?;
            token = candidate;
            ensure!(
                (token as usize) < self.net.output.rows(),
                "MTP: нет конечных логитов"
            );
            self.net.st.rope_pos.push([pos as i32; 3]);
            steps += 1;
            if eos(token) {
                break;
            }
            if adaptive {
                let action = match policy.as_deref_mut() {
                    Some(p) => p.decide(i, margin, count),
                    None => decide(i, margin, count),
                };
                match action {
                    Action::Omit => {
                        arc.adapt.skipped += 1;
                        break;
                    }
                    Action::Verify => {
                        result.push(token);
                        arc.adapt.cuts += usize::from(steps < count);
                        break;
                    }
                    Action::Extend => {}
                }
            }
            result.push(token);
        }
        Ok((result, steps))
    }
}

#[cfg(all(test, feature = "calibration"))]
mod calibration;
#[cfg(test)]
mod tests {
    use super::*;

    fn test_routes(ids: [usize; SELECTED]) -> [f32; SELECTED * 2] {
        let mut routes = [0f32; SELECTED * 2];
        for (j, &id) in ids.iter().enumerate() {
            routes[2 * j] = f32::from_bits(id as u32);
            routes[2 * j + 1] = if j == 0 { -0. } else { j as f32 / 28. };
        }
        routes
    }

    #[test]
    fn streamed_cache_respects_budget_and_headroom() -> Result<()> {
        assert!(stream_capacity(75, None).is_err());
        assert!(stream_capacity(1024, Some(17)).is_err());
        assert_eq!(stream_capacity(76, None)?, 8);
        assert_eq!(stream_capacity(76, Some(192))?, 8);
        assert_eq!(stream_capacity(1024, Some(8))?, 8);
        assert_eq!(stream_capacity(1024, None)?, 128);
        for sizes in CACHE_SIZES.windows(2) {
            let (prev, n) = (sizes[0], sizes[1]);
            let required = 60 + (n as u64 * SLOT_BYTES).div_ceil(MIB);
            assert_eq!(stream_capacity(required - 1, Some(n))?, prev);
            assert_eq!(stream_capacity(required, Some(n))?, n);
            assert_eq!(stream_capacity(required + 127, None)?, prev);
            assert_eq!(stream_capacity(required + 128, None)?, n.min(128));
        }
        Ok(())
    }

    #[test]
    fn streamed_cache_pins_late_hits_before_lru_eviction() -> Result<()> {
        let mut cache = ExpertCache::new(16);
        let first = std::array::from_fn(|i| i);
        let second = std::array::from_fn(|i| i + 8);
        assert_eq!(cache.local_routes(&mut test_routes(first))?.local, first);
        assert_eq!(cache.local_routes(&mut test_routes(second))?.local, second);
        let next = [21, 22, 23, 24, 25, 26, 1, 0];
        let row = cache.local_routes(&mut test_routes(next))?;
        assert_eq!(
            row.upload,
            [true, true, true, true, true, true, false, false]
        );
        assert_eq!(row.local, [2, 3, 4, 5, 6, 7, 1, 0]);
        // An all-hit row promotes the second group. A first-in-first-out
        // eviction would incorrectly drop it at the next step.
        let row = cache.local_routes(&mut test_routes(second))?;
        assert_eq!(row.upload, [false; SELECTED]);
        let row = cache.local_routes(&mut test_routes(std::array::from_fn(|i| i + 32)))?;
        assert_eq!(row.local, [2, 3, 4, 5, 6, 7, 1, 0]);
        assert_eq!(
            cache.local_routes(&mut test_routes(second))?.upload,
            [false; SELECTED]
        );
        Ok(())
    }

    #[test]
    fn streamed_cache_matches_all_three_tensors_after_reuse_and_eviction() -> Result<()> {
        for capacity in CACHE_SIZES {
            let mut cache = ExpertCache::new(capacity);
            let mut staged = std::array::from_fn::<_, 3, _>(|_| vec![0f32; capacity]);
            for step in 0..96 {
                // Distinct IDs, four overlaps on consecutive steps, then a
                // complete revisit in reversed order. Wrap the global ID range.
                let ids = std::array::from_fn(|j| {
                    let rank = if step % 3 == 2 { SELECTED - 1 - j } else { j };
                    ((step - (step + 1) / 3) * 4 + rank) * 73 % EXPERTS
                });
                let mut routes = test_routes(ids);
                let original = routes.map(f32::to_bits);
                let row = cache.local_routes(&mut routes)?;
                if step == 0 {
                    assert_eq!(row.upload, [true; SELECTED]);
                } else if step % 3 == 2 {
                    assert_eq!(row.upload, [false; SELECTED]);
                } else {
                    assert_eq!(row.upload.iter().filter(|&&v| v).count(), 4);
                }
                for (matrix, dst) in staged.iter_mut().enumerate() {
                    let word = |id: usize| 0x7f80_0001u32 + (matrix as u32 * 256) + id as u32;
                    let mut src: Vec<u8> =
                        (0..EXPERTS).flat_map(|id| word(id).to_ne_bytes()).collect();
                    // Poison cached source slabs so any accidental second
                    // upload is visible even when expert IDs are unchanged.
                    for j in 0..SELECTED {
                        if !row.upload[j] {
                            src[4 * ids[j]..][..4].fill(0);
                        }
                    }
                    fill_experts::<4>(&src, dst, &row)?;
                    for j in 0..SELECTED {
                        let slot = routes[2 * j].to_bits() as usize;
                        assert_eq!(dst[slot].to_bits(), word(ids[j]));
                        assert_eq!(routes[2 * j + 1].to_bits(), original[2 * j + 1]);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn eight_slots_cache_survives_permutation_and_control_rewrites() -> Result<()> {
        let mut c = ExpertCache::new(8);
        let first = [66, 1, 2, 3, 4, 5, 6, 7];
        let second = [42, 7, 6, 5, 4, 3, 2, 1];
        assert_eq!(c.local_routes(&mut test_routes(first))?.upload, [true; 8]);
        let r = c.local_routes(&mut test_routes(second))?;
        assert_eq!(r.local, [0, 7, 6, 5, 4, 3, 2, 1]);
        assert_eq!(
            r.upload,
            [true, false, false, false, false, false, false, false]
        );
        assert_eq!(c.local_routes(&mut test_routes(second))?.upload, [false; 8]);
        c.bypass = true;
        assert_eq!(c.local_routes(&mut test_routes(first))?.upload, [true; 8]);
        c.bypass = false;
        assert_eq!(c.local_routes(&mut test_routes(second))?.upload, [true; 8]);
        Ok(())
    }

    #[test]
    fn streamed_experts_keep_route_order_and_exact_bytes() -> Result<()> {
        assert_eq!(EXPERT_BYTES, 704 * 1024);
        assert_eq!(STREAM_BYTES, 16 * MIB + MIB / 2);
        assert_eq!(RESIDENT_BYTES, 528 * MIB);
        let ids = [255usize, 9, 27, 0, 1, 169, 254, 93];
        let mut routes = test_routes(ids);
        let original = routes.map(f32::to_bits);
        let selected = ExpertCache::new(SELECTED).local_routes(&mut routes)?;
        assert_eq!(selected.ids, ids);
        for j in 0..SELECTED {
            assert_eq!(routes[2 * j].to_bits(), j as u32);
            assert_eq!(routes[2 * j + 1].to_bits(), original[2 * j + 1]);
        }
        // Tiny synthetic tensors, including nonfinite bit patterns that
        // must pass through State slots without floating-point arithmetic.
        for matrix in 0..3u32 {
            let src: Vec<u8> = (0..EXPERTS as u32)
                .flat_map(|id| [id, matrix, 0x7f80_0001 + id, 0x8000_0000 | matrix])
                .flat_map(u32::to_ne_bytes)
                .collect();
            let mut dst = [0f32; SELECTED * 4];
            fill_experts::<16>(&src, &mut dst, &selected)?;
            for (slot, &id) in ids.iter().enumerate() {
                let got: Vec<u8> = dst[slot * 4..slot * 4 + 4]
                    .iter()
                    .copied()
                    .flat_map(f32::to_ne_bytes)
                    .collect();
                assert_eq!(got, src[id * 16..id * 16 + 16]);
            }
        }
        Ok(())
    }

    #[test]
    fn streamed_experts_reject_invalid_ranges_before_writes() {
        let mut cache = ExpertCache::new(16);
        let mut routes = [0f32; SELECTED * 2];
        for j in 0..SELECTED {
            routes[j * 2] = f32::from_bits((j + 21) as u32);
            routes[j * 2 + 1] = 0.125;
        }
        for (pos, bad) in [
            (14, f32::from_bits(256)),
            (14, routes[0]),
            (15, f32::NAN),
            (15, -0.5),
        ] {
            let mut invalid = routes;
            invalid[pos] = bad;
            let original = invalid.map(f32::to_bits);
            assert!(cache.local_routes(&mut invalid).is_err());
            assert_eq!(invalid.map(f32::to_bits), original);
            assert!(cache.lru.is_empty());
        }
        assert!(cache.local_routes(&mut routes[..15]).is_err());
        let src = [0u8; EXPERTS * 4];
        let mut dst = [1f32; SELECTED];
        let mut row = ExpertCache::new(SELECTED)
            .local_routes(&mut routes)
            .unwrap();
        assert!(fill_experts::<4>(&src[1..], &mut dst, &row).is_err());
        assert!(fill_experts::<4>(&src, &mut dst[1..], &row).is_err());
        row.local[7] = SELECTED;
        assert!(fill_experts::<4>(&src, &mut dst, &row).is_err());
        row.local[7] = 7;
        row.ids[7] = EXPERTS;
        assert!(fill_experts::<4>(&src, &mut dst, &row).is_err());
        assert_eq!(dst, [1f32; SELECTED]);
    }

    #[test]
    fn margin_policy_keeps_original_three_row_behavior() {
        for gap in [0., f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
            assert_eq!(decide(0, gap, 3), Action::Omit);
        }
        assert_eq!(decide(0, 0.4, 3), Action::Verify);
        assert_eq!(decide(1, 0.4, 3), Action::Omit);
        assert_eq!(decide(0, 1.3, 3), Action::Extend);
        assert_eq!(decide(1, 1.3, 3), Action::Verify);
        assert_eq!(decide(1, 3., 3), Action::Extend);
        assert_eq!(decide(2, 3., 3), Action::Verify);
    }

    #[test]
    fn longer_chains_require_confidence_and_stop_at_the_requested_depth() {
        assert_eq!(decide(2, 1.8, 7), Action::Verify);
        assert_eq!(decide(2, 2., 7), Action::Extend);
        assert_eq!(decide(3, 0.89, 7), Action::Omit);
        assert_eq!(decide(5, 2.4, 7), Action::Verify);
        assert_eq!(decide(6, 1.49, 7), Action::Omit);
        for budget in 4..=7 {
            for i in 0..budget - 1 {
                assert_eq!(decide(i, 4., budget), Action::Extend);
            }
            assert_eq!(decide(budget - 1, 4., budget), Action::Verify);
            assert_eq!(warm_rows(budget + 1), budget + 1);
        }
        assert_eq!(warm_rows(4), 3);
        assert_eq!(warm_rows(64), 8);
    }

    #[test]
    fn warm_program_writes_kv_without_clobbering_the_live_pair() -> Result<()> {
        let op = |kernel, slots: &[usize]| Op {
            kernel,
            groups: [1, 1, 1],
            push: Vec::new(),
            inputs: slots.iter().copied().map(Slot).collect(),
        };
        let current = Inputs {
            pos: Slot(0),
            res: Slot(1),
            embedding: Slot(2),
        };
        let warm = Inputs {
            pos: Slot(20),
            res: Slot(21),
            embedding: Slot(22),
        };
        let mut ops = [
            op("block_norm", &[2, 3, 4]),
            op("block_norm", &[1, 5, 6]),
            op("draft_eh", &[7, 4, 6, 1]),
            op("block_norm", &[1, 8, 9]),
            op("main", &[10, 9, 11]),
            op("main", &[12, 9, 13]),
            op("main", &[14, 9, 15]),
            op("gqa_prepare", &[11, 13, 15, 16, 17, 18, 19, 0]),
            op("gqa_tiles", &[11, 18, 19]),
        ];
        let out = warm_ops(&ops, current, warm, Slot(23))?;
        assert_eq!(out.len(), 7);
        assert!(
            out.iter()
                .flat_map(|o| &o.inputs)
                .all(|s| !matches!(s.0, 0..=2 | 10 | 11))
        );
        assert_eq!(out[0].inputs[0], warm.embedding);
        assert_eq!(out[2].inputs[3], warm.res);
        assert_eq!(out[6].inputs[0], Slot(23));
        assert_eq!(out[6].inputs[5..7], [Slot(18), Slot(19)]);
        assert_eq!(out[6].inputs[7], warm.pos);
        for op in &mut ops[4..7] {
            op.kernel = "speed_q5";
        }
        let fast = warm_ops(&ops, current, warm, Slot(23))?;
        assert_eq!(fast.len(), out.len());
        for (a, b) in fast.iter().zip(&out) {
            assert_eq!(a.inputs, b.inputs);
        }
        for op in &mut ops[4..7] {
            op.kernel = "main";
        }
        ops[7].kernel = F32_PREPARE;
        let f32_ops = warm_ops(&ops, current, warm, Slot(23))?;
        assert_eq!(f32_ops.len(), out.len());
        assert_eq!(f32_ops[6].kernel, F32_PREPARE);
        for (a, b) in f32_ops.iter().zip(&out) {
            assert_eq!(a.inputs, b.inputs);
            assert_eq!(a.groups, b.groups);
            assert_eq!(a.push, b.push);
        }
        Ok(())
    }
}
