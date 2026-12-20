//! Reuse the target graph across the dense/sparse boundary. Only the
//! attention calculation crosses the host boundary. The output projection
//! reads the gated result through the very same slot as in the dense plan.
use super::sparse_attention::BatchMode;
use super::*;

mod pipeline224;
pub(super) struct Sparse {
    gpu231: sparse_attention::gpu231::Index,
    pipeline: Option<pipeline224::Pipeline>,
    first_program: usize,
    pub(super) prefix16: Option<usize>,
    skipped_heads: u64,
    tuned: Option<TunedSparse>,
    layers: Vec<usize>,
    parallel_qsa: bool,
    fuse_rows229: bool,
    batch_qsa: BatchMode,
    batch_stats: BatchStats,
    q_index: Slot,
    prompt_rows: u64,
    prompt_attention_s: f64,
    query: Slot,
    key: Slot,
    value: Slot,
    index: Slot,
    out: Slot,
    steps: u64,
    passes: u64,
    evaluated: u64,
    attention_s: f64,
}

// Counts are per layer and describe work performed, including verification
// rows later rolled back. A dense-prefix row does not rank any pools.
#[derive(Default)]
struct BatchStats {
    prompt_batches: u64,
    prompt_ranked: u64,
    decode_batches: u64,
    decode_ranked: u64,
}

impl BatchStats {
    fn record(&mut self, decode: bool, ranked: usize) {
        if decode {
            self.decode_batches += 1;
            self.decode_ranked += ranked as u64;
        } else {
            self.prompt_batches += 1;
            self.prompt_ranked += ranked as u64;
        }
    }
}

// A source is a dense program ID, not a replay ID. The latter always
// advances by eleven segments per width, including when width 16 uses
// source 8 but the short widths use tile IDs past the prompt and rebuild.
struct TunedSparse {
    sources: [usize; 9],
    calls: [u64; 16],
    prompt_calls: [u64; 16],
}

impl TunedSparse {
    fn new(sources: [usize; 9]) -> Self {
        Self {
            sources,
            calls: [0; 16],
            prompt_calls: [0; 16],
        }
    }
    fn count(&mut self, n: usize, decode: bool) {
        // Scalar passes use the original kernel family.
        if n > 1 {
            if decode {
                self.calls[n - 1] += 1;
            } else {
                self.prompt_calls[n - 1] += 1;
            }
        }
    }
}

fn full_program(
    bounds: &[usize],
    source: usize,
    dispatches: usize,
) -> Result<std::ops::Range<usize>> {
    let &[start, end] = bounds
        .get(source..)
        .and_then(|tail| tail.first_chunk::<2>())
        .context("missing sparse source")?;
    ensure!(
        start < end && end - start == dispatches,
        "sparse source {source} must include the full vocabulary projection"
    );
    Ok(start..end)
}

fn segments(kernels: &[&str], layers: usize) -> Result<Vec<std::ops::Range<usize>>> {
    let triplet = ["gqa_prepare", "gqa_tiles", "gqa_merge"];
    let mut ranges = Vec::with_capacity(layers + 1);
    let mut begin = 0;
    let mut i = 0;
    while i < kernels.len() {
        if kernels[i].starts_with("gqa_") {
            ensure!(
                i > begin && kernels[i..].starts_with(&triplet),
                "incomplete GQA sequence at {i}"
            );
            ranges.push(begin..i);
            i += triplet.len();
            begin = i;
        } else {
            i += 1;
        }
    }
    ensure!(
        ranges.len() == layers && begin < kernels.len(),
        "unexpected attention layout"
    );
    ranges.push(begin..kernels.len());
    Ok(ranges)
}

impl Sparse {
    pub(super) fn plan(
        p: &mut Plan,
        m: &Qwen4Exec,
        starts: &mut Vec<usize>,
        max_n: usize,
        off: &Offload,
        sources: Option<[usize; 9]>,
        dispatches: &[usize],
    ) -> Result<Self> {
        let layers = m
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| matches!(l.mixer, Mixer::Full { .. }).then_some(i))
            .collect::<Vec<_>>();
        ensure!(layers.len() == 10);
        let mixed = p.temps["mixed"];
        let iq = m.idx_heads * 128;
        let q_index = p.add(Source::State(iq * max_n));
        // Resolve the ten projections once, then reuse the same matrix
        // resources at every width. No copies of weights in the command list.
        let mut project = Vec::with_capacity(layers.len());
        for &il in &layers {
            let Mixer::Full { idx: Some(idx), .. } = &m.layers[il].mixer else {
                anyhow::bail!("missing indexer")
            };
            let w = &idx.q_proj;
            ensure!(w.k() == 2048 && w.rows() == iq);
            p.mv(w, mixed, q_index);
            let mut op = p.ops.pop().unwrap();
            if off.resident(&w.info.name).is_some_and(|w| w.is_planar()) {
                ensure!(op.push[3] == 1);
                op.push[3] = 8;
            }
            project.push(op);
        }
        let mut bounds = starts.clone();
        bounds.push(p.ops.len());
        let first_program = starts.len();
        for n in (1..=max_n).filter(|&n| n <= 8 || n == 16) {
            let j = verify::program_index(n);
            let source = sources.as_ref().map_or(j, |ids| ids[j]);
            let range = full_program(&bounds, source, dispatches[j])?;
            let base = range.start;
            ensure!(starts.len() == first_program + j * (layers.len() + 1));
            let kernels = p.ops[range].iter().map(|op| op.kernel).collect::<Vec<_>>();
            for (k, r) in segments(&kernels, layers.len())?.into_iter().enumerate() {
                starts.push(p.ops.len());
                p.ops.extend_from_within(base + r.start..base + r.end);
                if let Some(op) = project.get(k) {
                    let mut op = op.clone();
                    if n > 1 || op.push[3] == 8 {
                        op.kernel = if op.push[3] == 8 {
                            "soa_q8"
                        } else if n > 4 {
                            "multi_mv8"
                        } else {
                            "multi_mv"
                        };
                        op.push[0] = n.min(8) as u32;
                        op.push.extend([2048, iq as u32]);
                    }
                    if n == 16 {
                        p.ops.push(op.clone());
                        op.inputs[1] = p.add(Source::View(mixed, 8 * 2048, 8 * 2048));
                        op.inputs[2] = p.add(Source::View(q_index, 8 * iq, 8 * iq));
                    }
                    p.ops.push(op);
                }
            }
        }
        // Only a nonterminal 16-row tile can omit the vocabulary head.
        // Its first ten segments, all recurrent writes and the complete
        // verification programs keep their original command indices.
        let prefix16 = if max_n == 16
            && std::env::var_os("ISKRA_SPARSE_SKIP_HEAD").is_some_and(|s| s == "1")
        {
            let last =
                first_program + verify::program_index(16) * (layers.len() + 1) + layers.len();
            ensure!(
                last + 1 == starts.len(),
                "expected width 16 as last sparse tile"
            );
            let begin = starts[last];
            let head = p
                .projection(begin, p.ops.len())
                .context("missing sparse terminal projection")?;
            ensure!(head.start > begin && !head.is_empty());
            let id = starts.len();
            starts.push(p.ops.len());
            p.ops.extend_from_within(begin..head.start);
            Some(id)
        } else {
            None
        };
        // Promote base buffers after widening. Row views still refer to these
        // buffers and must not themselves be mapped.
        let mut mapped = |name: &str, len: usize| -> Result<Slot> {
            let &slot = p.temps.get(name).context("missing sparse buffer")?;
            let Source::Scratch(n) = p.resources[slot.0] else {
                anyhow::bail!("bad buffer {name}")
            };
            ensure!(n >= len * max_n);
            p.resources[slot.0] = Source::State(n);
            Ok(slot)
        };
        Ok(Self {
            gpu231: sparse_attention::gpu231::Index::new(),
            pipeline: if prefix16.is_some()
                && std::env::var_os("ISKRA_PIPE224").is_some_and(|v| v == "1")
            {
                Some(pipeline224::Pipeline::new(mapped("inject", 64)?, iq))
            } else {
                None
            },
            first_program,
            prefix16,
            skipped_heads: 0,
            tuned: sources.map(TunedSparse::new),
            layers,
            parallel_qsa: std::env::var_os("ISKRA_PARALLEL_QSA").is_none_or(|v| v != "0"),
            fuse_rows229: std::env::var_os("ISKRA_FUSE229").is_some_and(|v| v == "1"),
            batch_qsa: match std::env::var("ISKRA_BATCH_QSA").as_deref() {
                Err(_) | Ok("0") => BatchMode::Off,
                Ok("1") => BatchMode::Rows,
                Ok("2") => BatchMode::Shared,
                _ => anyhow::bail!("ISKRA_BATCH_QSA must be 0, 1 or 2"),
            },
            batch_stats: BatchStats::default(),
            q_index,
            prompt_rows: 0,
            prompt_attention_s: 0.,
            query: mapped("gqa_query_gate", 8192)?,
            key: mapped("gqa_key", 512)?,
            value: mapped("gqa_value", 512)?,
            index: mapped("gqa_index", 128)?,
            out: mapped("gqa_out", 4096)?,
            steps: 0,
            passes: 0,
            evaluated: 0,
            attention_s: 0.,
        })
    }
    pub(super) fn stream_sources(
        &self,
        layers: &[usize],
        total: usize,
    ) -> Result<stream::SparseLayout> {
        ensure!(self.tuned.is_some());
        stream::SparseLayout::new(
            self.first_program,
            &self.layers,
            layers,
            self.prefix16,
            total,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit(
        &mut self,
        seq: &mut Sequence,
        streaming: &mut Option<stream::Stream>,
        gpu: &Gpu,
        m: &mut Qwen4Exec,
        pos: usize,
        n: usize,
        decode: bool,
        prefix: bool,
    ) -> Result<Vec<sparse_attention::SparseRollback>> {
        ensure!(!prefix || (!decode && n == 16 && self.prefix16.is_some()));
        let mut rollback = Vec::new();
        let first = self.first_program + verify::program_index(n) * (self.layers.len() + 1);
        let iq = m.idx_heads * 128;
        let parallel = self.parallel_qsa && n >= 2;
        let use_gpu = self.gpu231.admit(gpu, pos, n, iq, m.idx_top_k);
        let defer = use_gpu || (parallel && self.batch_qsa != BatchMode::Off);
        let mut pending = Vec::with_capacity(if parallel { n } else { 0 });
        let mut indexed = Vec::with_capacity(if defer { n } else { 0 });
        stream::run(streaming, seq, gpu, first, n)?;
        for (i, &layer) in self.layers.iter().enumerate() {
            let t = Instant::now();
            let qi = seq.state(self.q_index)[..iq * n].to_vec();
            let query = seq.state(self.query)[..8192 * n].to_vec();
            let key = seq.state(self.key)[..512 * n].to_vec();
            let value = seq.state(self.value)[..512 * n].to_vec();
            let raw = seq.state(self.index)[..128 * n].to_vec();
            if decode && n > 1 {
                rollback.push(sparse_attention::SparseRollback::new(
                    &m.st, layer, pos, &raw,
                )?);
            }
            let attention = &mut seq.state(self.out)[..4096 * n];
            for (j, row) in attention.chunks_exact_mut(4096).enumerate() {
                let indexed_row = m.prepare_sparse_attention_row(
                    layer,
                    pos + j,
                    &[],
                    &query[j * 8192..(j + 1) * 8192],
                    &key[j * 512..(j + 1) * 512],
                    &value[j * 512..(j + 1) * 512],
                    &raw[j * 128..(j + 1) * 128],
                    Some(&qi[j * iq..(j + 1) * iq]),
                )?;
                if defer {
                    indexed.push(indexed_row);
                    continue;
                }
                let prepared = indexed_row.immediate(&m.st.idx_p[layer], pos + j, m.idx_top_k)?;
                if parallel {
                    pending.push(prepared);
                } else {
                    prepared.apply(&m.st.kv_k[layer], &m.st.kv_v[layer], row);
                }
            }
            if use_gpu {
                self.gpu231.apply(
                    gpu,
                    i,
                    &mut indexed,
                    &m.st.idx_p[layer],
                    pos,
                    &m.st.kv_k[layer],
                    &m.st.kv_v[layer],
                    attention,
                )?;
                if parallel {
                    self.batch_stats.record(decode, n);
                }
            } else if parallel && self.batch_qsa == BatchMode::Rows && self.fuse_rows229 {
                let ranked = sparse_attention::select_and_apply(
                    &mut indexed,
                    &m.st.idx_p[layer],
                    pos,
                    m.idx_top_k,
                    &m.st.kv_k[layer],
                    &m.st.kv_v[layer],
                    attention,
                )?;
                self.batch_stats.record(decode, ranked);
            } else if parallel {
                if defer {
                    let ranked = sparse_attention::select_pending(
                        self.batch_qsa,
                        &mut indexed,
                        &mut pending,
                        &m.st.idx_p[layer],
                        pos,
                        m.idx_top_k,
                    )?;
                    self.batch_stats.record(decode, ranked);
                }
                // Finish every read before the GPU consumes the mapped output.
                sparse_attention::apply_parallel(
                    &pending,
                    &m.st.kv_k[layer],
                    &m.st.kv_v[layer],
                    attention,
                );
                pending.clear();
            }
            if decode {
                self.attention_s += t.elapsed().as_secs_f64();
            } else {
                self.prompt_attention_s += t.elapsed().as_secs_f64();
            }
            let segment = if prefix && i + 1 == self.layers.len() {
                self.prefix16.context("missing prefix")?
            } else {
                first + i + 1
            };
            stream::run(streaming, seq, gpu, segment, n)?;
        }
        self.skipped_heads += u64::from(prefix);
        if decode {
            self.passes += 1;
            self.evaluated += n as u64;
        } else {
            self.prompt_rows += n as u64;
        }
        if let Some(tuned) = &mut self.tuned {
            tuned.count(n, decode);
        }
        Ok(rollback)
    }
    pub(super) fn commit(&mut self, n: usize) {
        self.steps += n as u64;
    }
    pub(super) fn metrics(&self) -> serde_json::Value {
        let mut stats = serde_json::json!({"parallel_qsa":self.parallel_qsa,"prompt_rows":self.prompt_rows,"prompt_attention_s":self.prompt_attention_s,"steps":self.steps,"attention_s":self.attention_s,"segments":self.layers.len()+1,"passes":self.passes,"evaluated":self.evaluated});
        if let Some(pair) = &self.pipeline {
            stats["pipeline224"] = pair.metrics();
        }
        stats["batch_qsa"] = (self.batch_qsa as u8).into();
        stats["fuse_rows229"] = self.fuse_rows229.into();
        stats["gpu231"] = self.gpu231.metrics();
        stats["skipped_heads"] = self.skipped_heads.into();
        stats["prefix16"] = self.prefix16.into();
        stats["batch_qsa_prompt_batches"] = self.batch_stats.prompt_batches.into();
        stats["batch_qsa_prompt_ranked"] = self.batch_stats.prompt_ranked.into();
        stats["batch_qsa_decode_batches"] = self.batch_stats.decode_batches.into();
        stats["batch_qsa_decode_ranked"] = self.batch_stats.decode_ranked.into();
        if let Some(t) = &self.tuned {
            stats["tuned"] = serde_json::json!({
                "active": true,
                "source_widths": [1,2,3,4,5,6,7,8,16],
                "source_programs": t.sources,
                "first_segment": self.first_program,
                "calls": t.calls,
                "prompt_calls": t.prompt_calls,
            });
        }
        stats
    }
    pub(super) fn invalidate_gpu231(&mut self) {
        self.gpu231.invalidate();
    }
    pub(super) fn reset_stats(&mut self) {
        self.gpu231.reset();
        if let Some(pair) = &mut self.pipeline {
            pair.clear_stats();
        }
        self.skipped_heads = 0;
        self.batch_stats = BatchStats::default();
        if let Some(t) = &mut self.tuned {
            *t = TunedSparse::new(t.sources);
        }
        self.steps = 0;
        self.passes = 0;
        self.evaluated = 0;
        self.prompt_rows = 0;
        self.prompt_attention_s = 0.;
        self.attention_s = 0.;
    }
}

// Preserve the existing elastic floor, including the extra KV chunk and
// all outstanding prompt rows. The live reading, not estimated freed
// bytes, decides whether the graph can remain resident.
fn required_mib(history: usize, end: usize) -> u64 {
    let rows = (end.saturating_sub(history) as u64).saturating_add(4096);
    1536 + rows.saturating_mul(12160).div_ceil(1 << 20)
}

fn enough(free: Option<u64>, required: u64) -> bool {
    free.is_some_and(|ram| ram >= required)
}

impl Decoder {
    // The next speculative verification may append a full tile before
    // the headroom check runs again. Share the live QSA admission rule.
    pub(crate) fn active_sparse_reserve_mib(&self) -> Option<u64> {
        (self.enabled && self.sparse_active).then(|| required_mib(0, self.max_n))
    }
}

// A streamed graph may have a permanent resident suffix, yet its QSA
// cache still grows. Only unstreamed, fully budgeted graphs may skip
// the live check. Re-evaluate this both on admission and after export.
fn guard_sparse_growth(retirement: bool, streamed: usize) -> bool {
    retirement || streamed != 0
}

impl Qwen4Exec {
    pub(in crate::engine) fn sparse_mtp(&self) -> bool {
        self.history().len() >= LIMIT
            && std::env::var_os("ISKRA_SPARSE_MTP").is_some_and(|v| v == "1")
            && self.keep_sparse(self.history().len() + 16)
    }
    pub(in crate::engine) fn begin_sparse_mtp(&mut self) -> bool {
        if !self.sparse_mtp() {
            return false;
        }
        if self
            .gpu
            .as_ref()
            .and_then(|o| o.graph.as_ref())
            .is_some_and(|g| g.enabled && !g.sparse_active)
        {
            self.end_fast_decode();
            if !self.sparse_mtp() {
                return false;
            }
        }
        let g = self.gpu.as_mut().unwrap().graph.as_mut().unwrap();
        if !g.enabled {
            g.import_mode(&self.st, true);
        }
        true
    }
    pub(in crate::engine) fn keep_sparse(&self, end: usize) -> bool {
        let Some(off) = &self.gpu else { return false };
        if !off.graph.as_ref().is_some_and(|g| g.sparse.is_some()) {
            return false;
        }
        if !guard_sparse_growth(off.needs_retirement(), off.stream_layers) {
            return true;
        }
        enough(
            crate::device::available_mib(),
            required_mib(self.history().len(), end),
        )
    }

    // Only called after export, immediately before retiring a prefix.
    // The ordinary per-token guard remains read-only and inexpensive.
    pub(super) fn retain_exported_sparse(&mut self, end: usize) -> bool {
        use crate::device::available_mib;
        let history = self.history().len();
        let Some(off) = &mut self.gpu else {
            return false;
        };
        if !off.graph.as_ref().is_some_and(|g| g.sparse.is_some()) {
            return false;
        }
        if !guard_sparse_growth(off.needs_retirement(), off.stream_layers) {
            return true;
        }
        let required = required_mib(history, end);
        let before = available_mib();
        let pressure = !enough(before, required);
        if !pressure && off.sparse_transition.is_some() {
            return true;
        }
        let mut cached = false;
        let mut prepared = false;
        let mut rank = false;
        let mut recent = false;
        let after_cache = if pressure {
            // The caller would drop the parked draft on retirement anyway.
            // A live speculator owns its draft separately. The recent tail
            // is only usable before export and is cleared by the next import.
            cached = self.mtp_cache.take().is_some();
            prepared = off.discard_prepared_draft();
            rank = off.prepared_rank.lock().unwrap().take().is_some();
            if let Some(g) = &mut off.graph {
                debug_assert!(!g.enabled);
                if let Some(tail) = &mut g.recent {
                    recent = tail.clear_exported();
                }
            }
            available_mib()
        } else {
            before
        };
        #[cfg(windows)]
        let trimmed = !enough(after_cache, required) && off.release_mapped_weights(&self.g);
        #[cfg(windows)]
        if trimmed && let Some(stream) = off.graph.as_mut().and_then(|g| g.streaming.as_mut()) {
            // These are file-backed GGUF rows, absent from off.resident().
            // No Vulkan buffers or cache slots are invalidated.
            stream.trim_sources();
        }
        #[cfg(not(windows))]
        let trimmed = false;
        let after_weights = if trimmed {
            available_mib()
        } else {
            after_cache
        };
        // All embedding reads for this dense prefix have completed. Drop
        // only file-backed pages in our own read-only mappings, and only
        // when the next action would be to discard the complete graph.
        // The sparse continuation can read other rows and fault back
        // previously visited ones. KV and the PLE history are distinct.
        #[cfg(windows)]
        let embeddings = trimmed
            && !enough(after_weights, required)
            && std::env::var_os("ISKRA_SPARSE_TRIM_EMBED").is_some_and(|s| s == "1");
        #[cfg(not(windows))]
        let embeddings = false;
        let after = if embeddings {
            #[cfg(windows)]
            for t in &self.g.tensors {
                if matches!(
                    t.name.as_str(),
                    "token_embd.weight" | "per_layer_token_embd.weight"
                ) {
                    crate::device::release_file_pages(self.g.tensor_data(t));
                }
            }
            available_mib()
        } else {
            after_weights
        };
        let keep = enough(after, required);
        let reason = match (keep, pressure, after) {
            (true, false, _) => "within_budget",
            (true, true, _) => "recovered",
            (false, _, None) => "ram_unknown",
            (false, _, Some(_)) => "insufficient_ram",
        };
        off.sparse_transition = Some(serde_json::json!({
            "history":history, "end":end, "required_mib":required,
            "before_mib":before, "after_cache_mib":after_cache, "after_mib":after,
            "dropped_cached_draft":cached, "dropped_prepared_draft":prepared,
            "dropped_prepared_rank":rank, "dropped_recent":recent,
            "mapped_weights_hint":trimmed, "kept":keep, "reason":reason,
            "embedding_hint":embeddings,"after_weights_mib":after_weights,
        }));
        let show = |v: Option<u64>| v.map_or_else(|| "?".to_string(), |n| n.to_string());
        eprintln!(
            "QSA · {history} → {end} · ОЗУ {} → {} → {} МиБ, нужно {required} МиБ · {reason}",
            show(before),
            show(after_cache),
            show(after)
        );
        keep
    }
}

#[test]
fn sparse_transition_does_not_discount_pending_kv_or_unknown_ram() {
    assert!(!guard_sparse_growth(false, 0));
    assert!(guard_sparse_growth(true, 0));
    for n in 2..=8 {
        assert!(guard_sparse_growth(true, n));
        assert!(guard_sparse_growth(false, n));
    }
    assert_eq!(required_mib(2048, 2048), 1584);
    assert_eq!(required_mib(2048, 2727), 1592);
    assert_eq!(required_mib(2048, 65536), 2320);
    assert_eq!(required_mib(262128, 262144), 1584);
    assert_eq!(required_mib(0, 262144), 1536 + 3040 + 48);
    for end in [2048, 2727, 4096, 8192, 65536, 262144] {
        let required = required_mib(2048, end);
        assert!(!enough(None, required));
        assert!(!enough(Some(required - 1), required));
        assert!(enough(Some(required), required));
    }
}

#[test]
fn sparse_sources_cannot_overrun_or_use_shortened_programs() {
    let bounds = [0, 100, 190, 288, 388];
    assert_eq!(full_program(&bounds, 0, 100).unwrap(), 0..100);
    assert_eq!(full_program(&bounds, 3, 100).unwrap(), 288..388);
    for ix in [1, 2, 4, usize::MAX] {
        assert!(full_program(&bounds, ix, 100).is_err());
    }
    assert!(full_program(&[1, 0], 0, 1).is_err());
}

#[test]
fn batch_qsa_counts_only_ranked_queries_in_each_layer() {
    let mut counts = BatchStats::default();
    for _ in 0..10 {
        counts.record(false, 0);
        counts.record(false, 13);
        counts.record(true, 4);
    }
    assert_eq!((counts.prompt_batches, counts.prompt_ranked), (20, 130));
    assert_eq!((counts.decode_batches, counts.decode_ranked), (10, 40));
}

#[test]
fn sparse_tuned_counters_use_actual_widths_and_exclude_scalar() {
    let mut t = TunedSparse::new([0, 13, 14, 15, 4, 5, 6, 7, 8]);
    for n in [1, 2, 2, 4, 8, 16] {
        t.count(n, true);
    }
    for n in [16, 16, 3, 1] {
        t.count(n, false);
    }
    assert_eq!(t.calls, [0, 2, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1]);
    assert_eq!(
        t.prompt_calls,
        [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]
    );
}

#[test]
fn split_keeps_projection_and_requires_whole_triplets() {
    let k = [
        "q",
        "gqa_prepare",
        "gqa_tiles",
        "gqa_merge",
        "o",
        "q",
        "gqa_prepare",
        "gqa_tiles",
        "gqa_merge",
        "o",
        "logits",
    ];
    assert_eq!(segments(&k, 2).unwrap(), [0..1, 4..6, 9..11]);
    assert!(segments(&k, 1).is_err());
    assert!(segments(&k[..8], 2).is_err());
    assert!(segments(&k[..9], 2).is_err());
    assert!(segments(&k[2..], 1).is_err());
}
