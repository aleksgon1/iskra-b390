//! Exact MoE streaming with a shared arena or one bank per selected layer.
//! Each split waits for top-8, before any grouped-route preprocessing.
#[cfg(windows)]
mod direct226;
#[cfg(any(windows, test))]
mod early231;
mod heat;
#[cfg(any(windows, test))]
mod predict231;
use super::stream_cache::Cache;
use super::*;
use crate::device::LONG_STREAM_MAX;
use rayon::prelude::*;
use std::ops::Range;

struct Layer {
    index: usize,
    routes: Slot,
    tensors: [TensorInfo; 3],
}

struct Bank {
    weights: [Slot; 3],
    cache: Cache,
    trial: Option<heat::Trial>,
}

impl Bank {
    fn new(weights: [Slot; 3], capacity: usize, split: bool) -> Result<Self> {
        let trial = if split {
            Some(
                heat::Trial::from_env(capacity, 1)?
                    .unwrap_or_else(|| heat::Trial::new(capacity, 1, true)),
            )
        } else {
            None
        };
        Ok(Self {
            weights,
            cache: Cache::new(capacity),
            trial,
        })
    }
    fn map(&mut self, layer: usize, ids: &[usize]) -> Result<Vec<(usize, bool)>> {
        match &mut self.trial {
            // An independent bank has just one owner. Its heat and shadow
            // LRU both use local owner zero, regardless of its physical ID.
            Some(t) => t.map(&mut self.cache, 0, ids),
            None => self.cache.map(layer, ids),
        }
    }
}

pub(super) struct Stream {
    #[cfg(windows)]
    reader: Option<direct226::Reads>,
    #[cfg(windows)]
    predict: Option<predict231::Prediction>,
    file: Arc<GgufFile>,
    banks: Vec<Bank>,
    layers: Vec<Layer>,
    programs: Vec<(usize, Range<usize>)>,
    capacity: usize,
    misses: u64,
    hits: u64,
    copy_s: f64,
    segments: Option<[usize; 11]>,
    layer_calls: [u64; LONG_STREAM_MAX],
    layer_routes: [u64; LONG_STREAM_MAX],
    layer_misses: [u64; LONG_STREAM_MAX],
    trim_layers: u64,
    trim_stripes: u64,
}

// Logical indices address complete dense programs, then nine widths
// of eleven sparse segments each and an optional shortened last segment.
// An attention cut precedes the FFN of that same layer. Bounds always
// index the selected list, even if physical layer numbers have gaps.
pub(super) struct SparseLayout {
    first: usize,
    end: usize,
    bounds: [usize; 12],
    selected: Vec<usize>,
}

fn validate_selection(selected: &[usize], split: bool) -> Result<()> {
    ensure!(
        !selected.is_empty()
            && selected.len() <= LONG_STREAM_MAX
            && selected.windows(2).all(|p| p[0] < p[1])
            && selected[selected.len() - 1] < 40,
        "invalid expert placement"
    );
    ensure!(
        split || selected.iter().copied().eq(0..selected.len()),
        "a shared stream requires an initial run of layers"
    );
    Ok(())
}

impl SparseLayout {
    pub(super) fn new(
        first: usize,
        gqa: &[usize],
        selected: &[usize],
        prefix: Option<usize>,
        total: usize,
    ) -> Result<Self> {
        let split = crate::device::split225();
        validate_selection(selected, split)?;
        ensure!(
            split || selected.len() <= crate::device::sparse_stream_limit(),
            "sparse stream exceeds configured limit"
        );
        Self::layout(first, gqa, selected, prefix, total)
    }

    fn layout(
        first: usize,
        gqa: &[usize],
        selected: &[usize],
        prefix: Option<usize>,
        total: usize,
    ) -> Result<Self> {
        validate_selection(selected, true)?;
        ensure!(
            first > 0
                && selected.len() >= 2
                && gqa.len() == 10
                && gqa.windows(2).all(|pair| pair[0] < pair[1])
                && gqa[9] < 40,
            "invalid streamed sparse attention layout"
        );
        let end = first
            .checked_add((verify::program_index(16) + 1) * 11)
            .context("sparse program index overflow")?;
        ensure!(
            prefix.is_none_or(|id| id == end)
                && end.checked_add(usize::from(prefix.is_some())) == Some(total),
            "unexpected streamed sparse program count"
        );
        let mut bounds = [0; 12];
        for (i, &layer) in gqa.iter().enumerate() {
            bounds[i + 1] = selected.partition_point(|&id| id < layer);
        }
        bounds[11] = selected.len();
        Ok(Self {
            first,
            end,
            bounds,
            selected: selected.to_vec(),
        })
    }

    fn layers(&self, index: usize) -> Range<usize> {
        if index < self.first {
            return 0..self.bounds[11];
        }
        let segment = if index == self.end {
            10
        } else {
            (index - self.first) % 11
        };
        self.bounds[segment]..self.bounds[segment + 1]
    }
}

// Keep logical program IDs stable while adding one command buffer per
// streamed layer. Replay never runs a routed FFN.
fn split_programs(
    ops: &[Op],
    starts: &mut Vec<usize>,
    tensors: &[[Slot; 3]],
    rebuild: Option<usize>,
    sparse: Option<&SparseLayout>,
) -> Result<Vec<(usize, Range<usize>)>> {
    let old = std::mem::take(starts);
    if let Some(layout) = sparse {
        ensure!(
            layout.bounds[11] == tensors.len()
                && layout.end <= old.len()
                && rebuild.is_some_and(|ix| ix < layout.first),
            "invalid sparse stream source programs"
        );
    }
    let mut programs = Vec::with_capacity(old.len());
    for (index, &begin) in old.iter().enumerate() {
        let end = old.get(index + 1).copied().unwrap_or(ops.len());
        ensure!(begin < end && end <= ops.len());
        let layers = if rebuild == Some(index) {
            0..0
        } else {
            sparse.map_or(0..tensors.len(), |layout| layout.layers(index))
        };
        let physical = starts.len();
        programs.push((physical, layers.clone()));
        starts.push(begin);
        let mut cursor = begin;
        for &[gate, _, _] in &tensors[layers.clone()] {
            let first = (cursor..end)
                .find(|&j| ops[j].inputs.first() == Some(&gate))
                .context("missing MoE gate")?;
            ensure!(first > cursor);
            let cut = if matches!(ops[first - 1].kernel, "moe_route_pairs" | "iq_quad_routes") {
                first - 1
            } else {
                first
            };
            ensure!(
                cut > cursor
                    && matches!(
                        ops[cut - 1].kernel,
                        "block_top8_shared"
                            | "block_top8"
                            | "shared_top8"
                            | "block_top8_shared_multi"
                            | "regs1024_top8"
                    ),
                "unexpected routing op before program {index} gate at {first}"
            );
            starts.push(cut);
            cursor = first + 1;
        }
        if sparse.is_some() {
            // Validate before replacing streamed layers' weight slots
            // with aliases of the first. A misplaced read would see stale
            // or overwritten weights even if every gate itself were found.
            for (layer, weights) in tensors.iter().enumerate() {
                let active = layers.contains(&layer);
                let local = layer.saturating_sub(layers.start);
                let mut seen = [false; 3];
                for (j, op) in ops[begin..end].iter().enumerate() {
                    for (k, slot) in weights.iter().enumerate() {
                        if op.inputs.contains(slot) {
                            let i = begin + j;
                            ensure!(
                                active
                                    && i >= starts[physical + local + 1]
                                    && i < starts.get(physical + local + 2).copied().unwrap_or(end),
                                "stream input outside its layer in program {index}"
                            );
                            seen[k] = true;
                        }
                    }
                }
                ensure!(
                    seen == [active; 3],
                    "incomplete streamed FFN in program {index}"
                );
            }
        }
    }
    Ok(programs)
}

impl Stream {
    pub(super) fn plan(
        p: &mut Plan,
        m: &Qwen4Exec,
        selected: &[usize],
        width: usize,
        starts: &mut Vec<usize>,
        rebuild: Option<usize>,
        sparse: Option<&SparseLayout>,
    ) -> Result<Self> {
        let split = crate::device::split225();
        let n = selected.len();
        validate_selection(selected, split)?;
        ensure!((1..=16).contains(&width));
        if let Some(layout) = sparse {
            ensure!(
                layout.selected.as_slice() == selected && width == 16,
                "stream placement differs from QSA cuts"
            );
            ensure!(n >= 2 && (split || n <= crate::device::sparse_stream_limit()));
        } else {
            ensure!(!split && (1..=12).contains(&n));
        }
        let capacity = 8 * width;
        let mut layers = vec![];
        let mut banks = Vec::with_capacity(if split { n } else { 1 });
        let mut weights = [Slot::NONE; 3];
        let mut matrices = vec![];
        let mut replacements = HashMap::new();
        for (ordinal, &i) in selected.iter().enumerate() {
            let f = &m.layers.get(i).context("unknown MoE layer")?.ffn;
            let tensors = [&f.gate_exps, &f.up_exps, &f.down_exps].map(|t| t.info.clone());
            let mut bytes = 0;
            let mut slots = [Slot::NONE; 3];
            for (k, t) in tensors.iter().enumerate() {
                let j = p
                    .resources
                    .iter()
                    .position(|s| matches!(s,Source::Weight(name) if name == &t.name))
                    .context("unbound expert tensor")?;
                let unit = usize::try_from(t.n_bytes)? / 256;
                ensure!(unit > 0 && unit.is_multiple_of(4) && unit as u64 * 256 == t.n_bytes);
                ensure!(sparse.is_none() || unit == [544, 544, 576][k] * 1024);
                bytes += unit;
                if split {
                    p.resources[j] = Source::ExpertBank(ordinal, capacity * (unit / 4));
                } else if ordinal == 0 {
                    weights[k] = Slot(j);
                    p.resources[j] = Source::State(capacity * (unit / 4));
                } else {
                    ensure!(
                        matches!(p.resources[weights[k].0], Source::State(len) if len == capacity*(unit/4))
                    );
                    replacements.insert(Slot(j), weights[k]);
                    p.resources[j] = Source::Scratch(1);
                }
                slots[k] = Slot(j);
            }
            matrices.push(slots);
            ensure!(bytes * 8 == 13 << 20);
            if split || ordinal == 0 {
                banks.push(Bank::new(slots, capacity, split)?);
            }
            layers.push(Layer {
                index: i,
                routes: *p
                    .states
                    .get(&StateKey::Routes(i))
                    .context("unbound expert routes")?,
                tensors,
            });
        }
        let programs = split_programs(&p.ops, starts, &matrices, rebuild, sparse)?;
        if !split {
            for op in &mut p.ops {
                for slot in &mut op.inputs {
                    if let Some(w) = replacements.get(slot) {
                        *slot = *w;
                    }
                }
            }
        }
        #[cfg(windows)]
        let reader = direct226::Reads::new(&m.g, &layers)?;
        Ok(Self {
            file: m.g.clone(),
            #[cfg(windows)]
            predict: predict231::Prediction::requested(split && reader.is_some(), n)?,
            #[cfg(windows)]
            reader,
            layers,
            banks,
            capacity,
            programs,
            misses: 0,
            hits: 0,
            copy_s: 0.,
            segments: sparse.map(|s| std::array::from_fn(|i| s.bounds[i + 1] - s.bounds[i])),
            layer_calls: [0; LONG_STREAM_MAX],
            layer_routes: [0; LONG_STREAM_MAX],
            layer_misses: [0; LONG_STREAM_MAX],
            trim_layers: 0,
            trim_stripes: 0,
        })
    }

    pub(super) fn preloader(&mut self) -> Option<&mut dyn crate::gpu::sequence::Preload> {
        #[cfg(windows)]
        if self.predict.is_some() {
            return Some(self);
        }
        None
    }

    pub(super) fn reset_stats(&mut self) {
        #[cfg(windows)]
        if let Some(io) = self.reader.as_mut() {
            io.reset();
        }
        self.misses = 0;
        self.hits = 0;
        self.copy_s = 0.;
        self.trim_layers = 0;
        self.trim_stripes = 0;
        self.layer_calls.fill(0);
        self.layer_routes.fill(0);
        self.layer_misses.fill(0);
        for trial in self.banks.iter_mut().filter_map(|b| b.trial.as_mut()) {
            trial.reset();
        }
    }
    pub(super) fn metrics(&self) -> serde_json::Value {
        let mut m = serde_json::json!({"layers":self.layers.len(),"slots":self.capacity,"misses":self.misses,"hits":self.hits,
                           "copy_s":self.copy_s,"copy_bytes":self.misses*(13<<17)});
        if let Some(segments) = self.segments {
            let n = self.layers.len();
            m["sparse"] = true.into();
            m["segment_layers"] = serde_json::json!(segments);
            m["layer_calls"] = serde_json::json!(&self.layer_calls[..n]);
            m["layer_routes"] = serde_json::json!(&self.layer_routes[..n]);
            m["layer_misses"] = serde_json::json!(&self.layer_misses[..n]);
            let pool = self.banks.len() * self.capacity * 13 / 8;
            m["saved_weight_mib"] = (416 * n - pool).into();
            m["trim_layers"] = self.trim_layers.into();
            m["trim_stripes"] = self.trim_stripes.into();
            m["pool_mib"] = pool.into();
            if self.banks.len() > 1 {
                m["placement225"] = self
                    .layers
                    .iter()
                    .map(|l| l.index)
                    .collect::<Vec<_>>()
                    .into();
                m["banks198"] = self.banks.len().into();
                m["total_slots198"] = (self.capacity * self.banks.len()).into();
                if let Some(stats) =
                    heat::Trial::totals(self.banks.iter().filter_map(|b| b.trial.as_ref()))
                {
                    m["experiment190"] = stats;
                }
            }
        }
        #[cfg(windows)]
        if let Some(io) = self.reader.as_ref() {
            m["io226"] = io.stats();
        }
        #[cfg(windows)]
        if let Some(p) = self.predict.as_ref() {
            m["predict231"] = p.metrics();
        }
        m
    }

    #[cfg(windows)]
    pub(super) fn trim_sources(&mut self) {
        for layer in &self.layers {
            for tensor in &layer.tensors {
                crate::device::release_file_pages(self.file.tensor_data(tensor));
            }
        }
        self.trim_layers += self.layers.len() as u64;
    }

    fn submit(&mut self, seq: &mut Sequence, gpu: &Gpu, index: usize, rows: usize) -> Result<()> {
        let (first, layers) = self
            .programs
            .get(index)
            .cloned()
            .context("missing stream program")?;
        ensure!(rows > 0 && rows * 8 <= self.capacity);
        seq.run_at(gpu, first)?;
        if layers.is_empty() {
            return Ok(());
        }
        let positions: Vec<usize> = (0..rows)
            .flat_map(|r| (0..8).map(move |j| r * 64 + 2 * j))
            .collect();
        let split = self.banks.len() > 1;
        for (i, ordinal) in layers.enumerate() {
            let layer = &self.layers[ordinal];
            let bank = &mut self.banks[if split { ordinal } else { 0 }];
            let tic = Instant::now();
            let routes = seq.state(layer.routes);
            ensure!(routes.len() > positions[positions.len() - 1]);
            let ids: Vec<usize> = positions
                .iter()
                .map(|&j| routes[j].to_bits() as usize)
                .collect();
            let mapped = bank.map(layer.index, &ids)?;
            ensure!(
                mapped.len() == ids.len() && mapped.iter().all(|&(slot, _)| slot < self.capacity),
                "invalid expert slot"
            );
            let misses = mapped.iter().filter(|x| x.1).count();
            #[cfg(windows)]
            if let Some(p) = self.predict.as_mut() {
                p.observe(ordinal, &ids, &mapped)?;
            }
            self.layer_calls[ordinal] += 1;
            self.layer_routes[ordinal] += ids.len() as u64;
            self.layer_misses[ordinal] += misses as u64;
            self.misses += misses as u64;
            self.hits += (ids.len() - misses) as u64;
            for (&j, &(slot, _)) in positions.iter().zip(&mapped) {
                routes[j] = f32::from_bits(slot as u32);
            }
            if misses > 0 {
                let mut sources = [None; 128];
                for (&id, &(dest, upload)) in ids.iter().zip(&mapped) {
                    if upload {
                        ensure!(sources[dest].is_none(), "duplicate expert upload");
                        sources[dest] = Some(id);
                    }
                }
                // Low RAM: never allocate a staging copy or fault in an
                // entire 208 MiB tile before the first page release hint.
                #[cfg(windows)]
                let striped = self.segments.is_some()
                    && (split || self.layers.len() > 2)
                    && trim_for_bank(split, 2, crate::device::available_mib());
                #[cfg(not(windows))]
                let striped = false;
                let copy_start = Instant::now();
                let mut trim_s = 0.0;
                #[cfg(windows)]
                let fast = if let Some(io) = self.reader.as_mut() {
                    io.upload(
                        ordinal,
                        seq.expert_targets(bank.weights)?,
                        &sources[..self.capacity],
                        misses,
                    )?
                } else {
                    false
                };
                #[cfg(not(windows))]
                let fast = false;
                if !fast {
                    for (tensor, slot) in layer.tensors.iter().zip(bank.weights) {
                        let src = self.file.tensor_data(tensor);
                        let unit = src.len() / 256;
                        let dst = seq.state(slot);
                        ensure!(size_of_val(dst) == unit * self.capacity);
                        // SAFETY: all bit patterns are valid for f32. We keep
                        // the byte view exclusive and end it before submission.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                dst.as_mut_ptr().cast::<u8>(),
                                size_of_val(dst),
                            )
                        };
                        self.trim_stripes += copy_units(dst, src, &sources, striped, |_window| {
                            #[cfg(windows)]
                            {
                                let tic = Instant::now();
                                crate::device::release_file_pages(_window);
                                trim_s += tic.elapsed().as_secs_f64();
                            }
                        });
                    }
                }
                if let Some(t) = &mut bank.trial {
                    t.read_s += (copy_start.elapsed().as_secs_f64() - trim_s).max(0.);
                }
                #[cfg(windows)]
                {
                    let free = crate::device::available_mib();
                    let release = striped
                        || trim_for_bank(
                            split,
                            self.segments.map_or(0, |_| self.layers.len()),
                            free,
                        );
                    if !fast && release {
                        if !striped {
                            let tic = Instant::now();
                            for tensor in &layer.tensors {
                                crate::device::release_file_pages(self.file.tensor_data(tensor));
                            }
                            trim_s += tic.elapsed().as_secs_f64();
                        }
                        self.trim_layers += 1;
                    }
                    if let Some(t) = &mut bank.trial {
                        t.reclaim_s += trim_s;
                        t.reclaim_calls += u64::from(!fast && release);
                        if let Some(available) = free {
                            t.low_mib = t.low_mib.min(available);
                        }
                    }
                }
            }
            self.copy_s += tic.elapsed().as_secs_f64();
            // The previous fence has completed. The next program starts
            // with a HOST_WRITE barrier and finishes before arena reuse.
            seq.run_at(gpu, first + i + 1)?;
            let routes = seq.state(layer.routes);
            for (&j, id) in positions.iter().zip(ids) {
                routes[j] = f32::from_bits(id as u32);
            }
        }
        Ok(())
    }
}

// Copy only cache misses, directly to disjoint mapped arena slots. In
// striped mode each Rayon join completes before suggesting release of
// the source window (32 * 576 KiB = 18 MiB at most). Windows can still
// keep file-backed pages cached. No KV or arena pages are trimmed.
fn copy_units(
    dst: &mut [u8],
    src: &[u8],
    sources: &[Option<usize>],
    striped: bool,
    mut release: impl FnMut(&[u8]),
) -> u64 {
    let unit = src.len() / 256;
    let stripe = if striped { 32 } else { 256 };
    let mut count = 0;
    for (part, window) in src.chunks_exact(unit * stripe).enumerate() {
        let start = part * stripe;
        let range = start..start + stripe;
        if striped && !sources.iter().flatten().any(|id| range.contains(id)) {
            continue;
        }
        dst.par_chunks_exact_mut(unit)
            .enumerate()
            .for_each(|(dest, out)| {
                if let Some(id) = sources[dest]
                    && range.contains(&id)
                {
                    let j = (id - start) * unit;
                    out.copy_from_slice(&window[j..j + unit]);
                }
            });
        if striped {
            release(window);
            count += 1;
        }
    }
    count
}

#[cfg(any(windows, test))]
fn trim_for_bank(split: bool, layers: usize, free_mib: Option<u64>) -> bool {
    if split {
        // The resident banks are already charged to the GPU. Reserving
        // their entire size again would evict the GGUF even at high RAM.
        free_mib.is_none_or(|free| free < 1936)
    } else {
        trim_needed(layers, free_mib)
    }
}

#[cfg(any(windows, test))]
fn trim_needed(sparse_layers: usize, free_mib: Option<u64>) -> bool {
    // Leave room for all streamed layers' file-backed source pages on top
    // of the long-context floor and the pre-existing 96 MiB margin.
    // The caller checks actual free RAM again before every sparse tile.
    let reserve = if sparse_layers != 0 {
        1536 + sparse_layers as u64 * 208 + 96
    } else {
        1120 + 208 + 96
    };
    free_mib.is_none_or(|available| available < reserve)
}

pub(super) fn run(
    streaming: &mut Option<Stream>,
    seq: &mut Sequence,
    gpu: &Gpu,
    index: usize,
    rows: usize,
) -> Result<()> {
    if let Some(s) = streaming {
        s.submit(seq, gpu, index, rows)
    } else {
        seq.run_at(gpu, index)
    }
}

impl Decoder {
    pub(super) fn run_program(&mut self, gpu: &Gpu, index: usize, rows: usize) -> Result<()> {
        run(&mut self.streaming, &mut self.seq, gpu, index, rows)
    }
}

#[test]
fn sparse_stream_splits_at_real_gqa_layers_and_preserves_replay_and_tail() -> Result<()> {
    let gqa = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
    let tail = 3 + 9 * 11;
    for n in 2..=LONG_STREAM_MAX {
        let selected: Vec<_> = (0..n).collect();
        let mut p = Plan::default();
        let weights: Vec<_> = (0..n)
            .map(|i| [Slot(i * 3 + 1), Slot(i * 3 + 2), Slot(i * 3 + 3)])
            .collect();
        let mut starts = Vec::new();
        // Two dense programs, replay, nine widths of eleven sparse
        // segments and an optional terminal segment without the head.
        let expected = |ix: usize| {
            if ix < 2 {
                0..n
            } else if ix == 2 || ix == tail {
                n..n
            } else {
                let seg: usize = (ix - 3) % 11;
                let low = (seg * 4).saturating_sub(1);
                n.min(low)..n.min(seg * 4 + 3)
            }
        };
        for index in 0..=tail {
            starts.push(p.ops.len());
            if index == 2 {
                p.op("gdn_step_compact1024", [64, 1, 1], &[], &[0]);
            } else if expected(index).is_empty() {
                p.op("other", [8, 1, 1], &[Slot(200)], &[]);
            } else {
                for &[gate, up, down] in &weights[expected(index)] {
                    let router = if index == 0 {
                        "block_top8_shared"
                    } else {
                        "regs1024_top8"
                    };
                    p.op(router, [9, 1, 1], &[Slot(200)], &[]);
                    if index == 1 {
                        p.op("iq_quad_routes", [16, 1, 1], &[Slot(200)], &[16]);
                    }
                    p.op("local1024_pair_gate", [8, 128, 1], &[gate, up], &[16]);
                    p.op("codes_pair_down", [16, 32, 1], &[down], &[]);
                }
            }
        }
        let original = starts.clone();
        let layout = SparseLayout::layout(3, &gqa, &selected, Some(tail), tail + 1)?;
        let programs = split_programs(&p.ops, &mut starts, &weights, Some(2), Some(&layout))?;
        assert_eq!(programs.len(), original.len());
        assert_eq!(starts.len(), original.len() + n * (2 + 9));
        assert!(starts.windows(2).all(|w| w[0] < w[1]));
        for (ix, (first, layers)) in programs.iter().cloned().enumerate() {
            assert_eq!(starts[first], original[ix]);
            assert!(layers.clone().eq(expected(ix)));
            for (j, global) in layers.enumerate() {
                let cut = starts[first + j + 1];
                assert!(p.ops[cut - 1].kernel.ends_with("top8") || ix == 0);
                if ix == 1 {
                    assert_eq!(p.ops[cut].kernel, "iq_quad_routes");
                }
                let gate = &p.ops[cut + usize::from(ix == 1)];
                assert_eq!(gate.kernel, "local1024_pair_gate");
                assert_eq!(gate.inputs[0], weights[global][0]);
            }
        }
        // No other program, layer or replay may read an aliased slot.
        for i in [original[2], original[4], original[tail], original[0] + 5] {
            let mut bad = p.ops.clone();
            bad[i].inputs.push(weights[0][2]);
            let mut split = original.clone();
            assert!(split_programs(&bad, &mut split, &weights, Some(2), Some(&layout)).is_err());
        }
        let mut bad = p.ops.clone();
        bad[original[3 + 8 * 11]].kernel = "missing_top8";
        assert!(
            split_programs(
                &bad,
                &mut original.clone(),
                &weights,
                Some(2),
                Some(&layout)
            )
            .is_err()
        );
        let no_tail = SparseLayout::layout(3, &gqa, &selected, None, tail)?;
        let mut short = original[..tail].to_vec();
        let short_programs = split_programs(
            &p.ops[..original[tail]],
            &mut short,
            &weights,
            Some(2),
            Some(&no_tail),
        )?;
        assert_eq!(short_programs, programs[..tail]);
        // Legacy streams have only dense programs and the optional replay.
        let mut old = original[..3].to_vec();
        let legacy = split_programs(&p.ops[..original[3]], &mut old, &weights, Some(2), None)?;
        assert_eq!(legacy, [(0, 0..n), (n + 1, 0..n), (2 * n + 2, 0..0)]);
    }
    let ids: Vec<_> = (0..=LONG_STREAM_MAX).collect();
    assert_eq!(
        SparseLayout::new(3, &gqa, &ids[..9], None, tail).is_ok(),
        crate::device::split225() || crate::device::sparse_stream_limit() >= 9
    );
    assert!(SparseLayout::layout(3, &gqa, &ids, None, tail).is_err());
    assert!(SparseLayout::new(3, &gqa, &ids[..8], Some(tail - 1), tail + 1).is_err());
    assert!(SparseLayout::new(3, &[3; 10], &ids[..8], None, tail).is_err());
    Ok(())
}

#[test]
fn sparse225_noncontiguous_cuts_include_the_terminal_ffn() -> Result<()> {
    let gqa = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
    let selected = [1, 3, 6, 7, 12, 22, 23, 31, 32, 35, 38, 39];
    let bounds = [0, 1, 3, 4, 5, 5, 6, 7, 7, 9, 11, 12];
    let end = 3 + 9 * 11;
    let plan = SparseLayout::layout(3, &gqa, &selected, Some(end), end + 1)?;
    assert_eq!(plan.bounds, bounds);
    assert_eq!(plan.layers(end), 11..12);
    let weights: Vec<_> = selected
        .iter()
        .map(|i| [Slot(3 * i), Slot(3 * i + 1), Slot(3 * i + 2)])
        .collect();
    let mut p = Plan::default();
    let mut starts = vec![];
    for ix in 0..=end {
        starts.push(p.ops.len());
        p.op("segment", [1, 1, 1], &[], &[]);
        let range = match ix {
            0 | 1 => 0..selected.len(),
            2 => 0..0,
            _ if ix == end => 11..12,
            _ => {
                let s = (ix - 3) % 11;
                bounds[s]..bounds[s + 1]
            }
        };
        for &[gate, up, down] in &weights[range] {
            p.op("regs1024_top8", [1, 1, 1], &[], &[]);
            p.op("local1024_pair_gate", [1, 1, 1], &[gate, up], &[]);
            p.op("codes_pair_down", [1, 1, 1], &[down], &[]);
        }
    }
    let split = split_programs(&p.ops, &mut starts, &weights, Some(2), Some(&plan))?;
    assert_eq!(starts.len(), split.len() + 11 * selected.len() + 1);
    assert_eq!(split[end].1, 11..12);
    assert!(validate_selection(&selected, false).is_err());
    for bad in [&[][..], &[0, 0], &[7, 6], &[39, 40]] {
        assert!(validate_selection(bad, true).is_err());
    }
    Ok(())
}

#[test]
fn private225_banks_hold_distinct_experts_across_all_39_layers() -> Result<()> {
    let mut banks: Vec<_> = (0..39)
        .map(|_| Bank {
            weights: [Slot::NONE; 3],
            cache: Cache::new(128),
            trial: Some(heat::Trial::new(128, 1, true)),
        })
        .collect();
    let mut contents = [[None; 128]; 39];
    for pass in 0..3 {
        for (ordinal, bank) in banks.iter_mut().enumerate() {
            let layer = ordinal + usize::from(ordinal >= 14);
            let ids: Vec<_> = (0..128).map(|j| (j * 17 + layer) % 256).collect();
            let routes = bank.map(layer, &ids)?;
            assert_eq!(
                routes.iter().filter(|x| x.1).count(),
                if pass == 0 { 128 } else { 0 }
            );
            for (&id, &(slot, miss)) in ids.iter().zip(&routes) {
                if miss {
                    contents[ordinal][slot] = Some((layer, id));
                }
                assert_eq!(contents[ordinal][slot], Some((layer, id)));
            }
            if pass == 1 {
                bank.trial.as_mut().unwrap().reset();
            }
        }
    }
    let stats = heat::Trial::totals(banks.iter().filter_map(|b| b.trial.as_ref())).unwrap();
    assert_eq!(stats["batches"], 39);
    assert_eq!(stats["heat_misses"], 0);
    assert_eq!(stats["lru_misses"], 0);
    for n in [3, 27, 39] {
        assert!(trim_for_bank(true, n, None));
        assert!(trim_for_bank(true, n, Some(1935)));
        assert!(!trim_for_bank(true, n, Some(1936)));
        assert!(!trim_for_bank(true, n, Some(3500)));
    }
    Ok(())
}

#[test]
fn sparse_stream_striped_copies_match_direct_slots_across_layers() -> Result<()> {
    let mut cache = Cache::new(128);
    let mut direct = vec![0xff; 128 * 4];
    let mut striped = direct.clone();
    for layer in [0, 3, 7, 7, 0] {
        let src: Vec<_> = (0..256_u32)
            .flat_map(|id| (layer as u32 * 256 + id).to_le_bytes())
            .collect();
        let ids: Vec<_> = (0..128).map(|i| (255 + i * 7) % 256).collect();
        let mapped = cache.map(layer, &ids)?;
        let mut sources = [None; 128];
        for (&id, &(slot, upload)) in ids.iter().zip(&mapped) {
            if upload {
                sources[slot] = Some(id);
            }
        }
        let windows = copy_units(&mut striped, &src, &sources, true, |w| {
            assert_eq!(w.len(), 32 * 4)
        });
        assert_eq!(
            windows,
            if sources.iter().any(Option::is_some) {
                8
            } else {
                0
            }
        );
        assert_eq!(
            copy_units(&mut direct, &src, &sources, false, |_| panic!()),
            0
        );
        assert_eq!(striped, direct);
        for (&id, &(slot, _)) in ids.iter().zip(&mapped) {
            assert_eq!(striped[slot * 4..slot * 4 + 4], src[id * 4..id * 4 + 4]);
        }
    }
    let mut sources = [None; 128];
    sources[127] = Some(255);
    let mut expected = striped.clone();
    expected[127 * 4..].fill(14);
    assert_eq!(
        copy_units(&mut striped, &[14; 1024], &sources, true, |_| {}),
        1
    );
    assert_eq!(striped, expected);
    Ok(())
}

#[test]
fn sparse_stream_trims_file_pages_before_reaching_the_long_context_floor() {
    for n in 2..=LONG_STREAM_MAX {
        let reserve = 1536 + n as u64 * 208 + 96;
        assert!(trim_needed(n, None));
        assert!(trim_needed(n, Some(1584)));
        assert!(trim_needed(n, Some(reserve - 1)));
        assert!(!trim_needed(n, Some(reserve)));
    }
    assert!(trim_needed(0, Some(1423)));
    assert!(!trim_needed(0, Some(1424)));
}
