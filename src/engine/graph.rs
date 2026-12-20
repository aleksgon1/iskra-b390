//! One GPU submission for a consecutive suffix of resident decoder layers.
//! Import recurrent state once before generation. At handoff, append only
//! newly produced KV rows and rebuild the just-completed QSA index blocks.
use super::*;
use crate::gpu::{
    Format, Gpu,
    sequence::{Op, Resource, Sequence, Slot},
};
use anyhow::{Context, Result, ensure};
use ocak_gguf::GgmlType;
use std::collections::HashMap;
use std::time::Instant;
mod bf_router;
mod block;
mod gdn;
mod gqa;
mod ple;
mod prompt;
mod recent;
mod screen;
pub(super) mod screen_pack;
mod short;
mod sparse;
mod sparse_attention;
mod stream;
mod stream_cache;
#[cfg(test)]
mod tests;
mod tiles;
mod traffic;
mod tuned;
mod verify;
mod wide;

const LIMIT: usize = 2048;
const PLE_SLOTS: usize = 16;
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum StateKey {
    Pos,
    Res,
    Hidden,
    Logits,
    Choice,
    Routes(usize),
    Conv(usize),
    Ssm(usize),
    K(usize),
    V(usize),
    Idx(usize),
    Tx,
    PleInput,
    PleHistory,
}

enum Source {
    Weight(String),
    PackedRouter(Vec<u8>),
    PackedScreen(Vec<u8>),
    View(Slot, usize, usize),
    Constant(Vec<f32>),
    Scratch(usize),
    State(usize),
    ExpertBank(usize, usize),
}
#[derive(Default)]
struct Plan {
    upper_tile: Vec<Slot>,
    fused: bool,
    compact: bool,
    resources: Vec<Source>,
    temps: HashMap<&'static str, Slot>,
    states: HashMap<StateKey, Slot>,
    ops: Vec<Op>,
}
impl Plan {
    // Apply the weight layout after all width, prefill and control programs
    // have been cloned. Fail closed if a future kernel binds these weights
    // but does not have a matching implementation.
    fn bind_aligned_experts(&mut self) -> Result<()> {
        let is_packed = |s: Slot| {
            matches!(self.resources.get(s.0), Some(Source::Weight(name))
                if name.ends_with(".ffn_gate_exps.weight") || name.ends_with(".ffn_up_exps.weight"))
        };
        let mut bound = 0;
        for op in &mut self.ops {
            if !op.inputs.iter().copied().any(is_packed) {
                continue;
            }
            ensure!(op.inputs.len() >= 2 && is_packed(op.inputs[0]) && is_packed(op.inputs[1]));
            op.kernel = match op.kernel {
                "moe_gate" => "moe_gate_aligned",
                "moe_gate_multi" => "moe_gate_multi_aligned",
                "moe_gate_grouped" => "moe_gate_grouped_aligned",
                other => anyhow::bail!("unsupported aligned IQ4_XS kernel {other}"),
            };
            bound += 1;
        }
        ensure!(bound >= 40, "incomplete aligned IQ4_XS graph");
        Ok(())
    }

    fn add(&mut self, src: Source) -> Slot {
        let s = Slot(self.resources.len());
        self.resources.push(src);
        s
    }
    fn state(&mut self, key: StateKey, n: usize) -> Slot {
        if let Some(&s) = self.states.get(&key) {
            assert!(matches!(self.resources[s.0],Source::State(m) if m==n));
            return s;
        }
        let s = self.add(Source::State(n));
        self.states.insert(key, s);
        s
    }
    fn temp(&mut self, name: &'static str, n: usize) -> Slot {
        if let Some(&s) = self.temps.get(name) {
            assert!(matches!(self.resources[s.0],Source::Scratch(m) if m==n));
            return s;
        }
        let s = self.add(Source::Scratch(n));
        self.temps.insert(name, s);
        s
    }
    fn constant(&mut self, data: &[f32]) -> Slot {
        self.add(Source::Constant(data.to_vec()))
    }
    fn weight(&mut self, m: &Mat) -> Slot {
        self.add(Source::Weight(m.info.name.clone()))
    }
    fn len(&self, s: Slot) -> usize {
        match &self.resources[s.0] {
            Source::State(n) | Source::Scratch(n) => *n,
            Source::Constant(x) => x.len(),
            _ => 0,
        }
    }
    fn mv(&mut self, m: &Mat, x: Slot, y: Slot) {
        assert!(self.len(x) >= m.k() && self.len(y) >= m.rows() && m.k() % 4 == 0);
        let w = self.weight(m);
        let (name, fmt) = match m.info.ty {
            GgmlType::BF16 => ("plain_mv", 5),
            GgmlType::F16 => ("plain_mv", 6),
            GgmlType::F32 => ("plain_mv", 7),
            ty => (
                "main",
                Format::try_from(ty).expect("validated decoder weight") as u32,
            ),
        };
        let rows = m.rows() as u32;
        self.op(
            name,
            [rows.div_ceil(8), 1, 1],
            &[w, x, y],
            &[0, rows, m.k() as u32, fmt],
        );
    }
    fn op(&mut self, kernel: &'static str, groups: [u32; 3], inputs: &[Slot], push: &[u32]) {
        self.ops.push(Op {
            kernel,
            groups,
            inputs: inputs.to_owned(),
            push: push.to_owned(),
        })
    }
    fn compile(
        &self,
        m: &Qwen4Exec,
        off: &Offload,
        starts: &[usize],
        preload: Option<&mut dyn crate::gpu::sequence::Preload>,
    ) -> Result<Sequence> {
        let resources = self
            .resources
            .iter()
            .map(|r| {
                Ok(match r {
                    Source::View(base, offset, n) => Resource::View(*base, *offset, *n),
                    Source::Weight(name) => {
                        if let Some(w) = off.resident(name) {
                            Resource::Matrix(w)
                        } else {
                            let info = m.g.tensor(name).context("missing matrix")?;
                            ensure!(info.n_bytes <= 40 << 20, "Нет места для {name} в графе");
                            Resource::Bytes(m.g.tensor_data(info))
                        }
                    }
                    Source::Constant(x) => Resource::Floats(x),
                    Source::PackedRouter(x) | Source::PackedScreen(x) => Resource::Bytes(x),
                    Source::Scratch(n) => Resource::Scratch(*n),
                    Source::State(n) => Resource::State(*n),
                    Source::ExpertBank(index, n) => Resource::ExpertBank(*index, *n),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Sequence::record_with_preload(&off.device, resources, &self.ops, starts, preload)
    }
}
pub(crate) struct Decoder {
    pub(super) first: usize,
    pub(crate) enabled: bool,
    sparse: Option<sparse::Sparse>,
    screen: Option<screen::Screen>,
    tiles: Option<tiles::Tiles>,
    tuned: Option<tuned::Tuned>,
    wide_experts: Option<wide::Wide>,
    sparse_active: bool,
    start: usize,
    states: HashMap<StateKey, Slot>,
    seq: Sequence,
    streaming: Option<stream::Stream>,
    sync_s: f64,
    committed: usize,
    pub(super) max_n: usize,
    histogram: Vec<u64>,
    batch_embed: bool,
    verify_prep_s: f64,
    prefill_prep_s: f64,
    width_seconds: Vec<f64>,
    prompt_width_seconds: Vec<f64>,
    prompt_histogram: Vec<u64>,
    pair_pass: bool,
    iq_aligned: bool,
    dispatches: Vec<usize>,
    dense_bytes: u64,
    bf_router_layers: usize,
    expert_bytes: u64,
    traffic: Option<traffic::Traffic>,
    wide: String,
    xmx_threshold: usize,
    grouped: bool,
    quad_gate: bool,
    prepared_routes: bool,
    fused_route_widths: u32,
    wide_down: bool,
    adjacent_hc: bool,
    quad_min: u32,
    shared: String,
    ab: String,
    short_kernels: String,
    comparison_base: String,
    short_dispatches: usize,
    contrast_seconds: Vec<f64>,
    contrast_calls: Vec<u64>,
    reverse_control: bool,
    pub(super) staged_trial: Option<bool>,
    pub(super) hints_trial: Option<bool>,
    pub(super) fast_trial: Option<bool>,
    pub(super) cache_trial: Option<bool>,
    pub(super) head_trial: Option<bool>,
    row_trial: Option<bool>,
    comparison: Option<Vec<(usize, Vec<u32>, usize, bool, f64)>>,
    recent: Option<recent::Recent>,
    prompt: prompt::Programs,
    skipped_heads: u64,
    skipped_prompt_rows: u64,
    rebuild_program: Option<usize>,
    rebuild_count: u64,
    rebuild_s: f64,
    choice: Option<u32>,
}

impl Decoder {
    pub fn new(m: &Qwen4Exec, off: &Offload, mtp: usize) -> Result<Self> {
        let first = off.suffix_start();
        ensure!(
            first < 40,
            "Для графа нужен хотя бы один слой экспертов на GPU. Увеличьте --gpu-mib."
        );
        ensure!(
            m.layers.len() == 40
                && m.n_embd == 2048
                && m.hc == 4
                && m.n_expert == 256
                && m.n_used == 8
                && m.idx_top_k == LIMIT
                && m.eps == 1e-6
        );
        let mut p = Plan::default();
        p.fused = std::env::var_os("ISKRA_UNFUSED").is_none();
        p.compact = Offload::compact(mtp + 1);
        p.state(StateKey::Pos, 1);
        let res = p.state(StateKey::Res, 8192);
        let hidden = p.state(StateKey::Hidden, 2048);
        let logits = p.state(StateKey::Logits, m.logits.len());
        let mixed = p.temp("mixed", 2048);
        let inject = p.temp("inject", 4);
        let out = p.temp("block_out", 2048);
        let trace_routes = std::env::var_os("ISKRA_ROUTES").is_some_and(|v| v == "1");
        let streamed = off.streamed225();
        ensure!(
            streamed.len() == off.stream_layers
                && streamed.windows(2).all(|x| x[0] < x[1])
                && streamed.iter().all(|&k| k < 40)
        );
        for il in first..40 {
            let l = &m.layers[il];
            if l.ple.is_some() {
                ple::apply(&mut p, m, il, res)?;
            }
            block::hc(&mut p, &l.hc_attn, res, mixed, inject)?;
            match &l.mixer {
                Mixer::Linear { .. } => gdn::linear(&mut p, m, il, mixed, out)?,
                Mixer::Full { .. } => gqa::full(&mut p, m, il, mixed, out)?,
            }
            block::combine(&mut p, res, out, inject)?;
            block::hc(&mut p, &l.hc_ffn, res, mixed, inject)?;
            block::ffn(
                &mut p,
                &l.ffn,
                mixed,
                out,
                (trace_routes || streamed.contains(&il)).then_some(il),
            )?;
            block::combine(&mut p, res, out, inject)?;
        }
        block::hc(&mut p, &m.head, res, hidden, Slot::NONE)?;
        p.mv(&m.output, hidden, logits);
        if std::env::var_os("ISKRA_GPU_ARGMAX").is_none_or(|v| v == "1") {
            ensure!(m.output.rows() == 248320 && m.logits.len() == 248320);
            let scratch = p.temp("argmax_tiles", 1024);
            let ids = p.state(StateKey::Choice, 1);
            p.op("argmax_tiles", [485, 1, 1], &[logits, scratch], &[]);
            p.op("argmax_merge", [1, 1, 1], &[scratch, ids], &[]);
        }
        let max_n = if mtp == 0 {
            1
        } else {
            ensure!(
                first == 0 && (mtp <= 7 || (mtp == 15 && p.compact)),
                "Граф MTP требует размещения всех 40 слоёв. Для коротких запросов можно указать --ctx 8192."
            );
            Offload::graph_width(mtp + 1)
        };
        let mut dense_bytes = 0;
        let mut expert_bytes = 0;
        // Logical matrix payload for one row, excluding the draft, cache,
        // scratch and embedding lookups. Not a DRAM transaction counter.
        for resource in &p.resources {
            if let Source::Weight(name) = resource {
                let t = m.g.tensor(name).context("missing graph matrix")?;
                if t.n_dims == 3 && t.ne[2] == 256 {
                    expert_bytes += t.n_bytes / 256 * 8;
                } else {
                    dense_bytes += t.n_bytes;
                }
            }
        }
        let mut starts = p.widen(max_n, off)?;
        let pair_pass = p.ops.iter().any(|op| op.kernel == "moe_route_pairs");
        let widest = starts.len() - 1;
        let dispatches: Vec<_> = starts
            .iter()
            .enumerate()
            .map(|(i, &x)| starts.get(i + 1).copied().unwrap_or(p.ops.len()) - x)
            .collect();
        let variants = std::env::var("ISKRA_ARC_KERNELS").unwrap_or_else(|_| {
            "speed_q5,speed_multi_q5,speed_q6,speed_multi_q6,speed_wide_q5,speed_wide_q6".to_owned()
        });
        let wide = std::env::var("ISKRA_WIDE").unwrap_or_default();
        let xmx_threshold = if off.xmx {
            std::env::var("ISKRA_XMX_VERIFY")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|n| (2..=8).contains(n))
                .unwrap_or(0)
        } else {
            0
        };
        let grouped = std::env::var_os("ISKRA_GROUP_EXPERTS").is_none_or(|s| s == "1");
        let shared = std::env::var("ISKRA_SHARED").unwrap_or_else(|_| "1".into());
        let tiled_down = std::env::var_os("ISKRA_TILED_DOWN").is_none_or(|v| v == "1");
        let iq_aligned = off.iq_aligned();
        let fast_gate = !iq_aligned
            && grouped
            && !pair_pass
            && std::env::var_os("ISKRA_FAST_GATE").is_some_and(|s| s == "1");
        let pair_lut = if grouped
            && !iq_aligned
            && !pair_pass
            && !fast_gate
            && std::env::var_os("ISKRA_IQ_PAIR").is_some_and(|s| s == "1")
        {
            block::iq_pair_table(&mut p)
        } else {
            Slot::NONE
        };
        let quad_min = match std::env::var("ISKRA_IQ_QUAD").as_deref() {
            Err(_) if max_n >= 8 => 8,
            Ok("1") => 2,
            Ok("4") => 4,
            Ok("8") => 8,
            Ok("16") => 16,
            _ => 0,
        };
        let quad_gate = !iq_aligned
            && grouped
            && !pair_pass
            && !fast_gate
            && pair_lut == Slot::NONE
            && quad_min > 0;
        let fast_down = tiled_down && std::env::var_os("ISKRA_FAST_DOWN").is_some_and(|s| s == "1");
        for op in &mut p.ops {
            if tiled_down && op.kernel == "block_ffn_down_multi" {
                op.kernel = if fast_down {
                    "fast_down_tiled"
                } else {
                    "speed_down_tiled"
                };
                op.groups.swap(0, 1);
                continue;
            }
            for (i, slot) in op.inputs.iter().enumerate() {
                if let Some(Source::Weight(name)) = p.resources.get(slot.0) {
                    if off.resident(name).is_some_and(|w| w.is_planar()) {
                        if matches!(op.kernel, "tile16_q8" | "adjacent_q8" | "adjacent_hc_down")
                            && i == 0
                        {
                            continue;
                        }
                        if i == 0
                            && matches!(
                                op.kernel,
                                "block_hc_down" | "block_hc_down_multi" | "block_hc_down_wide"
                            )
                        {
                            if op.kernel == "block_hc_down" {
                                op.push = vec![1];
                            }
                            op.kernel = "planar_hc_down";
                            continue;
                        }
                        ensure!(
                            i == 0
                                && matches!(op.kernel, "main" | "multi_mv" | "multi_mv8")
                                && op.push[3] == 1,
                            "Incompatible planar weight {name}"
                        );
                        if op.kernel == "main" {
                            ensure!(op.push[0] == 0);
                            op.push = vec![1, op.push[1], op.push[2], 8, op.push[2], op.push[1]];
                        } else {
                            op.push[3] = 8;
                        }
                        op.kernel = "soa_q8";
                    }
                }
            }
            if (op.kernel == "block_router_multi" && matches!(shared.as_str(), "1" | "router"))
                || (op.kernel == "block_top8_shared_multi"
                    && matches!(shared.as_str(), "1" | "top8"))
            {
                op.kernel = if op.kernel == "block_router_multi" {
                    "shared_router"
                } else {
                    "shared_top8"
                };
                op.push = vec![op.groups[1]];
                op.groups[1] = 1;
                continue;
            }
            if grouped && op.kernel == "moe_gate_multi" {
                op.kernel = if quad_gate && op.groups[1] / 8 >= quad_min {
                    "iq_quad_gate"
                } else if pair_lut != Slot::NONE {
                    op.inputs[2] = pair_lut;
                    "iq_pair_gate"
                } else if fast_gate {
                    "fast_gate_grouped"
                } else {
                    "moe_gate_grouped"
                };
                op.push = vec![op.groups[1] / 8];
                continue;
            }
            if xmx_threshold > 0
                && matches!(op.kernel, "multi_mv" | "multi_mv8")
                && op.push[0] >= xmx_threshold as u32
                && op.push[1] >= 512
                && matches!(op.push[3], 1 | 3 | 4)
                && op.push[2] % 256 == 0
                && op.push[1].checked_mul(op.push[2]).is_some()
            {
                op.kernel = "xmx_verify";
                op.groups[0] = op.push[1].div_ceil(64);
                continue;
            }
            if matches!(op.kernel, "main" | "multi_mv")
                && matches!(op.push[3], 1 | 3 | 4)
                && (wide == "all"
                    || wide
                        .split(',')
                        .any(|w| w.parse::<u32>().ok() == Some(op.push[3])))
            {
                op.kernel = if op.kernel == "main" {
                    "main32"
                } else {
                    "multi_mv32"
                };
                op.groups[0] = op.push[1].div_ceil(4);
                continue;
            }
            let specialized = match op.kernel {
                "main" => match op.push[3] {
                    1 => "speed_q8",
                    3 => "speed_q5",
                    4 if op.push[2] >= 2048 => "speed_q6",
                    _ => continue,
                },
                "multi_mv" => match op.push[3] {
                    1 if op.push[2] % 64 == 0 => "speed_multi_q8",
                    3 => "speed_multi_q5",
                    4 if op.push[2] >= 2048 => "speed_multi_q6",
                    _ => continue,
                },
                "moe_gate_multi" if !iq_aligned => "speed_gate_multi",
                "multi_mv8" => match op.push[3] {
                    3 => "speed_wide_q5",
                    4 if op.push[2] >= 2048 => "speed_wide_q6",
                    _ => continue,
                },
                "block_ffn_down_multi" => "speed_ffn_down_multi",
                "moe_gate" if !iq_aligned => "speed_gate",
                "moe_down" => "speed_down",
                "block_ffn_down" => "speed_ffn_down",
                _ => continue,
            };
            if variants == "all" || variants.split(',').any(|k| k == specialized) {
                op.kernel = specialized;
            }
        }
        // Only rewrite adjacent producer / consumer pairs. An intervening
        // remap on the host (streamed experts) keeps the original kernels.
        let ab = std::env::var("ISKRA_AB").unwrap_or_default();
        // This profile cuts the graph only after all tuned and sparse
        // programs have been constructed. The streamed rows are untouched
        // IQ4_XS/Q4_K, so only their expert IDs need remapping.
        let sparse_stream = std::env::var_os("ISKRA_SPARSE_STREAM").is_some_and(|v| v == "1");
        if sparse_stream {
            ensure!(
                (2..=crate::device::sparse_stream_limit()).contains(&off.stream_layers)
                    && first == 0
                    && off.needs_retirement()
                    && max_n == 16
                    && m.max_ctx > LIMIT
                    && p.fused
                    && p.compact
                    && ab.is_empty()
                    && !iq_aligned
                    && std::env::var_os("ISKRA_SPARSE_GRAPH").is_some_and(|v| v == "1")
                    && std::env::var("ISKRA_TUNED").as_deref() == Ok("on"),
                "ISKRA_SPARSE_STREAM requires an elastic tuned sparse graph, width 16 and ISKRA_STREAM_LAYERS=2..={}",
                crate::device::sparse_stream_limit()
            );
        }
        let plain_experts = (off.stream_layers == 0 || sparse_stream) && !iq_aligned;
        let mut fused_route_widths = 0;
        if off.stream_layers == 0
            && !iq_aligned
            && (ab.is_empty() || ab == "short_routes")
            && std::env::var_os("ISKRA_SHORT_ROUTES").is_some_and(|v| v == "1")
        {
            for j in 1..p.ops.len() {
                let (left, right) = p.ops.split_at_mut(j);
                let (producer, gate) = (&mut left[j - 1], &mut right[0]);
                if producer.kernel == "shared_top8"
                    && gate.kernel == "moe_gate_grouped"
                    && producer.push == gate.push
                    && matches!(producer.push.as_slice(), [2..=4])
                    && producer.inputs[1] == gate.inputs[4]
                    && producer.groups == [65, 1, 1]
                    && gate.groups == [64, 8 * producer.push[0], 1]
                {
                    producer.kernel = "shared_top8_quad";
                    gate.kernel = "iq_quad_prepared";
                    fused_route_widths |= 1u32 << gate.push[0];
                }
            }
        }
        // In profiling runs only, interleave two schedules with identical
        // operands. Alternate ABBA for each width to reduce clock drift.
        // Other A/B modes expect the original schedule on both sides.
        let short_kernels = if matches!(ab.as_str(), "" | "short_kernels" | "answers") {
            crate::tuning::setting("ISKRA_SHORT_KERNELS").unwrap_or_default()
        } else {
            std::env::var("ISKRA_SHORT_KERNELS").unwrap_or_default()
        };
        // These IQ4_XS gates read resident weights in their original layout.
        // Preserve the other short kernels on systems that stream experts.
        let short_kernels = short::available_kernels(
            short_kernels,
            plain_experts,
            std::env::var_os("ISKRA_SHORT_KERNELS").is_some(),
        );
        let short_dispatches = if short_kernels.is_empty() {
            0
        } else {
            ensure!(
                ab.is_empty() || ab == "short_kernels" || ab == "answers",
                "conflicting kernel comparisons"
            );
            ensure!(
                !short_kernels.split(',').any(|k| k == "down2") || off.device.supports_group(256),
                "down2 needs 256 threads"
            );
            short::Short::parse(&short_kernels)?.apply(&mut p.ops, plain_experts)?
        };
        let comparison_base = std::env::var("ISKRA_COMPARE_BASE").unwrap_or_default();
        if !ab.is_empty() {
            ensure!(
                max_n > 1
                    && (max_n <= 8 || max_n == 16)
                    && match ab.as_str() {
                        "short_kernels" | "answers" => short_dispatches > 0,
                        "grouped" =>
                            grouped
                                && !pair_pass
                                && !fast_gate
                                && pair_lut == Slot::NONE
                                && !quad_gate,
                        "iq_quad" => quad_gate,
                        "short_routes" => fused_route_widths != 0,
                        "quad_routes" => p.ops.iter().any(|op| op.kernel == "iq_quad_prepared"),
                        "down16" => p.ops.iter().any(|op| op.kernel == "down_group16"),
                        "hc16" => p
                            .ops
                            .iter()
                            .any(|op| matches!(op.kernel, "adjacent_hc_down" | "adjacent_hc_mix")),
                        "tile_down" =>
                            std::env::var("ISKRA_DOWN16").as_deref() == Ok("tile") && max_n == 16,
                        "iq_pair" => pair_lut != Slot::NONE,
                        "fast_gate" => fast_gate,
                        "fast_down" => fast_down,
                        "fast_both" => fast_gate && fast_down,
                        "pairs" => pair_pass,
                        "shared" => !shared.is_empty(),
                        "down" => tiled_down && !fast_down,
                        _ => false,
                    },
                "ISKRA_AB needs the corresponding optimization and a multi-token graph"
            );
            let count = p.ops.len();
            for i in 1..=widest {
                starts.push(p.ops.len());
                for j in starts[i]..starts[i] + dispatches[i] {
                    ensure!(j < count);
                    let mut b = p.ops[j].clone();
                    match (ab.as_str(), b.kernel) {
                        ("short_kernels" | "answers", _) => short::Short::restore(&mut b),
                        ("hc16", "adjacent_hc_down" | "adjacent_hc_mix") => {
                            b.kernel = if b.kernel == "adjacent_hc_down" {
                                "planar_hc_down"
                            } else {
                                "block_hc_mix_wide"
                            };
                            b.groups[0] /= 2;
                            b.push = vec![8];
                            p.split_control(b);
                            continue;
                        }
                        ("tile_down", "speed_down_tiled") if b.groups[0] == 16 => {
                            b.groups[0] = 8;
                            p.split_control(b);
                            continue;
                        }
                        ("iq_quad", "iq_quad_gate") => b.kernel = "moe_gate_grouped",
                        ("short_routes", "shared_top8_quad") => b.kernel = "shared_top8",
                        ("short_routes", "iq_quad_prepared") if b.push[0] <= 4 => {
                            b.kernel = "moe_gate_grouped"
                        }
                        ("quad_routes", "iq_quad_routes") => continue,
                        ("quad_routes", "iq_quad_prepared") => b.kernel = "iq_quad_gate",
                        ("down16", "down_group16") => {
                            b.kernel = "speed_down_tiled";
                            b.groups = [16, 256, 1];
                        }
                        ("iq_pair", "iq_pair_gate") => {
                            b.kernel = "moe_gate_grouped";
                            b.inputs[2] = Slot::NONE;
                        }
                        ("fast_gate" | "fast_both", "fast_gate_grouped") => {
                            b.kernel = "moe_gate_grouped"
                        }
                        ("fast_down" | "fast_both", "fast_down_tiled") => {
                            b.kernel = "speed_down_tiled"
                        }
                        ("pairs", "moe_route_pairs") => continue,
                        ("pairs", "moe_gate_pairs") => b.kernel = "moe_gate_grouped",
                        ("down", "speed_down_tiled") => {
                            b.kernel = "block_ffn_down_multi";
                            b.groups.swap(0, 1);
                        }
                        ("grouped", "moe_gate_grouped") => {
                            b.kernel = "moe_gate_multi";
                            b.push.clear();
                        }
                        ("shared", "shared_top8" | "shared_router") => {
                            b.kernel = if b.kernel == "shared_top8" {
                                "block_top8_shared_multi"
                            } else {
                                "block_router_multi"
                            };
                            b.groups[1] = b.push[0];
                            b.push.clear();
                        }
                        _ => {}
                    }
                    p.ops.push(b);
                }
            }
            if !comparison_base.is_empty() {
                ensure!(
                    matches!(ab.as_str(), "short_kernels" | "answers")
                        && comparison_base != short_kernels
                );
                ensure!(
                    !comparison_base.split(',').any(|k| k == "down2")
                        || off.device.supports_group(256)
                );
                let restored = &mut p.ops[count..];
                short::Short::parse(&comparison_base)?
                    .apply(restored, off.stream_layers == 0 && !iq_aligned)?;
            }
        } else {
            ensure!(
                comparison_base.is_empty(),
                "ISKRA_COMPARE_BASE needs an A/B run"
            );
        }
        let prompt = if max_n > 1 && ab.is_empty() {
            p.prompt_programs(
                &mut starts,
                max_n,
                crate::tuning::setting("ISKRA_LAST_HEAD").as_deref() == Some("1"),
            )?
        } else {
            prompt::Programs::default()
        };
        let rebuild_program = if p.compact {
            // Every DeltaNet layer has its own QKV tile. Only a partial
            // acceptance between the two retained states needs a replay.
            let index = starts.len();
            let a = starts[widest];
            starts.push(p.ops.len());
            let mut layers = 0;
            for j in a..a + dispatches[widest] {
                if p.ops[j].kernel == "gdn_step_compact" {
                    let mut op = p.ops[j].clone();
                    op.push = vec![0];
                    p.ops.push(op);
                    layers += 1;
                }
            }
            ensure!(layers == 30, "Unexpected number of GDN layers");
            Some(index)
        } else {
            None
        };
        // Convert after widening so prompt, A/B and fallback programs all
        // agree on the representation of each shared weight binding.
        let bf_router_layers = if std::env::var_os("ISKRA_BF_ROUTER").is_none_or(|v| v == "1") {
            bf_router::pack(&mut p, m, off)
        } else {
            0
        };
        dense_bytes -= bf_router_layers as u64 * bf_router::SAVED_BYTES;
        let streaming = if off.stream_layers != 0 && !sparse_stream {
            Some(stream::Stream::plan(
                &mut p,
                m,
                &streamed,
                max_n,
                &mut starts,
                rebuild_program,
                None,
            )?)
        } else {
            None
        };
        if iq_aligned {
            ensure!(first == 0 && off.stream_layers == 0);
            p.bind_aligned_experts()?;
        }
        let sparse_requested = std::env::var_os("ISKRA_SPARSE_GRAPH").is_some_and(|v| v == "1")
            && first == 0
            && streaming.is_none()
            && ab.is_empty()
            && m.max_ctx > LIMIT;
        let tuning_mode = std::env::var("ISKRA_TUNED").ok();
        let screen = if let Ok(mode) = std::env::var("ISKRA_SCREEN") {
            ensure!(
                first == 0
                    && !sparse_requested
                    && streaming.is_none()
                    && ab.is_empty()
                    && max_n >= 4
                    && std::env::var_os("ISKRA_DRAFT_LOCAL").is_none()
                    && crate::tuning::setting("ISKRA_DRAFT_HINTS").as_deref() != Some("1"),
                "unsupported logit consumer or graph for screening"
            );
            Some(screen::Screen::create(
                &mode,
                &mut p,
                m,
                &mut starts,
                &dispatches,
            )?)
        } else {
            None
        };
        let tiles = if let Ok(spec) = std::env::var("ISKRA_TILE_TEST") {
            ensure!(
                first == 0
                    && (!sparse_requested || tuning_mode.as_deref() == Some("on"))
                    && streaming.is_none()
                    && screen.is_none()
                    && ab.is_empty()
                    && !iq_aligned
                    && max_n >= 4
                    && off.device.supports_group(256)
                    && off.device.supports_slm(18432),
                "expected resident unmodified IQ4 graph and 18 KiB shared memory"
            );
            Some(tiles::Tiles::create(
                spec,
                &mut p,
                &mut starts,
                &dispatches,
            )?)
        } else {
            None
        };
        let wide_experts = if let Ok(mode) = std::env::var("ISKRA_WIDE_GATE") {
            ensure!(
                tiles.is_some() && max_n == 16,
                "wide experts require the complete dense tile graph"
            );
            Some(wide::Wide::create(&mode, &mut p, &mut starts, &prompt)?)
        } else {
            None
        };
        let tuned = if let Some(mode) = tuning_mode {
            ensure!(
                tiles.is_some()
                    && wide_experts.is_some()
                    && max_n == 16
                    && off.device.supports_group(512)
                    && off.device.supports_slm(1024)
                    && off.device.supports_group(1024),
                "tuning requires g117 desktop profile and 1024 threads"
            );
            Some(tuned::Tuned::create(&mode, &mut p, &mut starts)?)
        } else {
            None
        };
        // Split complete programs only after all dense replacements. An
        // earlier split would leave stale kernels and expose partial layers
        // to the tuning pass. Sparse commands never change the dense IDs.
        let sparse = if sparse_requested {
            let sources = if let Some(t) = &tuned {
                let short = tiles.as_ref().context("missing sparse tile sources")?;
                Some(t.sparse_sources(short.programs)?)
            } else {
                None
            };
            Some(sparse::Sparse::plan(
                &mut p,
                m,
                &mut starts,
                max_n,
                off,
                sources,
                &dispatches,
            )?)
        } else {
            None
        };
        // Split each finished program at the actual FFN barriers. Sparse
        // segments can start at a different layer after each QSA call.
        let mut streaming = if sparse_stream {
            let sparse = sparse.as_ref().context("missing streamed sparse profile")?;
            let sources = sparse.stream_sources(&streamed, starts.len())?;
            Some(stream::Stream::plan(
                &mut p,
                m,
                &streamed,
                max_n,
                &mut starts,
                rebuild_program,
                Some(&sources),
            )?)
        } else {
            streaming
        };
        let preload = streaming.as_mut().and_then(stream::Stream::preloader);
        let seq = p.compile(m, off, &starts, preload)?;
        eprintln!(
            "Граф Arc · {} слоёв · {} операций · {:.1} МиБ дополнительных буферов",
            40 - first,
            dispatches[0],
            seq.allocated as f64 / 1048576.
        );
        Ok(Self {
            first,
            start: 0,
            enabled: false,
            sparse,
            screen,
            tiles,
            tuned,
            wide_experts,
            sparse_active: false,
            states: p.states,
            seq,
            streaming,
            sync_s: 0.,
            committed: 0,
            max_n,
            histogram: vec![0; max_n],
            batch_embed: crate::tuning::setting("ISKRA_BATCH_EMBED").is_some_and(|v| v == "1"),
            verify_prep_s: 0.,
            prefill_prep_s: 0.,
            width_seconds: vec![0.; max_n],
            prompt_width_seconds: vec![0.; max_n],
            prompt_histogram: vec![0; max_n],
            pair_pass,
            iq_aligned,
            dispatches: if max_n == 16 {
                let mut widths = dispatches[..8].to_vec();
                widths.resize(15, 0);
                widths.push(dispatches[widest]);
                widths
            } else {
                dispatches
            },
            dense_bytes,
            bf_router_layers,
            expert_bytes,
            traffic: trace_routes.then(traffic::Traffic::default),
            wide,
            xmx_threshold,
            grouped,
            quad_gate,
            prepared_routes: p.ops.iter().any(|op| op.kernel == "iq_quad_prepared"),
            fused_route_widths,
            wide_down: p
                .ops
                .iter()
                .any(|op| op.kernel == "speed_down_tiled" && op.groups[0] == 16),
            adjacent_hc: p.ops.iter().any(|op| op.kernel == "adjacent_hc_mix"),
            quad_min,
            shared,
            ab,
            short_kernels,
            comparison_base,
            short_dispatches,
            contrast_seconds: vec![0.; max_n],
            contrast_calls: vec![0; max_n],
            reverse_control: false,
            staged_trial: None,
            hints_trial: None,
            fast_trial: None,
            cache_trial: None,
            head_trial: None,
            row_trial: None,
            comparison: None,
            recent: (first == 0 && max_n > 1 && crate::tuning::retain_dialog_tail())
                .then(recent::Recent::default),
            prompt,
            skipped_heads: 0,
            skipped_prompt_rows: 0,
            rebuild_program,
            rebuild_count: 0,
            rebuild_s: 0.,
            choice: None,
        })
    }
    pub(super) fn verified_residual(&mut self, row: usize) -> &[f32] {
        &self.state(StateKey::Res)[row * 8192..(row + 1) * 8192]
    }
    #[cfg(all(test, feature = "calibration"))]
    pub(super) fn verified_scores(&mut self, row: usize, vocab: usize) -> &[f32] {
        &self.state(StateKey::Logits)[row * vocab..(row + 1) * vocab]
    }
    pub fn metrics(&self) -> serde_json::Value {
        let mut metrics = serde_json::json!({
            "dense_bytes":self.dense_bytes,
            "bf_router_layers":self.bf_router_layers,
            "expert_bytes":self.expert_bytes,
            "logical_weights":self.traffic_metrics(),
            "wide_formats":self.wide,
            "xmx_threshold":self.xmx_threshold,
            "grouped_experts":self.grouped,
            "quad_gate":self.quad_gate,
            "fused_route_widths":self.fused_route_widths,
            "prepared_routes":self.prepared_routes,"wide_down":self.wide_down,"adjacent_hc":self.adjacent_hc,
            "quad_min":if self.quad_gate {self.quad_min} else {0},
            "shared":self.shared,
            "ab":self.ab,
            "control_s":self.contrast_seconds,
            "control_calls":self.contrast_calls,
            "layers":40-self.first,
            "expert_stream":self.streaming.as_ref().map(stream::Stream::metrics),
            "dispatches_per_step":self.dispatches[0],
            "dispatches_by_width":self.dispatches,
            "batch_seconds":self.width_seconds,
            "batch_calls":self.histogram,
            "batch_embed":self.batch_embed,
            "batch_verify_prep_s":self.verify_prep_s,
            "batch_prompt_prep_s":self.prefill_prep_s,
            "prompt_batch_seconds":self.prompt_width_seconds,
            "prompt_batch_calls":self.prompt_histogram,
            "precomputed_pairs":self.pair_pass,
            "iq_aligned":self.iq_aligned,
            "submits":self.seq.submitted,
            "submit_s":self.seq.seconds,
            "max_submit_s":self.seq.max_submit_s,
            "handoff_s":self.sync_s,
            "compact_gdn":self.rebuild_program.is_some(),
            "gpu_argmax":self.states.contains_key(&StateKey::Choice),
            "rebuilds":self.rebuild_count,
            "rebuild_s":self.rebuild_s,
            "skipped_prompt_heads":self.skipped_heads,
            "arena_bytes":self.seq.allocated
        });
        metrics["skipped_prompt_rows"] = self.skipped_prompt_rows.into();
        metrics["last_head"] = self.prompt.prefix8.is_some().into();
        if let Some(s) = &self.sparse {
            metrics["sparse"] = s.metrics();
        }
        metrics["last_head_split16"] = self.prompt.last16.is_some().into();
        if let Some(optimized) = self.head_trial {
            metrics["use_last_head"] = optimized.into();
        }
        metrics["compile_s"] = self.seq.compile_s.into();
        metrics["compile_threads"] = self.seq.compile_threads.into();
        metrics["short_kernels"] = self.short_kernels.as_str().into();
        if !self.comparison_base.is_empty() {
            metrics["comparison_base"] = self.comparison_base.as_str().into();
        }
        metrics["short_dispatches"] = self.short_dispatches.into();
        if let Some(t) = &self.tuned {
            metrics["tuned"] = t.metrics();
        }
        if let Some(t) = &self.tiles {
            metrics["tiles"] = t.metrics();
        }
        if let Some(w) = &self.wide_experts {
            metrics["wide"] = w.metrics();
        }
        if let Some(s) = &self.screen {
            metrics["screen"] = s.metrics();
        }
        if let Some(trace) = &self.comparison {
            metrics["reverse_control"] = self.reverse_control.into();
            metrics["comparisons"] = serde_json::json!(trace);
        }
        metrics
    }
    pub fn reset(&mut self) {
        if let Some(tail) = &mut self.recent {
            tail.clear();
        }
        self.choice = None;
        self.enabled = false;
        self.sparse_active = false;
        self.reset_turn_counters();
    }
    pub fn reset_turn_counters(&mut self) {
        if let Some(t) = &mut self.tuned {
            t.reset();
        }
        if let Some(w) = &mut self.wide_experts {
            w.reset();
        }
        if let Some(t) = &mut self.tiles {
            t.calls = [0; 3];
        }
        if let Some(s) = &mut self.screen {
            s.clear();
        }
        if let Some(s) = &mut self.sparse {
            s.reset_stats();
        }
        if let Some(stream) = &mut self.streaming {
            stream.reset_stats();
        }
        if self.traffic.is_some() {
            self.traffic = Some(Default::default());
        }
        self.seq.seconds = 0.;
        self.seq.max_submit_s = 0.;
        self.seq.submitted = 0;
        self.histogram.fill(0);
        self.verify_prep_s = 0.;
        self.prefill_prep_s = 0.;
        self.width_seconds.fill(0.);
        self.prompt_width_seconds.fill(0.);
        self.prompt_histogram.fill(0);
        self.contrast_seconds.fill(0.);
        self.contrast_calls.fill(0);
        if let Some(trace) = &mut self.comparison {
            trace.clear();
        }
        self.skipped_heads = 0;
        self.skipped_prompt_rows = 0;
        self.rebuild_count = 0;
        self.rebuild_s = 0.;
        self.sync_s = 0.;
    }
    fn state(&mut self, key: StateKey) -> &mut [f32] {
        self.seq.state(self.states[&key])
    }
    fn import(&mut self, st: &State) {
        self.import_mode(st, false);
    }
    fn import_mode(&mut self, st: &State, sparse: bool) {
        if let Some(s) = &mut self.sparse {
            s.invalidate_gpu231();
        }
        self.sparse_active = sparse;
        if let Some(tail) = &mut self.recent {
            tail.clear();
        }
        self.choice = None;
        let t = Instant::now();
        let n = st.toks.len();
        self.start = n;
        self.committed = 0;
        for i in self.first..40 {
            if st.ssm[i].is_empty() {
                if sparse {
                    continue;
                }
                st.kv_k[i].export(&mut self.state(StateKey::K(i))[..n * 512]);
                st.kv_v[i].export(&mut self.state(StateKey::V(i))[..n * 512]);
            } else {
                self.state(StateKey::Conv(i))[..st.conv[i].len()].copy_from_slice(&st.conv[i]);
                self.state(StateKey::Ssm(i))[..st.ssm[i].len()].copy_from_slice(&st.ssm[i]);
            }
        }
        if self.states.contains_key(&StateKey::PleHistory) {
            let h = self.state(StateKey::PleHistory);
            h.fill(0.);
            for (j, v) in st.ple_hist.iter().enumerate() {
                let b = ((n - st.ple_hist.len() + j) % PLE_SLOTS) * 8192;
                h[b..b + 8192].copy_from_slice(v);
            }
        }
        self.enabled = true;
        self.sync_s += t.elapsed().as_secs_f64();
    }
    // An exported document ends on a complete 16-row tile. A nonterminal
    // prompt tile skipped the head and must never become a cache boundary.
    pub(super) fn cache_row_matches(
        &mut self,
        hidden: &[f32],
        logits: &[f32],
        residual: &[f32],
    ) -> bool {
        self.exported_row_matches(16, hidden, logits, residual)
    }
    pub(super) fn exported_row_matches(
        &mut self,
        width: usize,
        hidden: &[f32],
        logits: &[f32],
        residual: &[f32],
    ) -> bool {
        if self.enabled
            || !(1..=16).contains(&width)
            || self.committed != width - 1
            || self.max_n != 16
            || hidden.len() != 2048
            || logits.is_empty()
            || residual.len() != 8192
        {
            return false;
        }
        for (key, row) in [
            (StateKey::Hidden, hidden),
            (StateKey::Logits, logits),
            (StateKey::Res, residual),
        ] {
            if !self.states.contains_key(&key) {
                return false;
            }
            let Some(actual) = self
                .state(key)
                .get((width - 1) * row.len()..width * row.len())
            else {
                return false;
            };
            if !row
                .iter()
                .zip(actual)
                .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
            {
                return false;
            }
        }
        true
    }
    fn export(&mut self, m: &mut Qwen4Exec) {
        if !self.enabled {
            return;
        }
        let t = Instant::now();
        let n = m.st.toks.len();
        for i in self.first..40 {
            if !m.st.ssm[i].is_empty() {
                let index = self.committed;
                let c = m.st.conv[i].len();
                let s = m.st.ssm[i].len();
                m.st.conv[i]
                    .copy_from_slice(&self.state(StateKey::Conv(i))[index * c..(index + 1) * c]);
                let si = if self.rebuild_program.is_some() {
                    index.min(1)
                } else {
                    index
                };
                m.st.ssm[i].copy_from_slice(&self.state(StateKey::Ssm(i))[si * s..(si + 1) * s]);
            } else if !self.sparse_active {
                for pos in self.start..n {
                    let a = pos * 512;
                    m.st.kv_k[i].push(&self.state(StateKey::K(i))[a..a + 512]);
                    m.st.kv_v[i].push(&self.state(StateKey::V(i))[a..a + 512]);
                    let raw = &self.state(StateKey::Idx(i))[pos * 128..pos * 128 + 128];
                    let _ = m.indexer_inner(i, &[], pos, Some(raw), None);
                }
            }
        }
        if self.states.contains_key(&StateKey::PleHistory) {
            m.st.ple_hist.clear();
            let h = self.state(StateKey::PleHistory);
            for p in n.saturating_sub(9)..n {
                let a = (p % PLE_SLOTS) * 8192;
                m.st.ple_hist.push_back(h[a..a + 8192].to_vec());
            }
        }
        self.enabled = false;
        self.sparse_active = false;
        self.sync_s += t.elapsed().as_secs_f64();
    }
    pub(super) fn step(
        &mut self,
        gpu: &Gpu,
        pos: usize,
        res: &mut [f32],
        ple: Option<&[f32]>,
        hidden: &mut [f32],
        logits: &mut [f32],
    ) -> Result<()> {
        ensure!(pos < LIMIT);
        self.set_tx(1);
        self.state(StateKey::Pos)[0] = f32::from_bits(pos as u32);
        self.state(StateKey::Res)[..8192].copy_from_slice(res);
        if self.states.contains_key(&StateKey::PleInput) {
            self.state(StateKey::PleInput)[..2048].copy_from_slice(ple.context("PLE missing")?);
        }
        let prior = self.seq.seconds;
        self.run_program(gpu, 0, 1)?;
        self.count_routes(1)?;
        self.width_seconds[0] += self.seq.seconds - prior;
        self.committed = 0;
        self.histogram[0] += 1;
        let vocab = logits.len();
        logits.copy_from_slice(&self.state(StateKey::Logits)[..vocab]);
        self.choice = if self.states.contains_key(&StateKey::Choice) {
            let id = self.state(StateKey::Choice)[0].to_bits();
            ensure!((id as usize) < vocab, "No finite logits in GPU selection");
            Some(id)
        } else {
            None
        };
        hidden.copy_from_slice(&self.state(StateKey::Hidden)[..2048]);
        res.copy_from_slice(&self.state(StateKey::Res)[..8192]);
        self.remember(pos, 1);
        Ok(())
    }
}
impl Qwen4Exec {
    pub(crate) fn row_bootstrap(&self) -> bool {
        self.gpu
            .as_ref()
            .and_then(|o| o.graph.as_ref())
            .and_then(|g| g.row_trial)
            .unwrap_or_else(|| {
                crate::tuning::setting("ISKRA_ROW_BOOTSTRAP").as_deref() == Some("1")
            })
    }
    pub(crate) fn compare_kernels(&mut self, repeat: usize, index: usize, log_tokens: bool) {
        if let Some(g) = self.gpu.as_mut().and_then(|o| o.graph.as_mut()) {
            let variant = std::env::var("ISKRA_COMPARE_DRAFT").ok();
            let trial = matches!(repeat % 4, 2 | 3) ^ (index % 2 == 1);
            if let Some(t) = &mut g.tuned {
                t.select(trial);
            }
            if let Some(t) = &mut g.tiles {
                t.select(trial);
            }
            if let Some(w) = &mut g.wide_experts {
                w.select(trial);
            }
            g.head_trial = (variant.as_deref() == Some("chat058")).then_some(trial);
            g.staged_trial = (variant.as_deref() == Some("staged"))
                .then_some(trial)
                .or(g.head_trial);
            g.hints_trial = (variant.as_deref() == Some("hints")).then_some(trial);
            g.cache_trial = (variant.as_deref() == Some("cache")).then_some(trial);
            g.fast_trial = (variant.as_deref() == Some("fast")
                || std::env::var("ISKRA_DRAFT_SCREEN").as_deref() == Ok("paired"))
            .then_some(trial);
            g.row_trial = (variant.as_deref() == Some("rows")).then_some(trial);
            if let Some(s) = &mut g.screen {
                s.select(trial);
            }
        }
        if let Some(g) = self.gpu.as_mut().and_then(|o| o.graph.as_mut())
            && !g.ab.is_empty()
        {
            g.reverse_control = if g.ab == "answers" {
                // After warm-up each question runs ABBA, or BAAB for its
                // neighbour. Prompt prefill uses the same program on both.
                matches!(repeat % 4, 1 | 0) ^ (index % 2 == 1)
            } else {
                repeat % 2 == 1
            };
            // Candidate IDs have the same sensitivity as the prompt. Never
            // retain or report them unless bench --token-ids is enabled.
            g.comparison = log_tokens.then(Vec::new);
        }
    }

    pub(crate) fn next_id(&self) -> Result<u32, EngineError> {
        if let Some(graph) = self.gpu.as_ref().and_then(|g| g.graph.as_ref())
            && graph.enabled
            && let Some(token) = graph.choice
        {
            return Ok(token);
        }
        super::mtp::argmax(self.logits())
    }
    pub fn begin_fast_decode(&mut self) {
        if self.st.toks.len() < LIMIT
            && let Some(g) = self.gpu.as_mut().and_then(|off| off.graph.as_mut())
        {
            if !g.enabled {
                g.import(&self.st);
            }
        }
    }
    pub fn end_fast_decode(&mut self) {
        self.end_fast_decode_for(self.st.toks.len());
    }
    pub(crate) fn end_fast_decode_for(&mut self, end: usize) {
        if let Some(mut g) = self.gpu.as_mut().and_then(|off| off.graph.take()) {
            g.export(self);
            self.gpu.as_mut().unwrap().graph = Some(g);
        }
        if end >= LIMIT
            && !self.retain_exported_sparse(end)
            && let Some(off) = self.gpu.as_mut()
        {
            self.mtp_cache = None;
            off.release_prefix();
        }
    }
}
