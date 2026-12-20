//! Allocate dense projections first, then whole triplets of expert weights.
//! Never charge the PLE lookup table against the device budget.
pub(crate) mod prepare;
mod stream_prefill;

use crate::gpu::{Format, Gpu, Matrix};
use anyhow::{Context, Result, ensure};
use ocak_gguf::{GgufFile, TensorInfo};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
const MIB: u64 = 1 << 20;

#[cfg(windows)]
pub(crate) fn release_file_pages(bytes: &[u8]) {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualUnlock(ptr: *const std::ffi::c_void, len: usize) -> i32;
    }
    // Only whole pages of this process's read-only GGUF mapping. Never touch
    // the Vulkan destination. Windows can reclaim these cached pages after
    // the synchronous upload. On unlocked pages ERROR_NOT_LOCKED is normal.
    let page = 4096;
    let skip = bytes.as_ptr().align_offset(page);
    if skip >= bytes.len() {
        return;
    }
    let n = (bytes.len() - skip) / page * page;
    if n > 0 {
        // SAFETY: the read-only mapped range stays live, including if the
        // hint fails. CPU fallback can still fault it back from the file.
        unsafe {
            let _ = VirtualUnlock(bytes.as_ptr().add(skip).cast(), n);
        }
    }
}

#[cfg(windows)]
pub(crate) fn available_mib() -> Option<u64> {
    #[repr(C)]
    struct Status {
        length: u32,
        load: u32,
        total: u64,
        avail: u64,
        rest: [u64; 5],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }
    let mut status = Status {
        length: size_of::<Status>() as u32,
        load: 0,
        total: 0,
        avail: 0,
        rest: [0; 5],
    };
    // SAFETY: Status matches the Win32 MEMORYSTATUSEX layout and is writable.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.avail / MIB)
}
#[cfg(not(windows))]
pub(crate) fn available_mib() -> Option<u64> {
    None
}

// g224 changes only how many early FFNs share the existing 128 slots.
// Keep the ordinary dense and sparse profiles at their original limits.
const LONG_BUDGET_MAX: usize = 20;
pub(crate) const LONG_STREAM_MAX: usize = 2 * LONG_BUDGET_MAX - 1;

pub(crate) fn split225() -> bool {
    long224() && std::env::var_os("ISKRA_BANKS225").is_some_and(|s| s == "1")
}

// Same ranking as g223. The public budget is N layers, while graph
// segments, counters and tensor slots use actual layer numbers.
pub(crate) fn split_ids225(count: usize) -> Option<Vec<usize>> {
    const RANK: [usize; 40] = [
        36, 24, 34, 35, 19, 38, 32, 37, 20, 31, 28, 29, 6, 25, 15, 27, 33, 10, 30, 7, 16, 12, 39,
        3, 8, 9, 21, 11, 5, 17, 26, 22, 4, 1, 23, 13, 2, 18, 0, 14,
    ];
    if !(3..=LONG_STREAM_MAX).contains(&count) || count % 2 == 0 {
        return None;
    }
    let mut ids = RANK[..count].to_vec();
    ids.sort_unstable();
    Some(ids)
}

struct Placement225 {
    streamed: Vec<usize>,
    resident: Vec<usize>,
    slots: [Option<usize>; 40],
}

impl Placement225 {
    fn new(graph: bool, budget: usize, split: bool) -> Result<Self> {
        ensure!(budget <= LONG_BUDGET_MAX && (graph || budget == 0));
        let streamed = if split {
            ensure!((2..=LONG_BUDGET_MAX).contains(&budget));
            split_ids225(2 * budget - 1).context("invalid g225 layer count")?
        } else {
            (0..budget).collect()
        };
        ensure!(streamed.windows(2).all(|p| p[0] < p[1]) && streamed.iter().all(|&l| l < 40));
        let mut resident: Vec<_> = (0..40).filter(|l| !streamed.contains(l)).collect();
        if graph {
            resident.reverse();
        }
        let mut slots = [None; 40];
        for (slot, &layer) in resident.iter().enumerate() {
            slots[layer] = Some(slot);
        }
        Ok(Self {
            streamed,
            resident,
            slots,
        })
    }

    // Streamed layers are available only while the graph is active.
    // After retirement, holes end the contiguous GPU suffix immediately.
    fn first(&self, kept: usize, retired: bool) -> usize {
        let mut first = 40;
        while first > 0 {
            match self.slots[first - 1] {
                Some(i) if i < kept => {}
                None if !retired => {}
                _ => break,
            }
            first -= 1;
        }
        first
    }
}

pub(crate) fn long224() -> bool {
    std::env::var_os("ISKRA_LONG224").is_some_and(|s| s == "1")
}

pub(crate) fn sparse_stream_limit() -> usize {
    if split225() {
        LONG_STREAM_MAX
    } else {
        stream_limit(true, long224())
    }
}

fn stream_limit(sparse: bool, extended: bool) -> usize {
    match (sparse, extended) {
        (true, true) => LONG_BUDGET_MAX,
        (true, false) => 8,
        (false, _) => 12,
    }
}

#[test]
fn g225_private_banks_preserve_budget_indices_and_retirement() -> Result<()> {
    assert!(Placement225::new(true, 1, true).is_err());
    assert!(Placement225::new(true, 21, true).is_err());
    assert!(Placement225::new(true, 21, false).is_err());
    assert!(Placement225::new(false, 2, true).is_err());
    assert_eq!(Placement225::new(false, 0, false)?.slots[10], Some(10));
    assert_eq!(Placement225::new(true, 20, true)?.resident, [14]);
    assert_eq!(Placement225::new(true, 2, true)?.streamed, [24, 34, 36]);
    for budget in 2..=20 {
        let order = Placement225::new(true, budget, true)?;
        assert_eq!(order.streamed.len(), 2 * budget - 1);
        assert_eq!(
            order.resident.len() * 416 + order.streamed.len() * 208,
            (40 - budget) * 416 + 208
        );
        assert_eq!(order.first(order.resident.len(), false), 0);
        assert!(order.resident.windows(2).all(|p| p[0] > p[1]));
        for layer in 0..40 {
            match order.slots[layer] {
                Some(j) => assert_eq!(order.resident[j], layer),
                None => assert!(order.streamed.contains(&layer)),
            }
        }
        for kept in 0..=order.resident.len() {
            let first = order.first(kept, true);
            assert!((first..40).all(|l| order.slots[l].is_some_and(|s| s < kept)));
            assert!(first == 0 || order.slots[first - 1].is_none_or(|s| s >= kept));
        }
        let shared = Placement225::new(true, budget, false)?;
        assert_eq!(shared.streamed, (0..budget).collect::<Vec<_>>());
        assert_eq!(shared.first(shared.resident.len(), true), budget);
    }
    Ok(())
}

#[test]
fn long224_keeps_dense_and_default_sparse_limits() {
    assert_eq!(stream_limit(false, false), 12);
    assert_eq!(stream_limit(false, true), 12);
    assert_eq!(stream_limit(true, false), 8);
    assert_eq!(stream_limit(true, true), 20);
}

fn limit(request: u64, budget: u64, available: u64, ctx: usize) -> u64 {
    // KV payload plus pooled keys for 10 layers. Keep 1.5 GiB for Windows,
    // scratch buffers and the sparse PLE. The rest stays file-backed on CPU.
    let state = (ctx as u64 * 12160).div_ceil(MIB);
    let cap = budget
        .saturating_sub(512)
        .min(available.saturating_sub(1536 + state));
    if request == 0 { cap } else { request.min(cap) }
}

// The launch cap already reserves 1536 MiB for the OS, CPU scratch and
// sparse PLE. Once the graph is running those working buffers count
// towards live usage. Keep at least 1 GiB free plus 96 MiB for prefix KV.
fn prefix_budget(margin: u64, free: u64) -> u64 {
    margin.min(free.saturating_sub(1024 + 96))
}

// The dense allowance is only valid before exporting the prefix. Preserve
// the existing live QSA minimum plus the same upload headroom that a dense
// graph gets. Never increase the per-model cap or bypass retirement.
fn live_verifier_budget(margin: u64, free: u64, sparse: Option<u64>) -> u64 {
    let base = prefix_budget(margin, free);
    match sparse {
        Some(reserve) => base.min(free.saturating_sub(reserve.saturating_add(96))),
        None => base,
    }
}

// A retained sparse decoder can keep NextN past the short prefix. Beyond
// 8192 rows its 96 MiB KV allowance cannot cover the entire remaining window.
// When retirement is planned keep_sparse already checks growth against live
// RAM before adding pages and can relinquish the graph and expert suffix.
fn sparse_draft_cap(prefix: u64, permanent: u64, reserve: u64, retiring: bool) -> u64 {
    if retiring {
        prefix
    } else {
        prefix.min(permanent.saturating_sub(reserve))
    }
}

// After the statically planned upload, the OS may have reclaimed additional
// memory. Recheck after each extra layer, retaining the full startup reserve,
// user limit, graph scratch and KV for the requested context.
fn live_cap(
    request: u64,
    budget: u64,
    ctx: usize,
    reserve: u64,
    used_bytes: u64,
    free: u64,
) -> u64 {
    let total = free.saturating_add(used_bytes / MIB);
    let available = limit(0, budget, total, ctx).saturating_sub(reserve);
    if request == 0 {
        available
    } else {
        available.min(request)
    }
}

// Return the longest contiguous suffix that fits once the short graph is
// gone. We never remove just one member of an expert triplet.
fn long_suffix(
    dense: u64,
    layers: impl IntoIterator<Item = u64>,
    cap: u64,
) -> Option<(usize, u64)> {
    if dense > cap * MIB {
        return None;
    }
    let mut n = 0;
    let mut used = dense;
    for bytes in layers {
        if used + bytes > cap * MIB {
            break;
        }
        used += bytes;
        n += 1;
    }
    Some((n, used.div_ceil(MIB)))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Prediction {
    Standard,
    Rows,
    Edit,
}
pub struct Offload {
    pub(crate) stream_layers: usize,
    placement225: Placement225,
    stream_prefill: bool,
    pub(crate) prediction: Prediction,
    pub(crate) graph: Option<crate::engine::graph::Decoder>,
    prepared_draft: Option<prepare::Startup>,
    pub(crate) prepared_rank: std::sync::Mutex<Option<crate::engine::mtp::PreparedRank>>,
    // Retained even if the sparse handoff had to release the graph.
    pub(crate) sparse_transition: Option<serde_json::Value>,
    pub(crate) device: Gpu,
    reversed: bool,
    margin_mib: u64,
    prefix_margin_mib: u64,
    retire: Option<(usize, u64)>,
    pub(crate) retired: bool,
    dense: HashMap<String, Matrix>,
    experts: Vec<[Matrix; 3]>,
    failed: AtomicBool,
    pub(crate) xmx: bool,
    used: u64,
    width: u32,
    dispatched: [AtomicU64; 3],
    #[cfg(windows)]
    file_reads: Option<crate::gpu::file_read::Direct>,
}

impl Offload {
    pub(crate) fn streamed225(&self) -> Vec<usize> {
        self.placement225.streamed.clone()
    }

    pub(crate) fn graph_width(rows: usize) -> usize {
        if rows == 8
            && Self::compact(rows)
            && std::env::var_os("ISKRA_TILE16").is_some_and(|s| s == "1")
        {
            16
        } else {
            rows
        }
    }
    pub(crate) fn compact(rows: usize) -> bool {
        rows >= 3
            && std::env::var_os("ISKRA_SERIAL_GDN").is_none()
            && std::env::var_os("ISKRA_COMPACT_GDN").is_none_or(|v| v == "1")
    }
    fn graph_reserve(rows: usize) -> u64 {
        if rows == 0 {
            return 0;
        }
        let n = rows as u64;
        let full = 320 + 66 * (n - 1);
        // 30 layers, each SSM is exactly 2 MiB. Keeping the projections for
        // rebuilding a partial state costs <1 MiB per row across all layers.
        if Self::compact(rows) {
            full - 60 * (n - 2) + n
        } else {
            full
        }
    }
    pub fn load(
        file: &GgufFile,
        width: u32,
        requested: u64,
        ctx: usize,
        xmx: bool,
        graph_rows: usize,
        elastic: bool,
    ) -> Result<Self> {
        let device = Gpu::new(width)?;
        let budget = device.budget_mib();
        let ram = available_mib().unwrap_or(4096);
        let graph = graph_rows > 0;
        ensure!(
            graph_rows <= 8 || (graph_rows == 16 && Self::compact(graph_rows)),
            "Блок из 16 токенов требует компактного режима GDN"
        );
        let stream_layers = if graph && elastic {
            std::env::var("ISKRA_STREAM_LAYERS")
                .ok()
                .map(|s| s.parse::<usize>())
                .transpose()
                .context("ISKRA_STREAM_LAYERS: требуется неотрицательное целое")?
                .unwrap_or(0)
        } else {
            0
        };
        let sparse = std::env::var_os("ISKRA_SPARSE_STREAM").is_some_and(|v| v == "1");
        let max_stream = stream_limit(sparse, long224());
        ensure!(
            stream_layers <= max_stream,
            "ISKRA_STREAM_LAYERS: максимум {max_stream} для текущего графа"
        );
        let rows = Self::graph_width(graph_rows);
        let split = split225();
        ensure!(
            std::env::var_os("ISKRA_BANKS225").is_none_or(|v| v != "1")
                || (split && sparse && graph && elastic && rows == 16 && ctx > 2048),
            "ISKRA_BANKS225 requires ISKRA_LONG224=1, ISKRA_SPARSE_STREAM=1 and an elastic 16-row graph"
        );
        let budget_layers = stream_layers;
        let placement225 = Placement225::new(graph, budget_layers, split)?;
        let stream_layers = placement225.streamed.len();
        // Each bank holds 128 complete experts; all banks together consume
        // the same budget as g224 with N streamed layers and one arena.
        let pool = if split {
            let bank_mib = stream_layers * 208;
            ensure!(
                placement225.resident.len() * 416 + bank_mib == (40 - budget_layers) * 416 + 208
            );
            for il in 0..40 {
                let tensor = |part: &str| {
                    file.tensor(&format!("blk.{il}.ffn_{part}_exps.weight"))
                        .context("нет весов экспертов")
                };
                let (g, u, d) = (tensor("gate")?, tensor("up")?, tensor("down")?);
                ensure!(
                    [g, u].iter().all(|t| t.ty == ocak_gguf::GgmlType::IQ4XS
                        && t.ne == [2048, 512, 256, 1]
                        && t.n_bytes == 136 * MIB)
                        && d.ty == ocak_gguf::GgmlType::Q4K
                        && d.ne == [512, 2048, 256, 1]
                        && d.n_bytes == 144 * MIB,
                    "layer {il} is incompatible with g225 placement"
                );
            }
            bank_mib as u64
        } else if stream_layers > 0 {
            rows as u64 * 13
        } else {
            0
        };
        let reserve = Self::graph_reserve(rows) + pool;
        ensure!(
            requested == 0 || requested > pool,
            "Мал лимит весов для подгрузки экспертов"
        );
        let requested = requested.saturating_sub(pool);
        // Opt-in: borrow the unallocated part of the long KV for the
        // initial 2048 positions. Export the state and release the graph
        // and any excess experts before growing the cache beyond that.
        // A greedy control can use the same short-context residency and
        // retire at the same boundary as its speculative counterpart.
        let elastic = elastic && graph && ctx > 2048;
        let launch_ctx = if elastic { 2048 } else { ctx };
        let permanent = limit(requested, budget, ram, ctx);
        let available = limit(0, budget, ram, launch_ctx).saturating_sub(reserve);
        let cap = if requested == 0 {
            available
        } else {
            available.min(requested)
        };
        // The Arc draft is limited to the dense prefix. Long before the rest
        // of the paged KV can be allocated, the draft is dropped. Keep all
        // normal guards and an additional four dense windows for that phase.
        let mut prefix_cap = limit(0, budget, ram, ctx.min(8192))
            .saturating_sub(reserve)
            .min(if requested == 0 { u64::MAX } else { requested });
        ensure!(
            cap >= 512 && permanent >= 512,
            "Доступно {ram} МиБ ОЗУ, мало места для Vulkan и окна {ctx}. Попробуйте запуск на CPU или уменьшите --ctx."
        );
        let mut used = 0u64;
        let mut dense = HashMap::new();
        let mut tensors = file
            .tensors
            .iter()
            .filter(|t| {
                t.name == "output.weight"
                    || (t.name.starts_with("blk.")
                        && !t.name.starts_with("blk.40.")
                        && t.n_dims == 2
                        && t.n_cols().is_multiple_of(64)
                        && (t.n_bytes >= 8 * MIB || ((graph || xmx) && t.n_bytes >= 512 * 1024)))
            })
            .collect::<Vec<_>>();
        tensors.sort_unstable_by_key(|t| std::cmp::Reverse(t.n_bytes));
        // Attention, DeltaNet and optionally the HC down projection.
        // The shared output always retains the GGUF layout. Expert
        // alignment is selected independently below, after planning.
        let planes =
            graph && width == 16 && std::env::var_os("ISKRA_PLANAR").is_none_or(|s| s == "1");
        let hc = std::env::var_os("ISKRA_PLANAR_HC").is_none_or(|s| s == "1");
        #[cfg(windows)]
        let release = graph && std::env::var_os("ISKRA_RELEASE_PAGES").is_none_or(|s| s == "1");
        #[cfg(windows)]
        let file_reads = crate::gpu::file_read::Direct::new();
        let prepared_rank = std::sync::Mutex::new(None);
        let stage = graph
            && width == 16
            && std::env::var("ISKRA_DRAFT_SCREEN").as_deref() == Ok("trial")
            && std::env::var("ISKRA_PREPARE_RANK").as_deref() == Ok("1");
        let upload = |t: &TensorInfo, align_iq: bool| {
            let mut format = Format::try_from(t.ty)?;
            if align_iq && format == Format::Iq4Xs {
                format = Format::AlignedIq4Xs;
            }
            if planes
                && format == Format::Q8_0
                && t.n_dims == 2
                && (matches!((t.n_rows(), t.n_cols()), (2048, 4096) | (8192, 2048))
                    || (hc && (t.n_rows(), t.n_cols()) == (260, 8192)))
            {
                format = Format::Planar8;
            }
            let bytes = file.tensor_data(t);
            #[cfg(windows)]
            let direct = file_reads
                .as_ref()
                .filter(|_| t.n_dims == 3 && matches!(format, Format::Iq4Xs | Format::Q4K))
                .map(|reader| (reader, file.tensor_source(t)));
            let matrix = device
                .upload_source(
                    bytes,
                    t.n_rows(),
                    t.n_cols(),
                    format,
                    #[cfg(windows)]
                    direct,
                )
                .with_context(|| format!("Vulkan: {}", t.name))?;
            // The original mapped pages are hot here and the other uploads
            // use different tensors. Do not retain a reference past the trim.
            if stage
                && t.name == "output.weight"
                && t.ty == ocak_gguf::GgmlType::Q6K
                && t.n_cols() == 2048
                && t.n_rows() == 248320
            {
                let begin = std::time::Instant::now();
                match crate::engine::mtp::prepare_rank(file, bytes) {
                    Ok(rank) => {
                        *prepared_rank.lock().unwrap() = Some(rank);
                        eprintln!(
                            "MTP Arc · подготовка словаря при загрузке · {:.3} с",
                            begin.elapsed().as_secs_f64()
                        );
                    }
                    Err(error) => eprintln!("MTP Arc · отложена подготовка словаря · {error}"),
                }
            }
            #[cfg(windows)]
            if release && t.n_bytes >= MIB / 2 {
                release_file_pages(bytes);
            }
            Ok::<_, anyhow::Error>(matrix)
        };
        // Schedule only disjoint uploads. The cap and the layer ordering are
        // decided sequentially, so no task may overcommit the device budget.
        let load_width = match std::env::var("ISKRA_LOAD_WIDTH").as_deref() {
            Ok("3") => 3,
            Ok("1") => 1,
            _ if graph => 6,
            _ => 3,
        };
        let mut selected = vec![];
        for t in tensors {
            if used + t.n_bytes > cap.min(permanent) * MIB || Format::try_from(t.ty).is_err() {
                continue;
            }
            selected.push(t);
            used += t.n_bytes;
        }
        let mut uploaded = 0;
        for chunk in selected.chunks(load_width) {
            let matrices = chunk
                .par_iter()
                .map(|&t| upload(t, false))
                .collect::<Result<Vec<_>>>()?;
            for (t, matrix) in chunk.iter().zip(matrices) {
                dense.insert(t.name.clone(), matrix);
                uploaded += t.n_bytes;
            }
        }
        ensure!(used == uploaded);
        ensure!(
            !dense.is_empty(),
            "Недостаточный лимит для размещения GPU-матриц"
        );
        let mut experts = Vec::new();
        let mut plan = Vec::new();
        let mut planned = used;
        let mut initial_layers = 0;
        for &il in &placement225.resident {
            let tensor = |part: &str| {
                file.tensor(&format!("blk.{il}.ffn_{part}_exps.weight"))
                    .context("нет весов экспертов")
            };
            let (g, u, d) = (tensor("gate")?, tensor("up")?, tensor("down")?);
            let bytes = g.n_bytes + u.n_bytes + d.n_bytes;
            plan.push((g, u, d, bytes));
            planned += bytes;
            if planned <= cap * MIB {
                initial_layers += 1;
            }
        }
        let live_upload =
            graph && std::env::var_os("ISKRA_LIVE_UPLOAD").map_or(elastic, |s| s == "1");
        // Live memory can permit more layers than the opening estimate.
        // Pack directly into the final allocations when all 40 can fit.
        // A partial result will be restored before any matrix is bound.
        let align_iq = std::env::var_os("ISKRA_IQ_ALIGN").is_some_and(|s| s == "1")
            && graph
            && width == 16
            && stream_layers == 0
            && plan.len() == 40
            && (initial_layers == 40 || live_upload)
            && (requested == 0 || planned.div_ceil(MIB) <= requested)
            && planned.div_ceil(MIB) <= budget.saturating_sub(512 + reserve)
            && plan.iter().all(|&(g, u, d, _)| {
                [g, u]
                    .into_iter()
                    .all(|t| t.ty == ocak_gguf::GgmlType::IQ4XS && t.ne == [2048, 512, 256, 1])
                    && d.ty == ocak_gguf::GgmlType::Q4K
                    && d.ne == [512, 2048, 256, 1]
            });
        let upload = |t: &TensorInfo| upload(t, align_iq);
        'groups: for batch in plan[..initial_layers].chunks((load_width / 3).max(1)) {
            let ready = batch
                .par_iter()
                .map(|&(g, u, d, _)| -> Result<_> {
                    if load_width >= 3 {
                        let (a, (b, c)) =
                            rayon::join(|| upload(g), || rayon::join(|| upload(u), || upload(d)));
                        Ok([a?, b?, c?])
                    } else {
                        Ok([upload(g)?, upload(u)?, upload(d)?])
                    }
                })
                .collect::<Vec<_>>();
            // Keep the resident suffix contiguous, including after a failed allocation.
            for (out, &(_, _, _, bytes)) in ready.into_iter().zip(batch) {
                match out {
                    Ok(x) => {
                        experts.push(x);
                        used += bytes;
                    }
                    Err(e) => {
                        eprintln!("Остальные эксперты на CPU: {e:#}");
                        break 'groups;
                    }
                }
            }
        }
        if live_upload && experts.len() == initial_layers {
            for &(g, u, d, bytes) in &plan[initial_layers..] {
                let Some(now) = available_mib() else { break };
                let new_cap = live_cap(requested, budget, launch_ctx, reserve, used, now);
                eprintln!(
                    "Свободно {now} МиБ, на Arc {} из 40 слоёв, пересчитанный лимит весов {new_cap} МиБ",
                    experts.len()
                );
                if used + bytes > new_cap * MIB {
                    break;
                }
                // One extra matrix at a time to limit temporary file pages.
                let triplet = (|| -> Result<_> { Ok([upload(g)?, upload(u)?, upload(d)?]) })();
                match triplet {
                    Ok(t) => {
                        experts.push(t);
                        used += bytes;
                    }
                    Err(e) => {
                        eprintln!("Остальные эксперты на CPU: {e:#}");
                        break;
                    }
                }
            }
            if let Some(now) = available_mib() {
                // Preserve the opening estimate when some file-backed pages
                // are still resident. The live draft check runs after graph
                // setup and enforces the free-RAM floor at allocation time.
                prefix_cap = prefix_cap.max(live_cap(
                    requested,
                    budget,
                    ctx.min(8192),
                    reserve,
                    used,
                    now,
                ));
            }
            eprintln!(
                "План Arc: {initial_layers} → {} слоёв, резерв на черновик до {} МиБ",
                experts.len(),
                prefix_cap.saturating_sub(used.div_ceil(MIB) + 32)
            );
        }
        if align_iq && experts.len() != 40 {
            // Preserve both the contiguous suffix and its memory budget.
            // This also handles allocation failure partway through a group.
            for ([gate, up, _], &(g, u, _, _)) in experts.iter_mut().zip(&plan) {
                for (matrix, source) in [(gate, g), (up, u)] {
                    let bytes = file.tensor_data(source);
                    matrix.restore_iq(bytes)?;
                    #[cfg(windows)]
                    if release {
                        release_file_pages(bytes);
                    }
                }
            }
        }
        // The graph records a single family of gate kernels for the whole
        // network. Check the actual allocations once, before it is built.
        let aligned = align_iq && experts.len() == 40;
        ensure!(
            experts.iter().all(|[g, u, d]| g.is_iq_aligned() == aligned
                && u.is_iq_aligned() == aligned
                && !d.is_iq_aligned()),
            "inconsistent IQ4_XS expert layouts"
        );
        if stream_layers > 0 {
            ensure!(
                experts.len() + stream_layers == 40,
                "Для графа нужно подгружать больше экспертов. Сейчас на Arc {}/40 слоёв, ISKRA_STREAM_LAYERS={stream_layers}",
                experts.len()
            );
            if split {
                eprintln!(
                    "Arc · g225 · N={budget_layers} · слои {:?} · {stream_layers} банков · {pool} МиБ",
                    placement225.streamed
                );
            } else {
                eprintln!(
                    "Arc · подгрузка первых {stream_layers} слоёв · общий буфер до {pool} МиБ"
                );
            }
        }
        let retire = if elastic && (stream_layers > 0 || used.div_ceil(MIB) + reserve > permanent) {
            let plan = long_suffix(
                uploaded,
                plan.iter().take(experts.len()).map(|p| p.3),
                permanent,
            )
            .context("Весам не хватает памяти при полном окне")?;
            eprintln!(
                "После освобождения графа на Arc останется {} из 40 слоёв",
                plan.0
            );
            Some(plan)
        } else {
            None
        };
        let used = used.div_ceil(MIB);
        // A live check after graph allocation still enforces the OS floor.
        // The temporary draft never exceeds either hard device cap.
        if elastic {
            prefix_cap = budget.saturating_sub(512 + reserve).min(if requested == 0 {
                u64::MAX
            } else {
                requested
            });
        }
        let mut draft_cap = cap;
        if elastic
            && ctx > 8192
            && std::env::var("ISKRA_TUNED").as_deref() == Ok("on")
            && std::env::var_os("ISKRA_SPARSE_GRAPH").is_some_and(|v| v == "1")
        {
            prefix_cap = sparse_draft_cap(prefix_cap, permanent, reserve, retire.is_some());
            draft_cap = draft_cap.min(prefix_cap);
        }
        #[cfg(windows)]
        if release && let Some(now) = available_mib() {
            eprintln!("После загрузки весов на Arc свободно {now} МиБ ОЗУ");
        }
        eprintln!(
            "B390 · SIMD{width} · загрузка ×{load_width} · Vulkan {budget} МиБ · свободная ОЗУ {ram} МиБ · размещено {used} МиБ, {} матриц, эксперты {}/40 слоёв",
            dense.len(),
            experts.len()
        );
        Ok(Self {
            stream_layers,
            placement225,
            // Keep the same reduction order for a streamed graph as for
            // resident weights. The CPU fallback remains available for A/B.
            stream_prefill: stream_layers > 0
                && std::env::var_os("ISKRA_STREAM_PREFILL").is_none_or(|s| s != "0"),
            prediction: Prediction::Standard,
            graph: None,
            prepared_draft: None,
            prepared_rank,
            sparse_transition: None,
            reversed: graph,
            margin_mib: draft_cap.saturating_sub(used + 32),
            prefix_margin_mib: prefix_cap.saturating_sub(used + 32),
            retire,
            retired: false,
            device,
            dense,
            experts,
            failed: AtomicBool::new(false),
            xmx,
            used,
            width,
            dispatched: Default::default(),
            #[cfg(windows)]
            file_reads,
        })
    }
    pub(crate) fn needs_retirement(&self) -> bool {
        self.retire.is_some()
    }
    pub(crate) fn iq_aligned(&self) -> bool {
        self.experts
            .first()
            .is_some_and(|[gate, _, _]| gate.is_iq_aligned())
    }
    pub(crate) fn release_prefix(&mut self) {
        self.discard_prepared_draft();
        if let Some((keep, used)) = self.retire.take() {
            assert!(!self.graph.as_ref().is_some_and(|g| g.enabled));
            // Drop recorded bindings before releasing their matrix owners.
            self.graph = None;
            // Keep the surviving triplets in their original GPU layout.
            // Gpu::moe validates both matrices and selects the matching
            // single or paired kernel without re-reading the GGUF file.
            self.experts.truncate(keep);
            self.used = used;
            self.retired = true;
            self.margin_mib = 0;
            self.prefix_margin_mib = 0;
            eprintln!(
                "Длинный контекст · граф освобождён · Arc {keep}/40 слоёв · {used} МиБ весов"
            );
        }
    }
    #[allow(dead_code)]
    pub fn draft_budget_mib(&self) -> u64 {
        // Check live free memory as well, since other applications can
        // allocate during the model upload. Never raise --gpu-mib.
        let sparse = self
            .graph
            .as_ref()
            .and_then(|g| g.active_sparse_reserve_mib());
        let Some(ram) = available_mib() else {
            return if sparse.is_some() { 0 } else { self.margin_mib };
        };
        let headroom = ram.saturating_sub(1536 + 96);
        if self.graph.as_ref().is_some_and(|graph| graph.enabled) {
            live_verifier_budget(self.prefix_margin_mib, ram, sparse)
        } else {
            self.margin_mib.min(headroom)
        }
    }
    #[cfg(windows)]
    pub(crate) fn refresh_draft_budget(&self, file: &GgufFile, required: u64) -> u64 {
        let current = self.draft_budget_mib();
        if current >= required || self.prefix_margin_mib < required {
            return current;
        }
        if !self.release_mapped_weights(file) {
            return current;
        }
        self.draft_budget_mib()
    }
    #[cfg(windows)]
    pub(crate) fn release_mapped_weights(&self, file: &GgufFile) -> bool {
        if std::env::var_os("ISKRA_RELEASE_PAGES").is_some_and(|s| s != "1") {
            return false;
        }
        // A previous prefill or CPU draft may have faulted these back in.
        // Only hint at this process's read-only GGUF mapping for resident
        // tensors and draft weights. Never touch PLE, KV or Vulkan buffers.
        for t in &file.tensors {
            if t.n_bytes >= MIB / 2
                && (self.resident(&t.name).is_some() || t.name.starts_with("blk.40."))
            {
                release_file_pages(file.tensor_data(t));
            }
        }
        true
    }
    pub fn suffix_start(&self) -> usize {
        if self.reversed {
            self.placement225.first(self.experts.len(), self.retired)
        } else {
            40
        }
    }
    fn expert(&self, il: usize) -> Option<&[Matrix; 3]> {
        self.experts
            .get(self.placement225.slots.get(il).copied().flatten()?)
    }
    pub fn resident(&self, name: &str) -> Option<&Matrix> {
        if let Some(m) = self.dense.get(name) {
            return Some(m);
        }
        let mut pieces = name.split('.');
        if pieces.next()? != "blk" {
            return None;
        }
        let layer: usize = pieces.next()?.parse().ok()?;
        let tensor = match pieces.next()? {
            "ffn_gate_exps" => 0,
            "ffn_up_exps" => 1,
            "ffn_down_exps" => 2,
            _ => return None,
        };
        Some(&self.expert(layer)?[tensor])
    }
    pub fn metrics(&self) -> serde_json::Value {
        let mut metrics = serde_json::json!({"prefix_retired":self.retired,"iq_aligned":self.iq_aligned(),"long_context_moe_layers":self.retire.map_or(self.experts.len(),|p|p.0),"planar":self.dense.values().filter(|m| m.is_planar()).count(),"graph":self.graph.as_ref().map(|g|g.metrics()),"width":self.width,"available_mib_at_start":self.device.budget_mib(),"weights_mib":self.used,"moe_layers":self.experts.len(),"dense":self.dense.len(),"failed":self.failed.load(Relaxed),"gemv":self.dispatched[0].load(Relaxed),"xmx":self.dispatched[1].load(Relaxed),"moe":self.dispatched[2].load(Relaxed)});
        if let Some(startup) = &self.prepared_draft {
            metrics["prepare_draft"] = startup.metrics();
        }
        if let Some(transition) = &self.sparse_transition {
            metrics["sparse_transition"] = transition.clone();
        }
        #[cfg(windows)]
        if let Some(io) = &self.file_reads {
            metrics["expert_file_reads"] = io.metrics();
        }
        metrics
    }
    pub fn reset_metrics(&mut self) {
        if let Some(g) = &mut self.graph {
            g.reset();
            self.sparse_transition = None;
        }
        self.clear_dispatch_counts();
    }
    pub fn reset_turn_counters(&mut self) {
        if let Some(g) = &mut self.graph {
            g.reset_turn_counters();
        }
        self.clear_dispatch_counts();
    }
    fn clear_dispatch_counts(&self) {
        for c in &self.dispatched {
            c.store(0, Relaxed);
        }
    }
    pub fn try_mv(&self, t: &TensorInfo, x: &[f32], out: &mut [f32]) -> Result<bool> {
        if self.failed.load(Relaxed) || t.n_bytes < 8 * MIB {
            return Ok(false);
        }
        let Some(m) = self.dense.get(&t.name) else {
            return Ok(false);
        };
        self.device.matvec(m, x, out)?;
        self.dispatched[0].fetch_add(1, Relaxed);
        Ok(true)
    }
    pub fn try_mm(&self, t: &TensorInfo, x: &[f32], out: &mut [f32]) -> Result<bool> {
        if !self.xmx || self.failed.load(Relaxed) {
            return Ok(false);
        }
        let Some(m) = self.dense.get(&t.name) else {
            return Ok(false);
        };
        if !self.device.supports_matmul(m) {
            return Ok(false);
        }
        self.device.matmul(m, x, out)?;
        self.dispatched[1].fetch_add(1, Relaxed);
        Ok(true)
    }
    pub fn try_experts(
        &self,
        file: &GgufFile,
        il: usize,
        x: &[f32],
        ids: &[usize],
        coeffs: &[f32],
        out: &mut [f32],
    ) -> Result<bool> {
        if self.failed.load(Relaxed) {
            return Ok(false);
        }
        let Some([g, u, d]) = self.expert(il) else {
            // Ordinary input runs before the graph is enabled. Graph
            // prefill already sources its own expert arena.
            if self.stream_prefill
                && self.placement225.streamed.contains(&il)
                && !self.retired
                && self.graph.is_some()
            {
                self.stream_prompt_experts(file, il, x, ids, coeffs, out)?;
                return Ok(true);
            }
            return Ok(false);
        };
        self.device.moe(g, u, d, x, ids, coeffs, out)?;
        self.dispatched[2].fetch_add(1, Relaxed);
        Ok(true)
    }
    pub fn disable_after_error(&self, error: anyhow::Error) {
        if !self.failed.swap(true, Relaxed) {
            eprintln!("Ошибка Vulkan, дальнейшие вычисления на CPU: {error:#}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn release_only_whole_layers_and_keep_suffix_order() {
        let layers = [3 * MIB, 4 * MIB, 2 * MIB];
        assert_eq!(long_suffix(8 * MIB, layers, 7), None);
        assert_eq!(long_suffix(8 * MIB, layers, 8), Some((0, 8)));
        assert_eq!(long_suffix(8 * MIB, layers, 14), Some((1, 11)));
        assert_eq!(long_suffix(8 * MIB, layers, 15), Some((2, 15)));
        assert_eq!(long_suffix(8 * MIB, layers, 17), Some((3, 17)));
    }
    #[test]
    fn live_upload_respects_graph_user_and_os() {
        let paid = 16000 * MIB + 100;
        assert_eq!(live_cap(0, 23655, 65536, 409, paid, 3000), 16295);
        assert_eq!(live_cap(16100, 23655, 65536, 409, paid, 3000), 16100);
        assert_eq!(live_cap(0, 17000, 65536, 409, paid, 6000), 16079);
        assert_eq!(live_cap(0, 23655, 262144, 409, paid, 3000), 14015);
    }
    #[test]
    fn sparse_draft_leaves_room_for_retained_graph_and_full_kv() {
        let permanent = limit(0, 23655, 21 * 1024, 65536);
        assert_eq!(permanent, 19208);
        let cap = sparse_draft_cap(22000, permanent, 486, false);
        assert_eq!(cap - 18496 - 32, 194);
        assert_eq!(sparse_draft_cap(18700, permanent, 486, false), 18700);
        assert_eq!(sparse_draft_cap(22000, permanent, 486, true), 22000);
        assert_eq!(sparse_draft_cap(22000, 480, 486, false), 0);
    }
    #[test]
    fn active_sparse_graph_keeps_its_guard_while_loading_nextn() {
        assert_eq!(live_verifier_budget(1800, 2157, None), 1037);
        assert_eq!(live_verifier_budget(1800, 2157, Some(1584)), 477);
        assert_eq!(live_verifier_budget(311, 2157, Some(1584)), 311);
        for free in 0..4096 {
            let b = live_verifier_budget(1800, free, Some(1584));
            assert!(b <= prefix_budget(1800, free));
            assert!(b == 0 || free - b >= 1584 + 96);
            assert_eq!(
                live_verifier_budget(1800, free, None),
                prefix_budget(1800, free)
            );
        }
    }
    #[test]
    fn draft_live_budget_respects_both_caps() {
        assert_eq!(prefix_budget(700, 2191), 700);
        assert_eq!(prefix_budget(700, 1707), 587);
        assert_eq!(prefix_budget(500, 1707), 500);
        assert_eq!(prefix_budget(700, 1000), 0);
    }
    #[test]
    fn capacity_follows_ram_and_vulkan() {
        assert_eq!(limit(0, 23655, 16000, 262144), 11424);
        assert_eq!(limit(1536, 23655, 16000, 262144), 1536);
        assert_eq!(limit(0, 3000, 24000, 262144), 2488);
        assert_eq!(limit(0, 23655, 4000, 262144), 0);
    }
}
