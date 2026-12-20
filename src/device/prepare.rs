//! Optional overlap of the target graph build and NextN expert uploads.
//! The worker touches only read-only GGUF ranges and private mapped buffers.
//! Recording and submitting Vulkan commands stays on the original thread.
use super::{
    Format, GgufFile, Gpu, MIB, Matrix, Offload, TensorInfo, available_mib, prefix_budget,
};
use crate::engine::{Qwen4Exec, graph::Decoder, has_embedded_mtp};
use anyhow::{Context, Result, ensure};
use ocak_gguf::GgmlType;
use std::sync::Mutex;
use std::time::Instant;

const EXPERT_MIB: u64 = 176;
const TRIPLET_MIB: u64 = 3 * EXPERT_MIB;
type Triplet = [Matrix; 3];

#[derive(Default)]
pub(super) struct Startup {
    status: &'static str,
    budget_mib: u64,
    required_mib: u64,
    upload_s: f64,
    overlap_s: f64,
    experts: Mutex<Option<Triplet>>,
}

impl Startup {
    pub(super) fn metrics(&self) -> serde_json::Value {
        serde_json::json!({
            "status": self.status, "budget_mib": self.budget_mib,
            "required_mib": self.required_mib, "upload_s": self.upload_s,
            "overlap_s": self.overlap_s,
            "pending": self.experts.lock().unwrap().is_some()
        })
    }
}

pub(crate) fn required_mib(file: &GgufFile) -> u64 {
    // Block 40 plus scratch, KV, normalization, output indices and padding.
    let weights: u64 = file
        .tensors
        .iter()
        .filter(|t| t.name.starts_with("blk.40."))
        .map(|t| t.n_bytes)
        .sum();
    weights.div_ceil(MIB) + 20
}

pub(crate) fn upload(gpu: &Gpu, file: &GgufFile, info: &TensorInfo) -> Result<Matrix> {
    ensure!(
        info.ty == GgmlType::Q5K && info.n_bytes == EXPERT_MIB * MIB,
        "MTP: expected Q5_K experts"
    );
    let bytes = file.tensor_data(info);
    let uploaded = gpu.upload(bytes, info.n_rows(), info.n_cols(), Format::Q5K)?;
    #[cfg(windows)]
    if std::env::var_os("ISKRA_RELEASE_PAGES").is_none_or(|s| s == "1") {
        super::release_file_pages(bytes);
    }
    Ok(uploaded)
}

fn upload_triplet(gpu: &Gpu, file: &GgufFile) -> Result<Triplet> {
    let one = |name: &str, cols: u64, rows: u64| -> Result<Matrix> {
        let t = file.tensor(name).context("Missing MTP experts")?;
        ensure!(t.ne == [cols, rows, 256, 1], "Invalid shape for {name}");
        upload(gpu, file, t)
    };
    Ok([
        one("blk.40.ffn_gate_exps.weight", 2048, 512)?,
        one("blk.40.ffn_up_exps.weight", 2048, 512)?,
        one("blk.40.ffn_down_exps.weight", 512, 2048)?,
    ])
}

fn startup_budget(margin: u64, free: u64, graph_mib: u64, trim: bool) -> u64 {
    // Only one GGUF range at a time when pages are released between uploads.
    let staging = if trim { EXPERT_MIB } else { TRIPLET_MIB };
    prefix_budget(margin, free.saturating_sub(graph_mib + staging))
}

fn resident_budget(margin: u64, free: u64) -> u64 {
    // Credit already resident bytes to live RAM only, never to --gpu-mib.
    prefix_budget(margin, free.saturating_add(TRIPLET_MIB))
}

impl Offload {
    pub(crate) fn build_with_draft(
        &mut self,
        file: &GgufFile,
        model: &Qwen4Exec,
        width: usize,
    ) -> Result<()> {
        let build = |off: &Self| Decoder::new(model, off, width);
        let trim = std::env::var_os("ISKRA_RELEASE_PAGES").is_none_or(|s| s == "1");
        let mut startup = Startup {
            budget_mib: startup_budget(
                self.prefix_margin_mib,
                available_mib().unwrap_or(0),
                Self::graph_reserve(Self::graph_width(width + 1)),
                trim,
            ),
            required_mib: required_mib(file),
            ..Default::default()
        };
        let mode = std::env::var("ISKRA_STREAM_DRAFT").unwrap_or_else(|_| "auto".into());
        startup.status = if self.stream_layers != 0
            || self.suffix_start() != 0
            || !matches!(mode.as_str(), "auto" | "0")
            || !has_embedded_mtp(file)
        {
            "ineligible"
        } else if startup.budget_mib < startup.required_mib {
            "low_memory"
        } else {
            "pending"
        };
        if startup.status == "pending" {
            let gpu = &self.device;
            let graph = std::thread::scope(|scope| {
                let worker = std::thread::Builder::new().spawn_scoped(scope, move || {
                    let start = Instant::now();
                    let result = upload_triplet(gpu, file);
                    (start, Instant::now(), result)
                });
                let begin = Instant::now();
                let graph = build(self);
                let end = Instant::now();
                match worker.ok().and_then(|h| h.join().ok()) {
                    Some((start, stop, result)) => {
                        startup.upload_s = (stop - start).as_secs_f64();
                        startup.overlap_s = stop
                            .min(end)
                            .saturating_duration_since(start.max(begin))
                            .as_secs_f64();
                        match result {
                            Ok(triplet) => {
                                *startup.experts.get_mut().unwrap() = Some(triplet);
                                startup.status = "ready";
                            }
                            Err(err) => {
                                eprintln!("MTP · предварительная загрузка не удалась: {err:#}");
                                startup.status = "upload_failed";
                            }
                        }
                    }
                    None => startup.status = "worker_failed",
                }
                graph
            });
            self.graph = Some(match graph {
                Ok(g) => g,
                Err(_) => {
                    // If the allocations competed, release the entire triplet
                    // before retrying the original graph in isolation.
                    drop(startup.experts.get_mut().unwrap().take());
                    startup.status = "serial_retry";
                    build(self)?
                }
            });
            if startup.status == "ready"
                && resident_budget(self.prefix_margin_mib, available_mib().unwrap_or(0))
                    < startup.required_mib
            {
                drop(startup.experts.get_mut().unwrap().take());
                startup.status = "low_memory_after_build";
            }
        } else {
            self.graph = Some(build(self)?);
        }
        self.prepared_draft = Some(startup);
        Ok(())
    }

    #[cfg(windows)]
    pub(crate) fn prepared_pending(&self) -> bool {
        self.prepared_draft
            .as_ref()
            .is_some_and(|s| s.experts.lock().unwrap().is_some())
    }
    pub(crate) fn discard_prepared_draft(&self) -> bool {
        self.prepared_draft
            .as_ref()
            .is_some_and(|s| s.experts.lock().unwrap().take().is_some())
    }

    pub(crate) fn take_prepared_draft(&self, required: u64) -> Option<(Triplet, u64)> {
        let triplet = self
            .prepared_draft
            .as_ref()?
            .experts
            .lock()
            .unwrap()
            .take()?;
        let budget = resident_budget(self.prefix_margin_mib, available_mib()?);
        // This is called after prefill, possibly well after initialization.
        // Drop the triplet before the ordinary budget refresh on any miss.
        (budget >= required).then_some((triplet, budget))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserves_target_and_gguf_pages_before_upload() {
        // 1120 OS/KV + 480 target graph + 176 mapped + 600 draft
        assert_eq!(startup_budget(1000, 2376, 480, true), 600);
        assert_eq!(startup_budget(1000, 2375, 480, true), 599);
        assert_eq!(startup_budget(1000, 2376, 480, false), 248);
        assert_eq!(startup_budget(500, 3000, 480, true), 500);
        assert_eq!(startup_budget(1000, 0, 480, true), 0);
    }

    #[test]
    fn live_credit_is_once_and_cannot_raise_user_limit() {
        assert_eq!(resident_budget(1000, 1192), 600);
        assert_eq!(resident_budget(1000, 1191), 599);
        assert_eq!(resident_budget(520, 4096), 520);
        assert_eq!(resident_budget(1000, 500), 0);
    }
}
