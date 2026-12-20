//! The draft can rank its static shortlist without changing the target.
//! Dynamic extensions always receive their original Q6_K score.
use super::*;

const ROWS: usize = 32768;
const ROW_BYTES: usize = 1680;
const RERANK: usize = 512 + extend_vocab::EXTRA;

pub(super) fn pack(net: &Qwen4Exec, subset: &[u32]) -> Result<Vec<u8>> {
    ensure!(subset.len() == ROWS && net.output.info.ty == GgmlType::Q6K && net.output.k() == 2048);
    let data = net.data(&net.output);
    ensure!(data.len() == net.output.rows() * ROW_BYTES);
    // Static IDs are sparse. Let Windows batch the page-ins instead of
    // forcing a fault for each selected range after the original upload.
    #[cfg(windows)]
    if std::env::var_os("ISKRA_READAHEAD").is_none_or(|v| v != "0") {
        crate::gpu::prefetch_tensor(data);
    }
    let mut raw = Vec::new();
    raw.try_reserve_exact(ROWS * ROW_BYTES)?;
    for &id in subset {
        let start = id as usize * ROW_BYTES;
        raw.extend_from_slice(
            data.get(start..start + ROW_BYTES)
                .context("invalid NextN token id")?,
        );
    }
    #[cfg(windows)]
    crate::device::release_file_pages(data);
    crate::engine::graph::screen_pack::pack(&raw, ROWS)
}

pub(super) struct Screen {
    pub vocab: Slot,
    pub mode: String,
    audit: Option<Slot>,
    checks: usize,
    errors: usize,
    margins: usize,
    calls: usize,
    pub control: Vec<Op>,
    tail: usize,
}
impl Screen {
    pub fn build<'a>(
        p: &mut Builder<'a>,
        mode: String,
        data: &'a [u8],
        output: Slot,
        mixed: Slot,
        result: Slot,
    ) -> Result<Self> {
        ensure!(matches!(mode.as_str(), "trial" | "paired" | "audit") && data.len() == ROWS * 544);
        let control = p.ops.split_off(p.ops.len() - 2);
        ensure!(control[0].kernel == "draft_logits" && control[1].kernel == "draft_pick_margin");
        let start = p.ops.len();
        let weights = p.add(Resource::Bytes(data));
        let packed = p.scratch(512);
        let scales = p.scratch(8);
        let approx = p.scratch(ROWS);
        let selected = p.scratch(512);
        let ids = p.scratch(RERANK);
        let scores = p.scratch(RERANK);
        let audit = (mode == "audit").then(|| p.add(Resource::State(2)));
        let vocab = p.add(Resource::State(ROWS + extend_vocab::EXTRA));
        p.op("screen_hidden", 8, 1, &[mixed, packed, scales], &[]);
        p.op(
            "draft_screen_score",
            4096,
            1,
            &[weights, packed, scales, approx],
            &[],
        );
        p.op("screen_select", 128, 1, &[approx, selected], &[]);
        p.op("draft_screen_ids", 6, 1, &[vocab, selected, ids], &[]);
        p.op(
            "draft_logits",
            RERANK as u32 / 8,
            1,
            &[output, mixed, ids, scores],
            &[],
        );
        p.op(
            "draft_pick_margin",
            1,
            1,
            &[scores, ids, audit.unwrap_or(result)],
            &[RERANK as u32],
        );
        let tail = p.ops.len() - start;
        if audit.is_some() {
            p.ops.extend_from_slice(&control);
        }
        Ok(Self {
            vocab,
            mode,
            audit,
            checks: 0,
            errors: 0,
            margins: 0,
            calls: 0,
            control,
            tail,
        })
    }

    pub fn alternate(&self, ops: &mut Vec<Op>, starts: &mut Vec<usize>) -> Result<usize> {
        let offset = starts.len();
        let end = ops.len();
        for i in 0..offset {
            let first = starts[i];
            starts.push(ops.len());
            if i + 1 == offset {
                // The last program only warms K/V.
                ops.extend_from_within(first..end);
            } else {
                let last = starts[i + 1];
                ensure!(
                    last >= first + self.tail && ops[last - self.tail].kernel == "screen_hidden"
                );
                ops.extend_from_within(first..last - self.tail);
                ops.extend_from_slice(&self.control);
            }
        }
        Ok(offset)
    }
    pub fn reset(&mut self) {
        self.checks = 0;
        self.errors = 0;
        self.margins = 0;
        self.calls = 0;
    }
    pub fn record(&mut self, seq: &mut Sequence, result: Slot) -> Result<()> {
        self.calls += 1;
        if let Some(audit) = self.audit {
            let [a, b] = seq
                .state(audit)
                .first_chunk::<2>()
                .copied()
                .context("draft audit")?;
            let reference = seq.state(result);
            ensure!((a.to_bits() as usize) < 248320 && b.is_finite());
            self.errors += usize::from(reference[0].to_bits() != a.to_bits());
            self.margins += usize::from(reference[1].to_bits() != b.to_bits());
            self.checks += 1;
        }
        Ok(())
    }
    pub fn metrics(&self, active: bool) -> serde_json::Value {
        serde_json::json!({"mode":self.mode,"active":active,"calls":self.calls,"checked":self.checks,
            "misses":self.errors,"margin_changes":self.margins,"reranked":RERANK,"screen_bytes":ROWS*544})
    }
}
