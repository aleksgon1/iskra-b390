//! Optional output ranking for measured short verification programs only.
//! In audit mode the original full head still owns every token decision.
use super::*;

const VOCAB: usize = 248320;
const KEEP: usize = 3880;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Audit,
    Trial,
    Paired,
}
#[derive(Default)]
struct Counts {
    calls: [usize; 3],
    rows: usize,
    checked: usize,
    missed: usize,
    consumed: usize,
    changed: usize,
    score_differences: usize,
    max_error: f32,
    top: [usize; 4],
}
pub(super) struct Screen {
    mode: Mode,
    active: bool,
    indices: [usize; 3],
    ids: Slot,
    values: Slot,
    pub(super) winner: Slot,
    pack_s: f64,
    variants: String,
    count: Counts,
}

pub(super) fn unkey(bits: u32) -> f32 {
    f32::from_bits(if bits >> 31 != 0 {
        bits ^ 0x8000_0000
    } else {
        !bits
    })
}

impl Screen {
    pub(super) fn create(
        mode: &str,
        p: &mut Plan,
        m: &Qwen4Exec,
        starts: &mut Vec<usize>,
        dispatches: &[usize],
    ) -> Result<Self> {
        let mode = match mode {
            "audit" => Mode::Audit,
            "trial" => Mode::Trial,
            "paired" => Mode::Paired,
            _ => anyhow::bail!("invalid ISKRA_SCREEN"),
        };
        ensure!(
            p.states.contains_key(&StateKey::Choice)
                && m.output.info.ty == GgmlType::Q6K
                && m.output.k() == 2048
                && m.output.rows() == VOCAB
        );
        let hidden = p.states[&StateKey::Hidden];
        let logits = p.states[&StateKey::Logits];
        let info = m.g.tensor("output.weight").context("output weight")?;
        let start = Instant::now();
        let raw = m.g.tensor_data(info);
        let data = screen_pack::pack(raw, VOCAB)?;
        #[cfg(windows)]
        crate::device::release_file_pages(raw);
        let pack_s = start.elapsed().as_secs_f64();
        ensure!(data.len() == VOCAB * 544);
        let weights = p.add(Source::PackedScreen(data));
        let input = p.add(Source::Scratch(512 * 4));
        let scales = p.add(Source::Scratch(8 * 4));
        let approx = p.add(Source::Scratch(VOCAB * 4));
        let candidates = |p: &mut Plan| {
            p.add(if mode == Mode::Audit {
                Source::State(KEEP * 4)
            } else {
                Source::Scratch(KEEP * 4)
            })
        };
        let ids = candidates(p);
        let values = candidates(p);
        let winner = p.add(Source::State(8));
        let mut indices = [0; 3];
        let variants = std::env::var("ISKRA_SCREEN_KERNELS").unwrap_or_else(|_| "fll".to_owned());
        ensure!(
            variants.len() == 3 && variants.bytes().all(|v| matches!(v, b'f' | b'l' | b'b')),
            "expected one of f, l, b for each of widths 2,3,4"
        );
        for n in 2..=4usize {
            let ix = verify::program_index(n);
            let first = starts[ix];
            let end = first + dispatches[ix];
            let [head, tiles, choose] = &p.ops[end - 3..end] else {
                unreachable!()
            };
            ensure!(
                matches!(head.kernel, "dual_q6" | "speed_multi_q6")
                    && head.inputs.len() == 3
                    && head.push == [n as u32, VOCAB as u32, 2048, 4, 2048, VOCAB as u32]
                    && head.inputs[1..] == [hidden, logits]
                    && matches!(&p.resources[head.inputs[0].0],Source::Weight(name) if name=="output.weight")
                    && tiles.kernel == "argmax_tiles"
                    && choose.kernel == "argmax_merge",
                "wrong width-{n} output kernel {} {:?}",
                head.kernel,
                head.push
            );
            let output = head.inputs[0];
            indices[n - 2] = starts.len();
            starts.push(p.ops.len());
            p.ops.extend_from_within(first..end - 3);
            let w = n as u32;
            p.op("screen_hidden", [8, w, 1], &[hidden, input, scales], &[]);
            let slots = &[weights, input, scales, approx];
            let grid = [31040, 1, 1];
            match variants.as_bytes()[n - 2] {
                b'f' => p.op(
                    ["screen_fixed2", "screen_fixed3", "screen_fixed4"][n - 2],
                    grid,
                    slots,
                    &[],
                ),
                b'l' => p.op(
                    ["screen_loop2", "screen_loop3", "screen_loop4"][n - 2],
                    grid,
                    slots,
                    &[8],
                ),
                _ => p.op("screen_score", grid, slots, &[w]),
            }
            p.op("screen_select", [970, w, 1], &[approx, ids], &[]);
            p.op(
                "screen_rerank",
                [485, w, 1],
                &[output, hidden, ids, values],
                &[],
            );
            p.op("screen_choose", [1, w, 1], &[ids, values, winner], &[]);
            if mode == Mode::Audit {
                p.ops.extend_from_within(end - 3..end);
            }
        }
        eprintln!(
            "B390 · отбор словаря · 248320 → 3880 · {:.3} с · {}",
            pack_s,
            if mode == Mode::Audit {
                "полная сверка"
            } else {
                "приближённый эксперимент"
            }
        );
        Ok(Self {
            mode,
            active: mode != Mode::Paired,
            indices,
            ids,
            values,
            winner,
            pack_s,
            variants,
            count: Counts::default(),
        })
    }

    pub(super) fn select(&mut self, trial: bool) {
        self.active = self.mode != Mode::Paired || trial
    }
    pub(super) fn clear(&mut self) {
        self.count = Counts::default();
    }
    pub(super) fn program(&self, n: usize) -> Option<usize> {
        (self.active && (2..=4).contains(&n)).then(|| self.indices[n - 2])
    }
    pub(super) fn audit(&self) -> bool {
        self.mode == Mode::Audit
    }
    pub(super) fn metrics(&self) -> serde_json::Value {
        let c = &self.count;
        serde_json::json!({
            "mode":match self.mode{Mode::Audit=>"audit",Mode::Trial=>"trial",Mode::Paired=>"paired"},
            "active":self.active,"pack_s":self.pack_s,"screen_bytes":VOCAB*544,"reranked":KEEP,"kernels":self.variants,
            "width_calls":c.calls,"rows":c.rows,"checked":c.checked,"misses":c.missed,
            "checked_committed":c.consumed,"committed_misses":c.changed,"q6_bit_differences":c.score_differences,
            "max_q6_error":c.max_error,"winner_by_position_in_group":c.top
        })
    }
    pub(super) fn record(
        &mut self,
        seq: &mut Sequence,
        n: usize,
        best: usize,
        reference: Slot,
        logits: Slot,
    ) -> Result<()> {
        self.count.calls[n - 2] += 1;
        self.count.rows += n;
        if !self.audit() {
            return Ok(());
        }
        let exact = seq.state(reference)[..n].to_vec();
        let rank = seq.state(self.winner)[..8].to_vec();
        let ids = seq.state(self.ids)[..KEEP * n].to_vec();
        let values = seq.state(self.values)[..KEEP * n].to_vec();
        let full = seq.state(logits);
        let c = &mut self.count;
        for j in 0..n {
            let want = exact[j].to_bits() as usize;
            let got = rank[j].to_bits() as usize;
            ensure!(want < VOCAB && got < VOCAB, "no valid winner for screening");
            let mut peak = f32::NEG_INFINITY;
            let mut winning = usize::MAX;
            let mut found = None;
            for i in 0..KEEP {
                let k = j * KEEP + i;
                let id = ids[k].to_bits() as usize;
                ensure!(id < VOCAB && values[k].is_finite(), "invalid rerank item");
                if id == want {
                    ensure!(found.is_none(), "duplicate");
                    found = Some(i % 4)
                }
                let target = full[j * VOCAB + id];
                ensure!(target.is_finite());
                if target.to_bits() != values[k].to_bits() {
                    c.score_differences += 1;
                    c.max_error = c.max_error.max((target - values[k]).abs());
                }
                if values[k].total_cmp(&peak).is_gt()
                    || (values[k].to_bits() == peak.to_bits() && id < winning)
                {
                    peak = values[k];
                    winning = id;
                }
            }
            ensure!(
                got == winning && peak.to_bits() == unkey(rank[4 + j].to_bits()).to_bits(),
                "invalid score reduction"
            );
            if let Some(i) = found {
                c.top[i] += 1;
            }
            c.checked += 1;
            c.missed += usize::from(want != got);
            if j <= best {
                c.consumed += 1;
                c.changed += usize::from(want != got);
            }
        }
        Ok(())
    }
}

#[test]
fn decode_total_order_key() {
    for v in [-6.5f32, -0., 0., 1.25, 40.] {
        let key = v.to_bits()
            ^ if v.is_sign_negative() {
                u32::MAX
            } else {
                0x80000000
            };
        assert_eq!(unkey(key).to_bits(), v.to_bits());
    }
    assert!(!unkey(0).is_finite());
}
