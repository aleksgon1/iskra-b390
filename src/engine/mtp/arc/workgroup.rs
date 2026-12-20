//! Re-map the completed NextN programs. Warm prefixes, the streamed suffix
//! and the optional shortlist are all built from the original entry names.
use super::*;

pub(super) struct Workgroups {
    control: Option<usize>,
    pub base: usize,
    plans: Vec<[u32; 5]>,
    calls: [u64; 5],
}

fn replace(op: &mut Op) -> Result<Option<usize>> {
    let (index, kernel, groups) = match op.kernel {
        "main" if op.push.get(3) == Some(&(Format::Q5K as u32)) => {
            (0, "draft_q5_256", [op.push[1].div_ceil(8), 1, 1])
        }
        "draft_eh" => (1, "draft_eh_256", [256, 1, 1]),
        "draft_gate" => (2, "draft_gate_256", [64, 8, 1]),
        "draft_down" => (3, "draft_down_256", [256, 1, 1]),
        "draft_screen_score" => (4, "draft_screen_score_256", [4096, 1, 1]),
        _ => return Ok(None),
    };
    // The Q5 projection alone has a tail guard. The four fixed-size
    // dispatches must have exactly two complete WG128s per new workgroup.
    ensure!(
        op.groups == groups,
        "unexpected NextN dispatch for {kernel}"
    );
    op.groups[0] = groups[0].div_ceil(2);
    op.kernel = kernel;
    Ok(Some(index))
}

impl Workgroups {
    pub fn build(ops: &mut Vec<Op>, starts: &mut Vec<usize>, paired: bool) -> Result<Self> {
        let end = ops.len();
        let n = starts.len();
        // The optional control reuses the original buffers and commands,
        // including the warm-only program and (when present) stream suffix.
        if paired {
            for i in 0..n {
                starts.push(end + starts[i]);
            }
            ops.extend_from_within(..);
        }
        let mut plans = vec![[0; 5]; starts.len()];
        for i in 0..n {
            let to = starts.get(i + 1).copied().unwrap_or(end);
            for op in &mut ops[starts[i]..to] {
                if let Some(index) = replace(op)? {
                    plans[i][index] += 1;
                }
            }
        }
        Ok(Self {
            control: paired.then_some(n),
            base: 0,
            plans,
            calls: [0; 5],
        })
    }

    pub fn select(&mut self, trial: Option<bool>) {
        self.base = if trial == Some(false) {
            self.control.unwrap_or(0)
        } else {
            0
        };
    }

    pub fn record(&mut self, program: usize) {
        for (count, n) in self.calls.iter_mut().zip(self.plans[program]) {
            *count += u64::from(n);
        }
    }

    pub fn reset(&mut self) {
        self.calls = [0; 5];
        self.base = 0;
    }

    pub fn metrics(&self) -> serde_json::Value {
        let [q5, eh, gate, down, score] = self.calls;
        serde_json::json!({
            "active": self.base == 0,
            "paired": self.control.is_some(),
            "threads": if self.base == 0 { 256 } else { 128 },
            "dispatches": self.calls.iter().sum::<u64>(),
            "q5": q5, "eh": eh, "gate": gate, "down": down, "screen_score": score,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(kernel: &'static str, x: u32, y: u32, push: &[u32]) -> Op {
        Op {
            kernel,
            groups: [x, y, 1],
            inputs: vec![Slot(2), Slot(5), Slot(9)],
            push: push.to_vec(),
        }
    }

    #[test]
    fn wg256_keeps_control_commands_and_counts_replayed_prefix_and_suffix() -> Result<()> {
        let mut ops = vec![
            op("draft_eh", 256, 1, &[]),
            op("main", 33, 1, &[0, 260, 8192, 3]),
            op("main", 1024, 1, &[0, 8192, 256, 3]),
            op("main", 256, 1, &[0, 2048, 4096, 4]),
            op("draft_gate", 64, 8, &[]),
            op("draft_down", 256, 1, &[]),
            op("screen_hidden", 8, 1, &[]),
            op("draft_screen_score", 4096, 1, &[]),
            op("draft_pick_margin", 1, 1, &[768]),
        ];
        let original = ops.clone();
        let mut starts = vec![0, 2, 4];
        let mut wg = Workgroups::build(&mut ops, &mut starts, true)?;
        assert_eq!(starts, [0, 2, 4, 9, 11, 13]);
        assert_eq!(ops[1].groups, [17, 1, 1]);
        assert_eq!(ops[2].groups, [512, 1, 1]);
        assert_eq!(ops[3].kernel, "main");
        assert_eq!(ops[4].groups, [32, 8, 1]);
        assert_eq!(ops[6].kernel, "screen_hidden");
        assert_eq!(ops[7].groups, [2048, 1, 1]);
        assert_eq!(ops[8].kernel, "draft_pick_margin");
        for (i, old) in original.iter().enumerate() {
            let control = &ops[i + original.len()];
            assert_eq!(old.groups, control.groups);
            assert_eq!(old.kernel, control.kernel);
            for command in [&ops[i], control] {
                assert_eq!(old.inputs, command.inputs);
                assert_eq!(old.push, command.push);
            }
        }
        wg.select(Some(true));
        for p in [0, 0, 1, 2] {
            wg.record(wg.base + p);
        }
        assert_eq!(wg.calls, [3, 2, 1, 1, 1]);
        wg.reset();
        wg.select(Some(false));
        assert_eq!(wg.base, 3);
        for p in [0, 1, 2] {
            wg.record(wg.base + p);
        }
        assert_eq!(wg.calls, [0; 5]);
        Ok(())
    }

    #[test]
    fn wg256_single_mode_does_not_copy_commands_or_pad_unguarded_kernels() -> Result<()> {
        let mut ops = vec![op("draft_gate", 64, 8, &[])];
        let mut starts = vec![0];
        let mut wg = Workgroups::build(&mut ops, &mut starts, false)?;
        assert_eq!((ops.len(), starts.len()), (1, 1));
        wg.select(Some(false));
        assert_eq!(wg.base, 0);
        assert_eq!(ops[0].kernel, "draft_gate_256");
        assert!(replace(&mut op("draft_gate", 65, 8, &[])).is_err());
        Ok(())
    }
}
