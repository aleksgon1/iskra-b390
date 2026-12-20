//! Replace just the expert kernels in a complete program, including
//! shortened input programs which omit part of the terminal projection.
use super::*;
const WIDTHS: [usize; 5] = [5, 6, 7, 8, 16];

pub(super) struct Wide {
    gate: &'static str,
    down: bool,
    active: bool,
    paired: bool,
    programs: Vec<Option<usize>>,
    calls: [usize; 5],
    prompt_calls: [usize; 5],
}
fn rewrite(ops: &mut [Op], n: u32, gate: &'static str, down: bool) -> Result<()> {
    let mut gates = 0;
    let mut downs = 0;
    for op in ops {
        match op.kernel {
            "moe_gate_grouped" | "iq_quad_gate" => {
                ensure!(
                    op.groups == [64, n * 8, 1] && op.push == [n] && op.inputs.len() == 6,
                    "unexpected expert group {:?}",
                    op.groups
                );
                op.kernel = gate;
                if gate == "wide_group_gate" {
                    op.groups[0] = 32;
                }
                gates += 1;
            }
            "speed_down_tiled" if down => {
                let span = op.groups[0];
                ensure!(
                    (span == n || (span == 8 && n == 16))
                        && op.groups[1..] == [256, 1]
                        && op.push.is_empty()
                        && op.inputs.len() == 7,
                    "unexpected down group"
                );
                op.kernel = "pair_down_direct";
                op.groups[1] = 128;
                downs += span;
            }
            _ => {}
        }
    }
    ensure!(
        gates == 40 && (!down || downs == 40 * n),
        "incomplete expert plan width {n} gate count {gates} down rows {downs}"
    );
    Ok(())
}
impl Wide {
    pub(super) fn create(
        mode: &str,
        p: &mut Plan,
        starts: &mut Vec<usize>,
        prompt: &prompt::Programs,
    ) -> Result<Self> {
        let gate = match mode {
            "full" => "wide_group_gate",
            "half" => "wide_half_gate",
            _ => anyhow::bail!("choose full or half for ISKRA_WIDE_GATE"),
        };
        let paired = std::env::var("ISKRA_TILE_PAIRS").as_deref() == Ok("1");
        let down = std::env::var_os("ISKRA_WIDE_DOWN").is_none_or(|v| v == "1");
        let mut programs = vec![None; starts.len()];
        let original_len = p.ops.len();
        let main = WIDTHS
            .into_iter()
            .map(|n| (Some(verify::program_index(n)), n));
        for (ix, n) in main.chain([
            (prompt.prefix, 16),
            (prompt.last16, 16),
            (prompt.prefix8, 8),
        ]) {
            let Some(ix) = ix else { continue };
            let from = starts[ix];
            let to = if ix + 1 < programs.len() {
                starts[ix + 1]
            } else {
                original_len
            };
            ensure!(programs[ix].is_none() && from < to && to <= original_len);
            if paired {
                let start = p.ops.len();
                programs[ix] = Some(starts.len());
                p.ops.extend_from_within(from..to);
                starts.push(start);
                rewrite(&mut p.ops[start..], n as u32, gate, down)?;
            } else {
                programs[ix] = Some(ix);
                rewrite(&mut p.ops[from..to], n as u32, gate, down)?;
            }
        }
        Ok(Self {
            gate,
            paired,
            down,
            active: !paired,
            programs,
            calls: [0; 5],
            prompt_calls: [0; 5],
        })
    }
    pub(super) fn reset(&mut self) {
        self.calls = [0; 5];
        self.prompt_calls = [0; 5];
    }
    pub(super) fn select(&mut self, trial: bool) {
        self.active = !self.paired || trial;
    }
    pub(super) fn program(&mut self, n: usize, ix: usize, verify: bool) -> Result<usize> {
        if !self.active || n < 5 {
            return Ok(ix);
        }
        let width = WIDTHS
            .iter()
            .position(|&w| w == n)
            .context("unexpected expert width")?;
        let selected = self
            .programs
            .get(ix)
            .copied()
            .flatten()
            .context("missing wide replacement")?;
        if verify {
            self.calls[width] += 1;
        } else {
            self.prompt_calls[width] += 1;
        }
        Ok(selected)
    }
    pub(super) fn metrics(&self) -> serde_json::Value {
        serde_json::json!({"active":self.active,"paired":self.paired,"gate":self.gate,"down":self.down,"calls":self.calls,"prompt_calls":self.prompt_calls})
    }
}
#[test]
fn wide_selection_retains_shortened_prompt_targets() {
    let mut wide = Wide {
        gate: "wide_group_gate",
        paired: true,
        active: false,
        down: true,
        programs: (0..12).map(|x| Some(x + 15)).collect(),
        calls: [0; 5],
        prompt_calls: [0; 5],
    };
    assert_eq!(wide.program(16, 9, false).unwrap(), 9);
    wide.select(true);
    assert_eq!(wide.program(16, 9, false).unwrap(), 24);
    assert_eq!(wide.program(16, 8, true).unwrap(), 23);
    assert_eq!(wide.program(4, 3, true).unwrap(), 3);
    assert!(wide.program(16, 20, true).is_err());
    assert!(wide.program(15, 8, true).is_err());
    assert_eq!(wide.calls, [0, 0, 0, 0, 1]);
    assert_eq!(wide.prompt_calls, wide.calls);
    wide.reset();
    assert_eq!(wide.prompt_calls, [0; 5]);
    assert_eq!(wide.calls, [0; 5]);
}
