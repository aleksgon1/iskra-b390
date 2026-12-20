//! Alternate programs for the common verification widths. Only dispatch
//! topology changes. Resources, prompt execution, recurrent state and
//! the full Q6 output layer are shared with the ordinary graph.
use super::*;

pub(super) struct Tiles {
    spec: String,
    paired: bool,
    pub active: bool,
    pub(super) programs: [Option<usize>; 3],
    edits: [[usize; 7]; 3],
    pub calls: [usize; 3],
}
// Rows are operation families. Each string has a letter for widths 2,3,4.
// c = reference, p = direct pair/group, s = staged (or small Q5/HC).
fn parse(s: &str) -> Result<[[u8; 3]; 7]> {
    let mut modes = [[b'c'; 3]; 7];
    let count = s.split('-').count();
    ensure!(
        count == 4 || count == 7,
        "expected four or seven tile families"
    );
    let mut parts = s.split('-');
    for row in &mut modes[..count] {
        let next = parts.next().context("missing tile family")?;
        ensure!(
            next.len() == 3 && next.bytes().all(|b| matches!(b, b'c' | b'p' | b's')),
            "tile choices must be c, p or s"
        );
        row.copy_from_slice(next.as_bytes());
    }
    ensure!(parts.next().is_none(), "too many tile families");
    Ok(modes)
}
fn rewrite(ops: &mut [Op], n: u32, choices: [[u8; 3]; 7]) -> Result<[usize; 7]> {
    let mut seen = [0usize; 7];
    for op in ops {
        let family = match op.kernel {
            "moe_gate_grouped" | "iq_triple_gate" | "iq_four_gate" => 0,
            "speed_down_tiled" => 1,
            "prefetch4_q8" if op.push.len() == 6 && op.push[1..3] == [8192, 2048] => 2,
            "prefetch4_q8" if op.push.len() == 6 && op.push[1..3] == [2048, 4096] => 3,
            "dual_q5" if op.push.len() == 6 && op.push[1..3] == [12288, 2048] => 4,
            "dual_q5" if op.push.len() == 6 && op.push[1..3] == [2048, 4096] => 5,
            "prefetch_hc_down" => 6,
            _ => continue,
        };
        let mode = choices[family][n as usize - 2];
        if mode == b'c' {
            continue;
        }
        let slm = mode == b's';
        match family {
            0 => {
                ensure!(
                    op.groups == [64, 8 * n, 1] && op.push == [n] && op.inputs.len() == 6,
                    "unexpected gate program"
                );
                op.kernel = if slm { "slm_gate" } else { "group_gate" };
                op.groups[0] = 32;
            }
            1 => {
                ensure!(
                    op.groups == [n, 256, 1] && op.push.is_empty() && op.inputs.len() == 7,
                    "unexpected down program"
                );
                op.kernel = if slm { "slm_down" } else { "pair_down_direct" };
                op.groups[1] = 128;
            }
            4 | 5 => {
                ensure!(
                    op.inputs.len() == 3
                        && op.push[0] == n
                        && op.push[3] == 3
                        && op.groups == [op.push[1] / 16, 1, 1]
                        && op.push[4] >= op.push[2]
                        && op.push[5] >= op.push[1],
                    "unexpected Q5 projection {:?}",
                    op.push
                );
                op.kernel = if slm { "single_q5" } else { "vector_q5" };
                if slm {
                    op.groups[0] *= 2;
                }
            }
            6 => {
                ensure!(
                    op.push == [n] && op.groups == [33, 1, 1] && op.inputs.len() == 4,
                    "unexpected HC operation"
                );
                op.kernel = if slm { "hc_small" } else { "hc_shuffle" };
                if slm {
                    op.groups[0] = 130;
                }
            }
            _ => {
                ensure!(
                    op.inputs.len() == 3
                        && op.push[0] == n
                        && op.push[3] == 8
                        && op.groups == [op.push[1] / 8, 1, 1]
                        && op.push[4] >= op.push[2]
                        && op.push[5] >= op.push[1],
                    "unexpected Q8 projection"
                );
                op.kernel = if slm { "slm_q8" } else { "paired_q8" };
                op.groups[0] /= 2;
            }
        }
        seen[family] += 1;
    }
    for k in 0..seen.len() {
        if choices[k][n as usize - 2] != b'c' {
            ensure!(
                seen[k] > 0 && (k >= 2 || seen[k] == 40),
                "invalid number of substitutions {seen:?} at n={n}"
            );
        }
    }
    Ok(seen)
}
impl Tiles {
    pub fn create(
        spec: String,
        p: &mut Plan,
        starts: &mut Vec<usize>,
        dispatches: &[usize],
    ) -> Result<Self> {
        let choices = parse(&spec)?;
        let mut programs = [None; 3];
        let mut edits = [[0; 7]; 3];
        let paired = std::env::var("ISKRA_TILE_PAIRS").as_deref() == Ok("1");
        for j in 0..3 {
            if choices.iter().all(|row| row[j] == b'c') {
                continue;
            }
            let n = j + 2;
            let ix = verify::program_index(n);
            let from = starts[ix];
            let to = from + dispatches[ix];
            let start = p.ops.len();
            programs[j] = Some(starts.len());
            starts.push(start);
            p.ops.extend_from_within(from..to);
            edits[j] = rewrite(&mut p.ops[start..], n as u32, choices)?;
        }
        ensure!(
            programs.iter().any(Option::is_some),
            "tile profile does not change any operations"
        );
        eprintln!("B390 · {spec} · эксперты и проекции · {edits:?}");
        Ok(Self {
            spec,
            paired,
            active: !paired,
            edits,
            programs,
            calls: [0; 3],
        })
    }
    pub fn select(&mut self, trial: bool) {
        self.active = !self.paired || trial
    }
    pub fn program(&mut self, n: usize) -> Option<usize> {
        if !self.active || !(2..=4).contains(&n) {
            return None;
        }
        let ix = self.programs[n - 2]?;
        self.calls[n - 2] += 1;
        Some(ix)
    }
    pub fn metrics(&self) -> serde_json::Value {
        serde_json::json!({"profile":self.spec,"paired":self.paired,"active":self.active,"edits":self.edits,"calls":self.calls})
    }
}
#[test]
fn typed_profiles() {
    assert_eq!(parse("csp-ccc-sss-ppp").unwrap()[0], *b"csp");
    assert_eq!(parse("csp-ccc-sss-ppp").unwrap()[6], *b"ccc");
    assert_eq!(parse("csp-ccc-sss-ppp-scc-ccp-pcs").unwrap()[6], *b"pcs");
    for s in [
        "csp-ccc-sss",
        "ccq-ccc-ccc-ccc",
        "-ccc-sss-ppp",
        "ccc-ccc-ccc-ccc-ccc",
    ] {
        assert!(parse(s).is_err());
    }
}
