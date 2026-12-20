//! Resource-compatible alternatives for the exact Arc verification and
//! prompt programs. Both streams start with the complete g134 layout.
use super::*;

#[derive(Clone, Copy)]
struct Program {
    width: usize,
    target: usize,
    // Number of Q8 K/V and BF16 index-key replacements respectively.
    small: [usize; 2],
}

pub(super) struct Tuned {
    paired: bool,
    active: bool,
    weave: Option<Weave>,
    programs: Vec<Option<Program>>,
    calls: [usize; 16],
    prompt_calls: [usize; 16],
    small_dispatches: [usize; 2],
    edits: Vec<(usize, usize, [usize; 11])>,
    large: Vec<[usize; 2]>,
    shared: Vec<[usize; 4]>,
    expanded: Vec<[usize; 4]>,
    replay: Option<usize>,
    replay_calls: usize,
}
fn rewrite(ops: &mut [Op], n: u32) -> Result<[usize; 11]> {
    let mut hits = [0; 11];
    let tile = n.min(8);
    let span = if n == 16 { 2 } else { 1 };
    let short = n <= 4;
    let projection_count = ops
        .iter()
        .filter(|op| op.kernel == "speed_wide_q6" && op.push.get(1) == Some(&248320))
        .count();
    for op in ops {
        match op.kernel {
            "pair_down_direct" => {
                ensure!(op.inputs.len() == 7 && op.push.is_empty() && op.groups[1..] == [128, 1]);
                op.kernel = "shuffle_pair_down";
                op.groups[1] = 64;
                hits[0] += op.groups[0] as usize;
            }
            "vector_q5" | "dual_q5"
                if n <= 4 && op.push.len() == 6 && op.push[1..3] == [12288, 2048] =>
            {
                ensure!(
                    op.inputs.len() == 3
                        && op.groups == [768, 1, 1]
                        && op.push[0] == n
                        && op.push[3] == 3
                );
                op.kernel = "vector256_q5";
                op.groups[0] = 384;
                hits[1] += 1;
            }
            "dual_q6" | "speed_multi_q6"
                if n <= 4 && op.push.len() == 6 && op.push[1..3] == [248320, 2048] =>
            {
                ensure!(
                    op.inputs.len() == 3
                        && op.push[0] == n
                        && op.push[3] == 4
                        && op.groups == [if op.kernel == "dual_q6" { 15520 } else { 31040 }, 1, 1]
                );
                op.kernel = "fixed256_q6";
                op.groups[0] = 15520;
                hits[2] += 1;
            }
            "prefetch_hc_down" if short => {
                ensure!(op.inputs.len() == 4 && op.groups == [33, 1, 1] && op.push == [n]);
                op.kernel = "hc_direct256";
                op.groups[0] = 17;
                hits[3] += 1;
            }
            "short_hc_mix_q6" if n <= 4 => {
                ensure!(op.inputs.len() == 4 && op.push == [n] && op.groups == [256, 1, 1]);
                op.kernel = "even512_mix";
                op.groups = [32, 2, 1];
                hits[4] += 1;
            }
            "paired_q8" | "prefetch4_q8" | "prefetch_wide_q8" | "adjacent_q8"
                if op.push.len() == 6 && matches!(&op.push[1..3], [8192, 2048] | [2048, 4096]) =>
            {
                let rows = op.push[1];
                let adj = op.kernel == "adjacent_q8";
                let groups = if adj {
                    rows / 4
                } else if op.kernel == "paired_q8" {
                    rows / 16
                } else {
                    rows / 8
                };
                ensure!(
                    op.inputs.len() == 3
                        && op.groups == [groups, 1, 1]
                        && op.push[0] == if adj { 16 } else { tile }
                        && op.push[3] == 8
                        && op.push[4] >= op.push[2]
                        && op.push[5] >= rows,
                    "bad Q8 program {:?}",
                    op.push
                );
                if adj {
                    ensure!(n == 16 && rows == 2048);
                    op.kernel = "adjacent_q8_256";
                    op.groups[0] = rows / 8;
                    hits[10] += 1;
                } else if short {
                    let pair = rows == 2048;
                    op.kernel = if pair {
                        "paired256_q8"
                    } else {
                        "prefetch4_256_q8"
                    };
                    op.groups[0] = if pair { rows / 32 } else { rows / 16 };
                    hits[5] += 1;
                } else {
                    ensure!(op.kernel == "prefetch_wide_q8");
                    op.kernel = "prefetch_wide256_q8";
                    op.groups[0] = rows / 16;
                    hits[5] += 1;
                }
            }
            "speed_wide_q5" | "speed_wide_q6"
                if op.push.len() == 6
                    && matches!(&op.push[1..3], [12288, 2048] | [248320, 2048]) =>
            {
                let rows = op.push[1];
                let is5 = rows == 12288;
                ensure!(
                    !short
                        && op.inputs.len() == 3
                        && op.groups == [rows / 8, 1, 1]
                        && op.push[0] == tile
                        && op.push[3] == if is5 { 3 } else { 4 }
                        && op.push[4] >= 2048
                        && op.push[5] >= rows
                );
                if is5 {
                    op.kernel = "speed_wide_q5_256";
                    op.groups[0] /= 2;
                    hits[6] += 1;
                } else {
                    op.kernel = "speed_wide_q6_256";
                    op.groups[0] /= 2;
                    hits[7] += 1;
                }
            }
            "prefetch_wide_hc_down" if !short => {
                ensure!(op.inputs.len() == 4 && op.groups == [33, 1, 1] && op.push == [tile]);
                op.kernel = "prefetch_wide_hc256";
                op.groups[0] = 17;
                hits[8] += 1;
            }
            "block_hc_mix_wide" if !short => {
                ensure!(op.inputs.len() == 4 && op.push == [tile] && op.groups == [256, 1, 1]);
                op.kernel = "even256_mix_wide";
                op.groups = [64, 2, 1];
                hits[9] += 1;
            }
            _ => {}
        }
    }
    let small = short as usize;
    let wide = if short { 0 } else { span };
    ensure!(projection_count <= wide && (!matches!(n, 5..=7) || projection_count == 1));
    let expected = [
        40 * n as usize,
        30 * small,
        small,
        80 * small,
        80 * small,
        if n == 16 { 20 } else { 50 },
        30 * wide,
        projection_count,
        80 * wide,
        80 * wide,
        40 * usize::from(n == 16),
    ];
    ensure!(
        hits == expected,
        "unexpected substitutions for {n} positions: {hits:?}, expected {expected:?}"
    );
    Ok(hits)
}
// Measured independently for the short verification tiles, the wide
// projection tiles and the unsplit sixteen-position input programs.
fn enlarge(ops: &mut [Op], n: u32, prev: &[usize; 11]) -> Result<[usize; 2]> {
    let mut hits = [0; 2];
    let mut gates = 0;
    for op in ops {
        // (kernel, threads per workgroup, new grid)
        let [x, y, z] = op.groups;
        let (name, threads, grid) = match op.kernel {
            "group_gate" | "wide_group_gate" => {
                ensure!(x == 32 && y == 8 * n && z == 1 && op.push == [n] && op.inputs.len() == 6);
                gates += 1;
                (
                    if n <= 4 {
                        "group512_gate"
                    } else {
                        "wide_group512_gate"
                    },
                    512,
                    [16, y, 1],
                )
            }
            "shuffle_pair_down" => {
                ensure!(y == 64 && z == 1 && (x == n || (x == 8 && n == 16)));
                ("shuffle512_pair_down", 512, [x, 32, 1])
            }
            "fixed256_q6" => ("fixed512_q6", 512, [x / 2, y, z]),
            "speed_wide_q5_256" => ("speed_wide_q5_512", 512, [x / 2, y, z]),
            "even256_mix_wide" => ("even1024_mix_wide", 1024, [16, 2, 1]),
            "speed_wide_q6_256" => ("speed_wide_q6_1024", 1024, [x / 4, y, z]),
            "adjacent_q8_256" => ("adjacent_q8_1024", 1024, [x / 4, y, z]),
            "prefetch_wide256_q8" => ("prefetch_wide1024_q8", 1024, [x / 4, y, z]),
            _ => continue,
        };
        op.kernel = name;
        op.groups = grid;
        hits[usize::from(threads == 1024)] += 1;
    }
    let down_count = if n == 16 { 80 } else { 40 };
    ensure!(gates == 40 && hits[0] == gates + down_count + prev[2] + prev[6]);
    ensure!(hits[1] == prev[7] + prev[9] + prev[10] + if n > 4 { prev[5] } else { 0 });
    Ok(hits)
}

// The two command streams share g124's layout, buffers and push constants.
fn blend(ops: &mut [Op], n: u32) -> Result<[usize; 4]> {
    let tile = n.min(8);
    let copies = if n == 16 { 2 } else { 1 };
    let mut changes = [0; 4];
    for op in ops {
        match op.kernel {
            "group512_gate" | "wide_group512_gate" => {
                ensure!(
                    op.push == [n]
                        && op.inputs.len() == 6
                        && op.groups == [16, 8 * n, 1]
                        && (n <= 4) == (op.kernel == "group512_gate")
                );
                op.kernel = "local_pair_gate";
                changes[0] += 1;
            }
            "shuffle512_pair_down" => {
                ensure!(op.push.is_empty() && op.inputs.len() == 7 && op.groups == [tile, 32, 1]);
                op.kernel = "codes_pair_down";
                changes[1] += 1;
            }
            "shared_bf_router" => {
                ensure!(op.push == [tile] && op.inputs.len() == 4 && op.groups == [33, 1, 1]);
                op.kernel = "bf256_router";
                op.groups[0] = 17;
                changes[2] += 1;
            }
            "shared_top8" => {
                ensure!(op.push == [tile] && op.inputs.len() == 6 && op.groups == [65, 1, 1]);
                op.kernel = "regs512_top8";
                op.groups[0] = 17;
                changes[3] += 1;
            }
            _ => {}
        }
    }
    // Any router containing F32 data that cannot be stored in BF16
    // without loss retains the original float entry point.
    ensure!(
        changes[0] == 40
            && changes[1] == 40 * copies
            && changes[2] <= 40 * copies
            && changes[3] == 40 * copies,
        "missing shared operations at {n}: {changes:?}"
    );
    Ok(changes)
}
// All applications of the compact update (including partial acceptance)
// preserve both state slots and the original sequence of subgroup sums.
fn compact(op: &mut Op, n: u32) -> Result<()> {
    ensure!(
        op.kernel == "gdn_step_compact"
            && op.groups == [512, 1, 1]
            && op.inputs.len() == 5
            && op.inputs[0] == op.inputs[1]
            && op.push == [n]
    );
    op.kernel = "gdn_step_compact1024";
    op.groups[0] = 64;
    Ok(())
}

fn expand(ops: &mut [Op], n: u32, prior: [usize; 4]) -> Result<[usize; 4]> {
    let mut count = [0; 4];
    for op in ops {
        match op.kernel {
            "local_pair_gate" => {
                ensure!(op.groups == [16, 8 * n, 1] && op.push == [n]);
                op.kernel = "local1024_pair_gate";
                op.groups[0] = 8;
                count[0] += 1;
            }
            "bf256_router" => {
                ensure!(op.groups == [17, 1, 1] && op.push == [n.min(8)]);
                op.kernel = "bf512_router";
                op.groups[0] = 9;
                count[1] += 1;
            }
            "regs512_top8" => {
                ensure!(op.groups == [17, 1, 1] && op.push == [n.min(8)]);
                op.kernel = "regs1024_top8";
                op.groups[0] = 9;
                count[2] += 1;
            }
            "gdn_step_compact" => {
                compact(op, n)?;
                count[3] += 1;
            }
            _ => {}
        }
    }
    ensure!(
        count == [prior[0], prior[2], prior[3], 30],
        "unexpected group counts for {n}: {count:?}"
    );
    Ok(count)
}

// g134's small projection probe covers precisely these layouts. The 64-row
// beta/alpha matrices regressed at n=2,3 and keep their original program.
fn small_projections(
    ops: &mut [Op],
    n: u32,
    temps: &HashMap<&'static str, Slot>,
    resources: &[Source],
) -> [usize; 2] {
    let (base, variant) = match n {
        2..=4 => ("multi_mv", "small_mv256"),
        5 => ("multi_mv8", "small_wide256"),
        _ => return [0; 2],
    };
    let mut hits = [0; 2];
    for op in ops {
        if op.kernel != base {
            continue;
        }
        let &[w, x, y] = op.inputs.as_slice() else {
            continue;
        };
        let (kind, rows, format) =
            if Some(&y) == temps.get("gqa_key") || Some(&y) == temps.get("gqa_value") {
                (0, 512, 1)
            } else if Some(&y) == temps.get("gqa_index") {
                (1, 128, 5)
            } else {
                continue;
            };
        // A view could alias another output in the projection fan-out.
        // Only accept disjoint, direct scratch allocations from Plan::temp.
        if Some(&x) != temps.get("mixed")
            || x == y
            || !matches!(resources.get(w.0), Some(Source::Weight(_)))
            || !matches!(resources.get(x.0), Some(Source::Scratch(len)) if *len >= (n * 2048) as usize)
            || !matches!(resources.get(y.0), Some(Source::Scratch(len)) if *len >= (n * rows) as usize)
            || op.groups != [rows / 8, 1, 1]
            || op.push != [n, rows, 2048, format, 2048, rows]
        {
            continue;
        }
        op.kernel = variant;
        op.groups[0] = rows / 16;
        hits[kind] += 1;
    }
    hits
}

fn verification_program(
    p: &mut Plan,
    starts: &mut Vec<usize>,
    ix: usize,
    to: usize,
    n: u32,
    paired: bool,
) -> Program {
    let mut program = Program {
        width: n as usize,
        target: ix,
        small: [0; 2],
    };
    if !(2..=5).contains(&n) {
        return program;
    }
    let from = starts[ix];
    // Short verification tiles have separate prompt programs. At n=5 the
    // original command buffer serves prompt tails even in unpaired mode.
    let range = if paired || n == 5 {
        let start = p.ops.len();
        program.target = starts.len();
        starts.push(start);
        p.ops.extend_from_within(from..to);
        start..p.ops.len()
    } else {
        from..to
    };
    program.small = small_projections(&mut p.ops[range], n, &p.temps, &p.resources);
    program
}

// Both arms of the optional g145 experiment start with g137, including
// the n=5 verification-only small projections. Only n=2..4 can select
// the additional command buffers, and never for prompt tails.
#[derive(Default)]
struct Weave {
    programs: [Option<usize>; 3],
    edits: [usize; 3],
    calls: [usize; 3],
    control_calls: [usize; 3],
}

impl Weave {
    fn append(
        &mut self,
        p: &mut Plan,
        starts: &mut Vec<usize>,
        source: Program,
        end: usize,
    ) -> Result<()> {
        let n = source.width;
        ensure!((2..=4).contains(&n) && self.programs[n - 2].is_none());
        let first = starts[source.target];
        let copy = p.ops.len();
        ensure!(first < end && end <= copy);
        p.ops.extend_from_within(first..end);
        let mut hits = 0;
        for op in &mut p.ops[copy..] {
            if op.kernel == "codes_pair_down" {
                ensure!(
                    op.inputs.len() == 7 && op.push.is_empty() && op.groups == [n as u32, 32, 1],
                    "unexpected codes_pair_down at width {n}"
                );
                op.kernel = "weave_pair_down";
                hits += 1;
            }
        }
        ensure!(
            hits == 40,
            "expected 40 down projections at width {n}, got {hits}"
        );
        self.edits[n - 2] = hits;
        self.programs[n - 2] = Some(starts.len());
        starts.push(copy);
        Ok(())
    }

    fn select(&mut self, base: Program, active: bool) -> Result<usize> {
        let k = base.width - 2;
        if active {
            let ix = self.programs[k].context("missing weave program")?;
            self.calls[k] += 1;
            Ok(ix)
        } else {
            self.control_calls[k] += 1;
            Ok(base.target)
        }
    }

    fn metrics(&self) -> serde_json::Value {
        let dispatches =
            |calls: [usize; 3]| std::array::from_fn::<_, 3, _>(|k| self.edits[k] * calls[k]);
        serde_json::json!({
            "widths":[2,3,4], "edits":self.edits, "calls":self.calls,
            "control_calls":self.control_calls, "dispatches":dispatches(self.calls),
            "control_dispatches":dispatches(self.control_calls),
        })
    }
}

impl Tuned {
    pub(super) fn create(mode: &str, p: &mut Plan, starts: &mut Vec<usize>) -> Result<Self> {
        ensure!(
            matches!(mode, "paired" | "on")
                && std::env::var("ISKRA_TILE_PAIRS").as_deref() != Ok("1"),
            "choose paired or on without tile A/B"
        );
        let paired = mode == "paired";
        let mut weave = std::env::var_os("ISKRA_WEAVE_DOWN")
            .is_some_and(|s| s == "1")
            .then(Weave::default);
        let mut programs = vec![None; starts.len()];
        let mut edits = vec![];
        let mut large = vec![];
        let mut shared = vec![];
        let mut expanded = vec![];
        let mut replay = None;
        let end = p.ops.len();
        let mut widths = [false; 16];
        for ix in 0..programs.len() {
            let from = starts[ix];
            let to = if ix + 1 < programs.len() {
                starts[ix + 1]
            } else {
                end
            };
            if to - from == 30
                && p.ops[from..to]
                    .iter()
                    .all(|op| op.kernel == "gdn_step_compact" && op.push == [0])
            {
                ensure!(replay.is_none());
                for op in &mut p.ops[from..to] {
                    compact(op, 0)?;
                }
                replay = Some(ix);
                continue;
            }
            let Some(g) = p.ops[from..to]
                .iter()
                .find(|op| matches!(op.kernel, "group_gate" | "wide_group_gate"))
            else {
                continue;
            };
            let n = g.push[0];
            ensure!(matches!(n, 2..=8 | 16));
            widths[n as usize - 1] = true;
            let hits = rewrite(&mut p.ops[from..to], n)?;
            let sizes = enlarge(&mut p.ops[from..to], n, &hits)?;
            let change = blend(&mut p.ops[from..to], n)?;
            // Apply every g134 change before cloning the trial commands.
            let counts = expand(&mut p.ops[from..to], n, change)?;
            shared.push(change);
            expanded.push(counts);
            let program = verification_program(p, starts, ix, to, n, paired && weave.is_none());
            if let Some(w) = &mut weave
                && n <= 4
            {
                ensure!(program.target == ix);
                w.append(p, starts, program, to)?;
            }
            programs[ix] = Some(program);
            edits.push((ix, n as usize, hits));
            large.push(sizes);
        }
        ensure!(
            [2, 3, 4, 5, 6, 7, 8, 16].into_iter().all(|n| widths[n - 1]),
            "incomplete program profile"
        );
        ensure!(
            edits.len() == 11 && edits.iter().map(|(_, _, h)| h[7]).sum::<usize>() == 7,
            "incomplete wide projections"
        );
        ensure!(replay.is_some(), "missing compact replay");
        if let Some(w) = &weave {
            ensure!(w.edits == [40; 3], "incomplete weave programs");
            eprintln!("B390 · weave_pair_down · n=2,3,4 · {:?}", w.edits);
        }
        eprintln!("B390 · проверка SIMD16 · {} программ · {mode}", edits.len());
        Ok(Self {
            paired,
            active: !paired,
            weave,
            programs,
            calls: [0; 16],
            prompt_calls: [0; 16],
            small_dispatches: [0; 2],
            edits,
            large,
            shared,
            expanded,
            replay,
            replay_calls: 0,
        })
    }
    // Each sparse width needs a complete target program. At n=2..4 choose
    // the verification tile or its weave copy. At n=5 the optimized copy
    // deliberately differs from the original prompt tail. Never call the
    // runtime selectors here: planning must not count any executions.
    pub(super) fn sparse_sources(&self, short: [Option<usize>; 3]) -> Result<[usize; 9]> {
        ensure!(!self.paired && self.active, "sparse tuning requires on");
        let mut sources = [0; 9];
        for n in (2..=8).chain([16]) {
            let j = verify::program_index(n);
            let ix = if n <= 4 {
                short[n - 2].context("missing sparse tile program")?
            } else {
                j
            };
            let program = self
                .programs
                .get(ix)
                .copied()
                .flatten()
                .context("missing tuned sparse program")?;
            ensure!(
                program.width == n
                    && if n == 5 {
                        program.target >= self.programs.len()
                    } else {
                        program.target == ix
                    },
                "unexpected sparse verification program at width {n}"
            );
            let source = match &self.weave {
                Some(w) if n <= 4 => {
                    let id = w.programs[n - 2].context("missing sparse weave program")?;
                    ensure!(id >= self.programs.len() && w.edits[n - 2] == 40);
                    id
                }
                _ => program.target,
            };
            ensure!(!sources[..j].contains(&source), "duplicate sparse source");
            sources[j] = source;
        }
        Ok(sources)
    }
    pub(super) fn replay_program(&mut self, control: usize) -> Result<usize> {
        ensure!(control == self.replay.context("missing replay")?);
        if self.active || self.weave.is_some() {
            self.replay_calls += 1;
        }
        Ok(control)
    }
    pub(super) fn program(&mut self, n: usize, ix: usize, verify: bool) -> Result<usize> {
        if (!self.active && self.weave.is_none()) || n == 1 || (n < 5 && !verify) {
            return Ok(ix);
        }
        let program = self
            .programs
            .get(ix)
            .copied()
            .flatten()
            .context("missing tuned program")?;
        ensure!(program.width == n);
        if verify {
            self.calls[n - 1] += 1;
            for (total, count) in self.small_dispatches.iter_mut().zip(program.small) {
                *total += count;
            }
            if let Some(w) = &mut self.weave
                && (2..=4).contains(&n)
            {
                return w.select(program, self.active);
            }
            Ok(program.target)
        } else {
            self.prompt_calls[n - 1] += 1;
            Ok(ix)
        }
    }
    pub(super) fn select(&mut self, trial: bool) {
        self.active = !self.paired || trial;
    }
    pub(super) fn reset(&mut self) {
        if let Some(w) = &mut self.weave {
            w.calls = [0; 3];
            w.control_calls = [0; 3];
        }
        self.replay_calls = 0;
        self.small_dispatches = [0; 2];
        self.calls = [0; 16];
        self.prompt_calls = [0; 16];
    }
    pub(super) fn metrics(&self) -> serde_json::Value {
        let small: Vec<_> = self.programs.iter().flatten().map(|p| p.small).collect();
        let mut result = serde_json::json!({
            "control":"g134", "trial":"g137",
            "small":small, "small_dispatches":self.small_dispatches,
            "expanded":self.expanded, "replay_calls":self.replay_calls,
            "shared":self.shared, "large":self.large, "paired":self.paired,
            "active":self.active, "edits":self.edits, "calls":self.calls,
            "prompt_calls":self.prompt_calls,
        });
        if let Some(w) = &self.weave {
            result["control"] = "g137".into();
            result["trial"] = "g145".into();
            result["weave"] = w.metrics();
        }
        result
    }
}
#[test]
fn sparse_sources_match_dense_verification_without_counting_calls() {
    let short = [Some(13), Some(14), Some(15)];
    let mut t = Tuned {
        paired: false,
        active: true,
        weave: None,
        programs: vec![None; 16],
        calls: [0; 16],
        prompt_calls: [0; 16],
        small_dispatches: [0; 2],
        edits: vec![],
        large: vec![],
        shared: vec![],
        expanded: vec![],
        replay: Some(12),
        replay_calls: 0,
    };
    for (ix, n) in [
        (13, 2),
        (14, 3),
        (15, 4),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 8),
        (8, 16),
    ] {
        t.programs[ix] = Some(Program {
            width: n,
            target: if n == 5 { 16 } else { ix },
            small: if n <= 5 { [20, 10] } else { [0; 2] },
        });
    }
    for weave in [false, true] {
        t.weave = weave.then(|| Weave {
            programs: [Some(17), Some(18), Some(19)],
            edits: [40; 3],
            ..Default::default()
        });
        let sources = t.sparse_sources(short).unwrap();
        assert_eq!(sources[0], 0);
        assert_eq!(&sources[4..], &[16, 5, 6, 7, 8]);
        assert_eq!(t.calls, [0; 16]);
        assert_eq!(t.prompt_calls, [0; 16]);
        assert_eq!(t.small_dispatches, [0; 2]);
        if let Some(w) = &t.weave {
            assert_eq!(w.calls, [0; 3]);
        }
        for n in (2..=8).chain([16]) {
            let j = verify::program_index(n);
            let base = if n <= 4 { short[n - 2].unwrap() } else { j };
            assert_eq!(sources[j], t.program(n, base, true).unwrap());
        }
        assert_eq!(t.program(5, 4, false).unwrap(), 4);
        t.reset();
    }
    t.paired = true;
    assert!(t.sparse_sources(short).is_err());
    t.paired = false;
    assert!(t.sparse_sources([None, Some(14), Some(15)]).is_err());
    assert!(t.sparse_sources([Some(14), Some(13), Some(15)]).is_err());
    t.weave.as_mut().unwrap().programs[0] = Some(16);
    assert!(t.sparse_sources(short).is_err());
    t.weave = None;
    t.programs[4].as_mut().unwrap().target = 4;
    assert!(t.sparse_sources(short).is_err());
}

#[test]
fn tuned_programs_preserve_short_prompt_tails() {
    let mut t = Tuned {
        paired: true,
        active: false,
        weave: None,
        programs: vec![
            None,
            Some(Program {
                width: 2,
                target: 5,
                small: [20, 10],
            }),
            Some(Program {
                width: 16,
                target: 2,
                small: [0, 0],
            }),
            Some(Program {
                width: 5,
                target: 6,
                small: [20, 10],
            }),
        ],
        calls: [0; 16],
        prompt_calls: [0; 16],
        small_dispatches: [0; 2],
        edits: vec![],
        large: vec![],
        shared: vec![],
        expanded: vec![],
        replay: Some(8),
        replay_calls: 0,
    };
    assert_eq!(t.replay_program(8).unwrap(), 8);
    assert_eq!(t.program(2, 1, true).unwrap(), 1);
    assert_eq!(t.program(5, 3, true).unwrap(), 3);
    assert_eq!(t.small_dispatches, [0, 0]);
    t.select(true);
    assert!(t.replay_program(9).is_err());
    assert_eq!(t.replay_program(8).unwrap(), 8);
    assert_eq!(t.replay_calls, 1);
    assert_eq!(t.program(2, 1, false).unwrap(), 1);
    assert_eq!(t.program(5, 3, false).unwrap(), 3);
    assert_eq!(t.program(16, 2, false).unwrap(), 2);
    assert_eq!(t.program(16, 2, true).unwrap(), 2);
    assert_eq!(t.small_dispatches, [0, 0]);
    assert_eq!(t.program(2, 1, true).unwrap(), 5);
    assert_eq!(t.program(5, 3, true).unwrap(), 6);
    assert!(t.program(8, 2, true).is_err());
    assert_eq!(t.small_dispatches, [40, 20]);
    assert_eq!(
        t.metrics()["small"],
        serde_json::json!([[20, 10], [0, 0], [20, 10]])
    );
    assert_eq!(t.calls[1], 1);
    assert_eq!(t.prompt_calls[15], 1);
    t.reset();
    assert_eq!(t.replay_calls, 0);
    assert_eq!(t.small_dispatches, [0, 0]);
    assert_eq!(t.calls, [0; 16]);
    assert_eq!(t.prompt_calls, [0; 16]);
    assert!(t.metrics().get("weave").is_none());

    t.weave = Some(Weave {
        programs: [Some(7), None, None],
        edits: [40, 0, 0],
        ..Default::default()
    });
    for trial in [false, true] {
        t.select(trial);
        assert_eq!(t.program(2, 1, false).unwrap(), 1);
        assert_eq!(t.program(2, 1, true).unwrap(), if trial { 7 } else { 5 });
        assert_eq!(t.program(5, 3, false).unwrap(), 3);
        assert_eq!(t.program(5, 3, true).unwrap(), 6);
        assert_eq!(t.small_dispatches, [40, 20]);
        let m = t.metrics();
        assert_eq!(m["control"], "g137");
        assert_eq!(m["trial"], "g145");
        let active = if trial {
            "dispatches"
        } else {
            "control_dispatches"
        };
        assert_eq!(m["weave"][active], serde_json::json!([40, 0, 0]));
        t.reset();
        let w = t.weave.as_ref().unwrap();
        assert_eq!(w.calls, [0; 3]);
        assert_eq!(w.control_calls, [0; 3]);
    }
}

#[cfg(test)]
fn small_fixture(n: u32) -> Plan {
    let mut p = Plan::default();
    let x = p.temp("mixed", 2048 * 16);
    for (name, rows, fmt) in [
        ("gqa_key", 512, 1),
        ("gqa_value", 512, 1),
        ("gqa_index", 128, 5),
        ("gdn_beta_alpha", 64, 1),
        ("another_key", 512, 1),
    ] {
        let w = p.add(Source::Weight(name.to_owned()));
        let y = p.temp(name, rows as usize * 16);
        p.op(
            if n <= 4 { "multi_mv" } else { "multi_mv8" },
            [rows / 8, 1, 1],
            &[w, x, y],
            &[n, rows, 2048, fmt, 2048, rows],
        );
    }
    p
}

#[test]
fn weave_clones_only_complete_short_g137_programs() -> Result<()> {
    for n in 2..=5 {
        let mut p = small_fixture(n);
        let mut starts = vec![0];
        let slots = [
            Slot(1),
            Slot(2),
            Slot(3),
            Slot(4),
            Slot(5),
            Slot(6),
            Slot(7),
        ];
        for _ in 0..40 {
            p.op("codes_pair_down", [n, 32, 1], &slots, &[]);
        }
        let end = p.ops.len();
        let program = verification_program(&mut p, &mut starts, 0, end, n, false);
        let mut w = Weave::default();
        if n == 5 {
            assert!(w.append(&mut p, &mut starts, program, end).is_err());
            continue;
        }
        assert_eq!(program.small, [2, 1]);
        assert_eq!(p.ops[0].kernel, "small_mv256");
        w.append(&mut p, &mut starts, program, end)?;
        assert_eq!(starts, [0, end]);
        assert_eq!(w.select(program, false)?, 0);
        assert_eq!(w.select(program, true)?, 1);
        assert_eq!(w.edits[n as usize - 2], 40);
        for (a, b) in p.ops[..end].iter().zip(&p.ops[end..]) {
            assert_eq!(a.inputs, b.inputs);
            assert_eq!(a.groups, b.groups);
            assert_eq!(a.push, b.push);
            if a.kernel == "codes_pair_down" {
                assert_eq!(b.kernel, "weave_pair_down");
            } else {
                assert_eq!(a.kernel, b.kernel);
            }
        }
        let mut bad = Weave::default();
        p.ops[end - 1].groups[1] = 64;
        assert!(bad.append(&mut p, &mut starts, program, end).is_err());
        assert_eq!(bad.programs, [None; 3]);
        assert!(bad.append(&mut p, &mut starts, program, end - 1).is_err());
    }
    Ok(())
}

#[test]
fn small_trials_keep_control_and_share_allocations() {
    for n in [2, 3, 4, 5, 6, 7, 8, 16] {
        for paired in [false, true] {
            let mut p = small_fixture(n);
            let mut starts = vec![0];
            let original = p.ops.clone();
            let resources = p.resources.len();
            let program = verification_program(&mut p, &mut starts, 0, original.len(), n, paired);
            let copied = n <= 5 && (paired || n == 5);
            assert_eq!(program.target, usize::from(copied));
            assert_eq!(program.small, if n <= 5 { [2, 1] } else { [0, 0] });
            assert_eq!(p.resources.len(), resources);
            assert_eq!(starts.len(), 1 + usize::from(copied));
            assert_eq!(p.ops.len(), starts.len() * original.len());
            for (i, op) in p.ops.iter().enumerate() {
                let j = i % original.len();
                assert_eq!(op.inputs, original[j].inputs);
                assert_eq!(op.push, original[j].push);
                if i >= starts[program.target] && n <= 5 && j < 3 {
                    assert_eq!(
                        op.kernel,
                        if n == 5 {
                            "small_wide256"
                        } else {
                            "small_mv256"
                        }
                    );
                    assert_eq!(op.groups, [if j == 2 { 8 } else { 32 }, 1, 1]);
                } else {
                    assert_eq!(op.kernel, original[j].kernel);
                    assert_eq!(op.groups, original[j].groups);
                }
            }
        }
    }
}

#[test]
fn incompatible_matrices_and_aliases_keep_existing_dispatch() {
    for change in 0..10 {
        let mut p = small_fixture(4);
        let key = p.temps["gqa_key"];
        let mixed = p.temps["mixed"];
        match change {
            0 => p.ops[0].push[0] = 3,
            1 => p.ops[0].push[3] = 8,
            2 => p.ops[0].push[4] = 2112,
            3 => p.ops[0].push[5] = 576,
            4 => p.ops[0].inputs[2] = mixed,
            5 => p.ops[0].groups[0] = 32,
            6 => p.resources[key.0] = Source::View(mixed, 0, 512),
            7 => p.resources[key.0] = Source::Scratch(512),
            8 => p.ops[0].inputs[0] = key,
            _ => p.ops[0].kernel = "speed_multi_q8",
        }
        let original = p.ops[0].clone();
        let hits = small_projections(&mut p.ops, 4, &p.temps, &p.resources);
        assert_eq!(hits, [1, 1]);
        assert_eq!(p.ops[0].kernel, original.kernel);
        assert_eq!(p.ops[0].groups, original.groups);
    }
}
