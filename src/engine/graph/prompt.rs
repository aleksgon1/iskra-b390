//! Specialize only the terminal vocabulary projection of known input.
//! All recurrent updates, residuals and hidden rows stay in their usual slots.
use super::*;
use std::ops::Range;

#[derive(Default)]
pub(super) struct Programs {
    pub(super) prefix: Option<usize>,
    pub(super) prefix8: Option<usize>,
    pub(super) last16: Option<usize>,
}

impl Plan {
    pub(super) fn projection(&self, start: usize, end: usize) -> Option<Range<usize>> {
        let mut limit = end;
        if self.states.contains_key(&StateKey::Choice) {
            if limit < start + 2
                || self.ops[limit - 1].kernel != "argmax_merge"
                || self.ops[limit - 2].kernel != "argmax_tiles"
            {
                return None;
            }
            limit -= 2;
        }
        let mut first = limit;
        while first > start
            && matches!(self.ops[first - 1].inputs.first().and_then(|s| self.resources.get(s.0)),
                Some(Source::Weight(name)) if name == "output.weight")
        {
            first -= 1;
        }
        (first > start
            && first < limit
            && self.ops[first].inputs.get(2) == self.states.get(&StateKey::Logits))
        .then_some(first..limit)
    }

    pub(super) fn prompt_programs(
        &mut self,
        starts: &mut Vec<usize>,
        max_n: usize,
        last_head: bool,
    ) -> Result<Programs> {
        let start = starts[verify::program_index(max_n)];
        let end = self.ops.len();
        let head = self
            .projection(start, end)
            .context("Missing prompt projection")?;
        let mut programs = Programs {
            prefix: Some(starts.len()),
            ..Default::default()
        };
        starts.push(self.ops.len());
        self.ops.extend_from_within(start..head.start);
        if !last_head || max_n != 16 {
            return Ok(programs);
        }

        // Remainders 9..15 are evaluated as a prefix of 8 and a final
        // tile of 1..7. Both tiles still populate every draft pair.
        let eight = starts[verify::program_index(8)];
        if let Some(part) = self.projection(eight, start) {
            programs.prefix8 = Some(starts.len());
            starts.push(self.ops.len());
            self.ops.extend_from_within(eight..part.start);
        }

        // Only split projections can lose their lower half without changing
        // arithmetic. A native or adjacent 16-row kernel keeps its full path.
        let [lower, upper] = &self.ops[head.clone()] else {
            return Ok(programs);
        };
        let hidden = self.states[&StateKey::Hidden];
        let logits = self.states[&StateKey::Logits];
        if lower.inputs.len() != 3
            || lower.inputs[1..] != [hidden, logits]
            || upper.inputs
                != [
                    lower.inputs[0],
                    self.upper_tile[hidden.0],
                    self.upper_tile[logits.0],
                ]
            || lower.kernel != upper.kernel
            || lower.groups != upper.groups
            || lower.push != upper.push
            || lower.push.first() != Some(&8)
        {
            return Ok(programs);
        }
        // Argmax indexes its rows from zero. Bind only the final logits
        // row and reuse scratch row zero. No uncomputed logit is read.
        let reduce = if head.end < end {
            const VOCAB: usize = 248320;
            let mut tiles = self.ops[head.end].clone();
            let mut merge = self.ops[head.end + 1].clone();
            if self.len(logits) != 16 * VOCAB
                || tiles.inputs.first() != Some(&logits)
                || tiles.groups != [485, 16, 1]
                || merge.groups != [1, 16, 1]
            {
                return Ok(programs);
            }
            tiles.inputs[0] = self.add(Source::View(logits, 15 * VOCAB, VOCAB));
            tiles.groups[1] = 1;
            merge.groups[1] = 1;
            Some([tiles, merge])
        } else {
            None
        };
        programs.last16 = Some(starts.len());
        starts.push(self.ops.len());
        self.ops.extend_from_within(start..head.start);
        self.ops.push(self.ops[head.start + 1].clone());
        if let Some(ops) = reduce {
            self.ops.extend(ops);
        }
        Ok(programs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(split: bool, argmax: bool) -> (Plan, Vec<usize>) {
        let mut p = Plan::default();
        let hidden = p.state(StateKey::Hidden, 16 * 2048);
        let logits = p.state(StateKey::Logits, 16 * 248320);
        let w = p.add(Source::Weight("output.weight".into()));
        let x = p.add(Source::View(hidden, 8 * 2048, 8 * 2048));
        let y = p.add(Source::View(logits, 8 * 248320, 8 * 248320));
        p.upper_tile = vec![x, y, w];
        let mut starts = Vec::new();
        for n in [1, 2, 3, 4, 5, 6, 7, 8, 16] {
            starts.push(p.ops.len());
            p.op("hidden", [1, n, 1], &[hidden], &[]);
            let bindings = [w, hidden, logits];
            if n == 16 && !split {
                p.op("adjacent_q6", [62080, 1, 1], &bindings, &[16]);
            } else {
                let args = [n.min(8), 248320, 2048, 4, 2048, 248320];
                p.op("speed_wide_q6", [31040, 1, 1], &bindings, &args);
                if n == 16 {
                    p.op("speed_wide_q6", [31040, 1, 1], &[w, x, y], &args);
                }
            }
            if argmax {
                let scratch = p.temp("argmax_tiles", 16 * 1024);
                let ids = p.state(StateKey::Choice, 16 * 64);
                p.op("argmax_tiles", [485, n, 1], &[logits, scratch], &[]);
                p.op("argmax_merge", [1, n, 1], &[scratch, ids], &[]);
            }
        }
        (p, starts)
    }

    #[test]
    fn last_head_preserves_upper_dispatch_and_never_reads_lower_logits() -> Result<()> {
        for argmax in [false, true] {
            let (mut p, mut starts) = plan(true, argmax);
            let upper = p.ops[starts[8] + 2].clone();
            let programs = p.prompt_programs(&mut starts, 16, true)?;
            let prefix = starts[programs.prefix.unwrap()];
            let half = starts[programs.prefix8.unwrap()];
            let last = starts[programs.last16.unwrap()];
            assert_eq!(half, prefix + 1);
            assert_eq!(last, half + 1);
            assert_eq!(p.ops[prefix].groups, [1, 16, 1]);
            assert_eq!(p.ops[half].groups, [1, 8, 1]);
            assert_eq!(p.ops[last].groups, [1, 16, 1]);
            let kept = &p.ops[last + 1];
            assert_eq!(kept.kernel, upper.kernel);
            assert_eq!(kept.groups, upper.groups);
            assert_eq!(kept.inputs, upper.inputs);
            assert_eq!(kept.push, upper.push);
            assert_eq!(p.ops.len() - last, if argmax { 4 } else { 2 });
            if argmax {
                let tiles = &p.ops[last + 2];
                assert_eq!(tiles.groups, [485, 1, 1]);
                assert_eq!(p.ops[last + 3].groups, [1, 1, 1]);
                let logits = p.states[&StateKey::Logits];
                assert!(
                    matches!(&p.resources[tiles.inputs[0].0], Source::View(base, off, 248320)
                    if *base == logits && *off == 15 * 248320)
                );
                // Ordinary 16-row verification still reduces every row.
                assert_eq!(p.ops[starts[8] + 3].groups, [485, 16, 1]);
                assert_eq!(p.ops[starts[8] + 3].inputs[0], logits);
            }
        }
        Ok(())
    }

    #[test]
    fn last_head_disabled_or_unsplit_keeps_full_final_projection() -> Result<()> {
        for enabled in [false, true] {
            let (mut p, mut starts) = plan(!enabled, true);
            let programs = p.prompt_programs(&mut starts, 16, enabled)?;
            assert!(programs.prefix.is_some());
            assert_eq!(programs.prefix8.is_some(), enabled);
            assert!(programs.last16.is_none());
        }
        Ok(())
    }
}
