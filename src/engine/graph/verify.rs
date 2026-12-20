//! Widen a single-row command list without changing the model's causal
//! order. Persistent recurrence is versioned rather than copied for rollback.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Batch {
    SparseStep,
    SparsePrompt,
    SparsePrefix,
    Verify,
    PromptPrefix,
    PromptLast,
}

impl Plan {
    pub(super) fn widen(&mut self, max_n: usize, off: &Offload) -> Result<Vec<usize>> {
        if max_n == 1 {
            return Ok(vec![0]);
        }
        ensure!((2..=8).contains(&max_n) || (max_n == 16 && self.compact));
        let tx = self.state(StateKey::Tx, 2);
        let initial = self.resources.len();
        let mut rows = vec![vec![Slot::NONE; initial]; max_n];
        let mut stride = vec![0; initial];
        let keys: HashMap<Slot, StateKey> = self.states.iter().map(|(&k, &v)| (v, k)).collect();
        for i in 0..initial {
            let slot = Slot(i);
            let mut len = 0;
            match &mut self.resources[i] {
                Source::State(n) => match keys[&slot] {
                    StateKey::Ssm(_) if self.compact => *n *= 2,
                    StateKey::Conv(_) | StateKey::Ssm(_) => *n *= max_n,
                    StateKey::K(_) | StateKey::V(_) | StateKey::Idx(_) | StateKey::PleHistory => {}
                    _ => {
                        len = *n;
                        *n = (*n).next_multiple_of(64) * max_n
                    }
                },
                Source::Scratch(n) => {
                    len = *n;
                    *n = (*n).next_multiple_of(64) * max_n
                }
                _ => {}
            }
            stride[i] = len.next_multiple_of(64);
            for (j, r) in rows.iter_mut().enumerate() {
                r[i] = if len == 0 {
                    slot
                } else {
                    self.add(Source::View(slot, j * stride[i], len))
                };
            }
        }
        let original = std::mem::take(&mut self.ops);
        // Two disjoint eight-row views share the same weights. Recurrent
        // layers and causal attention still process all 16 rows together.
        let mut upper = Vec::new();
        if max_n == 16 {
            for (i, &len) in stride.iter().enumerate() {
                upper.push(if len == 0 {
                    Slot(i)
                } else {
                    self.add(Source::View(Slot(i), 8 * len, 8 * len))
                });
            }
        }
        let native = std::env::var("ISKRA_TILE16_KERNELS").unwrap_or_default();
        use crate::device::Prediction;
        let structured = off.prediction != Prediction::Standard;
        let adjacent = std::env::var("ISKRA_ADJACENT")
            .unwrap_or_else(|_| if structured { "all" } else { "auto" }.into());
        let cross_tile = std::env::var_os("ISKRA_GROUP16").is_none_or(|s| s == "1");
        let group_down = std::env::var("ISKRA_DOWN16")
            .unwrap_or_else(|_| if structured { "tile" } else { "" }.into());
        let hc16 = std::env::var("ISKRA_HC16").unwrap_or_else(|_| {
            if off.prediction == Prediction::Edit {
                "1"
            } else {
                ""
            }
            .into()
        });
        let route_quads = !off.iq_aligned()
            && std::env::var_os("ISKRA_ROUTE_QUADS").map_or(structured, |s| s == "1")
            && std::env::var_os("ISKRA_GROUP_EXPERTS").is_none_or(|s| s == "1");
        let prepair = !off.iq_aligned()
            && std::env::var_os("ISKRA_MOE_PAIRS").is_some_and(|s| s == "1")
            && std::env::var_os("ISKRA_GROUP_EXPERTS").is_none_or(|s| s == "1");
        let mut starts = Vec::new();
        let chain = std::env::var_os("ISKRA_SERIAL_GDN").is_none();
        let experts = std::env::var_os("ISKRA_SERIAL_EXPERTS").is_none();
        for n in (1..=max_n).filter(|n| *n <= 8 || *n == 16) {
            starts.push(self.ops.len());
            let tile = n.min(8);
            for op in &original {
                if matches!(op.kernel, "argmax_tiles" | "argmax_merge") {
                    self.op(op.kernel, [op.groups[0], n as u32, 1], &op.inputs, &[]);
                    continue;
                }
                if n > 1 && matches!(op.kernel, "main" | "plain_mv") {
                    let x = op.inputs[1];
                    let y = op.inputs[2];
                    let mut params = op.push.clone();
                    params[0] = tile as u32;
                    params.push(stride[x.0] as u32);
                    params.push(stride[y.0] as u32);
                    if n == 16 && op.kernel == "main" {
                        let w = op.inputs[0];
                        let planar = matches!(&self.resources[w.0], Source::Weight(name) if off.resident(name).is_some_and(|x|x.is_planar()));
                        let near = match params[3] {
                            1 if planar => "adjacent_q8",
                            3 => "adjacent_q5",
                            4 if params[2] >= 2048 => "adjacent_q6",
                            _ => "",
                        };
                        if !near.is_empty()
                            && (adjacent == "all"
                                || adjacent.split(',').any(|k| k == near)
                                || (adjacent == "auto"
                                    && near == "adjacent_q8"
                                    && params[1] == 2048
                                    && params[2] == 4096))
                        {
                            let mut groups = op.groups;
                            groups[0] *= 2;
                            ensure!(groups[0] <= 65535);
                            params[0] = 16;
                            if planar {
                                params[3] = 8;
                            }
                            self.op(near, groups, &op.inputs, &params);
                            continue;
                        }
                        let kernel = match params[3] {
                            1 if planar => "tile16_q8",
                            3 => "tile16_q5",
                            4 if params[2] >= 2048 => "tile16_q6",
                            _ => "",
                        };
                        if !kernel.is_empty()
                            && (native == "all" || native.split(',').any(|x| x == kernel))
                        {
                            params[0] = 16;
                            if planar {
                                params[3] = 8;
                            }
                            self.op(kernel, op.groups, &op.inputs, &params);
                            continue;
                        }
                    }
                    self.op(
                        if n > 4 { "multi_mv8" } else { "multi_mv" },
                        op.groups,
                        &op.inputs,
                        &params,
                    );
                    if n == 16 {
                        self.upper_op(&upper);
                    }
                    continue;
                }
                if n > 1 && matches!(op.kernel, "block_hc_down" | "block_hc_mix") {
                    if n == 16
                        && op.kernel == "block_hc_down"
                        && matches!(hc16.as_str(), "1" | "down")
                        && matches!(&self.resources[op.inputs[0].0], Source::Weight(name) if off.resident(name).is_some_and(|w|w.is_planar()))
                    {
                        self.op("adjacent_hc_down", [66, 1, 1], &op.inputs, &[]);
                        continue;
                    }
                    if n == 16
                        && op.kernel == "block_hc_mix"
                        && matches!(hc16.as_str(), "1" | "mix")
                    {
                        self.op("adjacent_hc_mix", [512, 1, 1], &op.inputs, &[]);
                        continue;
                    }
                    let name = match (op.kernel, n > 4) {
                        ("block_hc_down", true) => "block_hc_down_wide",
                        ("block_hc_down", false) => "block_hc_down_multi",
                        (_, true) => "block_hc_mix_wide",
                        (_, false) => "block_hc_mix_multi",
                    };
                    self.op(name, op.groups, &op.inputs, &[tile as u32]);
                    if n == 16 {
                        self.upper_op(&upper);
                    }
                    continue;
                }
                if n > 1 && chain && op.kernel == "block_combine_norm" {
                    self.op(op.kernel, [4, n as u32, 1], &op.inputs, &op.push);
                    continue;
                }
                if n > 1 && chain && matches!(op.kernel, "gqa_prepare" | "gqa_tiles" | "gqa_merge")
                {
                    let mut groups = op.groups;
                    groups[2] = n as u32;
                    self.op(op.kernel, groups, &op.inputs, &op.push);
                    continue;
                }
                if n > 1 && chain {
                    if op.kernel == "gdn_conv" {
                        let mut args = op.inputs.clone();
                        args.push(tx);
                        self.op("gdn_conv_chain", op.groups, &args, &[op.push[0], n as u32]);
                        continue;
                    }
                    if op.kernel == "gdn_step" {
                        let mut args = op.inputs.clone();
                        args.push(tx);
                        self.op(
                            if self.compact {
                                "gdn_step_compact"
                            } else {
                                "gdn_step_chain"
                            },
                            op.groups,
                            &args,
                            &[n as u32],
                        );
                        continue;
                    }
                    if op.kernel == "gdn_norm" {
                        self.op(
                            "gdn_norm_multi",
                            [op.groups[0], n as u32, 1],
                            &op.inputs,
                            &op.push,
                        );
                        continue;
                    }
                }
                if n > 1 && experts {
                    let combined = match op.kernel {
                        "block_router" => Some("block_router_multi"),
                        "block_top8_shared" => Some("block_top8_shared_multi"),
                        "moe_gate" => Some("moe_gate_multi"),
                        "block_ffn_down" => Some("block_ffn_down_multi"),
                        _ => None,
                    };
                    if let Some(name) = combined {
                        let mut groups = op.groups;
                        if prepair && op.kernel == "moe_gate" {
                            // The padded route buffer has 64 words per row,
                            // the router uses the first 16 for (expert, weight).
                            let routes = op.inputs[4];
                            ensure!(stride[routes.0] == 64 && groups[1] == 8);
                            self.op("moe_route_pairs", [n as u32, 1, 1], &[routes], &[n as u32]);
                            groups[1] *= n as u32;
                            self.op("moe_gate_pairs", groups, &op.inputs, &[n as u32]);
                            continue;
                        }
                        // Both halves of top8 are ready. Keep the 16 rows in
                        // their original buffers to pair routes across tiles.
                        if cross_tile && n == 16 && op.kernel == "moe_gate" {
                            groups[1] *= 16;
                            if route_quads {
                                let routes = op.inputs[4];
                                ensure!(stride[routes.0] == 64 && groups[1] == 128);
                                self.op("iq_quad_routes", [16, 1, 1], &[routes], &[16]);
                                self.op("iq_quad_prepared", groups, &op.inputs, &[16]);
                                continue;
                            }
                            self.op(name, groups, &op.inputs, &op.push);
                            continue;
                        }
                        if n == 16 && op.kernel == "block_ffn_down" {
                            if group_down == "1" && off.device.supports_group(256) {
                                self.op("down_group16", [2048, 1, 1], &op.inputs, &[]);
                                continue;
                            }
                            if group_down == "tile" {
                                self.op("speed_down_tiled", [16, 256, 1], &op.inputs, &[]);
                                continue;
                            }
                        }
                        groups[1] *= tile as u32;
                        self.op(name, groups, &op.inputs, &op.push);
                        if n == 16 {
                            self.upper_op(&upper);
                        }
                        continue;
                    }
                }
                for r in &rows[..n] {
                    let mut args: Vec<_> = op
                        .inputs
                        .iter()
                        .map(|&s| if s == Slot::NONE { s } else { r[s.0] })
                        .collect();
                    if self.compact && op.kernel == "gdn_step" {
                        ensure!(n == 1);
                        args.push(r[tx.0]);
                        self.op("gdn_step_compact", op.groups, &args, &[1]);
                        continue;
                    }
                    let name = match op.kernel {
                        "gdn_conv" => {
                            args.push(r[tx.0]);
                            "gdn_conv_tx"
                        }
                        "gdn_step" => {
                            args.push(r[tx.0]);
                            "gdn_step_tx"
                        }
                        other => other,
                    };
                    self.op(name, op.groups, &args, &op.push);
                }
            }
        }
        self.upper_tile = upper;
        Ok(starts)
    }
    // Reconstruct the two original eight-token launches in an AB run.
    // Weights remain bound once. Only activation views change.
    pub(super) fn split_control(&mut self, mut op: Op) {
        self.ops.push(op.clone());
        for slot in &mut op.inputs {
            if *slot != Slot::NONE {
                *slot = self.upper_tile[slot.0];
            }
        }
        self.ops.push(op);
    }
    fn upper_op(&mut self, upper: &[Slot]) {
        let mut op = self.ops.last().unwrap().clone();
        for slot in &mut op.inputs {
            if *slot != Slot::NONE {
                *slot = upper[slot.0];
            }
        }
        self.ops.push(op);
    }
}

impl Decoder {
    pub(super) fn set_tx(&mut self, n: usize) {
        if self.max_n > 1 {
            let prev = self.committed;
            let tx = self.state(StateKey::Tx);
            for j in 0..n {
                tx[j * 64] = f32::from_bits(if j == 0 { prev as u32 } else { (j - 1) as u32 });
                tx[j * 64 + 1] = f32::from_bits(j as u32);
            }
        }
    }

    pub(super) fn stage_rows224(
        &mut self,
        m: &mut Qwen4Exec,
        ids: &[u32],
        verify: bool,
    ) -> Vec<f32> {
        let n = ids.len();
        let start = m.history().len();
        let prepare = Instant::now();
        self.set_tx(n);
        // PLE lookups can fault independently across the entire tile. Never
        // expose a later candidate to an earlier row's n-gram hash.
        m.st.toks.extend_from_slice(ids);
        let embed = |j: usize| {
            (
                m.embed_row(ids[j]),
                m.ple_embedding(&m.st.toks[..=start + j]),
            )
        };
        let mut prepared = self.batch_embed.then(|| {
            (0..n)
                .into_par_iter()
                .map(embed)
                .collect::<Vec<_>>()
                .into_iter()
        });
        // Each accepted row consumes a PLE slot. Save just the locations which
        // rejected rows may clobber. No full copies of the 60 MiB GDN state.
        let mut saved = Vec::with_capacity((n - 1) * 8192);
        for j in 0..n {
            let pos = start + j;
            m.st.rope_pos.push([pos as i32; 3]);
            let (emb, pe) = match &mut prepared {
                Some(rows) => rows.next().expect("one embedding per candidate"),
                None => (m.embed_row(ids[j]), m.ple_embedding(&m.st.toks[..=pos])),
            };
            self.state(StateKey::Pos)[j * 64] = f32::from_bits(pos as u32);
            for r in self.state(StateKey::Res)[j * 8192..j * 8192 + 8192].chunks_exact_mut(2048) {
                r.copy_from_slice(&emb);
            }
            self.state(StateKey::PleInput)[j * 2048..(j + 1) * 2048].copy_from_slice(&pe);
            if verify && j > 0 {
                let base = pos % PLE_SLOTS * 8192;
                saved.extend_from_slice(&self.state(StateKey::PleHistory)[base..base + 8192]);
            }
        }
        if verify {
            self.verify_prep_s += prepare.elapsed().as_secs_f64();
        } else {
            self.prefill_prep_s += prepare.elapsed().as_secs_f64();
        }
        saved
    }

    fn verify(&mut self, gpu: &Gpu, m: &mut Qwen4Exec, ids: &[u32], mode: Batch) -> Result<usize> {
        let sparse_step = mode == Batch::SparseStep;
        let verify = mode == Batch::Verify || sparse_step;
        let start = m.history().len();
        let n = ids.len();
        ensure!(self.first == 0 && self.enabled && n <= self.max_n);
        let sparse = sparse_step
            || matches!(mode, Batch::SparsePrompt | Batch::SparsePrefix)
            || (self.sparse_active && mode == Batch::Verify);
        if sparse {
            ensure!(
                self.sparse_active
                    && n >= 1
                    && (!sparse_step || n == 1)
                    && start >= LIMIT
                    && start + n <= m.max_ctx
            );
        } else {
            ensure!(!self.sparse_active && n > 1 && start + n <= LIMIT);
        }
        ensure!(n <= 8 || n == 16);
        ensure!(ids.iter().all(|&t| (t as usize) < m.tok_embd.rows()));
        let saved = self.stage_rows224(m, ids, verify);
        let prior = self.seq.seconds;
        let prefix = match mode {
            Batch::PromptPrefix if n == self.max_n => self.prompt.prefix,
            Batch::PromptPrefix if n == 8 && self.head_trial != Some(false) => self.prompt.prefix8,
            _ => None,
        };
        let last = self
            .prompt
            .last16
            .filter(|_| mode == Batch::PromptLast && n == 16 && self.head_trial != Some(false));
        // A shortened prefill program never runs the control variant.
        // Alternate only within verification and exclude prompt time.
        let decoded = self.histogram[n - 1] - self.prompt_histogram[n - 1];
        let control = verify
            && !self.ab.is_empty()
            && if self.ab == "answers" {
                self.reverse_control
            } else {
                matches!(decoded % 4, 1 | 2) != self.reverse_control
            };
        // Width 16 follows 8 in the command list. Widths 9..15 have no
        // programs. Only multi-token widths have a second (control) copy.
        let index = program_index(n);
        let program = prefix.or(last).unwrap_or(if control {
            program_index(self.max_n) + index
        } else {
            index
        });
        let extra = if verify && !sparse {
            self.screen.as_ref().and_then(|s| s.program(n))
        } else {
            None
        };
        let tiled = if verify && !sparse {
            self.tiles.as_mut().and_then(|t| t.program(n))
        } else {
            None
        };
        let program = extra.or(tiled).unwrap_or(program);
        let program = match &mut self.wide_experts {
            Some(w) if !sparse => w.program(n, program, verify)?,
            _ => program,
        };
        let program = match &mut self.tuned {
            Some(t) if !sparse => t.program(n, program, verify)?,
            _ => program,
        };
        let screened = extra.is_some() && self.screen.as_ref().is_some_and(|s| !s.audit());
        let rollback = if sparse {
            self.sparse
                .as_mut()
                .context("missing sparse program")?
                .submit(
                    &mut self.seq,
                    &mut self.streaming,
                    gpu,
                    m,
                    start,
                    n,
                    verify,
                    mode == Batch::SparsePrefix,
                )?
        } else {
            self.run_program(gpu, program, n)?;
            Vec::new()
        };
        if verify {
            self.count_routes(n)?;
        }
        let projection_s = self.seq.seconds - prior;
        if control {
            self.contrast_calls[n - 1] += 1;
            self.contrast_seconds[n - 1] += self.seq.seconds - prior;
        }
        self.width_seconds[n - 1] += self.seq.seconds - prior;
        if !verify {
            self.prompt_width_seconds[n - 1] += self.seq.seconds - prior;
            self.prompt_histogram[n - 1] += 1;
            // Prefix programs omit the vocabulary projection, but all target
            // residuals are ready now. The next tile reuses these same slots.
            if let Some(tail) = &mut m.draft_prefix {
                for j in 0..n {
                    tail.push(start + j, self.verified_residual(j));
                }
            }
        }
        if prefix.is_some() || mode == Batch::SparsePrefix {
            self.remember(start, n);
            self.committed = n - 1;
            self.histogram[n - 1] += 1;
            self.skipped_heads += 1;
            self.skipped_prompt_rows += n as u64;
            return Ok(n - 1);
        }
        if last.is_some() {
            self.skipped_prompt_rows += 8;
        }
        let vocab = m.logits.len();
        let mut best = if verify { 0 } else { n - 1 };
        self.choice = if self.states.contains_key(&StateKey::Choice) {
            let slot = if screened {
                self.screen.as_ref().unwrap().winner
            } else {
                self.states[&StateKey::Choice]
            };
            let choices = &self.seq.state(slot)[..n];
            if verify {
                best = choices
                    .iter()
                    .zip(&ids[1..])
                    .take_while(|(a, b)| a.to_bits() == **b)
                    .count();
            }
            // The split prompt's only reduction writes Choice[0]. Hidden
            // state, logits and recurrent slots retain their original rows.
            let id = choices[if last.is_some() { 0 } else { best }].to_bits();
            ensure!((id as usize) < vocab, "No finite logits in GPU selection");
            Some(id)
        } else {
            if verify {
                let rows = self.state(StateKey::Logits);
                for (row, &expected) in rows.chunks_exact(vocab).zip(&ids[1..]) {
                    if super::super::mtp::argmax(row)? != expected {
                        break;
                    }
                    best += 1;
                }
            }
            None
        };
        if extra.is_some() {
            let ids = self.states[&StateKey::Choice];
            let scores = self.states[&StateKey::Logits];
            self.screen
                .as_mut()
                .unwrap()
                .record(&mut self.seq, n, best, ids, scores)?;
        }
        if screened {
            // Only greedy token selection is supported. Do not expose stale full-head
            // results as if produced by this row. No softmax or hints in this mode.
            let key = self.seq.state(self.screen.as_ref().unwrap().winner)[4 + best].to_bits();
            let value = screen::unkey(key);
            ensure!(value.is_finite(), "screened head has no finite winner");
            m.logits.fill(f32::NEG_INFINITY);
            m.logits[self.choice.unwrap() as usize] = value;
        } else {
            let rows = self.state(StateKey::Logits);
            m.logits
                .copy_from_slice(&rows[best * vocab..(best + 1) * vocab]);
        }
        if let Some(rebuild) = self.rebuild_program
            && best > 0
            && best + 1 < n
        {
            self.state(StateKey::Tx)[1] = f32::from_bits(best as u32);
            let rebuild = match &mut self.tuned {
                Some(t) => t.replay_program(rebuild)?,
                None => rebuild,
            };
            let before = self.seq.seconds;
            self.run_program(gpu, rebuild, n)?;
            let elapsed = self.seq.seconds - before;
            self.width_seconds[n - 1] += elapsed;
            self.rebuild_s += elapsed;
            self.rebuild_count += 1;
        }
        m.hidden
            .copy_from_slice(&self.state(StateKey::Hidden)[best * 2048..(best + 1) * 2048]);
        m.mtp_residual.resize(8192, 0.);
        m.mtp_residual
            .copy_from_slice(&self.state(StateKey::Res)[best * 8192..(best + 1) * 8192]);
        for j in best + 1..n {
            let b = ((start + j) % PLE_SLOTS) * 8192;
            self.state(StateKey::PleHistory)[b..b + 8192]
                .copy_from_slice(&saved[(j - 1) * 8192..j * 8192]);
        }
        if sparse && verify {
            if best + 1 < n {
                ensure!(rollback.len() == 10);
                for layer in rollback {
                    layer.restore(&mut m.st, best + 1)?;
                }
            }
            self.sparse.as_mut().unwrap().commit(best + 1);
        }
        self.committed = best;
        self.remember(start, best + 1);
        // Record the same interval as control_s, excluding any separate
        // recurrent-state rebuild after the projection has finished.
        if verify && let Some(trace) = &mut self.comparison {
            trace.push((start, ids.to_vec(), best, control, projection_s));
        }
        self.histogram[n - 1] += 1;
        m.st.toks.truncate(start + best + 1);
        m.st.rope_pos.truncate(start + best + 1);
        Ok(best)
    }
}

fn sparse_prompt_mode(available: bool, n: usize, remaining: usize) -> Batch {
    if available && n == 16 && remaining > n {
        Batch::SparsePrefix
    } else {
        Batch::SparsePrompt
    }
}

#[test]
fn sparse_prefix_never_skips_the_last_input_or_small_tails() {
    for length in [1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65536 - 2048] {
        let mut remaining = length;
        let mut prefixes = 0;
        while remaining > 0 {
            let n = if (9..16).contains(&remaining) {
                8
            } else {
                remaining.min(16)
            };
            assert!(sparse_prompt_mode(false, n, remaining) == Batch::SparsePrompt);
            if sparse_prompt_mode(true, n, remaining) == Batch::SparsePrefix {
                assert_eq!(n, 16);
                assert!(remaining > n);
                prefixes += 1;
            }
            remaining -= n;
        }
        assert_eq!(prefixes, (length - 1) / 16);
    }
}

pub(super) fn program_index(n: usize) -> usize {
    debug_assert!((1..=8).contains(&n) || n == 16);
    if n == 16 { 8 } else { n - 1 }
}

#[test]
fn wide_control_programs_follow_the_nine_actual_widths() {
    let widths = [1, 2, 3, 4, 5, 6, 7, 8, 16];
    for (i, n) in widths.into_iter().enumerate() {
        assert_eq!(program_index(n), i);
        if i > 0 {
            assert_eq!(program_index(16) + program_index(n), 8 + i);
        }
    }
}

impl Qwen4Exec {
    // Restrict dense graph prefill to a resident model and the exact range
    // before sparse QSA selection. Caller already checked the prompt length.
    pub fn graph_input(&mut self, ids: &[u32]) -> Result<bool, EngineError> {
        let Some(g) = self.gpu.as_ref().and_then(|off| off.graph.as_ref()) else {
            return Ok(false);
        };
        if g.first != 0 || ids.len() > LIMIT.min(self.max_ctx) || !ids.starts_with(self.history()) {
            return Ok(false);
        }
        let width = g.max_n;
        self.begin_fast_decode();
        while self.history().len() < ids.len() {
            let rest = &ids[self.history().len()..];
            let count = rest.len().min(width);
            let row = &rest[..if (9..16).contains(&count) { 8 } else { count }];
            if row.len() == 1 {
                // A scalar step may append history before a device error.
                // Discard its prefix and the stale choice, just like a
                // failed multi-row transaction.
                if let Err(error) = self.eval(row[0], true) {
                    self.reset();
                    return Err(error);
                }
            } else if self
                .graph_batch(
                    row,
                    if self.history().len() + row.len() < ids.len() {
                        Batch::PromptPrefix
                    } else {
                        Batch::PromptLast
                    },
                )?
                .is_none()
            {
                self.reset();
                return Err(EngineError::Device("Граф ввода недоступен".into()));
            }
        }
        // A one-row tail goes through the scalar step, which also counts
        // routes. Start the decode-only traffic trace after all input rows.
        if let Some(g) = self.gpu.as_mut().and_then(|off| off.graph.as_mut())
            && let Some(counts) = &mut g.traffic
        {
            *counts = Default::default();
        }
        Ok(true)
    }
    pub(in crate::engine) fn try_sparse_step(&mut self, id: u32) -> Result<bool, EngineError> {
        self.try_sparse_rows(&[id], Batch::SparseStep)
    }
    pub(crate) fn sparse_input(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        if self.history().len() < LIMIT
            || !ids.starts_with(self.history())
            || !self.keep_sparse(ids.len())
        {
            return Ok(());
        }
        let graph = self.gpu.as_ref().unwrap().graph.as_ref().unwrap();
        let width = graph.max_n;
        let skip = graph.sparse.as_ref().is_some_and(|s| s.prefix16.is_some());
        // Unlike feed(), sparse_input() handles the entire remaining
        // document in one call. Keep progress off stderr by default.
        let telemetry = (ids.len().saturating_sub(self.history().len()) >= 4096
            && std::env::var_os("ISKRA_SPARSE_PROGRESS").is_some_and(|x| x == "1"))
        .then(|| (Instant::now(), self.history().len()));
        let mut last_report = std::time::Duration::ZERO;
        while self.history().len() < ids.len() {
            let rest = &ids[self.history().len()..];
            let n = rest.len().min(width);
            let n = if (9..16).contains(&n) { 8 } else { n };
            let mode = sparse_prompt_mode(skip, n, rest.len());
            let paired = if skip && width == 16 && rest.len() > 32 {
                self.try_pair224(&rest[..32])?
            } else {
                false
            };
            if !paired && !self.try_sparse_rows(&rest[..n], mode)? {
                self.end_fast_decode();
                break;
            }
            if let Some((clock, base)) = telemetry {
                let elapsed = clock.elapsed();
                let done = self.history().len();
                if done == ids.len() || (elapsed - last_report).as_secs() >= 30 {
                    last_report = elapsed;
                    let rate = (done - base) as f64 / elapsed.as_secs_f64().max(1e-6);
                    eprintln!(
                        "QSA · ввод {done}/{} · {:.1} ток/с на разреженном участке",
                        ids.len(),
                        rate
                    );
                }
            }
        }
        Ok(())
    }
    fn try_sparse_rows(&mut self, ids: &[u32], mode: Batch) -> Result<bool, EngineError> {
        let start = self.history().len();
        if start < LIMIT || start + ids.len() > self.max_ctx || !self.keep_sparse(start + ids.len())
        {
            return Ok(false);
        }
        if self
            .gpu
            .as_ref()
            .and_then(|o| o.graph.as_ref())
            .is_some_and(|g| g.enabled && !g.sparse_active)
        {
            self.end_fast_decode();
            if !self.keep_sparse(start + ids.len()) {
                return Ok(false);
            }
        }
        let mut off = self.gpu.take().unwrap();
        let g = off.graph.as_mut().unwrap();
        if !g.enabled {
            g.import_mode(&self.st, true);
        }
        let result = g.verify(&off.device, self, ids, mode);
        self.gpu = Some(off);
        if result.is_err() {
            self.reset();
        }
        result
            .map(|_| true)
            .map_err(|e| EngineError::Device(format!("sparse graph: {e:#}")))
    }

    pub(crate) fn try_graph_verify(&mut self, ids: &[u32]) -> Result<Option<usize>, EngineError> {
        self.graph_batch(ids, Batch::Verify)
    }
    fn graph_batch(&mut self, ids: &[u32], mode: Batch) -> Result<Option<usize>, EngineError> {
        if !self
            .gpu
            .as_ref()
            .and_then(|g| g.graph.as_ref())
            .is_some_and(|g| g.enabled)
        {
            return Ok(None);
        }
        let sparse = self
            .gpu
            .as_ref()
            .unwrap()
            .graph
            .as_ref()
            .unwrap()
            .sparse_active
            && mode == Batch::Verify;
        let end = if sparse {
            self.max_ctx
        } else {
            LIMIT.min(self.max_ctx)
        };
        if self.history().len() + ids.len() > end
            || self.gpu.as_ref().unwrap().graph.as_ref().unwrap().max_n < ids.len()
        {
            self.end_fast_decode();
            return Ok(None);
        }
        let mut off = self.gpu.take().unwrap();
        let outcome = off
            .graph
            .as_mut()
            .unwrap()
            .verify(&off.device, self, ids, mode);
        self.gpu = Some(off);
        if outcome.is_err() {
            // Discard the entire uncertain GPU transaction including its history.
            self.reset();
        }
        outcome
            .map(Some)
            .map_err(|e| EngineError::Device(format!("graph verification: {e:#}")))
    }
}
