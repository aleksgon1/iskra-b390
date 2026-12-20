//! Run explicitly on the B390 with both GGUF shards and the graph shader.
//! One executor, one set of GPU weights, one recording for all eight widths.
use super::*;
use crate::engine::mtp::argmax;

#[test]
fn aligned_gate_layout_checks_every_reader() -> Result<()> {
    let plan = || {
        let mut p = Plan::default();
        for il in 0..40 {
            let g = p.add(Source::Weight(format!("blk.{il}.ffn_gate_exps.weight")));
            let u = p.add(Source::Weight(format!("blk.{il}.ffn_up_exps.weight")));
            for name in ["moe_gate", "moe_gate_multi", "moe_gate_grouped"] {
                p.op(name, [64, 8, 1], &[g, u, Slot::NONE], &[]);
            }
        }
        p
    };
    let mut p = plan();
    p.op("block_norm", [1, 1, 1], &[Slot::NONE], &[]);
    p.bind_aligned_experts()?;
    assert!(
        p.ops[..120]
            .iter()
            .all(|op| op.kernel.ends_with("_aligned"))
    );
    assert_eq!(p.ops[120].kernel, "block_norm");
    let mut bad = plan();
    bad.ops[119].kernel = "iq_quad_prepared";
    assert!(bad.bind_aligned_experts().is_err());
    let mut mixed = plan();
    mixed.ops[23].inputs[1] = Slot::NONE;
    assert!(mixed.bind_aligned_experts().is_err());
    Ok(())
}

// (submitted tokens including the guaranteed first token, retained tokens).
// Test every cut for every width. End at a nonzero recurrence slot with one
// rejected row to exercise CPU export directly from a partial commit.
fn cases(wide: bool) -> Vec<(usize, usize)> {
    let mut out = vec![(8, 8), (8, 1)];
    if wide {
        for keep in (1..=16).rev() {
            out.push((16, keep));
        }
    }
    for width in 2..=7 {
        for keep in (1..=width).rev() {
            out.push((width, keep));
        }
    }
    for keep in 2..8 {
        out.push((8, keep));
    }
    out
}

fn graph(m: &mut Qwen4Exec) -> &mut Decoder {
    m.gpu.as_mut().unwrap().graph.as_mut().unwrap()
}

fn start(m: &mut Qwen4Exec, prefix: &[u32]) -> Result<()> {
    m.reset();
    m.begin_fast_decode();
    for &id in prefix {
        m.eval(id, true)?;
    }
    // Populate all nine PLE rows and exercise nonempty, non-aligned import.
    m.end_fast_decode();
    m.begin_fast_decode();
    assert_eq!(graph(m).start, prefix.len());
    assert_eq!(graph(m).histogram[0], prefix.len() as u64);
    assert!(graph(m).histogram[1..].iter().all(|&v| v == 0));
    Ok(())
}

fn relative_l2(name: &str, expected: &[f32], actual: &[f32]) -> Result<f64> {
    ensure!(
        expected.len() == actual.len() && !expected.is_empty(),
        "{name} shape"
    );
    let mut delta = 0.0;
    let mut energy = 0.0;
    for (&a, &b) in expected.iter().zip(actual) {
        delta += (f64::from(a) - f64::from(b)).powi(2);
        energy += f64::from(a).powi(2);
    }
    let error = (delta / energy.max(1e-30)).sqrt();
    ensure!(error < 1e-4, "{name} relative L2 error {error:e}");
    Ok(error)
}

struct Frame {
    history: Vec<u32>,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    residual: Vec<f32>,
    ple: Vec<f32>,
}

impl Frame {
    fn capture(m: &mut Qwen4Exec) -> Self {
        Self {
            history: m.history().to_vec(),
            logits: m.logits().to_vec(),
            hidden: m.hidden.clone(),
            residual: m.mtp_residual.clone(),
            ple: graph(m).state(StateKey::PleHistory).to_vec(),
        }
    }

    fn check(&self, m: &mut Qwen4Exec, slot: usize) -> Result<f64> {
        assert_eq!(m.history(), self.history);
        assert_eq!(m.st.rope_pos.len(), self.history.len());
        for (i, &pos) in m.st.rope_pos.iter().enumerate() {
            assert_eq!(pos, [i as i32; 3]);
        }
        assert_eq!(graph(m).committed, slot);
        assert_eq!(argmax(&self.logits)?, argmax(m.logits())?);
        assert_eq!(argmax(m.logits())?, m.next_id()?);
        let err = relative_l2("logits", &self.logits, m.logits())?;
        relative_l2("hidden", &self.hidden, &m.hidden)?;
        relative_l2("residual", &self.residual, &m.mtp_residual)?;
        // Check rejected writes immediately, even if future tokens would
        // overwrite those ring rows before their contents become visible.
        relative_l2("PLE", &self.ple, graph(m).state(StateKey::PleHistory))?;
        Ok(err)
    }
}

fn handoff(m: &mut Qwen4Exec) -> Result<()> {
    m.end_fast_decode();
    let n = m.history().len();
    assert_eq!(m.st.ple_hist.len(), 9);
    for il in 0..m.layers.len() {
        if m.st.ssm[il].is_empty() {
            assert_eq!(m.st.idx_p[il].len(), n / m.kpool * m.idx_dim);
            assert_eq!(m.st.idx_k[il].len(), ((n - 1) % m.kpool + 1) * m.idx_dim);
        }
    }
    // Import also verifies that every K/V cache has exactly n rows. The
    // next token now depends on the exported recurrent and PLE states.
    m.begin_fast_decode();
    m.eval(42, true)?;
    Ok(())
}

fn synthetic_prefix(m: &mut Qwen4Exec, n: usize) {
    m.reset();
    m.st.toks.resize(n, 42);
    m.st.rope_pos = (0..n).map(|i| [i as i32; 3]).collect();
    for i in 0..m.layers.len() {
        if m.st.ssm[i].is_empty() {
            m.st.kv_k[i].synthetic_prefix(n, 0, 0.25);
            m.st.kv_v[i].synthetic_prefix(n, 0, 0.5);
            m.st.idx_k[i].resize((n % m.kpool) * m.idx_dim, 0.);
            m.st.idx_p[i].resize((n / m.kpool) * m.idx_dim, 0.);
        }
    }
}

// Run with ISKRA_SPARSE_GRAPH=1, ISKRA_SPARSE_MTP=1, ISKRA_TILE16=1.
// The synthetic prefix is only a cache fixture. No timing result from
// this test is a measurement on a long user request.
#[test]
#[ignore = "requires B390, full graph coverage and both UD-IQ4_XS shards"]
fn sparse_handoff_and_rejected_rows() -> Result<()> {
    let path = crate::model_path(std::env::var_os("ISKRA_MODEL").map(Into::into))?;
    let model = crate::model::Model::open(&path)?;
    let mut m = Qwen4Exec::new(model.gguf(), 4096)?;
    let streamed = std::env::var_os("ISKRA_SPARSE_STREAM").is_some_and(|v| v == "1");
    let mut off = Offload::load(&m.g, 16, 0, 4096, true, 8, streamed)?;
    let stream_layers = off.stream_layers;
    off.graph = Some(Decoder::new(&m, &off, 7)?);
    m.enable_gpu(off);
    ensure!(graph(&mut m).max_n == 16);
    let setup = |m: &mut Qwen4Exec, offset: usize| -> Result<()> {
        synthetic_prefix(m, LIMIT - 1);
        m.begin_fast_decode();
        m.eval(23, true)?;
        ensure!(m.begin_sparse_mtp());
        for j in 0..offset {
            m.eval(100 + j as u32, true)?;
        }
        Ok(())
    };
    for (width, keep, offset) in [
        (2, 1, 0),
        (3, 2, 1),
        (4, 3, 2),
        (7, 7, 3),
        (8, 5, 3),
        (16, 1, 2),
        (16, 9, 0),
        (16, 16, 1),
    ] {
        setup(&mut m, offset)?;
        let mut ids = Vec::new();
        for _ in 0..keep {
            let id = argmax(m.logits())?;
            ids.push(id);
            m.eval(id, true)?;
        }
        let expected = Frame::capture(&mut m);
        let next = argmax(m.logits())?;
        for j in keep..width {
            ids.push((next + 1 + j as u32) % (m.logits().len() as u32));
        }
        m.end_fast_decode();
        m.eval(next, true)?;
        let follow = Frame::capture(&mut m);
        setup(&mut m, offset)?;
        let accesses = |m: &mut Qwen4Exec| {
            let metrics = graph(m).metrics();
            let stream = &metrics["expert_stream"];
            assert_eq!(stream["sparse"], true);
            assert_eq!(stream["layers"], stream_layers as u64);
            assert_eq!(stream["slots"], 128);
            assert_eq!(stream["pool_mib"], 208);
            assert_eq!(
                stream["saved_weight_mib"],
                (416 * stream_layers - 208) as u64
            );
            let counter = |name: &str| {
                let data = stream[name].as_array().unwrap();
                assert_eq!(data.len(), stream_layers);
                data.iter().map(|v| v.as_u64().unwrap()).collect::<Vec<_>>()
            };
            let routes = counter("layer_routes");
            let misses = stream["misses"].as_u64().unwrap();
            assert_eq!(counter("layer_misses").iter().sum::<u64>(), misses);
            assert_eq!(
                routes.iter().sum::<u64>(),
                stream["hits"].as_u64().unwrap() + misses
            );
            (counter("layer_calls"), routes)
        };
        let before = streamed.then(|| accesses(&mut m));
        assert_eq!(m.try_graph_verify(&ids)?, Some(keep - 1));
        if let Some((calls, routes)) = before {
            // Every proposed rank is handled once. Rebuilding a partial
            // state after a rejection must not run any streamed FFN again.
            let (after_calls, after_routes) = accesses(&mut m);
            for i in 0..stream_layers {
                assert_eq!(after_calls[i] - calls[i], 1);
                assert_eq!(after_routes[i] - routes[i], (width * 8) as u64);
            }
        }
        let error = expected.check(&mut m, keep - 1)?;
        for il in 0..40 {
            if m.st.ssm[il].is_empty() {
                let n = m.history().len();
                ensure!(m.st.kv_k[il].len() == n && m.st.kv_v[il].len() == n);
                ensure!(m.st.idx_p[il].len() == n / 4 * 128);
                ensure!(m.st.idx_k[il].len() == ((n - 1) % 4 + 1) * 128);
            }
        }
        m.end_fast_decode();
        m.eval(next, true)?;
        let after = follow.check(&mut m, 0)?;
        eprintln!("width={width} kept={keep} offset={offset} relative_l2={error:e} next={after:e}");
    }
    Ok(())
}

// Allocation and numerical test only. The artificial prefix is not a
// document, a retrieval test, or a measurement of generation throughput.
#[test]
#[ignore = "requires Arc B390 and two GGUF shards with streamed sparse graph"]
fn end_of_256k_sparse_window() -> Result<()> {
    const END: usize = 262144;
    const PREFIX: usize = END - 17;
    let path = crate::model_path(std::env::var_os("ISKRA_MODEL").map(Into::into))?;
    let model = crate::model::Model::open(&path)?;
    let mut m = Qwen4Exec::new(model.gguf(), END)?;
    let mut off = Offload::load(&m.g, 16, 0, END, true, 8, true)?;
    ensure!(off.stream_layers == 8);
    off.graph = Some(Decoder::new(&m, &off, 7)?);
    m.enable_gpu(off);
    // Reserve the full paged Q8 cache and indices before populating it.
    let free = crate::device::available_mib().context("unknown free RAM")?;
    ensure!(
        free >= 1536 + (END as u64 * 12160).div_ceil(1 << 20) + 224,
        "insufficient RAM for test: {free}"
    );
    let init = |m: &mut Qwen4Exec| -> Result<()> {
        synthetic_prefix(m, PREFIX);
        ensure!(m.begin_sparse_mtp());
        let after = crate::device::available_mib().context("unknown free RAM")?;
        ensure!(after >= 1584);
        eprintln!("synthetic prefix={PREFIX} free_after_mib={after}");
        Ok(())
    };
    let rest: Vec<_> = (100u32..117).collect();
    init(&mut m)?;
    for &id in &rest {
        m.eval(id, true)?;
    }
    ensure!(m.history().len() == END);
    let expected = Frame::capture(&mut m);
    m.end_fast_decode();
    init(&mut m)?;
    let mut ids = m.history().to_vec();
    ids.extend_from_slice(&rest);
    m.sparse_input(&ids)?;
    ensure!(m.history().len() == END);
    let error = expected.check(&mut m, 0)?;
    let g = graph(&mut m).metrics();
    let stats = &g["sparse"];
    ensure!(g["layers"] == 40 && stats["prompt_rows"] == 17 && stats["skipped_heads"] == 1);
    let pool = &g["expert_stream"];
    ensure!(pool["layers"] == 8 && pool["pool_mib"] == 208);
    for il in 0..40 {
        if m.st.ssm[il].is_empty() {
            ensure!(m.st.kv_k[il].len() == END && m.st.kv_v[il].len() == END);
            ensure!(m.st.idx_p[il].len() == END / 4 * 128 && m.st.idx_k[il].len() == 4 * 128);
        }
    }
    eprintln!("synthetic end={END} serial_vs_tiles_relative_l2={error:e} pool={pool}");
    ensure!(error == 0.);
    Ok(())
}

fn check_prompt_heads(m: &mut Qwen4Exec, prompt: &[u32]) -> Result<()> {
    // Compare against the original programs on the very same graph and
    // width. Nine rows also test a skipped tile followed by a scalar step.
    for (count, slot) in [(9, 0), (16, 15)] {
        let enabled = if count == 9 {
            graph(m).prompt.prefix8.is_some()
        } else {
            graph(m).prompt.last16.is_some()
        };
        if !enabled {
            ensure!(
                std::env::var_os("ISKRA_REQUIRE_SPLIT_HEADS").is_none(),
                "prompt optimization missing for {count} rows"
            );
            continue;
        }
        let ids = &prompt[..count];
        let prefix8 = graph(m).prompt.prefix8.take();
        let last16 = graph(m).prompt.last16.take();
        m.reset();
        m.capture_prefix_rows(count, 127);
        ensure!(m.graph_input(ids)?);
        let expected = Frame::capture(m);
        let warm = m.draft_prefix.take().unwrap().pairs(m.history());
        assert_eq!(warm.len(), count - 1);
        graph(m).prompt.prefix8 = prefix8;
        graph(m).prompt.last16 = last16;

        m.reset();
        m.capture_prefix_rows(count, 127);
        ensure!(m.graph_input(ids)?);
        assert_eq!(graph(m).skipped_prompt_rows, 8);
        expected.check(m, slot)?;
        ensure!(
            expected
                .logits
                .iter()
                .zip(m.logits())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "prompt width {count} changed vocabulary logits"
        );
        let actual = m.draft_prefix.take().unwrap().pairs(m.history());
        ensure!(actual == warm, "prompt width {count} changed draft pairs");
        eprintln!(
            "Prompt {count}: all {} logits match bitwise and {} pairs match",
            expected.logits.len(),
            actual.len()
        );
        m.end_fast_decode();
    }
    // The first 8 valid rows have already been committed. A failed final
    // scalar step must invalidate even that prefix before another request.
    m.reset();
    let mut bad = prompt[..9].to_vec();
    bad[8] = u32::MAX;
    m.capture_prefix_rows(9, 127);
    assert!(m.graph_input(&bad).is_err());
    assert!(m.history().is_empty() && m.draft_prefix.is_none());
    assert!(!graph(m).enabled && graph(m).choice.is_none());
    eprintln!("Prompt 9: rejected invalid tail, cleared session");
    Ok(())
}

fn check_rejected_edit(m: &mut Qwen4Exec, prompt: &[u32]) -> Result<()> {
    // Force a wrong sixth proposal followed by valid but untrusted IDs.
    // Check the next decision and state against a serial greedy run.
    m.reset();
    ensure!(m.graph_input(prompt)?);
    let mut ids = Vec::new();
    for _ in 0..6 {
        let id = m.next_id()?;
        ensure!(!matches!(id, 248044 | 248046));
        ids.push(id);
        m.eval(id, true)?;
    }
    let expected = Frame::capture(m);
    let correction = m.next_id()?;
    m.eval(correction, true)?;
    let resumed = Frame::capture(m);
    m.reset();
    ensure!(m.graph_input(prompt)?);
    let mut spec = crate::engine::mtp::Speculator::new(m, 7)?;
    let mut candidate = ids.clone();
    candidate.resize(16, if correction == 42 { 43 } else { 42 });
    spec.attach_edit(m.history().len(), candidate);
    let current = m.next_id()?;
    assert_eq!(current, ids[0]);
    let extra = spec.advance(m, current, 32)?;
    assert_eq!(extra, ids[1..]);
    assert_eq!(spec.metrics()["edit_proposed"], 15);
    assert_eq!(spec.metrics()["edit_accepted"], 5);
    assert_eq!(spec.metrics()["rollbacks"], 1);
    expected.check(m, 5).context("partial edit")?;
    assert_eq!(m.next_id()?, correction);
    assert!(spec.advance(m, correction, 1)?.is_empty());
    resumed
        .check(m, 0)
        .context("first token after rejected edit")?;
    spec.finish(m);
    println!("GPU edit accepted 5 of 15 proposals, verified correction and recurrent state");
    Ok(())
}

fn check_live_turns(m: &mut Qwen4Exec, prompt: &[u32]) -> Result<()> {
    // The exact same two batches, either in one call or across a chat turn.
    // Export at LIMIT - 1 so even an elastic graph can reimport and consume
    // the final dense token before retirement. No second model is needed.
    let width = graph(m).max_n;
    let start = LIMIT - 1 - width - 3;
    let mut ids = vec![42; start];
    ids.extend_from_slice(&prompt[..width + 3]);
    synthetic_prefix(m, start);
    ensure!(m.graph_input(&ids)?);
    let continuous = Frame::capture(m);
    let batches = graph(m).histogram.clone();
    handoff(m)?;
    assert_eq!(m.history().len(), LIMIT);
    let resumed = Frame::capture(m);

    synthetic_prefix(m, start);
    assert!(!graph(m).enabled);
    ensure!(m.graph_input(&ids[..start + width])?);
    assert_eq!(graph(m).committed, width - 1);
    let handoff_time = graph(m).sync_s;
    let spec = crate::engine::mtp::Speculator::new(m, 1)?;
    spec.finish(m);
    assert!(graph(m).enabled);
    ensure!(m.graph_input(&ids)?);
    assert_eq!(graph(m).start, start);
    assert_eq!(graph(m).sync_s, handoff_time);
    assert_eq!(graph(m).histogram, batches);
    continuous.check(m, 2).context("second chat turn")?;
    handoff(m)?;
    resumed
        .check(m, 0)
        .context("chat export at the dense limit")?;
    Ok(())
}

#[test]
#[ignore = "requires B390, all 40 resident layers and both UD-IQ4_XS GGUF shards"]
fn gpu_graph_verify_matches_serial() -> Result<()> {
    let path = crate::model_path(std::env::var_os("ISKRA_MODEL").map(Into::into))?;
    let model = crate::model::Model::open(&path)?;
    let mut m = Qwen4Exec::new(model.gguf(), LIMIT + 16)?;
    let elastic = std::env::var_os("ISKRA_ELASTIC_GRAPH").is_some_and(|x| x == "1");
    let mut off = Offload::load(
        &m.g,
        16,
        0,
        if elastic { 262144 } else { LIMIT },
        true,
        8,
        elastic,
    )?;
    let will_retire = off.needs_retirement();
    off.graph = Some(Decoder::new(&m, &off, 7)?);
    m.enable_gpu(off);
    let prompt = model.chat("Продолжи ряд чисел через запятую. 1, 2, 3, 4, 5,")?;
    let prefix = prompt.get(..11).context("short tokenized prefix")?;
    start(&mut m, prefix)?;
    let wide = graph(&mut m).max_n == 16;

    // Build the expected continuation solely with width-one graph steps.
    // Never consume a rejected token in the reference run.
    let mut reference = Vec::new();
    for (index, (width, keep)) in cases(wide).into_iter().enumerate() {
        let mut ids = Vec::new();
        for _ in 0..keep {
            let next = argmax(m.logits())?;
            ids.push(next);
            m.eval(next, true)?;
        }
        let expected = Frame::capture(&mut m);
        // The first mismatch forces the exact rejection boundary. All later
        // candidate tokens remain in range but are deliberately distinct.
        let correct = argmax(m.logits())? as usize;
        for j in keep..width {
            ids.push(((correct + 1 + j - keep) % m.logits().len()) as u32);
        }
        // Alternate batch-to-batch transitions and batch-to-single transitions.
        let probe = if index % 2 == 1 {
            m.eval(correct as u32, true)?;
            Some(Frame::capture(&mut m))
        } else {
            None
        };
        reference.push((ids, expected, probe));
    }
    handoff(&mut m)?;
    let resumed = Frame::capture(&mut m);

    start(&mut m, prefix)?;
    for ((width, keep), (ids, expected, probe)) in cases(wide).into_iter().zip(reference) {
        let submitted = graph(&mut m).seq.submitted;
        let accepted = m
            .try_graph_verify(&ids)?
            .context("GPU verifier fell back")?;
        assert_eq!(accepted + 1, keep, "width {width}, ids {ids:?}");
        let extra = u64::from(graph(&mut m).rebuild_program.is_some() && keep > 1 && keep < width);
        let cuts = m.gpu.as_ref().unwrap().stream_layers as u64;
        assert_eq!(graph(&mut m).seq.submitted, submitted + 1 + extra + cuts);
        let error = expected
            .check(&mut m, keep - 1)
            .with_context(|| format!("width {width}, retained {keep}"))?;
        println!(
            "GPU verifier width={width} retained={keep} rejected={} logits rel_l2={error:.3e}",
            width - keep
        );
        if let Some(probe) = probe {
            m.eval(*probe.history.last().unwrap(), true)?;
            probe.check(&mut m, 0).context("step after rollback")?;
        }
    }
    assert_eq!(&graph(&mut m).histogram[1..8], &[2, 3, 4, 5, 6, 7, 8]);
    if wide {
        assert_eq!(graph(&mut m).histogram[15], 16);
    }
    if graph(&mut m).rebuild_program.is_some() {
        assert_eq!(graph(&mut m).rebuild_count, if wide { 35 } else { 21 });
        let pool = if m.gpu.as_ref().unwrap().stream_layers > 0 {
            if wide { 208 } else { 104 }
        } else {
            0
        };
        assert!(graph(&mut m).seq.allocated < (pool + if wide { 510 } else { 440 }) << 20);
    }
    handoff(&mut m)?;
    resumed.check(&mut m, 0).context("step after CPU handoff")?;
    m.end_fast_decode();
    // A known input batch is allowed to contain non-greedy tokens. It must
    // produce exactly the state of consuming the same tokens one by one.
    m.reset();
    m.begin_fast_decode();
    let count = if wide { 27 } else { 11 };
    let mut serial_rows = Vec::new();
    for &id in &prompt[..count] {
        m.eval(id, true)?;
        serial_rows.push(m.mtp_residual.clone());
    }
    let single = Frame::capture(&mut m);
    m.end_fast_decode();
    m.reset();
    m.capture_prefix_rows(count, 127);
    ensure!(m.graph_input(&prompt[..count])?);
    let pairs = m.draft_prefix.take().unwrap().pairs(m.history());
    assert_eq!(pairs.len(), count - 1);
    for (j, (id, row)) in pairs.iter().enumerate() {
        assert_eq!(*id, prompt[j + 1]);
        relative_l2("warm prompt residual", &serial_rows[j], row)?;
    }
    if graph(&mut m).prompt.prefix.is_some() {
        let extra = u64::from(graph(&mut m).prompt.prefix8.is_some());
        assert_eq!(graph(&mut m).skipped_heads, 1 + extra);
        assert_eq!(
            graph(&mut m).skipped_prompt_rows,
            if wide { 16 + 8 * extra } else { 8 }
        );
    }
    assert_eq!(graph(&mut m).histogram[..8], [0, 0, 1, 0, 0, 0, 0, 1]);
    if wide {
        assert_eq!(graph(&mut m).histogram[15], 1);
    }
    single.check(&mut m, 2).context("batched graph input")?;
    m.end_fast_decode();
    check_prompt_heads(&mut m, &prompt)?;

    if wide && std::env::var_os("ISKRA_NO_LOOKUP").is_none() {
        check_rejected_edit(&mut m, &prompt)?;
    }
    check_live_turns(&mut m, &prompt)?;
    // /reset must discard the still-active graph, including its last
    // decision and recurrence slot, before starting a fresh conversation.
    m.reset();
    assert!(!graph(&mut m).enabled);
    assert!(graph(&mut m).choice.is_none());
    // Continue from a previous turn with one token. This consumes exactly
    // the pair for the new input, without duplicating the final decode pair.
    ensure!(m.graph_input(&prompt[..count - 1])?);
    m.capture_prefix_rows(count, 127);
    ensure!(m.graph_input(&prompt[..count])?);
    let pairs = m.draft_prefix.take().unwrap().pairs(m.history());
    assert_eq!(pairs.len(), 1);
    assert_eq!(pairs[0].0, prompt[count - 1]);
    relative_l2(
        "first new prompt pair",
        &serial_rows[count - 2],
        &pairs[0].1,
    )?;
    assert_eq!(graph(&mut m).start, 0);
    single.check(&mut m, 0).context("chat after reset")?;
    m.end_fast_decode();

    // Initialise a synthetic prefix and consume the last dense row using the
    // real GPU decoder. Check automatic export and transition to sparse QSA.
    synthetic_prefix(&mut m, LIMIT - 3);
    m.begin_fast_decode();
    m.eval(42, true)?;
    let mut spec = crate::engine::mtp::Speculator::new(&mut m, 1)?;
    // 73 has no earlier occurrence, so this must request a neural
    // proposal with space for exactly one more verification row.
    let stream = std::env::var_os("ISKRA_STREAM_DRAFT").is_some_and(|x| x == "1");
    let expect_arc = m.gpu.as_ref().unwrap().draft_budget_mib() >= if stream { 76 } else { 587 };
    let _ = spec.advance(&mut m, 73, 2)?;
    if expect_arc {
        ensure!(
            spec.metrics()["draft_arc"].is_object(),
            "draft graph was not loaded"
        );
        if stream {
            assert_eq!(spec.metrics()["draft_arc"]["stream"], true);
        }
    }
    if m.history().len() < LIMIT {
        m.eval(m.next_id()?, true)?;
    }
    assert_eq!(m.history().len(), LIMIT);
    assert!(graph(&mut m).enabled);
    for step in 1..=4 {
        let next = argmax(m.logits())?;
        if step == 1 {
            assert!(
                spec.advance(&mut m, next, if will_retire { 8 } else { 1 })?
                    .is_empty()
            );
            assert!(spec.metrics()["draft_arc"].is_null());
            if will_retire {
                assert_eq!(spec.metrics()["max_depth"], 0);
                assert!(spec.metrics()["draft_vocab"].is_null());
            }
        } else {
            m.eval(next, true)?;
        }
        let off = m.gpu.as_ref().unwrap();
        assert_eq!(off.retired, will_retire);
        if will_retire {
            assert!(off.graph.is_none());
        } else {
            assert!(!off.graph.as_ref().unwrap().enabled);
        }
        assert_eq!(m.history().len(), LIMIT + step);
        ensure!(
            m.logits().iter().all(|v| v.is_finite()),
            "non-finite output on QSA handoff"
        );
        for i in 0..40 {
            if m.st.ssm[i].is_empty() {
                assert_eq!(m.st.idx_p[i].len(), (LIMIT + step) / 4 * 128);
            }
        }
    }
    spec.finish(&mut m);
    assert!(m.mtp_cache.is_none());
    if will_retire {
        m.reset();
        m.begin_fast_decode();
        assert!(m.gpu.as_ref().unwrap().graph.is_none());
        let spec = crate::engine::mtp::Speculator::new(&mut m, 7)?;
        assert_eq!(spec.metrics()["max_depth"], 0);
        m.eval(42, true)?;
        assert!(m.logits().iter().all(|v| v.is_finite()));
    }
    Ok(())
}
