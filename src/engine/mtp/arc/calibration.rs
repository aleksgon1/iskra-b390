//! Development-only NextN calibration. Reconstruct target residuals from
//! the same inputs as the greedy control, checking every token on device.
//! This diagnostic is NOT an inference benchmark. It deliberately visits
//! even positions a real speculative decoder would have skipped.
use super::*;
use crate::engine::graph::Decoder;
use serde_json::{Value, json};
use std::path::Path;
mod correction;
mod vocab;

fn trace(
    draft: &mut Draft,
    gpu: &Gpu,
    input: &[u32],
    ids: &[u32],
    hidden: &[Vec<f32>],
    hint_rows: &[Vec<f32>],
    warm: &[(u32, Vec<f32>)],
    prime: usize,
    teacher: bool,
) -> Result<Value> {
    ensure!(ids.len() == hidden.len() && warm.len() + ids.len() + MAX_ARC_DRAFT < DRAFT_CTX);
    draft.clear();
    draft
        .arc
        .as_mut()
        .context("Arc draft unavailable")?
        .restart();
    let primed = prime.min(warm.len());
    for (id, h) in &warm[warm.len() - primed..] {
        draft.warm_last(*id, h);
    }
    let mut rows = vec![];
    let mut candidates = vec![];
    // Do not consult the target session's history. It already includes
    // the reference answer. Simulate only what a live decoder could see.
    let mut history = input.to_vec();
    for (i, &first) in ids.iter().enumerate().take(ids.len() - 1) {
        let start = primed + i;
        ensure!(draft.net.st.rope_pos.len() == start);
        let arc = draft.arc.as_mut().unwrap();
        ensure!(arc.local_vocab.is_none() && arc.stream.is_none());
        let mapped = if let Some(v) = &mut arc.extended_vocab {
            let projected = arc.seq.state(v.slot);
            let hints = if v.hints {
                Some(
                    hint_rows
                        .get(i)
                        .context("missing target scores for causal hints")?
                        .as_slice(),
                )
            } else {
                None
            };
            v.refresh_scored(projected, &history, first, hints)?;
            Some(projected.iter().map(|x| x.to_bits()).collect::<Vec<u32>>())
        } else {
            None
        };
        history.push(first);
        let vocab = mapped.as_deref().unwrap_or(&draft.subset);
        arc.seq.state(arc.current.res).copy_from_slice(&hidden[i]);
        let mut token = first;
        let mut chain = vec![];
        let mut options = vec![];
        for j in 0..MAX_ARC_DRAFT.min(ids.len() - 1 - i) {
            let pos = start + j;
            let (next, gap) = arc.step(gpu, &draft.net, pos, token)?;
            ensure!(next < 248320 && gap.is_finite());
            draft.net.st.rope_pos.push([pos as i32; 3]);
            // Diagnostic only. Rank the expected ID using the actual draft
            // scores. A missing ID (zero) is outside the projected vocabulary.
            let scores = arc.seq.state(arc.trace_scores);
            let expected = ids[i + j + 1];
            let selected = if vocab.is_empty() {
                Some(expected as usize)
            } else {
                ensure!(vocab.len() == scores.len());
                vocab.binary_search(&expected).ok()
            };
            let rank = selected.map_or(0, |k| {
                let score = scores[k];
                1 + scores
                    .iter()
                    .enumerate()
                    .filter(|&(idx, &s)| s > score || (idx < k && s == score))
                    .count()
            });
            ensure!((rank == 1) == (next == expected), "draft order mismatch");
            let top = if vocab.is_empty() {
                next as usize
            } else {
                vocab.binary_search(&next).unwrap()
            };
            let peak = scores[top];
            let mut runner = f32::NEG_INFINITY;
            let mut third = f32::NEG_INFINITY;
            let mut mass = 0.0f64;
            for (k, &s) in scores.iter().enumerate() {
                if k == top {
                    continue;
                }
                if s > runner {
                    third = runner;
                    runner = s;
                } else if s > third {
                    third = s;
                }
                if s > peak - 18.0 {
                    mass += f64::from(s - peak).exp();
                }
            }
            ensure!((peak - runner - gap).abs() < 0.0001, "margin mismatch");
            chain.push((next, gap, rank, peak - third, 1.0 / (1.0 + mass)));
            // Off-line only. Replay the correct branch even if it was not
            // the top one. Save alternatives plus their *previous* target
            // scores at the root, never scores from a future target row.
            token = if teacher {
                let previous = &hint_rows[i];
                let mut best = [usize::MAX; 4];
                for (k, &s) in scores.iter().enumerate() {
                    if best[3] != usize::MAX && s <= scores[best[3]] {
                        continue;
                    }
                    let j = best.partition_point(|&idx| idx != usize::MAX && scores[idx] >= s);
                    best.copy_within(j..3, j + 1);
                    best[j] = k;
                }
                ensure!(best[0] == top && best[3] != usize::MAX);
                let alt = best.map(|k| {
                    let id = if vocab.is_empty() { k as u32 } else { vocab[k] };
                    (
                        id,
                        peak - scores[k],
                        previous[id as usize] - previous[first as usize],
                    )
                });
                options.push(alt);
                expected
            } else {
                next
            };
            if eos(token) {
                break;
            }
        }
        // Only the first KV row was written using a target residual.
        draft.rewind(start + 1);
        rows.push(chain);
        if teacher {
            candidates.push(options);
        }
    }
    let arc = draft.arc.as_ref().unwrap();
    let mut report =
        json!({"primed":primed,"steps":arc.seq.submitted,"seconds":arc.seq.seconds,"chains":rows});
    if teacher {
        report["alternatives"] = json!(candidates);
    }
    Ok(report)
}

fn calibrate(correct_residual: bool) -> Result<()> {
    let path = crate::model_path(std::env::var_os("ISKRA_MODEL").map(Into::into))?;
    let model = crate::model::Model::open(&path)?;
    let mut m = Qwen4Exec::new(model.gguf(), 262144)?;
    let mut off = Offload::load(&m.g, 16, 0, 262144, true, 16, true)?;
    ensure!(off.suffix_start() == 0);
    off.graph = Some(Decoder::new(&m, &off, 15)?);
    m.enable_gpu(off);
    let mut draft = None;
    let wide = correct_residual || std::env::var_os("ISKRA_CAL_WIDE").is_some_and(|s| s == "1");
    let mut total = correction::Stats::default();
    let teacher = std::env::var_os("ISKRA_CAL_TEACHER").is_some_and(|s| s == "1");
    let mixed = std::env::var_os("ISKRA_CAL_MIXED").is_some_and(|s| s == "1");
    ensure!(!mixed || wide);
    ensure!(!teacher || !correct_residual);
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join(if mixed {
        "results/mixed-ref-g59.jsonl"
    } else if wide {
        "results/wide-ref-055.jsonl"
    } else {
        "results/greedy-055.jsonl"
    });
    let data = std::fs::read_to_string(base)?;
    ensure!(data.lines().count() == 6);
    for (index, line) in data.lines().enumerate() {
        let row: Value = serde_json::from_str(line)?;
        let input: Vec<u32> = serde_json::from_value(row["input_ids"].clone())?;
        let ids: Vec<u32> = serde_json::from_value(row["token_ids"].clone())?;
        ensure!(
            row["requested_depth"] == 0 && row["graph_prefill"] == wide && row["stop"] == "length"
        );
        ensure!(ids.len() == 128 && input.len() < 128 && !input.is_empty());
        ensure!(input.iter().chain(&ids).all(|&t| t < 248320));
        m.reset();
        m.capture_prefix_rows(input.len(), 127);
        if wide {
            ensure!(m.graph_input(&input)?);
        } else {
            crate::feed(&mut m, &input, 64)?;
        }
        let warm = m
            .draft_prefix
            .take()
            .context("no prompt residuals")?
            .pairs(m.history());
        ensure!(warm.len() + 1 == input.len());
        m.begin_fast_decode();
        let hints = teacher || crate::tuning::setting("ISKRA_DRAFT_HINTS").as_deref() == Some("1");
        let mut hint_rows = Vec::new();
        if hints {
            hint_rows.push(m.logits().to_vec());
        }
        let mut coverage = std::env::var_os("ISKRA_CAL_VOCAB")
            .is_some()
            .then(|| vocab::Coverage::new(&super::super::subset_size(&m.g, 248320, 32768), &input));
        if let Some(test) = &mut coverage {
            test.observe(m.logits(), ids[0], ids[1])?;
        }
        let mut hidden = vec![m.mtp_residual.clone()];
        for chunk in ids.chunks_exact(16) {
            ensure!(
                m.next_id()? == chunk[0],
                "target mismatch at prompt {}, position {}",
                index + 1,
                hidden.len() - 1
            );
            let n = m.try_graph_verify(chunk)?.context("verifier disabled")?;
            ensure!(
                n == 15,
                "unexpected rejection at prompt {}, position {}",
                index + 1,
                hidden.len() + n
            );
            let g = m.gpu.as_mut().unwrap().graph.as_mut().unwrap();
            for j in 0..16 {
                let pos = hidden.len();
                if hints && pos + 1 < ids.len() {
                    hint_rows.push(g.verified_scores(j, 248320).to_vec());
                }
                if let Some(test) = &mut coverage
                    && pos + 1 < ids.len()
                {
                    test.observe(g.verified_scores(j, 248320), ids[pos], ids[pos + 1])?;
                }
                hidden.push(g.verified_residual(j).to_vec());
            }
        }
        hidden.pop();
        if let Some(test) = coverage {
            println!(
                "ISKRA_COVERAGE {}",
                json!({"prompt":index+1,"stats":test.report()})
            );
        }
        if draft.is_none() {
            draft = Some(Draft::new(&m)?);
        }
        let d = draft.as_mut().unwrap();
        if correct_residual {
            let stats = correction::trace(
                d,
                &m.gpu.as_ref().unwrap().device,
                &input,
                &ids,
                &hidden,
                &warm,
            )?;
            total.add(&stats);
            println!("ISKRA_CORRECTION {}", stats.report(index + 1));
            continue;
        }
        let mut scans = vec![];
        for prime in [0, 127] {
            if teacher && prime == 0 {
                continue;
            }
            scans.push(trace(
                d,
                &m.gpu.as_ref().unwrap().device,
                &input,
                &ids,
                &hidden,
                &hint_rows,
                &warm,
                prime,
                teacher,
            )?);
        }
        println!(
            "ISKRA_TRACE {}",
            json!({"prompt":index+1,"wide":wide,"teacher":teacher,"mixed":mixed,"vocab":d.subset.len(),"extend":d.arc.as_ref().is_some_and(|a|a.extended_vocab.is_some()),"scans":scans})
        );
    }
    if correct_residual {
        println!("ISKRA_CORRECTION {}", total.report(0));
    }
    Ok(())
}

fn run_calibration(correct_residual: bool) -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(12)
        .stack_size(8 * 1024 * 1024)
        .build()?
        .install(|| calibrate(correct_residual))
}

#[test]
#[ignore = "requires B390, resident model and the 0.5.5 controls"]
fn trace_each_position() -> Result<()> {
    run_calibration(false)
}

#[test]
#[ignore = "requires B390, resident target and results/wide-ref-055.jsonl"]
fn trace_residual_correction() -> Result<()> {
    run_calibration(true)
}
