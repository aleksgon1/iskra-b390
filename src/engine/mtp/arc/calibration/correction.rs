//! Teacher-forced diagnostic of the second link, never compiled into chat.
//! One first step per start. The variants share that step's true-prefix KV
//! and each overwrites only the following speculative row before reading it.
use super::*;

const N: usize = 8;
const NAMES: [&str; N] = [
    "raw",
    "bias50",
    "bias100",
    "fast_bias",
    "diagonal",
    "same_token",
    "anchor20",
    "away20",
];

// The next operation is hnorm on each of four independent streams. Estimate
// errors in these normalized coordinates, before the learned hnorm weights.
fn normalized(row: &[f32]) -> Result<(Vec<f32>, [f32; STREAMS])> {
    ensure!(row.len() == WIDTH && row.iter().all(|x| x.is_finite()));
    let mut rms = [0.; STREAMS];
    let mut out = Vec::with_capacity(WIDTH);
    for (s, values) in row.chunks_exact(HIDDEN).enumerate() {
        let sum = values.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        rms[s] = (sum / HIDDEN as f64 + 1e-6).sqrt() as f32;
        out.extend(values.iter().map(|x| x / rms[s]));
    }
    Ok((out, rms))
}

#[derive(Default, Clone, Copy)]
struct Moment {
    mean: f32,
    bias: f32,
    fast: f32,
    variance: f32,
    covariance: f32,
}

#[derive(Default)]
struct Online {
    observations: usize,
    moments: Vec<Moment>,
    recent: VecDeque<(u32, Vec<f32>)>,
}

impl Online {
    // At the beginning of start i, hidden[i] is the observed target
    // residual of input i-1. No target for input i is known to this code.
    fn observe(&mut self, token: u32, predicted: &[f32], target: &[f32]) -> Result<()> {
        let (x, _) = normalized(predicted)?;
        let (mut error, _) = normalized(target)?;
        self.observations += 1;
        self.moments.resize(WIDTH, Moment::default());
        let alpha = 1. / self.observations.min(24) as f32;
        let fast = 1. / self.observations.min(4) as f32;
        for ((s, &value), e) in self.moments.iter_mut().zip(&x).zip(&mut error) {
            *e -= value;
            let dx = value - s.mean;
            let de = *e - s.bias;
            s.mean += alpha * dx;
            s.bias += alpha * de;
            s.fast += fast * (*e - s.fast);
            s.variance = (1. - alpha) * (s.variance + alpha * dx * dx);
            s.covariance = (1. - alpha) * (s.covariance + alpha * dx * de);
        }
        if self.recent.len() == 32 {
            self.recent.pop_front();
        }
        self.recent.push_back((token, error));
        Ok(())
    }

    fn variants(&self, token: u32, raw: &[f32], previous: &[f32]) -> Result<[Vec<f32>; N]> {
        let mut out = std::array::from_fn(|_| raw.to_vec());
        let (x, rms) = normalized(raw)?;
        let (anchor, _) = normalized(previous)?;
        let same = self.recent.iter().rev().find(|(id, _)| *id == token);
        for j in 0..WIDTH {
            let scale = rms[j / HIDDEN];
            if let Some(s) = self.moments.get(j) {
                let slope = (s.covariance / (s.variance + 0.125)).clamp(-1., 1.);
                out[1][j] += scale * 0.5 * s.bias;
                out[2][j] += scale * s.bias;
                out[3][j] += scale * s.fast;
                out[4][j] += scale * (s.bias + slope * (x[j] - s.mean));
                out[5][j] += scale * same.map_or(s.bias, |(_, err)| 0.5 * (s.bias + err[j]));
            }
            let delta = scale * 0.2 * (anchor[j] - x[j]);
            out[6][j] += delta;
            out[7][j] -= delta;
        }
        Ok(out)
    }
}

#[derive(Default)]
pub(super) struct Stats {
    positions: usize,
    first_hits: usize,
    eligible: usize,
    second_calls: usize,
    hits: [usize; N],
    changed: [usize; N],
    gained: [usize; N],
    lost: [usize; N],
}

impl Stats {
    fn score(&mut self, choices: [u32; N], expected: u32) {
        self.eligible += 1;
        let baseline = choices[0] == expected;
        for (k, &choice) in choices.iter().enumerate() {
            let hit = choice == expected;
            self.hits[k] += usize::from(hit);
            self.changed[k] += usize::from(choice != choices[0]);
            self.gained[k] += usize::from(hit && !baseline);
            self.lost[k] += usize::from(!hit && baseline);
        }
    }

    pub(super) fn add(&mut self, other: &Self) {
        self.positions += other.positions;
        self.first_hits += other.first_hits;
        self.eligible += other.eligible;
        self.second_calls += other.second_calls;
        for k in 0..N {
            self.hits[k] += other.hits[k];
            self.changed[k] += other.changed[k];
            self.gained[k] += other.gained[k];
            self.lost[k] += other.lost[k];
        }
    }

    pub(super) fn report(&self, prompt: usize) -> Value {
        let variants = std::array::from_fn::<_, N, _>(|k| {
            json!({"name": NAMES[k], "hits": self.hits[k], "gained": self.gained[k],
                   "lost": self.lost[k], "changed": self.changed[k]})
        });
        json!({"prompt":prompt,"wide":true,"positions":self.positions,"first_hits":self.first_hits,
               "eligible":self.eligible,"second_calls":self.second_calls,"variants":variants})
    }
}

pub(super) fn trace(
    draft: &mut Draft,
    gpu: &Gpu,
    input: &[u32],
    ids: &[u32],
    hidden: &[Vec<f32>],
    warm: &[(u32, Vec<f32>)],
) -> Result<Stats> {
    ensure!(ids.len() == hidden.len() && ids.len() >= 3);
    ensure!(warm.len() + 1 == input.len() && input.len() + ids.len() < DRAFT_CTX);
    draft.clear();
    draft
        .arc
        .as_mut()
        .context("Arc draft unavailable")?
        .restart();
    for (token, residual) in warm {
        draft.warm_last(*token, residual);
    }
    let arc = draft.arc.as_mut().unwrap();
    ensure!(
        arc.local_vocab.is_none(),
        "disable ISKRA_DRAFT_LOCAL for this scan"
    );
    let mut history = input.to_vec();
    let mut online = Online::default();
    let mut prior: Option<(u32, Vec<f32>)> = None;
    let mut stats = Stats::default();
    for (i, &first) in ids.iter().take(ids.len() - 1).enumerate() {
        let pos = warm.len() + i;
        let previous = &hidden[i];
        if let Some((token, h)) = prior.take() {
            online.observe(token, &h, previous)?;
        }
        ensure!(online.observations == i && draft.net.st.rope_pos.len() == pos);
        // The precomputed target session already contains the full answer.
        // Only this separate, causal history is visible to vocabulary updates.
        if let Some(v) = &mut arc.extended_vocab {
            v.refresh(arc.seq.state(v.slot), &history, first)?;
        }
        history.push(first);
        arc.seq.state(arc.current.res).copy_from_slice(previous);
        let (next, gap) = arc.step(gpu, &draft.net, pos, first)?;
        ensure!(next < 248320 && gap.is_finite() && arc.pending.is_empty());
        let raw = arc.seq.state(arc.current.res).to_vec();
        draft.net.st.rope_pos.push([pos as i32; 3]);
        stats.positions += 1;
        // The first label only selects eligible starts. No second token,
        // target residual or future history participates in the proposals.
        if next == ids[i + 1] {
            stats.first_hits += 1;
            if i + 2 < ids.len() {
                let variants = online.variants(first, &raw, previous)?;
                let mut choices = [0; N];
                for (k, variant) in variants.iter().enumerate() {
                    if let Some(j) = variants[..k].iter().position(|x| x == variant) {
                        choices[k] = choices[j];
                        continue;
                    }
                    arc.seq.state(arc.current.res).copy_from_slice(variant);
                    // Never advance the logical cursor past the first step.
                    // gqa_prepare replaces K/V at pos+1 on every replay.
                    let (id, gap) = arc.step(gpu, &draft.net, pos + 1, next)?;
                    ensure!(id < 248320 && gap.is_finite());
                    choices[k] = id;
                    stats.second_calls += 1;
                }
                stats.score(choices, ids[i + 2]);
            }
        }
        prior = Some((first, raw));
    }
    Ok(stats)
}

#[test]
fn correction_keeps_baseline_and_only_learns_from_observed_pairs() -> Result<()> {
    let mut online = Online::default();
    let raw: Vec<_> = (0..WIDTH).map(|i| (1 + i / HIDDEN) as f32).collect();
    let target: Vec<_> = raw
        .iter()
        .enumerate()
        .map(|(i, &x)| if i % 2 == 0 { x } else { -x })
        .collect();
    let before = online.variants(7, &raw, &target)?;
    assert!(before[..6].iter().all(|v| v == &raw));
    assert_eq!(online.observations, 0);
    online.observe(7, &raw, &target)?;
    let after = online.variants(7, &raw, &target)?;
    assert_eq!(after[0], raw);
    assert_eq!(after[2], after[5]);
    for (&got, &want) in after[2].iter().zip(&target) {
        assert!((got - want).abs() < 1e-5);
    }
    assert_eq!(online.observations, 1);
    Ok(())
}
