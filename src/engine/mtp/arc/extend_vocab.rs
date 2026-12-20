//! Keep the fixed prediction vocabulary and add a small per-answer LRU.
//! Optional hints borrow just the target row that produced the current
//! token. Never insert hints into committed history or the LRU.
use super::{DRAFT_CTX, Slot};
use anyhow::{Result, ensure};
use std::time::Instant;

pub(super) const EXTRA: usize = 256;

// Approximate top candidates by parallel tournaments in L1. A collision
// can lose a hint, never change a verified token. No full-vocabulary sort.
const BINS: usize = 1024;
const KEEP_SEEDS: usize = 32;
fn hint_ids(logits: &[f32], fixed: &[bool], keep: &[u32], count: usize) -> Vec<u32> {
    let mut maxima = [f32::NEG_INFINITY; BINS];
    let mut best = [0u32; BINS];
    for (i, row) in logits.chunks(BINS).enumerate() {
        let first = (i * BINS) as u32;
        for j in 0..row.len() {
            let x = row[j];
            let win = x > maxima[j];
            maxima[j] = if win { x } else { maxima[j] };
            best[j] = if win { first + j as u32 } else { best[j] };
        }
    }
    let mut candidates = Vec::with_capacity(BINS);
    for (id, score) in best.into_iter().zip(maxima) {
        if score.is_finite() && !fixed[id as usize] && !keep.contains(&id) {
            candidates.push((id, score));
        }
    }
    if candidates.len() > count {
        candidates.select_nth_unstable_by(count, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        candidates.truncate(count);
    }
    candidates.into_iter().map(|p| p.0).collect()
}

pub(super) struct ExtendedVocab {
    pub slot: Slot,
    base: Vec<u32>,
    fixed: Vec<bool>,
    vocab: usize,
    seed: Vec<u32>,
    recent: Vec<u32>,
    seen: Vec<u32>,
    pub active: usize,
    pub hints: bool,
    pub hint_count: usize,
    pub updates: usize,
    pub seconds: f64,
}

impl ExtendedVocab {
    pub fn new(slot: Slot, base: &[u32], vocab: usize) -> Result<Self> {
        ensure!(
            !base.is_empty()
                && base.len().is_multiple_of(8)
                && base.len() + EXTRA <= vocab
                && vocab <= u32::MAX as usize
                && base.windows(2).all(|w| w[0] < w[1])
                && (base[base.len() - 1] as usize) < vocab,
            "invalid static MTP vocabulary"
        );
        // A recorded dispatch always projects the same number of rows.
        // Fill unused slots with unique IDs to avoid a duplicated winner
        // making the confidence margin zero. Evict higher seed IDs first.
        let mut seed: Vec<_> = (0..vocab as u32)
            .filter(|id| base.binary_search(id).is_err())
            .take(EXTRA)
            .collect();
        seed.reverse();
        let mut fixed = vec![false; vocab];
        for &id in base {
            fixed[id as usize] = true;
        }
        Ok(Self {
            fixed,
            slot,
            base: base.to_vec(),
            vocab,
            recent: seed.clone(),
            seed,
            seen: Vec::new(),
            active: 0,
            hints: false,
            hint_count: 0,
            updates: 0,
            seconds: 0.,
        })
    }

    fn reset_history(&mut self) {
        self.seen.clear();
        self.recent.clone_from(&self.seed);
        self.active = 0;
        self.hint_count = 0;
    }

    pub fn clear(&mut self, output: &mut [f32]) {
        self.reset_history();
        self.updates = 0;
        self.seconds = 0.;
        output.fill(0.);
    }

    fn write_sorted(&mut self, output: &mut [f32], scores: Option<&[f32]>) {
        // Preserve deterministic lowest-token tie breaking in draft_pick.
        let spare = if scores.is_some() {
            EXTRA.saturating_sub(self.active + KEEP_SEEDS)
        } else {
            0
        };
        let mut extra = self.recent[spare..].to_vec();
        self.hint_count = 0;
        if let Some(logits) = scores
            && spare > 0
        {
            let hints = hint_ids(logits, &self.fixed, &extra, spare);
            self.hint_count = hints.len();
            extra.extend(hints);
        }
        if extra.len() < EXTRA {
            for &id in self.recent[..spare].iter().rev() {
                if !extra.contains(&id) {
                    extra.push(id);
                }
                if extra.len() == EXTRA {
                    break;
                }
            }
        }
        extra.sort_unstable();
        let mut rest = self.base.as_slice();
        let mut dst = output;
        for id in extra {
            let n = rest.partition_point(|&x| x < id);
            for (word, &src) in dst[..n].iter_mut().zip(rest) {
                *word = f32::from_bits(src);
            }
            dst[n] = f32::from_bits(id);
            dst = &mut dst[n + 1..];
            rest = &rest[n..];
        }
        debug_assert_eq!(dst.len(), rest.len());
        for (word, &src) in dst.iter_mut().zip(rest) {
            *word = f32::from_bits(src);
        }
    }

    // The small ranking matrix follows the static subset. The tail must
    // remain separate, since a merged vocabulary would shift its rows.
    pub(super) fn write_screen(&self, output: &mut [f32]) -> Result<()> {
        ensure!(
            !self.hints && self.recent.len() == EXTRA && output.len() == self.base.len() + EXTRA
        );
        for (dst, src) in output.iter_mut().zip(self.base.iter().chain(&self.recent)) {
            *dst = f32::from_bits(*src);
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn refresh(&mut self, output: &mut [f32], history: &[u32], first: u32) -> Result<()> {
        self.refresh_scored(output, history, first, None)
    }
    pub fn refresh_scored(
        &mut self,
        output: &mut [f32],
        history: &[u32],
        first: u32,
        scores: Option<&[f32]>,
    ) -> Result<()> {
        let t = Instant::now();
        ensure!(
            scores.is_none_or(|s| s.len() == self.vocab) && scores.is_some() == self.hints,
            "invalid MTP hint source"
        );
        ensure!(
            output.len() == self.base.len() + EXTRA && history.len() < DRAFT_CTX,
            "invalid MTP extension shape"
        );
        // The last refresh included its guaranteed first token. The next
        // history normally includes it plus all accepted and lookup rows.
        // A rollback into that prefix must discard stale IDs completely.
        if !history.starts_with(&self.seen) {
            self.reset_history();
        }
        let new = &history[self.seen.len()..];
        ensure!(
            (first as usize) < self.vocab && new.iter().all(|&id| (id as usize) < self.vocab),
            "invalid token in MTP history"
        );
        let mut changed = self.seen.is_empty();
        for id in new.iter().copied().chain([first]) {
            self.seen.push(id);
            if self.base.binary_search(&id).is_ok() {
                continue;
            }
            if let Some(i) = self.recent.iter().position(|&x| x == id) {
                // Seeds stay in front of every previously observed token.
                self.active += usize::from(i < EXTRA - self.active);
                self.recent.remove(i);
            } else {
                self.active = (self.active + 1).min(EXTRA);
                self.recent.remove(0);
                changed = true;
            }
            self.recent.push(id);
        }
        if changed || scores.is_some() {
            self.write_sorted(output, scores);
            self.updates += 1;
        }
        self.seconds += t.elapsed().as_secs_f64();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(out: &[f32]) -> Vec<u32> {
        out.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn static_set_and_newly_committed_ids_coexist() -> Result<()> {
        let base = [0, 1, 4, 8, 16, 33, 512, 1023];
        let mut v = ExtendedVocab::new(Slot(0), &base, 1024)?;
        let mut out = vec![0.; base.len() + EXTRA];
        v.refresh(&mut out, &[0, 2, 2, 513], 514)?;
        assert_eq!(v.active, 3);
        let selected = ids(&out);
        assert!(selected.windows(2).all(|w| w[0] < w[1]));
        for id in base.into_iter().chain([2, 513, 514]) {
            assert!(selected.contains(&id));
        }
        v.refresh(&mut out, &[0, 2, 2, 513, 514, 1, 514], 2)?;
        assert_eq!(v.updates, 1);
        assert_eq!(v.active, 3);
        assert_eq!(ids(&out), selected);
        v.refresh(&mut out, &[0, 2, 2, 513, 514, 1, 514, 2, 710, 711], 712)?;
        assert_eq!(v.updates, 2);
        assert_eq!(v.active, 6);
        assert!(ids(&out).ends_with(&[710, 711, 712, 1023]));
        Ok(())
    }

    #[test]
    fn evicts_only_extra_ids_and_forgets_a_rewound_turn() -> Result<()> {
        let base = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut v = ExtendedVocab::new(Slot(0), &base, 1024)?;
        let mut out = vec![0.; base.len() + EXTRA];
        let mut history: Vec<_> = (500..756).collect();
        v.refresh(&mut out, &history, 500)?;
        history.push(500);
        v.refresh(&mut out, &history, 756)?;
        let selected = ids(&out);
        assert!(selected.starts_with(&base));
        assert!(selected.contains(&500) && !selected.contains(&501));
        assert!(selected.contains(&756));
        assert_eq!(v.active, EXTRA);
        v.refresh(&mut out, &[500], 900)?;
        assert_eq!(v.active, 2);
        assert!(ids(&out).ends_with(&[500, 900]));
        v.clear(&mut out);
        assert_eq!((v.updates, v.active, v.seconds), (0, 0, 0.));
        assert!(ids(&out).iter().all(|&v| v == 0));
        v.refresh(&mut out, &[], 7)?;
        assert_eq!(ids(&out), (0..264).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn target_hints_preserve_history_forget_stale_ids_and_fill_empty_bins() -> Result<()> {
        let base = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut v = ExtendedVocab::new(Slot(0), &base, 5001)?;
        v.hints = true;
        let mut out = vec![0.; base.len() + EXTRA];
        let mut scores = vec![f32::NEG_INFINITY; 5001];
        scores[30] = 8.;
        scores[4400] = 5.;
        scores[4400 - BINS] = 4.;
        scores[5000] = 6.;
        scores[3123] = f32::NAN;
        v.refresh_scored(&mut out, &[900, 3067], 2991, Some(&scores))?;
        let ids1 = ids(&out);
        assert!(ids1.windows(2).all(|w| w[0] < w[1]));
        for id in [30, 4400, 5000, 900, 3067, 2991] {
            assert!(ids1.contains(&id));
        }
        assert!(!ids1.contains(&3123) && !ids1.contains(&(4400 - BINS as u32)));
        assert_eq!(v.hint_count, 2);
        scores.fill(0.);
        v.refresh_scored(&mut out, &[900, 3067, 2991], 4400, Some(&scores))?;
        let ids2 = ids(&out);
        assert!(ids2.windows(2).all(|w| w[0] < w[1]));
        assert!(ids2.contains(&4400) && !ids2.contains(&5000));
        assert!(
            v.refresh_scored(&mut out, &[], 1, Some(&scores[1..]))
                .is_err()
        );
        let full = (3700..3956).collect::<Vec<u32>>();
        v.refresh_scored(&mut out, &full, 3700, Some(&scores))?;
        assert_eq!(v.hint_count, 0);
        assert_eq!(&ids(&out)[8..], &full);
        v.clear(&mut out);
        assert_eq!((v.active, v.hint_count), (0, 0));
        Ok(())
    }
    #[test]
    fn rejects_invalid_shapes_and_out_of_range_ids() -> Result<()> {
        let base = [0, 1, 2, 3, 4, 5, 6, 7];
        assert!(ExtendedVocab::new(Slot(0), &base, 263).is_err());
        assert!(ExtendedVocab::new(Slot(0), &[0; 8], 1024).is_err());
        let mut v = ExtendedVocab::new(Slot(0), &base, 1024)?;
        let mut out = vec![0.; 264];
        assert!(v.refresh(&mut out[..256], &[], 1).is_err());
        assert!(v.refresh(&mut out, &[], 1024).is_err());
        assert!(v.refresh(&mut out, &[1024], 1).is_err());
        assert!(v.refresh(&mut out, &[1; DRAFT_CTX], 1).is_err());
        Ok(())
    }
}
