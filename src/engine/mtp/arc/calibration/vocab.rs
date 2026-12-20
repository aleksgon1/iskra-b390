//! Causal shortlist coverage, for the calibration test only. A past target
//! head is ranked with the exclusions known when that head was evaluated.
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::collections::VecDeque;

const WINDOW: usize = 8;
const MAX_VOCAB: usize = 262_144;
const UNRANKED: u32 = u32::MAX;

#[derive(Default)]
struct View {
    logits: Vec<f32>,
    known: Vec<u64>,
}

pub(super) struct Coverage {
    total: usize,
    required: usize,
    known: Vec<u64>,
    past: VecDeque<View>,
    // One row per missing label: current raw/filtered, recent raw/filtered.
    ranks: Vec<[u32; 4]>,
}

fn mark(bits: &mut [u64], id: usize) {
    bits[id / 64] |= 1u64 << (id % 64);
}

fn contains(bits: &[u64], id: usize) -> bool {
    bits[id / 64] & (1u64 << (id % 64)) != 0
}

fn rank(logits: &[f32], known: &[u64], label: usize) -> [u32; 2] {
    let score = logits[label];
    if !score.is_finite() {
        return [UNRANKED; 2];
    }
    let mut raw = 1;
    let mut filtered = 1;
    for (id, &value) in logits.iter().enumerate() {
        // The target distinguishes signed zero and breaks exact ties by ID.
        if value.is_finite()
            && (value.total_cmp(&score).is_gt()
                || (value.to_bits() == score.to_bits() && id < label))
        {
            raw += 1;
            filtered += u32::from(!contains(known, id));
        }
    }
    [raw, filtered]
}

impl Coverage {
    pub(super) fn new(base: &[u32], input: &[u32]) -> Self {
        // Bound allocation even before the first logits row establishes
        // the actual width. Reject invalid initial IDs in observe().
        let mut known = vec![0; MAX_VOCAB / 64];
        let mut required = 0;
        for &id in base.iter().chain(input) {
            let id = id as usize;
            required = required.max(id.saturating_add(1));
            if id < MAX_VOCAB {
                mark(&mut known, id);
            }
        }
        Self {
            total: 0,
            required,
            known,
            past: VecDeque::with_capacity(WINDOW - 1),
            ranks: Vec::new(),
        }
    }

    pub(super) fn observe(&mut self, logits: &[f32], first: u32, next: u32) -> Result<()> {
        let first = first as usize;
        let label = next as usize;
        ensure!(
            logits.len() <= MAX_VOCAB
                && logits.len() >= self.required
                && first < logits.len()
                && label < logits.len()
                && self
                    .past
                    .back()
                    .is_none_or(|v| v.logits.len() == logits.len()),
            "invalid target vocabulary or token ID"
        );
        ensure!(
            crate::engine::mtp::argmax(logits)? as usize == first,
            "target logits do not correspond to the chosen token"
        );

        self.total += 1;
        mark(&mut self.known, first);
        // The label is only used for scoring. It is never inserted into
        // known, and cannot affect which logits are kept for a later step.
        if !contains(&self.known, label) {
            let [raw, filtered] = rank(logits, &self.known, label);
            let (mut best_raw, mut best_filtered) = (raw, filtered);
            for view in &self.past {
                let [r, f] = rank(&view.logits, &view.known, label);
                best_raw = best_raw.min(r);
                best_filtered = best_filtered.min(f);
            }
            self.ranks.push([raw, filtered, best_raw, best_filtered]);
        }

        // Current scores are borrowed. Store only seven older views and
        // recycle the oldest allocation: at most 7 MiB of owned logits.
        let mut view = if self.past.len() == WINDOW - 1 {
            self.past.pop_front().unwrap()
        } else {
            View::default()
        };
        view.logits.clear();
        view.logits.extend_from_slice(logits);
        view.known.clear();
        view.known
            .extend_from_slice(&self.known[..logits.len().div_ceil(64)]);
        self.past.push_back(view);
        Ok(())
    }

    pub(super) fn report(&self) -> Value {
        let column = |i: usize| {
            let recovered = |k| self.ranks.iter().filter(|r| r[i] <= k).count();
            let ranks: Vec<_> = self
                .ranks
                .iter()
                .map(|r| (r[i] != UNRANKED).then_some(r[i]))
                .collect();
            json!({"ranks":ranks, "recovered":{
                "64":recovered(64), "256":recovered(256),
                "1024":recovered(1024), "4096":recovered(4096)
            }})
        };
        json!({
            "total":self.total, "missing":self.ranks.len(), "window":WINDOW,
            "current":column(0), "current_filtered":column(1),
            "recent":column(2), "recent_filtered":column(3)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_uses_base_prompt_and_chosen_token_only() -> Result<()> {
        let mut c = Coverage::new(&[1], &[2]);
        let logits = [9., 8., 7., 4., 4.];
        for next in [0, 1, 2, 4, 4] {
            c.observe(&logits, 0, next)?;
        }
        // IDs 3 and 4 tie. Scoring 4 once cannot mark it as seen.
        assert_eq!(c.total, 5);
        assert_eq!(c.ranks, [[5, 2, 5, 2]; 2]);
        assert_eq!(c.report()["current_filtered"]["recovered"]["64"], 2);
        Ok(())
    }

    #[test]
    fn old_views_keep_their_original_exclusions_and_expire() -> Result<()> {
        let mut c = Coverage::new(&[], &[]);
        // At view zero only token 0 is known. Token 1 outranks token 4.
        c.observe(&[10., 9., 0., 0., 8.], 0, 1)?;
        let later = [8., 10., 7., 6., 1.];
        for _ in 1..7 {
            c.observe(&later, 1, 1)?;
        }
        c.observe(&later, 1, 4)?;
        assert_eq!(c.ranks.last(), Some(&[5, 3, 3, 2]));
        c.observe(&later, 1, 4)?;
        assert_eq!(c.ranks.last(), Some(&[5, 3, 5, 3]));
        assert_eq!(c.past.len(), WINDOW - 1);
        Ok(())
    }

    #[test]
    fn target_order_preserves_signed_zero_and_skips_nonfinite_scores() -> Result<()> {
        let mut c = Coverage::new(&[], &[]);
        let logits = [-0., 0., f32::INFINITY, f32::NAN];
        c.observe(&logits, 1, 0)?;
        c.observe(&logits, 1, 2)?;
        assert_eq!(c.report()["current"]["ranks"], json!([2, null]));
        assert_eq!(c.report()["current_filtered"]["ranks"], json!([1, null]));
        Ok(())
    }

    #[test]
    fn inclusive_thresholds_and_invalid_rows() -> Result<()> {
        let mut c = Coverage::new(&[], &[]);
        let logits: Vec<_> = (0..4097).map(|i| -(i as f32)).collect();
        for k in [64, 256, 1024, 4096] {
            c.observe(&logits, 0, k)?;
        }
        let report = c.report();
        assert_eq!(
            report["current"]["recovered"],
            json!({"64":0,"256":1,"1024":2,"4096":3})
        );
        assert_eq!(
            report["recent_filtered"]["recovered"],
            json!({"64":1,"256":2,"1024":3,"4096":4})
        );
        assert!(c.observe(&logits, 1, 0).is_err());
        assert!(c.observe(&logits, 0, 4097).is_err());
        assert!(c.observe(&logits[..128], 0, 2).is_err());
        assert_eq!(report, c.report());
        assert!(Coverage::new(&[42], &[]).observe(&[1.], 0, 0).is_err());
        Ok(())
    }
}
