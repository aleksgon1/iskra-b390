//! Optional draft-only shortlist. The target always projects the entire
//! vocabulary. No prompt, logits or token IDs survive a new answer here.
use super::*;
const FLOOR: f32 = -128.0;
const PERIOD: usize = 4;

pub(super) struct LocalVocab {
    pub slot: Slot,
    pub count: usize,
    scores: Vec<f32>,
    work: Vec<f32>,
    age: usize,
    pub updates: usize,
    pub seconds: f64,
}

impl LocalVocab {
    pub fn new(slot: Slot, count: usize, vocab: usize) -> Self {
        debug_assert!(count <= vocab && count.is_multiple_of(8));
        Self {
            slot,
            count,
            scores: vec![FLOOR; vocab],
            work: vec![0.; vocab],
            age: 0,
            updates: 0,
            seconds: 0.,
        }
    }
    pub fn clear(&mut self) {
        self.scores.fill(FLOOR);
        self.work.fill(0.);
        self.age = 0;
        self.updates = 0;
        self.seconds = 0.;
    }
    pub fn refresh(
        &mut self,
        output: &mut [f32],
        history: &[u32],
        logits: &[f32],
        choice: u32,
    ) -> Result<()> {
        ensure!(
            output.len() == self.count
                && logits.len() == self.scores.len()
                && (choice as usize) < logits.len()
        );
        let t = Instant::now();
        let peak = logits[choice as usize];
        ensure!(peak.is_finite(), "non-finite target logit");
        // Keep likely alternatives from several decisions, including words
        // that have fallen out of the latest top-k. Subtract the row peak so
        // that additive shifts of the logits have no effect on their rank.
        for (score, &x) in self.scores.iter_mut().zip(logits) {
            let r = x - peak;
            let candidate = if r.is_finite() {
                r.clamp(FLOOR, 0.)
            } else {
                FLOOR
            };
            *score = candidate.max(*score - 0.35);
        }
        if self.age.is_multiple_of(PERIOD) {
            // Reserve space for formatting, special tokens and exact prompt
            // copies. No untrusted ID is ever passed to a GPU load.
            for s in self.scores.iter_mut().take(256) {
                *s = 2.;
            }
            for &id in history.iter().rev().take(self.count / 2) {
                if let Some(s) = self.scores.get_mut(id as usize) {
                    *s = 2.;
                }
            }
            self.scores[choice as usize] = 2.;
            for &id in &[248044usize, 248045, 248046, 248068, 248069] {
                if let Some(s) = self.scores.get_mut(id) {
                    *s = 2.;
                }
            }
            self.work.copy_from_slice(&self.scores);
            let cut = self.scores.len() - self.count;
            let (_, threshold, upper) = self.work.select_nth_unstable_by(cut, f32::total_cmp);
            let threshold = *threshold;
            let mut ties = 1 + upper
                .iter()
                .filter(|x| x.total_cmp(&threshold).is_eq())
                .count();
            let mut n = 0;
            for (id, &score) in self.scores.iter().enumerate() {
                match score.total_cmp(&threshold) {
                    std::cmp::Ordering::Less => continue,
                    std::cmp::Ordering::Equal => {
                        if ties == 0 {
                            continue;
                        }
                        ties -= 1;
                    }
                    _ => {}
                }
                output[n] = f32::from_bits(id as u32);
                n += 1;
            }
            ensure!(n == self.count);
            self.updates += 1;
        }
        self.age += 1;
        self.seconds += t.elapsed().as_secs_f64();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keeps_prompt_and_winners_with_stable_sorted_ties() -> Result<()> {
        let mut pool = LocalVocab::new(Slot(0), 512, 4096);
        let mut out = vec![0.; 512];
        let mut data = vec![1.; 4096];
        data[4000] = f32::NAN;
        data[3999] = f32::INFINITY;
        data[3998] = 20.;
        data[3997] = 19.;
        pool.refresh(&mut out, &[3996], &data, 3998)?;
        let ids: Vec<_> = out.iter().map(|x| x.to_bits()).collect();
        assert!(ids.windows(2).all(|s| s[0] < s[1]));
        assert_eq!(&ids[509..], &[3996, 3997, 3998]);
        assert!(pool.refresh(&mut out, &[], &data, 4096).is_err());
        pool.clear();
        assert_eq!(pool.updates, 0);
        pool.refresh(&mut out, &[], &[0.; 4096], 0)?;
        assert!(out.iter().enumerate().all(|(i, x)| x.to_bits() == i as u32));
        Ok(())
    }
}
