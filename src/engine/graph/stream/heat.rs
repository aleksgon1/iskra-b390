//! Compare LRU and an aged access count on identical top-8 routes.
//! Only the selected map drives the Vulkan arena. No expert is skipped.
use super::{Cache, Result, ensure};

pub(super) struct Trial {
    use_heat: bool,
    heat: Cache,
    scores: Vec<[u32; 256]>,
    lru_misses: u64,
    heat_misses: u64,
    batches: u64,
    pub read_s: f64,
    pub reclaim_s: f64,
    pub reclaim_calls: u64,
    pub low_mib: u64,
}
impl Trial {
    pub(super) fn from_env(capacity: usize, layers: usize) -> Result<Option<Self>> {
        match std::env::var_os("ISKRA_CACHE190")
            .as_deref()
            .and_then(|v| v.to_str())
        {
            None => Ok(None),
            Some(mode @ ("heat" | "control")) => {
                Ok(Some(Self::new(capacity, layers, mode == "heat")))
            }
            _ => anyhow::bail!("ISKRA_CACHE190: choose heat or control"),
        }
    }
    pub(super) fn new(capacity: usize, layers: usize, use_heat: bool) -> Self {
        Self {
            use_heat,
            heat: Cache::new(capacity),
            scores: vec![[0; 256]; layers],
            low_mib: u64::MAX,
            batches: 0,
            lru_misses: 0,
            heat_misses: 0,
            read_s: 0.,
            reclaim_s: 0.,
            reclaim_calls: 0,
        }
    }
    pub(super) fn reset(&mut self) {
        // Preserve both warm caches and their history across prompts.
        self.lru_misses = 0;
        self.heat_misses = 0;
        self.batches = 0;
        self.low_mib = u64::MAX;
        self.read_s = 0.;
        self.reclaim_s = 0.;
        self.reclaim_calls = 0;
    }
    // Install only verified cold-cache fills, without treating guesses
    // as real routing events for the heat policy or the LRU control.
    #[cfg(any(windows, test))]
    pub(super) fn seed231(&mut self, lru: &mut Cache, first: usize, ids: &[usize]) -> Result<()> {
        ensure!(self.batches == 0 && self.scores.len() == 1);
        for map in [lru, &mut self.heat] {
            let actual = map.map(0, ids)?;
            ensure!(
                actual
                    .iter()
                    .enumerate()
                    .all(|(i, &m)| m == (first + i, true)),
                "nonempty prediction slots"
            );
        }
        Ok(())
    }
    pub(super) fn map(
        &mut self,
        lru: &mut Cache,
        layer: usize,
        ids: &[usize],
    ) -> Result<Vec<(usize, bool)>> {
        ensure!(layer < self.scores.len());
        let control = lru.map(layer, ids)?;
        let scores = &mut self.scores[layer];
        // Decay once per visit to this layer. An expert selected by several
        // rows saves only one transfer, so record it once per visit.
        for s in scores.iter_mut() {
            *s = (*s * 15) / 16;
        }
        let mut seen = [false; 256];
        for &id in ids {
            if !seen[id] {
                scores[id] += 4096;
                seen[id] = true;
            }
        }
        let trial = self.heat.map_ranked(layer, ids, Some(&self.scores))?;
        self.batches += 1;
        self.lru_misses += control.iter().filter(|x| x.1).count() as u64;
        self.heat_misses += trial.iter().filter(|x| x.1).count() as u64;
        Ok(if self.use_heat { trial } else { control })
    }
    pub(super) fn totals<'a>(
        mut items: impl Iterator<Item = &'a Self>,
    ) -> Option<serde_json::Value> {
        let first = items.next()?;
        let mut total = Self::new(1, 1, first.use_heat);
        for t in std::iter::once(first).chain(items) {
            total.read_s += t.read_s;
            total.reclaim_s += t.reclaim_s;
            total.reclaim_calls += t.reclaim_calls;
            total.low_mib = total.low_mib.min(t.low_mib);
            total.lru_misses += t.lru_misses;
            total.heat_misses += t.heat_misses;
            total.batches += t.batches;
        }
        Some(total.report())
    }
    pub(super) fn report(&self) -> serde_json::Value {
        serde_json::json!({"mode":if self.use_heat {"heat"} else {"control"},
            "lru_misses":self.lru_misses, "heat_misses":self.heat_misses, "batches":self.batches,
            "read_s":self.read_s,"reclaim_s":self.reclaim_s,"reclaim_calls":self.reclaim_calls,
            "low_mib":(self.low_mib!=u64::MAX).then_some(self.low_mib)})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_hot_key_survives_cold_scans() {
        let mut c = Cache::new(3);
        let mut e = Trial::new(3, 1, true);
        for _ in 0..5 {
            e.map(&mut c, 0, &[1, 1]).unwrap();
        }
        for id in 2..9 {
            e.map(&mut c, 0, &[id]).unwrap();
        }
        e.reset();
        assert!(!e.map(&mut c, 0, &[1]).unwrap()[0].1);
        assert_eq!((e.heat_misses, e.lru_misses), (0, 1));
        assert_eq!(e.batches, 1);
    }
    #[test]
    fn shadow_and_resident_maps_agree_after_mixed_batches() {
        let mut rng = 37u32;
        let mut c = Cache::new(128);
        let mut d = Cache::new(128);
        let mut e = Trial::new(128, 4, true);
        let mut f = Trial::new(128, 4, false);
        let mut keys = [[None; 128]; 2];
        for b in 0..320 {
            let layer = b % 4;
            let n = [1, 2, 3, 4, 7, 8, 16][(b / 4) % 7];
            let mut ids = Vec::new();
            for _ in 0..8 * n {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                ids.push((rng >> 24) as usize);
            }
            let hot = e.map(&mut c, layer, &ids).unwrap();
            let cold = f.map(&mut d, layer, &ids).unwrap();
            for (cache, bindings) in keys.iter_mut().zip([hot, cold]) {
                for (&id, &(j, upload)) in ids.iter().zip(&bindings) {
                    if upload {
                        cache[j] = Some((layer, id));
                    }
                }
                for (&id, &(j, _)) in ids.iter().zip(&bindings) {
                    assert_eq!(cache[j], Some((layer, id)));
                }
            }
            assert_eq!((e.heat_misses, e.lru_misses), (f.heat_misses, f.lru_misses));
            if b == 124 {
                e.reset();
                f.reset();
            }
        }
        let ids: Vec<_> = (0..128).collect();
        e.map(&mut c, 0, &ids).unwrap();
        assert!(e.map(&mut c, 0, &ids).unwrap().iter().all(|x| !x.1));
        assert!(e.map(&mut c, 4, &[1]).is_err());
        assert!(e.map(&mut c, 0, &[256]).is_err());
    }
}
