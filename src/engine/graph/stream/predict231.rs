//! Predict cold expert misses only while the Vulkan pipelines compile.
//! Fills use the ordinary GGUF reader and final 128-slot banks. Top-8
//! still determines every actual expert, including repeated routes.
use super::*;
use early231::EARLY;

const UNKNOWN: u16 = 256;
const WINDOW: usize = 16;

pub(super) struct Prediction {
    limit: usize,
    pending: Vec<[u16; 64]>,
    loaded: u64,
    useful: u64,
    evicted: u64,
    seconds: f64,
    stop: &'static str,
}

impl Prediction {
    #[cfg(windows)]
    pub(super) fn requested(eligible: bool, n: usize) -> Result<Option<Self>> {
        if !eligible
            || !std::env::var_os("ISKRA_PREDICT231").is_some_and(|v| v == "1")
            || std::env::var_os("ISKRA_UNBUFFERED226").is_some_and(|v| v == "1")
        {
            return Ok(None);
        }
        let limit = std::env::var("ISKRA_PRIME231")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()?
            .unwrap_or(48);
        Ok(Some(Self::new(n, limit)?))
    }

    fn new(n: usize, limit: usize) -> Result<Self> {
        ensure!((1..=64).contains(&limit), "ISKRA_PRIME231 must be 1..=64");
        Ok(Self {
            limit,
            pending: vec![[UNKNOWN; 64]; n],
            loaded: 0,
            useful: 0,
            evicted: 0,
            seconds: 0.,
            stop: "limit",
        })
    }

    // Session totals deliberately survive turn boundaries. A prefetched
    // expert is credited at most once, only on its first real top-8 hit.
    pub(super) fn observe(
        &mut self,
        ordinal: usize,
        ids: &[usize],
        mapped: &[(usize, bool)],
    ) -> Result<()> {
        if self.loaded == self.useful + self.evicted {
            return Ok(());
        }
        let pending = &mut self.pending[ordinal];
        for (&id, &(slot, load)) in ids.iter().zip(mapped) {
            if slot >= self.limit || pending[slot] == UNKNOWN {
                continue;
            }
            if load {
                self.evicted += 1;
            } else {
                ensure!(id == pending[slot] as usize, "incorrect predicted expert");
                self.useful += 1;
            }
            pending[slot] = UNKNOWN;
        }
        Ok(())
    }
    pub(super) fn metrics(&self) -> serde_json::Value {
        serde_json::json!({
            "per_layer_limit":self.limit,"loaded":self.loaded,"useful":self.useful,"evicted":self.evicted,
            "pending":self.loaded-self.useful-self.evicted,"bytes":self.loaded*(13<<17),
            "elapsed_s":self.seconds,"stop":self.stop,"scope":"session"
        })
    }
    fn install(
        &mut self,
        ordinal: usize,
        bank: &mut Bank,
        first: usize,
        ids: &[usize],
    ) -> Result<()> {
        let trial = bank
            .trial
            .as_mut()
            .context("prediction needs independent banks")?;
        trial.seed231(&mut bank.cache, first, ids)?;
        for (i, &id) in ids.iter().enumerate() {
            self.pending[ordinal][first + i] = id as u16;
        }
        self.loaded += ids.len() as u64;
        Ok(())
    }
}

#[cfg(windows)]
impl crate::gpu::sequence::Preload for Stream {
    fn fill(
        &mut self,
        targets: &mut crate::gpu::sequence::InitialBanks<'_>,
        compiled: &std::sync::atomic::AtomicBool,
    ) -> Result<()> {
        use std::sync::atomic::Ordering;
        let p = self.predict.as_mut().context("prediction disabled")?;
        let io = self.reader.as_mut().context("missing expert reader")?;
        ensure!(self.capacity == 128 && self.banks.len() == self.layers.len() && p.loaded == 0);
        let start = Instant::now();
        // Spread early stops across layers. Never queue a second batch
        // while waiting for the first. The last batch is at most 26 MiB.
        'fill: for first in (0..p.limit).step_by(WINDOW) {
            let end = (first + WINDOW).min(p.limit);
            for (ordinal, (l, b)) in self.layers.iter().zip(&mut self.banks).enumerate() {
                if compiled.load(Ordering::Acquire) {
                    p.stop = "compiled";
                    break 'fill;
                }
                if crate::device::available_mib().is_none_or(|m| m < 2240) {
                    p.stop = "memory";
                    break 'fill;
                }
                let ids: Vec<_> = EARLY[l.index][first..end]
                    .iter()
                    .map(|&x| usize::from(x))
                    .collect();
                let mut sources = [None; 128];
                for (j, &id) in ids.iter().enumerate() {
                    sources[first + j] = Some(id);
                }
                if !io.upload(ordinal, targets.targets(b.weights)?, &sources, ids.len())? {
                    // The cache still marks the whole failed batch as empty.
                    // A real miss will overwrite all three tensors before use.
                    p.stop = "io";
                    break 'fill;
                }
                p.install(ordinal, b, first, &ids)?;
            }
        }
        io.reset();
        p.seconds = start.elapsed().as_secs_f64();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn bank() -> Bank {
        Bank {
            weights: [Slot::NONE; 3],
            cache: Cache::new(128),
            trial: Some(heat::Trial::new(128, 1, true)),
        }
    }
    #[test]
    fn cold_prediction_only_credits_true_first_use() -> Result<()> {
        let mut p = Prediction::new(2, 64)?;
        let mut b = bank();
        for j in (0..64).step_by(WINDOW) {
            p.install(0, &mut b, j, &(j..j + WINDOW).collect::<Vec<_>>())?;
        }
        let ids = [0, 1, 0, 255];
        let map = b.map(7, &ids)?;
        assert_eq!(map, vec![(0, false), (1, false), (0, false), (64, true)]);
        p.observe(0, &ids, &map)?;
        p.observe(0, &ids, &b.map(7, &ids)?)?;
        assert_eq!(p.useful, 2);
        let ids: Vec<_> = (128..256).collect();
        p.observe(0, &ids, &b.map(7, &ids)?)?;
        assert_eq!(p.evicted, 62);
        assert_eq!(p.metrics()["pending"], 0);
        Ok(())
    }
    #[test]
    fn cold_prediction_uses_a_bounded_set_of_distinct_experts() {
        assert!(Prediction::new(1, 0).is_err());
        assert!(Prediction::new(1, 65).is_err());
        for ranks in EARLY {
            for (j, id) in ranks.iter().enumerate() {
                assert!(!ranks[..j].contains(id));
            }
        }
    }
}
