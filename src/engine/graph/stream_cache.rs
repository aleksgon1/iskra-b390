//! One physical slot holds gate, up and down for a single (layer, expert).
//! Every slot returned by a map call stays valid until the next call.
use anyhow::{Result, ensure};

const EXPERTS: usize = 256;
const MAX_ROUTES: usize = 16 * 8;

pub(super) struct Cache {
    slots: Vec<Option<(usize, usize)>>,
    // Empty slots first, then occupied slots from oldest to newest.
    lru: Vec<usize>,
}

impl Cache {
    pub(super) fn new(capacity: usize) -> Self {
        assert!((1..=EXPERTS).contains(&capacity));
        Self {
            slots: vec![None; capacity],
            lru: (0..capacity).collect(),
        }
    }

    /// Validate the whole batch before changing the cache. Repeated routes
    /// reuse the first mapping, with an upload requested only on its miss.
    pub(super) fn map(&mut self, layer: usize, ids: &[usize]) -> Result<Vec<(usize, bool)>> {
        self.map_ranked(layer, ids, None)
    }
    pub(super) fn map_ranked(
        &mut self,
        layer: usize,
        ids: &[usize],
        scores: Option<&[[u32; 256]]>,
    ) -> Result<Vec<(usize, bool)>> {
        ensure!(ids.len() <= MAX_ROUTES, "too many expert routes");
        let mut last = [usize::MAX; EXPERTS];
        let mut unique = 0;
        for (i, &id) in ids.iter().enumerate() {
            ensure!(id < EXPERTS, "invalid expert ID {id}");
            unique += usize::from(last[id] == usize::MAX);
            last[id] = i;
        }
        ensure!(
            unique <= self.slots.len(),
            "expert batch exceeds slot capacity"
        );

        // A miss early in the batch must never evict a hit in a later row.
        let mut pinned = [false; EXPERTS];
        let mut local = [usize::MAX; EXPERTS];
        for (slot, &key) in self.slots.iter().enumerate() {
            if let Some((owner, id)) = key
                && owner == layer
                && last[id] != usize::MAX
            {
                pinned[slot] = true;
                local[id] = slot;
            }
        }
        let mut output = Vec::with_capacity(ids.len());
        // Preserve LRU order independently of the temporary eviction ranking.
        let mut order = [0usize; EXPERTS];
        let victims = if let Some(scores) = scores {
            let slots = &self.slots;
            let v = &mut order[..slots.len()];
            v.copy_from_slice(&self.lru);
            v.sort_by_key(|&j| slots[j].map(|(l, id)| scores[l][id]));
            &*v
        } else {
            &self.lru[..]
        };
        let mut next = 0;
        for &id in ids {
            let upload = local[id] == usize::MAX;
            if upload {
                // There is a free or unpinned slot for every distinct miss.
                while pinned[victims[next]] {
                    next += 1;
                }
                let slot = victims[next];
                next += 1;
                self.slots[slot] = Some((layer, id));
                pinned[slot] = true;
                local[id] = slot;
            }
            output.push((local[id], upload));
        }
        // Reorder once by last use, so e.g. [a, b, a] leaves a newest.
        self.lru.retain(|&slot| !pinned[slot]);
        for (i, &id) in ids.iter().enumerate() {
            if last[id] == i {
                self.lru.push(local[id]);
            }
        }
        debug_assert_eq!(self.lru.len(), self.slots.len());
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_share_slots_but_not_keys() {
        let mut c = Cache::new(3);
        assert_eq!(c.map(0, &[7, 8]).unwrap(), [(0, true), (1, true)]);
        assert_eq!(c.map(1, &[7, 7]).unwrap(), [(2, true), (2, false)]);
        // Layer zero's oldest slot gets a late hit. Evict its other expert.
        assert_eq!(c.map(0, &[9, 7]).unwrap(), [(1, true), (0, false)]);
        assert_eq!(c.map(1, &[8, 7]).unwrap(), [(1, true), (2, false)]);
        assert_eq!(c.map(0, &[7]).unwrap(), [(0, false)]);
    }

    #[test]
    fn duplicates_preserve_rank_order_and_refresh_recency() {
        let mut c = Cache::new(2);
        assert_eq!(
            c.map(39, &[255, 12, 255]).unwrap(),
            [(0, true), (1, true), (0, false)]
        );
        assert_eq!(c.map(39, &[1]).unwrap(), [(1, true)]);
        assert_eq!(c.map(39, &[255, 1]).unwrap(), [(0, false), (1, false)]);
        let mut one = Cache::new(1);
        let same = one.map(3, &[0; MAX_ROUTES]).unwrap();
        assert_eq!(same[0], (0, true));
        assert_eq!(same[1..], [(0, false); MAX_ROUTES - 1]);
        assert_eq!(one.map(4, &[0]).unwrap(), [(0, true)]);
    }

    #[test]
    fn invalid_batches_leave_keys_and_recency_unchanged() {
        let mut c = Cache::new(2);
        c.map(0, &[1, 2]).unwrap();
        assert!(c.map(0, &[1, 256]).is_err());
        assert!(c.map(0, &[usize::MAX]).is_err());
        assert!(c.map(0, &[1, 2, 3]).is_err());
        assert!(c.map(0, &[1; MAX_ROUTES + 1]).is_err());
        assert!(c.map(0, &[]).unwrap().is_empty());
        assert_eq!(c.map(0, &[3]).unwrap(), [(0, true)]);
        assert_eq!(c.map(0, &[2]).unwrap(), [(1, false)]);
    }

    #[test]
    fn full_width_keeps_all_late_hits() {
        let mut c = Cache::new(256);
        let a: Vec<_> = (0..128).collect();
        let b: Vec<_> = (128..256).collect();
        c.map(0, &a).unwrap();
        c.map(1, &b).unwrap();
        let ids: Vec<_> = (128..192).chain(0..64).collect();
        let mapped = c.map(0, &ids).unwrap();
        for i in 0..64 {
            assert_eq!(mapped[i], (64 + i, true));
            assert_eq!(mapped[64 + i], (i, false));
        }
        assert!(c.map(1, &b).unwrap().iter().all(|&(_, upload)| !upload));
    }
}
