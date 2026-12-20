//! Optional QSA index scoring on Arc. The authoritative index and paged
//! Q8 K/V stay on the CPU, including rollback and snapshot handling.
use super::*;
use rayon::prelude::*;

const LAYERS: usize = 10;
const START: usize = 196608;
const END: usize = 262144;
const BLOCKS: usize = END / POOL;
const COLS: usize = 4 * INDEX;
const WIDTHS: [usize; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 16];
const Q: Slot = Slot(LAYERS);
const SCORES: Slot = Slot(LAYERS + 1);
const MIB: usize = 1 << 20;
const ARENA_MIB: u64 = ((LAYERS * BLOCKS * INDEX + 16 * (COLS + BLOCKS)) * 4).div_ceil(MIB) as u64;

struct Cache {
    seq: Sequence,
    // Number of *confirmed* complete pools staged in each layer's buffer.
    // The rows of the current speculative call are never counted here.
    valid: [usize; LAYERS],
}

impl Cache {
    fn new(gpu: &Gpu) -> Result<Self> {
        let mut buffers: Vec<_> = (0..LAYERS)
            .map(|_| Resource::State(BLOCKS * INDEX))
            .collect();
        buffers.push(Resource::State(16 * COLS));
        buffers.push(Resource::State(16 * BLOCKS));
        let mut ops = Vec::new();
        for layer in 0..LAYERS {
            for rows in WIDTHS {
                ops.push(Op {
                    kernel: "qsa_score231",
                    groups: [(BLOCKS / 16) as u32, rows as u32, 1],
                    inputs: vec![Slot(layer), Q, SCORES],
                    push: vec![BLOCKS as u32, (INDEX as f32).sqrt().recip().to_bits()],
                });
            }
        }
        let starts: Vec<_> = (0..ops.len()).collect();
        let seq = Sequence::record(gpu, buffers, &ops, &starts)?;
        Ok(Self {
            seq,
            valid: [0; LAYERS],
        })
    }
}

#[derive(Default)]
struct Stats {
    calls: u64,
    rows: u64,
    copied: u64,
    init_s: f64,
    upload_s: f64,
    dispatch_s: f64,
}

pub(in crate::engine::graph) struct Index {
    requested: bool,
    cache: Option<Cache>,
    disabled: Option<&'static str>,
    stats: Stats,
}

// Re-copy all possibly uncommitted pools. A rejected draft can rewind to a
// different complete-pool boundary. Advancing only to the *start* also
// covers an accepted prefix whose last pool completed on this pass.
fn dirty_range(valid: usize, pos: usize, n: usize) -> std::ops::Range<usize> {
    valid.min(pos / POOL) * INDEX..(pos + n) / POOL * INDEX
}

impl Index {
    pub(in crate::engine::graph) fn new() -> Self {
        Self {
            requested: std::env::var_os("ISKRA_GPU231").is_some_and(|s| s == "1"),
            cache: None,
            disabled: None,
            stats: Stats::default(),
        }
    }

    pub(in crate::engine::graph) fn invalidate(&mut self) {
        if let Some(cache) = &mut self.cache {
            cache.valid.fill(0);
        }
    }

    pub(in crate::engine::graph) fn reset(&mut self) {
        self.invalidate();
        self.disabled = None;
        self.stats = Stats::default();
    }

    pub(in crate::engine::graph) fn admit(
        &mut self,
        gpu: &Gpu,
        pos: usize,
        n: usize,
        iq: usize,
        top: usize,
    ) -> bool {
        if !self.requested
            || self.disabled.is_some()
            || pos < START
            || pos > END
            || n > END - pos
            || !WIDTHS.contains(&n)
            || iq != COLS
            || top != 2048
        {
            return false;
        }
        if self.cache.is_none() {
            // Same 1536 MiB process reserve as the sparse path, plus its
            // 4096-row growth margin and headroom for driver allocations.
            if crate::device::available_mib().is_none_or(|v| v < 1585 + ARENA_MIB + 128) {
                self.disabled = Some("memory");
                return false;
            }
            let t = Instant::now();
            match Cache::new(gpu) {
                Ok(cache) => self.cache = Some(cache),
                Err(e) => {
                    eprintln!("QSA · GPU231 unavailable: {e:#}");
                    self.disabled = Some("setup");
                }
            }
            self.stats.init_s += t.elapsed().as_secs_f64();
        }
        self.cache.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::graph) fn apply(
        &mut self,
        gpu: &Gpu,
        layer: usize,
        rows: &mut Vec<IndexedRow>,
        pools: &[f32],
        pos: usize,
        keys: &Kv,
        values: &Kv,
        dst: &mut [f32],
    ) -> Result<()> {
        let n = rows.len();
        ensure!(
            layer < LAYERS
                && WIDTHS.contains(&n)
                && pos >= START
                && pos + n <= END
                && pools.len() == (pos + n) / POOL * INDEX
                && dst.len() == n * QUERY
                && rows.iter().all(|r| r.index_q.len() == COLS),
            "invalid GPU QSA shape"
        );
        let cache = self.cache.as_mut().context("QSA index not initialized")?;
        let t = Instant::now();
        let range = dirty_range(cache.valid[layer], pos, n);
        cache.seq.state(Slot(layer))[range.clone()].copy_from_slice(&pools[range.clone()]);
        self.stats.copied += (range.len() * 4) as u64;
        cache.valid[layer] = pos / POOL;
        for (r, out) in rows.iter().zip(cache.seq.state(Q).chunks_exact_mut(COLS)) {
            out.copy_from_slice(&r.index_q);
        }
        self.stats.upload_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        cache
            .seq
            .run_at(gpu, layer * WIDTHS.len() + verify::program_index(n))?;
        self.stats.dispatch_s += t.elapsed().as_secs_f64();
        self.stats.calls += 1;
        self.stats.rows += n as u64;
        // Exclude every future or stale slot even though the fixed-shape
        // GPU program fills the whole score buffer.
        let scores = &cache.seq.state(SCORES)[..n * BLOCKS];
        rows.par_drain(..)
            .zip_eq(dst.par_chunks_exact_mut(QUERY))
            .zip_eq(scores.par_chunks_exact(BLOCKS))
            .enumerate()
            .try_for_each(|(j, ((row, out), score))| -> Result<()> {
                let selected = context::scores231(score, pos + j + 1);
                let prepared = PreparedRow::new(pos + j, row.query, row.gate, selected)?;
                prepared.apply(keys, values, out);
                Ok(())
            })
    }

    pub(in crate::engine::graph) fn metrics(&self) -> serde_json::Value {
        let s = &self.stats;
        serde_json::json!({"requested":self.requested,"allocated":self.cache.is_some(),
            "disabled":self.disabled,"calls":s.calls,"rows":s.rows,"copied_bytes":s.copied,
            "init_s":s.init_s,"upload_s":s.upload_s,"dispatch_s":s.dispatch_s})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepted_and_rejected_tail_refresh() {
        assert_eq!(ARENA_MIB, 325);
        for pos in START..START + POOL {
            for n in WIDTHS {
                let mut shadow = vec![0; 16];
                let base = START / POOL;
                let end = (pos + n) / POOL;
                let mut valid = base;
                for keep in 1..=n {
                    let committed = (pos + keep) / POOL;
                    shadow[..end - base].fill(1u8);
                    let next = pos + keep;
                    let range = dirty_range(valid, next, 16);
                    assert!(range.start / INDEX <= committed);
                    assert_eq!(range.end / INDEX, (next + 16) / POOL);
                    for id in range.start / INDEX..range.end / INDEX {
                        shadow[id - base] = if id < committed { 1 } else { 2 };
                    }
                    assert!(shadow[..committed - base].iter().all(|&x| x == 1));
                    assert!(
                        shadow[committed - base..range.end / INDEX - base]
                            .iter()
                            .all(|&x| x == 2)
                    );
                    valid = next / POOL;
                }
            }
        }
    }

    #[test]
    fn score_prefix_never_leaks_future_rows() {
        let mut score = vec![0.; BLOCKS];
        for n in 1..=16 {
            let len = START + n;
            score.fill(0.);
            score[len / POOL..].fill(1e8);
            assert_eq!(
                context::scores231(&score, len),
                (0..2048).chain(len / POOL * POOL..len).collect::<Vec<_>>()
            );
        }
    }
}
