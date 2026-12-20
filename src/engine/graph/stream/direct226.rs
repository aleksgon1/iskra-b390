//! Read exact routed slices from their original GGUF handles. A failed batch
//! always goes through full mmap replacement before the next GPU command.
use super::*;
use crate::gpu::file_read::ExpertReader;
use std::fs::File;

struct Part {
    file: Arc<ExpertReader>,
    start: u64,
    unit: usize,
}
pub(super) struct Reads {
    layers: Vec<[Part; 3]>,
    hits: u64,
    fallback: u64,
}
impl Reads {
    pub(super) fn new(g: &GgufFile, layers: &[Layer]) -> Result<Option<Self>> {
        if !crate::device::long224() || !std::env::var_os("ISKRA_IO226").is_some_and(|x| x == "1") {
            return Ok(None);
        }
        let mut shards: HashMap<*const File, Arc<ExpertReader>> = HashMap::new();
        let workers = rayon::current_num_threads().clamp(1, 16);
        let mut tables = Vec::with_capacity(layers.len());
        for l in layers {
            let mut table = Vec::with_capacity(3);
            for t in &l.tensors {
                let Some((shard, start)) = g.tensor_source(t) else {
                    return Ok(None);
                };
                let key = std::ptr::from_ref(shard);
                if let std::collections::hash_map::Entry::Vacant(v) = shards.entry(key) {
                    let Ok(pool) = ExpertReader::new(shard, workers) else {
                        return Ok(None);
                    };
                    v.insert(Arc::new(pool));
                }
                let unit = usize::try_from(t.n_bytes / 256)?;
                ensure!(unit > 0 && unit as u64 * 256 == t.n_bytes);
                table.push(Part {
                    file: shards[&key].clone(),
                    start,
                    unit,
                });
            }
            tables.push(table.try_into().ok().context("expected three matrices")?);
        }
        Ok(Some(Self {
            layers: tables,
            hits: 0,
            fallback: 0,
        }))
    }
    pub(super) fn reset(&mut self) {
        self.hits = 0;
        self.fallback = 0;
    }
    pub(super) fn stats(&self) -> serde_json::Value {
        serde_json::json!({"loaded":self.hits,"fallback":self.fallback})
    }
    pub(super) fn upload(
        &mut self,
        layer: usize,
        out: [&mut [u8]; 3],
        sources: &[Option<usize>],
        misses: usize,
    ) -> Result<bool> {
        let mut jobs = Vec::with_capacity(3 * misses);
        for (part, dst) in self.layers[layer].iter().zip(out) {
            ensure!(dst.len() == part.unit * sources.len());
            for (chunk, id) in dst.chunks_exact_mut(part.unit).zip(sources) {
                if let Some(id) = id {
                    ensure!(*id < 256);
                    let offset = part
                        .start
                        .checked_add((id * part.unit) as u64)
                        .context("expert offset overflow")?;
                    jobs.push((&part.file, offset, chunk));
                }
            }
        }
        ensure!(jobs.len() == 3 * misses);
        let ok = jobs
            .into_par_iter()
            .try_for_each(|(f, pos, dst)| f.read(pos, dst))
            .is_ok();
        if ok {
            self.hits += misses as u64;
        } else {
            self.fallback += misses as u64;
        }
        Ok(ok)
    }
}
