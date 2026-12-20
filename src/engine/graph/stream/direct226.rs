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
    split229: bool,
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
            split229: workers >= 8
                && std::env::var_os("ISKRA_SPLIT229").is_some_and(|s| s == "1")
                && !std::env::var_os("ISKRA_UNBUFFERED226").is_some_and(|s| s == "1"),
            hits: 0,
            fallback: 0,
        }))
    }
    pub(super) fn reset(&mut self) {
        self.hits = 0;
        self.fallback = 0;
    }
    pub(super) fn stats(&self) -> serde_json::Value {
        serde_json::json!({"loaded":self.hits,"fallback":self.fallback,"split229":self.split229})
    }
    pub(super) fn upload(
        &mut self,
        layer: usize,
        out: [&mut [u8]; 3],
        sources: &[Option<usize>],
        misses: usize,
    ) -> Result<bool> {
        // One routed expert has only three tensors. Partition small fills
        // across independent buffered cursors. Each slice has one writer.
        let parts = if self.split229 {
            match misses {
                1 => 4,
                2 => 2,
                _ => 1,
            }
        } else {
            1
        };
        let mut jobs = Vec::with_capacity(3 * misses * parts);
        for (part, dst) in self.layers[layer].iter().zip(out) {
            ensure!(dst.len() == part.unit * sources.len());
            for (chunk, id) in dst.chunks_exact_mut(part.unit).zip(sources) {
                if let Some(id) = id {
                    ensure!(*id < 256);
                    let offset = part
                        .start
                        .checked_add((id * part.unit) as u64)
                        .context("expert offset overflow")?;
                    let width = part.unit / parts;
                    ensure!(width > 0 && width * parts == part.unit);
                    for (j, out) in chunk.chunks_exact_mut(width).enumerate() {
                        jobs.push((
                            &part.file,
                            offset
                                .checked_add((j * width) as u64)
                                .context("expert part offset")?,
                            out,
                        ));
                    }
                }
            }
        }
        ensure!(jobs.len() == 3 * misses * parts);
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
