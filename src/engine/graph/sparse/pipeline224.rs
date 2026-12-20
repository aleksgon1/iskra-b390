//! Nonterminal sparse prefill. Alternate two 16-row groups at QSA boundaries.
//! Each physical layer sees A before B. A CPU job only sees owned projections,
//! while the other group uses the same Vulkan command buffers and expert pool.
use super::*;
const N: usize = 16;
const CUTS: usize = 10;
const RES: usize = N * 8192;
const STRIDE: usize = 64;

#[derive(Default)]
struct Counters {
    pairs: u64,
    wall: f64,
    shared: f64,
    host: f64,
    device: f64,
    select: f64,
    apply: f64,
}
pub(super) struct Pipeline {
    inject: Slot,
    res: Vec<f32>,
    injection: Vec<f32>,
    qi: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    raw: Vec<f32>,
    out: Vec<f32>,
    stats: Counters,
}

impl Pipeline {
    pub(super) fn new(inject: Slot, iq: usize) -> Self {
        Self {
            inject,
            res: vec![0.; RES],
            injection: vec![0.; N * STRIDE],
            qi: vec![0.; N * iq],
            query: vec![0.; 8192 * N],
            key: vec![0.; 512 * N],
            value: vec![0.; 512 * N],
            raw: vec![0.; 128 * N],
            out: vec![0.; 4096 * N],
            stats: Counters::default(),
        }
    }
    pub(super) fn clear_stats(&mut self) {
        self.stats = Counters::default();
    }
    pub(super) fn metrics(&self) -> serde_json::Value {
        let s = &self.stats;
        serde_json::json!({"pairs":s.pairs,"rows":s.pairs*32,"paired_s":s.wall,"concurrent_s":s.shared,
        "host_work_s":s.host,"other_segment_s":s.device,"select_s":s.select,"attention_s":s.apply})
    }
    fn project(&mut self, seq: &mut Sequence, slots: [Slot; 5]) {
        for (buf, slot) in [
            &mut self.qi,
            &mut self.query,
            &mut self.key,
            &mut self.value,
            &mut self.raw,
        ]
        .into_iter()
        .zip(slots)
        {
            let len = buf.len();
            buf.copy_from_slice(&seq.state(slot)[..len]);
        }
    }
    // A residual and the HC injection are live across a cut. The other scratch
    // values have been consumed. PLE and convolution history are shared in order.
    fn exchange(&mut self, seq: &mut Sequence, res: Slot, out: Slot) {
        self.res.swap_with_slice(&mut seq.state(res)[..RES]);
        self.injection
            .swap_with_slice(&mut seq.state(self.inject)[..N * STRIDE]);
        seq.state(out)[..N * 4096].copy_from_slice(&self.out);
    }
    fn attention(
        &mut self,
        m: &mut Qwen4Exec,
        layer: usize,
        pos: usize,
        mode: BatchMode,
    ) -> Result<usize> {
        let iq = m.idx_heads * 128;
        let mut indexed = Vec::with_capacity(N);
        let mut pending = Vec::with_capacity(N);
        for j in 0..N {
            indexed.push(m.prepare_sparse_attention_row(
                layer,
                pos + j,
                &[],
                &self.query[j * 8192..(j + 1) * 8192],
                &self.key[j * 512..(j + 1) * 512],
                &self.value[j * 512..(j + 1) * 512],
                &self.raw[j * 128..(j + 1) * 128],
                Some(&self.qi[j * iq..(j + 1) * iq]),
            )?);
        }
        let t = Instant::now();
        let ranked = sparse_attention::select_pending(
            mode,
            &mut indexed,
            &mut pending,
            &m.st.idx_p[layer],
            pos,
            m.idx_top_k,
        )?;
        self.stats.select += t.elapsed().as_secs_f64();
        let t = Instant::now();
        sparse_attention::apply_parallel(
            &pending,
            &m.st.kv_k[layer],
            &m.st.kv_v[layer],
            &mut self.out,
        );
        self.stats.apply += t.elapsed().as_secs_f64();
        Ok(ranked)
    }
}
fn schedule(cut: usize) -> (usize, usize, usize) {
    // CPU layer ordinal, token offset of its query group, next GPU segment.
    (cut / 2, (cut % 2) * N, (cut + 1) / 2)
}

impl Decoder {
    fn complete_group224(&mut self, m: &mut Qwen4Exec, start: usize) {
        if let Some(tail) = &mut m.draft_prefix {
            for row in 0..N {
                tail.push(start + row, self.verified_residual(row));
            }
        }
        self.remember(start, N);
        self.committed = N - 1;
        self.histogram[N - 1] += 1;
        self.prompt_histogram[N - 1] += 1;
        self.skipped_heads += 1;
        self.skipped_prompt_rows += N as u64;
    }
    fn run_pair224(&mut self, gpu: &Gpu, m: &mut Qwen4Exec, ids: &[u32]) -> Result<()> {
        let begin = Instant::now();
        let pos = m.history().len();
        ensure!(
            ids.len() == 2 * N
                && self.committed == N - 1
                && self.first == 0
                && self.max_n == N
                && self.sparse_active
                && self.enabled
        );
        ensure!(
            pos >= LIMIT
                && pos + ids.len() <= m.max_ctx
                && ids.iter().all(|&t| (t as usize) < m.tok_embd.rows())
        );
        let s = self.sparse.as_ref().context("sparse pair")?;
        ensure!(s.layers.len() == CUTS && s.parallel_qsa && s.batch_qsa != BatchMode::Off);
        let slots = [s.q_index, s.query, s.key, s.value, s.index];
        let out = s.out;
        let mode = s.batch_qsa;
        let first = s.first_program + verify::program_index(N) * (CUTS + 1);
        let last = s.prefix16.context("nonterminal projection")?;
        let res = self.states[&StateKey::Res];
        let before = self.seq.seconds;
        self.stage_rows224(m, &ids[..N], false);
        stream::run(&mut self.streaming, &mut self.seq, gpu, first, N)?;
        // Hold A's live state while B overwrites the input slots. Both groups
        // enter each recurrent layer at Tx=15; the first group after import
        // always takes the existing serial path.
        {
            let p = self.sparse.as_mut().unwrap().pipeline.as_mut().unwrap();
            p.res.copy_from_slice(&self.seq.state(res)[..RES]);
            p.injection
                .copy_from_slice(&self.seq.state(p.inject)[..N * STRIDE]);
        }
        self.stage_rows224(m, &ids[N..], false);
        let s = self.sparse.as_mut().unwrap();
        let p = s.pipeline.as_mut().unwrap();
        for cut in 0..2 * CUTS {
            let (index, offset, segment) = schedule(cut);
            let layer = s.layers[index];
            p.project(&mut self.seq, slots);
            if cut != 0 {
                p.exchange(&mut self.seq, res, out);
            }
            let program = if segment == CUTS {
                last
            } else {
                first + segment
            };
            let parallel = Instant::now();
            let (gpu_job, cpu_job) = rayon::join(
                || {
                    let t = Instant::now();
                    let run = stream::run(&mut self.streaming, &mut self.seq, gpu, program, N);
                    (run, t.elapsed().as_secs_f64())
                },
                || {
                    let t = Instant::now();
                    let work = p.attention(m, layer, pos + offset, mode);
                    (work, t.elapsed().as_secs_f64())
                },
            );
            let elapsed = parallel.elapsed().as_secs_f64();
            gpu_job.0?;
            let ranked = cpu_job.0?;
            s.batch_stats.record(false, ranked);
            s.prompt_attention_s += cpu_job.1;
            p.stats.host += cpu_job.1;
            p.stats.device += gpu_job.1;
            p.stats.shared += (gpu_job.1 + cpu_job.1 - elapsed).max(0.);
        }
        // A has completed. The last CPU result belongs to B. Preserve A before
        // returning the other group to the device.
        self.complete_group224(m, pos);
        self.sparse
            .as_mut()
            .unwrap()
            .pipeline
            .as_mut()
            .unwrap()
            .exchange(&mut self.seq, res, out);
        stream::run(&mut self.streaming, &mut self.seq, gpu, last, N)?;
        self.complete_group224(m, pos + N);
        let span = self.seq.seconds - before;
        self.width_seconds[N - 1] += span;
        self.prompt_width_seconds[N - 1] += span;
        let s = self.sparse.as_mut().unwrap();
        s.skipped_heads += 2;
        s.prompt_rows += (2 * N) as u64;
        if let Some(tuned) = &mut s.tuned {
            tuned.count(N, false);
            tuned.count(N, false);
        }
        let p = s.pipeline.as_mut().unwrap();
        p.stats.pairs += 1;
        p.stats.wall += begin.elapsed().as_secs_f64();
        Ok(())
    }
}
impl Qwen4Exec {
    pub(in crate::engine::graph) fn try_pair224(
        &mut self,
        ids: &[u32],
    ) -> Result<bool, EngineError> {
        let ready = self
            .gpu
            .as_ref()
            .and_then(|o| o.graph.as_ref())
            .is_some_and(|g| {
                g.enabled
                    && g.sparse_active
                    && g.first == 0
                    && g.max_n == N
                    && g.committed == N - 1
                    && g.sparse.as_ref().is_some_and(|s| {
                        s.pipeline.is_some()
                            && s.prefix16.is_some()
                            && s.parallel_qsa
                            && s.batch_qsa != BatchMode::Off
                    })
            });
        if !ready || !self.keep_sparse(self.history().len() + 2 * N) {
            return Ok(false);
        }
        let mut off = self.gpu.take().unwrap();
        let result = off
            .graph
            .as_mut()
            .unwrap()
            .run_pair224(&off.device, self, ids);
        self.gpu = Some(off);
        if result.is_err() {
            self.reset();
        }
        result
            .map(|_| true)
            .map_err(|e| EngineError::Device(format!("sparse prefill pair: {e:#}")))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_order_preserves_every_layer() {
        let mut gpu = vec![(0, 0)];
        let mut cpu = vec![];
        for cut in 0..20 {
            let (i, offset, next) = schedule(cut);
            let tile = offset / 16;
            assert_eq!(gpu[cut], (i, tile));
            assert!(i == 0 || cpu.contains(&(i - 1, tile)));
            if tile == 1 {
                assert_eq!(cpu.last(), Some(&(i, 0)));
            }
            cpu.push((i, tile));
            gpu.push((next, 1 - tile));
        }
        gpu.push((10, 1));
        for (i, pair) in gpu.chunks_exact(2).enumerate() {
            assert_eq!(pair, &[(i, 0), (i, 1)]);
        }
        assert_eq!(gpu.len(), 22);
        assert_eq!(cpu.len(), 20);
    }
}
