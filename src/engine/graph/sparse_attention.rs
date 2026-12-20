//! Host QSA between the GPU Q/K/V projections and the output projection.
//! The host owns the paged Q8 cache and the index for these layers.
use super::*;

#[path = "sparse_gpu231.rs"]
pub(super) mod gpu231;

const HEAD: usize = 256;
const QUERY: usize = 16 * HEAD;
const KV: usize = 2 * HEAD;
const INDEX: usize = 128;
const POOL: usize = 4;

fn check_cursor(st: &State, il: usize, pos: usize) -> Result<()> {
    ensure!(
        st.kv_k.get(il).is_some_and(|k| k.len() == pos)
            && st.kv_v.get(il).is_some_and(|v| v.len() == pos),
        "QSA layer {il} has incorrect KV length at {pos}"
    );
    // At a block boundary indexer_inner discards the last complete raw
    // block. A cache restored with only its incomplete tail is valid too.
    let tail = pos % POOL * INDEX;
    ensure!(
        st.idx_p
            .get(il)
            .is_some_and(|p| p.len() == pos / POOL * INDEX)
            && st.idx_k.get(il).is_some_and(|k| {
                k.len() == tail || (tail == 0 && pos > 0 && k.len() == POOL * INDEX)
            }),
        "QSA layer {il} has an incomplete index at {pos}"
    );
    Ok(())
}

fn check_position(st: &State, il: usize, pos: usize) -> Result<()> {
    // The token and RoPE arrays may already contain the entire input tile.
    // Only this layer's two KV cursors identify the next unprocessed row.
    ensure!(
        pos < st.toks.len() && pos < st.rope_pos.len(),
        "QSA layer {il} has no input at {pos}"
    );
    check_cursor(st, il, pos)
}

/// One QSA layer's checkpoint, taken before processing the first tile row.
/// KV and completed pools are append-only. Only the unpooled keys can be
/// overwritten, so one allocation of (pos % 4 + n) * 128 floats suffices.
pub(super) struct SparseRollback {
    il: usize,
    pos: usize,
    end: usize,
    raw: Vec<f32>,
}

impl SparseRollback {
    pub(super) fn new(st: &State, il: usize, pos: usize, index_k: &[f32]) -> Result<Self> {
        ensure!(
            !index_k.is_empty() && index_k.len().is_multiple_of(INDEX),
            "invalid QSA index tile at layer {il}"
        );
        check_cursor(st, il, pos)?;
        let end = pos
            .checked_add(index_k.len() / INDEX)
            .context("QSA tile position overflow")?;
        let tail = pos % POOL * INDEX;
        let mut raw = Vec::with_capacity(tail + index_k.len());
        // A complete previous block never contributes to a retained prefix
        // of at least one row, even when idx_k still contains that block.
        raw.extend_from_slice(&st.idx_k[il][..tail]);
        raw.extend_from_slice(index_k);
        Ok(Self { il, pos, end, raw })
    }

    /// Call after all tile rows have run. The retained count includes the
    /// guaranteed first row. The caller owns token, RoPE and recurrent state.
    pub(super) fn restore(&self, st: &mut State, accepted_count: usize) -> Result<()> {
        let il = self.il;
        ensure!(
            (1..=self.end - self.pos).contains(&accepted_count),
            "invalid QSA retained count {accepted_count} at layer {il}"
        );
        check_cursor(st, il, self.end)?;
        let keep = self.pos + accepted_count;
        if keep == self.end {
            return Ok(());
        }
        // At a complete-block boundary the serial indexer keeps all four
        // keys until the NEXT token. Keep that representation for snapshots.
        let len = ((keep - 1) % POOL + 1) * INDEX;
        let end = (self.pos % POOL + accepted_count) * INDEX;
        st.kv_k[il].truncate(keep);
        st.kv_v[il].truncate(keep);
        st.idx_p[il].truncate(keep / POOL * INDEX);
        st.idx_k[il].clear();
        st.idx_k[il].extend_from_slice(&self.raw[end - len..end]);
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum BatchMode {
    Off = 0,
    Rows = 1,
    Shared = 2,
}

// Only the index query is deferred. KV, raw keys, completed pools and
// positional transforms are still updated once in their original order.
pub(super) struct IndexedRow {
    query: Vec<f32>,
    gate: Vec<f32>,
    index_q: Vec<f32>,
}

impl IndexedRow {
    fn select(&self, pools: &[f32], len: usize, top: usize) -> Vec<usize> {
        if self.index_q.is_empty() {
            return (0..len).collect();
        }
        // Even if a later row completed another pool, never expose it
        // to the selection for this row.
        let visible = &pools[..len / POOL * INDEX];
        context::select(&self.index_q, visible, INDEX, POOL, top, len)
    }

    pub(super) fn immediate(self, pools: &[f32], pos: usize, top_k: usize) -> Result<PreparedRow> {
        let selected = self.select(pools, pos + 1, top_k / POOL);
        PreparedRow::new(pos, self.query, self.gate, selected)
    }
}

// Run after this layer has appended every tile row. Both routes preserve
// row order, including the initial dense prefix at the top-k boundary.
// Return only the number of queries that actually needed block ranking.
pub(super) fn select_pending(
    mode: BatchMode,
    rows: &mut Vec<IndexedRow>,
    prepared: &mut Vec<PreparedRow>,
    pools: &[f32],
    start: usize,
    top_k: usize,
) -> Result<usize> {
    use rayon::prelude::*;
    ensure!(mode != BatchMode::Off && (2..=16).contains(&rows.len()) && prepared.is_empty());
    let (pools, ranked) = visible_pools(rows, pools, start, top_k)?;
    let top = top_k / POOL;
    let selections: Vec<Vec<usize>> = match mode {
        BatchMode::Rows => rows
            .par_iter()
            .enumerate()
            .map(|(j, row)| row.select(pools, start + j + 1, top))
            .collect(),
        BatchMode::Shared => {
            let queries: Vec<_> = rows.iter().map(|r| r.index_q.as_slice()).collect();
            context::select_batch(&queries, pools, INDEX, POOL, top, start + 1)
        }
        BatchMode::Off => unreachable!(),
    };
    ensure!(selections.len() == rows.len(), "incomplete QSA selection");
    for (j, (row, selected)) in rows.drain(..).zip(selections).enumerate() {
        prepared.push(PreparedRow::new(start + j, row.query, row.gate, selected)?);
    }
    Ok(ranked)
}

fn visible_pools<'a>(
    rows: &[IndexedRow],
    pools: &'a [f32],
    start: usize,
    top_k: usize,
) -> Result<(&'a [f32], usize)> {
    let end = start
        .checked_add(rows.len())
        .context("QSA length overflow")?;
    let words = (end / POOL)
        .checked_mul(INDEX)
        .context("QSA pool overflow")?;
    let pools = pools.get(..words).context("incomplete QSA pools")?;
    let top = top_k / POOL;
    let mut ranked = 0;
    for (j, row) in rows.iter().enumerate() {
        let sparse = (start + j + 1) / POOL > top;
        ensure!(
            row.index_q.is_empty() != sparse && row.index_q.len().is_multiple_of(INDEX),
            "invalid pending QSA query at row {j}"
        );
        ranked += usize::from(sparse);
    }
    Ok((pools, ranked))
}

// Dispatch each query's attention as soon as its own block selection is
// known. The CPU joins the group only once before the next GPU segment.
pub(super) fn select_and_apply(
    rows: &mut Vec<IndexedRow>,
    pools: &[f32],
    start: usize,
    top_k: usize,
    keys: &Kv,
    values: &Kv,
    dst: &mut [f32],
) -> Result<usize> {
    use rayon::prelude::*;
    ensure!((2..=16).contains(&rows.len()) && dst.len() == rows.len() * QUERY);
    let (visible, ranked) = visible_pools(rows, pools, start, top_k)?;
    rows.par_drain(..)
        .zip_eq(dst.par_chunks_exact_mut(QUERY))
        .enumerate()
        .try_for_each(|(j, (row, out))| -> Result<()> {
            let q = row.immediate(visible, start + j, top_k)?;
            q.apply(keys, values, out);
            Ok(())
        })?;
    Ok(ranked)
}

// Each projection head contains its own query followed by its own gate.
fn split_query_gate(projected: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut query = Vec::with_capacity(QUERY);
    let mut gate = Vec::with_capacity(QUERY);
    for pair in projected.chunks_exact(2 * HEAD) {
        query.extend_from_slice(&pair[..HEAD]);
        gate.extend_from_slice(&pair[HEAD..]);
    }
    (query, gate)
}

/// A selection is frozen at this query's causal boundary, even when
/// later rows in the same tile have already extended the KV pages.
pub(super) struct PreparedRow {
    query: Vec<f32>,
    gate: Vec<f32>,
    selected: Vec<usize>,
}

impl PreparedRow {
    fn new(pos: usize, query: Vec<f32>, gate: Vec<f32>, selected: Vec<usize>) -> Result<Self> {
        ensure!(
            selected.iter().all(|&t| t <= pos),
            "QSA selection includes a future position at {pos}"
        );
        Ok(Self {
            query,
            gate,
            selected,
        })
    }

    pub(super) fn apply(&self, keys: &Kv, values: &Kv, dst: &mut [f32]) {
        let mut out = crate::kv::attention(&self.query, &self.selected, keys, values, 2, HEAD);
        ops::mul_sigmoid_inplace(&mut out, &self.gate);
        dst.copy_from_slice(&out);
    }
}

pub(super) fn apply_parallel(rows: &[PreparedRow], keys: &Kv, values: &Kv, dst: &mut [f32]) {
    use rayon::prelude::*;
    // Only parallelize independent output rows. kv::attention collects its
    // per-head tiles in order before reducing them, even under nested Rayon.
    rows.par_iter()
        .zip_eq(dst.par_chunks_exact_mut(QUERY))
        .for_each(|(row, dst)| row.apply(keys, values, dst));
}

impl Qwen4Exec {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_sparse_attention_row(
        &mut self,
        il: usize,
        pos: usize,
        mixed: &[f32],
        query_gate: &[f32],
        key: &[f32],
        value: &[f32],
        index_k: &[f32],
        index_q: Option<&[f32]>,
    ) -> Result<IndexedRow> {
        ensure!(
            pos < self.max_ctx
                && (self.n_head, self.n_head_kv, self.head_dim) == (16, 2, HEAD)
                && (self.kpool, self.idx_dim) == (POOL, INDEX)
                && self.idx_heads > 0,
            "unsupported QSA dimensions or position {pos} at layer {il}"
        );
        check_position(&self.st, il, pos)?;
        let Mixer::Full {
            q_norm,
            k_norm,
            idx: Some(idx),
            ..
        } = &self.layers.get(il).context("missing QSA layer")?.mixer
        else {
            anyhow::bail!("expected indexed full attention at layer {il}");
        };
        let iq = self.idx_heads * INDEX;
        let need_mixed = index_q.is_none() && (pos + 1) / POOL > self.idx_top_k / POOL;
        ensure!(
            query_gate.len() == 2 * QUERY
                && key.len() == KV
                && value.len() == KV
                && index_k.len() == INDEX
                && index_q.is_none_or(|q| q.len() == iq)
                && (!need_mixed || mixed.len() == self.n_embd)
                && (idx.q_proj.k(), idx.q_proj.rows()) == (self.n_embd, iq)
                && idx.q_norm.len() == INDEX
                && idx.k_norm.len() == INDEX
                && q_norm.len() == HEAD
                && k_norm.len() == HEAD,
            "invalid projections or norms for QSA layer {il} at {pos}"
        );
        let (mut query, gate) = split_query_gate(query_gate);
        let mut key = key.to_vec();
        ops::rms_norm_heads(&mut query, q_norm, self.n_head, HEAD, self.eps);
        ops::rms_norm_heads(&mut key, k_norm, self.n_head_kv, HEAD, self.eps);
        let triple = self.st.rope_pos[pos];
        self.rope_at(&mut query, self.n_head, HEAD, triple);
        self.rope_at(&mut key, self.n_head_kv, HEAD, triple);

        let index_q = self
            .indexer_query(il, mixed, pos, Some(index_k), index_q)
            .unwrap_or_default();
        self.st.kv_k[il].push(&key);
        self.st.kv_v[il].push(value);
        Ok(IndexedRow {
            query,
            gate,
            index_q,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_rows_ignore_future_kv_and_match_serial_bits() -> Result<()> {
        // Span a KV page and several indexer pools. Each later key outranks
        // earlier keys so reading past the row's boundary changes the answer.
        let start = 127;
        let n = 16;
        let mut keys = Kv::default();
        let mut values = Kv::default();
        keys.synthetic_prefix(start, 0, 0.25);
        values.synthetic_prefix(start, 0, 0.5);
        let pools: Vec<f32> = (0..(start + n) / POOL * INDEX)
            .map(|i| (i / INDEX) as f32)
            .collect();
        let mut rows = Vec::with_capacity(n);
        let mut expected = Vec::new();
        for j in 0..n {
            let pos = start + j;
            // Switch from all positions to top-32 pools as the tile grows.
            let visible = &pools[..(pos + 1) / POOL * INDEX];
            let selected = context::select(&[1.; INDEX * 4], visible, INDEX, POOL, 32, pos + 1);
            let query = vec![0.125; QUERY];
            let gate = vec![j as f32 * 0.125 - 1.; QUERY];
            keys.push(&[j as f32 + 1.; KV]);
            values.push(&[-(j as f32 + 2.); KV]);
            let mut out = crate::kv::attention(&query, &selected, &keys, &values, 2, HEAD);
            ops::mul_sigmoid_inplace(&mut out, &gate);
            expected.extend(out);
            let index_q = if (pos + 1) / POOL <= 32 {
                vec![]
            } else {
                vec![1.; INDEX * 4]
            };
            let indexed = IndexedRow {
                query,
                gate,
                index_q,
            };
            let prepared = indexed.immediate(visible, pos, 32 * POOL)?;
            assert_eq!(prepared.selected, selected);
            rows.push(prepared);
        }
        // Even the final query must not consume a subsequently appended row.
        keys.push(&[127.; KV]);
        values.push(&[127.; KV]);
        let mut actual = vec![f32::NAN; n * QUERY];
        apply_parallel(&rows, &keys, &values, &mut actual);
        for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "output element {i}");
        }
        for mode in [BatchMode::Rows, BatchMode::Shared] {
            let mut indexed = rows
                .iter()
                .enumerate()
                .map(|(j, row)| IndexedRow {
                    query: row.query.clone(),
                    gate: row.gate.clone(),
                    index_q: if j < 4 { vec![] } else { vec![1.; INDEX * 4] },
                })
                .collect::<Vec<_>>();
            if mode == BatchMode::Rows {
                let mut copy: Vec<_> = indexed
                    .iter()
                    .map(|r| IndexedRow {
                        query: r.query.clone(),
                        gate: r.gate.clone(),
                        index_q: r.index_q.clone(),
                    })
                    .collect();
                let mut fused = vec![f32::NAN; n * QUERY];
                assert_eq!(
                    select_and_apply(
                        &mut copy,
                        &pools,
                        start,
                        32 * POOL,
                        &keys,
                        &values,
                        &mut fused
                    )?,
                    12
                );
                assert!(copy.is_empty());
                assert!(
                    fused
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            let mut ready = Vec::new();
            let ranked = select_pending(mode, &mut indexed, &mut ready, &pools, start, 32 * POOL)?;
            assert_eq!(ranked, 12);
            assert!(indexed.is_empty());
            assert_eq!(ready.len(), n);
            for (serial, deferred) in rows.iter().zip(&ready) {
                assert_eq!(serial.selected, deferred.selected);
            }
            actual.fill(f32::NAN);
            apply_parallel(&ready, &keys, &values, &mut actual);
            for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "batch {} element {i}", mode as u8);
            }
        }
        assert!(PreparedRow::new(start, vec![], vec![], vec![start + 1, start]).is_err());
        Ok(())
    }

    #[test]
    fn batch_qsa_keeps_each_prefix_after_rollback() -> Result<()> {
        // Complete and partial pools, equal scores, changing query signs.
        // Select only after each speculative tile has been appended.
        let top = 8;
        for start in [32usize, 33, 34, 35] {
            for n in [2usize, 3, 4, 5, 6, 7, 8, 16] {
                let end = start + n;
                let keys: Vec<_> = (0..end * INDEX).map(|i| i as f32).collect();
                let make_row = |pos: usize| IndexedRow {
                    query: vec![],
                    gate: vec![],
                    index_q: if (pos + 1) / POOL <= top {
                        vec![]
                    } else {
                        vec![if pos % 2 == 0 { -1. } else { 1. }; 4 * INDEX]
                    },
                };
                let mut st = State {
                    kv_k: vec![Kv::default()],
                    kv_v: vec![Kv::default()],
                    idx_k: vec![Vec::new()],
                    idx_p: vec![Vec::new()],
                    ..Default::default()
                };
                for (pos, raw) in keys.chunks_exact(INDEX).take(start).enumerate() {
                    append_test_row(&mut st, pos, raw);
                }
                let saved = SparseRollback::new(&st, 0, start, &keys[start * INDEX..])?;
                for pos in start..end {
                    append_test_row(&mut st, pos, &keys[pos * INDEX..(pos + 1) * INDEX]);
                }
                let retained = n.div_ceil(2);
                let mut reference = vec![];
                for mode in [BatchMode::Rows, BatchMode::Shared] {
                    let mut indexed = (start..end).map(make_row).collect();
                    let mut ready = Vec::new();
                    let ranked = select_pending(
                        mode,
                        &mut indexed,
                        &mut ready,
                        &st.idx_p[0],
                        start,
                        top * POOL,
                    )?;
                    assert_eq!(
                        ranked,
                        (start..end).filter(|&p| (p + 1) / POOL > top).count()
                    );
                    for (pos, row) in (start..end).zip(&ready) {
                        let visible = &st.idx_p[0][..(pos + 1) / POOL * INDEX];
                        let serial = make_row(pos).immediate(visible, pos, top * POOL)?;
                        assert_eq!(row.selected, serial.selected);
                    }
                    reference = ready;
                }
                saved.restore(&mut st, retained)?;
                let keep = start + retained;
                check_cursor(&st, 0, keep)?;
                let serial = make_row(keep - 1).immediate(&st.idx_p[0], keep - 1, top * POOL)?;
                assert_eq!(serial.selected, reference[retained - 1].selected);
            }
        }
        Ok(())
    }

    #[test]
    fn batch_qsa_rejects_incomplete_pools_or_missing_sparse_query() {
        let mut rows: Vec<_> = (0..2)
            .map(|_| IndexedRow {
                query: vec![],
                gate: vec![],
                index_q: vec![1.; INDEX * 4],
            })
            .collect();
        let mut ready = Vec::new();
        let pools = [1.; 3 * INDEX];
        for mode in [BatchMode::Rows, BatchMode::Shared] {
            assert!(
                select_pending(mode, &mut rows, &mut ready, &pools[..2 * INDEX], 11, 8).is_err()
            );
            rows[0].index_q.clear();
            assert!(select_pending(mode, &mut rows, &mut ready, &pools, 11, 8).is_err());
            rows[0].index_q.resize(4 * INDEX, 1.);
            assert!(ready.is_empty());
        }
    }

    #[test]
    fn interleaved_gates_stay_with_their_query_heads() {
        let projected = (0..2 * QUERY).map(|i| i as f32).collect::<Vec<_>>();
        let (query, gate) = split_query_gate(&projected);
        assert_eq!((query.len(), gate.len()), (QUERY, QUERY));
        for i in 0..QUERY {
            let start = 2 * HEAD * (i / HEAD) + i % HEAD;
            assert_eq!(query[i], projected[start]);
            assert_eq!(gate[i], projected[start + HEAD]);
        }
    }

    #[test]
    fn row_cursor_checks_kv_and_partial_index_even_with_future_tokens() -> Result<()> {
        let mut st = State {
            toks: vec![42; 16],
            rope_pos: (0..16).map(|i| [i; 3]).collect(),
            kv_k: vec![Kv::default()],
            kv_v: vec![Kv::default()],
            idx_k: vec![vec![0.; 3 * INDEX]],
            idx_p: vec![vec![0.; INDEX]],
            ..Default::default()
        };
        for _ in 0..7 {
            st.kv_k[0].push(&[0.; KV]);
            st.kv_v[0].push(&[0.; KV]);
        }
        check_position(&st, 0, 7)?;
        st.kv_k[0].push(&[0.; KV]);
        assert!(check_position(&st, 0, 7).is_err());
        st.kv_v[0].push(&[0.; KV]);
        assert!(check_position(&st, 0, 8).is_err());
        st.idx_p[0].resize(2 * INDEX, 0.);
        assert!(check_position(&st, 0, 8).is_err());
        st.idx_k[0].resize(POOL * INDEX, 0.);
        check_position(&st, 0, 8)?;
        st.idx_k[0].clear();
        check_position(&st, 0, 8)?;
        Ok(())
    }

    // Use distinct raw keys and completed pools. Replay the serial indexer's
    // overwrite pattern independently of the rollback slice calculations.
    fn append_test_row(st: &mut State, pos: usize, raw: &[f32]) {
        st.kv_k[0].push(&[pos as f32; KV]);
        st.kv_v[0].push(&[-(pos as f32); KV]);
        if pos.is_multiple_of(POOL) {
            st.idx_k[0].clear();
        }
        st.idx_k[0].extend_from_slice(raw);
        if (pos + 1).is_multiple_of(POOL) {
            st.idx_p[0].extend_from_slice(&[-(pos as f32); INDEX]);
        }
    }

    #[test]
    fn rollback_preserves_every_partial_pool_and_completed_boundary() -> Result<()> {
        for pos in [0usize, 4, 5, 6, 7, 127] {
            let keys: Vec<_> = (0..(pos + 16) * INDEX).map(|i| i as f32).collect();
            for n in [2, 3, 8, 16] {
                for keep in 1..=n {
                    let mut st = State {
                        kv_k: vec![Kv::default()],
                        kv_v: vec![Kv::default()],
                        idx_k: vec![Vec::new()],
                        idx_p: vec![Vec::new()],
                        ..Default::default()
                    };
                    for (i, row) in keys.chunks_exact(INDEX).take(pos).enumerate() {
                        append_test_row(&mut st, i, row);
                    }
                    let raw = &keys[pos * INDEX..(pos + n) * INDEX];
                    let saved = SparseRollback::new(&st, 0, pos, raw)?;
                    assert_eq!(saved.raw.len(), (pos % POOL + n) * INDEX);
                    for (i, row) in raw.chunks_exact(INDEX).take(keep).enumerate() {
                        append_test_row(&mut st, pos + i, row);
                    }
                    let expected_k = st.idx_k[0].clone();
                    let expected_p = st.idx_p[0].clone();
                    for (i, row) in raw.chunks_exact(INDEX).enumerate().skip(keep) {
                        append_test_row(&mut st, pos + i, row);
                    }
                    assert!(saved.restore(&mut st, 0).is_err());
                    assert!(saved.restore(&mut st, n + 1).is_err());
                    saved.restore(&mut st, keep)?;
                    check_cursor(&st, 0, pos + keep)?;
                    assert_eq!(st.idx_k[0], expected_k);
                    assert_eq!(st.idx_p[0], expected_p);
                }
            }
        }
        Ok(())
    }
}
