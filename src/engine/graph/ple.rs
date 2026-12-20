//! PLE consumes one CPU-gathered 16 × 128 embedding. Only the projection
//! weights, embedding and a 16-slot ring for nine taps of history reside on the GPU.
use super::*;
use ocak_gguf::GgmlType;

const DIM: usize = 2048;
const CHANNELS: usize = DIM * 4;

pub(super) fn apply(p: &mut Plan, model: &Qwen4Exec, il: usize, res: Slot) -> Result<()> {
    let hash = model
        .ple_hash
        .as_ref()
        .context("missing PLE configuration")?;
    let table = model.ple_table.as_ref().context("missing PLE table")?;
    let ple = model
        .layers
        .get(il)
        .and_then(|l| l.ple.as_ref())
        .context("missing PLE layer")?;
    ensure!(
        il == 1
            && (hash.conv_kernel, hash.ngram, hash.per_gram) == (4, 3, 8)
            && table.k() == 128
            && (model.n_embd, model.hc) == (DIM, 4)
            && model.eps == 1e-6
            && ple.norm_key.len() == CHANNELS
            && ple.norm_query.len() == CHANNELS
            && ple.norm_conv.len() == CHANNELS
            && ple.conv.len() == 4 * CHANNELS,
        "unsupported Qwen4 PLE configuration"
    );
    for (projection, rows) in [(&ple.key, CHANNELS), (&ple.value, DIM)] {
        let t = &projection.info;
        ensure!(
            t.ty == GgmlType::BF16
                && t.ne == [DIM as u64, rows as u64, 1, 1]
                && t.n_bytes == (rows * DIM * 2) as u64,
            "unexpected PLE projection {}",
            t.name
        );
    }

    let embedding = p.state(StateKey::PleInput, DIM);
    let history = p.state(StateKey::PleHistory, PLE_SLOTS * CHANNELS);
    let pos = p.state(StateKey::Pos, 1);
    let w_key = p.constant(&ple.norm_key);
    let w_query = p.constant(&ple.norm_query);
    let w_conv = p.constant(&ple.norm_conv);
    let taps = p.constant(&ple.conv);
    let raw = p.temp("ple_raw", CHANNELS);
    let value = p.temp("ple_value", DIM);
    let key = p.temp("ple_key", CHANNELS);
    let query = p.temp("ple_query", CHANNELS);

    p.mv(&ple.key, embedding, raw);
    p.mv(&ple.value, embedding, value);
    p.op("block_norm", [4, 1, 1], &[raw, w_key, key], &[]);
    p.op("block_norm", [4, 1, 1], &[res, w_query, query], &[]);
    // The gated vector can now overwrite the unnormalized key, and the
    // convolution normalization can overwrite the consumed normalized key.
    p.op("ple_gate", [4, 1, 1], &[key, query, value, raw], &[]);
    p.op("block_norm", [4, 1, 1], &[raw, w_conv, key], &[]);
    p.op(
        "ple_conv",
        [64, 1, 1],
        &[res, raw, key, taps, history, pos],
        &[],
    );
    Ok(())
}
