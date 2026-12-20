//! Single-token grouped-query attention for the dense prefix of Qwen4 QSA.
//! The caller switches back to sparse selection before pos reaches CAP.
use super::*;

const CAP: usize = 2048;
const HEAD: usize = 256;
const Q: usize = 16 * HEAD;
const KV: usize = 2 * HEAD;
const ROT: usize = 64;
const INDEX: usize = 128;
const TILES: usize = 64;

// Match ocak_cpu::ops::rope_ext's f64 frequency progression and f32 angle
// rounding. The table is static for this graph and shared across positions.
fn sin_cos_table(base: f32) -> Vec<f32> {
    let step = (base as f64).powf(-2.0 / ROT as f64);
    let mut table = Vec::with_capacity(CAP * ROT);
    for pos in 0..CAP {
        let mut freq = 1.0f64;
        for _ in 0..ROT / 2 {
            let (s, c) = ((pos as f64 * freq) as f32).sin_cos();
            table.extend_from_slice(&[s, c]);
            freq *= step;
        }
    }
    table
}

pub(super) fn full(
    p: &mut Plan,
    model: &Qwen4Exec,
    il: usize,
    input: Slot,
    out: Slot,
) -> Result<()> {
    let Mixer::Full {
        q,
        k,
        v,
        o,
        q_norm,
        k_norm,
        idx: Some(idx),
    } = &model.layers[il].mixer
    else {
        anyhow::bail!("expected indexed GQA at layer {il}");
    };
    ensure!(
        (model.n_head, model.n_head_kv, model.head_dim) == (16, 2, HEAD)
            && model.n_rot == ROT
            && model.rope_delta == 0
            && model.rope_base.is_finite()
            && model.rope_base > 0.
            && (q.k(), q.rows()) == (model.n_embd, Q * 2)
            && (k.k(), k.rows()) == (model.n_embd, KV)
            && (v.k(), v.rows()) == (model.n_embd, KV)
            && (o.k(), o.rows()) == (Q, model.n_embd)
            && q_norm.len() == HEAD
            && k_norm.len() == HEAD
            && model.idx_top_k >= CAP
            && model.kpool == 4
            && model.idx_dim == INDEX
            && (idx.k_proj.k(), idx.k_proj.rows()) == (model.n_embd, INDEX),
        "incompatible Qwen4 GQA or sparse indexer at layer {il}"
    );

    let query = p.temp("gqa_query_gate", 2 * Q);
    let key = p.temp("gqa_key", KV);
    let value = p.temp("gqa_value", KV);
    let index = p.temp("gqa_index", INDEX);
    let partial = p.temp("gqa_partial", 16 * TILES * (HEAD + 4));
    let attention = p.temp("gqa_out", Q);
    let norm = p.constant(&[q_norm.as_slice(), k_norm.as_slice()].concat());
    let angles = p.constant(&sin_cos_table(model.rope_base));
    let keys = p.state(StateKey::K(il), CAP * KV);
    let values = p.state(StateKey::V(il), CAP * KV);
    let raw = p.state(StateKey::Idx(il), CAP * INDEX);
    let pos = p.state(StateKey::Pos, 1);

    p.mv(q, input, query);
    p.mv(k, input, key);
    p.mv(v, input, value);
    // Preserve every new raw index key so CPU handoff can finish the
    // partially filled block without recomputing the layer input.
    p.mv(&idx.k_proj, input, index);
    p.op(
        "gqa_prepare",
        [18, 1, 1],
        &[query, key, value, norm, angles, keys, values, pos],
        &[model.eps.to_bits()],
    );
    p.op(
        "gqa_tiles",
        [2, TILES as u32, 1],
        &[query, keys, values, partial, pos, index, raw],
        &[],
    );
    p.op(
        "gqa_merge",
        [16, 1, 1],
        &[partial, query, attention, pos],
        &[],
    );
    p.mv(o, attention, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_rope_table_matches_cpu() {
        let base = 1e7;
        let table = sin_cos_table(base);
        for pos in [0, 1, 127, 128, 1025, CAP - 1] {
            let mut expected: [f32; HEAD] = std::array::from_fn(|i| (i as f32 - 74.) * 0.032);
            let mut actual = expected;
            ocak_cpu::ops::rope(&mut expected, 1, HEAD, ROT, pos, base, 1);
            for i in 0..ROT / 2 {
                let j = pos * ROT + 2 * i;
                let (s, c) = (table[j], table[j + 1]);
                let (x, y) = (actual[i], actual[i + ROT / 2]);
                actual[i] = x * c - y * s;
                actual[i + ROT / 2] = x * s + y * c;
            }
            assert_eq!(actual, expected);
        }
    }
}
