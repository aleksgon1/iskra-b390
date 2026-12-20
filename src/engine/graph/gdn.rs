//! Record one Qwen4 gated DeltaNet layer for a single decode token.
use super::*;

const D: usize = 128;
const KH: usize = 16;
const VH: usize = 32;
const V: usize = VH * D;
const C: usize = 2 * KH * D + V;

pub(super) fn linear(
    p: &mut Plan,
    model: &Qwen4Exec,
    il: usize,
    input: Slot,
    out: Slot,
) -> Result<()> {
    let Mixer::Linear {
        qkvz,
        beta_alpha,
        conv1d,
        dt_bias,
        a,
        norm,
        out: projection,
    } = &model.layers[il].mixer
    else {
        anyhow::bail!("layer {il} does not use gated DeltaNet");
    };
    ensure!(
        (
            model.ssm_k_heads,
            model.ssm_v_heads,
            model.ssm_dim,
            model.ssm_conv
        ) == (KH, VH, D, 4)
            && (qkvz.k(), qkvz.rows()) == (model.n_embd, C + V)
            && (beta_alpha.k(), beta_alpha.rows()) == (model.n_embd, 2 * VH)
            && (projection.k(), projection.rows()) == (V, model.n_embd)
            && conv1d.len() == 4 * C
            && dt_bias.len() == VH
            && a.len() == VH
            && norm.len() == D
            && model.st.conv[il].len() == 3 * C
            && model.st.ssm[il].len() == V * D,
        "incompatible gated DeltaNet shape at layer {il}"
    );

    let raw = p.temp("gdn_qkvz", C + V);
    let ba = p.temp("gdn_beta_alpha", 2 * VH);
    let qkv = if p.compact {
        p.add(Source::Scratch(C + 2 * VH))
    } else {
        p.temp("gdn_qkv", C + 2 * VH)
    };
    let core = p.temp("gdn_core", V);
    let kernel = p.constant(conv1d);
    let bias = p.constant(dt_bias);
    let decay = p.constant(a);
    let scale = p.constant(norm);
    let history = p.state(StateKey::Conv(il), model.st.conv[il].len());
    let state = p.state(StateKey::Ssm(il), model.st.ssm[il].len());
    let eps = [model.eps.to_bits()];

    p.mv(qkvz, input, raw);
    p.mv(beta_alpha, input, ba);
    p.op(
        "gdn_conv",
        [(C / D) as u32, 1, 1],
        &[raw, kernel, history, ba, bias, decay, qkv],
        &eps,
    );
    // Q and K use vector loads. The same read-only buffer provides scalar
    // V, decay and beta values. No aliasing with writable state or core.
    p.op(
        "gdn_step",
        [(V / 8) as u32, 1, 1],
        &[qkv, qkv, state, core],
        &[],
    );
    p.op("gdn_norm", [VH as u32, 1, 1], &[core, scale, raw], &eps);
    p.mv(projection, core, out);
    Ok(())
}
