//! HC mixing and MoE for one Qwen4 token. Slots below are reused at every
//! layer. The graph records barriers between producers and consumers.
use super::*;
use ocak_gguf::GgmlType;

const DIM: usize = 2048;
const STREAMS: usize = 4;
const RANK: usize = 256;
const EXPERTS: usize = 256;
const SELECTED: usize = 8;
const MID: usize = 512;

// Check dimensions and storage before using the shaders' fixed offsets.
fn check(m: &Mat, ty: GgmlType, columns: usize, rows: usize, experts: usize) -> Result<()> {
    let t = &m.info;
    ensure!(
        t.ty == ty
            && t.ne == [columns as u64, rows as u64, experts as u64, 1]
            && t.n_bytes == (t.row_bytes() * rows * experts) as u64,
        "unexpected format or dimensions of {} in the Qwen4 graph",
        t.name
    );
    Ok(())
}

pub(super) fn hc(p: &mut Plan, h: &Hc, res: Slot, mixed: Slot, inject: Slot) -> Result<()> {
    ensure!(h.norm.len() == STREAMS * DIM, "invalid HC normalization");
    let (down, has_inject) = match (&h.down_inject, &h.down) {
        (Some(m), None) => (m, true),
        (None, Some(m)) => (m, false),
        _ => anyhow::bail!("expected exactly one HC down projection"),
    };
    let rows = if has_inject { RANK + STREAMS } else { RANK };
    check(down, GgmlType::Q8_0, DIM * STREAMS, rows, 1)?;
    let up_ty = if has_inject {
        GgmlType::Q6K
    } else {
        GgmlType::Q8_0
    };
    check(&h.up, up_ty, RANK, DIM * STREAMS, 1)?;
    let w = p.constant(&h.norm);
    let norm = p.temp("block_norm", DIM * STREAMS);
    let lo = p.temp("block_lo", RANK + STREAMS);
    if p.fused && has_inject {
        // Only fold a directly adjacent residual update. Never bypass PLE
        // or any other operation that may read or modify that residual.
        if let Some(last) = p.ops.last_mut()
            && last.kernel == "block_combine"
            && last.inputs.first() == Some(&res)
        {
            last.kernel = "block_combine_norm";
            last.groups = [4, 1, 1];
            last.inputs.extend([w, norm]);
        } else {
            p.op("block_norm", [4, 1, 1], &[res, w, norm], &[]);
        }
        let d = p.weight(down);
        let u = p.weight(&h.up);
        p.op("block_hc_down", [33, 1, 1], &[d, norm, lo, inject], &[]);
        p.op("block_hc_mix", [256, 1, 1], &[u, lo, norm, mixed], &[]);
        return Ok(());
    }
    let gate = p.temp("block_gate", DIM * STREAMS);
    // Even when the head skips injection, its pipeline has a statically
    // declared storage binding. Bind real storage in place of Slot::NONE.
    let dst = if has_inject {
        inject
    } else {
        p.temp("block_unused_inject", STREAMS)
    };
    p.op("block_norm", [4, 1, 1], &[res, w, norm], &[]);
    p.mv(down, norm, lo);
    p.op(
        "block_activate",
        [2, 1, 1],
        &[lo, dst],
        &[has_inject as u32],
    );
    p.mv(&h.up, lo, gate);
    p.op("block_mix", [16, 1, 1], &[norm, gate, mixed], &[]);
    Ok(())
}

pub(super) fn combine(p: &mut Plan, res: Slot, block: Slot, inject: Slot) -> Result<()> {
    p.op("block_combine", [4, 4, 1], &[res, block, inject], &[]);
    Ok(())
}

// One shared 1 KiB binding for every IQ4_XS gate/up in the graph. Floats
// here are just the arena's 32-bit carrier. The shader reads packed u32s.
pub(super) fn iq_pair_table(p: &mut Plan) -> Slot {
    let codes = ocak_gguf::iq_tables::KVALUES_IQ4NL
        .map(|c| u32::from(::half::f16::from_f32(f32::from(c)).to_bits()));
    let pairs = (0usize..256)
        .map(|byte| f32::from_bits(codes[byte & 15] | (codes[byte >> 4] << 16)))
        .collect();
    p.add(Source::Constant(pairs))
}

pub(super) fn ffn(
    p: &mut Plan,
    f: &Ffn,
    input: Slot,
    out: Slot,
    trace: Option<usize>,
) -> Result<()> {
    check(&f.router, GgmlType::F32, DIM, EXPERTS, 1)?;
    ensure!(f.gate_sh_inp.len() == DIM, "invalid shared expert gate");
    check(&f.gate_exps, GgmlType::IQ4XS, DIM, MID, EXPERTS)?;
    check(&f.up_exps, GgmlType::IQ4XS, DIM, MID, EXPERTS)?;
    check(&f.down_exps, GgmlType::Q4K, MID, DIM, EXPERTS)?;
    check(&f.gate_sh, GgmlType::Q8_0, DIM, MID, 1)?;
    check(&f.up_sh, GgmlType::Q8_0, DIM, MID, 1)?;
    check(&f.down_sh, GgmlType::Q8_0, MID, DIM, 1)?;

    let router = p.weight(&f.router);
    let shared_gate = p.constant(&f.gate_sh_inp);
    let logits = p.temp("block_logits", EXPERTS + 1);
    let routes = if let Some(il) = trace {
        p.state(StateKey::Routes(il), SELECTED * 2)
    } else {
        p.temp("block_routes", SELECTED * 2)
    };
    p.op(
        "block_router",
        [33, 1, 1],
        &[input, router, shared_gate, logits],
        &[],
    );
    let g = p.temp("block_shared_gate", MID);
    if p.fused {
        let gate = p.weight(&f.gate_sh);
        let up = p.weight(&f.up_sh);
        p.op(
            "block_top8_shared",
            [65, 1, 1],
            &[logits, routes, gate, up, input, g],
            &[],
        );
    } else {
        p.op("block_top8", [1, 1, 1], &[logits, routes], &[]);
    }

    // The two existing MoE stages expect (id, probability) words for each
    // selected expert. Their sparse binding numbers match the batch path.
    let gate = p.weight(&f.gate_exps);
    let up = p.weight(&f.up_exps);
    let down = p.weight(&f.down_exps);
    let mid = p.temp("block_routed_mid", SELECTED * MID);
    let z = Slot::NONE;
    p.op(
        "moe_gate",
        [64, 8, 1],
        &[gate, up, z, input, routes, mid],
        &[],
    );
    if p.fused {
        let shared_down = p.weight(&f.down_sh);
        p.op(
            "block_ffn_down",
            [256, 1, 1],
            &[down, routes, mid, shared_down, g, logits, out],
            &[],
        );
        return Ok(());
    }
    p.op(
        "moe_down",
        [256, 1, 1],
        &[z, z, down, z, routes, mid, out],
        &[],
    );

    let u = p.temp("block_shared_up", MID);
    let shared = p.temp("block_shared", DIM);
    p.mv(&f.gate_sh, input, g);
    p.mv(&f.up_sh, input, u);
    p.op("block_swiglu", [4, 1, 1], &[g, u], &[]);
    p.mv(&f.down_sh, g, shared);
    p.op("block_sum", [4, 1, 1], &[out, shared, logits], &[]);
    Ok(())
}

#[cfg(test)]
#[test]
fn iq_pair_table_preserves_both_nibbles() {
    let mut plan = Plan::default();
    let table = iq_pair_table(&mut plan);
    let Source::Constant(data) = &plan.resources[table.0] else {
        panic!("expected a constant descriptor");
    };
    assert_eq!(data.len(), 256);
    for (byte, packed) in data.iter().enumerate() {
        for shift in [0, 4] {
            let code = ocak_gguf::iq_tables::KVALUES_IQ4NL[(byte >> shift) & 15];
            let val = ::half::f16::from_bits((packed.to_bits() >> (4 * shift)) as u16);
            assert_eq!(val.to_f32(), f32::from(code));
        }
    }
}

#[cfg(test)]
#[test]
fn fusion_respects_residual_dependencies() -> Result<()> {
    // A small graph with GGUF metadata only. No device or model allocation.
    let mat = |ty: GgmlType, columns: usize, rows: usize| Mat {
        info: ocak_gguf::TensorInfo {
            name: "test".into(),
            ne: [columns as u64, rows as u64, 1, 1],
            n_dims: 2,
            ty,
            offset: 0,
            n_bytes: (ty.row_bytes(columns).unwrap() * rows) as u64,
        },
    };
    let layer = Hc {
        norm: vec![1.0; STREAMS * DIM],
        down_inject: Some(mat(GgmlType::Q8_0, STREAMS * DIM, RANK + STREAMS)),
        down: None,
        up: mat(GgmlType::Q6K, RANK, STREAMS * DIM),
    };
    let head = Hc {
        norm: layer.norm.clone(),
        down_inject: None,
        down: Some(mat(GgmlType::Q8_0, STREAMS * DIM, RANK)),
        up: mat(GgmlType::Q8_0, RANK, STREAMS * DIM),
    };
    for fused in [false, true] {
        let mut p = Plan {
            fused,
            ..Plan::default()
        };
        let res = p.temp("r", STREAMS * DIM);
        let b = p.temp("b", DIM);
        let m = p.temp("m", DIM);
        let i = p.temp("i", STREAMS);
        combine(&mut p, res, b, i)?;
        hc(&mut p, &layer, res, m, i)?;
        assert_eq!(p.ops.len(), if fused { 3 } else { 6 });
        assert_eq!(&p.ops[0].inputs[..3], &[res, b, i]);
        if fused {
            assert_eq!(p.ops[0].kernel, "block_combine_norm");
            assert_eq!(p.ops[0].inputs[4], p.ops[1].inputs[1]);
        }
        p.ops.clear();
        combine(&mut p, res, b, i)?;
        p.op("ple_conv", [64, 1, 1], &[res], &[]);
        hc(&mut p, &layer, res, m, i)?;
        assert_eq!(p.ops[0].kernel, "block_combine");
        assert_eq!(p.ops[2].kernel, "block_norm");
        p.ops.clear();
        combine(&mut p, res, b, i)?;
        hc(&mut p, &head, res, m, Slot::NONE)?;
        assert_eq!(p.ops.len(), 6);
        assert_eq!(p.ops[0].kernel, "block_combine");
        assert_eq!(p.ops[1].kernel, "block_norm");
    }
    Ok(())
}
