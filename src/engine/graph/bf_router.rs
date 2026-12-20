//! Lossless graph-only storage for F32 routers originally written as BF16.
use super::*;

const ELEMENTS: usize = 256 * 2048;
pub(super) const SAVED_BYTES: u64 = (ELEMENTS * 2) as u64;

// Do not round. A single nonzero low halfword keeps this layer in F32.
// Work on the original little-endian bytes, including signed zeros.
fn exact_bf16(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() != 4 * ELEMENTS {
        return None;
    }
    let mut packed = Vec::new();
    packed.try_reserve_exact(2 * ELEMENTS).ok()?;
    for word in bytes.chunks_exact(4) {
        if word[0] != 0 || word[1] != 0 {
            return None;
        }
        packed.extend_from_slice(&word[2..]);
    }
    Some(packed)
}

fn kernel(name: &str) -> Option<&'static str> {
    match name {
        "block_router" | "block_router_multi" => Some("block_bf_router"),
        "shared_router" => Some("shared_bf_router"),
        _ => None,
    }
}

pub(super) fn pack(p: &mut Plan, m: &Qwen4Exec, off: &Offload) -> usize {
    convert(p, |name| {
        let t = m.g.tensor(name)?;
        if off.resident(name).is_some()
            || t.ty != GgmlType::F32
            || t.n_dims != 2
            || (t.n_rows(), t.n_cols()) != (256, 2048)
        {
            return None;
        }
        Some(m.g.tensor_data(t))
    })
}

fn convert<'a>(p: &mut Plan, source: impl Fn(&str) -> Option<&'a [u8]>) -> usize {
    // Require support from every consumer before touching a resource.
    let mut candidates = vec![(false, false); p.resources.len()];
    for op in &p.ops {
        for (binding, slot) in op.inputs.iter().enumerate() {
            if *slot == Slot::NONE {
                continue;
            }
            let (router, other) = &mut candidates[slot.0];
            if binding == 1 && kernel(op.kernel).is_some() {
                *router = true;
            } else {
                *other = true;
            }
        }
    }
    let mut count = 0;
    for (resource, flags) in p.resources.iter_mut().zip(candidates) {
        if flags == (true, false)
            && let Source::Weight(name) = resource
            && let Some(data) = source(name).and_then(exact_bf16)
        {
            *resource = Source::PackedRouter(data);
            count += 1;
        }
    }
    for op in &mut p.ops {
        if let Some(packed) = kernel(op.kernel)
            && matches!(p.resources[op.inputs[1].0], Source::PackedRouter(_))
        {
            op.kernel = packed;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_pack_checks_every_bit_and_preserves_original_words() {
        let mut src = vec![0u8; 4 * ELEMENTS];
        for (i, word) in src.chunks_exact_mut(4).enumerate() {
            word[2..].copy_from_slice(&(i as u16).to_le_bytes());
        }
        let packed = exact_bf16(&src).unwrap();
        assert_eq!(packed.len() as u64, SAVED_BYTES);
        for (word, bf) in src.chunks_exact(4).zip(packed.chunks_exact(2)) {
            assert_eq!(word, &[0, 0, bf[0], bf[1]]);
        }
        assert!(exact_bf16(&src[4..]).is_none());
        for i in [0, 1, src.len() - 4, src.len() - 3] {
            src[i] = 1;
            assert!(exact_bf16(&src).is_none());
            src[i] = 0;
        }
    }

    #[test]
    fn all_widths_switch_together_fallback_is_per_layer() {
        let mut p = Plan::default();
        let good = p.add(Source::Weight("good".into()));
        let bad = p.add(Source::Weight("bad".into()));
        let other = p.add(Source::Weight("other".into()));
        for s in [good, bad, other] {
            for name in ["block_router", "block_router_multi", "shared_router"] {
                p.op(name, [33, 1, 1], &[Slot::NONE, s], &[]);
            }
        }
        p.op("other_kernel", [1, 1, 1], &[other], &[]);
        let ok = vec![0u8; 4 * ELEMENTS];
        let mut unrepresentable = ok.clone();
        unrepresentable[18 * 4] = 1;
        let converted = convert(&mut p, |n| {
            Some(if n == "bad" { &unrepresentable } else { &ok })
        });
        assert_eq!(converted, 1);
        assert_eq!(p.ops[0].kernel, "block_bf_router");
        assert_eq!(p.ops[1].kernel, "block_bf_router");
        assert_eq!(p.ops[2].kernel, "shared_bf_router");
        for i in [3, 6] {
            assert_eq!(p.ops[i].kernel, "block_router");
            assert_eq!(p.ops[i + 1].kernel, "block_router_multi");
            assert_eq!(p.ops[i + 2].kernel, "shared_router");
        }
    }
}
