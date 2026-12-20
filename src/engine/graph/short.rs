//! Optional verifier kernels. The control pass is reconstructed on the
//! original buffers after scheduling. Both programs keep each other’s ABI.
use super::*;

pub(super) fn available_kernels(list: String, resident_iq: bool, explicit: bool) -> String {
    if resident_iq || explicit {
        return list;
    }
    list.split(',')
        .filter(|k| !matches!(*k, "trigate" | "fourgate"))
        .collect::<Vec<_>>()
        .join(",")
}

#[test]
fn keep_supported_kernels_when_streaming() {
    let list = "q5,trigate,fourgate,q6";
    assert_eq!(available_kernels(list.into(), true, false), list);
    assert_eq!(available_kernels(list.into(), false, true), list);
    assert_eq!(available_kernels(list.into(), false, false), "q5,q6");
    assert_eq!(
        available_kernels("subdown16,pairtile".into(), false, false),
        "subdown16,pairtile"
    );
}

#[derive(Default)]
pub(super) struct Short {
    q5: bool,
    q6: bool,
    q8: Option<&'static str>,
    hc: bool,
    mix: Option<&'static str>,
    experts: bool,
    strip_gate: bool,
    triple_gate: bool,
    four_gate: bool,
    twin_down: bool,
    tile_down: bool,
    full_down: bool,
    paired_tile: bool,
    wide_q8: bool,
    adjacent_q8: bool,
    pair_rows: Option<u32>,
}

impl Short {
    pub(super) fn parse(list: &str) -> Result<Self> {
        let mut s = Self::default();
        for key in list.split(',').filter(|x| !x.is_empty()) {
            match key {
                "q5" => s.q5 = true,
                "q6" => s.q6 = true,
                "hc" => s.hc = true,
                "mix" | "mix6" => {
                    ensure!(s.mix.is_none(), "choose only one HC mix kernel");
                    s.mix = Some(if key == "mix" {
                        "short_hc_mix"
                    } else {
                        "short_hc_mix_q6"
                    });
                }
                "gate" => s.experts = true,
                "stripgate" => s.strip_gate = true,
                "trigate" => s.triple_gate = true,
                "fourgate" => s.four_gate = true,
                "down2" => s.twin_down = true,
                "subdown" => s.tile_down = true,
                "subdown16" => s.full_down = true,
                "pairtile" => s.paired_tile = true,
                "wide8" => s.wide_q8 = true,
                "wide16" => s.adjacent_q8 = true,
                "rows2" | "rows4" => {
                    ensure!(s.pair_rows.is_none(), "choose one Q8 row count");
                    s.pair_rows = Some(if key == "rows4" { 4 } else { 2 });
                }
                "q8x2" | "q8x4" => {
                    ensure!(s.q8.is_none(), "choose only one Q8 kernel");
                    s.q8 = Some(if key == "q8x2" {
                        "prefetch2_q8"
                    } else {
                        "prefetch4_q8"
                    });
                }
                _ => anyhow::bail!("invalid ISKRA_SHORT_KERNELS entry: {key}"),
            }
        }
        ensure!(
            [s.experts, s.strip_gate, s.triple_gate || s.four_gate]
                .into_iter()
                .filter(|b| *b)
                .count()
                <= 1,
            "choose one MoE gate kernel"
        );
        ensure!(!(s.twin_down && s.tile_down), "choose one MoE down kernel");
        ensure!(
            !s.paired_tile || s.full_down || s.tile_down,
            "pairtile needs subdown or subdown16"
        );
        Ok(s)
    }

    pub(super) fn apply(&self, ops: &mut [Op], plain_experts: bool) -> Result<usize> {
        ensure!(
            plain_experts
                || !(self.experts
                    || self.strip_gate
                    || self.triple_gate
                    || self.four_gate
                    || self.twin_down),
            "paired expert kernels need resident, original IQ4_XS layout"
        );
        let mut changed = 0;
        for op in ops {
            if self.adjacent_q8 && op.kernel == "adjacent_hc_down" {
                ensure!(op.push.is_empty() && op.groups == [66, 1, 1]);
                op.kernel = "prefetch_adjacent_hc_down";
                changed += 1;
                continue;
            }
            if self.adjacent_q8 && op.kernel == "adjacent_q8" {
                ensure!(op.push.len() == 6 && op.push[0] == 16 && op.push[3] == 8);
                if op.push[2] != 0 && op.push[2].is_multiple_of(256) {
                    ensure!(op.groups == [2 * op.push[1].div_ceil(8), 1, 1]);
                    op.kernel = "prefetch_adjacent_q8";
                    changed += 1;
                }
                continue;
            }
            // The tiled FFN projection carries its width in group.x.
            if op.kernel == "speed_down_tiled"
                && (self.tile_down && (2..=8).contains(&op.groups[0])
                    || self.full_down && op.groups[0] == 16)
            {
                ensure!(op.push.is_empty() && op.inputs.len() == 7 && op.groups[1..] == [256, 1]);
                if self.paired_tile {
                    op.kernel = "down_tile_pair";
                    op.groups[1] = 128;
                } else {
                    op.kernel = "down_tile";
                }
                changed += 1;
                continue;
            }
            if self.twin_down && op.kernel == "speed_down_tiled" && op.groups == [2, 256, 1] {
                ensure!(op.push.is_empty() && op.inputs.len() == 7);
                op.kernel = "twin_down";
                op.groups = [2048, 1, 1];
                changed += 1;
                continue;
            }
            let Some(&width) = op.push.first() else {
                continue;
            };
            if self.strip_gate && op.kernel == "moe_gate_grouped" && (3..=7).contains(&width) {
                ensure!(op.groups == [64, 8 * width, 1] && op.push.len() == 1);
                op.kernel = "iq_strip_gate";
                op.groups = [32 * width, 16, 1];
                changed += 1;
                continue;
            }
            let wide = self.wide_q8 && (5..=8).contains(&width);
            if !wide
                && !(2..=4).contains(&width)
                && !(self.experts && op.kernel == "moe_gate_grouped" && (5..=7).contains(&width))
            {
                continue;
            }
            match op.kernel {
                "speed_multi_q5" | "speed_multi_q6" | "soa_q8" => {
                    ensure!(op.push.len() == 6);
                    let cols = op.push[2];
                    let rows = op.push[1];
                    if cols == 0
                        || !cols.is_multiple_of(256)
                        || rows < 512
                        || op.groups != [rows.div_ceil(8), 1, 1]
                    {
                        continue;
                    }
                    match op.kernel {
                        "speed_multi_q5" if self.q5 && !wide && rows >= 2048 => {
                            op.kernel = "dual_q5"
                        }
                        "speed_multi_q6" if self.q6 && width == 2 && cols.is_multiple_of(512) => {
                            op.kernel = "dual_q6"
                        }
                        "soa_q8" if wide => op.kernel = "prefetch_wide_q8",
                        "soa_q8" if self.pair_rows.is_some() && rows >= 2048 && cols >= 2048 => {
                            let k = self.pair_rows.unwrap();
                            op.kernel = if k == 4 { "rows4_q8" } else { "rows2_q8" };
                            op.groups[0] = rows.div_ceil(8 * k);
                        }
                        "soa_q8" if self.q8.is_some() => op.kernel = self.q8.unwrap(),
                        _ => continue,
                    }
                    if op.kernel.starts_with("dual_") {
                        op.groups[0] = rows.div_ceil(16);
                    }
                }
                "block_hc_mix_multi" if !wide && self.mix.is_some() => {
                    ensure!(op.groups == [256, 1, 1] && op.push.len() == 1);
                    op.kernel = self.mix.unwrap();
                }
                "planar_hc_down" if wide || self.hc => {
                    ensure!(op.groups == [33, 1, 1] && op.push.len() == 1);
                    op.kernel = if wide {
                        "prefetch_wide_hc_down"
                    } else {
                        "prefetch_hc_down"
                    };
                }
                "moe_gate_grouped" if self.triple_gate && width == 3 => {
                    ensure!(op.groups == [64, 24, 1] && op.push.len() == 1);
                    op.kernel = "iq_triple_gate";
                }
                "moe_gate_grouped" if self.four_gate && width == 4 => {
                    ensure!(op.groups == [64, 32, 1] && op.push.len() == 1);
                    op.kernel = "iq_four_gate";
                }
                "moe_gate_grouped" if self.experts && width <= 7 => {
                    ensure!(op.groups == [64, 8 * width, 1] && op.push.len() == 1);
                    op.kernel = "iq_dual_gate";
                    op.groups[0] = 32;
                }
                _ => continue,
            }
            changed += 1;
        }
        Ok(changed)
    }

    pub(super) fn restore(op: &mut Op) {
        match op.kernel {
            "prefetch_adjacent_q8" => op.kernel = "adjacent_q8",
            "prefetch_adjacent_hc_down" => op.kernel = "adjacent_hc_down",
            "rows4_q8" | "rows2_q8" => {
                op.kernel = "soa_q8";
                op.groups[0] = op.push[1].div_ceil(8);
            }
            "dual_q5" | "dual_q6" => {
                op.kernel = if op.kernel == "dual_q5" {
                    "speed_multi_q5"
                } else {
                    "speed_multi_q6"
                };
                op.groups[0] = op.push[1].div_ceil(8);
            }
            "prefetch2_q8" | "prefetch4_q8" | "prefetch_wide_q8" => op.kernel = "soa_q8",
            "prefetch_hc_down" | "prefetch_wide_hc_down" => op.kernel = "planar_hc_down",
            "twin_down" => {
                op.kernel = "speed_down_tiled";
                op.groups = [2, 256, 1];
            }
            "down_tile" => op.kernel = "speed_down_tiled",
            "down_tile_pair" => {
                op.kernel = "speed_down_tiled";
                op.groups[1] = 256;
            }
            "short_hc_mix" | "short_hc_mix_q6" => op.kernel = "block_hc_mix_multi",
            "iq_dual_gate" | "iq_strip_gate" | "iq_triple_gate" | "iq_four_gate" => {
                op.kernel = "moe_gate_grouped";
                op.groups = [64, 8 * op.push[0], 1];
            }
            _ => {}
        }
    }
}

#[test]
fn triple_only_uses_grouped_width_three() -> Result<()> {
    let mode = Short::parse("trigate")?;
    assert!(Short::parse("trigate,gate").is_err());
    assert!(Short::parse("trigate,stripgate").is_err());
    assert!(mode.apply(&mut [], false).is_err());
    let mut plan = Plan::default();
    for width in [2, 3, 4, 16] {
        plan.op(
            "moe_gate_grouped",
            [64, 8 * width, 1],
            &[Slot::NONE; 6],
            &[width],
        );
    }
    plan.op("iq_quad_gate", [64, 24, 1], &[Slot::NONE; 6], &[3]);
    let orig = plan.ops.clone();
    let both = Short::parse("trigate,fourgate")?;
    let mut all = orig.clone();
    assert_eq!(both.apply(&mut all, true)?, 2);
    assert_eq!(all[1].kernel, "iq_triple_gate");
    assert_eq!(all[2].kernel, "iq_four_gate");
    Short::restore(&mut all[2]);
    assert_eq!(all[2].kernel, "moe_gate_grouped");
    assert_eq!(all[2].groups, [64, 32, 1]);
    assert!(Short::parse("stripgate,fourgate").is_err());
    assert_eq!(mode.apply(&mut plan.ops, true)?, 1);
    assert_eq!(plan.ops[1].kernel, "iq_triple_gate");
    for (op, base) in plan.ops.iter_mut().zip(&orig) {
        Short::restore(op);
        assert_eq!(
            (op.kernel, op.groups, &op.push, &op.inputs),
            (base.kernel, base.groups, &base.push, &base.inputs)
        );
    }
    Ok(())
}

#[test]
fn down_mapping_uses_only_supported_token_counts() -> Result<()> {
    assert!(Short::parse("down2,subdown").is_err());
    let s = Short::parse("subdown")?;
    let mut p = Plan::default();
    for n in [1, 2, 3, 4, 5, 6, 7, 8, 16] {
        p.op("speed_down_tiled", [n, 256, 1], &[Slot::NONE; 7], &[]);
    }
    let orig = p.ops.clone();
    assert_eq!(s.apply(&mut p.ops, true)?, 7);
    let full = Short::parse("subdown16")?;
    assert!(Short::parse("pairtile").is_err());
    let paired = Short::parse("subdown,subdown16,pairtile")?;
    let mut test = orig.clone();
    assert_eq!(paired.apply(&mut test, true)?, 8);
    for (op, base) in test.iter_mut().zip(&orig) {
        if op.groups[0] > 1 {
            assert_eq!(op.kernel, "down_tile_pair");
            assert_eq!(op.groups[1], 128);
        }
        Short::restore(op);
        assert_eq!((op.kernel, op.groups), (base.kernel, base.groups));
    }
    let mut wide = orig.clone();
    assert_eq!(full.apply(&mut wide, true)?, 1);
    assert_eq!(wide.last().unwrap().kernel, "down_tile");
    for (op, base) in wide.iter_mut().zip(&orig) {
        Short::restore(op);
        assert_eq!((op.kernel, op.groups), (base.kernel, base.groups));
    }
    for (op, base) in p.ops.iter_mut().zip(&orig) {
        assert_eq!(op.kernel == "down_tile", (2..=8).contains(&base.groups[0]));
        Short::restore(op);
        assert_eq!((op.kernel, op.groups), (base.kernel, base.groups));
        assert_eq!(op.inputs, base.inputs);
    }
    Ok(())
}

#[test]
fn strip_gate_only_reorders_widths_three_through_seven() -> Result<()> {
    assert!(Short::parse("gate,stripgate").is_err());
    let mode = Short::parse("stripgate")?;
    assert!(mode.apply(&mut [], false).is_err());
    let mut p = Plan::default();
    let slots = [Slot(1), Slot(2), Slot::NONE, Slot(3), Slot(4), Slot(5)];
    for n in (1..=8).chain([16]) {
        p.op("moe_gate_grouped", [64, n * 8, 1], &slots, &[n]);
    }
    p.op("iq_quad_gate", [64, 24, 1], &slots, &[3]);
    let before = p.ops.clone();
    assert_eq!(mode.apply(&mut p.ops, true)?, 5);
    for (op, base) in p.ops.iter_mut().zip(&before) {
        let n = base.push[0];
        if base.kernel == "moe_gate_grouped" && (3..=7).contains(&n) {
            assert_eq!(op.kernel, "iq_strip_gate");
            assert_eq!(op.groups, [32 * n, 16, 1]);
        } else {
            assert_eq!((op.kernel, op.groups), (base.kernel, base.groups));
        }
        assert_eq!(op.push, base.push);
        assert_eq!(op.inputs, base.inputs);
        Short::restore(op);
        assert_eq!((op.kernel, op.groups), (base.kernel, base.groups));
    }
    Ok(())
}

#[test]
fn restores_exact_control_and_respects_layout() -> Result<()> {
    let mode = Short::parse("q5,q6,q8x4,hc,mix6,gate,down2,wide8,wide16")?;
    assert!(mode.apply(&mut [], false).is_err());
    assert!(Short::parse("q8x2,q8x4").is_err());
    assert!(Short::parse("rows2,rows4").is_err());
    assert!(Short::parse("unknown").is_err());
    let mut p = Plan::default();
    for n in 1..=8 {
        for name in ["speed_multi_q5", "speed_multi_q6", "soa_q8"] {
            p.op(name, [257, 1, 1], &[], &[n, 2052, 2048, 4, 2048, 2112]);
        }
        p.op("planar_hc_down", [33, 1, 1], &[], &[n]);
        p.op("block_hc_mix_multi", [256, 1, 1], &[], &[n]);
        p.op("moe_gate_grouped", [64, n * 8, 1], &[], &[n]);
        p.op("speed_down_tiled", [n, 256, 1], &[Slot::NONE; 7], &[]);
    }
    p.op("adjacent_hc_down", [66, 1, 1], &[], &[]);
    p.op(
        "adjacent_q8",
        [512, 1, 1],
        &[],
        &[16, 2048, 2048, 8, 2048, 2048],
    );
    let before = p.ops.clone();
    for (key, width) in [("rows2", 16), ("rows4", 32)] {
        let mut ops = before.clone();
        assert_eq!(Short::parse(key)?.apply(&mut ops, true)?, 3);
        for (op, base) in ops.iter_mut().zip(&before) {
            if op.kernel.starts_with("rows") {
                assert_eq!(op.groups[0], 2052u32.div_ceil(width));
            }
            Short::restore(op);
            assert_eq!((op.kernel, op.groups), (base.kernel, base.groups));
        }
    }
    assert_eq!(mode.apply(&mut p.ops, true)?, 3 + 1 + 7 + 7 + 3 + 6 + 1 + 2);
    for (op, base) in p.ops.iter_mut().zip(&before) {
        Short::restore(op);
        assert_eq!(
            (op.kernel, op.groups, &op.push),
            (base.kernel, base.groups, &base.push)
        );
    }
    Ok(())
}
