//! Optional counters for logical weight reads. These are not DRAM counters.
//! Count one logical copy per dense matrix per verification batch, plus the
//! union of experts across its rows at each layer. A multi-tile kernel can
//! read a matrix more than once. Cache hits may reduce real DRAM traffic.
use super::*;

const MAX_ROWS: usize = 16;
type Histogram = [u64; MAX_ROWS];

#[derive(Default)]
struct Width {
    batches: u64,
    // Index k counts experts selected by exactly k+1 rows of a single
    // layer and batch. Never group the same ID across layers or batches.
    histogram: Histogram,
}

#[derive(Default)]
pub(super) struct Traffic {
    pub calls: u64,
    rows: u64,
    selected: u64,
    distinct: u64,
    shared_with_previous: u64,
    previous: Vec<[u64; 4]>,
    by_width: Box<[Width; MAX_ROWS]>,
}

fn mask(data: &[f32], rows: usize) -> Result<([u64; 4], Histogram)> {
    // Only the eight expert IDs in even slots are read. There need not be
    // any padding after the last ID, including for a scalar graph.
    ensure!(rows <= MAX_ROWS, "invalid route trace width");
    if rows > 0 {
        ensure!(
            data.len() >= 15 && rows - 1 <= (data.len() - 15) / 64,
            "truncated route trace"
        );
    }
    let mut set = [0u64; 4];
    let mut seen = [0u16; 256];
    let mut histogram = [0; MAX_ROWS];
    for r in 0..rows {
        let bit = 1u16 << r;
        for j in 0..8 {
            let id = data[r * 64 + j * 2].to_bits() as usize;
            ensure!(id < 256, "invalid expert in route trace");
            set[id / 64] |= 1 << (id % 64);
            // A top-8 list contains no duplicate IDs. Move the expert to
            // the next bin without rescanning all 256 IDs after each layer.
            ensure!(seen[id] & bit == 0, "duplicate expert in top-8 route");
            let prior = seen[id].count_ones() as usize;
            seen[id] |= bit;
            if prior != 0 {
                histogram[prior - 1] -= 1;
            }
            histogram[prior] += 1;
        }
    }
    Ok((set, histogram))
}

// Compare the logical number of complete gate/up expert projections for
// both grouping rules on the same full batch. These are not observations
// of the selected kernel, split tiles, cache lines, or physical transfers.
fn grouping(histogram: &Histogram) -> serde_json::Value {
    let decodes = |size: usize| {
        histogram
            .iter()
            .enumerate()
            .map(|(i, &experts)| experts * (i + 1).div_ceil(size) as u64)
            .sum::<u64>()
    };
    serde_json::json!({
        "histogram":histogram,
        "pair_decodes":decodes(2),
        "quad_decodes":decodes(4)
    })
}

impl Traffic {
    fn expert_reuse(&self) -> serde_json::Value {
        let mut total = [0; MAX_ROWS];
        let mut widths = Vec::new();
        for (i, width) in self.by_width.iter().enumerate() {
            if width.batches == 0 {
                continue;
            }
            for (sum, &count) in total.iter_mut().zip(&width.histogram) {
                *sum += count;
            }
            let mut entry = grouping(&width.histogram);
            entry["n"] = (i + 1).into();
            entry["batches"] = width.batches.into();
            widths.push(entry);
        }
        let mut summary = grouping(&total);
        summary["by_width"] = widths.into();
        summary
    }
}

impl Decoder {
    pub(super) fn count_routes(&mut self, n: usize) -> Result<()> {
        let Some(counters) = &mut self.traffic else {
            return Ok(());
        };
        ensure!((1..=MAX_ROWS).contains(&n), "invalid route trace width");
        if counters.previous.is_empty() {
            counters.previous.resize(40, [0; 4]);
        }
        let width = &mut counters.by_width[n - 1];
        for il in self.first..40 {
            let (set, histogram) = mask(self.seq.state(self.states[&StateKey::Routes(il)]), n)?;
            for (sum, &count) in width.histogram.iter_mut().zip(&histogram) {
                *sum += count;
            }
            for (&bits, old) in set.iter().zip(&mut counters.previous[il]) {
                counters.distinct += u64::from(bits.count_ones());
                counters.shared_with_previous += u64::from((bits & *old).count_ones());
                *old = bits;
            }
            counters.selected += (8 * n) as u64;
        }
        width.batches += 1;
        counters.calls += 1;
        counters.rows += n as u64;
        Ok(())
    }
    pub(super) fn traffic_metrics(&self) -> Option<serde_json::Value> {
        let c = self.traffic.as_ref()?;
        let bytes_per_expert = self.expert_bytes / ((40 - self.first) as u64 * 8);
        Some(serde_json::json!({
            "batches":c.calls,"rows":c.rows,
            "expert_selections":c.selected,
            "unique_experts":c.distinct,
            "overlap_previous":c.shared_with_previous,
            "bytes_per_expert":bytes_per_expert,
            "expert_union_bytes":bytes_per_expert*c.distinct,
            "dense_once_bytes":self.dense_bytes*c.calls,
            "expert_reuse":c.expert_reuse()
        }))
    }
}

#[test]
fn mask_handles_unpadded_tail_and_overflow() {
    let data: [f32; 143] = std::array::from_fn(|j| f32::from_bits((j % 64) as u32));
    assert!(mask(&[], 0).is_ok());
    assert!(mask(&data, 3).is_ok());
    assert!(mask(&data[..142], 3).is_err());
    assert!(mask(&data[..15], 1).is_ok());
    assert!(mask(&data[..14], 1).is_err());
    assert!(mask(&data, usize::MAX).is_err());
    assert!(mask(&[0.; 15], 1).is_err());
}

#[test]
fn union_counts_ids_across_padded_rows_and_full_id_range() -> Result<()> {
    let mut a = [f32::NAN; 144];
    for row in 0..3 {
        for j in 0..8 {
            a[row * 64 + j * 2] = f32::from_bits(((row * 5 + j + 252) % 256) as u32);
        }
    }
    let (m, histogram) = mask(&a, 3)?;
    assert_eq!(m.iter().map(|b| b.count_ones()).sum::<u32>(), 18);
    assert_eq!(m[3] >> 60, 15);
    assert_eq!(histogram[..2], [12, 6]);
    assert_eq!(histogram[2..], [0; 14]);
    a[0] = f32::from_bits(256);
    assert!(mask(&a, 1).is_err());
    Ok(())
}

#[test]
fn all_multiplicities_round_up_per_expert_and_preserve_scalar_counts() -> Result<()> {
    let mut traffic = Traffic::default();
    // No padding after the last ID. A repeated expert may move between
    // ranks and cross the boundary between the two eight-row tiles.
    let mut data = [f32::NAN; 15 * 64 + 15];
    for repeat in 1..=MAX_ROWS {
        for row in 0..MAX_ROWS {
            for rank in 0..8 {
                let id = if row < repeat {
                    248 + (rank + row) % 8
                } else {
                    row * 8 + rank
                };
                data[row * 64 + rank * 2] = f32::from_bits(id as u32);
            }
        }
        let (bits, histogram) = mask(&data, MAX_ROWS)?;
        let singles = 8 * (MAX_ROWS - repeat);
        assert_eq!(bits[3] >> 56, 255);
        assert_eq!(
            bits.iter().map(|b| b.count_ones()).sum::<u32>(),
            (8 + singles) as u32
        );
        let mut expected = [0; MAX_ROWS];
        expected[0] = singles as u64;
        expected[repeat - 1] += 8;
        assert_eq!(histogram, expected);
        let metrics = grouping(&histogram);
        assert_eq!(metrics["pair_decodes"], singles + 8 * repeat.div_ceil(2));
        assert_eq!(metrics["quad_decodes"], singles + 8 * repeat.div_ceil(4));
    }
    // Two independent batches with the same high IDs must not combine
    // into a fictitious 17-row group.
    for n in [1, 16] {
        let (_, histogram) = mask(&data[..(n - 1) * 64 + 15], n)?;
        traffic.by_width[n - 1] = Width {
            batches: 1,
            histogram,
        };
    }
    let totals = traffic.expert_reuse();
    assert_eq!(totals["histogram"][0], 8);
    assert_eq!(totals["histogram"][15], 8);
    assert_eq!(totals["pair_decodes"], 72);
    assert_eq!(totals["quad_decodes"], 40);
    let by_width = totals["by_width"].as_array().unwrap();
    assert_eq!(by_width.len(), 2);
    assert_eq!(by_width[0]["n"], 1);
    assert_eq!(by_width[0]["pair_decodes"], 8);
    assert_eq!(by_width[1]["n"], 16);
    assert_eq!(by_width[1]["batches"], 1);
    assert_eq!(by_width[1]["quad_decodes"], 32);
    Ok(())
}
