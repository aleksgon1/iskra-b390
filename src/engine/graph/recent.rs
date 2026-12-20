//! Optional per-session tail of verified target residuals for NextN. It
//! holds no draft guesses. A new prefix, import or reset drops continuity.
use super::*;
use std::collections::VecDeque;

#[derive(Default)]
pub(super) struct Recent {
    end: usize,
    rows: VecDeque<Vec<f32>>,
}

impl Recent {
    const KEEP: usize = 127;

    pub(super) fn clear(&mut self) {
        self.rows.clear();
        self.end = 0;
    }

    pub(super) fn clear_exported(&mut self) -> bool {
        let had_rows = !self.rows.is_empty();
        self.clear();
        had_rows
    }

    fn add(&mut self, start: usize, values: &[f32]) {
        if self.end != start {
            self.clear();
        }
        let mut end = start;
        for row in values.chunks_exact(8192) {
            if self.rows.len() == Self::KEEP {
                self.rows.rotate_left(1);
                self.rows.back_mut().unwrap().copy_from_slice(row);
            } else {
                self.rows.push_back(row.to_vec());
            }
            end += 1;
        }
        self.end = end;
    }

    fn suffix(&self, len: usize) -> Option<&VecDeque<Vec<f32>>> {
        (self.end == len && !self.rows.is_empty()).then_some(&self.rows)
    }
}

impl Decoder {
    pub(super) fn remember(&mut self, start: usize, keep: usize) {
        if let Some(tail) = &mut self.recent {
            let values = self.seq.state(self.states[&StateKey::Res]);
            tail.add(start, &values[..8192 * keep]);
        }
    }

    pub(in crate::engine) fn previous_residuals(&self, len: usize) -> Option<&VecDeque<Vec<f32>>> {
        if !self.enabled {
            return None;
        }
        self.recent.as_ref()?.suffix(len)
    }
}

#[test]
fn keeps_only_the_contiguous_accepted_tail() {
    let mut r = Recent::default();
    let batch: Vec<_> = (0..16)
        .flat_map(|x| std::iter::repeat_n(x as f32, 8192))
        .collect();
    for i in 0..8 {
        r.add(i * 16, &batch);
    }
    r.add(128, &batch[..3 * 8192]);
    let rows = r.suffix(131).unwrap();
    assert_eq!(rows.len(), 127);
    for (j, row) in rows.iter().enumerate() {
        assert!(row.iter().all(|&x| x == ((j + 4) % 16) as f32));
    }
    assert!(r.suffix(132).is_none());
    r.add(17, &batch[8192..16384]);
    assert_eq!(r.suffix(18).unwrap().len(), 1);
    assert!(r.suffix(131).is_none());
    r.clear();
    assert!(r.suffix(18).is_none());
}
