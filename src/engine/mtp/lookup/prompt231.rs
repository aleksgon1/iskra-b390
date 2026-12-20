//! Exact prompt continuations outside the neural draft's 2048-row window.
//! This is a per-answer index of immutable input positions. It owns no model
//! state or output tokens. The normal graph verifier still decides every ID.
use super::super::{DRAFT_CTX, MAX_ARC_DRAFT, MAX_LOOKUP, eos};
use std::time::Instant;

const END: u32 = u32::MAX;
const BUCKETS: usize = 1 << 16;
const MAX_VISITS: usize = 1024;

fn bucket(a: u32, b: u32) -> usize {
    let key = a.wrapping_mul(0x9e37_79b9) ^ b.wrapping_mul(0x85eb_ca6b);
    ((key ^ (key >> 16)) as usize) & (BUCKETS - 1)
}

#[derive(Default)]
pub(in super::super) struct Prompt {
    heads: Vec<u32>,
    prev: Vec<u32>,
    pub(in super::super) queries: usize,
    pub(in super::super) overflows: usize,
    pub(in super::super) rounds: usize,
    pub(in super::super) proposed: usize,
    pub(in super::super) accepted: usize,
    pub(in super::super) index_s: f64,
}

impl Prompt {
    pub(in super::super) fn new(input: &[u32]) -> Option<Self> {
        if !(DRAFT_CTX..=262144).contains(&input.len()) {
            return None;
        }
        let start = Instant::now();
        let mut heads = vec![END; BUCKETS];
        let mut prev = vec![END; input.len()];
        for i in 1..input.len() - 1 {
            let head = &mut heads[bucket(input[i - 1], input[i])];
            prev[i] = *head;
            *head = i as u32;
        }
        Some(Self {
            heads,
            prev,
            index_s: start.elapsed().as_secs_f64(),
            ..Default::default()
        })
    }

    // All positions are rechecked against committed IDs. Refuse a crowded
    // bucket rather than treating the first few matches as unanimous.
    pub(in super::super) fn query<'a>(
        &mut self,
        history: &'a [u32],
        current: u32,
        limit: usize,
        cold: bool,
    ) -> &'a [u32] {
        if history.len() < self.prev.len() || eos(current) || limit == 0 {
            return &[];
        }
        let Some(&previous) = history.last().filter(|&&id| !eos(id)) else {
            return &[];
        };
        self.queries += 1;
        let input = &history[..self.prev.len()];
        let mut next = self.heads[bucket(previous, current)];
        let mut visits = 0;
        let mut longest = 0;
        let mut common: &[u32] = &[];
        let mut votes = 0;
        while next != END {
            if visits >= MAX_VISITS {
                self.overflows += 1;
                return &[];
            }
            visits += 1;
            let i = next as usize;
            next = self.prev[i];
            if input[i - 1] != previous || input[i] != current {
                continue;
            }
            let depth = 2 + input[..i - 1]
                .iter()
                .rev()
                .zip(history[..history.len() - 1].iter().rev())
                .take(14)
                .take_while(|(a, b)| a == b && !eos(**a))
                .count();
            if depth < longest {
                continue;
            }
            let source = &input[i + 1..];
            let count = source
                .iter()
                .take(limit.min(MAX_LOOKUP))
                .take_while(|&&id| !eos(id))
                .count();
            if depth > longest {
                longest = depth;
                common = &source[..count];
                votes = 1;
            } else {
                let shared = common
                    .iter()
                    .zip(&source[..count])
                    .take_while(|(a, b)| a == b)
                    .count();
                common = &common[..shared];
                votes += 1;
            }
        }
        // A single short match is useful when there is no neural proposal.
        // With a resident draft, prefer it to an ambiguous short copy.
        let cap = match longest {
            8.. if common.len() == MAX_LOOKUP => MAX_LOOKUP,
            6.. => MAX_ARC_DRAFT,
            4.. => 5,
            3 => 3,
            2 if cold && votes == 1 => 3,
            _ => 0,
        };
        &common[..common.len().min(cap)]
    }

    pub(in super::super) fn outcome(&mut self, n: usize, accepted: usize) {
        self.rounds += 1;
        self.proposed += n;
        self.accepted += accepted;
    }

    pub(in super::super) fn metrics(&self) -> serde_json::Value {
        serde_json::json!({
            "input":self.prev.len(), "index_s":self.index_s, "queries":self.queries,
            "overflows":self.overflows,"rounds":self.rounds,"proposed":self.proposed,
            "accepted":self.accepted
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cold_copy_requires_exact_unique_pair_and_checks_the_limit() {
        let mut h = vec![8, 4, 18, 19, 20, 21, 248046];
        h.resize(8192, 90);
        h.push(8);
        let mut p = Prompt::new(&h).unwrap();
        assert_eq!(p.query(&h, 4, 6, true), [18, 19, 20]);
        assert_eq!(p.query(&h, 4, 2, true), [18, 19]);
        assert!(p.query(&h, 4, 6, false).is_empty());
        assert!(p.query(&h, 248046, 6, true).is_empty());
        assert!(p.query(&h[..10], 4, 6, true).is_empty());
        assert!(Prompt::new(&h[..128]).is_none());
        assert!(p.query(&h, 4, 0, true).is_empty());
    }
    #[test]
    fn no_guess_on_conflicting_or_unbounded_matches() {
        let mut h = vec![1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 8, 9];
        h.resize(4096, 90);
        let mut p = Prompt::new(&h).unwrap();
        assert!(p.query(&h, 90, 6, true).is_empty());
        assert_eq!(p.overflows, 1);
        h.extend([1, 2]);
        assert_eq!(p.query(&h, 3, 6, false), [4]);
        h.push(3);
        assert!(p.query(&h, 4, 6, true).is_empty());
    }
    #[test]
    fn copy_never_crosses_eos_or_creates_an_unsupported_width() {
        for n in 1..=MAX_LOOKUP {
            let mut h: Vec<u32> = (1..=8 + n as u32).collect();
            h.push(248046);
            h.resize(4096, 90);
            let mut p = Prompt::new(&h).unwrap();
            h.extend(1..8);
            let count = if n == MAX_LOOKUP {
                n
            } else {
                n.min(MAX_ARC_DRAFT)
            };
            assert_eq!(p.query(&h, 8, MAX_LOOKUP, false), &h[8..8 + count]);
        }
    }
}
