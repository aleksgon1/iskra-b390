//! Short, context-local prompt lookup for repeated phrases in text and code.
//! Never uses another request's output. A match only provides candidates.
use super::{MAX_ARC_DRAFT, MAX_LOOKUP, eos};

mod prompt231;
mod suffix;
pub(super) use prompt231::Prompt;
pub(super) use suffix::Index;

// The exact match includes the current token. Keep the existing vetted
// threshold for a strong match. The verifier has no widths 9 through 15.
const STRONG: usize = 8;

fn supported(candidates: &[u32], depth: usize) -> &[u32] {
    if depth >= STRONG && candidates.len() == MAX_LOOKUP {
        candidates
    } else {
        &candidates[..candidates.len().min(MAX_ARC_DRAFT)]
    }
}

pub(super) fn continuation(history: &[u32], current: u32, limit: usize) -> &[u32] {
    // Require agreement on a full long continuation, even in baseline
    // mode. For shorter proposals retain the original most-recent tie break.
    if limit == MAX_LOOKUP {
        let wide = vetted(history, current, limit);
        if wide.len() == MAX_LOOKUP {
            return wide;
        }
    }
    search::<false>(history, current, limit.min(MAX_ARC_DRAFT))
}

pub(super) fn vetted(history: &[u32], current: u32, limit: usize) -> &[u32] {
    search::<true>(history, current, limit)
}

fn search<const VET: bool>(history: &[u32], current: u32, limit: usize) -> &[u32] {
    if history.len() < 5 || limit == 0 {
        return &[];
    }
    // Longest matching suffix wins. The baseline prefers the most recent
    // occurrence on ties. Auto only trusts the common continuation on ties.
    // The graph has at most 2048 tokens. A linear scan avoids a prefix index.
    let mut longest = 2;
    let mut candidate = &history[0..0];
    for i in (2..history.len() - 1).rev() {
        if history[i] != current {
            continue;
        }
        let matched = 1 + history[..i]
            .iter()
            .rev()
            .zip(history.iter().rev())
            .take(15)
            .take_while(|(x, y)| x == y)
            .count();
        if matched < longest || (!VET && matched == longest) || (VET && matched < 5) {
            continue;
        }
        let continuation = &history[i + 1..];
        let cap = if VET && matched < STRONG {
            limit.min(matched - 4)
        } else if matched < 4 {
            1
        } else {
            limit
        };
        let n = continuation
            .iter()
            .take(cap)
            .take_while(|&&t| !eos(t))
            .count();
        if VET && matched == longest {
            let shared = candidate
                .iter()
                .zip(&continuation[..n])
                .take_while(|(x, y)| x == y)
                .count();
            candidate = &candidate[..shared];
        } else if n > 0 || VET {
            longest = matched;
            candidate = &continuation[..n];
            if longest == 16 && !VET {
                break;
            }
        }
    }
    // A match spanning an end-of-turn marker is not strong evidence.
    let depth = if candidate.len() == MAX_LOOKUP
        && (eos(current) || history.iter().rev().take(STRONG - 1).any(|&id| eos(id)))
    {
        0
    } else {
        longest
    };
    supported(candidate, depth)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wide_lookup_uses_only_complete_committed_continuations() {
        for len in 7usize..=16 {
            let history: Vec<_> = (1..=8 + len as u32).chain([248046]).chain(1..8).collect();
            let expected = &history[8..8 + if len >= 15 { 15 } else { 7 }];
            assert_eq!(continuation(&history, 8, 15), expected);
            assert_eq!(vetted(&history, 8, 15), expected);
            assert_eq!(Index::default().query(&history, 8, 15), expected);
            assert_eq!(continuation(&history, 8, 7), &history[8..15]);
        }
        let weak: Vec<_> = (1..=25).chain(1..7).collect();
        let conflict: Vec<_> = (1..=25)
            .chain(1..=18)
            .chain([80, 81, 82, 83, 84])
            .chain(1..8)
            .collect();
        for (h, id) in [(&weak, 7), (&conflict, 8)] {
            assert!(continuation(h, id, 15).len() <= MAX_ARC_DRAFT);
            assert!(vetted(h, id, 15).len() <= MAX_ARC_DRAFT);
            assert!(Index::default().query(h, id, 15).len() <= MAX_ARC_DRAFT);
        }
    }

    #[test]
    fn vetted_lookup_only_keeps_supported_continuations() {
        let short = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3];
        assert!(vetted(&short, 4, 7).is_empty());
        assert_eq!(vetted(&[1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4], 5, 7), &[6]);
        let conflict = [
            1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 9, 1, 2, 3, 4, 5,
        ];
        assert_eq!(vetted(&conflict, 6, 7), &[7]);
        let long = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 1, 2, 3, 4, 5, 6, 7,
        ];
        assert_eq!(vetted(&long, 8, 7), &[9, 10, 11, 12, 13, 14, 15]);
    }
    #[test]
    fn repeated_phrases_are_local_and_stop_at_eos() {
        assert_eq!(
            continuation(&[1, 2, 3, 4, 5, 6, 7, 1, 2, 3], 4, 3),
            &[5, 6, 7]
        );
        assert_eq!(continuation(&[1, 2, 3, 4, 5, 6, 7, 1, 2, 3], 4, 1), &[5]);
        assert_eq!(
            continuation(&[1, 2, 3, 4, 5, 248046, 7, 1, 2, 3], 4, 3),
            &[5]
        );
        assert_eq!(continuation(&[1, 2, 3, 4, 5, 6, 7, 1, 2], 3, 3), &[4]);
        assert_eq!(
            continuation(&[1, 2, 3, 4, 5, 6, 7, 1, 2], 3, 0),
            &[] as &[u32]
        );
        assert_eq!(
            continuation(&[1, 2, 3, 4, 5, 6, 7, 1, 2, 3], 8, 3),
            &[] as &[u32]
        );
        assert_eq!(
            continuation(&[1, 2, 3, 4, 5, 6, 8, 2, 3, 4, 9, 1, 2, 3], 4, 3),
            &[5, 6, 8]
        );
    }
}
