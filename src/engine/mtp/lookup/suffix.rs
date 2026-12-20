//! Per-answer suffix index. Sources are the committed token stream and
//! unverified tails from earlier neural proposals in the same answer.
use super::super::{DRAFT_CTX, MAX_ARC_DRAFT, MAX_LOOKUP, eos};
use std::collections::HashMap;

const BACK: usize = 15;

enum Occurrence {
    Context(usize),
    Draft(usize, usize),
}

struct Branch {
    seen_at: usize,
    ids: Box<[u32]>,
}

#[derive(Default)]
pub(in super::super) struct Index {
    context: Vec<u32>,
    branches: Vec<Branch>,
    // Index by the last token, then compare the preceding tokens exactly.
    ends: HashMap<u32, Vec<Occurrence>>,
    last_draft: bool,
    rejoin: bool,
    short_rejoin: bool,
    // Last confirmed end in the source and output. The source is always
    // committed text from this answer or its prompt, never another session.
    cursor: Option<(usize, usize)>,
    pending: Option<(usize, usize, bool)>,
    pub(in super::super) rejoin_proposed: usize,
    pub(in super::super) rejoin_accepted: usize,
    pub(in super::super) queries: usize,
    pub(in super::super) draft_proposed: usize,
    pub(in super::super) draft_accepted: usize,
}

impl Index {
    pub(in super::super) fn new(resident: bool) -> Option<Box<Self>> {
        (resident
            && std::env::var_os("ISKRA_SUFFIX").is_none_or(|v| v == "1")
            && std::env::var_os("ISKRA_NO_LOOKUP").is_none())
        .then(|| {
            Box::new(Self {
                rejoin: std::env::var_os("ISKRA_REJOIN").is_some_and(|v| v == "1" || v == "short"),
                short_rejoin: std::env::var_os("ISKRA_REJOIN").is_some_and(|v| v == "short"),
                ..Self::default()
            })
        })
    }

    pub(in super::super) fn branch_count(&self) -> usize {
        self.branches.len()
    }

    fn sync(&mut self, history: &[u32]) {
        if !history.starts_with(&self.context) {
            // A rewind invalidates alternative branches as well as positions.
            self.context.clear();
            self.branches.clear();
            self.ends.clear();
            self.cursor = None;
            self.pending = None;
        }
        // A position is searchable once its successor becomes known.
        for i in self.context.len().saturating_sub(1)..history.len().saturating_sub(1) {
            self.ends
                .entry(history[i])
                .or_default()
                .push(Occurrence::Context(i));
        }
        self.context
            .extend_from_slice(&history[self.context.len()..]);
    }

    pub(in super::super) fn rejected(&mut self, committed: &[u32], rejected: &[u32]) {
        if committed.len() >= DRAFT_CTX || rejected.len() < 2 {
            return;
        }
        self.sync(committed);
        if self
            .branches
            .last()
            .is_some_and(|b| b.seen_at == committed.len())
        {
            return;
        }
        let n = rejected
            .iter()
            .take(MAX_ARC_DRAFT)
            .take_while(|&&id| !eos(id))
            .count();
        if n < 2 {
            return;
        }
        let mut ids = committed[committed.len().saturating_sub(BACK)..].to_vec();
        let start = ids.len();
        ids.extend_from_slice(&rejected[..n]);
        let branch = self.branches.len();
        // The edge into rejected[0] is known to be wrong. Start at that
        // token, so its successors can only be used after a later match.
        for i in start..ids.len() - 1 {
            self.ends
                .entry(ids[i])
                .or_default()
                .push(Occurrence::Draft(branch, i));
        }
        self.branches.push(Branch {
            seen_at: committed.len(),
            ids: ids.into_boxed_slice(),
        });
    }

    pub(in super::super) fn query(
        &mut self,
        history: &[u32],
        current: u32,
        limit: usize,
    ) -> &[u32] {
        self.last_draft = false;
        self.pending = None;
        if limit == 0 || history.len() >= DRAFT_CTX || eos(current) {
            return &[];
        }
        self.sync(history);
        self.queries += 1;
        let Some(ends) = self.ends.get(&current) else {
            return &[];
        };
        let mut best = (0usize, false);
        let mut common = &[] as &[u32];
        let mut votes = 0;
        let mut recent = false;
        let mut origin = None;
        let mut nearby = None;
        for occurrence in ends.iter().rev() {
            let (source, i, age) = match *occurrence {
                Occurrence::Context(i) => (self.context.as_slice(), i, None),
                Occurrence::Draft(b, i) => {
                    let branch = &self.branches[b];
                    (branch.ids.as_ref(), i, Some(history.len() - branch.seen_at))
                }
            };
            let depth = 1 + source[..i]
                .iter()
                .rev()
                .zip(history.iter().rev())
                .take(BACK)
                .take_while(|(a, b)| a == b && !eos(**a))
                .count();
            // Longest exact suffix first, then prefer committed evidence.
            let rank = (depth, age.is_none());
            // A short edit can break a long copy. Resume on a fresh exact
            // four-token match near its previous source, even if the same
            // punctuation occurs elsewhere. Never cross a turn boundary.
            if self.rejoin
                && depth >= 4
                && age.is_none()
                && let Some((a, b)) = self.cursor
                && (b..=b + 96).contains(&history.len())
                && (a..=a + 64).contains(&i)
                && !source[a..=i].iter().any(|&t| eos(t))
            {
                let distance = (i - a).abs_diff(history.len() - b);
                let key = (depth, std::cmp::Reverse(distance), i);
                nearby = Some(nearby.map_or(key, |prev| std::cmp::max(prev, key)));
            }
            if rank < best {
                continue;
            }
            let next = &source[i + 1..];
            // A rejected neural branch is never evidence for a wide packet.
            let available = if age.is_none() {
                MAX_LOOKUP
            } else {
                MAX_ARC_DRAFT
            };
            let len = next
                .iter()
                .take(limit.min(available))
                .take_while(|&&id| !eos(id))
                .count();
            if rank > best {
                best = rank;
                origin = age.is_none().then_some(i);
                common = &next[..len];
                votes = 0;
                recent = false;
            } else {
                let shared = common
                    .iter()
                    .zip(&next[..len])
                    .take_while(|(a, b)| a == b)
                    .count();
                common = &common[..shared];
            }
            votes += 1;
            recent |= age.is_some_and(|n| n <= MAX_ARC_DRAFT);
        }
        if let Some((depth, _, i)) = nearby
            && depth >= best.0
            && (depth < 8 || common.len() < limit)
            && limit >= 4
        {
            let tail = &self.context[i + 1..];
            let n = tail.iter().take(limit).take_while(|&&id| !eos(id)).count();
            let guess = super::supported(
                &tail[..n],
                if depth >= 5 && !self.short_rejoin {
                    8
                } else {
                    depth
                },
            );
            if guess.len() >= 4 {
                self.pending = Some((i, history.len(), true));
                return guess;
            }
        }
        // Short suffixes need corroboration. A recent rejected path may
        // rejoin after one inserted token, but only try one successor then.
        let cap = match best {
            (7.., true) => limit,
            (4.., true) => best.0 - 2,
            (3, true) if votes >= 2 => 2,
            (_, true) if votes >= 3 => 1,
            (4.., false) => best.0 - 1,
            (2.., false) if recent || votes >= 2 => 2,
            (1, false) if recent && ends.len() == 1 => 1,
            _ => 0,
        };
        let candidates = super::supported(&common[..common.len().min(cap)], best.0);
        self.last_draft = !best.1 && !candidates.is_empty();
        if self.rejoin && !candidates.is_empty() {
            self.pending = origin.map(|i| (i, history.len(), false));
        }
        candidates
    }

    pub(in super::super) fn outcome(&mut self, n: usize, accepted: usize) {
        debug_assert!(accepted <= n);
        if let Some((a, b, resumed)) = self.pending.take() {
            if resumed {
                self.rejoin_proposed += n;
                self.rejoin_accepted += accepted;
            }
            if accepted >= 4 {
                self.cursor = Some((a + 1 + accepted, b + 1 + accepted));
            } else if resumed {
                self.cursor = None;
            }
        }
        if self.last_draft {
            self.draft_proposed += n;
            self.draft_accepted += accepted;
        }
        self.last_draft = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_resume_committed_copies_in_the_same_turn() {
        let mut index = Index {
            rejoin: true,
            ..Default::default()
        };
        let mut h: Vec<u32> = (10..90).chain([248046]).chain(10..18).collect();
        assert_eq!(index.query(&h, 18, 15), &h[9..24]);
        index.outcome(15, 11);
        h.extend(18..30);
        h.extend([999, 998, 997, 32, 33, 34, 35]);
        assert_eq!(index.query(&h, 36, 15), &h[27..42]);
        index.outcome(15, 0);
        assert_eq!(index.rejoin_proposed, 15);
        assert_eq!(index.rejoin_accepted, 0);
        assert!(index.cursor.is_none());
        index.cursor = Some((10, 10));
        let _ = index.query(&h[..8], 18, 15);
        assert!(index.cursor.is_none());
    }

    #[test]
    fn incremental_lookup_respects_width_and_session_boundaries() {
        let mut index = Index::default();
        let tokens = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 1, 2, 3, 4, 5, 6,
        ];
        assert!(index.query(&tokens[..7], 7, 7).is_empty());
        assert_eq!(index.query(&tokens, 7, 7), &[8, 9, 10, 11, 12, 13, 14]);
        assert_eq!(index.query(&tokens, 7, 2), &[8, 9]);
        assert!(index.query(&tokens, 7, 0).is_empty());
        assert!(Index::default().query(&tokens[14..], 7, 7).is_empty());
        assert!(index.query(&tokens[14..], 7, 7).is_empty());
    }

    #[test]
    fn rejected_edge_is_excluded_but_its_tail_can_rejoin() {
        let mut index = Index::default();
        index.rejected(&[1, 2, 3, 4], &[5, 6, 7]);
        assert!(index.query(&[1, 2, 3, 4], 4, 7).is_empty());
        assert_eq!(index.query(&[1, 2, 3, 4, 9], 5, 7), &[6]);
        index.outcome(1, 0);
        assert_eq!((index.draft_proposed, index.draft_accepted), (1, 0));
        assert_eq!(
            index.query(&[1, 2, 3, 4, 9, 5, 6, 7, 1, 2, 3, 4], 5, 7),
            &[6, 7]
        );
        index.outcome(2, 1);
        assert_eq!((index.draft_proposed, index.draft_accepted), (3, 1));
        assert!(index.query(&[1, 2], 5, 7).is_empty());
        assert_eq!(index.branch_count(), 0);
    }

    #[test]
    fn ties_stop_before_disagreement_or_eos() {
        let mut index = Index::default();
        let h = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 9, 1, 2, 3];
        assert_eq!(index.query(&h, 4, 7), &[5]);
        assert_eq!(
            index.query(&[1, 2, 3, 4, 5, 248046, 6, 1, 2, 3], 4, 7),
            &[5]
        );
        index.rejected(&[1, 2, 3, 4, 5, 248046, 6, 1, 2, 3], &[7, 248044, 9]);
        assert_eq!(index.branch_count(), 0);
    }
}
