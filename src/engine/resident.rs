//! One immutable document per live session. Recurrent and partial-block
//! state is mutable, so keep a copy. KV, completed index pools and positions
//! are append-only across a query. Discard just their suffix on rewind.
use super::{Qwen4Exec, State};
use crate::kv::Kv;
use anyhow::{Result, ensure};
use std::collections::VecDeque;

pub(crate) struct Bookmark {
    prefix: Vec<u32>,
    conv: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
    raw: Vec<Vec<f32>>,
    pools: Vec<usize>,
    kv: Vec<usize>,
    ple: VecDeque<Vec<f32>>,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    residual: Vec<f32>,
}

impl Bookmark {
    pub fn len(&self) -> usize {
        self.prefix.len()
    }

    pub fn capture(m: &Qwen4Exec, document: &[u32]) -> Result<Self> {
        let st = &m.st;
        ensure!(
            !st.toks.is_empty()
                && document.starts_with(&st.toks)
                && st.rope_pos.len() == st.toks.len()
                && m.rope_delta == 0
                && m.verify_rows.is_none(),
            "Граница сохранения документа не совпала с состоянием"
        );
        #[cfg(feature = "vulkan")]
        ensure!(
            !m.gpu
                .as_ref()
                .and_then(|off| off.graph.as_ref())
                .is_some_and(|g| g.enabled),
            "Граф должен экспортировать состояние до сохранения"
        );
        let kv: Vec<usize> = st.kv_k.iter().map(Kv::len).collect();
        check_lengths(st, &kv, st.toks.len())?;
        Ok(Self {
            prefix: st.toks.clone(),
            conv: st.conv.clone(),
            ssm: st.ssm.clone(),
            raw: st.idx_k.clone(),
            pools: st.idx_p.iter().map(Vec::len).collect(),
            kv,
            ple: st.ple_hist.clone(),
            logits: m.logits.clone(),
            hidden: m.hidden.clone(),
            residual: m.mtp_residual.clone(),
        })
    }

    pub fn restore(&self, m: &mut Qwen4Exec, document: &[u32]) -> Result<()> {
        ensure!(
            document.starts_with(&self.prefix)
                && m.st.toks.starts_with(&self.prefix)
                && m.rope_delta == 0,
            "Изменился префикс активного документа"
        );
        // Discard all in-flight decoder history including its most recent
        // target choice. Keep compiled programs, buffers and expert slots.
        #[cfg(feature = "vulkan")]
        {
            if let Some(gpu) = &mut m.gpu {
                gpu.reset_metrics();
            }
            m.draft_prefix = None;
        }
        self.rewind_state(&mut m.st)?;
        m.logits.clone_from(&self.logits);
        m.hidden.clone_from(&self.hidden);
        m.mtp_residual.clone_from(&self.residual);
        m.verify_rows = None;
        m.prof = [0.; 6];
        Ok(())
    }

    fn rewind_state(&self, st: &mut State) -> Result<()> {
        let n = self.len();
        ensure!(
            st.toks.starts_with(&self.prefix)
                && st.rope_pos.len() >= n
                && st.idx_p.len() == self.pools.len()
                && st
                    .idx_p
                    .iter()
                    .zip(&self.pools)
                    .all(|(v, &len)| v.len() >= len),
            "Неполное состояние документа"
        );
        check_lengths(st, &self.kv, n)?;
        st.toks.truncate(n);
        st.rope_pos.truncate(n);
        for (i, &len) in self.kv.iter().enumerate() {
            st.kv_k[i].truncate(len);
            st.kv_v[i].truncate(len);
        }
        for (v, &len) in st.idx_p.iter_mut().zip(&self.pools) {
            v.truncate(len);
        }
        st.conv.clone_from(&self.conv);
        st.ssm.clone_from(&self.ssm);
        st.idx_k.clone_from(&self.raw);
        st.ple_hist.clone_from(&self.ple);
        Ok(())
    }
}
fn check_lengths(st: &State, kv: &[usize], n: usize) -> Result<()> {
    ensure!(
        st.kv_k.len() == kv.len()
            && st.kv_v.len() == kv.len()
            && kv.iter().enumerate().all(|(i, &len)| (len == 0 || len == n)
                && st.kv_k[i].len() >= len
                && st.kv_v[i].len() >= len),
        "Недостаточно строк KV для возврата к документу"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rewind_keeps_document_pages_and_restores_partial_pool() -> Result<()> {
        let n = 127;
        let b = Bookmark {
            prefix: vec![1; n],
            conv: vec![vec![1.]],
            ssm: vec![vec![2.]],
            raw: vec![vec![3., 4., 5.]],
            pools: vec![2],
            kv: vec![n],
            ple: VecDeque::from([vec![6.]]),
            logits: vec![],
            hidden: vec![],
            residual: vec![],
        };
        let mut st = State {
            toks: vec![1; n],
            rope_pos: vec![[0; 3]; n],
            idx_p: vec![vec![7., 8.]],
            kv_k: vec![Kv::default()],
            kv_v: vec![Kv::default()],
            ..Default::default()
        };
        st.kv_k[0].synthetic_prefix(n, 0, 1.);
        st.kv_v[0].synthetic_prefix(n, 0, 1.);
        for _ in 0..3 {
            st.toks.extend([2, 3]);
            st.rope_pos.extend([[2; 3]; 2]);
            st.idx_p[0].push(12.);
            st.idx_k = vec![vec![42.]];
            st.ple_hist.push_back(vec![44.]);
            st.ssm = vec![vec![45.]];
            for _ in 0..2 {
                st.kv_k[0].push(&[1.; 512]);
                st.kv_v[0].push(&[2.; 512]);
            }
            b.rewind_state(&mut st)?;
            assert_eq!(st.kv_k[0].len(), n);
            assert_eq!(st.kv_v[0].len(), n);
            assert_eq!(st.toks, b.prefix);
            assert_eq!(st.rope_pos.len(), n);
            assert_eq!(st.idx_k, b.raw);
            assert_eq!(st.idx_p[0], vec![7., 8.]);
            assert_eq!(st.ssm, b.ssm);
            assert_eq!(st.ple_hist, b.ple);
        }
        st.toks[0] = 10;
        assert!(b.rewind_state(&mut st).is_err());
        st.toks[0] = 1;
        st.kv_v[0].truncate(n - 1);
        assert!(b.rewind_state(&mut st).is_err());
        Ok(())
    }
}
