//! Decode a *private*, unpublished snapshot during GPU setup. The normal
//! SHA-256 reader checks it before handing a candidate to the main thread.
//! Only the live graph knows the expected model/profile ID and tokens.
use super::*;
use std::{thread, time::Instant};

struct Candidate {
    id: [u8; 32],
    data: Restored,
}

impl Candidate {
    fn checked(self, id: [u8; 32], ids: &[u32]) -> Result<Restored> {
        ensure!(self.id == id, "Модель или режим кэша не совпадает");
        ensure!(
            self.data.state.toks == ids,
            "Префикс кэша не совпадает с токенами запроса"
        );
        Ok(self.data)
    }
}

fn decode(layout: &Layout, mut src: impl Read, max: usize, size: u64) -> Result<Candidate> {
    let header = bytes::<48>(&mut src)?;
    ensure!(&header[..8] == MAGIC, "Неизвестная версия кэша");
    let id: [u8; 32] = header[8..40].try_into()?;
    let n = usize::try_from(u64::from_le_bytes(header[40..].try_into()?))?;
    ensure!(
        n > 0 && n <= max.min(262144) && (n * 4 + 80) as u64 <= size,
        "Недопустимый размер префикса"
    );
    // The count can only allocate the bounded token list. Payload shapes
    // are still derived exclusively from the live GGUF.
    let mut raw = vec![0u8; n * 4];
    src.read_exact(&mut raw)?;
    let ids: Vec<u32> = raw
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let reconstructed = io::Cursor::new(header)
        .chain(io::Cursor::new(raw))
        .chain(src);
    let data = layout
        .read(reconstructed, id, &ids, false, size)?
        .context("missing snapshot")?;
    Ok(Candidate { id, data })
}

fn room(mib: u64, size: u64, budget: usize) -> bool {
    if !(2..=20).contains(&budget) || !(64 << 20..=3400 << 20).contains(&size) {
        return false;
    }
    let graph = 18496 + 208 - 416 * budget as u64;
    mib >= graph + size.div_ceil(1 << 20) + 2520
}

pub(in crate::engine) struct Pending {
    path: PathBuf,
    // Retain a read-only handle denying replacement through publication.
    _guard: File,
    worker: Option<thread::JoinHandle<Result<(Candidate, f64)>>>,
}

impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(task) = self.worker.take() {
            let _ = task.join();
        }
    }
}

impl Pending {
    pub(super) fn finish(
        mut self,
        path: &Path,
        id: [u8; 32],
        ids: &[u32],
    ) -> Result<(Restored, f64)> {
        ensure!(self.path == path, "Изменился путь к снимку");
        let (candidate, seconds) = self
            .worker
            .take()
            .context("missing restore worker")?
            .join()
            .map_err(|_| anyhow::anyhow!("restore worker failed"))??;
        Ok((candidate.checked(id, ids)?, seconds))
    }
}

impl Qwen4Exec {
    pub(crate) fn keep_pending228(&mut self, graph_doc: bool) -> bool {
        if !graph_doc {
            self.pending228 = None;
        }
        self.pending228.is_some()
    }

    pub(crate) fn has_pending228(&self) -> bool {
        self.pending228.is_some()
    }

    pub(crate) fn begin_restore228(&mut self, path: &Path) -> Result<()> {
        if !cfg!(windows)
            || !crate::device::split225()
            || self.pending228.is_some()
            || ![
                "ISKRA_REQUIRE_CACHE",
                "ISKRA_OPEN228",
                "ISKRA_DOCUMENT_GRAPH",
                "ISKRA_SPARSE_GRAPH",
            ]
            .iter()
            .all(|k| std::env::var_os(k).is_some_and(|v| v == "1"))
        {
            return Ok(());
        }
        let budget = std::env::var("ISKRA_STREAM_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let mut opt = File::options();
        opt.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            opt.share_mode(1);
        }
        let Ok(mut file) = opt.open(path) else {
            return Ok(());
        };
        let meta = file.metadata()?;
        let size = meta.len();
        if !meta.is_file() || !room(crate::device::available_mib().unwrap_or(0), size, budget) {
            return Ok(());
        }
        let max = self.max_ctx;
        // Even a short document can have a large recurrent state. Its
        // non-graph snapshot must go through the ordinary prefix reader.
        use std::io::Seek;
        let header = bytes::<48>(&mut file)?;
        let count = u64::from_le_bytes(header[40..].try_into()?);
        if count < 2064 || count > max as u64 || !count.is_multiple_of(16) {
            return Ok(());
        }
        file.rewind()?;
        let layout = Layout::new(self);
        let guard = file.try_clone()?;
        let worker = thread::Builder::new()
            .name("snapshot-io".to_owned())
            .spawn(move || {
                let t = Instant::now();
                let data = ahead227::consume(file, 2 << 20, |src| {
                    decode(&layout, BufReader::with_capacity(BUFFER, src), max, size)
                })?;
                Ok((data, t.elapsed().as_secs_f64()))
            })?;
        self.pending228 = Some(Pending {
            path: path.to_owned(),
            _guard: guard,
            worker: Some(worker),
        });
        Ok(())
    }

    pub(crate) fn take_bg_read228(&mut self) -> Option<f64> {
        self.bg_read228.take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn early_read_uses_total_memory_including_banks() {
        assert!(room(18500, 3254959888, 16));
        assert!(!room(17000, 3254959888, 16));
        assert!(!room(18500, 3254959888, 12));
        assert!(room(18500, 863809424, 12));
        assert!(!room(19000, u64::MAX, 12));
        assert!(!room(19000, 863809424, 21));
    }
    #[test]
    fn early_read_requires_digest_identity_and_complete_request() -> Result<()> {
        let layout = Layout {
            layers: vec![],
            pool: 4,
            ple_rows: 0,
            ple_limit: 0,
            width: 1,
            residual: 1,
            vocab: 4,
        };
        let state = State {
            toks: vec![2, 1],
            rope_pos: vec![[0; 3], [1; 3]],
            ..Default::default()
        };
        let mut buf = Vec::new();
        layout.write(&mut buf, [7; 32], &state, &[1.; 4], &[2.], &[3.])?;
        let read = |bytes: &[u8]| decode(&layout, bytes, 2, bytes.len() as u64);
        assert_eq!(read(&buf)?.checked([7; 32], &[2, 1])?.hidden, vec![2.]);
        assert!(read(&buf)?.checked([6; 32], &[2, 1]).is_err());
        assert!(read(&buf)?.checked([7; 32], &[1, 2]).is_err());
        assert!(read(&buf)?.checked([7; 32], &[2]).is_err());
        assert!(read(&buf[..buf.len() - 1]).is_err());
        buf.push(0);
        assert!(read(&buf).is_err());
        buf.pop();
        buf[50] ^= 1;
        assert!(read(&buf).is_err());
        buf[40..48].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(read(&buf).is_err());
        Ok(())
    }
}
