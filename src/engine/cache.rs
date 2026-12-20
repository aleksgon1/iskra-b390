//! Local text-prefix snapshots. All dimensions other than the validated
//! token count come from the live model. No serialized allocation sizes.
//! SHA-256 detects damaged files. Caches contain plaintext token IDs and
//! model state and should only be used from trusted local storage.
use super::{Kv, Mixer, Qwen4Exec, State};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const MAGIC: &[u8; 8] = b"ISKRA\0\x01\0";
const BUFFER: usize = 512 * 1024;
mod ahead227;
#[cfg(feature = "vulkan")]
pub(super) mod warm228;

struct Checked<T> {
    inner: T,
    hash: Sha256,
}

impl<T> Checked<T> {
    fn new(inner: T) -> Self {
        Self {
            inner,
            hash: Sha256::new(),
        }
    }
}

impl<T: Write> Write for Checked<T> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hash.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
impl<T: Read> Read for Checked<T> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hash.update(&buf[..n]);
        Ok(n)
    }
}

impl<T: Read> Checked<T> {
    fn verify_trailer(mut self) -> Result<()> {
        let digest: [u8; 32] = self.hash.finalize().into();
        ensure!(
            bytes::<32>(&mut self.inner)? == digest,
            "Повреждённый кэш, SHA-256 не совпадает"
        );
        ensure!(
            self.inner.read(&mut [0])? == 0,
            "Лишние данные в конце кэша"
        );
        Ok(())
    }
}

fn bytes<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut buf = [0; N];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn write_floats(w: &mut impl Write, vals: &[f32], expected: usize) -> Result<()> {
    ensure!(vals.len() == expected, "Неверная длина состояния");
    let mut buf = [0u8; 8192];
    for part in vals.chunks(2048) {
        for (x, data) in part.iter().zip(buf.chunks_exact_mut(4)) {
            ensure!(x.is_finite(), "Неконечное число в состоянии");
            data.copy_from_slice(&x.to_le_bytes());
        }
        w.write_all(&buf[..part.len() * 4])?;
    }
    Ok(())
}

fn read_floats(r: &mut impl Read, len: usize) -> Result<Vec<f32>> {
    let mut vals = vec![0.; len];
    let mut buf = [0u8; 8192];
    for part in vals.chunks_mut(2048) {
        r.read_exact(&mut buf[..part.len() * 4])?;
        for (x, data) in part.iter_mut().zip(buf.chunks_exact(4)) {
            *x = f32::from_le_bytes(data.try_into().unwrap());
            ensure!(x.is_finite(), "Неконечное число в кэше");
        }
    }
    Ok(vals)
}

struct Temporary(PathBuf);
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

// Publish an already closed and synced file. Never pass REPLACE_EXISTING:
// another process may create the target while this one writes the snapshot.
#[cfg(windows)]
fn commit(source: &Path, target: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> i32;
    }
    fn wide(path: &Path) -> io::Result<Vec<u16>> {
        let mut data: Vec<_> = std::path::absolute(path)?
            .as_os_str()
            .encode_wide()
            .collect();
        if data.contains(&0) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        data.push(0);
        Ok(data)
    }
    let src = wide(source)?;
    let dst = wide(target)?;
    // SAFETY: Both buffers are NUL-terminated and live until the call returns.
    if unsafe { MoveFileExW(src.as_ptr(), dst.as_ptr(), 0) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(windows))]
fn commit(source: &Path, target: &Path) -> io::Result<()> {
    fs::hard_link(source, target)
}

fn publish(path: &Path, write: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<()> {
    ensure!(!path.try_exists()?, "Файл кэша уже существует");
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let temp = path.with_file_name(format!(".iskra-{}-{stamp}.tmp", std::process::id()));
    let file = File::create_new(&temp)?;
    let guard = Temporary(temp);
    let mut writer = BufWriter::with_capacity(BUFFER, file);
    write(&mut writer)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    drop(writer);
    commit(&guard.0, path).context("Не удалось опубликовать кэш без перезаписи")?;
    Ok(())
}

fn model_id(path: &Path, mode: &str) -> Result<[u8; 32]> {
    let files = ocak_gguf::model_files(path);
    ensure!(files.len() == 2, "Ожидаются две части GGUF");
    let mut h = Sha256::new();
    for file in files {
        let m = file.metadata()?;
        h.update(m.len().to_le_bytes());
        h.update(
            m.modified()?
                .duration_since(UNIX_EPOCH)?
                .as_nanos()
                .to_le_bytes(),
        );
    }
    h.update(mode.as_bytes());
    Ok(h.finalize().into())
}

struct LayerShape {
    conv: usize,
    ssm: usize,
    full: bool,
    idx_dim: usize,
}

struct Layout {
    layers: Vec<LayerShape>,
    pool: usize,
    ple_rows: usize,
    ple_limit: usize,
    width: usize,
    residual: usize,
    vocab: usize,
}

struct Restored {
    state: State,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    residual: Vec<f32>,
}

impl Layout {
    fn new(m: &Qwen4Exec) -> Self {
        let layers = m
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| LayerShape {
                conv: m.st.conv[i].len(),
                ssm: m.st.ssm[i].len(),
                full: matches!(l.mixer, Mixer::Full { .. }),
                idx_dim: if matches!(l.mixer, Mixer::Full { idx: Some(_), .. }) {
                    m.idx_dim
                } else {
                    0
                },
            })
            .collect();
        Self {
            layers,
            pool: m.kpool.max(1),
            ple_rows: m.layers.iter().filter(|l| l.ple.is_some()).count(),
            ple_limit: m
                .ple_hash
                .as_ref()
                .map_or(0, |h| (h.conv_kernel - 1) * h.ngram),
            width: m.n_embd,
            residual: m.n_embd * m.hc,
            vocab: m.output.rows(),
        }
    }

    fn sizes(&self, n: usize, l: &LayerShape) -> (usize, usize, usize) {
        // The just-completed raw block is retained until the first key
        // belonging to the next block replaces it.
        let raw = (1 + (n - 1) % self.pool) * l.idx_dim;
        let pooled = (n / self.pool) * l.idx_dim;
        (raw, pooled, if l.full { n } else { 0 })
    }

    fn write(
        &self,
        out: impl Write,
        id: [u8; 32],
        st: &State,
        logits: &[f32],
        hidden: &[f32],
        residual: &[f32],
    ) -> Result<()> {
        let n = st.toks.len();
        ensure!(
            n > 0
                && st.rope_pos.len() == n
                && st
                    .rope_pos
                    .iter()
                    .enumerate()
                    .all(|(i, &p)| p == [i as i32; 3]),
            "Кэш поддерживает только непустой текстовый префикс"
        );
        let mut w = Checked::new(out);
        w.write_all(MAGIC)?;
        w.write_all(&id)?;
        w.write_all(&(n as u64).to_le_bytes())?;
        for &t in &st.toks {
            w.write_all(&t.to_le_bytes())?;
        }
        write_floats(&mut w, logits, self.vocab)?;
        write_floats(&mut w, hidden, self.width)?;
        write_floats(&mut w, residual, self.residual)?;
        ensure!(
            st.ple_hist.len() == self.ple_limit.min(n * self.ple_rows),
            "Неверная история PLE"
        );
        for row in &st.ple_hist {
            write_floats(&mut w, row, self.residual)?;
        }
        for (i, l) in self.layers.iter().enumerate() {
            let (raw, pool, rows) = self.sizes(n, l);
            write_floats(&mut w, &st.conv[i], l.conv)?;
            write_floats(&mut w, &st.ssm[i], l.ssm)?;
            write_floats(&mut w, &st.idx_k[i], raw)?;
            write_floats(&mut w, &st.idx_p[i], pool)?;
            st.kv_k[i].write_pages(&mut w, rows)?;
            st.kv_v[i].write_pages(&mut w, rows)?;
        }
        w.inner.write_all(&w.hash.finalize())?;
        Ok(())
    }

    fn read(
        &self,
        input: impl Read,
        id: [u8; 32],
        ids: &[u32],
        skip_wrong_mode: bool,
        file_len: u64,
    ) -> Result<Option<Restored>> {
        let mut r = Checked::new(input);
        ensure!(&bytes::<8>(&mut r)? == MAGIC, "Неизвестная версия кэша");
        if bytes::<32>(&mut r)? != id {
            ensure!(skip_wrong_mode, "Модель или режим кэша не совпадает");
            // The mode and model share one ID. Never interpret a foreign
            // layout using local dimensions. Hash the remaining payload in
            // bounded chunks, excluding the final SHA-256 from its own hash.
            let payload = file_len
                .checked_sub(MAGIC.len() as u64 + 32 + 32)
                .filter(|&n| n >= 8 + 4) // token count and at least one token
                .context("Слишком короткий файл кэша")?;
            let copied = io::copy(&mut (&mut r).take(payload), &mut io::sink())?;
            ensure!(copied == payload, "Неожиданный конец файла кэша");
            r.verify_trailer()?;
            return Ok(None);
        }
        let n = usize::try_from(u64::from_le_bytes(bytes(&mut r)?))?;
        ensure!(
            n > 0 && n <= ids.len(),
            "Длина префикса не соответствует запросу"
        );
        for &t in &ids[..n] {
            ensure!(
                u32::from_le_bytes(bytes(&mut r)?) == t && (t as usize) < self.vocab,
                "Префикс кэша не совпадает с токенами запроса"
            );
        }
        let logits = read_floats(&mut r, self.vocab)?;
        let hidden = read_floats(&mut r, self.width)?;
        let residual = read_floats(&mut r, self.residual)?;
        let mut state = State {
            toks: ids[..n].to_vec(),
            rope_pos: (0..n).map(|i| [i as i32; 3]).collect(),
            ..Default::default()
        };
        for _ in 0..self.ple_limit.min(n * self.ple_rows) {
            state
                .ple_hist
                .push_back(read_floats(&mut r, self.residual)?);
        }
        for l in &self.layers {
            let (raw, pool, rows) = self.sizes(n, l);
            state.conv.push(read_floats(&mut r, l.conv)?);
            state.ssm.push(read_floats(&mut r, l.ssm)?);
            state.idx_k.push(read_floats(&mut r, raw)?);
            state.idx_p.push(read_floats(&mut r, pool)?);
            state.kv_k.push(Kv::read_pages(&mut r, rows)?);
            state.kv_v.push(Kv::read_pages(&mut r, rows)?);
        }
        r.verify_trailer()?;
        Ok(Some(Restored {
            state,
            logits,
            hidden,
            residual,
        }))
    }
}

// Graph snapshots deliberately cannot alias ordinary CPU/layer-major
// prefill, or a different document cut. Keep the existing on-disk layout.
#[cfg(feature = "vulkan")]
fn graph_mode(mode: &str, rows: usize, streamed: usize) -> String {
    // The writer always uses the live decoder's placement. A read-only
    // g224 import reconstructs exactly one explicitly named historic key.
    if streamed == 0 {
        return format!("arc-qsa-document-v1;rows={rows};{mode}");
    }
    format!(
        "arc-qsa-stream-document-v1;first={streamed};resident={};slots=128;rows={rows};{mode}",
        40 - streamed
    )
}

#[cfg(feature = "vulkan")]
fn live_mode225(mode: &str, rows: usize, count: usize, split: bool) -> Result<String> {
    if !split {
        ensure!(count <= 20);
        return Ok(graph_mode(mode, rows, count));
    }
    let layers = crate::device::split_ids225(count).context("invalid split snapshot placement")?;
    Ok(format!(
        "arc-qsa-banks-document-v1;layers={layers:?};resident={};slots_per_layer=128;rows={rows};{mode}",
        40 - count
    ))
}

#[cfg(feature = "vulkan")]
fn restore_source224(raw: Option<&str>, enabled: bool, required: bool) -> Result<Option<usize>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    ensure!(
        enabled && required,
        "ISKRA_RESTORE224 requires ISKRA_LONG224=1 and ISKRA_REQUIRE_CACHE=1"
    );
    Ok(Some(match raw {
        "0" => 0,
        "8" => 8,
        _ => anyhow::bail!("ISKRA_RESTORE224 expects 0 (g155) or 8 (g160)"),
    }))
}

// Only placement differs. Preserve the version, graph configuration,
// kernel identity, Q8 option, and every tuning flag byte-for-byte. Reject
// unknown identity formats rather than guessing a legacy digest.
#[cfg(feature = "vulkan")]
fn imported_mode224(
    mode: &str,
    rows: usize,
    live: usize,
    source: usize,
    split: bool,
) -> Result<String> {
    ensure!(matches!(source, 0 | 8));
    let budget = if split {
        ensure!(
            crate::device::split_ids225(live).is_some(),
            "invalid g225 physical layer count"
        );
        live.div_ceil(2)
    } else {
        ensure!((2..=20).contains(&live));
        live
    };
    ensure!(mode.starts_with("g155-b390-chat-tile16-threads"));
    let suffix = format!("|ISKRA_STREAM_LAYERS=Some(\"{budget}\")");
    let trimmed = mode
        .strip_suffix(&suffix)
        .context("unexpected live stream setting")?;
    let (base, flags) = trimmed.split_once('|').context("missing document tuning")?;
    ensure!(!flags.contains("ISKRA_STREAM_LAYERS="));
    let (head, q8) = base
        .split_once("-graphtrue-q8")
        .context("unexpected graph setting")?;
    // Qwen4-35B-A3B UD-IQ4_XS has 18,496 MiB of resident weights and
    // each complete three-matrix expert layer occupies exactly 416 MiB.
    let layout = |n: usize| format!("-{}-{}", 18496 - 416 * n, 40 - n);
    let stem = head
        .strip_suffix(&layout(live))
        .context("unexpected live weights or layer count")?;
    let setting = if source == 0 { None } else { Some("8") };
    let old = format!(
        "{stem}{}-graphtrue-q8{q8}|{flags}|ISKRA_STREAM_LAYERS={setting:?}",
        layout(source)
    );
    Ok(graph_mode(&old, rows, source))
}

#[cfg(feature = "vulkan")]
fn graph_placement(gpu: &serde_json::Value, streamed: usize, split: bool) -> bool {
    let graph = &gpu["graph"];
    let sparse = &graph["sparse"];
    let stream = &graph["expert_stream"];
    if gpu["failed"] != false
        || gpu["prefix_retired"] != false
        || graph["layers"] != 40
        || !sparse.is_object()
    {
        return false;
    }
    if streamed == 0 {
        return !split && gpu["moe_layers"] == 40 && stream.is_null();
    }
    let pool = if split {
        let Some(ids) = crate::device::split_ids225(streamed) else {
            return false;
        };
        if stream["placement225"] != serde_json::json!(ids) {
            return false;
        }
        208 * streamed
    } else {
        if streamed > 20 || !stream["placement225"].is_null() {
            return false;
        }
        208
    };
    (2..=crate::device::LONG_STREAM_MAX).contains(&streamed)
        && gpu["moe_layers"] == (40 - streamed) as u64
        && graph["iq_aligned"] == false
        && sparse["tuned"]["active"] == true
        && sparse["segments"] == 11
        && stream["sparse"] == true
        && stream["layers"] == streamed as u64
        && stream["slots"] == 128
        && stream["pool_mib"] == pool as u64
        && stream["saved_weight_mib"] == (416 * streamed - pool) as u64
        && stream["segment_layers"].as_array().is_some_and(|segments| {
            segments.len() == 11
                && segments
                    .iter()
                    .try_fold(0u64, |n, v| n.checked_add(v.as_u64()?))
                    == Some(streamed as u64)
        })
}

// All 16-row batches must have routed exactly eight ranks per row for
// every streamed layer. Physical slot hits include duplicate routes and
// are valid even if the arena is still warm from an earlier session.
#[cfg(feature = "vulkan")]
fn graph_stream_counters(graph: &serde_json::Value, n: usize, rows: usize) -> bool {
    (n == 0 || rows.is_multiple_of(16)) && stream_calls_match(graph, n, rows, rows / 16)
}

#[cfg(feature = "vulkan")]
fn stream_calls_match(graph: &serde_json::Value, n: usize, rows: usize, calls: usize) -> bool {
    if n == 0 {
        return graph["expert_stream"].is_null();
    }
    if !(2..=crate::device::sparse_stream_limit()).contains(&n) {
        return false;
    }
    let stream = &graph["expert_stream"];
    let Some(routes) = (rows as u64).checked_mul(8) else {
        return false;
    };
    let Some(total) = routes.checked_mul(n as u64) else {
        return false;
    };
    let exact = |name: &str, expected: u64| {
        stream[name]
            .as_array()
            .is_some_and(|v| v.len() == n && v.iter().all(|value| *value == expected))
    };
    let Some(per_layer) = stream["layer_misses"].as_array() else {
        return false;
    };
    if per_layer.len() != n
        || !per_layer
            .iter()
            .all(|v| v.as_u64().is_some_and(|m| m <= routes))
    {
        return false;
    }
    let misses: u64 = per_layer.iter().filter_map(|v| v.as_u64()).sum();
    exact("layer_calls", calls as u64)
        && exact("layer_routes", routes)
        && stream["misses"] == misses
        && stream["hits"] == total - misses
        && misses
            .checked_mul(13 << 17)
            .is_some_and(|b| stream["copy_bytes"] == b)
        && graph["sparse"]["tuned"]["prompt_calls"][15] == (rows.saturating_sub(2048) / 16) as u64
}

// graph_input emits full batches of 16, then splits a 9..15 tail as
// 8 + remainder. A single final row goes through the scalar program.
#[cfg(feature = "vulkan")]
fn dense_shape230(rows: usize) -> (usize, usize) {
    let full = rows / 16;
    match rows % 16 {
        0 => (full, 16),
        n @ 1..=8 => (full + 1, n),
        n => (full + 2, n - 8),
    }
}

#[cfg(all(test, feature = "vulkan"))]
#[test]
fn dense_tail_matches_prompt_schedule() {
    for rows in 16..2048 {
        let mut left = rows;
        let (mut calls, mut last) = (0, 0);
        while left != 0 {
            let n = left.min(16);
            last = if (9..16).contains(&n) { 8 } else { n };
            left -= last;
            calls += 1;
        }
        assert_eq!(dense_shape230(rows), (calls, last));
    }
}

#[cfg(feature = "vulkan")]
fn graph_range(rows: usize, end: usize, max: usize) -> bool {
    rows > 2048 && rows.is_multiple_of(16) && rows <= end && end <= max
}

#[cfg(feature = "vulkan")]
fn graph_snapshot_complete(graph: &serde_json::Value, rows: usize) -> bool {
    if !graph_range(rows, rows, rows) {
        return false;
    }
    let sparse = &graph["sparse"];
    let remaining = rows - 2048;
    // The prefix-only program deliberately leaves logits stale. Require
    // one terminal full projection when the optimization was available.
    let skipped = if sparse["prefix16"].is_u64() {
        remaining / 16 - 1
    } else {
        0
    };
    graph["prompt_batch_calls"][15] == rows as u64 / 16
        && sparse["prompt_rows"] == remaining as u64
        && sparse["skipped_heads"] == skipped as u64
        && sparse["passes"] == 0
}

// The new State is private until its checksum has been verified. During
// the read its SSM, convolution history and outputs coexist with the empty
// live session. Keep the same OS floor and 4096-row margin as sparse.rs,
// without counting the prefix a second time after loading it.
#[cfg(feature = "vulkan")]
fn graph_read_mib(rows: usize, end: usize, loaded: bool) -> u64 {
    let pending = if loaded {
        end.saturating_sub(rows)
    } else {
        end
    };
    let growth = (pending as u64).saturating_add(4096).saturating_mul(12160);
    // 60 MiB SSM, <3 MiB conv, <5 MiB host outputs, PLE and page slack.
    let staging = if loaded {
        0
    } else {
        (68 << 20) + (rows as u64).saturating_mul(16)
    };
    1536 + growth.saturating_add(staging).div_ceil(1 << 20)
}

impl Qwen4Exec {
    /// Some(0) permits creating a missing snapshot. None preserves a valid
    /// snapshot from another placement without importing or replacing it.
    pub fn restore_prefix(
        &mut self,
        path: &Path,
        ids: &[u32],
        mode: &str,
        skip_wrong_mode: bool,
    ) -> Result<Option<usize>> {
        ensure!(
            std::env::var_os("ISKRA_RESTORE224").is_none(),
            "g224 imports require a document graph"
        );
        self.restore_checked(path, ids, mode, skip_wrong_mode, None)
    }

    fn restore_checked(
        &mut self,
        path: &Path,
        ids: &[u32],
        mode: &str,
        skip_wrong_mode: bool,
        _graph_end: Option<usize>,
    ) -> Result<Option<usize>> {
        #[cfg(feature = "vulkan")]
        if let Some(end) = _graph_end
            && let Some(pending) = self.pending228.take()
        {
            ensure!(ids.len() <= self.max_ctx && self.rope_delta == 0 && self.history().is_empty());
            let (data, seconds) = pending.finish(path, model_id(&self.g.path, mode)?, ids)?;
            // The candidate already owns all restored pages. Only space for
            // not-yet-evaluated rows must be charged at this point.
            if !self.keep_sparse(end.saturating_sub(ids.len()))
                || crate::device::available_mib()
                    .is_none_or(|free| free < graph_read_mib(ids.len(), end, true))
            {
                return Ok(None);
            }
            self.bg_read228 = Some(seconds);
            eprintln!("Снимок прочитан параллельно с подготовкой Arc за {seconds:.3} с");
            return self.publish_restored(data);
        }
        let file = match File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Some(0)),
            Err(e) => return Err(e.into()),
        };
        let metadata = file.metadata()?;
        ensure!(metadata.is_file(), "Кэш должен быть обычным файлом");
        ensure!(
            ids.len() <= self.max_ctx && self.rope_delta == 0,
            "Несовместимый контекст"
        );
        #[cfg(feature = "vulkan")]
        if let Some(end) = _graph_end
            && (!self.keep_sparse(end)
                || crate::device::available_mib()
                    .is_none_or(|free| free < graph_read_mib(ids.len(), end, false)))
        {
            return Ok(None);
        }
        let layout = Layout::new(self);
        let id = model_id(&self.g.path, mode)?;
        let decoded = if metadata.len() >= 64 << 20
            && std::env::var_os("ISKRA_AHEAD227").is_some_and(|s| s == "1")
        {
            ahead227::consume(file, 2 << 20, |stream| {
                layout.read(
                    BufReader::with_capacity(BUFFER, stream),
                    id,
                    ids,
                    skip_wrong_mode,
                    metadata.len(),
                )
            })
        } else {
            layout.read(
                BufReader::with_capacity(BUFFER, file),
                id,
                ids,
                skip_wrong_mode,
                metadata.len(),
            )
        };
        let Some(data) = decoded.context("Не удалось восстановить кэш префикса")?
        else {
            return Ok(None);
        };
        #[cfg(feature = "vulkan")]
        if let Some(end) = _graph_end {
            ensure!(data.state.toks == ids, "Неполный графовый префикс в кэше");
            if crate::device::available_mib()
                .is_none_or(|free| free < graph_read_mib(ids.len(), end, true))
            {
                return Ok(None);
            }
        }
        self.publish_restored(data)
    }

    fn publish_restored(&mut self, data: Restored) -> Result<Option<usize>> {
        // Publish in-memory state only after checking the entire trailer.
        #[cfg(feature = "vulkan")]
        {
            self.draft_prefix = None;
            if let Some(gpu) = &mut self.gpu {
                gpu.reset_metrics();
            }
        }
        self.st = data.state;
        self.hidden = data.hidden;
        self.logits = data.logits;
        self.mtp_residual = data.residual;
        self.verify_rows = None;
        self.prof = [0.; 6];
        Ok(Some(self.st.toks.len()))
    }

    #[cfg(feature = "vulkan")]
    fn snapshot_graph(&self) -> Option<(serde_json::Value, usize)> {
        let off = self.gpu.as_ref()?;
        let graph = off.graph.as_ref()?;
        if graph.enabled
            || graph.first != 0
            || graph.max_n != 16
            || off.retired
            || off.suffix_start() != 0
        {
            return None;
        }
        let mut gpu = off.metrics();
        if off.stream_layers > crate::device::sparse_stream_limit() {
            return None;
        }
        graph_placement(&gpu, off.stream_layers, crate::device::split225())
            .then(|| (gpu["graph"].take(), off.stream_layers))
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn dense_cache_mode230(&self, rows: usize, mode: &str) -> Option<String> {
        let (_, layers) = self.snapshot_graph()?;
        let banks = crate::device::split225();
        Some(format!(
            "arc-dense-v1;rows={rows};stream={layers};banks={banks};{mode}"
        ))
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn validate_dense230(&mut self, ids: &[u32]) -> Result<()> {
        let rows = ids.len();
        let (calls, last) = dense_shape230(rows);
        let (graph, streamed) = self
            .snapshot_graph()
            .context("Нет полного графа для снимка")?;
        ensure!(
            (16..2048).contains(&rows)
                && self.history() == ids
                && graph["prompt_batch_calls"][15] == (rows / 16) as u64
                && stream_calls_match(&graph, streamed, rows, calls),
            "Неполный ввод документа через граф Arc"
        );
        let decoder = self
            .gpu
            .as_mut()
            .and_then(|off| off.graph.as_mut())
            .context("Нет графа Arc")?;
        ensure!(
            decoder.exported_row_matches(last, &self.hidden, &self.logits, &self.mtp_residual),
            "Неполное состояние графа для кэша документа"
        );
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    pub fn restore_graph_prefix(
        &mut self,
        path: &Path,
        expected_ids: &[u32],
        mode: &str,
        prompt_len: usize,
    ) -> Result<Option<usize>> {
        let raw = std::env::var_os("ISKRA_RESTORE224");
        let source = restore_source224(
            raw.as_ref()
                .map(|v| v.to_str().context("invalid ISKRA_RESTORE224"))
                .transpose()?,
            crate::device::long224(),
            std::env::var_os("ISKRA_REQUIRE_CACHE").is_some_and(|s| s == "1"),
        )?;
        let rows = expected_ids.len();
        ensure!(
            graph_range(rows, prompt_len, self.max_ctx)
                && self.history().is_empty()
                && self.verify_rows.is_none()
                && self.rope_delta == 0,
            "Несовместимый графовый префикс"
        );
        let Some((graph, streamed)) = self.snapshot_graph() else {
            return Ok(None);
        };
        if !graph_stream_counters(&graph, streamed, 0) {
            return Ok(None);
        }
        let identity = match source {
            Some(n) => imported_mode224(mode, rows, streamed, n, crate::device::split225())?,
            None => live_mode225(mode, rows, streamed, crate::device::split225())?,
        };
        // Next sparse submission imports SSM, Conv and the nine PLE rows.
        // KV and the QSA index stay on the host, with no Q8 re-encoding.
        let restored = self.restore_checked(
            path,
            expected_ids,
            &identity,
            source.is_none(),
            Some(prompt_len),
        )?;
        if let Some(n) = source {
            ensure!(
                restored == Some(rows),
                "g224 requires the complete existing graph snapshot and sufficient RAM"
            );
            eprintln!(
                "g224 · restored {rows} positions from stream={n} with live stream={streamed}"
            );
        }
        Ok(restored)
    }

    #[cfg(feature = "vulkan")]
    pub fn save_graph_prefix(
        &mut self,
        path: &Path,
        mode: &str,
        expected_ids: &[u32],
    ) -> Result<bool> {
        let rows = expected_ids.len();
        ensure!(
            graph_range(rows, rows, self.max_ctx),
            "Некорректная граница документа"
        );
        let Some((graph, streamed)) = self.snapshot_graph() else {
            return Ok(false);
        };
        if self.history() != expected_ids
            || !graph_snapshot_complete(&graph, rows)
            || !graph_stream_counters(&graph, streamed, rows)
        {
            return Ok(false);
        }
        let decoder = self
            .gpu
            .as_mut()
            .and_then(|off| off.graph.as_mut())
            .context("Нет графа Arc")?;
        ensure!(
            self.hidden.len() == self.n_embd
                && self.logits.len() == self.output.rows()
                && self.mtp_residual.len() == self.n_embd * self.hc
                && decoder.cache_row_matches(&self.hidden, &self.logits, &self.mtp_residual),
            "Состояние хоста не совпадает с последней строкой графа Arc"
        );
        self.save_prefix(
            path,
            &live_mode225(mode, rows, streamed, crate::device::split225())?,
        )?;
        Ok(true)
    }

    pub fn save_prefix(&self, path: &Path, mode: &str) -> Result<()> {
        ensure!(
            std::env::var_os("ISKRA_RESTORE224").is_none(),
            "g224 snapshot imports are read-only"
        );
        ensure!(
            self.verify_rows.is_none() && self.rope_delta == 0,
            "Не завершён текстовый префикс"
        );
        let id = model_id(&self.g.path, mode)?;
        publish(path, |writer| {
            Layout::new(self).write(
                writer,
                id,
                &self.st,
                &self.logits,
                &self.hidden,
                &self.mtp_residual,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "vulkan")]
    #[test]
    fn g225_split_snapshots_check_physical_layers_and_legacy_import_identity() -> Result<()> {
        let rows = 65488;
        let mode = |weights: usize, resident: usize, setting: Option<&str>| {
            format!(
                "g155-b390-chat-tile16-threads12-0.5.10-dev-chunk64-gputrue-simd16-xmxtrue-{weights}-{resident}-graphtrue-q8None|ISKRA_TUNED=Some(\"on\")|ISKRA_STREAM_LAYERS={setting:?}"
            )
        };
        for n in 2usize..=20 {
            let count = 2 * n - 1;
            let layout = crate::device::split_ids225(count).unwrap();
            let current = mode(18496 - 416 * count, 40 - count, Some(&n.to_string()));
            let snapshot = live_mode225(&current, rows, count, true)?;
            assert_ne!(snapshot, graph_mode(&current, rows, count));
            assert_ne!(snapshot, graph_mode(&current, rows, n));
            assert_eq!(
                imported_mode224(&current, rows, count, 0, true)?,
                graph_mode(&mode(18496, 40, None), rows, 0)
            );
            assert_eq!(
                imported_mode224(&current, rows, count, 8, true)?,
                graph_mode(&mode(15168, 32, Some("8")), rows, 8)
            );
            assert!(imported_mode224(&current, rows, count, 0, false).is_err());
            assert!(imported_mode224(&current, rows, count - 1, 0, true).is_err());
            assert!(
                imported_mode224(
                    &mode(18496 - 416 * n, 40 - n, Some(&n.to_string())),
                    rows,
                    count,
                    8,
                    true
                )
                .is_err()
            );
            let mut segments = [0usize; 11];
            for &l in &layout {
                segments[(l + 1) / 4] += 1;
            }
            let gpu = serde_json::json!({
                "failed":false,"prefix_retired":false,"moe_layers":40-count,
                "graph":{"layers":40,"iq_aligned":false,"sparse":{"segments":11,"tuned":{"active":true}},
                  "expert_stream":{"layers":count,"slots":128,"pool_mib":208*count,
                    "sparse":true,"saved_weight_mib":208*count,"placement225":layout,"segment_layers":segments}}
            });
            assert!(graph_placement(&gpu, count, true));
            assert!(!graph_placement(&gpu, count, false));
            for key in [
                "placement225",
                "pool_mib",
                "saved_weight_mib",
                "segment_layers",
            ] {
                let mut bad = gpu.clone();
                bad["graph"]["expert_stream"][key] = serde_json::Value::Null;
                assert!(!graph_placement(&bad, count, true));
            }
            let mut bad = gpu.clone();
            bad["graph"]["expert_stream"]["placement225"]
                .as_array_mut()
                .unwrap()
                .swap(0, 1);
            assert!(!graph_placement(&bad, count, true));
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn long224_import_requires_two_explicit_flags_and_one_known_source() {
        assert_eq!(restore_source224(None, true, true).unwrap(), None);
        for (raw, n) in [("0", 0), ("8", 8)] {
            assert_eq!(restore_source224(Some(raw), true, true).unwrap(), Some(n));
            assert!(restore_source224(Some(raw), false, true).is_err());
            assert!(restore_source224(Some(raw), true, false).is_err());
        }
        for invalid in ["", "1", "08", " 8", "20", "auto"] {
            assert!(restore_source224(Some(invalid), true, true).is_err());
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn long224_import_preserves_identity_except_physical_expert_placement() -> Result<()> {
        let imported_mode224 = |mode: &str, rows, live, source| {
            super::imported_mode224(mode, rows, live, source, false)
        };
        let live = concat!(
            "g155-b390-chat-tile16-threads12-0.5.10-dev-chunk64-gpu0-simd16-xmxtrue",
            "-10176-20-graphtrue-q8None|ISKRA_TUNED=Some(\"on\")",
            "|ISKRA_SHADER_DIR=Some(\"modules-sha256-A\")|ISKRA_STREAM_LAYERS=Some(\"20\")"
        );
        for (source, rows, layout, setting) in [
            (8, 262064, "15168-32", "Some(\"8\")"),
            (0, 65488, "18496-40", "None"),
        ] {
            let legacy = live
                .replace("10176-20", layout)
                .replace("Some(\"20\")", setting);
            let key = imported_mode224(live, rows, 20, source)?;
            assert_eq!(key, graph_mode(&legacy, rows, source));
            assert_ne!(key, graph_mode(live, rows, 20));
            assert_ne!(key, imported_mode224(live, rows - 16, 20, source)?);
            for change in [
                live.replace("sha256-A", "sha256-B"),
                live.replace("threads12", "threads8"),
                live.replace("on", "off"),
            ] {
                assert_ne!(key, imported_mode224(&change, rows, 20, source)?);
            }
        }
        for bad in [
            live.replace("10176", "10175"),
            live.replace("20-graph", "19-graph"),
            live.replace("Some(\"20\")", "None"),
            live.replace("-graphtrue", "-graphfalse"),
        ] {
            assert!(imported_mode224(&bad, 65488, 20, 0).is_err());
        }
        assert!(imported_mode224(live, 65488, 20, 9).is_err());
        assert!(imported_mode224(live, 65488, 19, 8).is_err());
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn graph_cache_requires_complete_terminal_head_and_16_row_cut() {
        for n in [2064usize, 2080, 65536, 262128] {
            assert!(graph_range(n, n + 1, 262144));
            assert!(!graph_range(n, n - 1, 262144));
            assert!(!graph_range(n, n + 1, n));
            assert_ne!(graph_mode("target", n, 0), graph_mode("target", n + 16, 0));
            assert_ne!(graph_mode("target", n, 0), graph_mode("other", n, 0));
            for skip in [false, true] {
                let mut calls = [0; 16];
                calls[15] = n / 16;
                let omitted = if skip { (n - 2048) / 16 - 1 } else { 0 };
                let mut graph = serde_json::json!({
                    "prompt_batch_calls":calls,
                    "sparse":{"prefix16":skip.then_some(128), "prompt_rows":n-2048,
                              "passes":0, "skipped_heads":omitted}
                });
                assert!(graph_snapshot_complete(&graph, n));
                graph["sparse"]["skipped_heads"] = (omitted + 1).into();
                assert!(!graph_snapshot_complete(&graph, n));
                graph["sparse"]["skipped_heads"] = omitted.into();
                graph["sparse"]["prompt_rows"] = (n - 2048 - 16).into();
                assert!(!graph_snapshot_complete(&graph, n));
                graph["sparse"]["prompt_rows"] = (n - 2048).into();
                graph["prompt_batch_calls"][15] = (n / 16 - 1).into();
                assert!(!graph_snapshot_complete(&graph, n));
            }
        }
        for n in [0, 2048, 2063, 2065, 65535] {
            assert!(!graph_range(n, 65536, 262144));
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn graph_cache_requires_full_coverage_and_keys_the_actual_stream_placement() {
        let graph_placement = |gpu: &serde_json::Value, n| super::graph_placement(gpu, n, false);
        let mut modes = std::collections::HashSet::new();
        let rows = 65536;
        let resident = serde_json::json!({
            "failed":false, "prefix_retired":false, "moe_layers":40,
            "graph":{"layers":40,"sparse":{}, "expert_stream":null}
        });
        assert!(graph_placement(&resident, 0));
        assert!(graph_stream_counters(&resident["graph"], 0, rows));
        assert_eq!(
            graph_mode("base", rows, 0),
            "arc-qsa-document-v1;rows=65536;base"
        );
        modes.insert(graph_mode("base", rows, 0));
        for n in 2..=crate::device::sparse_stream_limit().min(20) {
            assert!(modes.insert(graph_mode("base", rows, n)));
            assert_ne!(
                graph_mode("base", rows, n),
                graph_mode("base", rows + 16, n)
            );
            assert!(!graph_placement(&resident, n));
            let mut gpu = resident.clone();
            gpu["moe_layers"] = (40 - n).into();
            let graph = &mut gpu["graph"];
            graph["iq_aligned"] = false.into();
            graph["sparse"] = serde_json::json!({
                "tuned":{"active":true,"prompt_calls":vec![0u64;16]}, "segments":11
            });
            graph["expert_stream"] = serde_json::json!({
                "layers":n, "sparse":true, "slots":128, "pool_mib":208,
                "saved_weight_mib":416*n-208,
                "segment_layers":[n.min(3), n.min(7)-n.min(3), n.min(11)-n.min(7),
                   n.min(15)-n.min(11), n.min(19)-n.min(15), n.saturating_sub(19),0,0,0,0,0],
                "hits":0, "misses":0, "copy_bytes":0,
                "layer_routes":vec![0;n], "layer_calls":vec![0;n], "layer_misses":vec![0;n]
            });
            assert!(graph_placement(&gpu, n));
            assert!(graph_stream_counters(&gpu["graph"], n, 0));
            assert!(!graph_stream_counters(&gpu["graph"], n, rows));
            for wrong in [0, 1, 21, n - 1, n + 1] {
                assert!(!graph_placement(&gpu, wrong));
            }
            for field in ["failed", "prefix_retired"] {
                let mut bad = gpu.clone();
                bad[field] = true.into();
                assert!(!graph_placement(&bad, n));
            }
            for field in ["slots", "pool_mib", "layers", "saved_weight_mib", "sparse"] {
                let mut bad = gpu.clone();
                bad["graph"]["expert_stream"][field] = 0.into();
                assert!(!graph_placement(&bad, n));
            }
            let mut bad = gpu.clone();
            bad["moe_layers"] = (39 - n).into();
            assert!(!graph_placement(&bad, n));
            bad = gpu.clone();
            bad["graph"]["layers"] = 39.into();
            assert!(!graph_placement(&bad, n));
            bad = gpu.clone();
            bad["graph"]["expert_stream"]["segment_layers"][0] = 0.into();
            assert!(!graph_placement(&bad, n));

            let graph = &mut gpu["graph"];
            graph["sparse"]["tuned"]["prompt_calls"][15] = ((rows - 2048) / 16).into();
            let s = &mut graph["expert_stream"];
            let missed = rows * 3 * n;
            s["layer_calls"] = serde_json::json!(vec![rows / 16; n]);
            s["layer_routes"] = serde_json::json!(vec![rows * 8; n]);
            s["layer_misses"] = serde_json::json!(vec![rows * 3; n]);
            s["misses"] = missed.into();
            s["hits"] = (rows * 8 * n - missed).into();
            s["copy_bytes"] = (missed as u64 * (13 << 17)).into();
            assert!(graph_stream_counters(graph, n, rows));
            assert!(!graph_stream_counters(graph, n, 0));
            for field in ["hits", "misses", "copy_bytes"] {
                let mut bad = graph.clone();
                bad["expert_stream"][field] = 0.into();
                assert!(!graph_stream_counters(&bad, n, rows));
            }
            for field in ["layer_calls", "layer_routes", "layer_misses"] {
                let mut bad = graph.clone();
                bad["expert_stream"][field][n - 1] = 0.into();
                assert!(!graph_stream_counters(&bad, n, rows));
            }
            graph["sparse"]["tuned"]["prompt_calls"][15] = 0.into();
            assert!(!graph_stream_counters(graph, n, rows));
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn graph_cache_accounts_for_live_and_incoming_state_once() {
        let n = 65536;
        // 680 MiB KV, 80 MiB pooled index, one MiB token/RoPE arrays,
        // 68 MiB transient state, 47.5 MiB growth and the OS reserve.
        assert_eq!(graph_read_mib(n, n, false), 1536 + 680 + 80 + 1 + 68 + 48);
        assert_eq!(graph_read_mib(n, n, true), 1536 + 48);
        assert_eq!(graph_read_mib(n, n + 4096, true), 1536 + 95);
        assert_eq!(
            graph_read_mib(262128, 262144, false),
            1536 + 3040 + 48 + 68 + 4
        );
        assert_eq!(graph_read_mib(262128, 262144, true), 1584);
    }

    #[test]
    fn roundtrip_every_state_and_reject_modified_cache() -> Result<()> {
        let layout = Layout {
            layers: vec![
                LayerShape {
                    conv: 2,
                    ssm: 4,
                    full: false,
                    idx_dim: 0,
                },
                LayerShape {
                    conv: 0,
                    ssm: 0,
                    full: true,
                    idx_dim: 2,
                },
            ],
            pool: 4,
            ple_rows: 1,
            ple_limit: 2,
            width: 2,
            residual: 4,
            vocab: 4,
        };
        let model = [7; 32];
        let read =
            |buf: &[u8], id, ids: &[u32], skip| layout.read(buf, id, ids, skip, buf.len() as u64);
        for n in [1, 3, 4, 5, 127, 128, 129] {
            let mut k = Kv::default();
            let mut v = Kv::default();
            for i in 0..n {
                k.push(&[i as f32; 512]);
                v.push(&[-(i as f32); 512]);
            }
            let st = State {
                toks: vec![1; n],
                rope_pos: (0..n).map(|i| [i as i32; 3]).collect(),
                conv: vec![vec![0.3, 0.6], vec![]],
                ssm: vec![vec![2.; 4], vec![]],
                kv_k: vec![Kv::default(), k],
                kv_v: vec![Kv::default(), v],
                idx_k: vec![vec![], vec![7.; (n - 1) % 4 * 2 + 2]],
                idx_p: vec![vec![], vec![8.; n / 4 * 2]],
                ple_hist: (0..n.min(2)).map(|j| vec![j as f32; 4]).collect(),
            };
            let mut blob = Vec::new();
            layout.write(
                &mut blob,
                model,
                &st,
                &[1., 4., 2., 3.],
                &[3., -1.],
                &[9.; 4],
            )?;
            let mut ids = st.toks.clone();
            ids.push(2);
            let cache = read(&blob, model, &ids, false)?.unwrap();
            let mut saved = Vec::new();
            layout.write(
                &mut saved,
                model,
                &cache.state,
                &cache.logits,
                &cache.hidden,
                &cache.residual,
            )?;
            assert_eq!(saved, blob);
            assert_eq!(cache.state.rope_pos, st.rope_pos);
            assert!(read(&blob, model, &ids, true)?.is_some());
            let other = [5; 32];
            assert!(read(&blob, other, &ids, false).is_err());
            assert!(read(&blob, other, &ids, true)?.is_none());
            assert!(read(&blob, model, &[0; 129], true).is_err());
            let truncated = &blob[..blob.len() - 1];
            assert!(read(truncated, model, &ids, false).is_err());
            assert!(read(truncated, other, &ids, true).is_err());
            assert!(read(&blob[..40], other, &ids, true).is_err());
            blob[0] ^= 1;
            assert!(read(&blob, other, &ids, true).is_err());
            blob[0] ^= 1;
            // A flipped ID is a corrupt snapshot, not a mode change.
            blob[8] ^= 1;
            assert!(read(&blob, model, &ids, true).is_err());
            blob[8] ^= 1;
            blob.push(0);
            assert!(read(&blob, model, &ids, false).is_err());
            assert!(read(&blob, other, &ids, true).is_err());
            blob.pop();
            blob[48 + n * 4] ^= 1;
            assert!(read(&blob, model, &ids, false).is_err());
            assert!(read(&blob, other, &ids, true).is_err());
            blob[40..48].copy_from_slice(&u64::MAX.to_le_bytes());
            assert!(read(&blob, model, &ids, false).is_err());
        }
        Ok(())
    }

    #[test]
    fn publish_is_create_only_and_removes_temporary_files() -> Result<()> {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir =
            std::env::temp_dir().join(format!("iskra-prefix-test-{}-{stamp}", std::process::id()));
        fs::create_dir(&dir)?;
        let path = dir.join("prefix");
        assert!(
            publish(&path, |w| {
                w.write_all(b"partial")?;
                anyhow::bail!("interrupted")
            })
            .is_err()
        );
        assert_eq!(fs::read_dir(&dir)?.count(), 0);
        publish(&path, |w| Ok(w.write_all(b"complete")?))?;
        assert!(publish(&path, |_w| Ok(())).is_err());
        assert_eq!(fs::read(&path)?, b"complete");
        assert_eq!(fs::read_dir(&dir)?.count(), 1);
        fs::remove_file(path)?;
        let one = dir.join("test-00001-of-00002.gguf");
        let two = dir.join("test-00002-of-00002.gguf");
        fs::write(&one, b"one")?;
        fs::write(&two, b"two")?;
        let id = model_id(&one, "cpu")?;
        assert_ne!(id, model_id(&one, "gpu")?);
        fs::write(&two, b"changed")?;
        assert_ne!(id, model_id(&one, "cpu")?);
        fs::remove_file(one)?;
        fs::remove_file(two)?;
        fs::remove_dir(dir)?;
        Ok(())
    }
}
