//! Synchronous file reads into newly allocated, host-coherent Vulkan memory.
//! The GGUF shard is already open. Each worker gets a private file position.
use std::{
    ffi::c_void,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    os::windows::io::{AsRawHandle, FromRawHandle, RawHandle},
    sync::Mutex,
    sync::atomic::{AtomicU64, Ordering::Relaxed},
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn ReOpenFile(source: RawHandle, access: u32, share: u32, flags: u32) -> RawHandle;
    fn ReadFile(
        file: RawHandle,
        destination: *mut u8,
        count: u32,
        received: *mut u32,
        overlapped: *mut c_void,
    ) -> i32;
}

fn reader(source: &File, offset: u64, flags: u32) -> io::Result<File> {
    const GENERIC_READ: u32 = 0x8000_0000;
    const SHARE_READ: u32 = 1;
    // No FILE_FLAG_OVERLAPPED. This handle refers to the same file object
    // as the read-only mapping even if a path component was replaced.
    let handle = unsafe { ReOpenFile(source.as_raw_handle(), GENERIC_READ, SHARE_READ, flags) };
    if handle as isize == -1 || handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: ReOpenFile returned a fresh, valid owned handle.
    let mut f = unsafe { File::from_raw_handle(handle) };
    f.seek(SeekFrom::Start(offset))?;
    Ok(f)
}

// SAFETY: dst must be writable for len bytes and exclusively owned by the
// caller until the synchronous call returns. A failed read may have written
// a prefix. Callers replace the entire range before publishing the buffer.
unsafe fn read_exact(
    source: &File,
    offset: u64,
    dst: *mut u8,
    len: usize,
    chunk: u32,
) -> io::Result<()> {
    if chunk == 0
        || len == 0
        || dst.is_null()
        || len > isize::MAX as usize
        || offset
            .checked_add(len as u64)
            .is_none_or(|n| n > i64::MAX as u64)
    {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let input = reader(source, offset, 0)?;
    let mut start = 0;
    while start < len {
        let count = (len - start).min(chunk as usize) as u32;
        let mut got = 0;
        // SAFETY: count <= len - start. Only this private synchronous
        // handle touches the file position. No I/O can outlive this call.
        if unsafe {
            ReadFile(
                input.as_raw_handle(),
                dst.add(start),
                count,
                &mut got,
                std::ptr::null_mut(),
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        if got != count {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        start += count as usize;
    }
    Ok(())
}

const ALIGN: usize = 4096;
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
const EXPERT_WINDOW: usize = 1 << 20;

// One shared pool per GGUF shard. ReOpenFile creates independent cursors
// without a second pathname lookup. No file handle is opened per expert.
pub(crate) struct ExpertReader {
    length: u64,
    workers: Vec<Mutex<ExpertCursor>>,
}

struct ExpertCursor {
    file: File,
    // Only unbuffered reads use staging. Allocate it on first use.
    staging: Option<Vec<u8>>,
}

impl ExpertReader {
    pub(crate) fn new(source: &File, workers: usize) -> io::Result<Self> {
        let unbuffered = std::env::var_os("ISKRA_UNBUFFERED226").is_some_and(|s| s == "1");
        Self::open(source, workers, unbuffered)
    }

    fn open(source: &File, workers: usize, unbuffered: bool) -> io::Result<Self> {
        if workers == 0 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let meta = source.metadata()?;
        if !meta.is_file() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let flags = if unbuffered {
            FILE_FLAG_NO_BUFFERING
        } else {
            FILE_FLAG_RANDOM_ACCESS
        };
        let mut cursors = Vec::new();
        cursors
            .try_reserve_exact(workers)
            .map_err(|_| io::ErrorKind::OutOfMemory)?;
        for _ in 0..workers {
            cursors.push(Mutex::new(ExpertCursor {
                file: reader(source, 0, flags)?,
                staging: unbuffered.then(Vec::new),
            }));
        }
        Ok(Self {
            length: meta.len(),
            workers: cursors,
        })
    }

    /// Reject invalid spans before touching the destination. After an I/O
    /// error the caller must replace the whole span before submitting it.
    pub(crate) fn read(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        let end = offset
            .checked_add(out.len() as u64)
            .filter(|&end| end <= i64::MAX as u64 && !out.is_empty())
            .ok_or(io::ErrorKind::InvalidInput)?;
        if end > self.length {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        // Rayon indices are pool-local. Foreign pools, callers outside
        // Rayon and extra workers can safely share one of these cursors.
        let index = rayon::current_thread_index().unwrap_or(0) % self.workers.len();
        let mut cursor = self.workers[index]
            .lock()
            .map_err(|_| io::Error::other("expert cursor poisoned"))?;
        cursor.read_at(offset, out)
    }
}

impl ExpertCursor {
    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        let Some(staging) = self.staging.as_mut() else {
            self.file.seek(SeekFrom::Start(offset))?;
            return self.file.read_exact(out);
        };
        let mut skip = (offset % ALIGN as u64) as usize;
        self.file.seek(SeekFrom::Start(offset - skip as u64))?;
        if staging.is_empty() {
            let size = EXPERT_WINDOW + ALIGN - 1;
            staging
                .try_reserve_exact(size)
                .map_err(|_| io::ErrorKind::OutOfMemory)?;
            staging.resize(size, 0);
        }
        let shift = staging.as_ptr().align_offset(ALIGN);
        if shift >= ALIGN {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let window = &mut staging[shift..shift + EXPERT_WINDOW];
        let mut done = 0;
        while done < out.len() {
            let take = (out.len() - done).min(EXPERT_WINDOW - skip);
            let need = skip + take;
            let count = need.next_multiple_of(ALIGN);
            let got = match self.file.read(&mut window[..count]) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                result => result?,
            };
            // The final aligned request can extend past EOF. Require
            // every byte in the logical range, but not the extra padding.
            if got < need {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            out[done..done + take].copy_from_slice(&window[skip..need]);
            done += take;
            skip = 0;
        }
        Ok(())
    }
}

// SAFETY: dst must be writable for len bytes, not alias the source file,
// and remain exclusive during the call. Do not use any part after failure.
unsafe fn staged(
    source: &File,
    offset: u64,
    dst: *mut u8,
    len: usize,
    chunk: u32,
) -> io::Result<()> {
    let chunk = chunk as usize;
    if len == 0
        || len > isize::MAX as usize
        || dst.is_null()
        || chunk == 0
        || !chunk.is_multiple_of(ALIGN)
        || chunk > 32 << 20
        || offset
            .checked_add(len as u64)
            .is_none_or(|end| end > i64::MAX as u64 - ALIGN as u64)
    {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let mut skip = (offset % ALIGN as u64) as usize;
    let input = reader(source, offset - skip as u64, FILE_FLAG_NO_BUFFERING)?;
    // Only the staging window is aligned and rounded up. Never transfer
    // data outside of this tensor into an allocation used by the GPU.
    let mut window = Vec::<u8>::new();
    window
        .try_reserve_exact(chunk + ALIGN - 1)
        .map_err(|_| io::ErrorKind::OutOfMemory)?;
    let base = window.as_mut_ptr();
    let shift = base.align_offset(ALIGN);
    if shift >= ALIGN {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    // SAFETY: shift + chunk <= window.capacity(). This Vec owns raw
    // storage only and never creates references to uninitialized bytes.
    let ptr = unsafe { base.add(shift) };
    let mut done = 0usize;
    while done < len {
        let take = (len - done).min(chunk - skip);
        let count = (skip + take).next_multiple_of(ALIGN) as u32;
        let mut got = 0u32;
        // SAFETY: synchronous private read. count <= chunk, the entire
        // destination is valid until this call returns, including EOF.
        if unsafe {
            ReadFile(
                input.as_raw_handle(),
                ptr,
                count,
                &mut got,
                std::ptr::null_mut(),
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        if (got as usize) < skip + take || got > count {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        // SAFETY: only copy initialized bytes actually requested, within
        // the bounds of the caller's destination and this separate buffer.
        unsafe { std::ptr::copy_nonoverlapping(ptr.add(skip), dst.add(done), take) };
        done += take;
        skip = 0;
    }
    Ok(())
}

pub(crate) struct Direct {
    staged: bool,
    staged_hits: AtomicU64,
    chunk: u32,
    attempts: AtomicU64,
    fallbacks: AtomicU64,
    bytes: AtomicU64,
}

impl Direct {
    pub(crate) fn new() -> Option<Self> {
        let mb = match std::env::var("ISKRA_FILE_READ_MIB").as_deref() {
            Ok("1") => 1,
            Ok("4") => 4,
            Ok("8") => 8,
            Ok("16") => 16,
            Ok("32") => 32,
            _ => return None,
        };
        Some(Self {
            staged: std::env::var_os("ISKRA_STAGED").is_some_and(|s| s == "1"),
            staged_hits: 0.into(),
            chunk: mb << 20,
            attempts: 0.into(),
            fallbacks: 0.into(),
            bytes: 0.into(),
        })
    }
    pub(crate) fn metrics(&self) -> serde_json::Value {
        serde_json::json!({"chunk_mib": self.chunk>>20,"staged":self.staged,"staged_hits":self.staged_hits.load(Relaxed),"attempts":self.attempts.load(Relaxed),"fallbacks":self.fallbacks.load(Relaxed),"bytes":self.bytes.load(Relaxed)})
    }
    pub(super) fn load(
        &self,
        source: Option<(&File, u64)>,
        target: &mut super::Buffer,
        len: usize,
    ) -> bool {
        self.attempts.fetch_add(1, Relaxed);
        if let Some((file, start)) = source
            && len <= target.bytes
            && !target.mapped.is_null()
        {
            // SAFETY: target was just allocated, mapped and is not visible
            // to the device or to other workers. No slice of uninitialized
            // bytes is constructed. The upload path always fills padding.
            if self.staged && unsafe { staged(file, start, target.mapped, len, self.chunk) }.is_ok()
            {
                self.staged_hits.fetch_add(1, Relaxed);
                self.bytes.fetch_add(len as u64, Relaxed);
                return true;
            }
            // When the drive refuses aligned reads, retry the full range.
            if unsafe { read_exact(file, start, target.mapped, len, self.chunk) }.is_ok() {
                self.bytes.fetch_add(len as u64, Relaxed);
                return true;
            }
        }
        self.fallbacks.fetch_add(1, Relaxed);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::windows::fs::OpenOptionsExt;
    #[test]
    fn expert226_buffered_guards_bounds_and_concurrent_positions() -> io::Result<()> {
        use rayon::prelude::*;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
        let mut file = File::options().read(true).share_mode(1).open(&path)?;
        let bytes = std::fs::read(&path)?;
        file.seek(SeekFrom::Start(97))?;
        assert!(ExpertReader::open(&file, 0, false).is_err());
        let readers = ExpertReader::open(&file, 2, false)?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            (0..128usize)
                .into_par_iter()
                .try_for_each(|i| -> io::Result<()> {
                    let n = 1 + i * 19;
                    let offset = (i * 1543) % (bytes.len() - n);
                    let mut dst = vec![0x7e; n + 2];
                    readers.read(offset as u64, &mut dst[1..=n])?;
                    assert_eq!(dst[1..=n], bytes[offset..offset + n]);
                    assert_eq!((dst[0], dst[n + 1]), (0x7e, 0x7e));
                    Ok(())
                })
        })?;
        assert_eq!(file.stream_position()?, 97);
        drop(file);
        let mut guard = [0x4b; 32];
        for bad in [u64::MAX, i64::MAX as u64, bytes.len() as u64 - 31] {
            assert!(readers.read(bad, &mut guard).is_err());
            assert_eq!(guard, [0x4b; 32]);
        }
        assert!(readers.read(0, &mut []).is_err());
        readers.read(bytes.len() as u64 - 32, &mut guard)?;
        assert_eq!(guard[..], bytes[bytes.len() - 32..]);
        Ok(())
    }

    #[test]
    #[ignore = "requires a Windows volume supporting unbuffered 4 KiB reads"]
    fn expert226_staging_matches_unaligned_and_multichunk_tails() -> io::Result<()> {
        let path = std::env::current_exe()?;
        let file = File::open(&path)?;
        let bytes = std::fs::read(&path)?;
        let readers = ExpertReader::open(&file, 1, true)?;
        let len = (EXPERT_WINDOW + ALIGN + 5).min(bytes.len() - ALIGN);
        for start in [ALIGN - 1, bytes.len() - len] {
            let mut dst = vec![0x56; len + 2];
            readers.read(start as u64, &mut dst[1..=len])?;
            assert_eq!(dst[1..=len], bytes[start..start + len]);
            assert_eq!((dst[0], dst[len + 1]), (0x56, 0x56));
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires a Windows volume supporting unbuffered 4 KiB reads"]
    fn unbuffered_boundaries_match_file() -> io::Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
        let file = File::options().read(true).share_mode(1).open(&path)?;
        let data = std::fs::read(&path)?;
        assert!(data.len() > ALIGN * 3);
        for (offset, len) in [
            (0, 1),
            (13, ALIGN),
            (ALIGN - 1, ALIGN + 10),
            (0, ALIGN * 2),
            (ALIGN + 3, data.len() - ALIGN - 3),
        ] {
            let mut dst = vec![0xaau8; len + 2];
            unsafe {
                staged(
                    &file,
                    offset as u64,
                    dst.as_mut_ptr().add(1),
                    len,
                    ALIGN as u32,
                )
            }?;
            assert_eq!(&dst[1..=len], &data[offset..offset + len]);
            assert_eq!((dst[0], dst[len + 1]), (0xaa, 0xaa));
        }
        let mut dst = [0u8; 64];
        assert!(
            unsafe {
                staged(
                    &file,
                    data.len() as u64 - 3,
                    dst.as_mut_ptr(),
                    64,
                    ALIGN as u32,
                )
            }
            .is_err()
        );
        Ok(())
    }
    #[test]
    fn same_file_different_positions_guard_bytes_and_tail() -> io::Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
        let mut file = File::options().read(true).share_mode(1).open(&path)?;
        let src = std::fs::read(&path)?;
        assert!(src.len() > 1024);
        file.seek(SeekFrom::Start(17))?;
        std::thread::scope(|scope| {
            for (offset, chunk) in [(0, 13), (53, 1), (119, 127), (440, 1024)] {
                let (f, data) = (&file, &src);
                scope.spawn(move || {
                    let mut dst = [0x55u8; 514];
                    unsafe { read_exact(f, offset as u64, dst.as_mut_ptr().add(1), 512, chunk) }
                        .unwrap();
                    assert_eq!(dst[1..513], data[offset..offset + 512]);
                    assert_eq!((dst[0], dst[513]), (0x55, 0x55));
                });
            }
        });
        assert_eq!(file.stream_position()?, 17);
        let mut dst = [0u8; 40];
        for (offset, chunk) in [(src.len() as u64 - 36, 10), (u64::MAX, 10), (0, 0)] {
            assert!(
                unsafe { read_exact(&file, offset, dst.as_mut_ptr(), dst.len(), chunk) }.is_err()
            );
        }
        Ok(())
    }
}
