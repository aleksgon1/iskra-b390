//! Bounded read-ahead for large snapshots. The decoder still hashes and
//! checks every byte in the same order, including length and EOF.
use std::io::{self, Read};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
type Block = (Vec<u8>, usize);
struct Window {
    ready: Receiver<io::Result<Block>>,
    empty: SyncSender<Vec<u8>>,
    current: Option<Block>,
    start: usize,
    eof: bool,
}
impl Read for Window {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() || self.eof {
            return Ok(0);
        }
        if self.current.is_none() {
            let next = self
                .ready
                .recv()
                .map_err(|_| io::Error::other("cache worker exited"))??;
            if next.1 == 0 {
                self.eof = true;
                return Ok(0);
            }
            self.current = Some(next);
            self.start = 0;
        }
        let (buf, end) = self.current.as_ref().unwrap();
        let n = dst.len().min(end - self.start);
        dst[..n].copy_from_slice(&buf[self.start..self.start + n]);
        self.start += n;
        if self.start == *end {
            let _ = self.empty.send(self.current.take().unwrap().0);
        }
        Ok(n)
    }
}

pub(super) fn consume<T>(
    mut source: impl Read + Send,
    chunk: usize,
    parse: impl FnOnce(&mut dyn Read) -> T,
) -> T {
    assert!(chunk > 0);
    std::thread::scope(|s| {
        let (out, ready) = sync_channel(3);
        let (empty, input) = sync_channel(3);
        for _ in 0..3 {
            empty.send(vec![0u8; chunk]).unwrap();
        }
        s.spawn(move || {
            while let Ok(mut buf) = input.recv() {
                let block = loop {
                    match source.read(&mut buf) {
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => {
                            let _ = out.send(Err(e));
                            return;
                        }
                        Ok(n) => break (buf, n),
                    }
                };
                let done = block.1 == 0;
                if out.send(Ok(block)).is_err() || done {
                    return;
                }
            }
        });
        // Drop both channels before scope joins, including on parse error.
        let mut reader = Window {
            ready,
            empty,
            current: None,
            start: 0,
            eof: false,
        };
        parse(&mut reader)
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn read227_matches_bytes_and_eof_with_early_exit() {
        let data = (0..5000).map(|i| i as u8).collect::<Vec<_>>();
        for chunk in [1, 97, 512, 8192] {
            consume(&data[..], chunk, |r| {
                let mut got = Vec::new();
                assert_eq!(r.read(&mut []).unwrap(), 0);
                r.read_to_end(&mut got).unwrap();
                assert_eq!(got, data);
                assert_eq!(r.read(&mut [0]).unwrap(), 0);
            });
            consume(&data[..], chunk, |r| r.read_exact(&mut [0; 7])).unwrap();
        }
    }
    #[test]
    fn read227_preserves_errors() {
        struct F;
        impl Read for F {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::ErrorKind::InvalidData.into())
            }
        }
        consume(F, 32, |r| {
            assert_eq!(
                r.read(&mut [0; 1]).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            )
        });
    }
}
