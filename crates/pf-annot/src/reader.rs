//! Streaming line reader that transparently handles gzip.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;

const BUF: usize = 1 << 20;

/// Open a file as a buffered byte reader, decompressing gzip on the fly.
/// Detection is by magic number (`1f 8b`), not by file name.
pub fn open(path: &Path) -> io::Result<Box<dyn BufRead>> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 2];
    let n = f.read(&mut magic)?;
    // rewind: re-open rather than seek so the gzip decoder sees the whole stream
    let f = File::open(path)?;
    if n == 2 && magic == [0x1f, 0x8b] {
        Ok(Box::new(BufReader::with_capacity(
            BUF,
            flate2::read::MultiGzDecoder::new(BufReader::with_capacity(BUF, f)),
        )))
    } else {
        Ok(Box::new(BufReader::with_capacity(BUF, f)))
    }
}

/// Call `f` for every line of `r`, without the trailing `\n`/`\r\n` and without allocating
/// a `String` per line.
pub fn for_each_line<R: BufRead, F: FnMut(&[u8]) -> io::Result<()>>(
    mut r: R,
    mut f: F,
) -> io::Result<u64> {
    let mut buf = Vec::with_capacity(4096);
    let mut n = 0u64;
    loop {
        buf.clear();
        let read = r.read_until(b'\n', &mut buf)?;
        if read == 0 {
            return Ok(n);
        }
        let mut line = &buf[..read];
        if line.last() == Some(&b'\n') {
            line = &line[..line.len() - 1];
        }
        if line.last() == Some(&b'\r') {
            line = &line[..line.len() - 1];
        }
        f(line)?;
        n += 1;
    }
}

/// Split a tab-separated line into at most `out.len()` fields; returns the number found.
/// Fields beyond `out.len()` are ignored (GAF 1.0 has 15 columns, 2.x has 17).
#[inline]
pub fn split_tabs<'a>(line: &'a [u8], out: &mut [&'a [u8]]) -> usize {
    let mut i = 0;
    let mut start = 0;
    for pos in memchr::memchr_iter(b'\t', line) {
        if i == out.len() {
            return i;
        }
        out[i] = &line[start..pos];
        i += 1;
        start = pos + 1;
    }
    if i < out.len() {
        out[i] = &line[start..];
        i += 1;
    }
    i
}

#[inline]
pub fn trim(b: &[u8]) -> &[u8] {
    let mut a = 0;
    let mut z = b.len();
    while a < z && b[a].is_ascii_whitespace() {
        a += 1;
    }
    while z > a && b[z - 1].is_ascii_whitespace() {
        z -= 1;
    }
    &b[a..z]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits() {
        let mut out = [&b""[..]; 5];
        assert_eq!(split_tabs(b"a\tb\t\tc", &mut out), 4);
        assert_eq!(out[0], b"a");
        assert_eq!(out[2], b"");
        assert_eq!(out[3], b"c");
        // more fields than the buffer: stop, do not panic
        let mut small = [&b""[..]; 2];
        assert_eq!(split_tabs(b"a\tb\tc", &mut small), 2);
    }

    #[test]
    fn trims() {
        assert_eq!(trim(b"  x y \t"), b"x y");
        assert_eq!(trim(b"   "), b"");
    }
}
