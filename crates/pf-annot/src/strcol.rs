//! A column of UTF-8 strings in Arrow's own memory layout.
//!
//! Arrow stores a string array as one contiguous `values` buffer plus `n + 1` `i32` offsets.
//! We build exactly that in Rust so the Python side can wrap the two buffers with
//! `pyarrow.Array.from_buffers` without copying or creating one Python object per element.

/// Error returned when a column would exceed Arrow's 2 GiB `i32` offset limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffsetOverflow {
    pub column: &'static str,
}

impl std::fmt::Display for OffsetOverflow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "string column {:?} exceeds 2 GiB; arrow i32 offsets cannot address it",
            self.column
        )
    }
}

impl std::error::Error for OffsetOverflow {}

/// Growable Arrow-layout UTF-8 column. Empty strings and "missing" are both the empty slice;
/// nullability is carried separately where a column needs it (only `date` and `taxon` do).
#[derive(Debug, Clone, Default)]
pub struct StrCol {
    pub values: Vec<u8>,
    pub offsets: Vec<i32>,
}

impl StrCol {
    pub fn new() -> Self {
        StrCol {
            values: Vec::new(),
            offsets: vec![0],
        }
    }

    pub fn with_capacity(rows: usize, bytes: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0);
        StrCol {
            values: Vec::with_capacity(bytes),
            offsets,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Append one value. `bytes` must be valid UTF-8 (all callers slice at ASCII delimiters
    /// of an input that was validated as UTF-8 line by line).
    #[inline]
    pub fn push(&mut self, bytes: &[u8]) {
        self.values.extend_from_slice(bytes);
        self.offsets.push(self.values.len() as i32);
    }

    #[inline]
    pub fn push_str(&mut self, s: &str) {
        self.push(s.as_bytes());
    }

    #[inline]
    pub fn push_empty(&mut self) {
        self.offsets.push(self.values.len() as i32);
    }

    /// Value `i` as a string slice.
    pub fn get(&self, i: usize) -> &str {
        let a = self.offsets[i] as usize;
        let b = self.offsets[i + 1] as usize;
        std::str::from_utf8(&self.values[a..b]).expect("StrCol holds UTF-8")
    }

    pub fn to_vec(&self) -> Vec<String> {
        (0..self.len()).map(|i| self.get(i).to_string()).collect()
    }

    /// Fail before handing the buffers to Arrow if `i32` offsets overflowed.
    pub fn check(&self, column: &'static str) -> Result<(), OffsetOverflow> {
        if self.values.len() > i32::MAX as usize {
            return Err(OffsetOverflow { column });
        }
        Ok(())
    }
}

/// Convert `YYYYMMDD` (GAF/GPAD 1.1) to days since 1970-01-01, the Arrow `date32` unit.
/// Returns `None` for anything that is not eight digits or not a valid date.
pub fn parse_date_compact(s: &[u8]) -> Option<i32> {
    if s.len() != 8 || !s.iter().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let num = |a: usize, b: usize| -> i32 {
        s[a..b]
            .iter()
            .fold(0i32, |acc, c| acc * 10 + (c - b'0') as i32)
    };
    days_from_civil(num(0, 4), num(4, 6), num(6, 8))
}

/// Convert `YYYY-MM-DD` (GPAD 2.0) to days since 1970-01-01.
pub fn parse_date_dashed(s: &[u8]) -> Option<i32> {
    if s.len() < 10 {
        return None;
    }
    if s[4] != b'-' || s[7] != b'-' {
        return None;
    }
    let mut buf = [0u8; 8];
    buf[0..4].copy_from_slice(&s[0..4]);
    buf[4..6].copy_from_slice(&s[5..7]);
    buf[6..8].copy_from_slice(&s[8..10]);
    parse_date_compact(&buf)
}

const MONTHS: [&[u8; 3]; 12] = [
    b"JAN", b"FEB", b"MAR", b"APR", b"MAY", b"JUN", b"JUL", b"AUG", b"SEP", b"OCT", b"NOV", b"DEC",
];

/// Convert the UniProt flat-file date `DD-MON-YYYY` (e.g. `21-JUL-1986`) to days since epoch.
pub fn parse_date_uniprot(s: &[u8]) -> Option<i32> {
    if s.len() < 11 || s[2] != b'-' || s[6] != b'-' {
        return None;
    }
    let d = (s[0].checked_sub(b'0')? as i32) * 10 + (s[1].checked_sub(b'0')? as i32);
    let mon = [
        s[3].to_ascii_uppercase(),
        s[4].to_ascii_uppercase(),
        s[5].to_ascii_uppercase(),
    ];
    let m = MONTHS.iter().position(|x| x[..] == mon[..])? as i32 + 1;
    let mut y = 0i32;
    for c in &s[7..11] {
        if !c.is_ascii_digit() {
            return None;
        }
        y = y * 10 + (c - b'0') as i32;
    }
    days_from_civil(y, m, d)
}

/// Howard Hinnant's `days_from_civil`; valid for the whole proleptic Gregorian calendar.
pub fn days_from_civil(y: i32, m: i32, d: i32) -> Option<i32> {
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    if d > days_in_month(y, m) {
        return None;
    }
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let mp = (m + 9) % 12; // March = 0
    let doy = (153 * mp + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    Some(era * 146097 + doe - 719468)
}

fn days_in_month(y: i32, m: i32) -> i32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strcol_roundtrip() {
        let mut c = StrCol::new();
        c.push(b"abc");
        c.push_empty();
        c.push(b"de");
        assert_eq!(c.len(), 3);
        assert_eq!(c.offsets, vec![0, 3, 3, 5]);
        assert_eq!(c.get(0), "abc");
        assert_eq!(c.get(1), "");
        assert_eq!(c.get(2), "de");
    }

    #[test]
    fn dates() {
        // Hand-checked: 1970-01-01 is day 0; 2000-01-01 is day 10957 (30 years, 7 leap days
        // 1972..1996 inclusive = 1972,76,80,84,88,92,96 -> 7; 30*365+7 = 10957).
        assert_eq!(days_from_civil(1970, 1, 1), Some(0));
        assert_eq!(parse_date_compact(b"20000101"), Some(10957));
        assert_eq!(parse_date_dashed(b"2000-01-01"), Some(10957));
        // 1986-07-21: python datetime.date(1986,7,21).toordinal()-719163 = 6045
        assert_eq!(parse_date_uniprot(b"21-JUL-1986"), Some(6045));
        assert_eq!(parse_date_compact(b"2000010"), None);
        assert_eq!(parse_date_compact(b"20000230"), None); // not a real date
        assert_eq!(parse_date_compact(b"notadate"), None);
    }
}
