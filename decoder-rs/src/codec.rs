//! Deterministic little-endian encoding for snapshots and cache manifests.
//!
//! Every value is written in a fixed order with an explicit width, and floats
//! go through their bit pattern, so encoding the same state twice produces the
//! same bytes on every machine. A reader never trusts a length: it checks the
//! remaining input before allocating, so a corrupt page is a `None`, not an
//! out-of-memory abort or a panic.

pub struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    pub fn new() -> Writer {
        Writer { buf: Vec::new() }
    }

    pub fn with_capacity(n: usize) -> Writer {
        Writer {
            buf: Vec::with_capacity(n),
        }
    }

    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }

    pub fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }

    pub fn raw(&mut self, v: &[u8]) {
        self.buf.extend_from_slice(v);
    }

    pub fn vec_f32(&mut self, v: &[f32]) {
        self.usize(v.len());
        for &x in v {
            self.f32(x);
        }
    }

    pub fn vec_u16(&mut self, v: &[u16]) {
        self.usize(v.len());
        for &x in v {
            self.u16(x);
        }
    }

    pub fn vec_i64(&mut self, v: &[i64]) {
        self.usize(v.len());
        for &x in v {
            self.i64(x);
        }
    }

    pub fn vec_vec_f32(&mut self, v: &[Vec<f32>]) {
        self.usize(v.len());
        for row in v {
            self.vec_f32(row);
        }
    }

    pub fn opt_vec_vec_f32(&mut self, v: Option<&[Vec<f32>]>) {
        match v {
            None => self.u8(0),
            Some(rows) => {
                self.u8(1);
                self.vec_vec_f32(rows);
            }
        }
    }

    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }
}

impl Default for Writer {
    fn default() -> Self {
        Writer::new()
    }
}

pub struct Reader<'a> {
    buf: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Reader<'a> {
        Reader { buf, at: 0 }
    }

    pub fn remaining(&self) -> usize {
        self.buf.len() - self.at
    }

    pub fn done(&self) -> bool {
        self.at == self.buf.len()
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(n)?;
        let out = self.buf.get(self.at..end)?;
        self.at = end;
        Some(out)
    }

    pub fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    pub fn u16(&mut self) -> Option<u16> {
        let b = self.take(2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }

    pub fn u32(&mut self) -> Option<u32> {
        let b = self.take(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn u64(&mut self) -> Option<u64> {
        let b = self.take(8)?;
        Some(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub fn usize(&mut self) -> Option<usize> {
        usize::try_from(self.u64()?).ok()
    }

    pub fn i64(&mut self) -> Option<i64> {
        let b = self.take(8)?;
        Some(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub fn f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.u32()?))
    }

    pub fn raw(&mut self, n: usize) -> Option<&'a [u8]> {
        self.take(n)
    }

    /// A length-prefixed vector, refusing a count the remaining input cannot
    /// possibly hold before allocating for it.
    fn vec_with<T>(
        &mut self,
        width: usize,
        mut one: impl FnMut(&mut Self) -> Option<T>,
    ) -> Option<Vec<T>> {
        let n = self.usize()?;
        if n > self.remaining() / width.max(1) {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(one(self)?);
        }
        Some(out)
    }

    pub fn vec_f32(&mut self) -> Option<Vec<f32>> {
        self.vec_with(4, |r| r.f32())
    }

    pub fn vec_u16(&mut self) -> Option<Vec<u16>> {
        self.vec_with(2, |r| r.u16())
    }

    pub fn vec_i64(&mut self) -> Option<Vec<i64>> {
        self.vec_with(8, |r| r.i64())
    }

    pub fn vec_vec_f32(&mut self) -> Option<Vec<Vec<f32>>> {
        self.vec_with(8, |r| r.vec_f32())
    }

    pub fn opt_vec_vec_f32(&mut self) -> Option<Option<Vec<Vec<f32>>>> {
        match self.u8()? {
            0 => Some(None),
            1 => Some(Some(self.vec_vec_f32()?)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_every_shape() {
        let mut w = Writer::new();
        w.u8(7);
        w.u16(9);
        w.u32(11);
        w.u64(13);
        w.i64(-17);
        w.f32(-0.0);
        w.vec_f32(&[1.5, -2.25]);
        w.vec_u16(&[1, 2, 3]);
        w.vec_i64(&[-1, 0, 1]);
        w.vec_vec_f32(&[vec![1.0], vec![], vec![2.0, 3.0]]);
        w.opt_vec_vec_f32(None);
        w.opt_vec_vec_f32(Some(&[vec![4.0]]));
        let bytes = w.into_vec();
        let mut r = Reader::new(&bytes);
        assert_eq!(r.u8(), Some(7));
        assert_eq!(r.u16(), Some(9));
        assert_eq!(r.u32(), Some(11));
        assert_eq!(r.u64(), Some(13));
        assert_eq!(r.i64(), Some(-17));
        assert_eq!(r.f32().map(f32::to_bits), Some((-0.0f32).to_bits()));
        assert_eq!(r.vec_f32(), Some(vec![1.5, -2.25]));
        assert_eq!(r.vec_u16(), Some(vec![1, 2, 3]));
        assert_eq!(r.vec_i64(), Some(vec![-1, 0, 1]));
        assert_eq!(
            r.vec_vec_f32(),
            Some(vec![vec![1.0], vec![], vec![2.0, 3.0]])
        );
        assert_eq!(r.opt_vec_vec_f32(), Some(None));
        assert_eq!(r.opt_vec_vec_f32(), Some(Some(vec![vec![4.0]])));
        assert!(r.done());
    }

    #[test]
    fn a_truncated_or_lying_length_is_none_not_a_panic() {
        let mut w = Writer::new();
        w.vec_f32(&[1.0, 2.0, 3.0]);
        let bytes = w.into_vec();
        let cut = &bytes[..bytes.len() - 3];
        assert_eq!(Reader::new(cut).vec_f32(), None);
        // A huge count with no payload behind it is refused before allocating.
        let mut lie = Writer::new();
        lie.u64(u64::MAX);
        let lie = lie.into_vec();
        assert_eq!(Reader::new(&lie).vec_f32(), None);
        assert_eq!(Reader::new(&[]).u32(), None);
    }

    #[test]
    fn float_bits_are_stable_not_recomputed() {
        let mut w = Writer::new();
        w.f32(f32::NAN);
        w.f32(0.1);
        let bytes = w.into_vec();
        let mut r = Reader::new(&bytes);
        assert!(r.f32().unwrap().is_nan());
        assert_eq!(r.f32().unwrap().to_bits(), 0.1f32.to_bits());
    }
}
