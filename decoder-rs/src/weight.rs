//! Reader for the flat binary that tool_system/dump_decoder_weights.py writes.
//!
//! No serialisation crate: the format is a magic, a count, then each tensor's
//! name, shape and little-endian f32 payload. Names are kept so a load can name
//! the tensor it could not find instead of reading a neighbour's bytes.
//!
//! Only the index is parsed up front; payloads are read on demand. Parsing
//! every tensor into memory first cost 12.3 MB of peak resident - the whole
//! dump alive while the decoder was being built from it - which was most of
//! the load-time high-water.

use std::io::{Read, Seek, SeekFrom};

pub struct TensorInfo {
    pub dims: Vec<usize>,
    offset: u64,
    len: usize,
}

pub struct Weights {
    file: std::fs::File,
    pub index: Vec<(String, TensorInfo)>,
    path: String,
}

fn read_u32_file(f: &mut std::fs::File, path: &str) -> Result<u32, String> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b)
        .map_err(|_| format!("{path}: truncated header"))?;
    Ok(u32::from_le_bytes(b))
}

/// Read one tensor payload straight into its `Vec<f32>`, little-endian.
fn read_payload(f: &mut std::fs::File, out: &mut [f32]) -> std::io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: the slice is `size_of_val` bytes of live f32 storage, and a
        // little-endian host reads the dump's LE payload byte for byte.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, std::mem::size_of_val(out))
        };
        f.read_exact(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut buf = vec![0u8; std::mem::size_of_val(out)];
        f.read_exact(&mut buf)?;
        for (o, c) in out.iter_mut().zip(buf.chunks_exact(4)) {
            *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        Ok(())
    }
}

impl Weights {
    pub fn load(path: &str) -> Result<Weights, String> {
        let mut file = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)
            .map_err(|_| format!("{path}: truncated header"))?;
        if &magic != b"RBW1" {
            return Err(format!("{path}: not an RBW1 dump"));
        }
        let count = read_u32_file(&mut file, path)? as usize;
        let mut index = Vec::with_capacity(count);
        for _ in 0..count {
            let name_len = read_u32_file(&mut file, path)? as usize;
            let mut name_bytes = vec![0u8; name_len];
            file.read_exact(&mut name_bytes)
                .map_err(|_| "truncated name".to_string())?;
            let name = String::from_utf8_lossy(&name_bytes).to_string();
            let ndim = read_u32_file(&mut file, path)? as usize;
            let mut dims = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                dims.push(read_u32_file(&mut file, path)? as usize);
            }
            let n = read_u32_file(&mut file, path)? as usize;
            let offset = file.stream_position().map_err(|e| format!("{path}: {e}"))?;
            let want: usize = dims.iter().product();
            if want != n {
                return Err(format!("{name}: shape says {want}, payload {n}"));
            }
            file.seek(SeekFrom::Current((n * 4) as i64))
                .map_err(|_| format!("{path}: truncated payload for {name}"))?;
            index.push((
                name,
                TensorInfo {
                    dims,
                    offset,
                    len: n,
                },
            ));
        }
        Ok(Weights {
            file,
            index,
            path: path.to_string(),
        })
    }

    pub fn find(&self, name: &str) -> Option<&TensorInfo> {
        self.index.iter().find(|(n, _)| n == name).map(|(_, t)| t)
    }

    pub fn has(&self, name: &str) -> bool {
        self.find(name).is_some()
    }

    fn read_one(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let (offset, len) = match self.find(name) {
            Some(t) => (t.offset, t.len),
            None => return Err(format!("{}: no tensor named {name}", self.path)),
        };
        let mut data = vec![0f32; len];
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("{}: {e}", self.path))?;
        read_payload(&mut self.file, &mut data)
            .map_err(|_| format!("{}: truncated payload for {name}", self.path))?;
        Ok(data)
    }

    /// A tensor this port cannot work without. A missing one is a porting bug,
    /// not a runtime condition, so it stops with the name in the message.
    pub fn need(&mut self, name: &str) -> Vec<f32> {
        self.read_one(name).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Same contract as [`need`], but states at the call site that the tensor
    /// is consumed once and will not be asked for again.
    pub fn take_owned(&mut self, name: &str) -> Vec<f32> {
        self.need(name)
    }

    pub fn scalar(&mut self, name: &str) -> f32 {
        self.need(name)[0]
    }

    /// The exact int64 value of `name`, when the dump carries it as four
    /// 16-bit limbs (`__i64.<name>.0..3`, low first, two's complement).
    ///
    /// RBW1 carries f32 only and an f32 keeps 24 mantissa bits, so an 8-gram
    /// key near 2^60 is rounded by the cast and never equals its key again:
    /// the index silently degrades to index-less. A 16-bit limb is exact in
    /// f32, so four of them round-trip every int64 bit; the u64 limbs are
    /// ORed and cast back to i64, which reinterprets two's complement.
    ///
    /// `None` means no limbs were written (an older dump), and the caller
    /// keeps its f32 path. A partial, mismatched or non-integral limb set is
    /// an error: guessing would load a key that looks plausible and never
    /// matches.
    pub fn i64_limbs(&mut self, name: &str) -> Result<Option<Vec<i64>>, String> {
        let first = format!("__i64.{name}.0");
        if !self.has(&first) {
            return Ok(None);
        }
        let mut dims: Option<Vec<usize>> = None;
        let mut limbs: Vec<Vec<f32>> = Vec::with_capacity(4);
        for i in 0..4 {
            let full = format!("__i64.{name}.{i}");
            let info = self.find(&full).ok_or_else(|| {
                format!("{first} exists but {full} is missing: the limb set is incomplete")
            })?;
            let got = info.dims.clone();
            match &dims {
                Some(want) if *want != got => {
                    return Err(format!(
                        "{full} is {got:?}, expected {want:?}: every limb of {name} \
                         shares one shape"
                    ));
                }
                None => dims = Some(got),
                _ => {}
            }
            limbs.push(self.need(&full));
        }
        let n = limbs[0].len();
        let mut out = vec![0u64; n];
        for (i, limb) in limbs.iter().enumerate() {
            for (j, &v) in limb.iter().enumerate() {
                if !(0.0..=65535.0).contains(&v) || v.fract() != 0.0 {
                    return Err(format!(
                        "__i64.{name}.{i}[{j}] is {v}, expected an exact 16-bit integer"
                    ));
                }
                out[j] |= ((v as u64) & 0xFFFF) << (16 * i);
            }
        }
        Ok(Some(out.into_iter().map(|v| v as i64).collect()))
    }
}
