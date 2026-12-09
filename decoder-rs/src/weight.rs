//! Reader for the flat binary that tool_system/dump_decoder_weights.py writes.
//!
//! No serialisation crate: the format is a magic, a count, then each tensor's
//! name, shape and little-endian f32 payload. Names are kept so a load can name
//! the tensor it could not find instead of reading a neighbour's bytes.

pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

pub struct Weights {
    pub tensors: Vec<(String, Tensor)>,
}

fn read_u32(b: &[u8], at: &mut usize) -> Result<u32, String> {
    if *at + 4 > b.len() {
        return Err("truncated header".into());
    }
    let v = u32::from_le_bytes([b[*at], b[*at + 1], b[*at + 2], b[*at + 3]]);
    *at += 4;
    Ok(v)
}

impl Weights {
    pub fn load(path: &str) -> Result<Weights, String> {
        let raw = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if raw.len() < 8 || &raw[0..4] != b"RBW1" {
            return Err(format!("{path}: not an RBW1 dump"));
        }
        let mut at = 4usize;
        let count = read_u32(&raw, &mut at)? as usize;
        let mut tensors = Vec::with_capacity(count);
        for _ in 0..count {
            let name_len = read_u32(&raw, &mut at)? as usize;
            if at + name_len > raw.len() {
                return Err("truncated name".into());
            }
            let name = String::from_utf8_lossy(&raw[at..at + name_len]).to_string();
            at += name_len;
            let ndim = read_u32(&raw, &mut at)? as usize;
            let mut dims = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                dims.push(read_u32(&raw, &mut at)? as usize);
            }
            let n = read_u32(&raw, &mut at)? as usize;
            let bytes = n * 4;
            if at + bytes > raw.len() {
                return Err(format!("truncated payload for {name}"));
            }
            let data: Vec<f32> = raw[at..at + bytes]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            at += bytes;
            let want: usize = dims.iter().product();
            if want != data.len() {
                return Err(format!("{name}: shape says {want}, payload {}", data.len()));
            }
            tensors.push((name, Tensor { dims, data }));
        }
        Ok(Weights { tensors })
    }

    pub fn find(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|(n, _)| n == name).map(|(_, t)| t)
    }

    /// A tensor this port cannot work without. A missing one is a porting bug,
    /// not a runtime condition, so it stops with the name in the message.
    pub fn need(&self, name: &str) -> &[f32] {
        match self.find(name) {
            Some(t) => &t.data,
            None => panic!("the checkpoint has no tensor named {name}"),
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.find(name).is_some()
    }

    pub fn scalar(&self, name: &str) -> f32 {
        self.need(name)[0]
    }
}
