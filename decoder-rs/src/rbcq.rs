//! Loader for `rbcq-v1` quantized writer checkpoints (`*.rbcq` + `*.manifest.json`)
//! exported by `training/writer/export_rbcq.py`.
//!
//! Zero external dependencies: includes a minimal JSON parser tailored to the
//! `rbcq-v1` manifest schema and validates magic, version, bit-width, total byte
//! size, tensor count, and per-tensor byte layouts.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::cq::{CqBits, CqMatrix, CQ_GROUP_SIZE};

const RBCQ_V1_MAGIC: &[u8; 4] = b"RBCQ";
const RBCQ_V1_HEADER_BYTES: usize = 12;

#[derive(Debug, Clone)]
pub struct RbcqTensorMeta {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub nbytes: usize,
    pub groups_per_row: usize,
}

#[derive(Debug, Clone)]
pub struct RbcqManifest {
    pub format: String,
    pub bits: u32,
    pub cq_group_size: usize,
    pub step: u64,
    pub binary_file: String,
    pub total_bytes: usize,
    pub tensors: Vec<RbcqTensorMeta>,
}

#[derive(Debug, Clone)]
pub enum RbcqTensor {
    Cq(CqMatrix),
    F16 { shape: Vec<usize>, data: Vec<u16> },
}

#[derive(Debug, Clone)]
pub struct RbcqV1Bundle {
    pub manifest: RbcqManifest,
    pub tensors: HashMap<String, RbcqTensor>,
}

impl RbcqV1Bundle {
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn cq_tensor_count(&self) -> usize {
        self.tensors
            .values()
            .filter(|t| matches!(t, RbcqTensor::Cq(_)))
            .count()
    }

    pub fn f16_tensor_count(&self) -> usize {
        self.tensors
            .values()
            .filter(|t| matches!(t, RbcqTensor::F16 { .. }))
            .count()
    }
}

/// Load and verify an `rbcq-v1` binary + JSON manifest pair.
pub fn load_rbcq_v1<P1: AsRef<Path>, P2: AsRef<Path>>(
    bin_path: P1,
    manifest_path: P2,
) -> Result<RbcqV1Bundle, String> {
    let manifest_text = fs::read_to_string(manifest_path.as_ref())
        .map_err(|e| format!("failed to read manifest {:?}: {e}", manifest_path.as_ref()))?;
    let manifest = parse_manifest(&manifest_text)?;

    if manifest.format != "rbcq-v1" {
        return Err(format!(
            "unsupported manifest format: {:?} (expected \"rbcq-v1\")",
            manifest.format
        ));
    }
    if manifest.cq_group_size != CQ_GROUP_SIZE {
        return Err(format!(
            "unsupported cq_group_size: {} (expected {CQ_GROUP_SIZE})",
            manifest.cq_group_size
        ));
    }

    let bin = fs::read(bin_path.as_ref())
        .map_err(|e| format!("failed to read binary {:?}: {e}", bin_path.as_ref()))?;
    if bin.len() < RBCQ_V1_HEADER_BYTES {
        return Err(format!(
            "rbcq binary too small: {} bytes (need >= {RBCQ_V1_HEADER_BYTES})",
            bin.len()
        ));
    }
    if &bin[0..4] != RBCQ_V1_MAGIC {
        return Err(format!("invalid rbcq magic: {:?}", &bin[0..4]));
    }
    let version = u32::from_le_bytes([bin[4], bin[5], bin[6], bin[7]]);
    if version != 1 {
        return Err(format!("unsupported rbcq version: {version} (expected 1)"));
    }
    let header_bits = u32::from_le_bytes([bin[8], bin[9], bin[10], bin[11]]);
    if header_bits != manifest.bits {
        return Err(format!(
            "rbcq bits mismatch: header={header_bits}, manifest={}",
            manifest.bits
        ));
    }
    if bin.len() != manifest.total_bytes {
        return Err(format!(
            "rbcq total_bytes mismatch: file={} bytes, manifest={}",
            bin.len(),
            manifest.total_bytes
        ));
    }

    let mut tensors = HashMap::with_capacity(manifest.tensors.len());
    let mut accounted_bytes = RBCQ_V1_HEADER_BYTES;

    for meta in &manifest.tensors {
        let end = meta
            .offset
            .checked_add(meta.nbytes)
            .ok_or_else(|| format!("offset overflow for tensor {}", meta.name))?;
        if end > bin.len() {
            return Err(format!(
                "tensor {} slice [{}..{}] exceeds file size {}",
                meta.name,
                meta.offset,
                end,
                bin.len()
            ));
        }
        let raw = &bin[meta.offset..end];
        let tensor = match meta.dtype.as_str() {
            "f16" => {
                let numel: usize = meta.shape.iter().copied().product();
                let expected = numel * 2;
                if meta.nbytes != expected {
                    return Err(format!(
                        "f16 tensor {} nbytes mismatch: got {}, expected {} for shape {:?}",
                        meta.name, meta.nbytes, expected, meta.shape
                    ));
                }
                let mut data = Vec::with_capacity(numel);
                for chunk in raw.chunks_exact(2) {
                    data.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
                RbcqTensor::F16 {
                    shape: meta.shape.clone(),
                    data,
                }
            }
            "cq2" | "cq3" | "cq4" => {
                let bits = match meta.dtype.as_str() {
                    "cq2" => CqBits::Two,
                    "cq3" => CqBits::Three,
                    "cq4" => CqBits::Four,
                    _ => unreachable!(),
                };
                if meta.shape.len() != 2 {
                    return Err(format!(
                        "CQ tensor {} must be 2D, got shape {:?}",
                        meta.name, meta.shape
                    ));
                }
                let rows = meta.shape[0];
                let cols = meta.shape[1];
                let expected_groups = cols.div_ceil(CQ_GROUP_SIZE);
                if meta.groups_per_row != expected_groups {
                    return Err(format!(
                        "CQ tensor {} groups_per_row mismatch: got {}, expected {}",
                        meta.name, meta.groups_per_row, expected_groups
                    ));
                }
                let row_norm_bytes = expected_groups * 2;
                let row_packed_bytes = expected_groups * bits.packed_group_bytes();
                let row_stride = row_norm_bytes + row_packed_bytes;
                let expected_nbytes = rows * row_stride;
                if meta.nbytes != expected_nbytes {
                    return Err(format!(
                        "CQ tensor {} nbytes mismatch: got {}, expected {}",
                        meta.name, meta.nbytes, expected_nbytes
                    ));
                }
                let mut norms = Vec::with_capacity(rows * expected_groups);
                let mut packed = Vec::with_capacity(rows * row_packed_bytes);
                for r in 0..rows {
                    let row_slice = &raw[r * row_stride..(r + 1) * row_stride];
                    for chunk in row_slice[..row_norm_bytes].chunks_exact(2) {
                        norms.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                    }
                    packed.extend_from_slice(&row_slice[row_norm_bytes..]);
                }
                RbcqTensor::Cq(CqMatrix {
                    rows,
                    cols,
                    groups_per_row: expected_groups,
                    bits,
                    norms,
                    packed,
                })
            }
            other => {
                return Err(format!(
                    "unsupported dtype {other:?} for tensor {}",
                    meta.name
                ));
            }
        };

        if tensors.insert(meta.name.clone(), tensor).is_some() {
            return Err(format!("duplicate tensor name in manifest: {}", meta.name));
        }
        accounted_bytes += meta.nbytes;
    }

    if accounted_bytes != manifest.total_bytes {
        return Err(format!(
            "sum of header + tensor nbytes ({accounted_bytes}) != manifest.total_bytes ({})",
            manifest.total_bytes
        ));
    }

    Ok(RbcqV1Bundle { manifest, tensors })
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON parser for `rbcq-v1` manifests
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum JsonVal {
    Str(String),
    Num(u64),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
    Bool,
    Null,
}

impl JsonVal {
    fn as_obj(&self) -> Result<&[(String, JsonVal)], String> {
        match self {
            JsonVal::Obj(v) => Ok(v),
            _ => Err("expected JSON object".into()),
        }
    }
    fn as_arr(&self) -> Result<&[JsonVal], String> {
        match self {
            JsonVal::Arr(v) => Ok(v),
            _ => Err("expected JSON array".into()),
        }
    }
    fn as_str(&self) -> Result<&str, String> {
        match self {
            JsonVal::Str(s) => Ok(s),
            _ => Err("expected JSON string".into()),
        }
    }
    fn as_u64(&self) -> Result<u64, String> {
        match self {
            JsonVal::Num(n) => Ok(*n),
            _ => Err("expected JSON non-negative integer".into()),
        }
    }
    fn get(&self, key: &str) -> Result<&JsonVal, String> {
        let obj = self.as_obj()?;
        obj.iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
            .ok_or_else(|| format!("missing JSON key {key:?}"))
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, ch: u8) -> Result<(), String> {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&ch) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!(
                "expected '{}' at byte {}",
                ch as char, self.pos
            ))
        }
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => {
                self.consume_lit(b"true")?;
                Ok(JsonVal::Bool)
            }
            Some(b'f') => {
                self.consume_lit(b"false")?;
                Ok(JsonVal::Bool)
            }
            Some(b'n') => {
                self.consume_lit(b"null")?;
                Ok(JsonVal::Null)
            }
            Some(c) if c.is_ascii_digit() => self.parse_u64().map(JsonVal::Num),
            other => Err(format!("unexpected JSON token {other:?} at byte {}", self.pos)),
        }
    }

    fn consume_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("unexpected literal at byte {}", self.pos))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err("unterminated escape in JSON string".into());
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => return Err(format!("unsupported escape \\{} in JSON", esc as char)),
                    }
                }
                _ => out.push(b as char),
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid utf8 in number".to_string())?;
        s.parse::<u64>()
            .map_err(|e| format!("invalid integer {s:?}: {e}"))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                other => return Err(format!("expected ',' or ']', got {other:?}")),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.expect(b'{')?;
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            let key = self.parse_str()?;
            self.expect(b':')?;
            let val = self.parse_val()?;
            entries.push((key, val));
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                other => return Err(format!("expected ',' or '}}', got {other:?}")),
            }
        }
    }
}

fn parse_manifest(text: &str) -> Result<RbcqManifest, String> {
    let mut parser = JsonParser::new(text);
    let root = parser.parse_val()?;
    let format = root.get("format")?.as_str()?.to_string();
    let bits = root.get("bits")?.as_u64()? as u32;
    let cq_group_size = root.get("cq_group_size")?.as_u64()? as usize;
    let step = root.get("step")?.as_u64()?;
    let binary_file = root.get("binary_file")?.as_str()?.to_string();
    let total_bytes = root.get("total_bytes")?.as_u64()? as usize;

    let tensors_arr = root.get("tensors")?.as_arr()?;
    let mut tensors = Vec::with_capacity(tensors_arr.len());
    for item in tensors_arr {
        let name = item.get("name")?.as_str()?.to_string();
        let dtype = item.get("dtype")?.as_str()?.to_string();
        let shape_arr = item.get("shape")?.as_arr()?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(d.as_u64()? as usize);
        }
        let offset = item.get("offset")?.as_u64()? as usize;
        let nbytes = item.get("nbytes")?.as_u64()? as usize;
        let groups_per_row = item.get("groups_per_row")?.as_u64()? as usize;
        tensors.push(RbcqTensorMeta {
            name,
            dtype,
            shape,
            offset,
            nbytes,
            groups_per_row,
        });
    }

    Ok(RbcqManifest {
        format,
        bits,
        cq_group_size,
        step,
        binary_file,
        total_bytes,
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cq::f32_to_f16;

    #[test]
    fn roundtrip_synthetic_rbcq_v1() {
        let rows = 16usize;
        let cols = 128usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.013).sin())
            .collect();
        let cq = CqMatrix::quantize(&w, rows, cols, CqBits::Three);

        let mut bin = Vec::new();
        bin.extend_from_slice(b"RBCQ");
        bin.extend_from_slice(&1u32.to_le_bytes());
        bin.extend_from_slice(&3u32.to_le_bytes());

        // Tensor 0: f16 bias [16]
        let off0 = bin.len();
        for r in 0..rows {
            bin.extend_from_slice(&f32_to_f16(r as f32 * 0.1).to_le_bytes());
        }
        let nbytes0 = bin.len() - off0;

        // Tensor 1: cq3 weight [16, 128]
        let off1 = bin.len();
        let gpr = cq.groups_per_row;
        let row_packed = gpr * CqBits::Three.packed_group_bytes();
        for r in 0..rows {
            for g in 0..gpr {
                bin.extend_from_slice(&cq.norms[r * gpr + g].to_le_bytes());
            }
            bin.extend_from_slice(&cq.packed[r * row_packed..(r + 1) * row_packed]);
        }
        let nbytes1 = bin.len() - off1;
        let total_bytes = bin.len();

        let manifest = format!(
            r#"{{
  "format": "rbcq-v1",
  "bits": 3,
  "cq_group_size": 128,
  "step": 42,
  "binary_file": "test.rbcq",
  "total_bytes": {total_bytes},
  "tensors": [
    {{
      "name": "enc.bias",
      "dtype": "f16",
      "shape": [{rows}],
      "offset": {off0},
      "nbytes": {nbytes0},
      "groups_per_row": 0
    }},
    {{
      "name": "writer.proj.weight",
      "dtype": "cq3",
      "shape": [{rows}, {cols}],
      "offset": {off1},
      "nbytes": {nbytes1},
      "groups_per_row": {gpr}
    }}
  ]
}}"#
        );

        let dir = std::env::temp_dir().join("rebar_rbcq_v1_test");
        let _ = fs::create_dir_all(&dir);
        let bin_path = dir.join("test.rbcq");
        let man_path = dir.join("test.manifest.json");
        fs::write(&bin_path, &bin).unwrap();
        fs::write(&man_path, &manifest).unwrap();

        let bundle = load_rbcq_v1(&bin_path, &man_path).expect("load_rbcq_v1 failed");
        assert_eq!(bundle.tensor_count(), 2);
        assert_eq!(bundle.cq_tensor_count(), 1);
        assert_eq!(bundle.f16_tensor_count(), 1);
        assert_eq!(bundle.manifest.step, 42);

        let loaded_cq = match bundle.tensors.get("writer.proj.weight").unwrap() {
            RbcqTensor::Cq(m) => m,
            _ => panic!("expected Cq tensor"),
        };
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).cos()).collect();
        let mut y_ref = vec![0.0f32; rows];
        let mut y_got = vec![0.0f32; rows];
        cq.matvec(&x, &mut y_ref);
        loaded_cq.matvec(&x, &mut y_got);
        for r in 0..rows {
            assert!((y_ref[r] - y_got[r]).abs() < 1e-5);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_writer_350m_cq3_if_present() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("models/writer_350m");
        let bin_path = root.join("writer_350m_cq3.rbcq");
        let man_path = root.join("writer_350m_cq3.manifest.json");
        if !bin_path.exists() || !man_path.exists() {
            return;
        }
        let bundle = load_rbcq_v1(&bin_path, &man_path).expect("failed to load writer_350m_cq3");
        assert_eq!(bundle.manifest.format, "rbcq-v1");
        assert_eq!(bundle.manifest.bits, 3);
        assert_eq!(bundle.tensor_count(), bundle.manifest.tensors.len());
        assert!(bundle.cq_tensor_count() > 0);
        assert!(bundle.f16_tensor_count() > 0);
    }
}
