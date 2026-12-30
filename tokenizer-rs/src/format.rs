//! On-disk layout for precompiled compact tokenizers (`.rtok`).

pub const MAGIC: &[u8; 8] = b"RTOK1\0\0\0";
pub const VERSION: u32 = 1;
pub const HEADER_LEN: usize = 64 + 8 * 16;

pub const KIND_BPE: u32 = 0;
pub const KIND_WORDPIECE: u32 = 1;
pub const KIND_UNIGRAM: u32 = 2;

pub const SEC_META: usize = 0;
pub const SEC_CONFIG: usize = 1;
pub const SEC_ADDED: usize = 2;
pub const SEC_VOCAB: usize = 3;
pub const SEC_OFFSETS: usize = 4;
pub const SEC_LOOKUP: usize = 5;
pub const SEC_SCORES: usize = 6;
pub const SEC_MERGES: usize = 7;
pub const N_SECTIONS: usize = 8;

#[derive(Debug, Clone)]
pub struct Header {
    pub version: u32,
    pub kind: u32,
    pub vocab_count: u32,
    pub lookup_cap: u32,
    pub merge_cap: u32,
    pub sha256: [u8; 32],
    pub sections: [(u64, u64); N_SECTIONS],
}

pub fn fnv1a(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c9dc5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h
}

pub fn hash_pair(key: u64) -> u32 {
    fnv1a(&key.to_le_bytes())
}

pub fn read_u32(bytes: &[u8], off: usize) -> Result<u32, String> {
    let b = bytes.get(off..off + 4).ok_or("truncated u32")?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

pub fn read_u64(bytes: &[u8], off: usize) -> Result<u64, String> {
    let b = bytes.get(off..off + 8).ok_or("truncated u64")?;
    Ok(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

pub fn parse_header(bytes: &[u8]) -> Result<Header, String> {
    if bytes.len() < HEADER_LEN {
        return Err("truncated rtok header".into());
    }
    if &bytes[0..8] != MAGIC {
        return Err("not a RTOK1 file".into());
    }
    let version = read_u32(bytes, 8)?;
    if version != VERSION {
        return Err(format!("unsupported rtok version {version}"));
    }
    let kind = read_u32(bytes, 12)?;
    let vocab_count = read_u32(bytes, 16)?;
    let lookup_cap = read_u32(bytes, 20)?;
    let merge_cap = read_u32(bytes, 24)?;
    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(&bytes[32..64]);
    let mut sections = [(0u64, 0u64); N_SECTIONS];
    for (i, slot) in sections.iter_mut().enumerate() {
        let base = 64 + i * 16;
        let off = read_u64(bytes, base)?;
        let len = read_u64(bytes, base + 8)?;
        if (off as usize).checked_add(len as usize).map_or(true, |e| e > bytes.len()) {
            return Err(format!("section {i} out of bounds"));
        }
        *slot = (off, len);
    }
    Ok(Header {
        version,
        kind,
        vocab_count,
        lookup_cap,
        merge_cap,
        sha256,
        sections,
    })
}

pub fn build_header(
    kind: u32,
    vocab_count: u32,
    lookup_cap: u32,
    merge_cap: u32,
    sha256: [u8; 32],
    sections: [(u64, u64); N_SECTIONS],
) -> Vec<u8> {
    let mut out = vec![0u8; HEADER_LEN];
    out[0..8].copy_from_slice(MAGIC);
    out[8..12].copy_from_slice(&VERSION.to_le_bytes());
    out[12..16].copy_from_slice(&kind.to_le_bytes());
    out[16..20].copy_from_slice(&vocab_count.to_le_bytes());
    out[20..24].copy_from_slice(&lookup_cap.to_le_bytes());
    out[24..28].copy_from_slice(&merge_cap.to_le_bytes());
    out[32..64].copy_from_slice(&sha256);
    for (i, (off, len)) in sections.iter().enumerate() {
        let base = 64 + i * 16;
        out[base..base + 8].copy_from_slice(&off.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&len.to_le_bytes());
    }
    out
}

pub fn next_pow2(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut p = 1usize;
    while p < n {
        p <<= 1;
    }
    p
}
