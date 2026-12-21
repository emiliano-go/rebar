use super::*;

/// The shipped arm's dump when the test runs from a full checkout.
fn shipped_dump() -> Option<&'static str> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../models/rebar-intent-v3d.pt.rs.bin"
    );
    std::path::Path::new(path).exists().then_some(path)
}

fn identity(d: usize) -> Vec<f32> {
    let mut m = vec![0f32; d * d];
    for i in 0..d {
        m[i * d + i] = 1.0;
    }
    m
}

/// A scratch path for a generated fixture. The repository's target tree
/// is used instead of the system temp directory: /tmp is a tmpfs shared
/// with every session on this machine, and when it fills a fixture write
/// fails as if the test were wrong.
fn test_tmp(tag: &str) -> String {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-tmp");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("{tag}-{}.bin", std::process::id()))
        .to_string_lossy()
        .into_owned()
}

/// Build a one-float-per-tensor RBW1 dump so the loader can be exercised
/// without a checkpoint.
fn dump_with(tag: &str, entries: &[(&str, f32)]) -> String {
    let mut bytes = b"RBW1".to_vec();
    bytes.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (name, value) in entries {
        bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let path = test_tmp(&format!("rbw-{tag}"));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Append tensors to the shipped dump: the loader's optional-feature
/// shapes are checked against the real trunk geometry, and the base dump
/// is already on disk. The RBW1 format is a count followed by
/// self-delimiting tensor records, so appending and bumping the count is
/// the same file the Python dumper would have written.
fn aug_dump(tag: &str, extra: &[(&str, Vec<usize>, Vec<f32>)]) -> Option<String> {
    let base = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../models/rebar-intent-v3d.pt.rs.bin"
    );
    let mut bytes = std::fs::read(base).ok()?;
    let count = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    bytes[4..8].copy_from_slice(&(count + extra.len() as u32).to_le_bytes());
    for (name, dims, data) in extra {
        bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for dim in dims {
            bytes.extend_from_slice(&(*dim as u32).to_le_bytes());
        }
        assert_eq!(dims.iter().product::<usize>(), data.len());
        bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let path = test_tmp(&format!("rbw-aug-{tag}"));
    std::fs::write(&path, bytes).unwrap();
    Some(path)
}

/// Everything the copy gate and the engram need, with the trunk's own
/// width: one hidden unit and a few buckets keep the fixture small.
fn optional_tensors(d: usize) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
    let in_n = VOCAB + d + 1;
    let mut w0 = vec![0f32; 2 * in_n];
    for j in 0..in_n {
        w0[j] = ((j as f32) * 0.01).sin();
        w0[in_n + j] = ((j as f32) * 0.02).cos();
    }
    let buckets = 4;
    let mut tables = Vec::new();
    for o in 0..3 {
        for h in 0..buckets {
            for s in 0..4 {
                tables.push((o as f32 + 1.0) * 0.1 * (h as f32 + 1.0) + s as f32 * 0.01);
            }
        }
    }
    let mut projs = Vec::new();
    for o in 0..3 {
        for v in 0..VOCAB {
            for s in 0..4 {
                projs.push(((v + s + o) % 7) as f32 * 0.05);
            }
        }
    }
    vec![
        ("copy_gate.net.0.weight", vec![2, in_n], w0),
        ("copy_gate.net.0.bias", vec![2], vec![0.1, -0.2]),
        ("copy_gate.net.2.weight", vec![1, 2], vec![0.3, -0.4]),
        ("copy_gate.net.2.bias", vec![1], vec![0.05]),
        (
            "engram.tables.0.weight",
            vec![buckets, 4],
            tables[..16].to_vec(),
        ),
        (
            "engram.tables.1.weight",
            vec![buckets, 4],
            tables[16..32].to_vec(),
        ),
        (
            "engram.tables.2.weight",
            vec![buckets, 4],
            tables[32..].to_vec(),
        ),
        (
            "engram.proj.0.weight",
            vec![VOCAB, 4],
            projs[..VOCAB * 4].to_vec(),
        ),
        (
            "engram.proj.1.weight",
            vec![VOCAB, 4],
            projs[VOCAB * 4..2 * VOCAB * 4].to_vec(),
        ),
        (
            "engram.proj.2.weight",
            vec![VOCAB, 4],
            projs[2 * VOCAB * 4..].to_vec(),
        ),
        ("engram.proj.1.bias", vec![VOCAB], vec![0.01; VOCAB]),
    ]
}

/// A residual engram fixture (`model/engram.py`): two orders of two
/// values, one bias-free projection into the trunk width, one gate. The
/// absence of `engram.proj.<i>.weight` is what marks it residual.
fn residual_tensors(d: usize) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
    let buckets = 8;
    let dim = 2;
    let orders = 2;
    let mut tables = Vec::new();
    for o in 0..orders {
        for h in 0..buckets {
            for s in 0..dim {
                tables.push((o as f32 + 1.0) * 0.1 + h as f32 * 0.01 + s as f32 * 0.001);
            }
        }
    }
    let width = dim * orders;
    let mut proj = vec![0f32; d * width];
    for j in 0..d {
        for k in 0..width {
            proj[j * width + k] = ((j + k) % 5) as f32 * 0.01 - 0.02;
        }
    }
    let table = |o: usize| tables[o * buckets * dim..(o + 1) * buckets * dim].to_vec();
    vec![
        ("engram.tables.0.weight", vec![buckets, dim], table(0)),
        ("engram.tables.1.weight", vec![buckets, dim], table(1)),
        ("engram.proj.weight", vec![d, width], proj),
        ("engram.gate", vec![1], vec![1.0]),
    ]
}

/// A shipped-trunk dump augmented with the residual engram fixture, plus
/// the trunk width its projection was built for.
fn residual_dump(tag: &str) -> Option<(String, usize)> {
    let base = shipped_dump()?;
    let d = Decoder::load(base).ok()?.cfg.d;
    let path = aug_dump(tag, &residual_tensors(d))?;
    Some((path, d))
}

fn fill(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (((s >> 8) as f32) / 16777216.0 - 0.5) * scale
        })
        .collect()
}

/// One head's carried keys in logical order.
fn carry_logical(dec: &Decoder, li: usize, hh: usize) -> Vec<f32> {
    let cfg = dec.cfg;
    let mut out = Vec::with_capacity(dec.st.n * cfg.hd);
    for j in 0..dec.st.n {
        let phys = (dec.st.ring0 + j) % cfg.cap;
        let base = (hh * cfg.cap + phys) * cfg.hd;
        out.extend_from_slice(&dec.st.k[li][base..base + cfg.hd]);
    }
    out
}

/// `pack_keys` for a whole stream, independent of the decoder: base-261
/// fold of (id+1) over the trailing eight bytes, newest first, -1 before
/// the eighth.
fn pack8_ref(bytes: &[u16]) -> Vec<i64> {
    let mut keys = Vec::with_capacity(bytes.len());
    for p in 0..bytes.len() {
        if p < 7 {
            keys.push(-1);
        } else {
            let mut key = 0i64;
            for &b in bytes[p - 7..=p].iter().rev() {
                key = key.wrapping_mul(261).wrapping_add(b as i64 + 1);
            }
            keys.push(key);
        }
    }
    keys
}

/// The four 16-bit f32 limbs of `v`, low first: what the dumper writes as
/// `__i64.<name>.0..3` (two's complement, so negatives are all-ones high).
fn i64_limbs(v: i64) -> Vec<f32> {
    (0..4)
        .map(|i| (((v as u64) >> (16 * i)) & 0xFFFF) as f32)
        .collect()
}

/// Geometry and (optionally) a one-tap conv that keeps summary channel 0
/// equal to the first key of each pooled group.
fn summary_extra(
    d: usize,
    heads: usize,
    slots: usize,
    rate: usize,
    sink: usize,
    conv: bool,
) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
    assert_eq!(rate, 2, "the fixture names summary_conv.convs.2");
    let hd = d / heads;
    let mut out: Vec<(&'static str, Vec<usize>, Vec<f32>)> = vec![
        ("__geometry.summary_tiles", vec![1], vec![slots as f32]),
        ("__geometry.summary_rate", vec![1], vec![rate as f32]),
    ];
    if sink > 0 {
        out.push(("__geometry.sink_tiles", vec![1], vec![sink as f32]));
    }
    if conv {
        let mut w = vec![0f32; hd * hd * rate];
        w[0] = 1.0; // out 0 reads in 0 at kernel tap 0
        out.push(("summary_conv.convs.2.weight", vec![hd, hd, rate], w));
        out.push(("summary_conv.convs.2.bias", vec![hd], vec![0.0; hd]));
    }
    out
}

/// Index projections plus a trained-looking table state.
fn index_extra(
    d: usize,
    size: usize,
    tick: i64,
    seed: u32,
) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
    index_extra_width(d, size, tick, seed, d)
}

/// The same index fixture with an explicit table value width, for the
/// byte (1) and logit (VOCAB) modes.
fn index_extra_width(
    d: usize,
    size: usize,
    tick: i64,
    seed: u32,
    vw: usize,
) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
    vec![
        ("idx_proj.weight", vec![d, d], fill(d * d, seed, 0.08)),
        ("idx_gate.weight", vec![1, d], fill(d, seed + 1, 0.2)),
        ("idx_gate.bias", vec![1], vec![0.05]),
        (
            "index_state.table",
            vec![size, vw],
            fill(size * vw, seed + 2, 0.5),
        ),
        ("index_state.seen", vec![size, 1], vec![1.0; size]),
        (
            "index_state.fp",
            vec![size],
            (0..size).map(|i| (i as f32) - 1.0).collect(),
        ),
        (
            "index_state.pos",
            vec![size],
            (0..size).map(|i| (i as f32) * 3.0 - 1.0).collect(),
        ),
        (
            "index_state.age",
            vec![size],
            (0..size).map(|i| (i % 5) as f32).collect(),
        ),
        ("__geometry.index_tick", vec![1], vec![tick as f32]),
    ]
}

/// A persistent index with empty state, for the store/key unit tests.
fn tiny_index(order: usize, ways: usize, size: usize, vw: usize, val: IndexVal) -> PersistentIndex {
    let st = IndexState::new(size, vw, 0);
    PersistentIndex {
        size,
        ways,
        vw,
        val,
        w: 4.0,
        order,
        proj: Vec::new(),
        gate_w: Vec::new(),
        gate_b: 0.0,
        g: 1.0,
        st: st.clone(),
        base: st,
        hist: Vec::new(),
        tile_keys: Vec::new(),
        pending: None,
    }
}

mod infer;
mod kernels;
mod load;
mod serving;
mod summary_index;
mod conv;
