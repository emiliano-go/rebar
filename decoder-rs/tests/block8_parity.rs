//! End to end: the row-packed block sweep must produce the same logits bytes
//! as the 4x16 kernel it replaces. The two kernels are selected by a process
//! flag read once, so the comparison runs the `logits` binary twice, in
//! separate processes, and compares its output byte for byte. The hand kernel
//! is what the flag changes, so RB_GEMM=0 is set: with the packed GEMM path on
//! neither process reaches `matmat_range`.

use std::io::Write;
use std::process::{Command, Stdio};

fn dump() -> Option<&'static str> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../models/rebar-intent-v3d.pt.rs.bin"
    );
    std::path::Path::new(path).exists().then_some(path)
}

fn run(path: &str, chunk: usize, block8: bool) -> Vec<u8> {
    let toks: Vec<u16> = (0..300).map(|i| (32 + (i * 37) % 200) as u16).collect();
    let mut input = Vec::with_capacity(toks.len() * 2);
    for t in toks {
        input.extend_from_slice(&t.to_le_bytes());
    }
    let mut child = Command::new(env!("CARGO_BIN_EXE_logits"))
        .arg(path)
        .arg(chunk.to_string())
        .env("RB_GEMM", "0")
        .env("RB_THREADS", "4")
        .env("RB_MATMAT_BLOCK8", if block8 { "1" } else { "0" })
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn logits");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(&input)
        .expect("write tokens");
    let out = child.wait_with_output().expect("wait logits");
    assert!(out.status.success(), "logits exited {}", out.status);
    out.stdout
}

#[test]
fn block8_logits_are_byte_identical() {
    let Some(path) = dump() else { return };
    for chunk in [64usize, 8] {
        let off = run(path, chunk, false);
        let on = run(path, chunk, true);
        assert!(!off.is_empty(), "chunk {chunk}: no logits");
        assert_eq!(
            off.len(),
            on.len(),
            "chunk {chunk}: logits byte count changed"
        );
        assert_eq!(off, on, "chunk {chunk}: block8 changed the logits");
    }
}
