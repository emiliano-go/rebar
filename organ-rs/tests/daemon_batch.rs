//! Daemon protocol gate for the batched search op.
//!
//! Spawns the real `rebar-organ serve` binary over a throwaway archive and
//! speaks the line-delimited JSON protocol: `search_batch` must advertise
//! itself in `ping`, return one hit list per subquery in request order, keep
//! each subquery's document scope, and treat an empty batch as an empty
//! result. The hit lists are compared with the `search` op replies, because a
//! batch that shares work must not change what any subquery returns.
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn tmpdir(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "rebar-organ-it-{}-{}-{}",
        std::process::id(), name,
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn cli(bin: &str, args: &[&str]) {
    let out = Command::new(bin).args(args).output().unwrap();
    assert!(out.status.success(), "rebar-organ {:?} failed: {}",
            args, String::from_utf8_lossy(&out.stderr));
}

/// One request/response exchange with the daemon.
fn ask(stdin: &mut impl Write, stdout: &mut impl BufRead, req: &str) -> serde_json::Value {
    writeln!(stdin, "{req}").unwrap();
    stdin.flush().unwrap();
    let mut line = String::new();
    stdout.read_line(&mut line).unwrap();
    serde_json::from_str(&line).unwrap_or_else(|e| panic!("bad reply {line:?}: {e}"))
}

fn keys(v: &serde_json::Value) -> Vec<(String, u64, u64)> {
    v.as_array().unwrap().iter().map(|h| {
        (h["doc_id"].as_str().unwrap().to_string(),
         h["start"].as_u64().unwrap(), h["end"].as_u64().unwrap())
    }).collect()
}

#[test]
fn daemon_search_batch_matches_search() {
    let bin = env!("CARGO_BIN_EXE_rebar-organ");
    let dir = tmpdir("batch");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    let a = src.join("plumbing.md");
    let b = src.join("harbour.md");
    std::fs::write(&a, "# Plumbing\nThe plumber charge was 42 dollars.\n").unwrap();
    std::fs::write(&b, "# Harbour\nWhen the harbour master leaves the relief team takes over.\n").unwrap();
    let archive = dir.join("archive");
    let archive_s = archive.to_str().unwrap();
    cli(bin, &["init", archive_s]);
    cli(bin, &["ingest", archive_s, a.to_str().unwrap(), b.to_str().unwrap()]);

    let mut child = Command::new(bin)
        .args(["serve", archive_s])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null())
        .spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let ping = ask(&mut stdin, &mut stdout, "{\"op\":\"ping\"}");
    assert!(ping["ops"].as_array().unwrap().iter()
            .any(|o| o == "search_batch"), "ping must advertise search_batch: {ping}");

    let queries = ["plumber charge", "harbour master", "nothing matches"];
    let batch_req = serde_json::json!({
        "op": "search_batch", "k": 5,
        "queries": queries.iter().map(|q| serde_json::json!({"query": q})).collect::<Vec<_>>(),
    }).to_string();
    let batch = ask(&mut stdin, &mut stdout, &batch_req);
    let lists = batch.as_array().unwrap();
    assert_eq!(lists.len(), queries.len(), "{batch}");
    for (q, got) in queries.iter().zip(lists) {
        let one = ask(&mut stdin, &mut stdout,
                      &serde_json::json!({"op":"search","query":q,"k":5}).to_string());
        assert_eq!(keys(got), keys(&one), "batch differs from search for {q:?}");
    }
    assert_eq!(lists[0][0]["doc_id"], "plumbing");
    assert_eq!(lists[1][0]["doc_id"], "harbour");

    // The scope is per subquery, exactly as it is for a single search.
    let scoped = ask(&mut stdin, &mut stdout, &serde_json::json!({
        "op": "search_batch", "k": 5,
        "queries": [{"query": "plumber", "scope": {"doc_ids": ["harbour"]}},
                    {"query": "plumber", "scope": {"doc_ids": ["plumbing"]}}],
    }).to_string());
    assert!(scoped[0].as_array().unwrap().is_empty(), "{scoped}");
    assert!(scoped[1].as_array().unwrap().iter()
            .all(|h| h["doc_id"] == "plumbing"), "{scoped}");

    let empty = ask(&mut stdin, &mut stdout,
                    "{\"op\":\"search_batch\",\"queries\":[],\"k\":5}");
    assert_eq!(empty, serde_json::json!([]));

    drop(stdin);
    let _ = child.wait();
    let _ = std::fs::remove_dir_all(&dir);
}
