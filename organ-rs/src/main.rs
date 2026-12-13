//! rebar-organ CLI: init / ingest / delete / search / fetch / stats /
//! train-learned / sheet-info / context over an archive directory.

use std::path::Path;
use std::process::ExitCode;

use rebar_organ::{json_str, Archive, IngestOptions, Query, SourceRef};

fn main() -> ExitCode {
    #[cfg(unix)]
    unsafe {
        extern "C" {
            fn signal(signum: i32, handler: usize) -> usize;
        }
        signal(13, 0);
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn err(s: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(std::io::Error::new(std::io::ErrorKind::InvalidInput, s.into()))
}

fn usage() -> Box<dyn std::error::Error> {
    err("usage:\n  rebar-organ init <archive> [--shards N]\n  rebar-organ ingest <archive> <file>... [--id ID] [--collection C] [--owner O] [--tag T]...\n  rebar-organ delete <archive> <doc_id>\n  rebar-organ search <archive> <query...> [--k N] [--json] [--shards N] [--collection C] [--tag T] [--owner O] [--after DATE] [--before DATE]\n  rebar-organ fetch <archive> <doc_id>[@<version>] <start> <end>\n  rebar-organ stats <archive>\n  rebar-organ train-learned <archive> <pairs.tsv> [--epochs N] [--lr F]\n  rebar-organ sheet-info <archive> <doc_id>\n  rebar-organ context <archive> <intent> <query...> [--budget N] [--k N]")
}

#[derive(Default)]
struct Opts {
    id: Option<String>,
    collection: Vec<String>,
    owner: Vec<String>,
    tags: Vec<String>,
    after: Option<String>,
    before: Option<String>,
    k: Option<usize>,
    shards: Option<usize>,
    budget: Option<usize>,
    epochs: Option<usize>,
    lr: Option<f32>,
    json: bool,
    rest: Vec<String>,
}

// Scan args from idx: --name value options anywhere; others appended to rest/files.
// Files vs query rest separated by caller via return field order: all bare
// args land in `rest` in order; ingest treats rest as files.
fn scan(args: &[String], from: usize) -> Result<Opts, Box<dyn std::error::Error>> {
    let mut o = Opts::default();
    let mut i = from;
    while i < args.len() {
        match args[i].as_str() {
            "--id" => { i += 1; o.id = Some(args.get(i).cloned().ok_or_else(|| err("--id needs a value"))?); }
            "--collection" => { i += 1; o.collection.push(args.get(i).cloned().ok_or_else(|| err("--collection needs a value"))?); }
            "--owner" => { i += 1; o.owner.push(args.get(i).cloned().ok_or_else(|| err("--owner needs a value"))?); }
            "--tag" => { i += 1; o.tags.push(args.get(i).cloned().ok_or_else(|| err("--tag needs a value"))?); }
            "--after" => { i += 1; o.after = Some(args.get(i).cloned().ok_or_else(|| err("--after needs a value"))?); }
            "--before" => { i += 1; o.before = Some(args.get(i).cloned().ok_or_else(|| err("--before needs a value"))?); }
            "--k" => { i += 1; o.k = Some(args.get(i).cloned().ok_or_else(|| err("--k needs a value"))?.parse().map_err(|_| err("bad --k value"))?); }
            "--shards" => { i += 1; o.shards = Some(args.get(i).cloned().ok_or_else(|| err("--shards needs a value"))?.parse().map_err(|_| err("bad --shards value"))?); }
            "--budget" => { i += 1; o.budget = Some(args.get(i).cloned().ok_or_else(|| err("--budget needs a value"))?.parse().map_err(|_| err("bad --budget value"))?); }
            "--epochs" => { i += 1; o.epochs = Some(args.get(i).cloned().ok_or_else(|| err("--epochs needs a value"))?.parse().map_err(|_| err("bad --epochs value"))?); }
            "--lr" => { i += 1; o.lr = Some(args.get(i).cloned().ok_or_else(|| err("--lr needs a value"))?.parse().map_err(|_| err("bad --lr value"))?); }
            "--json" => o.json = true,
            other => o.rest.push(other.to_string()),
        }
        i += 1;
    }
    Ok(o)
}

fn is_sheet_path(p: &str) -> bool {
    let l = p.to_lowercase();
    l.ends_with(".csv") || l.ends_with(".tsv") || l.ends_with(".xlsx") || l.ends_with(".xlsm")
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        return Err(usage());
    }
    let cmd = args[0].as_str();
    let root = Path::new(&args[1]);
    match cmd {
        "init" => {
            let o = scan(&args, 2)?;
            Archive::create_with_shards(root, o.shards.unwrap_or(16))?;
            println!("{}", root.display());
            Ok(())
        }
        "ingest" => {
            let o = scan(&args, 2)?;
            if o.rest.is_empty() {
                return Err(err("ingest needs at least one file"));
            }
            if o.id.is_some() && o.rest.len() > 1 {
                return Err(err("--id applies to a single file"));
            }
            let opts = IngestOptions {
                collection: o.collection.first().cloned().unwrap_or_default(),
                owner: o.owner.first().cloned().unwrap_or_default(),
                tags: o.tags.clone(),
            };
            let mut arch = Archive::open(root)?;
            arch.set_defer_save(true);
            for f in &o.rest {
                let m = if is_sheet_path(f) {
                    arch.ingest_sheet(Path::new(f), o.id.as_deref(), &opts)?
                } else {
                    arch.ingest_with(Path::new(f), o.id.as_deref(), &opts)?
                };
                println!("{}@v{} ({} bytes kind={})", m.id, m.version, m.len, m.kind);
            }
            arch.flush()?;
            Ok(())
        }
        "delete" => {
            if args.len() != 3 {
                return Err(usage());
            }
            let mut arch = Archive::open(root)?;
            let n = arch.delete(&args[2])?;
            println!("deleted {} versions of {}", n, args[2]);
            Ok(())
        }
        "search" => {
            let o = scan(&args, 2)?;
            if o.rest.is_empty() {
                return Err(err("search needs a query"));
            }
            let mut query = Query::parse(&o.rest.join(" "));
            for c in &o.collection { query.scope.collections.push(c.clone()); }
            for t in &o.tags { query.scope.tags_any.push(t.clone()); }
            for ow in &o.owner { query.scope.owners.push(ow.clone()); }
            if o.after.is_some() { query.scope.after = o.after.clone(); }
            if o.before.is_some() { query.scope.before = o.before.clone(); }
            let k = o.k.unwrap_or(10);
            let arch = Archive::open(root)?;
            let hits = match o.shards {
                Some(n) => arch.search_scoped(&query.text, k, &query.scope, n),
                None => arch.search_query(&query, k),
            };
            if o.json {
                print!("[");
                for (idx, h) in hits.iter().enumerate() {
                    if idx > 0 { print!(","); }
                    let bytes = arch.fetch(&h.source)?;
                    let text = String::from_utf8_lossy(&bytes);
                    let (text, truncated) = match text.char_indices().nth(2000) {
                        Some((cut, _)) => (&text[..cut], true),
                        None => (&text[..], false),
                    };
                    let chans: Vec<String> = h.channels.iter().map(|c| json_str(c)).collect();
                    print!(
                        "{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{},\"score\":{:.6},\"channels\":[{}],\"truncated\":{},\"text\":{}}}",
                        json_str(&h.source.doc_id), h.source.version, h.source.start, h.source.end,
                        json_str(&h.source.section), h.score, chans.join(","),
                        truncated, json_str(text),
                    );
                }
                println!("]");
            } else if hits.is_empty() {
                println!("(no hits)");
            } else {
                for (idx, h) in hits.iter().enumerate() {
                    let s = &h.source;
                    println!(
                        "{}. {:.6} {}@v{} [{}:{}] {} [{}]",
                        idx + 1, h.score, s.doc_id, s.version, s.start, s.end,
                        s.section, h.channels.join(",")
                    );
                    let bytes = arch.fetch(s)?;
                    let text = String::from_utf8_lossy(&bytes);
                    let preview: String = text.chars().take(160).collect();
                    println!("   {}", preview.replace('\n', " "));
                }
            }
            Ok(())
        }
        "fetch" => {
            if args.len() != 5 {
                return Err(usage());
            }
            let arch = Archive::open(root)?;
            let (doc_id, version) = match args[2].rsplit_once('@') {
                Some((d, v)) => (d.to_string(), v.parse::<u32>().map_err(|_| err("bad @version"))?),
                None => (args[2].clone(), 1),
            };
            let start: u64 = args[3].parse().map_err(|_| err("bad start"))?;
            let end: u64 = args[4].parse().map_err(|_| err("bad end"))?;
            let r = SourceRef { doc_id, version, start, end, section: String::new() };
            let bytes = arch.fetch(&r)?;
            use std::io::Write;
            std::io::stdout().write_all(&bytes)?;
            Ok(())
        }
        "stats" => {
            let arch = Archive::open(root)?;
            let (docs, sections, tiles, key_bytes) = arch.stats();
            println!("documents={docs}");
            println!("sections={sections}");
            println!("tiles={tiles}");
            println!("key_bytes={key_bytes}");
            println!("shards={}", arch.shard_count());
            for d in arch.docs() {
                println!("doc {}@v{} len={} fp={:016x} collection={} owner={} tags={} kind={}",
                    d.id, d.version, d.len, d.fingerprint, d.collection, d.owner, d.tags.join(","), d.kind);
            }
            Ok(())
        }
        "train-learned" => {
            let o = scan(&args, 2)?;
            if o.rest.is_empty() {
                return Err(err("train-learned needs a pairs.tsv"));
            }
            let mut arch = Archive::open(root)?;
            let rep = arch.train_learned(Path::new(&o.rest[0]), o.epochs.unwrap_or(60), o.lr.unwrap_or(0.08))?;
            println!("train_pairs={} heldout_pairs={}", rep.train_pairs, rep.heldout_pairs);
            println!("train_acc_before={:.3} train_acc_after={:.3} heldout_acc_after={:.3}", rep.train_acc_before, rep.train_acc_after, rep.heldout_acc_after);
            println!("threshold={:.3}", rep.threshold);
            if rep.train_acc_after < rep.train_acc_before {
                return Err(err("training regressed train accuracy"));
            }
            Ok(())
        }
        "sheet-info" => {
            if args.len() != 3 {
                return Err(usage());
            }
            let arch = Archive::open(root)?;
            match arch.load_sheet(&args[2]) {
                None => Err(err(format!("no sheet workbook for {}", args[2]))),
                Some(wb) => {
                    println!("workbook {}@v{}", wb.id, wb.version);
                    for sh in &wb.sheets {
                        println!("sheet {} cells={} max={}x{}", sh.name, sh.cell_count(), sh.max_row(), sh.max_col());
                        let t = rebar_organ::sheet::infer_table(sh, &sh.name);
                        println!("  table {} range={}", t.name, t.range());
                        for c in &t.columns {
                            println!("  column {} {:?} ({})", c.name, c.typ, rebar_organ::sheet::col_letters(c.col));
                        }
                    }
                    for (n, r) in &wb.named_ranges {
                        println!("named_range {} = {}", n, r);
                    }
                    Ok(())
                }
            }
        }
        "context" => {
            let o = scan(&args, 2)?;
            if o.rest.len() < 2 {
                return Err(err("context needs <intent> <query...>"));
            }
            let intent = o.rest[0].clone();
            let query = Query::parse(&o.rest[1..].join(" "));
            let arch = Archive::open(root)?;
            let hits = arch.search_query(&query, o.k.unwrap_or(10));
            let pkg = if hits.is_empty() {
                rebar_organ::context::ContextPackage::abstain(&intent, &query.text)
            } else {
                rebar_organ::context::ContextPackage::build(
                    &arch, &intent, &query.text, &hits, o.budget.unwrap_or(8192), Vec::new())?
            };
            println!("{}", pkg.to_json());
            Ok(())
        }
        _ => Err(usage()),
    }
}
