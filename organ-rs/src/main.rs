//! rebar-organ CLI: init / ingest / delete / search / fetch / stats /
//! train-learned / sheet-info / context over an archive directory.

use std::path::Path;
use std::process::ExitCode;

use rebar_organ::{json_str, Archive, IngestBlob, IngestItem, IngestOptions, Query, SourceRef};
use rebar_organ::validity::{Claim as VClaim, NewClaim, ValidityStore};

fn main() -> ExitCode {
    #[cfg(unix)]
    unsafe {
        extern "C" {
            fn signal(signum: i32, handler: usize) -> usize;
        }
        signal(13, 0);
    }
    // A panic is a failed request, not an answer: report it by name on the
    // error channel so no caller mistakes a crash for a result.
    match std::panic::catch_unwind(run) {
        Ok(Ok(())) => ExitCode::SUCCESS,
        Ok(Err(e)) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
        Err(payload) => {
            eprintln!("error: organ panic: {}", panic_text(payload));
            ExitCode::FAILURE
        }
    }
}

/// The message a caught panic carried, for a named error instead of a crash.
fn panic_text(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

fn err(s: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(std::io::Error::new(std::io::ErrorKind::InvalidInput, s.into()))
}

fn usage() -> Box<dyn std::error::Error> {
    err("usage:\n  rebar-organ init <archive> [--shards N]\n  rebar-organ ingest <archive> <file>... [--id ID] [--collection C] [--owner O] [--tag T]...\n  rebar-organ delete <archive> <doc_id>\n  rebar-organ search <archive> <query...> [--k N] [--json] [--shards N] [--collection C] [--tag T] [--owner O] [--after DATE] [--before DATE]\n  rebar-organ fetch <archive> <doc_id>[@<version>] <start> <end>\n  rebar-organ compact <archive>\n  rebar-organ stats <archive>\n  rebar-organ salience <archive> [stats|decay|rebuild|flush]\n  rebar-organ consolidate <archive> [--json]\n  rebar-organ cards <archive> [--owner O] [--k N] [--json]\n  rebar-organ train-learned <archive> <pairs.tsv> [--epochs N] [--lr F]\n  rebar-organ sheet-info <archive> <doc_id>\n  rebar-organ context <archive> <intent> <query...> [--budget N] [--k N]
  rebar-organ rounds-info <archive>
  rebar-organ rounds-rebuild <archive>
  rebar-organ rounds-search <archive> <query...> [--k N] [--neighbors N] [--budget B] [--pool N] [--no-expand] [--no-time] [--json] [scope opts]\n  rebar-organ find-definition <archive> <name>\n  rebar-organ py-stems <archive>\n  rebar-organ rerank <archive> <query...> --model PATH [--k N] [--repeat N] [--json]\n  rebar-organ reader-score --model PATH --query Q --doc-text D\n  rebar-organ events <archive> <search|profile|aggregate|timeline> <query...> [--k N] [--as-of DATE]\n  rebar-organ serve <archive>\n  rebar-organ validity-stats <archive>\n  rebar-organ validity-compact <archive>")
}

#[derive(Default)]
struct Opts {
    id: Option<String>,
    collection: Vec<String>,
    owner: Vec<String>,
    tags: Vec<String>,
    after: Option<String>,
    doc: Vec<String>,
    before: Option<String>,
    k: Option<usize>,
    shards: Option<usize>,
    budget: Option<usize>,
    epochs: Option<usize>,
    lr: Option<f32>,
    json: bool,
    model: Option<String>,
    query: Option<String>,
    doc_text: Option<String>,
    repeat: Option<usize>,
    neighbors: Option<u32>,
    pool: Option<usize>,
    no_expand: bool,
    no_time: bool,
    rounds: bool,
    dry_run: bool,
    as_of: Option<String>,
    answer: Option<String>,
    question_date: Option<String>,
    doc_date: Option<String>,
    speaker: Option<String>,
    features: Option<Vec<String>>,
    heuristic: bool,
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
            "--doc" => { i += 1; o.doc.push(args.get(i).cloned().ok_or_else(|| err("--doc needs a value"))?); }
            "--before" => { i += 1; o.before = Some(args.get(i).cloned().ok_or_else(|| err("--before needs a value"))?); }
            "--k" => { i += 1; o.k = Some(args.get(i).cloned().ok_or_else(|| err("--k needs a value"))?.parse().map_err(|_| err("bad --k value"))?); }
            "--shards" => { i += 1; o.shards = Some(args.get(i).cloned().ok_or_else(|| err("--shards needs a value"))?.parse().map_err(|_| err("bad --shards value"))?); }
            "--budget" => { i += 1; o.budget = Some(args.get(i).cloned().ok_or_else(|| err("--budget needs a value"))?.parse().map_err(|_| err("bad --budget value"))?); }
            "--epochs" => { i += 1; o.epochs = Some(args.get(i).cloned().ok_or_else(|| err("--epochs needs a value"))?.parse().map_err(|_| err("bad --epochs value"))?); }
            "--lr" => { i += 1; o.lr = Some(args.get(i).cloned().ok_or_else(|| err("--lr needs a value"))?.parse().map_err(|_| err("bad --lr value"))?); }
            "--json" => o.json = true,
            "--dry-run" => o.dry_run = true,
            "--model" => { i += 1; o.model = Some(args.get(i).cloned().ok_or_else(|| err("--model needs a value"))?); }
            "--query" => { i += 1; o.query = Some(args.get(i).cloned().ok_or_else(|| err("--query needs a value"))?); }
            "--doc-text" => { i += 1; o.doc_text = Some(args.get(i).cloned().ok_or_else(|| err("--doc-text needs a value"))?); }
            "--repeat" => { i += 1; o.repeat = Some(args.get(i).cloned().ok_or_else(|| err("--repeat needs a value"))?.parse().map_err(|_| err("bad --repeat value"))?); }
            "--neighbors" => { i += 1; o.neighbors = Some(args.get(i).cloned().ok_or_else(|| err("--neighbors needs a value"))?.parse().map_err(|_| err("bad --neighbors value"))?); }
            "--pool" => { i += 1; o.pool = Some(args.get(i).cloned().ok_or_else(|| err("--pool needs a value"))?.parse().map_err(|_| err("bad --pool value"))?); }
            "--no-expand" => o.no_expand = true,
            "--no-time" => o.no_time = true,
            "--rounds" => o.rounds = true,
            "--as-of" => { i += 1; o.as_of = Some(args.get(i).cloned().ok_or_else(|| err("--as-of needs a value"))?); }
            "--answer" => { i += 1; o.answer = Some(args.get(i).cloned().ok_or_else(|| err("--answer needs a value"))?); }
            "--question-date" => { i += 1; o.question_date = Some(args.get(i).cloned().ok_or_else(|| err("--question-date needs a value"))?); }
            "--doc-date" => { i += 1; o.doc_date = Some(args.get(i).cloned().ok_or_else(|| err("--doc-date needs a value"))?); }
            "--speaker" => { i += 1; o.speaker = Some(args.get(i).cloned().ok_or_else(|| err("--speaker needs a value"))?); }
            "--features" => {
                i += 1;
                let raw = args.get(i).cloned().ok_or_else(|| err("--features needs a value"))?;
                o.features = Some(raw.split(',').map(|s| s.trim().to_string())
                                  .filter(|s| !s.is_empty()).collect());
            }
            "--heuristic" => o.heuristic = true,
            other => o.rest.push(other.to_string()),
        }
        i += 1;
    }
    Ok(o)
}

/// One section row as JSON. Additive fields: consumers that only read
/// doc_id/version/start/end/section keep working.
fn section_json(s: &rebar_organ::SectionMeta) -> String {
    format!(
        "{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{},\"turn\":{},\"speaker\":{},\"date_min\":{},\"date_max\":{}}}",
        json_str(&s.doc_id), s.version, s.start, s.end, json_str(&s.section),
        s.turn, json_str(&s.speaker), s.date_min, s.date_max)
}

fn is_sheet_path(p: &str) -> bool {
    let l = p.to_lowercase();
    l.ends_with(".csv") || l.ends_with(".tsv") || l.ends_with(".xlsx") || l.ends_with(".xlsm")
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err(usage());
    }
    // reader-rerank is one bounded batch on stdin: no archive, no positional.
    if args[0] == "reader-rerank" {
        let raw = read_stdin()?;
        println!("{}", reader_rerank(&raw)?);
        return Ok(());
    }
    if args.len() < 2 {
        return Err(usage());
    }
    // code-* verbs live in the code index module; they take a repository root
    // instead of an archive directory.
    {
        let mut argv = vec!["rebar-organ".to_string()];
        argv.extend(args.iter().cloned());
        if let Some(r) = rebar_organ::codeindex::cli(&argv) {
            r.map_err(err)?;
            return Ok(());
        }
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
            let mut slots: Vec<Option<rebar_organ::DocMeta>> = vec![None; o.rest.len()];
            let mut text_items: Vec<IngestItem> = Vec::new();
            let mut text_pos: Vec<usize> = Vec::new();
            for (i, f) in o.rest.iter().enumerate() {
                if is_sheet_path(f) {
                    slots[i] = Some(arch.ingest_sheet(Path::new(f), o.id.as_deref(), &opts)?);
                } else {
                    text_items.push(IngestItem::new(Path::new(f), o.id.clone(), opts.clone()));
                    text_pos.push(i);
                }
            }
            if !text_items.is_empty() {
                let metas = arch.ingest_many(&text_items)?;
                for (pos, m) in text_pos.into_iter().zip(metas) {
                    slots[pos] = Some(m);
                }
            }
            arch.flush()?;
            for slot in slots.iter().flatten() {
                println!("{}@v{} ({} bytes kind={})", slot.id, slot.version, slot.len, slot.kind);
            }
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
            query.scope.doc_ids.extend(o.doc.iter().cloned());
            if o.after.is_some() { query.scope.after = o.after.clone(); }
            if o.before.is_some() { query.scope.before = o.before.clone(); }
            let k = o.k.unwrap_or(10);
            let arch = Archive::open(root)?;
            if o.rounds || rebar_organ::rounds::RoundCfg::from_env().enabled {
                let cfg = round_cfg(&o, k);
                let res = arch.search_rounds(&query.text, &query.scope, &cfg)?;
                if o.json { println!("{}", rounds_json(&res)); }
                else { print_round_hits(&res); }
                return Ok(());
            }
            let hits = match o.shards {
                Some(n) => arch.search_scoped(&query.text, k, &query.scope, n),
                None => arch.search_query(&query, k),
            };
            if o.json {
                println!("{}", hits_json(&arch, &hits)?);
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
        // Entity-passage PPR channel ops. The gate is REBAR_PPR=1; `ppr-info`
        // reports the effective knobs and per-shard graph state without
        // touching the archive, `ppr-rebuild` forces the sidecars to be
        // regenerated, and `ppr` runs that channel alone with provenance.
        "ppr-info" => {
            let arch = Archive::open(root)?;
            println!("{}", arch.ppr_info());
            Ok(())
        }
        "ppr-rebuild" => {
            let arch = Archive::open(root)?;
            arch.rebuild_ppr()?;
            println!("{}", arch.ppr_info());
            Ok(())
        }
        "ppr" => {
            let o = scan(&args, 2)?;
            if o.rest.is_empty() {
                return Err(err("ppr needs a query"));
            }
            let mut query = Query::parse(&o.rest.join(" "));
            for c in &o.collection { query.scope.collections.push(c.clone()); }
            for t in &o.tags { query.scope.tags_any.push(t.clone()); }
            for ow in &o.owner { query.scope.owners.push(ow.clone()); }
            query.scope.doc_ids.extend(o.doc.iter().cloned());
            if o.after.is_some() { query.scope.after = o.after.clone(); }
            if o.before.is_some() { query.scope.before = o.before.clone(); }
            let arch = Archive::open(root)?;
            let hits = arch.ppr_search(&query.text, o.k.unwrap_or(10), &query.scope);
            if o.json {
                println!("{}", hits_json(&arch, &hits)?);
            } else if hits.is_empty() {
                println!("(no hits)");
            } else {
                for (idx, h) in hits.iter().enumerate() {
                    let s = &h.source;
                    println!("{}. {:.6} {}@v{} [{}:{}] {} [{}]",
                        idx + 1, h.score, s.doc_id, s.version, s.start, s.end,
                        s.section, h.channels.join(","));
                }
            }
            Ok(())
        }
        "reader-score" => {
            // No archive positional: the model and the two texts are options.
            let o = scan(&args, 1)?;
            let query = o.query.clone().unwrap_or_default();
            let doc = o.doc_text.clone().unwrap_or_default();
            let input = reader_input(&o, &query, &doc);
            let model = if o.heuristic {
                None
            } else {
                match &o.model {
                    Some(path) => Some(rebar_organ::reader::ReaderModel::load(Path::new(path))?),
                    None => None,
                }
            };
            let enabled = negotiated(model.as_ref(), o.features.as_deref());
            let (score, mode, params) = match &model {
                Some(m) => (m.score_input_with(input, enabled.as_deref()), "learned", m.params()),
                None => (rebar_organ::reader_features::heuristic_score(&input),
                         "heuristic", 0),
            };
            let buckets = rebar_organ::reader_features::feature_buckets(&input);
            let bucket_list: Vec<String> = buckets.iter().map(|b| b.to_string()).collect();
            println!(
                "{{\"score\":{:.8},\"mode\":{},\"params\":{},\"features\":{},\"features_unknown\":{},\"buckets\":[{}]}}",
                score, json_str(mode), params,
                json_names(model.as_ref().map(|m| m.known_features()).unwrap_or_else(
                    || rebar_organ::reader_features::FEATURE_NAMES.to_vec())),
                json_names(model.as_ref().map(|m| m.unknown_features()).unwrap_or_default()),
                bucket_list.join(","));
            Ok(())
        }
        "reader-info" => {
            // What an artifact carries, and what this binary can compute of it.
            let o = scan(&args, 1)?;
            let model_path = o.model.ok_or_else(|| err("reader-info needs --model PATH"))?;
            let model = rebar_organ::reader::ReaderModel::load(Path::new(&model_path))?;
            println!(
                "{{\"params\":{},\"dim\":{},\"q_buckets\":{},\"d_buckets\":{},\"i_buckets\":{},\"token_cap\":{},\"features\":{},\"feature_buckets\":{},\"features_unknown\":{}}}",
                model.params(), model.dim, model.q_buckets, model.d_buckets,
                model.i_buckets, model.token_cap,
                json_names(model.features.iter().map(String::as_str).collect()),
                json_usize(&model.feature_buckets),
                json_names(model.unknown_features()));
            Ok(())
        }
        "rerank" => {
            let o = scan(&args, 2)?;
            if o.rest.is_empty() {
                return Err(err("rerank needs a query"));
            }
            let model = if o.heuristic {
                None
            } else {
                match &o.model {
                    Some(path) => Some(rebar_organ::reader::ReaderModel::load(Path::new(path))?),
                    None => None,
                }
            };
            let query = o.rest.join(" ");
            let k = o.k.unwrap_or(20);
            let repeat = o.repeat.unwrap_or(1).max(1);
            let arch = Archive::open(root)?;
            let mut elapsed = Vec::with_capacity(repeat);
            let mut search_times = Vec::with_capacity(repeat);
            let mut last = Vec::new();
            for _ in 0..repeat {
                let t0 = std::time::Instant::now();
                let (scored, search_seconds) = rerank_hits(
                    &arch, model.as_ref(), &query, o.question_date.as_deref(), k)?;
                last = scored;
                search_times.push(search_seconds);
                elapsed.push(t0.elapsed().as_secs_f64());
            }
            let median_seconds = median(elapsed);
            let search_median = median(search_times);
            if o.json {
                let mut out = format!(
                    "{{\"query\":{},\"k\":{},\"mode\":{},\"params\":{},\"seconds\":{:.6},\"search_seconds\":{:.6},\"hits\":[",
                    json_str(&query), k,
                    json_str(if model.is_some() { "learned" } else { "heuristic" }),
                    model.as_ref().map(|m| m.params()).unwrap_or(0),
                    median_seconds, search_median);
                for (i, (search_rank, search_score, reader_score, h)) in last.iter().enumerate() {
                    if i > 0 { out.push(','); }
                    out.push_str(&format!(
                        "{{\"doc_id\":{},\"section\":{},\"start\":{},\"end\":{},\"search_score\":{:.6},\"reader_score\":{:.6},\"search_rank\":{},\"rank\":{}}}",
                        json_str(&h.source.doc_id), json_str(&h.source.section),
                        h.source.start, h.source.end, search_score, reader_score,
                        search_rank, i + 1));
                }
                out.push_str("]}");
                println!("{out}");
            } else {
                println!("rerank {} hits in {:.4} ms (search {:.4} ms; median of {})",
                         last.len(), median_seconds * 1000.0, search_median * 1000.0,
                         repeat);
                for (rank, (search_rank, search_score, reader_score, h)) in last.iter().enumerate() {
                    println!("{}. reader {:.6} (search {:.6} #{}) {} [{}:{}] {}",
                             rank + 1, reader_score, search_score, search_rank,
                             h.source.doc_id, h.source.start, h.source.end, h.source.section);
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
        "compact" => {
            let mut arch = Archive::open(root)?;
            arch.compact()?;
            println!("{}", root.display());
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
        "rounds-info" => {
            let arch = Archive::open(root)?;
            println!("{}", rounds_info_json(&arch.rounds_info()?));
            Ok(())
        }
        "rounds-rebuild" => {
            let arch = Archive::open(root)?;
            println!("{}", rounds_info_json(&arch.rounds_rebuild()?));
            Ok(())
        }
        "rounds-search" => {
            let o = scan(&args, 2)?;
            if o.rest.is_empty() {
                return Err(err("rounds-search needs a query"));
            }
            let mut query = Query::parse(&o.rest.join(" "));
            for c in &o.collection { query.scope.collections.push(c.clone()); }
            for t in &o.tags { query.scope.tags_any.push(t.clone()); }
            for ow in &o.owner { query.scope.owners.push(ow.clone()); }
            query.scope.doc_ids.extend(o.doc.iter().cloned());
            if o.after.is_some() { query.scope.after = o.after.clone(); }
            if o.before.is_some() { query.scope.before = o.before.clone(); }
            let arch = Archive::open(root)?;
            let cfg = round_cfg(&o, o.k.unwrap_or(10));
            let res = arch.search_rounds(&query.text, &query.scope, &cfg)?;
            if o.json { println!("{}", rounds_json(&res)); }
            else { print_round_hits(&res); }
            Ok(())
        }
        "salience" => {
            let arch = Archive::open(root)?;
            match args.get(2).map(|s| s.as_str()).unwrap_or("stats") {
                "stats" => println!("{}", arch.salience_stats()),
                "decay" => {
                    let (decayed, pruned) = arch.salience_decay(rebar_organ::salience::now_unix());
                    println!("{{\"decayed\":{decayed},\"pruned\":{pruned}}}");
                }
                "rebuild" => println!("{{\"changed\":{}}}", arch.salience_rebuild()),
                "flush" => println!("{{\"saved\":{}}}", arch.flush_salience()),
                other => return Err(err(&format!("unknown salience action {other}"))),
            }
            Ok(())
        }
        "consolidate" => {
            let o = scan(&args, 2)?;
            let arch = Archive::open(root)?;
            let rep = arch.consolidate_with(!o.dry_run);
            if o.json {
                println!("{}", rep.to_json());
            } else {
                println!("sections={} duplicates={} communities={} cards={} kept={} evicted={} bytes={} ms={}",
                    rep.sections, rep.duplicates, rep.communities, rep.cards,
                    rep.kept, rep.evicted, rep.bytes, rep.ms);
            }
            Ok(())
        }
        "cards" => {
            let o = scan(&args, 2)?;
            let arch = Archive::open(root)?;
            let owner = o.owner.first().map(|s| s.as_str()).unwrap_or("");
            println!("{}", arch.consolidation_cards(owner, o.k.unwrap_or(50)));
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
        "find-definition" => {
            if args.len() != 3 {
                return Err(usage());
            }
            let arch = Archive::open(root)?;
            match arch.find_definition(&args[2]) {
                None => println!("{{\"found\":false}}"),
                Some((src, bytes)) => {
                    let text = String::from_utf8_lossy(&bytes);
                    println!("{{\"found\":true,\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{},\"text\":{}}}",
                        json_str(&src.doc_id), src.version, src.start, src.end,
                        json_str(&src.section), json_str(&text));
                }
            }
            Ok(())
        }
        "has-terms" => {
            if args.len() < 3 {
                return Err(usage());
            }
            let arch = Archive::open(root)?;
            println!("{}", arch.has_terms(&args[2..].join(" ")));
            Ok(())
        }
        "py-stems" => {
            let arch = Archive::open(root)?;
            let stems = arch.stem_vocab_py();
            let arr: Vec<String> = stems.iter().map(|s| json_str(s)).collect();
            println!("[{}]", arr.join(","));
            Ok(())
        }
        "sections" => {
            let arch = Archive::open(root)?;
            let secs = arch.section_meta();
            let arr: Vec<String> = secs.iter().map(section_json).collect();
            println!("[{}]", arr.join(","));
            Ok(())
        }
        "join-on-record" => {
            if args.len() < 3 {
                return Err(usage());
            }
            let arch = Archive::open(root)?;
            let stems: Vec<String> = args[2..].to_vec();
            println!("{{\"join\":{}}}", arch.join_on_record(&stems));
            Ok(())
        }
        "serve" => serve(root),
        "validity-stats" => {
            let s = ValidityStore::open(&root.join("validity"))?;
            println!("{}", s.stats());
            Ok(())
        }
        "validity-compact" => {
            let mut s = ValidityStore::open(&root.join("validity"))?;
            println!("{}", s.compact()?);
            Ok(())
        }
        "context" => {
            let o = scan(&args, 2)?;
            if o.rest.len() < 2 {
                return Err(err("context needs <intent> <query...>"));
            }
            let intent = o.rest[0].clone();
            let query = Query::parse(&o.rest[1..].join(" "));
            let arch = Archive::open(root)?;
            let mut scope = query.scope.clone();
            scope.doc_ids.extend(o.doc.iter().cloned());
            scope.collections = o.collection.clone();
            scope.tags_any = o.tags.clone();
            scope.owners = o.owner.clone();
            scope.after = o.after.clone();
            scope.before = o.before.clone();
            let pkg = rebar_organ::context::ContextPackage::from_query(
                &arch, &intent, &query.text, o.k.unwrap_or(10),
                o.budget.unwrap_or(8192), &scope)?;
            println!("{}", pkg.to_json());
            Ok(())
        }
        "events" => {
            let o = scan(&args, 2)?;
            if o.rest.len() < 2 {
                return Err(err("events needs <op> <query...>"));
            }
            let op = o.rest[0].clone();
            let text = o.rest[1..].join(" ");
            let query = Query::parse(&text);
            let mut scope = query.scope.clone();
            scope.doc_ids.extend(o.doc.iter().cloned());
            scope.collections = o.collection.clone();
            scope.tags_any = o.tags.clone();
            scope.owners = o.owner.clone();
            scope.after = o.after.clone();
            scope.before = o.before.clone();
            let as_of = o.as_of.as_deref().map(as_of_date).unwrap_or(0);
            let arch = Archive::open(root)?;
            let reply = if op == "check" {
                arch.check_answer(&query.text, o.answer.as_deref().unwrap_or(""),
                                  &scope, as_of)?.to_json()
            } else {
                arch.events(&op, &query.text, o.k.unwrap_or(10),
                            &scope, as_of)?.to_json()
            };
            println!("{}", reply);
            Ok(())
        }
        _ => Err(usage()),
    }
}


/// The JSON hit text carries at most this many characters of its section.
const EXCERPT_CHARS: usize = 2000;
/// A char is at most 4 bytes, so this prefix always holds EXCERPT_CHARS chars.
const EXCERPT_FETCH_BYTES: u64 = EXCERPT_CHARS as u64 * 4 + 4;

/// The byte range actually read to build a hit's excerpt.
///
/// A section can be a whole long document (a 60 MB file with no headings is
/// one section), and fetching it in full to emit 2 KB of text is what makes a
/// long-document query cost hundreds of milliseconds and hundreds of MB of
/// transient allocation. `fetch` reads exact byte ranges, so the read is
/// bounded here once, for every caller of `hits_json`.
fn excerpt_ref(s: &SourceRef) -> SourceRef {
    SourceRef {
        doc_id: s.doc_id.clone(),
        version: s.version,
        start: s.start,
        end: s.end.min(s.start.saturating_add(EXCERPT_FETCH_BYTES)),
        section: s.section.clone(),
    }
}

/// Search, fetch and rerank the top-k candidates; returns tuples sorted by
/// the reader score: (search rank, search score, reader score, hit), plus
/// the seconds spent in search alone so latency can be attributed.
fn rerank_hits(arch: &Archive, model: Option<&rebar_organ::reader::ReaderModel>,
               query: &str, question_date: Option<&str>, k: usize)
    -> Result<(Vec<(usize, f64, f32, rebar_organ::Hit)>, f64), Box<dyn std::error::Error>> {
    let t0 = std::time::Instant::now();
    let hits = arch.search(query, k);
    let search_seconds = t0.elapsed().as_secs_f64();
    let refs: Vec<SourceRef> = hits.iter().map(|h| h.source.clone()).collect();
    let texts = arch.fetch_many(&refs)?;
    let mut scored: Vec<(usize, f64, f32, rebar_organ::Hit)> = hits.into_iter()
        .zip(texts.iter())
        .enumerate()
        .map(|(idx, (h, bytes))| {
            let text = String::from_utf8_lossy(bytes);
            let input = rebar_organ::reader_features::ReaderInput {
                question: query, doc: &text,
                question_date, doc_date: None, speaker: None,
            };
            let score = match model {
                Some(m) => m.score_input(input),
                None => rebar_organ::reader_features::heuristic_score(&input),
            };
            (idx + 1, h.score, score, h)
        })
        .collect();
    scored.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    Ok((scored, search_seconds))
}

/// The reader input for one CLI call: the two texts plus the metadata flags.
fn reader_input<'a>(o: &'a Opts, query: &'a str, doc: &'a str)
    -> rebar_organ::reader_features::ReaderInput<'a> {
    rebar_organ::reader_features::ReaderInput {
        question: query, doc,
        question_date: o.question_date.as_deref(),
        doc_date: o.doc_date.as_deref(),
        speaker: o.speaker.as_deref(),
    }
}

/// The negotiated feature subset, or None for "everything the artifact has".
fn negotiated(model: Option<&rebar_organ::reader::ReaderModel>,
              requested: Option<&[String]>) -> Option<Vec<String>> {
    match (model, requested) {
        (Some(m), Some(req)) => Some(m.negotiate(req)),
        _ => None,
    }
}

fn json_names(names: Vec<&str>) -> String {
    let parts: Vec<String> = names.iter().map(|name| json_str(name)).collect();
    format!("[{}]", parts.join(","))
}

fn json_usize(values: &[usize]) -> String {
    let parts: Vec<String> = values.iter().map(|v| v.to_string()).collect();
    format!("[{}]", parts.join(","))
}

fn read_stdin() -> Result<String, Box<dyn std::error::Error>> {
    use std::io::Read;
    let mut raw = String::new();
    std::io::stdin().read_to_string(&mut raw)?;
    Ok(raw)
}

/// The most candidates one reader-rerank request may carry. The per-pair cost
/// is already bounded by the model's token cap; this bounds the batch.
const MAX_READER_CANDIDATES: usize = 256;

/// One stateless reader-rerank batch: JSON in, ranked JSON out.
///
/// No archive, no session, no file is opened except the model the request
/// names, so two calls cannot share state and a malformed request cannot
/// touch anything. The model is optional: without one the same request runs
/// the deterministic heuristic, with `"mode":"heuristic"` in the reply.
fn reader_rerank(raw: &str) -> Result<String, Box<dyn std::error::Error>> {
    let req = parse_json(raw).map_err(|e| err(format!("reader-rerank: {e}")))?;
    let query = req.get("query").and_then(Json::as_str).unwrap_or("");
    let question_date = req.get("question_date").and_then(Json::as_str);
    let model = match req.get("model").and_then(Json::as_str) {
        Some(path) => Some(rebar_organ::reader::ReaderModel::load(Path::new(path))?),
        None => None,
    };
    let requested: Option<Vec<String>> = req.get("features")
        .and_then(Json::as_arr)
        .map(|items| items.iter().filter_map(Json::as_str)
             .map(str::to_string).collect());
    let enabled = negotiated(model.as_ref(), requested.as_deref());
    let top_k = req.get("top_k").and_then(Json::as_usize)
        .unwrap_or(MAX_READER_CANDIDATES).clamp(1, MAX_READER_CANDIDATES);
    let mut scored: Vec<(String, f32)> = Vec::new();
    if let Some(items) = req.get("candidates").and_then(Json::as_arr) {
        for (index, cand) in items.iter().take(MAX_READER_CANDIDATES).enumerate() {
            let text = cand.get("text").and_then(Json::as_str).unwrap_or("");
            let input = rebar_organ::reader_features::ReaderInput {
                question: query, doc: text, question_date,
                doc_date: cand.get("doc_date").and_then(Json::as_str),
                speaker: cand.get("speaker").and_then(Json::as_str),
            };
            let score = match &model {
                Some(m) => m.score_input_with(input, enabled.as_deref()),
                None => rebar_organ::reader_features::heuristic_score(&input),
            };
            let id = cand.get("id").and_then(Json::as_str)
                .map(str::to_string).unwrap_or_else(|| index.to_string());
            scored.push((id, score));
        }
    }
    // Descending score, then the request order: a total order, so equal
    // scores cannot swap between two runs.
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1)
                   .unwrap_or(std::cmp::Ordering::Equal)
                   .then_with(|| a.0.cmp(&b.0)));
    let ranked: Vec<String> = scored.iter().take(top_k).enumerate()
        .map(|(rank, (id, score))| format!(
            "{{\"id\":{},\"score\":{:.8},\"rank\":{}}}", json_str(id), score, rank + 1))
        .collect();
    let unknown: Vec<&str> = requested.as_deref().unwrap_or(&[])
        .iter()
        .filter(|name| model.as_ref().map(|m| {
            !m.features.iter().any(|f| f == *name)
        }).unwrap_or(true))
        .map(String::as_str)
        .collect();
    let negotiated_names: Vec<String> = match &model {
        Some(m) => m.negotiate(requested.as_deref().unwrap_or(&[])),
        None => rebar_organ::reader_features::FEATURE_NAMES.iter()
            .map(|name| name.to_string()).collect(),
    };
    Ok(format!(
        "{{\"mode\":{},\"params\":{},\"features\":{},\"requested_unknown\":{},\"n\":{},\"candidates\":[{}]}}",
        json_str(if model.is_some() { "learned" } else { "heuristic" }),
        model.as_ref().map(|m| m.params()).unwrap_or(0),
        json_names(negotiated_names.iter().map(String::as_str).collect()),
        json_names(unknown),
        scored.len(),
        ranked.join(",")))
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// Round config for a CLI call: environment defaults (off unless
/// REBAR_ROUNDS=1), with explicit flags winning.
fn round_cfg(o: &Opts, k: usize) -> rebar_organ::rounds::RoundCfg {
    let mut cfg = rebar_organ::rounds::RoundCfg::from_env();
    cfg.enabled = true; // the command itself asks for rounds
    if o.no_expand { cfg.expand = false; }
    if o.no_time { cfg.time = false; }
    if let Some(n) = o.neighbors { cfg.neighbors = n; }
    if let Some(p) = o.pool { cfg.pool = p.max(1); }
    cfg.max_rounds = k.max(1);
    cfg
}

fn rounds_info_json(i: &rebar_organ::rounds::RoundInfo) -> String {
    format!("{{\"version\":{},\"rules_version\":{},\"docs\":{},\"rounds\":{},\"keys\":{},\"facts\":{},\"bytes\":{},\"loaded\":{},\"rebuilt\":{}}}",
        i.version, i.rules_version, i.docs, i.rounds, i.keys, i.facts, i.bytes,
        i.loaded, i.rebuilt)
}

/// JSON for a round search: every hit keeps its round provenance and the
/// member turn refs, so a consumer can cite the round and the turns in it.
fn rounds_json(res: &rebar_organ::rounds::RoundSearch) -> String {
    let mut out = String::from("{\"hits\":[");
    for (n, h) in res.hits.iter().enumerate() {
        if n > 0 { out.push(','); }
        let chans: Vec<String> = h.channels.iter().map(|c| json_str(c)).collect();
        let turns: Vec<String> = h.turns.iter().map(|t| format!(
            "{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{}}}",
            json_str(&t.doc_id), t.version, t.start, t.end, json_str(&t.section))).collect();
        out.push_str(&format!(
            "{{\"round\":{},\"section\":{},\"source\":{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{}}},\"score\":{:.6},\"channels\":[{}],\"neighbor\":{},\"turns\":[{}]}}",
            h.round.to_json(), json_str(&h.source.section),
            json_str(&h.source.doc_id), h.source.version, h.source.start, h.source.end,
            h.score, chans.join(","), h.neighbor, turns.join(",")));
    }
    out.push_str(&format!("],\"base_rounds\":{},\"expanded_rounds\":{},\"neighbors_added\":{},\"neighbor_bytes\":{},\"dropped_by_budget\":{},\"matched_keys\":{},\"matched_facts\":{},\"window\":{}}}",
        res.base_rounds, res.expanded_rounds, res.neighbors_added, res.neighbor_bytes,
        res.dropped_by_budget, res.matched_keys, res.matched_facts,
        match res.window { Some((lo, hi)) => format!("[{lo},{hi}]"), None => "null".to_string() }));
    out
}

fn print_round_hits(res: &rebar_organ::rounds::RoundSearch) {
    if res.hits.is_empty() {
        println!("(no round hits)");
    }
    for (n, h) in res.hits.iter().enumerate() {
        println!("{}. {:.6} {}@v{} round {} turns {}..{} dates {}..{} [{}:{}] {} [{}]",
            n + 1, h.score, h.round.doc_id, h.round.version, h.round.round,
            h.round.turn_start, h.round.turn_end, h.round.date_min, h.round.date_max,
            h.round.start, h.round.end, h.source.section, h.channels.join(","));
    }
    println!("rounds: base={} expanded={} neighbours={} ({} bytes) dropped_by_budget={} keys={} facts={} window={:?}",
        res.base_rounds, res.expanded_rounds, res.neighbors_added, res.neighbor_bytes,
        res.dropped_by_budget, res.matched_keys, res.matched_facts, res.window);
}

/// One hit as the JSON object every search reply uses.  The excerpt bytes are
/// already fetched by the caller, so single and batch replies share exactly
/// one serialization (and one truncation rule).
fn push_hit_json(out: &mut String, h: &rebar_organ::Hit, bytes: &[u8]) {
    let text = String::from_utf8_lossy(bytes);
    let (text, cut) = match text.char_indices().nth(EXCERPT_CHARS) {
        Some((cut, _)) => (&text[..cut], true),
        None => (&text[..], false),
    };
    // the section can continue past the fetched prefix even when the
    // prefix itself held fewer than EXCERPT_CHARS chars
    let truncated = cut || h.source.end.saturating_sub(h.source.start) > bytes.len() as u64;
    let chans: Vec<String> = h.channels.iter().map(|c| json_str(c)).collect();
    out.push_str(&format!(
        "{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{},\"score\":{:.6},\"channels\":[{}],\"truncated\":{},\"text\":{}}}",
        json_str(&h.source.doc_id), h.source.version, h.source.start, h.source.end,
        json_str(&h.source.section), h.score, chans.join(","),
        truncated, json_str(text),
    ));
}

fn hits_json(arch: &Archive, hits: &[rebar_organ::Hit]) -> Result<String, Box<dyn std::error::Error>> {
    // batch the span reads: one open per document instead of one per hit,
    // and only the excerpt prefix of each section (see excerpt_ref)
    let refs: Vec<SourceRef> = hits.iter().map(|h| excerpt_ref(&h.source)).collect();
    let texts = arch.fetch_many(&refs)?;
    let mut out = String::from("[");
    for (idx, (h, bytes)) in hits.iter().zip(texts.iter()).enumerate() {
        if idx > 0 { out.push(','); }
        push_hit_json(&mut out, h, bytes);
    }
    out.push(']');
    Ok(out)
}

/// Many hit lists in one reply: every subquery's refs are fetched in a single
/// pass over the documents (the batch already shares the search, so the span
/// reads should not fall back to one open per subquery).
fn hits_json_batch(arch: &Archive, lists: &[Vec<rebar_organ::Hit>]) -> Result<String, Box<dyn std::error::Error>> {
    let refs: Vec<SourceRef> = lists.iter().flatten().map(|h| excerpt_ref(&h.source)).collect();
    let texts = arch.fetch_many(&refs)?;
    let mut it = texts.iter();
    let mut out = String::from("[");
    for (li, hits) in lists.iter().enumerate() {
        if li > 0 { out.push(','); }
        out.push('[');
        for (idx, h) in hits.iter().enumerate() {
            if idx > 0 { out.push(','); }
            if let Some(bytes) = it.next() { push_hit_json(&mut out, h, bytes); }
        }
        out.push(']');
    }
    out.push(']');
    Ok(out)
}

// ---------------------------------------------------------------- daemon serve

#[derive(Clone, Debug)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self { Json::Str(s) => Some(s), _ => None }
    }
    fn as_arr(&self) -> Option<&Vec<Json>> {
        match self { Json::Arr(a) => Some(a), _ => None }
    }
    fn as_usize(&self) -> Option<usize> {
        match self { Json::Num(n) if *n >= 0.0 => Some(*n as usize), _ => None }
    }
    fn as_num(&self) -> Option<f64> {
        match self { Json::Num(n) => Some(*n), _ => None }
    }
    fn as_bool(&self) -> Option<bool> {
        match self { Json::Bool(b) => Some(*b), _ => None }
    }
}

struct JsonParser<'a> { b: &'a [u8], i: usize }

impl<'a> JsonParser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') { self.i += 1; }
    }
    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.b.get(self.i).copied() {
            Some(b'{') => {
                self.i += 1;
                let mut pairs = Vec::new();
                loop {
                    self.ws();
                    if self.b.get(self.i) == Some(&b'}') { self.i += 1; break; }
                    let k = match self.value()? { Json::Str(s) => s, _ => return Err("obj key not string".into()) };
                    self.ws();
                    if self.b.get(self.i) != Some(&b':') { return Err("expected :".into()); }
                    self.i += 1;
                    let v = self.value()?;
                    pairs.push((k, v));
                    self.ws();
                    if self.b.get(self.i) == Some(&b',') { self.i += 1; continue; }
                    if self.b.get(self.i) == Some(&b'}') { self.i += 1; break; }
                    return Err("expected , or }".into());
                }
                Ok(Json::Obj(pairs))
            }
            Some(b'[') => {
                self.i += 1;
                let mut arr = Vec::new();
                loop {
                    self.ws();
                    if self.b.get(self.i) == Some(&b']') { self.i += 1; break; }
                    arr.push(self.value()?);
                    self.ws();
                    if self.b.get(self.i) == Some(&b',') { self.i += 1; continue; }
                    if self.b.get(self.i) == Some(&b']') { self.i += 1; break; }
                    return Err("expected , or ]".into());
                }
                Ok(Json::Arr(arr))
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => { self.lit("true")?; Ok(Json::Bool(true)) }
            Some(b'f') => { self.lit("false")?; Ok(Json::Bool(false)) }
            Some(b'n') => { self.lit("null")?; Ok(Json::Null) }
            Some(_) => {
                let start = self.i;
                while self.i < self.b.len() && matches!(self.b[self.i], b'0'..=b'9' | b'-' | b'.' | b'e' | b'E' | b'+') { self.i += 1; }
                let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad number".to_string())?;
                s.parse::<f64>().map(Json::Num).map_err(|_| "bad number".to_string())
            }
            None => Err("unexpected eof".into()),
        }
    }
    fn lit(&mut self, s: &str) -> Result<(), String> {
        if self.b[self.i..].starts_with(s.as_bytes()) { self.i += s.len(); Ok(()) } else { Err("bad literal".into()) }
    }
    fn hex4(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.b.len() { return Err("bad \\u escape".into()); }
        let s = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|_| "bad \\u".to_string())?;
        let v = u32::from_str_radix(s, 16).map_err(|_| "bad \\u".to_string())?;
        self.i += 4;
        Ok(v)
    }
    fn string(&mut self) -> Result<String, String> {
        // assumes current char is opening quote
        self.i += 1;
        let mut out = String::new();
        loop {
            let c = *self.b.get(self.i).ok_or("unterminated string")?;
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = *self.b.get(self.i).ok_or("bad escape")?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'u' => {
                            let h = self.hex4()?;
                            if (0xD800..0xDC00).contains(&h) {
                                // surrogate pair
                                if self.b.get(self.i) == Some(&b'\\') && self.b.get(self.i + 1) == Some(&b'u') {
                                    self.i += 2;
                                    let l = self.hex4()?;
                                    let cp = 0x10000 + ((h - 0xD800) << 10) + (l.saturating_sub(0xDC00));
                                    out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                                } else {
                                    out.push('\u{fffd}');
                                }
                            } else {
                                out.push(char::from_u32(h).unwrap_or('\u{fffd}'));
                            }
                        }
                        _ => return Err("bad escape".into()),
                    }
                }
                _ => {
                    // copy one UTF-8 char starting at i-1
                    let start = self.i - 1;
                    let len = if c < 0x80 { 1 } else if c >= 0xF0 { 4 } else if c >= 0xE0 { 3 } else { 2 };
                    let end = (start + len).min(self.b.len());
                    out.push_str(std::str::from_utf8(&self.b[start..end]).map_err(|_| "bad utf8 in string")?);
                    self.i = end;
                }
            }
        }
        Ok(out)
    }
}

fn parse_json(s: &str) -> Result<Json, String> {
    let mut p = JsonParser { b: s.as_bytes(), i: 0 };
    let v = p.value()?;
    Ok(v)
}

/// Apply a request's `scope` object to a parsed query, overwriting whatever
/// inline `collection:`/`doc:` tokens set - the structured form is the
/// consumer's hard scope and wins over query text.
fn apply_scope(scope: &Json, q: &mut Query) {
    let strs = |key: &str| -> Vec<String> {
        scope.get(key).and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
            .unwrap_or_default()
    };
    q.scope.doc_ids = strs("doc_ids");
    // A tenant is an archive root and an owner is the manifest owner; a
    // "space" is the collection a document was ingested into.
    let mut collections = strs("collections");
    for s in strs("space") {
        if !collections.contains(&s) {
            collections.push(s);
        }
    }
    q.scope.collections = collections;
    q.scope.tags_any = strs("tags_any");
    q.scope.owners = strs("owners");
    q.scope.after = scope.get("after").and_then(|v| v.as_str()).map(|s| s.to_string());
    q.scope.before = scope.get("before").and_then(|v| v.as_str()).map(|s| s.to_string());
}

/// A date argument (`2023/04/10`, `April 10 2023`, `20230410`) as YYYYMMDD.
fn as_of_date(s: &str) -> u64 {
    rebar_organ::extract_dates(s).first()
        .and_then(|d| d.parse().ok())
        .or_else(|| rebar_organ::lang::month_dates(s).first()
            .and_then(|d| d.parse().ok()))
        .unwrap_or(0)
}

fn req_strings(req: &Json, key: &str) -> Vec<String> {
    req.get(key).and_then(|v| v.as_arr())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default()
}

fn req_str<'a>(req: &'a Json, key: &str) -> &'a str {
    req.get(key).and_then(|v| v.as_str()).unwrap_or("")
}

fn req_str_opt<'a>(req: &'a Json, key: &str) -> Option<&'a str> {
    req.get(key).and_then(|v| v.as_str()).filter(|s| !s.is_empty())
}

fn req_i64(req: &Json, key: &str) -> Option<i64> {
    req.get(key).and_then(|v| v.as_num()).map(|n| n as i64)
}

fn req_claims(req: &Json) -> Vec<NewClaim> {
    req.get("claims").and_then(|v| v.as_arr()).map(|arr| {
        arr.iter().filter_map(|c| {
            let subject = c.get("subject")?.as_str()?.to_string();
            let relation = c.get("relation")?.as_str()?.to_string();
            let value = c.get("value").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let valid_from = c.get("valid_from").and_then(|v| v.as_num()).unwrap_or(0.0) as i64;
            Some(NewClaim {
                subject,
                relation,
                value,
                valid_from,
                valid_to: c.get("valid_to").and_then(|v| v.as_num()).map(|n| n as i64),
                observed_at: c.get("observed_at").and_then(|v| v.as_num())
                    .map(|n| n as i64).unwrap_or(valid_from),
                source: c.get("source").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                lang: c.get("lang").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            })
        }).collect()
    }).unwrap_or_default()
}

fn claim_json(c: &VClaim<String, String>) -> String {
    format!(
        "{{\"owner\":{},\"subject\":{},\"relation\":{},\"value\":{},\
          \"valid_from\":{},\"valid_to\":{},\"observed_at\":{},\
          \"superseded_by\":{},\"revoked\":{},\"source\":{},\"lang\":{}}}",
        json_str(&c.owner), json_str(&c.subject), json_str(&c.relation),
        json_str(&c.value), c.valid_from,
        c.valid_to.map(|t| t.to_string()).unwrap_or_else(|| "null".into()),
        c.observed_at,
        c.superseded_by.map(|i| i.to_string()).unwrap_or_else(|| "null".into()),
        c.revoked, json_str(&c.source), json_str(&c.lang))
}

fn claims_json(claims: &[&VClaim<String, String>]) -> String {
    claims.iter().map(|c| claim_json(c)).collect::<Vec<_>>().join(",")
}

/// `headers`: [[doc_id, "### file (kind)\n"], ...] -> map.
fn req_headers(req: &Json) -> std::collections::HashMap<String, String> {
    let mut headers = std::collections::HashMap::new();
    if let Some(arr) = req.get("headers").and_then(|v| v.as_arr()) {
        for pair in arr {
            if let Some(p) = pair.as_arr() {
                if let (Some(d), Some(h)) = (p.first().and_then(|x| x.as_str()),
                                            p.get(1).and_then(|x| x.as_str())) {
                    headers.insert(d.to_string(), h.to_string());
                }
            }
        }
    }
    headers
}

fn req_doc_scope(req: &Json) -> Option<std::collections::HashSet<String>> {
    let ids: std::collections::HashSet<String> = req_strings(req, "doc_ids").into_iter().collect();
    if ids.is_empty() { None } else { Some(ids) }
}

fn handle_serve_request(arch: &mut Archive, validity: &mut ValidityStore, req: &Json) -> String {
    let err = |m: &dyn std::fmt::Display| format!("{{\"error\":{}}}", json_str(&m.to_string()));
    let op = req.get("op").and_then(|v| v.as_str()).unwrap_or("");
    let result: Result<String, Box<dyn std::error::Error>> = (|| {
        match op {
            // `ops` advertises optional operations so an older Python adapter
            // can fall back without sending one the binary does not know
            // (an unknown op would be an error reply, which the adapter
            // treats as daemon death). `context` is the only gated one today.
            "ping" => Ok("{\"ok\":true,\"ops\":[\"context\",\"has_terms\",\"rounds\",\"events\",\"sessions\",\"search_batch\",\"claim_ingest\",\"as_of\",\"chain\",\"conflicts\",\"claim_revoke\",\"certain\",\"validity_stats\",\"validity_compact\",\"salience_stats\",\"salience_decay\",\"salience_rebuild\",\"salience_flush\",\"consolidate\",\"consolidation_stats\",\"cards\",\"consolidation_flush\",\"ppr_info\",\"ppr_rebuild\",\"ppr_search\"]}".to_string()),
            "salience_stats" => Ok(arch.salience_stats()),
            "salience_decay" => {
                let now = req.get("now").and_then(|v| v.as_usize())
                    .map(|n| n as i64).unwrap_or_else(rebar_organ::salience::now_unix);
                let (decayed, pruned) = arch.salience_decay(now);
                Ok(format!("{{\"ok\":true,\"decayed\":{decayed},\"pruned\":{pruned}}}"))
            }
            "salience_rebuild" => Ok(format!(
                "{{\"ok\":true,\"changed\":{}}}", arch.salience_rebuild())),
            "salience_flush" => Ok(format!(
                "{{\"ok\":true,\"saved\":{}}}", arch.flush_salience())),
            "consolidate" => {
                let persist = req.get("dry_run").and_then(|v| v.as_bool()) != Some(true);
                Ok(arch.consolidate_with(persist).to_json())
            }
            "consolidation_stats" => Ok(arch.consolidation_stats()),
            "cards" => {
                let owner = req.get("owner").and_then(|v| v.as_str()).unwrap_or("");
                let limit = req.get("limit").and_then(|v| v.as_usize()).unwrap_or(50);
                Ok(arch.consolidation_cards(owner, limit))
            }
            "consolidation_flush" => Ok(format!(
                "{{\"ok\":true,\"saved\":{}}}", arch.flush_consolidation())),
            "search" => {
                let query = req.get("query").and_then(|v| v.as_str()).unwrap_or("");
                let k = req.get("k").and_then(|v| v.as_usize()).unwrap_or(10);
                let mut q = Query::parse(query);
                if let Some(scope) = req.get("scope") {
                    apply_scope(scope, &mut q);
                }
                let hits = match req.get("max_shards").and_then(|v| v.as_usize()) {
                    Some(n) => arch.search_scoped(&q.text, k, &q.scope, n),
                    None => arch.search_query(&q, k),
                };
                hits_json(arch, &hits)
            }
            "rounds" => {
                let action = req.get("action").and_then(|v| v.as_str()).unwrap_or("search");
                match action {
                    "info" => Ok(rounds_info_json(&arch.rounds_info()?)),
                    "rebuild" => Ok(rounds_info_json(&arch.rounds_rebuild()?)),
                    _ => {
                        let query = req.get("query").and_then(|v| v.as_str()).unwrap_or("");
                        let k = req.get("k").and_then(|v| v.as_usize()).unwrap_or(10).max(1);
                        let mut q = Query::parse(query);
                        if let Some(scope) = req.get("scope") { apply_scope(scope, &mut q); }
                        let mut cfg = rebar_organ::rounds::RoundCfg::from_env();
                        cfg.enabled = true;
                        cfg.max_rounds = k;
                        if let Some(v) = req.get("neighbors").and_then(|v| v.as_usize()) { cfg.neighbors = v as u32; }
                        if let Some(v) = req.get("budget").and_then(|v| v.as_usize()) { cfg.neighbor_budget = v; }
                        if let Some(v) = req.get("pool").and_then(|v| v.as_usize()) { cfg.pool = v.max(1); }
                        if let Some(v) = req.get("expand").and_then(|v| v.as_bool()) { cfg.expand = v; }
                        if let Some(v) = req.get("time").and_then(|v| v.as_bool()) { cfg.time = v; }
                        let res = arch.search_rounds(&q.text, &q.scope, &cfg)?;
                        Ok(rounds_json(&res))
                    }
                }
            }
            // One search over many subqueries: the archive's vocabulary and
            // per-shard postings walk are resolved once for the whole batch,
            // while every subquery keeps its own text, k and scope (so a
            // document/owner scope is enforced exactly as in `search`).
            // The reply is one hit list per query, in request order.
            "search_batch" => {
                let k = req.get("k").and_then(|v| v.as_usize()).unwrap_or(10);
                let max_shards = req.get("max_shards").and_then(|v| v.as_usize())
                    .unwrap_or(usize::MAX);
                let mut queries = Vec::new();
                let mut ks = Vec::new();
                let mut shards = Vec::new();
                if let Some(arr) = req.get("queries").and_then(|v| v.as_arr()) {
                    for item in arr {
                        let text = item.get("query").and_then(|v| v.as_str()).unwrap_or("");
                        let mut q = Query::parse(text);
                        if let Some(scope) = item.get("scope") {
                            apply_scope(scope, &mut q);
                        }
                        queries.push(q);
                        ks.push(item.get("k").and_then(|v| v.as_usize()).unwrap_or(k));
                        shards.push(item.get("max_shards").and_then(|v| v.as_usize())
                            .unwrap_or(max_shards));
                    }
                }
                let lists = arch.search_batch_with(&queries, &ks, &shards);
                hits_json_batch(arch, &lists)
            }
            // Session-complete assembly: every section of the named documents
            // (not a top-k window), so a multi-hop turn sees whole sessions.
            "sessions" => {
                let ids: std::collections::HashSet<String> =
                    req_strings(req, "doc_ids").into_iter().collect();
                let secs = arch.section_meta();
                let arr: Vec<String> = secs.iter()
                    .filter(|s| ids.is_empty() || ids.contains(&s.doc_id))
                    .map(section_json)
                    .collect();
                Ok(format!("{{\"ok\":true,\"sections\":[{}]}}", arr.join(",")))
            }
            "context" => {
                // Assemble the typed package in Rust: exact source bytes,
                // identity dedup, byte budget, version-conflict detection and
                // re-verification. Either explicit `refs` (a caller that
                // already has spans) or a `query` (search first) supplies the
                // working set; the reply is the same JSON the `context` CLI
                // prints.
                let intent = req.get("intent").and_then(|v| v.as_str()).unwrap_or("answer");
                let budget = req.get("budget").and_then(|v| v.as_usize()).unwrap_or(8192);
                let mut hits: Vec<rebar_organ::Hit> = Vec::new();
                if let Some(refs) = req.get("refs").and_then(|v| v.as_arr()) {
                    for r in refs {
                        let num = |key: &str, default: u64| r.get(key)
                            .and_then(|v| v.as_usize()).map(|n| n as u64).unwrap_or(default);
                        hits.push(rebar_organ::Hit {
                            source: SourceRef {
                                doc_id: r.get("doc_id").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                                version: num("version", 1) as u32,
                                start: num("start", 0),
                                end: num("end", 0),
                                section: r.get("section").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                            },
                            score: r.get("score").and_then(|v| v.as_num()).unwrap_or(0.0),
                            channels: Vec::new(),
                        });
                    }
                }
                let mut scope_label = req.get("scope_label").and_then(|v| v.as_str())
                    .unwrap_or("refs").to_string();
                let query_text = req.get("query").and_then(|v| v.as_str()).unwrap_or("");
                if hits.is_empty() {
                    let k = req.get("k").and_then(|v| v.as_usize()).unwrap_or(10);
                    let mut q = Query::parse(query_text);
                    if let Some(scope) = req.get("scope") {
                        apply_scope(scope, &mut q);
                    }
                    scope_label = query_text.to_string();
                    hits = rebar_organ::context::context_hits(arch, &q, k);
                }
                let mut pkg = if hits.is_empty() {
                    rebar_organ::context::ContextPackage::abstain(intent, &scope_label)
                } else {
                    rebar_organ::context::ContextPackage::build_focused(
                        arch, intent, &scope_label, &hits, budget,
                        budget.max(4096) as u64, Vec::new(), query_text)?
                };
                // Query-visible version discovery: the index holds the
                // latest version, so a caller must ask for the older ones
                // explicitly. Conflicts are reported either way; this adds
                // their bytes, each under its own version.
                if req.get("include_versions").and_then(|v| v.as_bool()).unwrap_or(false)
                    && !pkg.evidence.is_empty() {
                    let cap = ((budget as u64) / 8).clamp(1024, 4096);
                    pkg.add_older_versions(arch, query_text, cap)?;
                }
                Ok(pkg.to_json())
            }
            "events" => {
                // Structured event/timeline memory: `mode` is
                // search/profile/aggregate/timeline, `text` the question.
                let mode = req.get("mode").and_then(|v| v.as_str()).unwrap_or("search");
                let text = req.get("text").and_then(|v| v.as_str()).unwrap_or("");
                let k = req.get("k").and_then(|v| v.as_usize()).unwrap_or(10);
                let as_of = req.get("as_of").and_then(|v| v.as_usize()).unwrap_or(0) as u64;
                let mut q = Query::parse(text);
                if let Some(scope) = req.get("scope") {
                    apply_scope(scope, &mut q);
                }
                if mode == "check" {
                    let answer = req.get("answer").and_then(|v| v.as_str())
                        .unwrap_or("");
                    Ok(arch.check_answer(&q.text, answer, &q.scope, as_of)?
                        .to_json())
                } else {
                    Ok(arch.events(mode, &q.text, k, &q.scope, as_of)?.to_json())
                }
            }
            "ingest" => {
                let paths: Vec<String> = req.get("paths").and_then(|v| v.as_arr())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                    .unwrap_or_default();
                let opts = IngestOptions {
                    collection: req.get("collection").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    owner: req.get("owner").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    tags: req.get("tags").and_then(|v| v.as_arr())
                        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                        .unwrap_or_default(),
                };
                let only_id = req.get("doc_id").and_then(|v| v.as_str()).map(|s| s.to_string());
                arch.set_defer_save(true);
                let mut lines: Vec<String> = Vec::new();
                let mut text_items: Vec<IngestItem> = Vec::new();
                let mut slots: Vec<Option<rebar_organ::DocMeta>> = vec![None; paths.len()];
                for (i, f) in paths.iter().enumerate() {
                    if is_sheet_path(f) {
                        slots[i] = Some(arch.ingest_sheet(Path::new(f), only_id.as_deref(), &opts)?);
                    } else {
                        text_items.push(IngestItem::new(Path::new(f), only_id.clone(), opts.clone()));
                    }
                }
                if !text_items.is_empty() {
                    let metas = arch.ingest_many(&text_items)?;
                    let mut ti = 0usize;
                    for (i, f) in paths.iter().enumerate() {
                        if !is_sheet_path(f) {
                            slots[i] = Some(metas[ti].clone());
                            ti += 1;
                        }
                    }
                }
                arch.flush()?;
                arch.set_defer_save(false);
                for slot in slots.iter().flatten() {
                    lines.push(format!("{}@v{} ({} bytes kind={})", slot.id, slot.version, slot.len, slot.kind));
                }
                let arr: Vec<String> = lines.iter().map(|s| json_str(s)).collect();
                Ok(format!("{{\"ok\":true,\"ingested\":[{}]}}", arr.join(",")))
            }
            "delete" => {
                let doc = req.get("doc_id").and_then(|v| v.as_str()).unwrap_or("");
                let n = arch.delete(doc)?;
                Ok(format!("{{\"ok\":true,\"removed\":{n}}}"))
            }
            "ingest_blobs" => {
                let items_json = req.get("items").and_then(|v| v.as_arr()).cloned().unwrap_or_default();
                let mut blobs: Vec<IngestBlob> = Vec::new();
                for it in &items_json {
                    let doc_id = it.get("doc_id").and_then(|v| v.as_str()).unwrap_or("doc").to_string();
                    let b64 = it.get("content_b64").and_then(|v| v.as_str()).unwrap_or("");
                    let data = b64_decode(b64).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                    let opts = IngestOptions {
                        collection: it.get("collection").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                        owner: it.get("owner").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                        tags: it.get("tags").and_then(|v| v.as_arr())
                            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                            .unwrap_or_default(),
                    };
                    blobs.push(IngestBlob { doc_id, data, opts });
                }
                let metas = arch.ingest_blobs(blobs)?;
                let lines: Vec<String> = metas.iter()
                    .map(|m| json_str(&format!("{}@v{} ({} bytes kind={})", m.id, m.version, m.len, m.kind)))
                    .collect();
                Ok(format!("{{\"ok\":true,\"ingested\":[{}]}}", lines.join(",")))
            }
            "sections" => {
                let secs = arch.section_meta();
                let arr: Vec<String> = secs.iter().map(section_json).collect();
                Ok(format!("{{\"sections\":[{}]}}", arr.join(",")))
            }
            "join_on_record" => {
                let stems: Vec<String> = req.get("stems").and_then(|v| v.as_arr())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                    .unwrap_or_default();
                Ok(format!("{{\"ok\":true,\"join\":{}}}", arch.join_on_record(&stems)))
            }
            // Count spans covering every stem under the consumer's count rule.
            // `headers` is the consumer's synthetic `### file (kind)` line per
            // doc id, so the Rust count sees exactly the bytes Python scans.
            "count_spans" => {
                let stems = req_strings(req, "stems");
                let headers = req_headers(req);
                let scope = req_doc_scope(req);
                let n = arch.count_spans(&stems, &headers, scope.as_ref());
                Ok(format!("{{\"ok\":true,\"count\":{n}}}"))
            }
            // The consumer's exact span join: header line included, doc-id
            // scope applied. A verdict here needs no Python span scan.
            "join_on_record_spans" => {
                let stems = req_strings(req, "stems");
                let headers = req_headers(req);
                let scope = req_doc_scope(req);
                Ok(format!("{{\"ok\":true,\"join\":{}}}",
                    arch.join_on_record_spans(&stems, &headers, scope.as_ref())))
            }
            // Cross-document multi-span join: every wanted stem attested and
            // the spans connected through selective bridge stems. Returns the
            // evidence spans, missing stems and disconnected groups, so the
            // consumer can cite the chain or abstain honestly.
            "join_multi" => {
                let stems = req_strings(req, "stems");
                let headers = req_headers(req);
                let scope = req_doc_scope(req);
                let hdr = if headers.is_empty() { None } else { Some(&headers) };
                Ok(arch.join_multi_spans(&stems, hdr, scope.as_ref()).to_json())
            }
            "fetch" => {
                let doc_id = req.get("doc_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let version = req.get("version").and_then(|v| v.as_usize()).unwrap_or(1) as u32;
                let start = req.get("start").and_then(|v| v.as_usize()).unwrap_or(0) as u64;
                let end = req.get("end").and_then(|v| v.as_usize()).unwrap_or(0) as u64;
                let bytes = arch.fetch(&SourceRef { doc_id, version, start, end, section: String::new() })?;
                Ok(format!("{{\"bytes_b64\":{}}}", json_str(&b64_encode(&bytes))))
            }
            // Batched fetch: the consumer's virtual document reads thousands of
            // section ranges per query; one request per range costs a daemon
            // round trip each. Refs keep input order; blobs are base64.
            "fetch_many" => {
                let refs: Vec<SourceRef> = req.get("refs").and_then(|v| v.as_arr())
                    .map(|a| a.iter().filter_map(|r| {
                        Some(SourceRef {
                            doc_id: r.get("doc_id")?.as_str()?.to_string(),
                            version: r.get("version")?.as_usize()? as u32,
                            start: r.get("start")?.as_usize()? as u64,
                            end: r.get("end")?.as_usize()? as u64,
                            section: String::new(),
                        })
                    }).collect())
                    .unwrap_or_default();
                let blobs = arch.fetch_many(&refs)?;
                let arr: Vec<String> = blobs.iter().map(|b| json_str(&b64_encode(b))).collect();
                Ok(format!("{{\"ok\":true,\"blobs\":[{}]}}", arr.join(",")))
            }
            "stats" => {
                let (docs, sections, tiles, key_bytes) = arch.stats();
                Ok(format!("{{\"ok\":true,\"documents\":{docs},\"sections\":{sections},\"tiles\":{tiles},\"key_bytes\":{key_bytes},\"shards\":{}}}",
                    arch.shard_count()))
            }
            "py_stems" => {
                // Callers cache the set: with `since` they get only the stems
                // added since that generation, plus the archive epoch that
                // makes a generation comparable across archive re-creation.
                let since = req.get("since").and_then(|v| v.as_usize()).unwrap_or(0);
                let (gen, stems, reset) = arch.stem_vocab_py_since(since);
                let arr: Vec<String> = stems.iter().map(|s| json_str(s)).collect();
                Ok(format!("{{\"ok\":true,\"epoch\":{},\"gen\":{},\"reset\":{},\"stems\":[{}]}}",
                    json_str(&arch.epoch()), gen, reset, arr.join(",")))
            }
            "find_definition" => {
                let name = req.get("name").and_then(|v| v.as_str()).unwrap_or("");
                match arch.find_definition(name) {
                    None => Ok("{\"found\":false}".to_string()),
                    Some((src, bytes)) => {
                        let text = String::from_utf8_lossy(&bytes);
                        Ok(format!("{{\"found\":true,\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{},\"text\":{}}}",
                            json_str(&src.doc_id), src.version, src.start, src.end,
                            json_str(&src.section), json_str(&text)))
                    }
                }
            }
            "has_terms" => {
                let text = req.get("text").and_then(|v| v.as_str()).unwrap_or("");
                Ok(format!("{{\"ok\":true,\"present\":{}}}", arch.has_terms(text)))
            }
            // -- bi-temporal validity organ --------------------------------
            // The claim log is the archive's memory sidecar: append-only,
            // owner-scoped, replayed on daemon start. Every mutation is
            // fsynced by the serve loop before the reply is read by the
            // client, so an acknowledged claim survives a crash.
            "claim_ingest" => {
                let owner = req_str(req, "owner");
                let rows = req_claims(req);
                let results = validity.ingest(owner, &rows);
                let items: Vec<String> = results.iter().map(|r| format!(
                    "{{\"id\":{},\"status\":{},\"closed\":[{}],\"superseded_by\":{}}}",
                    r.id, json_str(r.status),
                    r.closed.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","),
                    r.superseded_by.map(|i| i.to_string()).unwrap_or_else(|| "null".into()),
                )).collect();
                Ok(format!("{{\"ok\":true,\"results\":[{}]}}", items.join(",")))
            }
            "as_of" => {
                let owner = req_str(req, "owner");
                let t = req_i64(req, "t").unwrap_or(0);
                let claims = match (req_str_opt(req, "subject"), req_str_opt(req, "relation")) {
                    (Some(subject), Some(relation)) => validity.as_of(owner, subject, relation, t),
                    _ => validity.as_of_owner(owner, t),
                };
                Ok(format!("{{\"ok\":true,\"claims\":[{}]}}", claims_json(&claims)))
            }
            "chain" => {
                let owner = req_str(req, "owner");
                let id = req.get("id").and_then(|v| v.as_usize()).unwrap_or(usize::MAX);
                // Unknown id and another owner's id are the same answer:
                // an id is not a capability and the reply must not say
                // which of the two it was. It is an empty chain, not an
                // error: a refusal is not a daemon failure.
                let chain = validity.chain(owner, id).unwrap_or_default();
                Ok(format!("{{\"ok\":true,\"chain\":[{}]}}", claims_json(&chain)))
            }
            "conflicts" => {
                let owner = req_str(req, "owner");
                let groups: Vec<String> = validity.conflicts(owner).iter().map(
                    |(_, s, r, claims)| format!(
                        "{{\"subject\":{},\"relation\":{},\"claims\":[{}]}}",
                        json_str(s), json_str(r), claims_json(claims))).collect();
                Ok(format!("{{\"ok\":true,\"conflicts\":[{}]}}", groups.join(",")))
            }
            "claim_revoke" => {
                let owner = req_str(req, "owner");
                let id = req.get("id").and_then(|v| v.as_usize()).unwrap_or(usize::MAX);
                let t = req_i64(req, "t").unwrap_or(0);
                Ok(format!("{{\"ok\":true,\"revoked\":{}}}", validity.revoke(owner, id, t)))
            }
            "certain" => {
                // KU/conflict resolver input: one value per key is an answer,
                // several live values are undetermined and never collapsed.
                let owner = req_str(req, "owner");
                let t = req_i64(req, "t").unwrap_or(0);
                let (certain, undetermined) = validity.certain(owner, t);
                let groups: Vec<String> = undetermined.iter().map(|(s, r, _, claims)| format!(
                    "{{\"subject\":{},\"relation\":{},\"claims\":[{}]}}",
                    json_str(s), json_str(r), claims_json(claims))).collect();
                Ok(format!("{{\"ok\":true,\"certain\":[{}],\"undetermined\":[{}]}}",
                           claims_json(&certain), groups.join(",")))
            }
            "validity_stats" => Ok(validity.stats().to_string()),
            "validity_compact" => {
                let n = validity.compact().map_err(|e| err(&e))?;
                Ok(format!("{{\"ok\":true,\"claims\":{n}}}"))
            }
            // PPR channel ops (see the `ppr-*` CLI verbs). `ppr_info` is
            // read-only; `ppr_rebuild` forces every shard's sidecar to be
            // regenerated; `ppr_search` runs the channel alone.
            "ppr_info" => Ok(arch.ppr_info()),
            "ppr_rebuild" => {
                arch.rebuild_ppr()?;
                Ok(arch.ppr_info())
            }
            "ppr_search" => {
                let query = req.get("query").and_then(|v| v.as_str()).unwrap_or("");
                let k = req.get("k").and_then(|v| v.as_usize()).unwrap_or(10);
                let mut q = Query::parse(query);
                if let Some(scope) = req.get("scope") {
                    apply_scope(scope, &mut q);
                }
                let hits = arch.ppr_search(&q.text, k, &q.scope);
                hits_json(arch, &hits)
            }
            _ => Err(err(&format!("unknown op {op}")).into()),
        }
    })();
    match result {
        Ok(s) => s,
        Err(e) => err(&e),
    }
}

fn serve(root: &Path) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{BufRead, Write};
    let mut arch = Archive::create(root)?;
    // Sleep-time consolidation can be armed for a daemon: it runs once at
    // startup, before the first query, and never inside one.
    if rebar_organ::consolidation::enabled() {
        arch.consolidate();
    }
    let mut validity = ValidityStore::open(&root.join("validity"))?;
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 { break; }
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        let resp = match parse_json(trimmed) {
            Ok(req) => {
                // A panicking request must not take the daemon down silently
                // (the client then falls back and can answer from unrelated
                // retrieval). Report it as a named error and stop serving:
                // the archive may be half-mutated by the panic.
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                    || handle_serve_request(&mut arch, &mut validity, &req))) {
                    Ok(resp) => resp,
                    Err(payload) => {
                        let msg = format!("organ panic: {}", panic_text(payload));
                        out.write_all(format!("{{\"error\":{}}}", json_str(&msg)).as_bytes())?;
                        out.write_all(b"\n")?;
                        out.flush()?;
                        break;
                    }
                }
            }
            Err(e) => format!("{{\"error\":{}}}", json_str(&e)),
        };
        // Journal every mutation before the reply leaves: the client treats a
        // reply as an acknowledgement, so a lost append would be a lost fact.
        if let Err(e) = validity.flush() {
            let msg = format!("validity journal write failed: {e}");
            out.write_all(format!("{{\"error\":{}}}", json_str(&msg)).as_bytes())?;
            out.write_all(b"\n")?;
            out.flush()?;
            break;
        }
        out.write_all(resp.as_bytes())?;
        out.write_all(b"\n")?;
        out.flush()?;
    }
    Ok(())
}


fn b64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    out
}

fn b64_decode(s: &str) -> Result<Vec<u8>, String> {
    fn val(c: u8) -> Result<u32, String> {
        match c {
            b'A'..=b'Z' => Ok((c - b'A') as u32),
            b'a'..=b'z' => Ok((c - b'a' + 26) as u32),
            b'0'..=b'9' => Ok((c - b'0' + 52) as u32),
            b'+' => Ok(62),
            b'/' => Ok(63),
            b'=' => Ok(0),
            b'\n' | b'\r' | b' ' | b'\t' => Ok(0),
            _ => Err(format!("bad base64 byte {c}")),
        }
    }
    let b: Vec<u8> = s.bytes().filter(|c| !matches!(c, b'\n' | b'\r' | b' ' | b'\t')).collect();
    if !b.len().is_multiple_of(4) { return Err("base64 length not multiple of 4".into()); }
    let mut out = Vec::with_capacity(b.len() * 3 / 4);
    for chunk in b.chunks(4) {
        let n = (val(chunk[0])? << 18) | (val(chunk[1])? << 12) | (val(chunk[2])? << 6) | val(chunk[3])?;
        out.push((n >> 16) as u8);
        if chunk[2] != b'=' { out.push((n >> 8) as u8); }
        if chunk[3] != b'=' { out.push(n as u8); }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Counts live bytes so a test can prove a read stayed bounded.
    struct Counting;
    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static PEAK: AtomicUsize = AtomicUsize::new(0);
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            let p = System.alloc(l);
            if !p.is_null() {
                let live = LIVE.fetch_add(l.size(), Ordering::Relaxed) + l.size();
                PEAK.fetch_max(live, Ordering::Relaxed);
            }
            p
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            LIVE.fetch_sub(l.size(), Ordering::Relaxed);
            System.dealloc(p, l)
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
            let q = System.realloc(p, l, new);
            if !q.is_null() {
                LIVE.fetch_sub(l.size(), Ordering::Relaxed);
                let live = LIVE.fetch_add(new, Ordering::Relaxed) + new;
                PEAK.fetch_max(live, Ordering::Relaxed);
            }
            q
        }
    }
    #[global_allocator]
    static COUNTING: Counting = Counting;

    fn tmp_base(name: &str) -> std::path::PathBuf {
        let base = std::env::temp_dir().join(format!("rebar_organ_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        base
    }

    #[test]
    fn a_caught_panic_is_reported_by_name() {
        // `main` and `serve` turn a panic into "organ panic: <message>"
        // instead of letting a crash look like an ordinary answer.
        let caught = std::panic::catch_unwind(|| panic!("range end out of range"))
            .unwrap_err();
        assert_eq!(panic_text(caught), "range end out of range");
        let owned: Box<dyn std::any::Any + Send> = Box::new(String::from("owned message"));
        assert_eq!(panic_text(owned), "owned message");
        let other: Box<dyn std::any::Any + Send> = Box::new(7u32);
        assert_eq!(panic_text(other), "unknown panic");
    }

    #[test]
    fn hits_json_keeps_hit_order_spans_and_truncation() {
        let base = tmp_base("hits_json");
        let src = base.join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("a.md"), "# A\nneedle one in alpha\n# B\nneedle two in alpha\n").unwrap();
        std::fs::write(src.join("b.md"), "# C\nneedle three in beta\n").unwrap();
        let long = format!("# Long\n{}\n", "needle ".repeat(500));
        std::fs::write(src.join("long.md"), long).unwrap();
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["a.md", "b.md", "long.md"] {
            arch.ingest(&src.join(n), None).unwrap();
        }
        let hits = arch.search("needle", 10);
        assert!(hits.len() >= 4, "{hits:?}");
        let json = hits_json(&arch, &hits).unwrap();
        let parsed = parse_json(&json).unwrap();
        let arr = parsed.as_arr().unwrap();
        assert_eq!(arr.len(), hits.len());
        for (v, h) in arr.iter().zip(&hits) {
            assert_eq!(v.get("doc_id").and_then(|x| x.as_str()), Some(h.source.doc_id.as_str()));
            assert_eq!(v.get("version").and_then(|x| x.as_usize()), Some(h.source.version as usize));
            assert_eq!(v.get("start").and_then(|x| x.as_usize()), Some(h.source.start as usize));
            assert_eq!(v.get("end").and_then(|x| x.as_usize()), Some(h.source.end as usize));
            let bytes = arch.fetch(&h.source).unwrap();
            let text = String::from_utf8_lossy(&bytes);
            let expected: String = text.chars().take(2000).collect();
            assert_eq!(v.get("text").and_then(|x| x.as_str()), Some(expected.as_str()));
            let truncated = matches!(v.get("truncated"), Some(Json::Bool(true)));
            assert_eq!(truncated, text.chars().count() > 2000);
        }
        assert!(matches!(parse_json(&hits_json(&arch, &[]).unwrap()).unwrap(), Json::Arr(a) if a.is_empty()));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn hits_json_reads_only_the_excerpt_prefix() {
        let base = tmp_base("hits_json_prefix");
        let src = base.join("src");
        std::fs::create_dir_all(&src).unwrap();
        // one heading, one section, ~1.5 MB of prose: a stand-in for a long
        // document whose only section is the whole file
        let long = format!("# Long\n{}", "needle alpha beta gamma delta epsilon\n".repeat(40000));
        std::fs::write(src.join("long.md"), long).unwrap();
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("long.md"), None).unwrap();
        let hits = arch.search("needle", 5);
        assert!(!hits.is_empty());
        let big = hits.iter()
            .find(|h| h.source.end - h.source.start > EXCERPT_FETCH_BYTES)
            .expect("a section longer than the excerpt budget");
        let r = excerpt_ref(&big.source);
        assert_eq!(r.start, big.source.start);
        assert_eq!(r.end, big.source.start + EXCERPT_FETCH_BYTES);
        assert_eq!(r.doc_id, big.source.doc_id);
        assert_eq!(r.version, big.source.version);
        assert_eq!(r.section, big.source.section);
        // the emitted text is unchanged by the bounded read: still exactly
        // the first EXCERPT_CHARS chars of the full section, and `truncated`
        // still reports that the section has more
        let json = hits_json(&arch, &hits).unwrap();
        let parsed = parse_json(&json).unwrap();
        let arr = parsed.as_arr().unwrap();
        assert_eq!(arr.len(), hits.len());
        // ... and it got there without reading the section into memory: the
        // bytes fetched for the excerpt stay bounded by EXCERPT_FETCH_BYTES,
        // so a second call allocates a few KB, not the whole section
        let live0 = LIVE.load(Ordering::Relaxed);
        PEAK.store(live0, Ordering::Relaxed);
        let _ = hits_json(&arch, &hits).unwrap();
        let peak = PEAK.load(Ordering::Relaxed) - live0;
        assert!(peak < 400_000,
                "hits_json allocated {peak} bytes for a {} byte section",
                big.source.end - big.source.start);
        for (v, h) in arr.iter().zip(&hits) {
            let full = String::from_utf8_lossy(&arch.fetch(&h.source).unwrap()).into_owned();
            let expected: String = full.chars().take(EXCERPT_CHARS).collect();
            assert_eq!(v.get("text").and_then(|x| x.as_str()), Some(expected.as_str()));
            let truncated = matches!(v.get("truncated"), Some(Json::Bool(true)));
            assert_eq!(truncated, full.chars().count() > EXCERPT_CHARS);
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn ppr_daemon_ops_are_advertised_and_answer() {
        let base = tmp_base("ppr_ops");
        let src = base.join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("a.md"), "# A\nAlice works at Acme Corp.\n").unwrap();
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("a.md"), None).unwrap();
        let mut validity = ValidityStore::open(&base.join("validity")).unwrap();
        let ping = handle_serve_request(&mut arch, &mut validity, &parse_json("{\"op\":\"ping\"}").unwrap());
        let ping = parse_json(&ping).unwrap();
        let ops = ping.get("ops").and_then(|v| v.as_arr()).unwrap();
        for op in ["ppr_info", "ppr_rebuild", "ppr_search"] {
            assert!(ops.iter().any(|o| o.as_str() == Some(op)), "{op} advertised: {ops:?}");
        }
        let info = handle_serve_request(&mut arch, &mut validity, &parse_json("{\"op\":\"ppr_info\"}").unwrap());
        let info = parse_json(&info).unwrap();
        assert!(matches!(info.get("enabled"), Some(Json::Bool(false))),
            "gate is off by default: {info:?}");
        assert!(info.get("global").is_some());
        let rebuilt = handle_serve_request(&mut arch, &mut validity, &parse_json("{\"op\":\"ppr_rebuild\"}").unwrap());
        assert!(parse_json(&rebuilt).unwrap().get("shards").is_some());
        let hits = handle_serve_request(&mut arch, &mut validity,
            &parse_json("{\"op\":\"ppr_search\",\"query\":\"Alice\",\"k\":5}").unwrap());
        assert_eq!(hits, "[]", "disabled channel abstains instead of erroring");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn rerank_hits_orders_by_reader_score_and_keeps_search_rank() {
        let base = tmp_base("rerank_hits");
        let src = base.join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("tide.md"),
            "# Tide\n\nthe tide clock shows the water level twice a day\n").unwrap();
        std::fs::write(src.join("garden.md"),
            "# Garden\n\nturn the compost heap every week in the dry season\n").unwrap();
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for name in ["tide.md", "garden.md"] {
            arch.ingest(&src.join(name), None).unwrap();
        }
        let model = rebar_organ::reader::ReaderModel {
            dim: 4, q_buckets: 8, d_buckets: 8, i_buckets: 16, token_cap: 8,
            q_emb: (0..32).map(|i| (i % 7) as f32 * 0.1).collect(),
            d_emb: (0..32).map(|i| (i % 5) as f32 * 0.2).collect(),
            i_w: (0..16).map(|i| (i % 3) as f32 * 0.05).collect(),
            ..Default::default()
        };
        let (ranked, _search_seconds) = rerank_hits(&arch, Some(&model), "tide clock water level", None, 10).unwrap();
        assert!(!ranked.is_empty());
        // sorted by reader score
        assert!(ranked.windows(2).all(|w| w[0].2 >= w[1].2), "{ranked:?}");
        // the search rank is preserved, not recomputed after sorting
        let mut search_ranks: Vec<usize> = ranked.iter().map(|r| r.0).collect();
        search_ranks.sort();
        assert_eq!(search_ranks, (1..=ranked.len()).collect::<Vec<_>>());
        // the tide document is in the candidate list and scores
        assert!(ranked.iter().any(|r| r.3.source.doc_id == "tide"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn daemon_rounds_op_reports_provenance_and_info() {
        let base = tmp_base("daemon_rounds");
        let src = base.join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("s1.md"),
            "# Session s1 2023-04-10\n\n## 00 User (2023-04-10)\n\nI adopted a dog named Rex in April.\n\n## 01 Assistant (2023-04-10)\n\nLovely choice.\n\n## 02 User (2023-04-10)\n\nBananas are yellow.\n\n## 03 Assistant (2023-04-10)\n\nIndeed.\n").unwrap();
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("s1.md"), Some("s1")).unwrap();
        let mut validity = ValidityStore::open(&base.join("validity")).unwrap();

        let ping = parse_json(&handle_serve_request(&mut arch, &mut validity,
            &parse_json(r#"{"op":"ping"}"#).unwrap())).unwrap();
        let ops = ping.get("ops").and_then(|v| v.as_arr()).unwrap();
        assert!(ops.iter().any(|o| o.as_str() == Some("rounds")), "{ping:?}");

        let info = parse_json(&handle_serve_request(&mut arch, &mut validity,
            &parse_json(r#"{"op":"rounds","action":"info"}"#).unwrap())).unwrap();
        assert_eq!(info.get("rounds").and_then(|v| v.as_usize()), Some(2), "{info:?}");
        assert_eq!(info.get("docs").and_then(|v| v.as_usize()), Some(1));

        let res = parse_json(&handle_serve_request(&mut arch, &mut validity,
            &parse_json(r#"{"op":"rounds","query":"what is my dog named","k":5,"neighbors":1,"budget":4096}"#).unwrap())).unwrap();
        let hits = res.get("hits").and_then(|v| v.as_arr()).unwrap();
        assert!(!hits.is_empty(), "{res:?}");
        let h = &hits[0];
        let round = h.get("round").unwrap();
        assert_eq!(round.get("turn_start").and_then(|v| v.as_usize()), Some(0));
        assert_eq!(round.get("turn_end").and_then(|v| v.as_usize()), Some(1));
        assert!(round.get("date_min").and_then(|v| v.as_usize()).unwrap_or(0) >= 20230410);
        let turns = h.get("turns").and_then(|v| v.as_arr()).unwrap();
        assert!(turns.len() >= 2, "turn refs missing: {h:?}");
        // every turn ref stays inside the round span
        let start = round.get("start").and_then(|v| v.as_usize()).unwrap();
        let end = round.get("end").and_then(|v| v.as_usize()).unwrap();
        for t in turns {
            let ts = t.get("start").and_then(|v| v.as_usize()).unwrap();
            let te = t.get("end").and_then(|v| v.as_usize()).unwrap();
            assert!(ts >= start && te <= end, "turn {ts}..{te} outside {start}..{end}");
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn reader_rerank_is_stateless_and_negotiates_features() {
        let raw = "{\"query\":\"when did I move?\",\"candidates\":[\
                   {\"id\":\"a\",\"text\":\"I moved in March 2023.\"},\
                   {\"id\":\"b\",\"text\":\"nothing happened\"}]}";
        let reply = parse_json(&reader_rerank(raw).unwrap()).unwrap();
        assert_eq!(reply.get("mode").and_then(Json::as_str), Some("heuristic"));
        assert_eq!(reply.get("n").and_then(Json::as_usize), Some(2));
        let ranked = reply.get("candidates").and_then(Json::as_arr).unwrap();
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].get("id").and_then(Json::as_str), Some("a"));
        // Same request, same bytes: no state survives between calls.
        assert_eq!(reader_rerank(raw).unwrap(), reader_rerank(raw).unwrap());
        // An unknown requested feature is reported, not silently dropped.
        let asked = reader_rerank(
            "{\"query\":\"q\",\"features\":[\"nope\"],\"candidates\":[]}").unwrap();
        let asked = parse_json(&asked).unwrap();
        assert_eq!(asked.get("requested_unknown").and_then(Json::as_arr)
                   .map(|rows| rows.len()), Some(1));
        // Malformed input is a named error, never a panic.
        assert!(reader_rerank("not json").is_err());
    }
}
