//! JSON-lines server for the web CPU runtime.
//!
//! Persistent process: one JSON request per stdin line, one JSON response per
//! stdout line. Fast enough that the Python organ can treat it as a local
//! function (pipe round trip is sub-millisecond).

use rebar_web::bert::BertQa;
use rebar_web::spm::T5Tokenizer;
use rebar_web::t5::{Draw, T5Gen};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::time::Instant;

struct Args {
    qa_weights: String,
    qa_vocab: String,
    t5_weights: String,
    t5_looped_weights: String,
    t5_tokenizer: String,
    qa_max_len: usize,
    t5_max_input: usize,
    t5_max_target: usize,
    no_qa: bool,
    no_t5: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        qa_weights: String::new(),
        qa_vocab: String::new(),
        t5_weights: String::new(),
        t5_looped_weights: String::new(),
        t5_tokenizer: String::new(),
        qa_max_len: 384,
        t5_max_input: 512,
        t5_max_target: 192,
        no_qa: false,
        no_t5: false,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let k = argv[i].as_str();
        let mut next = || -> String {
            i += 1;
            argv.get(i).cloned().unwrap_or_default()
        };
        match k {
            "--qa-weights" => a.qa_weights = next(),
            "--qa-vocab" => a.qa_vocab = next(),
            "--t5-weights" => a.t5_weights = next(),
            "--t5-looped-weights" => a.t5_looped_weights = next(),
            "--t5-tokenizer" => a.t5_tokenizer = next(),
            "--qa-max-len" => a.qa_max_len = next().parse().unwrap_or(384),
            "--t5-max-input" => a.t5_max_input = next().parse().unwrap_or(512),
            "--t5-max-target" => a.t5_max_target = next().parse().unwrap_or(192),
            "--no-qa" => a.no_qa = true,
            "--no-t5" => a.no_t5 = true,
            _ => return Err(format!("unknown argument {k}")),
        }
        i += 1;
    }
    Ok(a)
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("web_serve: {e}");
            std::process::exit(2);
        }
    };
    let mut t0 = Instant::now();
    let mut qa: Option<BertQa> = None;
    let mut gen: Option<T5Gen> = None;
    let mut gen_looped: Option<T5Gen> = None;
    let mut tok: Option<T5Tokenizer> = None;
    if !args.no_qa && !args.qa_weights.is_empty() && !args.qa_vocab.is_empty() {
        match BertQa::load(&args.qa_weights, &args.qa_vocab) {
            Ok(m) => qa = Some(m),
            Err(e) => {
                eprintln!("web_serve: qa load failed: {e}");
                std::process::exit(3);
            }
        }
    }
    if !args.no_t5 && !args.t5_weights.is_empty() && !args.t5_tokenizer.is_empty() {
        match (
            T5Gen::load(&args.t5_weights, args.t5_max_input, args.t5_max_target),
            T5Tokenizer::from_json(&args.t5_tokenizer),
        ) {
            (Ok(m), Ok(t)) => {
                gen = Some(m);
                tok = Some(t);
            }
            (Err(e), _) => {
                eprintln!("web_serve: t5 load failed: {e}");
                std::process::exit(4);
            }
            (_, Err(e)) => {
                eprintln!("web_serve: tokenizer load failed: {e}");
                std::process::exit(5);
            }
        }
    }
    if tok.is_none() && !args.t5_tokenizer.is_empty() {     // the generative head on its own
        match T5Tokenizer::from_json(&args.t5_tokenizer) {
            Ok(t) => tok = Some(t),
            Err(e) => {
                eprintln!("web_serve: tokenizer load failed: {e}");
                std::process::exit(5);
            }
        }
    }
    if !args.no_t5 && !args.t5_looped_weights.is_empty() {
        match T5Gen::load(&args.t5_looped_weights, args.t5_max_input, args.t5_max_target) {
            Ok(m) => gen_looped = Some(m),
            Err(e) => {
                eprintln!("web_serve: looped t5 load failed: {e}");
                std::process::exit(6);
            }
        }
    }
    eprintln!("web_serve: models loaded in {:.2}s", t0.elapsed().as_secs_f64());
    t0 = Instant::now();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(out, "{}", json!({"error": format!("bad json: {e}")}));
                let _ = out.flush();
                continue;
            }
        };
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let op = req.get("op").and_then(|v| v.as_str()).unwrap_or("");
        let resp = match op {
            "qa" => {
                let question = req.get("question").and_then(|v| v.as_str()).unwrap_or("");
                let max_len = req
                    .get("max_len")
                    .and_then(|v| v.as_u64())
                    .map(|x| x as usize)
                    .unwrap_or(args.qa_max_len);
                let contexts: Vec<String> = req
                    .get("contexts")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                match qa.as_ref() {
                    None => json!({"id": id, "error": "qa model not loaded"}),
                    Some(model) => {
                        let t = Instant::now();
                        let mut results: Vec<Value> = Vec::with_capacity(contexts.len());
                        let mut err = None;
                        for c in &contexts {
                            match model.span(question, c, max_len) {
                                Ok((ans, score)) => results.push(json!([ans, score])),
                                Err(e) => {
                                    err = Some(format!("{e}"));
                                    break;
                                }
                            }
                        }
                        match err {
                            Some(e) => json!({"id": id, "error": e}),
                            None => json!({"id": id, "results": results,
                                "ms": t.elapsed().as_secs_f64() * 1000.0}),
                        }
                    }
                }
            }
            "gen" => {
                let source = req.get("source").and_then(|v| v.as_str()).unwrap_or("");
                match (gen.as_ref(), tok.as_ref()) {
                    (None, _) | (_, None) => json!({"id": id, "error": "t5 model not loaded"}),
                    (Some(model), Some(tok)) => {
                        let t = Instant::now();
                        let loops = req
                            .get("loops")
                            .and_then(|v| v.as_u64())
                            .map(|x| x as usize)
                            .unwrap_or_else(|| model.default_loops());
                        let ids = tok.encode(source, model.max_input);
                        let ids_u: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
                        match model.generate(&ids_u, loops) {
                            Ok(out_ids) => {
                                let out_i: Vec<i32> =
                                    out_ids.iter().map(|&x| x as i32).collect();
                                json!({"id": id, "text": tok.decode(&out_i),
                                    "ids": out_i, "loops": loops,
                                    "ms": t.elapsed().as_secs_f64() * 1000.0})
                            }
                            Err(e) => json!({"id": id, "error": format!("{e}")}),
                        }
                    }
                }
            }
            "gen_looped" => {
                let source = req.get("source").and_then(|v| v.as_str()).unwrap_or("");
                match (gen_looped.as_ref(), tok.as_ref()) {
                    (None, _) | (_, None) => json!({"id": id, "error": "looped t5 model not loaded"}),
                    (Some(model), Some(tok)) => {
                        let t = Instant::now();
                        let loops = req
                            .get("loops")
                            .and_then(|v| v.as_u64())
                            .map(|x| x as usize)
                            .unwrap_or_else(|| model.default_loops());
                        // with a seed: new wording, drawn. Without: the likeliest, as before
                        let seed = req.get("seed").and_then(|v| v.as_u64());
                        let number = |name: &str, or: f64| {
                            req.get(name).and_then(|v| v.as_f64()).unwrap_or(or) as f32
                        };
                        let ids = match seed {
                            Some(_) => tok.encode_slots(source, model.max_input),
                            None => tok.encode(source, model.max_input),
                        };
                        let ids_u: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
                        let made = match seed {
                            Some(seed) => {
                                let how = Draw {
                                    temperature: number("temperature", 0.8),
                                    top_p: number("top_p", 0.9),
                                    seed,
                                };
                                model.draw(&ids_u, loops, &how, &tok.banned())
                            }
                            None => model.generate(&ids_u, loops),
                        };
                        match made {
                            Ok(out_ids) => {
                                let out_i: Vec<i32> =
                                    out_ids.iter().map(|&x| x as i32).collect();
                                let text = match seed {
                                    Some(_) => tok.decode_slots(&out_i),
                                    None => tok.decode(&out_i),
                                };
                                json!({"id": id, "text": text,
                                    "ids": out_i, "loops": loops,
                                    "ms": t.elapsed().as_secs_f64() * 1000.0})
                            }
                            Err(e) => json!({"id": id, "error": format!("{e}")}),
                        }
                    }
                }
            }
            "tokenize" => {
                // debug helper: t5 ids for a text
                match tok.as_ref() {
                    None => json!({"id": id, "error": "t5 tokenizer not loaded"}),
                    Some(tok) => {
                        let text = req.get("text").and_then(|v| v.as_str()).unwrap_or("");
                        let max_len = req
                            .get("max_len")
                            .and_then(|v| v.as_u64())
                            .map(|x| x as usize)
                            .unwrap_or(512);
                        let ids = tok.encode(text, max_len);
                        json!({"id": id, "ids": ids})
                    }
                }
            }
            "qa_tokenize" => {
                match qa.as_ref() {
                    None => json!({"id": id, "error": "qa model not loaded"}),
                    Some(model) => {
                        let q = req.get("question").and_then(|v| v.as_str()).unwrap_or("");
                        let c = req.get("context").and_then(|v| v.as_str()).unwrap_or("");
                        let max_len = req
                            .get("max_len")
                            .and_then(|v| v.as_u64())
                            .map(|x| x as usize)
                            .unwrap_or(args.qa_max_len);
                        let (ids, types) = model.tok.encode_pair(q, c, max_len);
                        json!({"id": id, "ids": ids, "types": types})
                    }
                }
            }
            "enc" => match (gen.as_ref(), tok.as_ref()) {
                (Some(model), Some(tok)) => {
                    let text = req.get("text").and_then(|v| v.as_str()).unwrap_or("");
                    let ids = tok.encode(text, model.max_input);
                    let ids_u: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
                    match model.encode_flat(&ids_u) {
                        Ok((dims, flat)) => json!({"id": id, "dims": dims, "flat": flat, "ids": ids}),
                        Err(e) => json!({"id": id, "error": format!("{e}")}),
                    }
                }
                _ => json!({"id": id, "error": "t5 not loaded"}),
            },
            "trace" => match (gen.as_ref(), tok.as_ref()) {
                (Some(model), Some(tok)) => {
                    let text = req.get("text").and_then(|v| v.as_str()).unwrap_or("");
                    let ids = tok.encode(text, model.max_input);
                    let ids_u: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
                    match model.encode_trace(&ids_u) {
                        Ok(t) => json!({"id": id, "trace": t, "ids": ids}),
                        Err(e) => json!({"id": id, "error": format!("{e}")}),
                    }
                }
                _ => json!({"id": id, "error": "t5 not loaded"}),
            },
            "dbg" => match (gen.as_ref(), tok.as_ref()) {
                (Some(model), Some(tok)) => {
                    let text = req.get("text").and_then(|v| v.as_str()).unwrap_or("");
                    let ids = tok.encode(text, model.max_input);
                    let ids_u: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
                    match model.encode_debug(&ids_u) {
                        Ok(t) => json!({"id": id, "dbg": t}),
                        Err(e) => json!({"id": id, "error": format!("{e}")}),
                    }
                }
                _ => json!({"id": id, "error": "t5 not loaded"}),
            },
            "ping" => json!({"id": id, "ok": true}),
            _ => json!({"id": id, "error": format!("unknown op {op}")}),
        };
        let _ = writeln!(out, "{resp}");
        let _ = out.flush();
    }
    let _ = t0;
}
