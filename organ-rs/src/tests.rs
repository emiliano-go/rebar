use super::*;

    fn tmpdir(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "rebar-organ-test-{}-{}-{}",
            std::process::id(), name,
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }
    fn put(dir: &Path, name: &str, content: &str) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, content).unwrap();
        p
    }
    fn meta_tuples(docs: &[DocMeta]) -> Vec<(String, u32, u64, u64)> {
        docs.iter().map(|m| (m.id.clone(), m.version, m.len, m.fingerprint)).collect()
    }
    // independent of the `latest` index: fold every stored version
    fn brute_latest(arch: &Archive) -> Vec<DocMeta> {
        let mut latest: HashMap<String, DocMeta> = HashMap::new();
        for m in arch.versions.values() {
            match latest.get(&m.id) {
                Some(e) if e.version >= m.version => {}
                _ => { latest.insert(m.id.clone(), m.clone()); }
            }
        }
        let mut docs: Vec<DocMeta> = latest.into_values().collect();
        docs.sort_by(|a, b| a.id.cmp(&b.id));
        docs
    }
    fn blob_items() -> Vec<IngestBlob> {
        (0..40).map(|i| IngestBlob {
            doc_id: format!("doc{i:02}"),
            data: format!("# Doc {i}\nthe shared phrase needle{i} appears here with body {i}\n").into_bytes(),
            opts: IngestOptions::default(),
        }).collect()
    }

    #[test]
    fn tokenize_unicode_and_ids() {
        let t = tokenize("Café_2026 — Привет, мир! invoice-0042");
        assert!(t.iter().any(|x| x == "café_2026"), "{t:?}");
        assert!(t.iter().any(|x| x == "привет"), "{t:?}");
        assert!(t.iter().any(|x| x == "мир"), "{t:?}");
        assert!(t.iter().any(|x| x == "0042"), "{t:?}");
        let c = tokenize_case("Invoice-0042 ACME");
        assert!(c.iter().any(|x| x == "Invoice"), "{c:?}");
        assert!(c.iter().any(|x| x == "ACME"), "{c:?}");
    }
    #[test]
    fn tokenize_cjk_bigrams() {
        let t = tokenize("日本語のテキストです");
        assert!(t.len() > 2, "{t:?}");
        assert!(t.iter().all(|x| x.chars().count() == 2), "{t:?}");
    }
    #[test]
    fn search_then_fetch_exact_span() {
        let base = tmpdir("fetch");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "guide.md", "# Alpha\nplain intro text here\n# Beta\nthe plumber charge is 42 dollars\n# Gamma\nunrelated closing words\n");
        let root = base.join("archive");
        let mut arch = Archive::create(&root).unwrap();
        arch.ingest(&src.join("guide.md"), None).unwrap();
        let hits = arch.search("plumber charge dollars", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source.section, "Beta", "{hits:?}");
        let bytes = arch.fetch(&hits[0].source).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("plumber charge is 42 dollars"), "{text}");
        let stored = std::fs::read(root.join("documents/guide.v1.bin")).unwrap();
        assert_eq!(&stored[hits[0].source.start as usize..hits[0].source.end as usize], &bytes[..]);
    }
    #[test]
    fn section_bm25_boosts_heading_field() {
        let base = tmpdir("section-field");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // Same body evidence, but only alpha carries the query term in its
        // section path: the heading field must put alpha first.
        put(&src, "alpha.md", "# Widget\nThe procedure is described here for operators.\n");
        put(&src, "beta.md", "# Procedure\nThe widget is described here for operators.\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("alpha.md"), None).unwrap();
        arch.ingest(&src.join("beta.md"), None).unwrap();
        let hits = arch.search("widget", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source.doc_id, "alpha", "{hits:?}");
    }
    #[test]
    fn section_scores_aggregate_to_doc_by_max() {
        let base = tmpdir("section-max");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // spread has two sections with one needle each; dense has one section
        // with three. Sum aggregation could favour spread, max must not.
        put(&src, "spread.md", "# One\nneedle here\n# Two\nneedle here\n");
        put(&src, "dense.md", "# All\nneedle needle needle here\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("spread.md"), None).unwrap();
        arch.ingest(&src.join("dense.md"), None).unwrap();
        let hits = arch.search("needle", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source.doc_id, "dense", "{hits:?}");
    }

    #[test]
    fn variants_are_language_gated() {
        assert!(!variants_allowed(Variants::Auto, Some("en")));
        assert!(variants_allowed(Variants::Auto, Some("es")));
        // no language evidence (a short or mixed query) keeps every form
        assert!(variants_allowed(Variants::Auto, None));
        assert!(variants_allowed(Variants::On, Some("en")));
        assert!(!variants_allowed(Variants::Off, Some("es")));
        // and the policy reaches the expansion, not just the predicate
        let toks = tokenize("the information of the system and the running process");
        assert_eq!(crate::lang::detect(&toks), Some("en"), "{toks:?}");
        let auto = expand_terms_mode(&toks, 3, Variants::Auto);
        let on = expand_terms_mode(&toks, 3, Variants::On);
        assert!(auto.len() < on.len(), "auto {auto:?} on {on:?}");
    }

    #[test]
    fn bm25_length_norm_and_k1_are_configurable() {
        let base = tmpdir("bm25-knobs");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // one section each: a-short holds the term once, z-dense three times
        put(&src, "a-short.md", "# S\nneedle\n");
        put(&src, "z-dense.md", "# D\nneedle needle needle\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("a-short.md"), None).unwrap();
        arch.ingest(&src.join("z-dense.md"), None).unwrap();
        let q = Query::parse("needle");
        let base_tune = Tuning { expand_mode: 3, variants: Variants::Off,
                                 w_section: 1e9, ..Default::default() };
        let top = |t: &Tuning| arch.search_query_tuned(&q, 1, t)[0].source.doc_id.clone();
        // b=1 punishes the longer section: the short one wins
        assert_eq!(top(&Tuning { bm25_b_body: 1.0, ..base_tune }), "a-short");
        // b=0 keeps tf: the repeated term wins
        assert_eq!(top(&Tuning { bm25_b_body: 0.0, ..base_tune }), "z-dense");
        // k1=0 removes tf saturation, so the two tie and the id decides
        assert_eq!(top(&Tuning { bm25_b_body: 0.0, bm25_k1: 0.0, ..base_tune }), "a-short");
    }

    #[test]
    fn global_score_fusion_matches_one_shard_order() {
        let base = tmpdir("global-fusion");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let mut multi = Archive::create_with_shards(&base.join("many"), 4).unwrap();
        let mut single = Archive::create_with_shards(&base.join("one"), 1).unwrap();
        // three strong documents in shard 0, three weak ones in shard 1: rank
        // fusion gives every shard's first document the same weight, so it
        // promotes a weak one; global scores compare them on one scale.
        let mut ids: Vec<(usize, String)> = Vec::new();
        for want in [0usize, 1] {
            for n in 0..3 {
                let id = (0..1000).map(|i| format!("s{want}d{n}-{i}"))
                    .find(|id| multi.shard_of(id) == want).unwrap();
                ids.push((want, id));
            }
        }
        for (want, id) in &ids {
            let text = if *want == 0 {
                format!("# T\nneedle needle needle needle needle {id}\n")
            } else {
                format!("# T\nneedle {} {id}\n", "filler ".repeat(200))
            };
            let p = put(&src, &format!("{id}.md"), &text);
            multi.ingest(&p, None).unwrap();
            single.ingest(&p, None).unwrap();
        }
        let tune_rrf = Tuning { expand_mode: 3, variants: Variants::Off,
                                w_section: 1e9, global_fusion: false,
                                ..Default::default() };
        let tune_global = Tuning { global_fusion: true, ..tune_rrf };
        let q = Query::parse("needle");
        let ids_of = |hits: Vec<Hit>| hits.into_iter()
            .map(|h| h.source.doc_id).collect::<Vec<_>>();
        let one = ids_of(single.search_query_tuned(&q, 2, &tune_rrf));
        let global = ids_of(multi.search_query_tuned(&q, 2, &tune_global));
        let rrf = ids_of(multi.search_query_tuned(&q, 2, &tune_rrf));
        assert_eq!(global, one, "global fusion must reproduce one-shard order");
        assert!(rrf.iter().any(|d| d.starts_with("s1")),
                "rank fusion should promote a weak shard-1 doc: {rrf:?}");
        assert!(global.iter().all(|d| d.starts_with("s0")), "{global:?}");
    }
    #[test]
    fn join_on_record_trailing_e_variant() {
        let base = tmpdir("join-e");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // 'leaves' stems to 'leav'; a question that says 'leave' must still join.
        put(&src, "harbour.md", "# Harbour\nwhen the harbour master leaves, the relief team takes over\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("harbour.md"), None).unwrap();
        assert!(arch.join_on_record(&["harbo".into(), "leave".into()]));
        assert!(!arch.join_on_record(&["harbo".into(), "plumb".into()]));
    }
    #[test]
    fn join_sees_terms_interned_after_the_stem_map_was_built() {
        // The stem map used to be a OnceLock built from the vocabulary at the
        // first join and never invalidated: a daemon that ingested after
        // answering one join could not attest any new word. Warm the map,
        // ingest a document with a term it has never seen, join again.
        let dir = tmpdir("stem-invalidate");
        let mut a = Archive::create(&dir).unwrap();
        a.ingest(&put(&dir, "a.md", "harbor notes about docking\n"), Some("a")).unwrap();
        assert!(a.join_on_record(&["harbo".into()]));
        a.ingest(&put(&dir, "b.md", "quokka sighting near the pier\n"), Some("b")).unwrap();
        assert!(a.join_on_record(&["quokk".into()]),
                "join must see terms interned after the map was built");
    }

    #[test]
    fn join_on_record_needs_one_window() {
        let base = tmpdir("join-window");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let mut body = String::from("# Long\nharbour ");
        // Past JOIN_SECTION_MAX: a long section is still scanned in strict
        // windows, so two words far apart in a 400 KB log do not join.
        for _ in 0..12000 { body.push_str("dummy "); }
        body.push_str("leave\n");
        put(&src, "long.md", &body);
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("long.md"), None).unwrap();
        // both words are in the section, but not in the same join window
        assert!(!arch.join_on_record(&["harbo".into(), "leave".into()]));
    }
    #[test]
    fn join_on_record_window_boundary_does_not_split_a_line() {
        let base = tmpdir("join-boundary");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // 'harbour' ends just past a 4096-byte cut and 'leave' starts after it:
        // two overlapping windows must still see them together.
        let mut body = String::from("# Long\n");
        body.push_str(&"x".repeat(4090 - body.len()));
        body.push_str(" harbour leave ");
        body.push_str(&"y ".repeat(40000));
        put(&src, "log.md", &body);
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("log.md"), None).unwrap();
        assert!(arch.join_on_record(&["harbo".into(), "leave".into()]));
    }
    #[test]
    fn join_on_record_small_section_is_one_unit() {
        let base = tmpdir("join-unit");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // A table header and its row are one record even 5 KB apart: the
        // section is small enough to be a unit, so the join holds.
        let mut body = String::from("# Ledger\nrow,item,amount\n");
        for i in 0..200 { body.push_str(&format!("{i},ordinary item,{i}\n")); }
        body.push_str("1150,zircon widget,7341\n");
        put(&src, "ledger.csv", &body);
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("ledger.csv"), None).unwrap();
        assert!(body.len() > JOIN_WINDOW);
        assert!(arch.join_on_record(&["amoun".into(), "widge".into(),
                                      "zirco".into()]));
    }
    /// The Python count rule, transcribed: per span (header line + section
    /// bytes), the set of `[A-Za-z]{2,}` runs stemmed by `py_stem5`, and the
    /// span counts when it covers every wanted stem exactly.
    fn py_count_reference(arch: &Archive, stems: &[String],
                          headers: &HashMap<String, String>,
                          scope: Option<&HashSet<String>>) -> usize {
        let want: HashSet<&str> = stems.iter().map(|s| s.as_str()).collect();
        let mut n = 0;
        for r in arch.sections() {
            if let Some(sc) = scope {
                if !sc.contains(&r.doc_id) { continue; }
            }
            let mut text = headers.get(&r.doc_id).cloned().unwrap_or_default();
            text.push_str(&String::from_utf8_lossy(&arch.fetch(&r).unwrap()));
            let b = text.as_bytes();
            let mut have: HashSet<String> = HashSet::new();
            let mut i = 0;
            while i < b.len() {
                if b[i].is_ascii_alphabetic() {
                    let s = i;
                    while i < b.len() && b[i].is_ascii_alphabetic() { i += 1; }
                    if i - s >= 2 {
                        have.insert(token::py_stem5(
                            &std::str::from_utf8(&b[s..i]).unwrap().to_ascii_lowercase()));
                    }
                } else { i += 1; }
            }
            if want.iter().all(|w| have.contains(*w)) { n += 1; }
        }
        n
    }
    #[test]
    fn join_multi_connects_documents_through_a_bridge() {
        let base = tmpdir("multi-join");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "owner.md", "# Owner brief\nVega is the owner of Halcyon.\n");
        put(&src, "project.md", "# Project page\nThe launch window for Halcyon is 14/03/27.\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("owner.md"), None).unwrap();
        arch.ingest(&src.join("project.md"), None).unwrap();
        let stems: Vec<String> = ["vega", "launch", "window"].iter()
            .map(|w| token::py_token_stem(w)).collect();
        let mj = arch.join_multi(&stems);
        assert!(mj.joined, "{}", mj.to_json());
        let docs: Vec<&str> = mj.spans.iter()
            .map(|s| s.source.doc_id.as_str()).collect();
        assert!(docs.contains(&"owner") && docs.contains(&"project"), "{docs:?}");
        assert!(mj.spans.iter().all(|s| !s.stems.is_empty()));
        assert!(mj.to_json().contains("\"join\":true"));
    }

    #[test]
    fn join_multi_refuses_spans_without_a_bridge() {
        let base = tmpdir("multi-nobridge");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "plumber.md", "# Job\nThe plumber fixed the sink.\n");
        put(&src, "flight.md", "# Travel\nThe flight leaves at noon.\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("plumber.md"), None).unwrap();
        arch.ingest(&src.join("flight.md"), None).unwrap();
        let stems: Vec<String> = ["plumber", "flight"].iter()
            .map(|w| token::py_token_stem(w)).collect();
        let mj = arch.join_multi(&stems);
        assert!(!mj.joined, "{}", mj.to_json());
        assert!(mj.disconnected.len() >= 2, "{:?}", mj.disconnected);
    }

    #[test]
    fn join_multi_reports_a_missing_stem() {
        let base = tmpdir("multi-missing");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "note.md", "# Note\nharbour light\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("note.md"), None).unwrap();
        let stems: Vec<String> = ["harbour", "quokka"].iter()
            .map(|w| token::py_token_stem(w)).collect();
        let mj = arch.join_multi(&stems);
        assert!(!mj.joined);
        assert!(mj.missing.contains(&token::py_token_stem("quokka")), "{:?}", mj.missing);
    }

    #[test]
    fn join_multi_follows_a_three_document_chain() {
        let base = tmpdir("multi-chain");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "a.md", "# People\nOkafor leads the Meridian programme.\n");
        put(&src, "b.md", "# Programme\nThe Meridian programme uses the Halcyon vault.\n");
        put(&src, "c.md", "# Vault\nThe Halcyon vault inspection is due 14/09/27.\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["a.md", "b.md", "c.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let stems: Vec<String> = ["okafor", "inspection", "vault"].iter()
            .map(|w| token::py_token_stem(w)).collect();
        let mj = arch.join_multi(&stems);
        assert!(mj.joined, "{}", mj.to_json());
        let docs: Vec<&str> = mj.spans.iter()
            .map(|s| s.source.doc_id.as_str()).collect();
        assert!(docs.contains(&"a") && docs.contains(&"c"), "{docs:?}");
    }

    #[test]
    fn join_spans_sees_headers_scope_and_section_bounds() {
        let base = tmpdir("join-spans");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // two short sections: "harbour" in the first, "leave" in the second.
        // They are close in the file, but a span is one section, so no join.
        put(&src, "a.md", "# One\nharbour lights\n# Two\nleave the dock\n");
        put(&src, "b.md", "# Three\noak shelves\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["a.md", "b.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let mut headers: HashMap<String, String> = HashMap::new();
        headers.insert("a".into(), "### a.md (text)\n".into());
        headers.insert("b".into(), "### Plumber Notes.md (text)\n".into());
        // cross-section is not a join: the window never spans two sections
        assert!(!arch.join_on_record_spans(&["harbo".into(), "leave".into()], &headers, None));
        // same-section still joins
        assert!(arch.join_on_record_spans(&["harbo".into(), "light".into()], &headers, None));
        // header-only stem: "plumber" is in b's header line, not in its body
        assert!(arch.join_on_record_spans(&["plumb".into(), "dock".into()], &headers, None) == false);
        assert!(arch.join_on_record_spans(&["plumb".into()], &headers, None));
        assert!(!arch.join_on_record(&["plumb".into()]));
        // doc scope: the b-doc stem is out of scope when only a is allowed
        let scope: HashSet<String> = ["a".to_string()].into_iter().collect();
        assert!(!arch.join_on_record_spans(&["plumb".into()], &headers, Some(&scope)));
        assert!(arch.join_on_record_spans(&["harbo".into()], &headers, Some(&scope)));
    }
    #[test]
    fn count_spans_matches_the_python_rule() {
        let base = tmpdir("count-spans");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "guide.md", "# Alpha\nplain intro text here\n# Beta\nthe plumber charge is 42 dollars\n# Gamma\nunrelated closing words\n");
        put(&src, "other.md", "# Delta\nanother document about oak shelves\n# Epsilon\nclosing section\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["guide.md", "other.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let mut headers: HashMap<String, String> = HashMap::new();
        headers.insert("guide".into(), "### Guide Notes.md (text)\n".into());
        headers.insert("other".into(), "### other.md (code)\n".into());
        let cases: Vec<Vec<String>> = vec![
            vec!["plumb".into(), "charg".into()],
            vec!["cloth".into()],
            vec!["oak".into()],
            vec!["text".into()],
            vec!["guide".into()],          // header-only stem
            vec!["md".into()],             // header-only, both docs
            vec!["zzzzz".into()],
            vec!["shelv".into(), "oak".into()],
        ];
        for stems in &cases {
            assert_eq!(arch.count_spans(stems, &headers, None),
                       py_count_reference(&arch, stems, &headers, None), "{stems:?}");
        }
        let scope: HashSet<String> = ["guide".to_string()].into_iter().collect();
        for stems in &cases {
            assert_eq!(arch.count_spans(stems, &headers, Some(&scope)),
                       py_count_reference(&arch, stems, &headers, Some(&scope)), "{stems:?}");
        }
    }
    #[test]
    fn join_on_record_sees_file_header() {
        let base = tmpdir("join-header");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "orbital.md", "# Notes\nharbour master leaves\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("orbital.md"), None).unwrap();
        // 'orbital' appears only in the synthetic '### orbital (text)' line
        assert!(arch.join_on_record(&["harbo".into(), "orbit".into()]));
    }
    #[test]
    fn exact_number_disambiguates() {
        let base = tmpdir("exact");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "a.md", "# Invoices\ninvoice 0042 total 100 dollars for paper\n");
        put(&src, "b.md", "# Invoices\ninvoice 0043 total 100 dollars for paper\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["a.md", "b.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let hits = arch.search("invoice 0042", 5);
        assert_eq!(hits[0].source.doc_id, "a");
    }
    #[test]
    fn paraphrase_shared_terms_rank_first() {
        let base = tmpdir("para");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "supplier.md", "# Supplier terms\nwhen a supplier delivers late, the contract penalty applies per day of delay in delivery\n");
        put(&src, "cooking.md", "# Cooking\nsimmer the sauce for twenty minutes and season with thyme\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["supplier.md", "cooking.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let hits = arch.search("supplier late delivery penalty", 5);
        assert_eq!(hits[0].source.doc_id, "supplier");
    }
    #[test]
    fn versioning_keeps_old_bytes_fetchable() {
        let base = tmpdir("version");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let f = put(&src, "note.md", "# Note\noriginal walnut shelf plan\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        let m1 = arch.ingest(&f, None).unwrap();
        assert_eq!(m1.version, 1);
        std::fs::write(&f, "# Note\nrevised oak shelf plan\n").unwrap();
        let m2 = arch.ingest(&f, None).unwrap();
        assert_eq!(m2.version, 2);
        let hits = arch.search("oak shelf", 5);
        assert_eq!(hits[0].source.version, 2);
        let old = SourceRef { doc_id: "note".into(), version: 1, start: 0, end: m1.len, section: String::new() };
        let bytes = arch.fetch(&old).unwrap();
        assert!(String::from_utf8_lossy(&bytes).contains("walnut"));
        assert!(arch.fetch(&SourceRef { version: 99, ..old }).is_err());
    }
    #[test]
    fn fetch_many_matches_fetch_in_input_order() {
        let base = tmpdir("fetchmany");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "guide.md", "# Alpha\nplain intro text here\n# Beta\nthe plumber charge is 42 dollars\n# Gamma\nunrelated closing words\n");
        put(&src, "other.md", "# Delta\nanother document about oak shelves\n# Epsilon\nclosing section\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["guide.md", "other.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        // interleave the two documents (so one handle per doc is reused across
        // the other doc's ranges) and repeat a range: order and content must
        // still match fetch one-for-one
        let sections = arch.sections();
        let guide: Vec<SourceRef> = sections.iter().filter(|r| r.doc_id == "guide").cloned().collect();
        let other: Vec<SourceRef> = sections.iter().filter(|r| r.doc_id == "other").cloned().collect();
        assert!(guide.len() > 1 && !other.is_empty());
        let mut refs: Vec<SourceRef> = Vec::new();
        for i in 0..guide.len().max(other.len()) {
            if let Some(r) = guide.get(i) { refs.push(r.clone()); }
            if let Some(r) = other.get(i) { refs.push(r.clone()); }
        }
        refs.push(guide[0].clone());
        // an empty range is valid and reads no bytes
        refs.push(SourceRef { start: guide[0].start, end: guide[0].start, ..guide[0].clone() });
        let many = arch.fetch_many(&refs).unwrap();
        assert_eq!(many.len(), refs.len());
        for (r, got) in refs.iter().zip(&many) {
            assert_eq!(got, &arch.fetch(r).unwrap(), "{r:?}");
        }
        assert!(many.last().unwrap().is_empty());
        assert!(arch.fetch_many(&[]).unwrap().is_empty());
        // identical validation/errors as the single fetch
        let bad = SourceRef { doc_id: "guide".into(), version: 1, start: 0, end: u64::MAX, section: String::new() };
        assert_eq!(arch.fetch_many(std::slice::from_ref(&bad)).unwrap_err().to_string(),
                   arch.fetch(&bad).unwrap_err().to_string());
        let missing = SourceRef { version: 99, ..refs[0].clone() };
        assert_eq!(arch.fetch_many(std::slice::from_ref(&missing)).unwrap_err().to_string(),
                   arch.fetch(&missing).unwrap_err().to_string());
    }
    #[test]
    fn ingest_many_versions_and_latest_index_stay_in_step() {
        let base = tmpdir("ingestmany");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let a = put(&src, "a.md", "# A\nfirst version of alpha\n");
        let b = put(&src, "b.md", "# B\nanother document entirely\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        let opts = IngestOptions::default();
        let first = arch.ingest_many(&[
            IngestItem::new(a.clone(), None, opts.clone()),
            IngestItem::new(b.clone(), None, opts.clone()),
        ]).unwrap();
        assert_eq!(first.iter().map(|m| m.version).collect::<Vec<_>>(), vec![1, 1]);
        assert_eq!(meta_tuples(&arch.latest_docs()), meta_tuples(&brute_latest(&arch)));

        // one changed file sends the batch down the serial path: the changed
        // doc bumps, the untouched one still dedups to its existing version
        std::fs::write(&a, "# A\nsecond version of alpha changed\n").unwrap();
        let second = arch.ingest_many(&[
            IngestItem::new(a.clone(), None, opts.clone()),
            IngestItem::new(b.clone(), None, opts),
        ]).unwrap();
        assert_eq!(second[0].version, 2);
        assert_eq!(second[1].version, 1);
        assert_eq!(arch.next_version("a"), 3);
        assert_eq!(arch.latest_of("b").map(|m| m.version), Some(1));
        assert_eq!(meta_tuples(&arch.latest_docs()), meta_tuples(&brute_latest(&arch)));

        // the rebuilt index on reopen agrees with the manifest fold
        let arch2 = Archive::open(&arch.root).unwrap();
        assert_eq!(meta_tuples(&arch2.latest_docs()), meta_tuples(&brute_latest(&arch2)));
        assert_eq!(arch2.next_version("a"), 3);
    }
    #[test]
    fn abstains_when_nothing_matches() {
        let base = tmpdir("abstain");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "plain.md", "# Plain\nordinary gardening notes about tomato seedlings\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("plain.md"), None).unwrap();
        assert!(arch.search("zxqwv blorp", 5).is_empty());
        assert!(arch.search("", 5).is_empty());
        assert!(arch.search("gardening", 0).is_empty());
    }
    #[test]
    fn japanese_query_finds_japanese_doc() {
        let base = tmpdir("jp");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "jp.md", "# 手順\n請求書の合計金額は四十二ドルです\n");
        put(&src, "en.md", "# Steps\nthe invoice total is forty two dollars\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["jp.md", "en.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let hits = arch.search("請求書の合計", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source.doc_id, "jp");
    }
    #[test]
    fn segment_tokens_do_not_leak_across_sections_in_one_tile() {
        let base = tmpdir("segment");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "d.md", "# Alpha\ncommon shared words here\n# Beta\nquixotic zebra lantern\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("d.md"), None).unwrap();
        let hits = arch.search("quixotic zebra lantern", 5);
        assert_eq!(hits[0].source.section, "Beta", "{hits:?}");
        let beta_score = hits[0].score;
        let alpha_score = hits.iter().find(|h| h.source.section == "Alpha").map(|h| h.score);
        assert!(alpha_score.map_or(true, |s| s < beta_score), "{hits:?}");
    }
    #[test]
    fn replaced_version_drops_stale_tokens() {
        let base = tmpdir("stale");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let f = put(&src, "n.md", "# N\nwalnut shelf plan\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&f, None).unwrap();
        assert!(!arch.search("walnut", 5).is_empty());
        std::fs::write(&f, "# N\noak shelf plan\n").unwrap();
        arch.ingest(&f, None).unwrap();
        assert!(arch.search("walnut", 5).is_empty(), "v1 token leaked");
        assert!(!arch.search("oak", 5).is_empty());
    }
    #[test]
    fn fetch_bounds_are_checked() {
        let base = tmpdir("bounds");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "b.md", "# B\nshort body\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        let m = arch.ingest(&src.join("b.md"), None).unwrap();
        let r = SourceRef { doc_id: "b".into(), version: 1, start: 0, end: m.len, section: String::new() };
        assert!(arch.fetch(&r).is_ok());
        assert!(arch.fetch(&SourceRef { start: 5, end: 2, ..r.clone() }).is_err());
        assert!(arch.fetch(&SourceRef { end: m.len + 1, ..r.clone() }).is_err());
        assert!(arch.fetch(&SourceRef { doc_id: "nope".into(), ..r }).is_err());
    }
    #[test]
    fn empty_and_headingless_docs() {
        let base = tmpdir("empty");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "empty.md", "");
        put(&src, "plain.md", "just some plain words without headings at all\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        let me = arch.ingest(&src.join("empty.md"), None).unwrap();
        assert_eq!(me.len, 0);
        arch.ingest(&src.join("plain.md"), None).unwrap();
        let hits = arch.search("plain words headings", 5);
        assert_eq!(hits[0].source.doc_id, "plain");
        assert_eq!(hits[0].source.section, "");
        assert_eq!(hits[0].source.start, 0);
        let r = SourceRef { doc_id: "empty".into(), version: 1, start: 0, end: 0, section: String::new() };
        assert_eq!(arch.fetch(&r).unwrap().len(), 0);
    }
    #[test]
    fn binary_bytes_survive_and_ascii_still_indexes() {
        let base = tmpdir("binary");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let mut bytes = vec![0xff, 0xfe, 0x00, 0x01];
        bytes.extend_from_slice(b"# Bin\nneedleword in binary company\n");
        bytes.extend_from_slice(&[0x80, 0x81, 0xff]);
        let p = src.join("bin.md");
        std::fs::write(&p, &bytes).unwrap();
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&p, None).unwrap();
        let hits = arch.search("needleword binary", 5);
        assert_eq!(hits[0].source.doc_id, "bin");
        let fetched = arch.fetch(&hits[0].source).unwrap();
        assert_eq!(&fetched[..], &bytes[hits[0].source.start as usize..hits[0].source.end as usize][..]);
    }
    #[test]
    fn corrupt_manifest_and_missing_file_fail_loudly() {
        let base = tmpdir("corrupt");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "ok.md", "# Ok\nsome words here\n");
        let root = base.join("archive");
        {
            let mut arch = Archive::create(&root).unwrap();
            arch.ingest(&src.join("ok.md"), None).unwrap();
        }
        std::fs::remove_file(root.join("documents/ok.v1.bin")).unwrap();
        let e = Archive::open(&root).err().expect("open must fail");
        assert!(e.to_string().contains("ok.v1.bin"), "{e}");
        std::fs::write(root.join("documents/ok.v1.bin"), b"# Ok\nsome words here\n").unwrap();
        std::fs::write(root.join("manifest.tsv"), "garbage line\n").unwrap();
        assert!(Archive::open(&root).is_err());
    }
    #[test]
    fn duplicate_docs_both_retrievable() {
        let base = tmpdir("dup");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "one.md", "# Same\nidentical lantern harbour text\n");
        put(&src, "two.md", "# Same\nidentical lantern harbour text\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["one.md", "two.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let hits = arch.search("identical lantern harbour", 5);
        let ids: Vec<&str> = hits.iter().map(|h| h.source.doc_id.as_str()).collect();
        assert!(ids.contains(&"one") && ids.contains(&"two"), "{hits:?}");
    }
    #[test]
    fn decomposed_unicode_unifies() {
        let nfd = "cafe\u{301}";
        assert_eq!(tokenize(nfd), tokenize("café"));
        assert!(tokenize("café").contains(&"café".to_string()));
    }
    #[test]
    fn reopen_rebuilds_indexes_from_disk() {
        let base = tmpdir("reopen");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "keep.md", "# Keep\npersistent harbour ferry timetable\n");
        let root = base.join("archive");
        {
            let mut arch = Archive::create(&root).unwrap();
            arch.ingest(&src.join("keep.md"), None).unwrap();
        }
        let arch = Archive::open(&root).unwrap();
        let hits = arch.search("harbour ferry timetable", 5);
        assert_eq!(hits[0].source.doc_id, "keep");
        let (docs, sections, tiles, key_bytes) = arch.stats();
        assert_eq!(docs, 1);
        assert!(sections >= 1 && tiles >= 1);
        assert_eq!(key_bytes, tiles * DIM);
    }
    #[test]
    fn persisted_sidecar_reopen_and_rebuild_equality() {
        let base = tmpdir("sidecar");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "keep.md", "# Keep\npersistent harbour ferry timetable departs dawn\n");
        let root = base.join("archive");
        let first_top;
        {
            let mut arch = Archive::create(&root).unwrap();
            arch.ingest(&src.join("keep.md"), None).unwrap();
            first_top = arch.search("harbour ferry timetable", 5)[0].source.clone();
            assert!(root.join("index").read_dir().unwrap().count() > 0);
        }
        // sidecar fast path
        let arch2 = Archive::open(&root).unwrap();
        assert_eq!(arch2.search("harbour ferry timetable", 5)[0].source, first_top);
        drop(arch2);
        // delete sidecars: rebuild must reproduce identical hits
        std::fs::remove_dir_all(root.join("index")).unwrap();
        let arch3 = Archive::open(&root).unwrap();
        assert_eq!(arch3.search("harbour ferry timetable", 5)[0].source, first_top);
    }
    #[test]
    fn delete_removes_search_and_fetch() {
        let base = tmpdir("delete");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "gone.md", "# G\nuniquewalnutgone content here\n");
        put(&src, "stay.md", "# S\nother ordinary content here\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("gone.md"), None).unwrap();
        arch.ingest(&src.join("stay.md"), None).unwrap();
        assert!(!arch.search("uniquewalnutgone", 5).is_empty());
        assert_eq!(arch.delete("gone").unwrap(), 1);
        assert!(arch.search("uniquewalnutgone", 5).is_empty());
        let r = SourceRef { doc_id: "gone".into(), version: 1, start: 0, end: 10, section: String::new() };
        assert!(arch.fetch(&r).is_err());
        assert!(arch.delete("gone").is_err());
        // persists across reopen
        let arch2 = Archive::open(arch.root.as_path()).unwrap();
        assert!(arch2.search("uniquewalnutgone", 5).is_empty());
    }
    #[test]
    fn scope_collection_owner_tag_filters() {
        let base = tmpdir("scope");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "a.md", "# A\nshared lantern words everywhere\n");
        put(&src, "b.md", "# B\nshared lantern words everywhere\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest_with(&src.join("a.md"), None, &IngestOptions { collection: "finance".into(), owner: "alice".into(), tags: vec!["q1".into()] }).unwrap();
        arch.ingest_with(&src.join("b.md"), None, &IngestOptions { collection: "ops".into(), owner: "bob".into(), tags: vec!["q2".into()] }).unwrap();
        let q = Query::parse("collection:finance lantern");
        let hits = arch.search_query(&q, 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].source.doc_id, "a");
        let q2 = Query::parse("owner:bob lantern");
        assert_eq!(arch.search_query(&q2, 5)[0].source.doc_id, "b");
        let q3 = Query::parse("tag:q1 lantern");
        assert_eq!(arch.search_query(&q3, 5)[0].source.doc_id, "a");
        let q4 = Query::parse("collection:nope lantern");
        assert!(arch.search_query(&q4, 5).is_empty());
    }
    #[test]
    fn filename_field_channel_finds_doc() {
        let base = tmpdir("field");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "harbour.md", "# Tides\nferries leave at dawn from north pier\n");
        put(&src, "plain.md", "# Notes\nordinary gardening remarks about seedlings\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["harbour.md", "plain.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let hits = arch.search("harbour", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source.doc_id, "harbour", "{hits:?}");
        assert!(hits[0].channels.contains(&"field".to_string()), "{hits:?}");
    }
    #[test]
    fn stemming_search_finds_inflection() {
        let base = tmpdir("stemsearch");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "fix.md", "# Jobs\npaint the fence and fix the gate hinge\n");
        put(&src, "cook.md", "# Food\nsimmer sauce gently with herbs and thyme\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["fix.md", "cook.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let hits = arch.search("painting fence", 5);
        assert_eq!(hits[0].source.doc_id, "fix", "{hits:?}");
    }
    #[test]
    fn multilingual_query_crosses_accent_cognate_number_and_date() {
        let base = tmpdir("multilingual");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "en.md", "# Notes\nThe information about the activity was important. Paid USD 1,234.56 on 15 January 2026 for the solar heater.\n");
        put(&src, "es.md", "# Notas\nLa información sobre la actividad fue importante. Pagado 1.234,56 € el 15 de enero de 2026 por el calentador solar.\n");
        put(&src, "other.md", "# Other\na quiet unrelated note about gardening and rain\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["en.md", "es.md", "other.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        // accent folding: the unaccented spelling meets both
        let hits = arch.search("informacion", 5);
        assert!(hits.iter().any(|h| h.source.doc_id == "es"), "{hits:?}");
        // cognate key: English "information" meets Spanish "información"
        let hits = arch.search("information", 5);
        assert!(hits.iter().any(|h| h.source.doc_id == "es"), "{hits:?}");
        // locale numbers + currency: "1,234.56 EUR" meets "1.234,56 €"
        let hits = arch.search("1,234.56 EUR", 5);
        assert!(hits.iter().any(|h| h.source.doc_id == "es"), "{hits:?}");
        assert!(hits.iter().any(|h| h.source.doc_id == "en"), "{hits:?}");
        // month-name date meets the ISO date, in both directions
        let hits = arch.search("2026-01-15", 5);
        assert!(hits.iter().any(|h| h.source.doc_id == "es"), "{hits:?}");
        let hits = arch.search("15 de enero de 2026", 5);
        assert!(hits.iter().any(|h| h.source.doc_id == "en"), "{hits:?}");
        // an unrelated query still finds its own doc, not the multilingual pair
        let hits = arch.search("gardening rain", 5);
        assert_eq!(hits[0].source.doc_id, "other", "{hits:?}");
    }
    #[test]
    fn date_channel_disambiguates() {
        let base = tmpdir("dates");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "old.md", "# Invoice\ninvoice total 100 dollars issued 2025-03-04 for paper\n");
        put(&src, "new.md", "# Invoice\ninvoice total 100 dollars issued 2026-03-04 for paper\n");
        // Background documents keep document frequencies meaningful: with two
        // sections every query term is near-universal and BM25's pruning rule
        // decides by accident instead of the date evidence deciding.
        for i in 0..8 {
            put(&src, &format!("bg{i}.md"),
                &format!("# Note {i}\nboring unrelated filler text number {i} about gardening\n"));
        }
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["old.md", "new.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        for i in 0..8 { arch.ingest(&src.join(format!("bg{i}.md")), None).unwrap(); }
        let hits = arch.search("invoice 2026-03-04", 5);
        assert_eq!(hits[0].source.doc_id, "new", "{hits:?}");
        assert!(hits[0].channels.contains(&"date".to_string()), "{hits:?}");
        let q = Query::parse("after:2026-01-01 invoice total");
        let hits2 = arch.search_query(&q, 5);
        assert!(hits2.iter().all(|h| h.source.doc_id == "new"), "{hits2:?}");
    }

    #[test]
    fn relative_time_resolves_against_the_question_date() {
        let q = Query::parse("asof:2026-03-15 what did I buy last week");
        assert_eq!(q.scope.anchor, 20260315);
        assert_eq!(q.text, "what did I buy last week");
        let days = crate::retrieval::relative_dates("what did I buy last week",
                                                   20260315);
        assert!(days.contains(&"20260308".to_string()), "{days:?}");
        assert!(days.contains(&"20260315".to_string()), "{days:?}");
        // "3 days ago" names one day, not a window around it.
        assert_eq!(crate::retrieval::relative_dates("3 days ago", 20260315),
                   vec!["20260312".to_string()]);
        // No anchor, no resolution: the wall clock is never a substitute.
        assert!(crate::retrieval::relative_dates("last week", 0).is_empty());
    }

    #[test]
    fn anchored_relative_date_reaches_the_date_channel() {
        let base = tmpdir("relative_dates");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // The document ids sort against the wanted hit, so only the date
        // channel can put the right one first.
        put(&src, "a-now.md", "# Invoice\ninvoice issued 2026-03-15 for paper\n");
        put(&src, "z-last.md", "# Invoice\ninvoice issued 2026-03-12 for paper\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["a-now.md", "z-last.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let plain = Query::parse("invoice 3 days ago");
        assert_eq!(arch.search_query(&plain, 2)[0].source.doc_id, "a-now");
        let anchored = Query::parse("asof:2026-03-15 invoice 3 days ago");
        let hits = arch.search_query(&anchored, 2);
        assert_eq!(hits[0].source.doc_id, "z-last", "{hits:?}");
        assert!(hits[0].channels.contains(&"date".to_string()), "{hits:?}");
    }

    #[test]
    fn router_finds_needle_shard() {
        let base = tmpdir("router");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let mut arch = Archive::create_with_shards(&base.join("archive"), 4).unwrap();
        for i in 0..12 {
            let needle = if i == 7 { "\n# Needle\nthe timetable departs at dawn from pier nine\n" } else { "" };
            let p = put(&src, &format!("doc{i:02}.md"),
                &format!("# Doc {i}\nordinary shared words alpha beta gamma delta epsilon zeta{needle}\n"));
            arch.ingest(&p, None).unwrap();
        }
        let routed = arch.search_routed("timetable dawn pier", 3, 2);
        assert!(!routed.is_empty(), "router missed needle");
        assert_eq!(routed[0].source.doc_id, "doc07", "{routed:?}");
    }
    #[test]
    fn query_parse_prefixes() {
        let q = Query::parse("collection:finance tag:q1 owner:alice after:2026-01-01 supplier penalty");
        assert_eq!(q.text, "supplier penalty");
        assert_eq!(q.scope.collections, vec!["finance".to_string()]);
        assert_eq!(q.scope.tags_any, vec!["q1".to_string()]);
        assert_eq!(q.scope.after.as_deref(), Some("2026-01-01"));
    }
    #[test]
    fn ingest_same_content_dedups_version() {
        let base = tmpdir("dedup");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let f = put(&src, "d.md", "# D
same content every time here\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        let m1 = arch.ingest(&f, None).unwrap();
        let m2 = arch.ingest(&f, None).unwrap();
        assert_eq!(m1.version, 1);
        assert_eq!(m2.version, 1, "identical re-ingest must not bump version");
        std::fs::write(&f, "# D\nchanged content now here ok\n").unwrap();
        let m3 = arch.ingest(&f, None).unwrap();
        assert_eq!(m3.version, 2);
    }
    #[test]
    fn sheet_ingest_find_and_ops_via_archive() {
        let base = tmpdir("sheetarch");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "sales.csv", "Region,Revenue\nNorth,100\nSouth,50\nNorth,25\n");
        put(&src, "notes.md", "# Notes\nquarterly sales discussion meeting\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest_sheet(&src.join("sales.csv"), None, &IngestOptions::default()).unwrap();
        arch.ingest(&src.join("notes.md"), None).unwrap();
        let tabs = arch.find_tables("Revenue Region North", 5);
        assert!(!tabs.is_empty(), "find_tables empty");
        assert_eq!(tabs[0].doc_id, "sales");
        let wb = arch.load_sheet("sales").unwrap();
        let table = sheet::infer_table(&wb.sheets[0], "sales");
        let data = sheet::TableData::from_sheet(&wb.sheets[0], &table);
        let (total, meta) = sheet::sum_col(&data, "Revenue");
        assert_eq!(total, 175.0);
        assert!(meta.complete_population);
        assert!(arch.verify_ref(&SourceRef { doc_id: "sales".into(), version: 1, start: 0, end: 10, section: String::new() }).is_ok());
        // reopen: sheets reload from sidecar files
        let arch2 = Archive::open(arch.root.as_path()).unwrap();
        assert!(arch2.load_sheet("sales").is_some());
        assert!(!arch2.find_tables("Revenue", 5).is_empty());
    }
    #[test]
    fn learned_selector_channel_after_training() {
        let base = tmpdir("learned");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "cars.md", "# Vehicles\nthe car cost value is high this year\n");
        put(&src, "bikes.md", "# Cycles\nthe bicycle wheel spokes are thin\n");
        put(&src, "fees.md", "# Billing\nthe charge total sum is due now\n");
        put(&src, "recipes.md", "# Food\nthe recipe flour sugar needs mixing\n");
        let root = base.join("archive");
        let mut arch = Archive::create(&root).unwrap();
        for n in ["cars.md", "bikes.md", "fees.md", "recipes.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        assert!(arch.search("automobile fee", 5).iter().all(|h| !h.channels.contains(&"learned".to_string())));
        let pairs = base.join("pairs.tsv");
        std::fs::write(&pairs,
            "automobile price\tcars\tVehicles\tbikes\tCycles\t2\n\
             automobile rental\tcars\tVehicles\tbikes\tCycles\t2\n\
             fee amount\tfees\tBilling\trecipes\tFood\t2\n\
             fee payment\tfees\tBilling\trecipes\tFood\t2\n\
             car automobile\tcars\tVehicles\tbikes\tCycles\t2\n\
             charge fee\tfees\tBilling\trecipes\tFood\t2\n\
             zxqwv blorp\tbikes\tCycles\t*\t*\t-1\n").unwrap();
        let rep = arch.train_learned(&pairs, 80, 0.08).unwrap();
        assert!(rep.train_acc_after >= 0.99, "{:?}", rep.train_acc_after);
        let hits = arch.search("automobile", 5);
        assert!(hits.iter().any(|h| h.channels.contains(&"learned".to_string())), "{hits:?}");
        assert!(hits.iter().take(2).any(|h| h.source.doc_id == "cars"), "{hits:?}");
        // persists
        let arch2 = Archive::open(&root).unwrap();
        let hits2 = arch2.search("automobile", 5);
        assert!(hits2.iter().any(|h| h.channels.contains(&"learned".to_string())));
        assert!(hits2.iter().any(|h| h.source.doc_id == "cars"));
    }
    #[test]
    fn verify_ref_catches_tampering() {
        let base = tmpdir("verify");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "d.md", "# A\nalpha beta gamma words\n");
        let root = base.join("archive");
        let mut arch = Archive::create(&root).unwrap();
        arch.ingest(&src.join("d.md"), None).unwrap();
        let hit = arch.search("alpha beta", 1)[0].clone();
        assert!(arch.verify_ref(&hit.source).is_ok());
        std::fs::write(root.join("documents/d.v1.bin"), b"# A\ntampered text here!!!\n").unwrap();
        assert!(arch.verify_ref(&hit.source).is_err());
    }

    #[test]
    fn json_str_fast_path_matches_escaping() {
        assert_eq!(json_str(""), "\"\"");
        assert_eq!(json_str("plain text"), "\"plain text\"");
        assert_eq!(json_str("a\"b\\c\n\t"), "\"a\\\"b\\\\c\\n\\t\"");
        assert_eq!(json_str("uni ✓"), "\"uni ✓\"");
    }

    #[test]
    fn latest_index_matches_bruteforce_across_versions() {
        let base = tmpdir("latestidx");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let f = put(&src, "d.md", "# D\nfirst content version here\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&f, None).unwrap();
        std::fs::write(&f, "# D\nsecond content version here changed\n").unwrap();
        arch.ingest(&f, None).unwrap();
        arch.ingest(&put(&src, "other.md", "# O\nanother document entirely\n"), None).unwrap();
        assert_eq!(meta_tuples(&arch.latest_docs()), meta_tuples(&brute_latest(&arch)));
        assert_eq!(arch.next_version("d"), 3);
        assert_eq!(arch.latest_of("d").map(|m| m.version), Some(2));

        // reopen rebuilds the index from the manifest alone
        let mut arch2 = Archive::open(&arch.root).unwrap();
        assert_eq!(meta_tuples(&arch2.latest_docs()), meta_tuples(&brute_latest(&arch2)));
        assert_eq!(arch2.next_version("d"), 3);

        // delete drops the id from the index (all its versions go)
        arch2.delete("d").unwrap();
        assert!(arch2.latest_of("d").is_none());
        assert_eq!(arch2.next_version("d"), 1);
        assert_eq!(meta_tuples(&arch2.latest_docs()), meta_tuples(&brute_latest(&arch2)));
    }

    #[test]
    fn ingest_blobs_bulk_preserves_order_dedup_and_versions() {
        let base = tmpdir("blobbingest");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        let expected: Vec<Vec<u8>> = blob_items().into_iter().map(|it| it.data).collect();
        let metas = arch.ingest_blobs(blob_items()).unwrap();
        assert_eq!(metas.len(), expected.len());
        for (i, m) in metas.iter().enumerate() {
            assert_eq!(m.id, format!("doc{i:02}"));
            assert_eq!(m.version, 1);
            let got = arch.fetch(&SourceRef { doc_id: m.id.clone(), version: m.version,
                start: 0, end: m.len, section: String::new() }).unwrap();
            assert_eq!(got, expected[i]);
        }
        assert_eq!(arch.versions.len(), expected.len());
        assert_eq!(arch.latest.len(), expected.len());
        assert_eq!(meta_tuples(&arch.latest_docs()), meta_tuples(&brute_latest(&arch)));

        // identical batch: fingerprint dedup returns the same versions
        let again = arch.ingest_blobs(blob_items()).unwrap();
        assert!(again.iter().all(|m| m.version == 1));
        assert_eq!(arch.versions.len(), expected.len());

        // changed content for one id: serial fallback bumps only that doc
        let changed = vec![IngestBlob {
            doc_id: "doc07".into(),
            data: b"# Doc 7\ncompletely different replacement body\n".to_vec(),
            opts: IngestOptions::default(),
        }];
        let bumped = arch.ingest_blobs(changed).unwrap();
        assert_eq!(bumped[0].version, 2);
        assert_eq!(arch.next_version("doc07"), 3);
        assert_eq!(arch.latest_of("doc07").map(|m| m.version), Some(2));
        assert_eq!(meta_tuples(&arch.latest_docs()), meta_tuples(&brute_latest(&arch)));

        // retrieval serves the bulk-indexed content
        let hits = arch.search("needle39", 5);
        assert!(hits.iter().any(|h| h.source.doc_id == "doc39"), "{hits:?}");
        // and the index survives a reopen
        let arch2 = Archive::open(&arch.root).unwrap();
        assert_eq!(meta_tuples(&arch2.latest_docs()), meta_tuples(&brute_latest(&arch2)));
    }
    // ------------------------------------------------ segment log / journal

    fn hit_keys(hits: &[Hit]) -> Vec<(String, u64, u64, String)> {
        hits.iter().map(|h| (h.source.doc_id.clone(), h.source.start,
                            h.source.end, h.source.section.clone())).collect()
    }

    fn run_files(root: &Path, si: usize) -> Vec<String> {
        let dir = segment::segment_dir(root, si);
        let mut out: Vec<String> = std::fs::read_dir(dir).map(|rd| rd.flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned()).collect())
            .unwrap_or_default();
        out.sort();
        out
    }

    #[test]
    fn segment_replay_reproduces_the_live_index() {
        let base = tmpdir("segreplay");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let root = base.join("archive");
        let mut a = Archive::create(&root).unwrap();
        for i in 0..20 {
            let text = format!("# Doc {i}\nalpha beta word{i} shared phrase here\n\n## Section {i}\nmore shared text {i}\n");
            let p = put(&src, &format!("d{i:02}.md"), &text);
            a.ingest(&p, None).unwrap();
        }
        let before_hits = hit_keys(&a.search("shared phrase", 10));
        let before_stats = a.stats();
        let before_sections: Vec<_> = a.section_meta();
        // appended runs, not one rewritten shard snapshot per ingest
        assert!(!run_files(&root, 0).is_empty());
        assert!(run_files(&root, 0).iter().all(|f| f.ends_with(".run")), "{:?}", run_files(&root, 0));
        let b = Archive::open(&root).unwrap();
        assert_eq!(hit_keys(&b.search("shared phrase", 10)), before_hits);
        assert_eq!(b.stats(), before_stats);
        assert_eq!(b.section_meta(), before_sections);
        assert_eq!(meta_tuples(&b.latest_docs()), meta_tuples(&brute_latest(&b)));
        // and the replayed archive is byte-stable across another reopen
        let c = Archive::open(&root).unwrap();
        assert_eq!(hit_keys(&c.search("shared phrase", 10)), before_hits);
    }

    #[test]
    fn replacement_and_delete_survive_reopen() {
        let base = tmpdir("segreplace");
        let root = base.join("archive");
        let mut a = Archive::create(&root).unwrap();
        let p1 = put(&base, "d.md", "# D\noldtoken value one\n");
        a.ingest(&p1, Some("d")).unwrap();
        let p2 = put(&base, "d2.md", "# D\nnewtoken value two\n");
        a.ingest(&p2, Some("d")).unwrap();
        // the replaced version is still stored, but retrieval serves v2 only:
        // no hit may return the old section bytes (a trigram match on the live
        // section is legitimate, the old text is not)
        let stale = |arch: &Archive| -> bool {
            arch.search("oldtoken", 10).iter().any(|h| {
                arch.fetch(&h.source)
                    .map(|b| String::from_utf8_lossy(&b).contains("oldtoken"))
                    .unwrap_or(false)
            })
        };
        assert_eq!(a.latest_of("d").map(|m| m.version), Some(2));
        assert!(!stale(&a));
        assert!(a.search("newtoken", 10).iter().any(|h| h.source.doc_id == "d"));
        let b = Archive::open(&root).unwrap();
        assert!(!stale(&b));
        assert!(b.search("newtoken", 10).iter().any(|h| h.source.doc_id == "d"));
        assert_eq!(b.section_meta().len(), b.sections().len());
        // delete removes every version from retrieval and fetch
        let mut c = b;
        assert_eq!(c.delete("d").unwrap(), 2);
        assert!(c.search("newtoken", 10).iter().all(|h| h.source.doc_id != "d"));
        assert!(c.section_meta().is_empty());
        let d = Archive::open(&root).unwrap();
        assert!(d.search("newtoken", 10).iter().all(|h| h.source.doc_id != "d"));
        assert!(d.sections().is_empty());
        assert!(d.fetch(&SourceRef { doc_id: "d".into(), version: 2, start: 0, end: 1,
            section: String::new() }).is_err());
    }

    #[test]
    fn compaction_reclaims_tombstones_and_keeps_results() {
        let base = tmpdir("segcompact");
        let root = base.join("archive");
        let mut a = Archive::create(&root).unwrap();
        for i in 0..12 {
            let p = put(&base, &format!("d{i}.md"), &format!("# D{i}\nkeep{i} shared word\n"));
            a.ingest(&p, Some(&format!("d{i}"))).unwrap();
            let p2 = put(&base, &format!("d{i}b.md"), &format!("# D{i}\nreplaced{i} shared word\n"));
            a.ingest(&p2, Some(&format!("d{i}"))).unwrap();
        }
        let before = hit_keys(&a.search("shared word", 8));
        a.compact().unwrap();
        assert!(a.shards.iter().all(|sh| sh.dead_count() == 0));
        assert!(!run_files(&root, 0).iter().any(|f| f.ends_with(".run")),
                "{:?}", run_files(&root, 0));
        assert!(run_files(&root, 0).iter().any(|f| f.starts_with("base-")));
        let b = Archive::open(&root).unwrap();
        assert_eq!(hit_keys(&b.search("shared word", 8)), before);
        assert!(b.search("keep3", 10).iter().all(|h| h.source.doc_id != "d3"));
        assert!(b.search("replaced3", 10).iter().any(|h| h.source.doc_id == "d3"));
    }

    #[test]
    fn older_shard_layout_still_reads() {
        // Genuine v8/v9 snapshots (same layout, no turn/speaker fields) are
        // what archives written before this change hold. Write one of each
        // and open it.
        for ver in [8u32, 9] {
            let base = tmpdir(&format!("legacyv{ver}"));
            let root = base.join("archive");
            let mut a = Archive::create(&root).unwrap();
            for i in 0..3 {
                let p = put(&base, &format!("d{i}.md"), &format!("# D{i}\nalpha unique{i} shared\n"));
                a.ingest(&p, Some(&format!("d{i}"))).unwrap();
            }
            let expected = hit_keys(&a.search("alpha shared", 5));
            // A legacy archive has its doc rows in manifest.tsv: checkpoint
            // first, because the journal is what carries them in the new layout.
            a.write_manifest().unwrap();
            let mfp = a.manifest_fp();
            for si in 0..a.shard_count() {
                let sh = &a.shards[si];
                let buf = serialize_shard_ver(sh, mfp, docset_fp(&sh.docs), ver);
                std::fs::write(a.shard_path(si), buf).unwrap();
                let _ = std::fs::remove_dir_all(segment::segment_dir(&root, si));
            }
            let _ = std::fs::remove_file(root.join(segment::JOURNAL_FILE));
            // vocab.log stays: term ids are only meaningful with the vocabulary
            let b = Archive::open(&root).unwrap();
            assert_eq!(hit_keys(&b.search("alpha shared", 5)), expected, "v{ver}");
            assert_eq!(b.stats().0, 3);
            // v10 metadata is absent from an older file, not garbage
            assert!(b.section_meta().iter().all(|m| m.turn == 0 && m.speaker.is_empty()));
        }
    }

    #[test]
    fn torn_journal_tail_is_recovered_on_open() {
        let base = tmpdir("segtorn");
        let root = base.join("archive");
        let mut a = Archive::create(&root).unwrap();
        a.ingest(&put(&base, "a.md", "# A\nalpha text\n"), None).unwrap();
        drop(a);
        let jpath = root.join(segment::JOURNAL_FILE);
        let good = std::fs::metadata(&jpath).unwrap().len();
        {
            use std::io::Write as _;
            let mut f = std::fs::OpenOptions::new().append(true).open(&jpath).unwrap();
            f.write_all(b"DOC\ttorn\t1\t10\t000").unwrap();
        }
        let b = Archive::open(&root).unwrap();
        assert_eq!(b.docs().len(), 1);
        assert_eq!(std::fs::metadata(&jpath).unwrap().len(), good);
        assert!(b.search("alpha", 5).iter().any(|h| h.source.doc_id == "a"));
    }

    #[test]
    fn scoped_search_matches_the_manual_filter() {
        let dir = tmpdir("scopemask");
        let mut a = Archive::create_with_shards(&dir.join("archive"), 8).unwrap();
        for i in 0..12 {
            let opts = IngestOptions { collection: format!("c{}", i % 3),
                owner: format!("o{}", i % 2), tags: vec!["t".into()] };
            let p = put(&dir, &format!("d{i:02}.md"),
                &format!("# D{i}\ncommon topic token{i} dated 2023/0{}/15\n", i % 9 + 1));
            a.ingest_with(&p, Some(&format!("d{i:02}")), &opts).unwrap();
        }
        let coll = QueryScope { collections: vec!["c1".into()], ..Default::default() };
        let hits = a.search_scoped("common topic", 20, &coll, a.shard_count());
        assert!(!hits.is_empty());
        assert!(hits.iter().all(|h| a.versions[&(h.source.doc_id.clone(), h.source.version)]
            .collection == "c1"), "{hits:?}");
        let owner = QueryScope { owners: vec!["o1".into()], ..Default::default() };
        let hits = a.search_scoped("common topic", 20, &owner, a.shard_count());
        assert!(hits.iter().all(|h| a.versions[&(h.source.doc_id.clone(), h.source.version)]
            .owner == "o1"), "{hits:?}");
        // one doc id selects one shard, and nothing else is scored
        let one = QueryScope { doc_ids: vec!["d03".into()], ..Default::default() };
        let hits = a.search_scoped("common topic", 20, &one, a.shard_count());
        assert!(!hits.is_empty());
        assert!(hits.iter().all(|h| h.source.doc_id == "d03"), "{hits:?}");
        // a date window keeps only sections whose stored range overlaps it
        let dated = QueryScope { after: Some("2023/05/01".into()),
            before: Some("2023/05/31".into()), ..Default::default() };
        let hits = a.search_scoped("common topic", 40, &dated, a.shard_count());
        assert!(!hits.is_empty());
        assert!(hits.iter().all(|h| {
            let p = a.doc_path(&h.source.doc_id, h.source.version);
            let b = std::fs::read_to_string(p).unwrap();
            b.contains("2023/05/")
        }), "{hits:?}");
        // no doc in scope: no shard is scored at all
        let none = QueryScope { doc_ids: vec!["absent".into()], ..Default::default() };
        assert!(a.search_scoped("common topic", 20, &none, a.shard_count()).is_empty());
    }

    #[test]
    fn join_respects_doc_scope_before_verification() {
        let dir = tmpdir("joinscope");
        let mut a = Archive::create(&dir.join("archive")).unwrap();
        a.ingest(&put(&dir, "a.md", "harbor notes\n"), Some("a")).unwrap();
        a.ingest(&put(&dir, "b.md", "quokka sighting\n"), Some("b")).unwrap();
        let headers = HashMap::new();
        let only_a: HashSet<String> = ["a".to_string()].into_iter().collect();
        let only_b: HashSet<String> = ["b".to_string()].into_iter().collect();
        assert!(a.join_on_record_spans(&["harbo".into()], &headers, Some(&only_a)));
        assert!(!a.join_on_record_spans(&["harbo".into()], &headers, Some(&only_b)));
        assert!(!a.join_on_record_spans(&["quokk".into()], &headers, Some(&only_a)));
        assert!(a.join_on_record_spans(&["quokk".into()], &headers, Some(&only_b)));
    }

    #[test]
    fn text_defines_keyword_at_buffer_end_does_not_panic() {
        // Regression: a section that ends in `def ` (or `class `) used to
        // slice `hay[name_at..name_at + name.len()]` past the buffer:
        // "range end index 74 out of range for slice of length 73".
        let name = "first_heading_capability_probe";
        for kw in ["def ", "class "] {
            for lead in 0..8 {
                for tail in 0..8 {
                    let hay = format!("{}{}{}", "x".repeat(lead), kw, "y".repeat(tail));
                    assert!(!Archive::text_defines(hay.as_bytes(), name), "{hay:?}");
                }
            }
            // the keyword itself sits at the very end, after enough padding
            // for the loop condition to pass: the exact shape that panicked
            let hay = format!("{}{}", "x".repeat(name.len() + 4), kw);
            assert!(!Archive::text_defines(hay.as_bytes(), name));
        }
        // every name length around the remaining-bytes boundary is safe
        let hay = b"padding padding def ";
        for n in 0..40 {
            let n = n as usize;
            let long: String = "n".repeat(n);
            let _ = Archive::text_defines(hay, &long);
        }
        // deterministic fuzz: arbitrary bytes and name lengths never panic
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..1000 {
            let n = (next() % 96) as usize;
            let hay: Vec<u8> = (0..n).map(|_| (next() % 256) as u8).collect();
            let m = (next() % 48) as usize;
            let name: String = (0..m)
                .map(|_| (b'a' + (next() % 26) as u8) as char)
                .collect();
            let _ = Archive::text_defines(&hay, &name);
        }
    }

    #[test]
    fn text_defines_still_finds_real_definitions() {
        let src = b"class Foo:\n    pass\n\ndef target_name(x):\n    return x\n";
        assert!(Archive::text_defines(src, "target_name"));
        assert!(Archive::text_defines(src, "foo"));
        assert!(!Archive::text_defines(src, "target"));
        assert!(!Archive::text_defines(src, "missing_name"));
        // an empty name is not a definition
        assert!(!Archive::text_defines(src, ""));
    }

    #[test]
    fn find_definition_abstains_when_a_section_ends_mid_keyword() {
        // The archive-level path the code query takes: an absent symbol over
        // a section whose bytes end in `def ` must return None, not panic.
        let dir = tmpdir("finddefbounds");
        let mut a = Archive::create(&dir.join("archive")).unwrap();
        a.ingest(&put(&dir, "t.py", "x def "), Some("t")).unwrap();
        assert!(a.find_definition("first_heading_capability_probe").is_none());
    }

    #[test]
    fn has_terms_tells_absent_from_present() {
        // The abstention rule: an identifier the archive never mentions is
        // absent, while one it does mention (even without a def/class line)
        // keeps the ordinary answer path.
        let dir = tmpdir("hasterms");
        let mut a = Archive::create(&dir.join("archive")).unwrap();
        a.ingest(&put(&dir, "t.py", "def known_symbol(x):\n    return x\n"),
                 Some("t")).unwrap();
        assert!(a.has_terms("known_symbol"));
        assert!(!a.has_terms("known_symbol_capability_probe"));
        assert!(!a.has_terms(""));
    }

    #[test]
    fn search_batch_matches_each_single_search() {
        let base = tmpdir("search-batch");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "a.md", "# Plumbing\nthe plumber charge is 42 dollars\n# Harbour\nwhen the harbour master leaves the relief team takes over\n");
        put(&src, "b.md", "# Kitchen\nthe kitchen needle is in the drawer\n# Plumbing\nanother plumber visited in May\n");
        put(&src, "c.md", "# Garden\nthe garden harbour is quiet in winter\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("a.md"), None).unwrap();
        arch.ingest(&src.join("b.md"), None).unwrap();
        arch.ingest(&src.join("c.md"), None).unwrap();
        let queries = [
            Query::parse("plumber charge"),
            Query::parse("harbour master"),
            Query::parse("needle"),
            Query::parse("no such term anywhere"),
            Query::parse(""),
        ];
        for max_shards in [usize::MAX, 1] {
            let batch = arch.search_batch(&queries, 5, max_shards);
            assert_eq!(batch.len(), queries.len());
            for (q, got) in queries.iter().zip(&batch) {
                let one = arch.search_scoped(&q.text, 5, &q.scope, max_shards);
                let key = |h: &Hit| (h.source.doc_id.clone(), h.source.version,
                                     h.source.start, h.source.end);
                assert_eq!(got.iter().map(key).collect::<Vec<_>>(),
                           one.iter().map(key).collect::<Vec<_>>(),
                           "batch differs for {:?} at max_shards={max_shards}", q.text);
            }
        }
        // A scope is per subquery: a doc-scoped batch entry sees only that doc.
        let scoped = [Query { text: "plumber".into(),
                              scope: QueryScope { doc_ids: vec!["a".into()], ..Default::default() } },
                      Query::parse("plumber")];
        let batch = arch.search_batch(&scoped, 5, usize::MAX);
        assert!(batch[0].iter().all(|h| h.source.doc_id == "a"), "{:?}", batch[0]);
        assert!(batch[1].iter().any(|h| h.source.doc_id == "b"), "{:?}", batch[1]);
        // The batch owns no state: a second call returns the same lists.
        let again = arch.search_batch(&scoped, 5, usize::MAX);
        assert_eq!(batch[0].len(), again[0].len());
        assert_eq!(batch[1].len(), again[1].len());
        assert!(arch.search_batch(&[], 5, usize::MAX).is_empty());
        let zero = arch.search_batch(&queries[..2], 0, usize::MAX);
        assert_eq!(zero.len(), 2);
        assert!(zero.iter().all(|h| h.is_empty()));
    }
