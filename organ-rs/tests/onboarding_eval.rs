//! Onboarding evaluation: the questions a person asks on their first day in a
//! repository, answered against fixtures whose ground truth is written by
//! hand from the fixture's own structure - never copied from the index.
//!
//! Each test prints its metrics (`cargo test --test onboarding_eval --
//! --nocapture`) and then asserts the bar a useful answer must clear:
//! correctness (precision), completeness (recall) and latency. The fixtures
//! are synthetic on purpose: their module layout, import edges, call chains
//! and tests are known exactly, so a metric can say which answer is wrong
//! instead of only that a number moved.
//!
//! Questions covered:
//!   - what is this repo made of?        packages, languages, source vs data
//!   - where do I start reading?         entry points, reading order
//!   - draw me the architecture         Mermaid package graph
//!   - what breaks if I change X?       impact: callers, importers, tests
//!   - what is tested?                  frameworks, tested/untested hubs
//!   - is it fast enough?               latency on a generated tree

use rebar_organ::codeindex::{build, BuildOptions, CodeIndex};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn tmp(tag: &str) -> PathBuf {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("rbc-eval-{tag}-{}-{n}", std::process::id()));
    fs::create_dir_all(&d).unwrap();
    d
}

fn write(root: &Path, rel: &str, text: &str) {
    let p = root.join(rel);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(p, text).unwrap();
}

fn index(root: &Path) -> CodeIndex {
    build(root, None, &BuildOptions::default()).unwrap().0
}

#[derive(Clone, Copy, Default)]
struct Score {
    hit: usize,
    got: usize,
    want: usize,
}

impl Score {
    fn precision(self) -> f64 {
        if self.got == 0 {
            1.0
        } else {
            self.hit as f64 / self.got as f64
        }
    }
    fn recall(self) -> f64 {
        if self.want == 0 {
            1.0
        } else {
            self.hit as f64 / self.want as f64
        }
    }
    fn report(self, name: &str) -> Score {
        println!(
            "METRIC  {:<42} precision {:.2}  recall {:.2}   (hit {} / want {}, got {})",
            name,
            self.precision(),
            self.recall(),
            self.hit,
            self.want,
            self.got
        );
        self
    }
}

fn score_str(got: &BTreeSet<String>, want: &[&str]) -> Score {
    let want: BTreeSet<String> = want.iter().map(|s| s.to_string()).collect();
    Score {
        hit: got.intersection(&want).count(),
        got: got.len(),
        want: want.len(),
    }
}

fn score_pairs(got: &BTreeSet<(String, String)>, want: &[(&str, &str)]) -> Score {
    let want: BTreeSet<(String, String)> = want
        .iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
    Score {
        hit: got.intersection(&want).count(),
        got: got.len(),
        want: want.len(),
    }
}

/// Package nodes and package edges as a reader sees them in the Mermaid text:
/// `id["label (N files)"]` names a node, `a -->|"N imports"| b` an edge.
fn mermaid_graph(text: &str) -> (BTreeSet<String>, BTreeSet<(String, String)>) {
    let mut labels: BTreeMap<String, String> = BTreeMap::new();
    for line in text.lines() {
        let t = line.trim();
        if t.contains("-->") {
            continue;
        }
        if let Some(open) = t.find("[\"") {
            let id = t[..open].trim();
            let label = t[open + 2..].split("\"]").next().unwrap_or("");
            let base = label.split(" (").next().unwrap_or(label);
            labels.insert(id.to_string(), base.to_string());
        }
    }
    let mut edges = BTreeSet::new();
    for line in text.lines() {
        let Some(i) = line.find("-->|") else { continue };
        let from = line[..i].trim();
        let rest = &line[i + 4..];
        let to = rest.split('|').nth(1).unwrap_or("").trim();
        if let (Some(a), Some(b)) = (labels.get(from), labels.get(to)) {
            edges.insert((a.clone(), b.clone()));
        }
    }
    (labels.into_values().collect(), edges)
}

// ------------------------------------------------------------------ service
//
// A Python src-layout service. Ground truth, by construction:
//   src/acme/db.query  <- src/acme/core.Engine.run <- src/acme/api.handle
//                      <- src/acme/cli.main, tests/test_api
//   src/acme/util.parse is called by core and api, never by a test.
//   tests/ import the package; scripts/deploy.py is a script.
//   data/ is 24 JSON records, docs/ one Markdown page: neither is architecture.

fn service_repo() -> PathBuf {
    let d = tmp("service");
    write(&d, "README.md", "# acme service\n\nA tiny billing API.\n");
    write(&d, "pyproject.toml", "[project]\nname = \"acme\"\n");
    write(&d, "src/acme/__init__.py", "");
    write(&d, "src/acme/db.py", "def query(sql):\n    return sql\n");
    write(
        &d,
        "src/acme/core.py",
        "from acme.db import query\nfrom acme.util import parse\n\nclass Engine:\n    def run(self):\n        parse(\"select 1\")\n        return query(\"select 1\")\n",
    );
    write(
        &d,
        "src/acme/api.py",
        "from acme.core import Engine\nfrom acme.util import parse\n\ndef handle():\n    parse(\"x\")\n    return Engine().run()\n",
    );
    write(
        &d,
        "src/acme/cli.py",
        "from acme.api import handle\n\ndef main():\n    handle()\n\nif __name__ == \"__main__\":\n    main()\n",
    );
    write(&d, "src/acme/util.py", "def parse(text):\n    return text.strip()\n");
    write(
        &d,
        "tests/test_api.py",
        "from acme.api import handle\n\ndef test_handle():\n    assert handle()\n",
    );
    write(
        &d,
        "tests/test_db.py",
        "from acme.db import query\n\ndef test_query():\n    assert query(\"x\") == \"x\"\n",
    );
    write(&d, "tests/run_tests.py", "def main():\n    pass\n");
    write(&d, "scripts/deploy.py", "print(\"deploy\")\n");
    write(&d, "docs/guide.md", "# guide\n\n## setup\n");
    for i in 0..24 {
        write(
            &d,
            &format!("data/record{i}.json"),
            "{\n  \"id\": 1,\n  \"name\": \"x\",\n  \"nested\": {\"a\": 1, \"b\": 2}\n}\n",
        );
    }
    d
}

#[test]
fn q_what_is_this_repo_made_of() {
    let d = service_repo();
    let idx = index(&d);
    let o = idx.overview();
    let paths: Vec<&str> = o.packages.iter().map(|p| p.path.as_str()).collect();
    println!("packages: {paths:?}");
    let got: BTreeSet<String> = o.packages.iter().map(|p| p.path.clone()).collect();
    score_str(&got, &["src/acme", "tests", "scripts"]).report("service: source module roots");
    // A human's first table must name the code, not the fixtures.
    assert_eq!(
        paths.first().copied(),
        Some("src/acme"),
        "largest source package first, data/docs after: {paths:?}"
    );
    assert!(
        !paths.iter().take(3).any(|p| *p == "data" || *p == "docs"),
        "data and docs are not architecture: {paths:?}"
    );
    assert!(got.contains("src/acme"), "src layout keeps its package name: {paths:?}");
    fs::remove_dir_all(&d).ok();
}

#[test]
fn q_where_do_i_start_reading() {
    let d = service_repo();
    let idx = index(&d);
    let o = idx.overview();
    let entry: BTreeSet<String> = o.entry_points.iter().map(|e| e.0.clone()).collect();
    println!("entry points: {:?}", o.entry_points.iter().map(|e| (&e.0, e.1, &e.2, &e.3)).collect::<Vec<_>>());
    score_str(&entry, &["src/acme/cli.py", "scripts/deploy.py"]).report("service: entry points");
    assert!(entry.contains("src/acme/cli.py") && entry.contains("scripts/deploy.py"));
    assert!(
        !o.reading_order.iter().any(|p| p.starts_with("tests/")),
        "reading order is for people onboarding, not test fixtures: {:?}",
        o.reading_order
    );
    assert_eq!(o.reading_order.first().map(|s| s.as_str()), Some("README.md"));
    fs::remove_dir_all(&d).ok();
}

#[test]
fn q_draw_me_the_architecture() {
    let d = service_repo();
    let idx = index(&d);
    let m = idx.architecture_mermaid();
    println!("{m}");
    let (nodes, edges) = mermaid_graph(&m);
    score_pairs(&edges, &[("tests", "src/acme")]).report("service: mermaid package edges");
    assert!(nodes.contains("src/acme"), "package node keeps its module name: {nodes:?}");
    assert!(edges.contains(&("tests".to_string(), "src/acme".to_string())), "{m}");
    fs::remove_dir_all(&d).ok();
}

#[test]
fn q_what_breaks_if_i_change_x() {
    let d = service_repo();
    let idx = index(&d);
    let im = idx.impact("query", 3);
    let direct: BTreeSet<String> = im.direct_callers.iter().map(|c| c.2.clone()).collect();
    let trans: BTreeMap<String, usize> =
        im.transitive_callers.iter().map(|c| (c.2.clone(), c.3)).collect();
    let importers: BTreeSet<String> = im.importer_files.iter().cloned().collect();
    let tests: BTreeSet<String> = im.test_files.iter().cloned().collect();
    println!("impact: direct {direct:?} trans {trans:?} importers {importers:?} tests {tests:?} risk {}", im.risk);
    score_str(&direct, &["run", "test_query"]).report("impact: direct callers of query");
    score_str(&tests, &["tests/test_db.py"]).report("impact: test files");
    score_str(&importers, &["src/acme/core.py", "tests/test_db.py"]).report("impact: importing files");
    assert_eq!(trans.get("handle"), Some(&2), "handle reaches query at depth 2: {trans:?}");
    assert_eq!(trans.get("main"), Some(&3), "main reaches query at depth 3: {trans:?}");
    assert!(im.risk.starts_with("medium") || im.risk.starts_with("high"), "{}", im.risk);
    fs::remove_dir_all(&d).ok();
}

#[test]
fn q_what_is_tested() {
    let d = service_repo();
    let idx = index(&d);
    let o = idx.overview();
    println!("frameworks {:?} test_files {} subjects {:?} untested {:?}", o.frameworks, o.test_files,
             o.tested_subjects.iter().map(|s| (&s.0, &s.1)).collect::<Vec<_>>(),
             o.untested_hubs.iter().map(|s| (&s.0, &s.1)).collect::<Vec<_>>());
    assert!(o.frameworks.iter().any(|f| f == "pytest"), "{:?}", o.frameworks);
    assert!(
        o.tested_subjects.iter().any(|s| s.0 == "handle" && s.1 == "src/acme/api.py"),
        "a test calling handle credits the real definition: {:?}",
        o.tested_subjects
    );
    assert!(
        o.untested_hubs.iter().any(|s| s.0 == "parse" && s.1 == "src/acme/util.py"),
        "parse is central and no test calls it: {:?}",
        o.untested_hubs
    );
    fs::remove_dir_all(&d).ok();
}

// -------------------------------------------------------------------- mixed
//
// One repo, four languages, each with its own module root marker:
// rust/ (Cargo.toml), web/ (package.json), go/ (go.mod), java/ (src tree).
// Inline Rust tests exist only as `#[cfg(test)] mod tests`, so the only
// honest signal that `cargo test` applies is the test functions themselves.

fn mixed_repo() -> PathBuf {
    let d = tmp("mixed");
    write(&d, "README.md", "# polyglot\n");
    write(&d, "rust/Cargo.toml", "[package]\nname = \"demo\"\n");
    write(&d, "rust/src/lib.rs", "pub mod app;\n");
    write(
        &d,
        "rust/src/main.rs",
        "fn main() {\n    demo::app::start();\n}\n",
    );
    write(
        &d,
        "rust/src/app.rs",
        "pub fn start() {\n    helper();\n}\n\npub fn helper() {}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn test_start() {\n        super::start();\n    }\n}\n",
    );
    write(&d, "web/package.json", "{\"name\": \"web\"}\n");
    write(
        &d,
        "web/src/index.ts",
        "import { render } from './render';\nexport function boot() { render(); }\n",
    );
    write(&d, "web/src/render.ts", "export function render() { return 1; }\n");
    write(&d, "go/go.mod", "module demo\n");
    write(
        &d,
        "go/main.go",
        "package main\n\nfunc main() {\n\tserve()\n}\n\nfunc serve() {}\n",
    );
    write(&d, "go/main_test.go", "package main\n\nfunc TestServe(t *testing.T) {}\n");
    write(
        &d,
        "java/src/Main.java",
        "public class Main {\n    public static void main(String[] a) {}\n}\n",
    );
    write(&d, "java/src/MainTest.java", "public class MainTest {}\n");
    d
}

#[test]
fn q_entry_points_across_languages() {
    let d = mixed_repo();
    let idx = index(&d);
    let o = idx.overview();
    let entry: BTreeSet<String> = o.entry_points.iter().map(|e| e.0.clone()).collect();
    println!("entry points: {:?}", o.entry_points.iter().map(|e| (&e.0, e.1, &e.2, &e.3)).collect::<Vec<_>>());
    score_str(
        &entry,
        &["rust/src/main.rs", "web/src/index.ts", "go/main.go", "java/src/Main.java"],
    )
    .report("mixed: entry points");
    assert!(entry.contains("rust/src/main.rs"), "a crate root in a workspace is still a binary root");
    assert!(entry.contains("go/main.go"), "go main package is an entry point");
    // test entry points must not outrank production ones
    let rank = |p: &str| o.entry_points.iter().position(|e| e.0 == p);
    if let (Some(t), Some(prod)) = (rank("rust/src/app.rs"), rank("rust/src/main.rs")) {
        assert!(prod < t, "production entry before inline test module");
    }
    fs::remove_dir_all(&d).ok();
}

#[test]
fn q_testing_strategy_across_languages() {
    let d = mixed_repo();
    let idx = index(&d);
    let o = idx.overview();
    println!("frameworks {:?} test_files {}", o.frameworks, o.test_files);
    assert!(
        o.frameworks.iter().any(|f| f == "cargo test"),
        "inline #[cfg(test)] tests still mean cargo test: {:?}",
        o.frameworks
    );
    assert!(o.test_files >= 3, "main_test.go, MainTest.java and ... count as tests: {}", o.test_files);
    fs::remove_dir_all(&d).ok();
}

#[test]
fn q_architecture_of_a_polyglot_repo() {
    let d = mixed_repo();
    let idx = index(&d);
    let m = idx.architecture_mermaid();
    println!("{m}");
    let (nodes, _edges) = mermaid_graph(&m);
    for want in ["rust", "web", "go", "java"] {
        assert!(nodes.contains(want), "module root {want} is a node: {nodes:?}");
    }
    fs::remove_dir_all(&d).ok();
}

// -------------------------------------------------------------------- scale

fn scale_repo(packages: usize, per_pkg: usize) -> PathBuf {
    let d = tmp("scale");
    for p in 0..packages {
        for f in 0..per_pkg {
            let next = (p + 1) % packages;
            let body = format!(
                "from pkg{next}.mod{f} import g{f}\n\ndef f{f}():\n    return g{f}()\n\ndef g{f}():\n    return {f}\n"
            );
            write(&d, &format!("pkg{p}/mod{f}.py"), &body);
        }
    }
    d
}

#[test]
fn q_is_it_fast_enough() {
    let d = scale_repo(12, 25); // 300 files, 1200 symbols
    let t = Instant::now();
    let idx = index(&d);
    let built = t.elapsed();
    let t = Instant::now();
    let o = idx.overview();
    let overview = t.elapsed();
    let t = Instant::now();
    let _ = idx.impact("g1", 3);
    let impact = t.elapsed();
    println!(
        "LATENCY build {:?} overview {:?} impact {:?}  ({} files, {} packages)",
        built,
        overview,
        impact,
        o.files,
        o.packages.len()
    );
    assert!(overview.as_millis() < 5_000, "overview of 300 files took {overview:?}");
    assert!(impact.as_millis() < 5_000, "impact of 300 files took {impact:?}");
    fs::remove_dir_all(&d).ok();
}
