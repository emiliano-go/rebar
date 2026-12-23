#!/usr/bin/env python3
"""research_route_bench: does the router pick the right research shape?

Why this exists
---------------
A router is a claim ("this request needs lanes"), and a claim needs a
measurement.  This bench runs two things over one fixed query set:

1. **routing** - :func:`organ.subagent_route.assess` on simple facts, single
   edits, multi-edit requests, comparisons, multi-hop questions and broad
   research, against hand-labelled expectations.
2. **lane value** - for the research-shaped requests, the real web-research
   organ (``organ/web_research.py``) runs once on the whole question and once
   per router-suggested lane.  Its search and fetch are injected from a
   deterministic local corpus, so no network, model or checkpoint is used;
   the organ's own chunking, MMR selection and citation formatting still run.

The metrics are pages reached (coverage), merged findings, distinct cited
sources, citation rate, duplicate-citation rate, measured wall time and the
bounded worker/turn estimate.  Nothing here claims to measure real web
latency or answer quality: the corpus is a fixture and the citations are
the organ's, not verified against live pages.

Run it::

    python3 tool_system/research_route_bench.py          # Markdown report
    python3 tool_system/research_route_bench.py --json   # machine report

The suite ``research_route_bench_test.py`` asserts the same report's
invariants.
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _path in (HERE, ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from organ import research_plan, subagent_route, web_research  # noqa: E402

SCHEMA_VERSION = 1
MAX_PAGES = 2
#: The fake corpus has no network, so a fetch is given a small fixed cost to
#: keep the latency comparison meaningful.  It is a fixture, not a promise.
FAKE_FETCH_SECONDS = 0.005

#: Hand-labelled routing expectations.  They are the router's specification,
#: not its output: a mismatch is a routing bug or a wrong label, and the
#: report shows both sides.
ROUTER_CASES = [
    {"id": "fact-capital", "request": "What is the capital of Uruguay?",
     "expect": "no_subagents"},
    {"id": "fact-http",
     "request": "Which HTTP status code means Not Modified?",
     "expect": "no_subagents"},
    {"id": "smalltalk", "request": "hi", "expect": "no_subagents"},
    {"id": "edit-typo", "request": "Fix the typo in docs/readme.md",
     "targets": ["docs/readme.md"], "expect": "single_worker"},
    {"id": "edit-multi",
     "request": "Update the docs, the changelog and the version file",
     "targets": ["docs", "CHANGELOG.md", "version.txt"],
     "expect": "parallel_subagents"},
    {"id": "compare-db",
     "request": "Compare SQLite and PostgreSQL for a small analytics app: "
                "performance, operations and cost",
     "expect": "research_lanes"},
    {"id": "deep-sleep",
     "request": "Survey the evidence on sleep and memory consolidation "
                "across studies and note where they disagree",
     "expect": "research_lanes"},
    {"id": "multi-hop-cve",
     "request": "Which Python web framework had the most CVEs in 2024, and "
                "what did its maintainers change afterwards?",
     "expect": "research_lanes"},
    {"id": "broad-web",
     "request": "Research the state of the art in local-first databases, "
                "comparing at least four projects",
     "expect": "research_lanes"},
    {"id": "context-heavy",
     "request": "Given this 12-page incident report, what failed, which "
                "remedies were tried, and what should we change?",
     "context_chars": 12000, "expect": "research_lanes"},
]

#: One topic per research request.  Every page repeats the request (so the
#: single query matches everything) and repeats its facet (so a lane query
#: prefers its own page).  Six facets per topic, only some of them used by
#: the router's suggested lanes - the rest are what a single query misses.
TOPICS = [
    {"id": "db",
     "request": "Compare SQLite and PostgreSQL for a small analytics app: "
                "performance, operations and cost",
     "topic": "database",
     "facets": ["overview", "benchmark", "operations", "limitations",
                "security", "migration"],
     "topic_words": ["sqlite", "postgresql", "analytics"],
     "lanes": ["benchmark", "operations", "limitations", "security"]},
    {"id": "sleep",
     "request": "Survey the evidence on sleep and memory consolidation "
                "across studies and note where they disagree",
     "topic": "sleep research",
     "facets": ["overview", "studies", "counterexamples", "recent",
                "methods", "data"],
     "topic_words": ["sleep", "memory", "consolidation"],
     "lanes": ["overview", "studies", "counterexamples", "recent"]},
    {"id": "local-first",
     "request": "Research the state of the art in local-first databases, "
                "comparing at least four projects",
     "topic": "local-first database",
     "facets": ["projects", "benchmark", "limitations", "security",
                "overview", "operations"],
     "topic_words": ["local", "first", "database"],
     "lanes": ["projects", "benchmark", "limitations", "security"]},
    {"id": "framework-cve",
     "request": "Which Python web framework had the most CVEs in 2024, and "
                "what did its maintainers change afterwards?",
     "topic": "web framework security",
     "facets": ["advisories", "benchmark", "operations", "recent",
                "overview", "limitations"],
     "topic_words": ["python", "framework", "security"],
     "lanes": ["advisories", "benchmark", "operations", "recent"]},
]


# --------------------------------------------------------------------------
# a deterministic corpus and the web organ over it
# --------------------------------------------------------------------------
def topic_pages(spec):
    """Six fixture pages: shared topic words tie, one facet word is loud.

    The full request is deliberately *not* echoed into every page: it already
    contains some facet words ("operations", "cost"), which would make every
    lane query look alike.  A page carries the topic's shared words plus its
    own facet, so a lane query prefers its page and the single query can only
    reach the two pages that happen to share a word with the request.
    """
    shared = " ".join(spec["topic_words"])
    pages = []
    for facet in spec["facets"]:
        url = "https://corpus.example/%s/%s" % (spec["id"], facet)
        text = (
            "%s %s. %s %s. "
            "FACT-%s-%s-1: the %s %s detail is recorded here. "
            "FACT-%s-%s-2: a second %s %s detail is recorded here."
            % (spec["topic"], facet, shared, facet,
               spec["id"], facet, spec["topic"], facet,
               spec["id"], facet, spec["topic"], facet))
        pages.append({"url": url,
                      "title": "%s: %s" % (spec["topic"], facet),
                      "facet": facet, "text": text})
    return pages


def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def search_fn(pages):
    """Lexical search over the fixture: request words tie, the facet breaks."""
    def search(query, timeout=8.0):
        wanted = _tokens(query)
        scored = []
        for page in pages:
            haystack = _tokens(page["title"] + " " + page["text"])
            score = len(wanted & haystack)
            if score:
                scored.append((score, page))
        scored.sort(key=lambda row: (-row[0], row[1]["url"]))
        return [{"title": page["title"], "url": page["url"],
                 "snippet": page["text"][:200]}
                for _score, page in scored]
    return search


def fetch_fn(pages):
    by_url = {page["url"]: page for page in pages}

    def fetch(url, timeout=8.0):
        time.sleep(FAKE_FETCH_SECONDS)
        page = by_url.get(url)
        if page is None:
            raise OSError("not in the fixture corpus: %s" % url)
        return ("<html><body><h1>%s</h1><p>%s</p></body></html>"
                % (page["title"], page["text"]))
    return fetch


def _findings(markdown, sources):
    """The Key Findings rows, with their citation indexes resolved to URLs."""
    section = markdown.split("**Key Findings**", 1)
    if len(section) < 2:
        return []
    body = section[1].split("**", 1)[0]
    rows = []
    for line in body.splitlines():
        if not line.strip().startswith("- "):
            continue
        text = line.strip()[2:].strip()
        indexes = [int(value) for value in re.findall(r"\[(\d+)\]", text)]
        url = None
        if indexes and 1 <= indexes[-1] <= len(sources):
            url = sources[indexes[-1] - 1]["url"]
        rows.append({"text": re.sub(r"\s*\[\d+\]", "", text).strip(),
                     "citations": indexes, "url": url})
    return rows


def _run_web(query, pages, user):
    """One web-research organ run over the fixture; measured wall time."""
    saved = {name: os.environ.get(name) for name in
             ("REBAR_WEB_RESEARCH_DISABLE_CQ3",
              "REBAR_WEB_RESEARCH_DISABLE_POINTER_COPY")}
    os.environ["REBAR_WEB_RESEARCH_DISABLE_CQ3"] = "1"
    os.environ["REBAR_WEB_RESEARCH_DISABLE_POINTER_COPY"] = "1"
    web_research.clear_session_cache(user)
    try:
        started = time.monotonic()
        result = web_research.run_grounded_research(
            query, max_pages=MAX_PAGES, user=user,
            search_fn=search_fn(pages), fetch_fn=fetch_fn(pages))
        elapsed = time.monotonic() - started
    finally:
        web_research.clear_session_cache(user)
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    sources = result.get("sources") or []
    findings = _findings(result.get("value") or "", sources)
    reached = sorted({source["url"] for source in sources})
    return {"status": result.get("status"),
            "pages_reached": reached,
            "findings": findings,
            "latency_s": elapsed}


def _merge_findings(groups):
    """Dedupe findings by their words, unioning sources and citation counts."""
    merged = {}
    for rows in groups:
        for row in rows:
            key = " ".join(re.findall(r"\w+", row["text"].lower()))
            if not key:
                continue
            current = merged.setdefault(
                key, {"text": row["text"], "urls": set(), "citations": 0})
            current["citations"] += len(row["citations"])
            if row["url"]:
                current["urls"].add(row["url"])
    return list(merged.values())


def _quality(merged, pages_reached, assessment, workers, rounds, latency):
    findings = len(merged)
    citations = sum(row["citations"] for row in merged)
    distinct = len({url for row in merged for url in row["urls"]})
    cited_findings = sum(1 for row in merged if row["urls"])
    return {
        "workers": workers,
        "turns": workers * rounds,
        "pages_reached": len(pages_reached),
        "findings": findings,
        "citations": citations,
        "distinct_cited_sources": distinct,
        "citation_rate": round(cited_findings / findings, 3) if findings else 0.0,
        "source_diversity": round(distinct / findings, 3) if findings else 0.0,
        "duplicate_citation_rate": (round(1 - distinct / citations, 3)
                                    if citations else 0.0),
        "latency_s": round(latency, 4),
        "est_wall_seconds": assessment["cost"]["est_wall_seconds"],
    }


def bench_topic(spec, assessment):
    """Single worker vs the router-suggested lanes on one research request."""
    pages = topic_pages(spec)
    single = _run_web(spec["request"], pages, "bench-single-%s" % spec["id"])
    lane_count = max(2, min(assessment["suggested"]["subtasks"],
                           len(spec["lanes"]), len(pages)))
    lane_rows = []
    for facet in spec["lanes"][:lane_count]:
        query = "%s %s" % (" ".join(spec["topic_words"]), facet)
        run = _run_web(query, pages, "bench-%s-%s" % (spec["id"], facet))
        lane_rows.append({"facet": facet, "query": query, **run})
    multi_reached = sorted({url for row in lane_rows
                            for url in row["pages_reached"]})
    multi_latency = sum(row["latency_s"] for row in lane_rows)
    rounds = max(1, assessment["suggested"]["rounds"])
    single_quality = _quality(
        _merge_findings([single["findings"]]), single["pages_reached"],
        assessment, 1, 1, single["latency_s"])
    multi_quality = _quality(
        _merge_findings([row["findings"] for row in lane_rows]),
        multi_reached, assessment, lane_count, rounds, multi_latency)
    corpus = len(pages)
    for row in (single_quality, multi_quality):
        row["corpus_pages"] = corpus
        row["corpus_coverage"] = round(row["pages_reached"] / corpus, 3)
    return {
        "id": spec["id"],
        "question": spec["request"],
        "corpus_pages": corpus,
        "lanes": [row["facet"] for row in lane_rows],
        "single": single_quality,
        "multi": multi_quality,
        "delta": {
            "pages_reached": (multi_quality["pages_reached"]
                              - single_quality["pages_reached"]),
            "corpus_coverage": round(multi_quality["corpus_coverage"]
                                     - single_quality["corpus_coverage"], 3),
            "distinct_cited_sources": (
                multi_quality["distinct_cited_sources"]
                - single_quality["distinct_cited_sources"]),
            "latency_s": round(multi_quality["latency_s"]
                               - single_quality["latency_s"], 4),
        },
    }


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def run_bench():
    router_rows = []
    for case in ROUTER_CASES:
        assessment = subagent_route.assess(
            case["request"], targets=case.get("targets"),
            context_chars=case.get("context_chars"))
        router_rows.append({
            "id": case["id"], "request": case["request"],
            "expected": case["expect"], "decision": assessment["decision"],
            "correct": assessment["decision"] == case["expect"],
            "confidence": assessment["confidence"],
            "suggested": assessment["suggested"],
            "cost": assessment["cost"],
        })
    research_rows = []
    for spec in TOPICS:
        assessment = subagent_route.assess(spec["request"])
        research_rows.append(bench_topic(spec, assessment))
    single_cover = [row["single"]["corpus_coverage"]
                    for row in research_rows]
    multi_cover = [row["multi"]["corpus_coverage"] for row in research_rows]
    single_cited = [row["single"]["citation_rate"] for row in research_rows]
    multi_cited = [row["multi"]["citation_rate"] for row in research_rows]
    report = {
        "schema": SCHEMA_VERSION,
        "fixture": {"max_pages": MAX_PAGES,
                    "fake_fetch_seconds": FAKE_FETCH_SECONDS,
                    "topics": len(TOPICS), "router_cases": len(ROUTER_CASES)},
        "routing": router_rows,
        "research": research_rows,
        "summary": {
            "router_cases": len(router_rows),
            "routing_correct": sum(1 for row in router_rows if row["correct"]),
            "routing_accuracy": round(
                sum(1 for row in router_rows if row["correct"])
                / len(router_rows), 3),
            "research_queries": len(research_rows),
            "multi_coverage_wins": sum(
                1 for row in research_rows
                if row["delta"]["corpus_coverage"] > 0),
            "mean_coverage_single": round(sum(single_cover)
                                         / len(single_cover), 3),
            "mean_coverage_multi": round(sum(multi_cover)
                                        / len(multi_cover), 3),
            "mean_citation_rate_single": round(sum(single_cited)
                                               / len(single_cited), 3),
            "mean_citation_rate_multi": round(sum(multi_cited)
                                              / len(multi_cited), 3),
            "workers_single": sum(row["single"]["workers"]
                                  for row in research_rows),
            "workers_multi": sum(row["multi"]["workers"]
                                 for row in research_rows),
            "turns_single": sum(row["single"]["turns"]
                                for row in research_rows),
            "turns_multi": sum(row["multi"]["turns"]
                               for row in research_rows),
        },
        "limitations": [
            "The web corpus is a fixture: search and fetch are injected, so "
            "coverage and citation metrics measure lane diversity and "
            "merging, not live-web recall.",
            "Citations are the organ's own page indexes; they are not "
            "verified against the sources' claims.",
            "Latency includes a fixed 5 ms fake fetch per page; it is a "
            "fixture cost, not network latency.",
            "The router's expected labels are hand-set specifications, not "
            "an independently annotated dataset.",
            "Cost is workers, turns and estimated wall seconds; this "
            "deployment has no price list, so no currency figure is claimed.",
        ],
    }
    return report


def render_markdown(report):
    lines = ["# Research routing benchmark", ""]
    summary = report["summary"]
    lines += [
        "| metric | value |", "|---|---|",
        "| routing accuracy | %d/%d (%.3f) |" % (
            summary["routing_correct"], summary["router_cases"],
            summary["routing_accuracy"]),
        "| mean corpus coverage, single | %.3f |" % summary[
            "mean_coverage_single"],
        "| mean corpus coverage, multi-lane | %.3f |" % summary[
            "mean_coverage_multi"],
        "| multi-lane coverage wins | %d/%d |" % (
            summary["multi_coverage_wins"], summary["research_queries"]),
        "| mean citation rate, single / multi | %.3f / %.3f |" % (
            summary["mean_citation_rate_single"],
            summary["mean_citation_rate_multi"]),
        "| workers single / multi | %d / %d |" % (
            summary["workers_single"], summary["workers_multi"]),
        "| turns single / multi | %d / %d |" % (
            summary["turns_single"], summary["turns_multi"]),
        "",
        "## Routing", "",
        "| case | expected | decision | confidence | correct |",
        "|---|---|---|---|---|",
    ]
    for row in report["routing"]:
        lines.append("| %s | %s | %s | %.2f | %s |" % (
            row["id"], row["expected"], row["decision"], row["confidence"],
            "yes" if row["correct"] else "NO"))
    lines += ["", "## Single worker vs research lanes", "",
              "| query | lanes | coverage single -> multi | sources "
              "single -> multi | latency s single -> multi |",
              "|---|---|---|---|---|"]
    for row in report["research"]:
        lines.append("| %s | %d | %.3f -> %.3f | %d -> %d | %.3f -> %.3f |" % (
            row["id"], len(row["lanes"]),
            row["single"]["corpus_coverage"], row["multi"]["corpus_coverage"],
            row["single"]["distinct_cited_sources"],
            row["multi"]["distinct_cited_sources"],
            row["single"]["latency_s"], row["multi"]["latency_s"]))
    lines += ["", "## Limitations", ""]
    lines += ["- %s" % item for item in report["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="research_route_bench",
        description="Route a query set and compare single vs multi-lane "
                    "web research on a deterministic corpus.")
    parser.add_argument("--json", action="store_true",
                        help="machine report instead of Markdown")
    parser.add_argument("--out", default=None,
                        help="also write the report to this path")
    args = parser.parse_args(argv)
    report = run_bench()
    text = (json.dumps(report, indent=1, sort_keys=True, default=str)
            if args.json else render_markdown(report))
    print(text, end="" if text.endswith("\n") else "\n")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text if text.endswith("\n") else text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
