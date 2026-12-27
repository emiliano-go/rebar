#!/usr/bin/env python3
"""Deterministic OOD eval for the general web organ (outside BFCL).

No network, no model load: search and fetch are local fixtures.  Each case
asserts routing, fetch dedupe, evidence/chunk deliverability, and abstain
behavior independent of the centralized composer.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tool_system")]

from organ import web_ircot  # noqa: E402


def _page(title: str, body: str, nav: str = "Home About Pricing Login",
          footer: str = "Copyright 2026 Example Inc. Privacy Terms") -> str:
    return ("<html><head><title>%s</title></head><body><nav>%s</nav>"
            "<article>%s</article><footer>%s</footer></body></html>"
            % (title, nav, body, footer))


BLOG_URL = "https://example.com/blog/small-teams"
BLOG = _page("Why Small Teams Ship Faster", """
<h1>Why Small Teams Ship Faster</h1>
<p>Small software teams ship faster because they spend less time coordinating and more time building. A five-person team can decide in a single meeting.</p>
<h2>Fewer handoffs</h2><p>Every handoff adds delay. When the same people write, review, and deploy code, feedback loops shrink from days to hours.</p>
<h2>Clear ownership</h2><p>Ownership is unambiguous in small teams. Each engineer knows which service they are responsible for and can fix problems without approval chains.</p>
<h2>Trade-offs</h2><p>Small teams cannot cover everything. They must limit scope, automate operations, and say no to non-essential work.</p>
""")
SECOND_URL = "https://example.com/blog/remote-rituals"
SECOND = _page("Remote Team Rituals That Work", """
<h1>Remote Team Rituals That Work</h1>
<p>Remote teams need explicit rituals. A short daily written standup keeps everyone aligned across time zones.</p>
<p>Monthly retrospectives should focus on one process change at a time. Document decisions in a shared handbook.</p>
""")
REMOTE_URL = "https://example.com/guide/remote-work"
REMOTE = _page("Remote Work Guide", """
<h1>Remote Work Guide</h1>
<h2>Benefits</h2>
<p>Remote work reduces commuting time and widens hiring pools. It also requires clear written communication and intentional social contact.</p>
<h2>Management</h2>
<p>Managers should set outcomes rather than tracking hours. Teams should publish a shared response-time policy.</p>
""")
REMOTE2_URL = "https://research.example.org/remote-work-facts"
REMOTE2 = _page("Remote Work Research Brief", """
<h1>Remote Work Research Brief</h1>
<h2>Key findings</h2>
<p>Surveys show remote workers value predictable schedules and written documentation. Teams with documented decisions report fewer misunderstandings.</p>
<p>Research also finds that onboarding needs deliberate social contact and clear ownership of questions.</p>
""")
DOCS_URL = "https://example.com/docs/install"
DOCS = _page("Install Rebar Tools", """
<h1>Install Rebar Tools</h1>
<p>Rebar Tools requires Python 3.11 or newer and runs on Linux, macOS, and Windows.</p>
<pre><code>python -m pip install rebar-tools</code></pre>
<p>After installation, run rebar --version to verify the command is available.</p>
""")
PAYWALL = _page("Premium Story", "<p>Subscribe to continue reading this premium content.</p>")
EMPTY_JS = _page("App Shell", "<div id='root'></div><script>window.render();</script>")


def _run(question, search_map, fetch_map, *, urls=None, context="", mode=None,
         max_pages=4):
    calls = {"search": [], "fetch": []}

    def search(query, timeout_s):
        calls["search"].append(query)
        if callable(search_map):
            return list(search_map(query, timeout_s) or [])
        return list(search_map.get(query, []))

    def fetch(url, timeout_s):
        calls["fetch"].append(url)
        return fetch_map.get(url, "")

    traces = []
    result = web_ircot.run_web_reasoning_ircot(
        question, search_fn=search, fetch_fn=fetch, max_pages=max_pages,
        timeout_s=8.0, max_hops=3, trace=traces.append, urls=urls,
        mode=mode, context=context)
    return result, calls, traces


def _chunk_text(result):
    return " ".join(str(c.get("text") or "")
                    for c in (result.get("chunks") or []))


def _hit(url, title):
    return [{"title": title, "url": url, "snippet": ""}]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    checks = []

    def case(name, fn):
        try:
            checks.append((name, fn()))
        except Exception as exc:
            checks.append((name, ["raised %s: %s" % (type(exc).__name__, exc)]))

    def c_page_tldr():
        res, calls, _ = _run(
            "Give me the TLDR of this page: %s (blog post)" % BLOG_URL,
            {}, {BLOG_URL: BLOG}, max_pages=1)
        text = _chunk_text(res).lower()
        errs = []
        if res.get("mode") != "page": errs.append("mode=%r" % res.get("mode"))
        if res.get("status") != "done": errs.append("status=%r" % res.get("status"))
        if res.get("answer") != "": errs.append("answer not empty")
        if calls["search"]: errs.append("search called %r" % calls["search"])
        if calls["fetch"] != [BLOG_URL]:
            errs.append("fetch calls %r" % calls["fetch"])
        for kw in ("five-person", "handoff", "ownership", "limit scope",
                   "fewer handoffs", "clear ownership"):
            if kw not in text: errs.append("missing chunk keyword %r" % kw)
        for bad in ("login", "privacy", "copyright", "sign up"):
            if bad in text: errs.append("boilerplate leaked %r" % bad)
        if len(res.get("chunks") or []) < 5: errs.append("too few chunks")
        if len(res.get("sources") or []) != 1: errs.append("sources wrong")
        if not (res.get("evidence") or []): errs.append("no evidence")
        return errs
    case("page_tldr_url", c_page_tldr)

    def c_context_url():
        res, calls, _ = _run(
            "Give me the TLDR of this page.",
            {}, {BLOG_URL: BLOG}, context="Current page: %s" % BLOG_URL)
        errs = []
        if res.get("mode") != "page": errs.append("mode=%r" % res.get("mode"))
        if calls["search"]: errs.append("search called")
        if calls["fetch"] != [BLOG_URL]: errs.append("fetch=%r" % calls["fetch"])
        if "five-person" not in _chunk_text(res).lower():
            errs.append("missing content")
        return errs
    case("page_tldr_context_url", c_context_url)

    def c_page_qa():
        res, calls, _ = _run(
            "What does this page say about ownership? %s" % BLOG_URL,
            {}, {BLOG_URL: BLOG}, max_pages=1)
        text = _chunk_text(res).lower()
        errs = []
        if res.get("mode") != "page": errs.append("mode=%r" % res.get("mode"))
        if not ("ownership" in text and "approval chains" in text):
            errs.append("relevant chunk not delivered")
        if calls["search"]: errs.append("search called")
        if calls["fetch"] != [BLOG_URL]: errs.append("fetch=%r" % calls["fetch"])
        return errs
    case("page_qa_direct", c_page_qa)

    def c_multi_url():
        res, calls, _ = _run(
            "Summarize these two pages: %s %s" % (BLOG_URL, SECOND_URL),
            {}, {BLOG_URL: BLOG, SECOND_URL: SECOND}, max_pages=4)
        text = _chunk_text(res).lower()
        errs = []
        if res.get("mode") != "page": errs.append("mode=%r" % res.get("mode"))
        if calls["search"]: errs.append("search called")
        if sorted(calls["fetch"]) != sorted([BLOG_URL, SECOND_URL]):
            errs.append("fetch=%r" % calls["fetch"])
        for kw in ("five-person", "daily written standup"):
            if kw not in text: errs.append("missing %r" % kw)
        if len(res.get("sources") or []) != 2: errs.append("sources wrong")
        return errs
    case("multi_url_summary", c_multi_url)

    def c_404():
        url = "https://example.com/missing"
        res, calls, _ = _run("TLDR: %s" % url, {}, {url: ""}, max_pages=1)
        errs = []
        if res.get("status") != "abstain": errs.append("status=%r" % res.get("status"))
        if res.get("mode") != "page": errs.append("mode=%r" % res.get("mode"))
        if res.get("chunks") or res.get("evidence"):
            errs.append("failure should not deliver content")
        if not res.get("abstain_recommended"): errs.append("no abstain flag")
        if calls["fetch"] != [url]: errs.append("fetch=%r" % calls["fetch"])
        if calls["search"]: errs.append("search called")
        return errs
    case("page_404_abstain", c_404)

    def c_paywall():
        url = "https://example.com/premium"
        res, calls, _ = _run(
            "TLDR of this page: %s" % url, {}, {url: PAYWALL}, max_pages=1)
        errs = []
        if res.get("status") != "abstain": errs.append("status=%r" % res.get("status"))
        if "paywall" not in str(res.get("abstain_reason")):
            errs.append("reason=%r" % res.get("abstain_reason"))
        if res.get("chunks"): errs.append("paywall chunk delivered")
        if calls["fetch"] != [url]: errs.append("fetch=%r" % calls["fetch"])
        return errs
    case("page_paywall_abstain", c_paywall)

    def c_js_empty():
        url = "https://example.com/app"
        res, calls, _ = _run(
            "Give me the TLDR: %s" % url, {}, {url: EMPTY_JS}, max_pages=1)
        errs = []
        if res.get("status") != "abstain": errs.append("status=%r" % res.get("status"))
        if res.get("chunks"): errs.append("empty page has chunks")
        if calls["fetch"] != [url]: errs.append("fetch=%r" % calls["fetch"])
        return errs
    case("page_js_empty_abstain", c_js_empty)

    def c_topic_summary():
        def fake_search(q, _t):
            low = q.lower()
            if "remote work" not in low:
                return []
            if low.startswith("what is"):
                return _hit(REMOTE2_URL, "Remote Work Research Brief")
            return _hit(REMOTE_URL, "Remote Work Guide")
        res, calls, _ = _run(
            "Summarize the key points about remote work.", fake_search,
            {REMOTE_URL: REMOTE, REMOTE2_URL: REMOTE2}, max_pages=2)
        text = _chunk_text(res).lower()
        errs = []
        if res.get("mode") != "summary": errs.append("mode=%r" % res.get("mode"))
        if res.get("status") != "done": errs.append("status=%r" % res.get("status"))
        if not 2 <= len(calls["search"]) <= 3:
            errs.append("search count=%r" % calls["search"])
        if any("summarize" in q.lower() for q in calls["search"]):
            errs.append("instruction not stripped from query: %r" % calls["search"])
        wanted = sorted([REMOTE_URL, REMOTE2_URL])
        if sorted(calls["fetch"]) != wanted:
            errs.append("fetch=%r" % calls["fetch"])
        if sorted(res.get("queries") or []) != sorted(calls["search"]):
            errs.append("queries field=%r" % res.get("queries"))
        for kw in ("commuting", "response-time", "research brief"):
            if kw not in text: errs.append("missing topic content %r" % kw)
        if len(res.get("sources") or []) != 2:
            errs.append("sources=%d" % len(res.get("sources") or []))
        if res.get("answer") != "": errs.append("summary forced short answer")
        return errs
    case("summary_topic_multiquery", c_topic_summary)

    def c_no_url():
        res, calls, _ = _run("Give me the TLDR of this page.", {}, {})
        errs = []
        if res.get("status") != "abstain": errs.append("status=%r" % res.get("status"))
        if "page reference" not in str(res.get("abstain_reason")):
            errs.append("reason=%r" % res.get("abstain_reason"))
        if calls["search"] or calls["fetch"]:
            errs.append("network called without URL: %r" % calls)
        if res.get("chunks"): errs.append("chunks without page")
        return errs
    case("page_ref_without_url", c_no_url)

    def c_long_page():
        paras = ["<p>Paragraph %03d explains a distinct operational practice "
                 "for distributed teams and why it matters in practice.</p>" % i
                 for i in range(1, 321)]
        url = "https://example.com/long"
        html = _page("Long Guide", "<h1>Long Guide</h1>" + "".join(paras))
        res, calls, _ = _run("Summarize this page: %s" % url, {},
                             {url: html}, max_pages=1)
        errs = []
        if len(res.get("chunks") or []) != web_ircot.HANDOFF_CHUNK_LIMIT:
            errs.append("chunks=%d" % len(res.get("chunks") or []))
        if "paragraph 001" not in _chunk_text(res).lower():
            errs.append("lead paragraph missing")
        if calls["fetch"] != [url]: errs.append("fetch=%r" % calls["fetch"])
        return errs
    case("long_page_capped", c_long_page)

    def c_docs_code():
        res, calls, _ = _run(
            "Summarize this install guide: %s" % DOCS_URL,
            {}, {DOCS_URL: DOCS}, max_pages=1)
        text = _chunk_text(res).lower()
        errs = []
        if res.get("status") != "done": errs.append("status=%r" % res.get("status"))
        if "python -m pip install rebar-tools" not in text:
            errs.append("code block lost")
        if "python 3.11" not in text: errs.append("requirement lost")
        return errs
    case("docs_with_code", c_docs_code)

    def c_routing_bfcl():
        names = [
            "Which company developed the drug recognized as the breakthrough of the year in science in 2024?",
            "What is the population of the capital city of the country that hosted the 2024 Summer Olympics?",
            "Who wrote the 2024 Most Influential People article profiling the current premier?",
        ]
        errs = []
        for q in names:
            route, urls_found, summ, _ = web_ircot._route_web_request(q)
            if route != "qa" or urls_found or summ:
                errs.append("%r -> %r" % (q[:30], route))
        return errs
    case("bfcl_qa_routing_unchanged", c_routing_bfcl)

    failed = 0
    lines = []
    for name, errs in checks:
        ok = not errs
        failed += 0 if ok else 1
        lines.append("%-28s %s%s" % (
            name, "PASS" if ok else "FAIL",
            "" if ok else " :: " + "; ".join(errs)))
    print("\n".join(lines))
    print("OOD %d/%d passed" % (len(checks) - failed, len(checks)))
    if args.json:
        import json
        Path(args.json).write_text(json.dumps({
            "total": len(checks), "passed": len(checks) - failed,
            "failed": failed,
            "cases": [{"name": n, "ok": not e, "errors": e}
                      for n, e in checks]}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
