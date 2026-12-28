"""Unit tests for multi-page grounded web research, follow-ups, and archive saving.

All HTTP / SearXNG calls are mocked so the suite is fast, deterministic, and
100% offline-safe.
"""
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

# Keep unit tests fast and deterministic without loading heavy GPU checkpoints
os.environ["REBAR_WEB_RESEARCH_DISABLE_CQ3"] = "1"
os.environ["REBAR_WEB_RESEARCH_DISABLE_POINTER_COPY"] = "1"

from organ import web_find, web_research


MOCK_PAGES = {
    "https://example.org/rust-memory": """
    <html>
      <head>
        <style>body { color: red; }</style>
        <script>console.log('tracking pixel');</script>
      </head>
      <body>
        <nav><a href="/">Home</a><a href="/about">About</a></nav>
        <main>
          <p>Skip to main content</p>
          <p>Rust enforces memory safety at compile time through its ownership and borrow checker system.</p>
          <p>Because references are checked statically, Rust eliminates data races and null pointer dereferences without needing a runtime garbage collector.</p>
          <p>Published 2025-02-14.</p>
        </main>
        <footer>All rights reserved 2025. Privacy Policy.</footer>
      </body>
    </html>
    """,
    "https://example.com/rust-bench": """
    <html>
      <body>
        <header>Sign in | Subscribe</header>
        <article>
          <p>In 2025 benchmarks, Rust matched C++ throughput while using 30 percent less memory than JVM services.</p>
          <p>Zero-cost abstractions allow high-level iterators to compile down to tight machine loops with predictable latency.</p>
          <p>Async runtimes such as Tokio enable high-concurrency network servers with low tail latency.</p>
        </article>
        <footer>Cookie policy</footer>
      </body>
    </html>
    """,
    "https://example.net/rust-survey": """
    <html>
      <body>
        <p>The 2023 developer survey found that 68 percent of teams adopted Rust for reliability and systems performance.</p>
        <p>Teams reported a steeper initial learning curve around lifetimes, followed by fewer production memory bugs.</p>
      </body>
    </html>
    """,
}


_TITLES = {
    "https://example.org/rust-memory": "Rust Memory Safety Overview",
    "https://example.com/rust-bench": "Rust Performance Benchmarks 2025",
    "https://example.net/rust-survey": "Rust Adoption Survey 2023",
}


def _seed(user: str) -> None:
    """The pages a finished answer leaves behind for follow-ups."""
    pages = []
    for index, (url, title) in enumerate(_TITLES.items(), start=1):
        text = web_research.clean_html_to_text(MOCK_PAGES[url])
        pages.append(web_research.FetchedPage(index=index, title=title, url=url, text=text,
                                              chunks=web_research.chunk_page_text(text)))
    web_research._SESSION_WEB_CACHE[user] = web_research.ResearchSessionEntry(
        query="Rust memory safety", pages=pages, markdown="")


class TestWebResearch(unittest.TestCase):
    def setUp(self):
        web_research.clear_session_cache()

    def tearDown(self):
        web_research.clear_session_cache()

    def test_html_stripping_removes_scripts_styles_nav_footer(self):
        cleaned = web_research.clean_html_to_text(
            MOCK_PAGES["https://example.org/rust-memory"]
        )
        self.assertNotIn("tracking pixel", cleaned)
        self.assertNotIn("color: red", cleaned)
        self.assertNotIn("All rights reserved", cleaned)
        self.assertNotIn("Skip to main content", cleaned)
        self.assertIn("ownership and borrow checker", cleaned)
        self.assertIn("eliminates data races", cleaned)

    def test_followups_summarize_compare_and_what_did_say(self):
        _seed("bob")

        # 1. summarize #1
        r_sum = web_research.handle_web_followup("summarize #1", user="bob")
        self.assertIsNotNone(r_sum)
        self.assertEqual(r_sum["status"], "done")
        self.assertEqual(r_sum["tool"], "research")
        self.assertIn("Rust Memory Safety Overview", r_sum["value"])
        self.assertIn("[1]", r_sum["value"])

        # 2. compare #1 and #2
        r_cmp = web_research.handle_web_followup("compare #1 and #2", user="bob")
        self.assertIsNotNone(r_cmp)
        self.assertEqual(r_cmp["status"], "done")
        self.assertIn("Comparison:", r_cmp["value"])
        self.assertIn("[1] Rust Memory Safety Overview", r_cmp["value"])
        self.assertIn("[2] Rust Performance Benchmarks 2025", r_cmp["value"])

        # 3. what did #2 say about Tokio?
        r_ask = web_research.handle_web_followup("what did #2 say about Tokio?", user="bob")
        self.assertIsNotNone(r_ask)
        self.assertEqual(r_ask["status"], "done")
        self.assertIn("Tokio", r_ask["value"])
        self.assertIn("[2]", r_ask["value"])

        # 4. Out-of-range source index abstains cleanly
        r_oob = web_research.handle_web_followup("summarize #9", user="bob")
        self.assertIsNotNone(r_oob)
        self.assertEqual(r_oob["status"], "abstain")

    def test_save_web_result_to_archive_persists_md_and_ingests(self):
        _seed("carol")

        ingested_paths = []

        class _FakeRustOrgan:
            def ingest(self, paths):
                ingested_paths.extend(paths)

        with tempfile.TemporaryDirectory() as tmpdir:
            ctl = SimpleNamespace(
                data=tmpdir,
                user="carol",
                docs={"rust": _FakeRustOrgan()},
            )
            res = web_research.save_web_result_to_archive(1, ctl, user="carol")
            self.assertEqual(res["status"], "done")
            self.assertEqual(res["tool"], "research")
            self.assertTrue(res["ingested"])
            self.assertTrue(os.path.isfile(res["path"]))
            self.assertEqual(ingested_paths, [res["path"]])

            with open(res["path"], "r", encoding="utf-8") as fh:
                saved = fh.read()
            self.assertIn("# Rust Memory Safety Overview", saved)
            self.assertIn("https://example.org/rust-memory", saved)
            self.assertIn("borrow checker", saved)

    def test_routing_and_unreachable_search(self):
        ctl = SimpleNamespace(user="dave", data=None)

        # no engine answers: the reply says so
        with mock.patch("organ.web_find.search_all",
                        side_effect=web_find.Unreachable("no search engine answered")):
            r_off = web_research.try_route_web_research(ctl, "deep search quantum computing")
            self.assertIsNotNone(r_off)
            self.assertEqual(r_off["status"], "abstain")
            self.assertEqual(r_off["reason"], "web_unreachable")

        # Unrelated query returns None so normal routing proceeds
        self.assertIsNone(web_research.try_route_web_research(ctl, "what time is it?"))

    def test_api_core_renders_research_markdown(self):
        # Verify tool_system/api_core.py renders tool=="research" as clean Markdown
        import sys
        ts_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "tool_system")
        )
        if ts_dir not in sys.path:
            sys.path.insert(0, ts_dir)
        from tool_system import api_core

        sample = {
            "status": "done",
            "tool": "research",
            "value": "Lead answer [1]\n\n**Sources**\n[1] Title — https://example.org",
        }
        rendered = api_core._render_core(sample)
        # the reply voice adds a lead; the value itself is untouched
        self.assertTrue(rendered.endswith("\n\n" + sample["value"]), rendered)


if __name__ == "__main__":
    unittest.main()
