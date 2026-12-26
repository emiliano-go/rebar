"""Integration checks for DOM-aware page chunking."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (ROOT, os.path.join(ROOT, "tool_system")):
    if path not in sys.path:
        sys.path.insert(0, path)

from tool_system import web_fetch  # noqa: E402


class BetterHtmlChunkingTest(unittest.TestCase):
    def test_component_falls_back_when_package_missing(self):
        old = web_fetch._better_chunk_html
        try:
            web_fetch._better_chunk_html = None
            self.assertEqual(web_fetch._chunked_page_text("<p>text</p>"), "")
        finally:
            web_fetch._better_chunk_html = old

    def test_chunks_keep_main_content_and_drop_navigation(self):
        if web_fetch._better_chunk_html is None:
            self.skipTest("betterhtmlchunking is not installed")
        html = (
            "<html><body><nav>Navigation menu</nav>"
            "<main><h1>Page title</h1>"
            "<p>The useful sentence is here.</p></main>"
            "<footer>Footer text</footer></body></html>")
        text = web_fetch._chunked_page_text(html)
        self.assertIn("The useful sentence is here.", text)
        self.assertNotIn("Navigation menu", text)

    def test_page_text_uses_chunker_for_long_html(self):
        old_fetch = web_fetch._fetch_page
        old_chunk = web_fetch._better_chunk_html
        old_cache = web_fetch._PAGE_CACHE.copy()
        old_enabled = web_fetch._page_fetch_enabled
        try:
            html = ("<html><body><main><p>"
                    + ("chunk " * 300)
                    + "Needle sentence.</p></main></body></html>")
            web_fetch._fetch_page = lambda url: html
            web_fetch._better_chunk_html = lambda text, **kw: [
                type("Chunk", (), {"text": "Needle sentence."})()]
            web_fetch._PAGE_CACHE.clear()
            web_fetch._page_fetch_enabled = lambda: True
            got = web_fetch._page_text({
                "url": "https://example.org/page", "snippet": "snippet"})
            self.assertIn("Needle sentence.", got)
        finally:
            web_fetch._fetch_page = old_fetch
            web_fetch._better_chunk_html = old_chunk
            web_fetch._PAGE_CACHE.clear()
            web_fetch._PAGE_CACHE.update(old_cache)
            web_fetch._page_fetch_enabled = old_enabled

    def test_query_selects_the_matching_page_chunk(self):
        url = "https://example.org/two-topics"
        old = web_fetch._PAGE_CHUNKS.get(url)
        try:
            web_fetch._PAGE_CHUNKS[url] = [
                "Cats are small carnivorous mammals.",
                "Dogs are loyal domesticated animals.",
            ]
            units = web_fetch._row_units_for_query(
                {"url": url}, "What are dogs?")
            text = " ".join(unit for _kind, unit in units)
            self.assertIn("Dogs are loyal", text)
            self.assertNotIn("Cats are small", text)
        finally:
            if old is None:
                web_fetch._PAGE_CHUNKS.pop(url, None)
            else:
                web_fetch._PAGE_CHUNKS[url] = old

    def test_chunk_ranking_uses_heading_and_drops_boilerplate(self):
        url = "https://example.org/france"
        old = web_fetch._PAGE_CHUNKS.get(url)
        try:
            web_fetch._PAGE_CHUNKS[url] = [
                {"text": "Cookies help us improve this site. Accept all cookies.",
                 "html": "<p>Cookies help us improve this site. Accept all cookies.</p>"},
                {"text": "The capital of France is Paris.",
                 "html": "<h1>France</h1><p>The capital of France is Paris.</p>"},
            ]
            units = web_fetch._row_units_for_query(
                {"url": url}, "What is the capital of France?")
            text = " ".join(unit for _kind, unit in units)
            self.assertIn("capital of France is Paris", text)
            self.assertNotIn("Cookies help us", text)
        finally:
            if old is None:
                web_fetch._PAGE_CHUNKS.pop(url, None)
            else:
                web_fetch._PAGE_CHUNKS[url] = old

    def test_table_chunk_extracts_rows(self):
        units = web_fetch._chunk_units({
            "text": "Year | Winner\n2020 | Team A",
            "html": ("<table><tr><th>Year</th><th>Winner</th></tr>"
                     "<tr><td>2020</td><td>Team A</td></tr></table>"),
        })
        rows = [text for kind, text in units if kind == "table"]
        self.assertIn("Year | Winner", rows)
        self.assertIn("2020 | Team A", rows)

    def test_code_chunk_extracts_preformatted_text(self):
        units = web_fetch._chunk_units({
            "text": "Install it with pip.",
            "html": ("<p>Install it with pip.</p>"
                     "<pre>pip install rebar</pre>"),
        })
        self.assertIn(("code", "pip install rebar"), units)

    def test_page_text_prefers_clean_chunks_over_longer_noisy_html(self):
        old_fetch = web_fetch._fetch_page
        old_chunk = web_fetch._better_chunk_html
        old_cache = web_fetch._PAGE_CACHE.copy()
        old_chunks = web_fetch._PAGE_CHUNKS.copy()
        old_enabled = web_fetch._page_fetch_enabled
        try:
            clean = ("The useful answer is in the main article. " * 8).strip()
            html = ("<html><body><nav>Navigation menu junk</nav><main><p>"
                    + clean + "</p></main><footer>Footer junk</footer></body></html>")
            web_fetch._fetch_page = lambda url: html
            web_fetch._better_chunk_html = lambda text, **kw: [
                type("Chunk", (), {"text": clean})()]
            web_fetch._PAGE_CACHE.clear()
            web_fetch._PAGE_CHUNKS.clear()
            web_fetch._page_fetch_enabled = lambda: True
            got = web_fetch._page_text({
                "url": "https://example.org/clean", "snippet": "snippet"})
            self.assertIn("useful answer is in the main article", got)
            self.assertNotIn("Navigation menu", got)
            self.assertNotIn("Footer junk", got)
        finally:
            web_fetch._fetch_page = old_fetch
            web_fetch._better_chunk_html = old_chunk
            web_fetch._PAGE_CACHE.clear()
            web_fetch._PAGE_CACHE.update(old_cache)
            web_fetch._PAGE_CHUNKS.clear()
            web_fetch._PAGE_CHUNKS.update(old_chunks)
            web_fetch._page_fetch_enabled = old_enabled


class LegacyTextPathDefaultTest(unittest.TestCase):
    """Installing betterhtmlchunking must not change the default text path."""

    def test_default_text_path_ignores_betterhtmlchunking(self):
        from organ import web_research
        old = os.environ.pop("REBAR_WEB_BHC_TEXT", None)
        try:
            html = ("<html><body><nav>Navigation menu</nav>"
                    "<main><p>The useful sentence is here.</p></main>"
                    "<footer>Footer text</footer></body></html>")
            self.assertEqual(web_research.clean_html_chunks(html), [])
            text = web_research.clean_html_to_text(html)
            self.assertIn("The useful sentence is here.", text)
            self.assertNotIn("Navigation menu", text)
        finally:
            if old is not None:
                os.environ["REBAR_WEB_BHC_TEXT"] = old

    def test_opt_in_text_path_uses_dom_chunks(self):
        if web_fetch._better_chunk_html is None:
            self.skipTest("betterhtmlchunking is not installed")
        from organ import web_research
        old = os.environ.get("REBAR_WEB_BHC_TEXT")
        os.environ["REBAR_WEB_BHC_TEXT"] = "1"
        try:
            html = ("<html><body><main><p>The useful sentence is here.</p>"
                    "</main></body></html>")
            self.assertTrue(web_research.clean_html_chunks(html))
        finally:
            if old is None:
                os.environ.pop("REBAR_WEB_BHC_TEXT", None)
            else:
                os.environ["REBAR_WEB_BHC_TEXT"] = old


if __name__ == "__main__":
    unittest.main()
