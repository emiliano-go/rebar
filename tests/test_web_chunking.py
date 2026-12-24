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


if __name__ == "__main__":
    unittest.main()
