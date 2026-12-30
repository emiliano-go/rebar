"""Unit and HTTP integration tests for `organ/cq_core_backend.py` and `tool_system/api_cq.py`."""
from __future__ import annotations

import http.client
import json
import os
import re
import sys
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_SYSTEM = REPO_ROOT / "tool_system"
for p in (str(REPO_ROOT), str(TOOL_SYSTEM)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("REBAR_ALLOW_ANONYMOUS", "1")

from organ.cq_core_backend import (  # noqa: E402
    HF_MODERNBERT_CLS_ID,
    HF_MODERNBERT_SEP_ID,
    HfTokenizerAdapter,
    load_default_cq_backend,
)
from organ.non_generative_pipeline import (  # noqa: E402
    CopyGroundingVerifier,
    EvidenceSpan,
    ExtractiveSentenceSpanExtractor,
    LexicalReranker,
    NonGenerativePipeline,
)
import api_cq  # noqa: E402
import rebar_api  # noqa: E402

try:
    import tokenizers as _hf_tokenizers  # noqa: F401

    HAS_HF_TOKENIZERS = True
except ImportError:
    HAS_HF_TOKENIZERS = False

MODERNBERT_TOK_PATH = REPO_ROOT / ".cache" / "modernbert-base" / "tokenizer.json"
MODERNBERT_CQ3_PATH = REPO_ROOT / "models" / "modernbert_4head" / "modernbert_4head_cq3.rbcq"


class TestCqCoreBackend(unittest.TestCase):
    @unittest.skipUnless(
        HAS_HF_TOKENIZERS and MODERNBERT_TOK_PATH.exists(),
        "requires `tokenizers` package and .cache/modernbert-base/tokenizer.json",
    )
    def test_hf_tokenizer_adapter_offsets_and_special_ids(self):
        tok = HfTokenizerAdapter(MODERNBERT_TOK_PATH)
        self.assertEqual(tok.cls_id, HF_MODERNBERT_CLS_ID)
        self.assertEqual(tok.sep_id, HF_MODERNBERT_SEP_ID)

        query = "What port does the server use?"
        context = "The API server listens on port 8791 by default."
        ids, offsets, ctx_start = tok.encode_pair(query, context, max_len=128)

        self.assertEqual(ids[0], HF_MODERNBERT_CLS_ID)
        self.assertEqual(ids[ctx_start - 1], HF_MODERNBERT_SEP_ID)
        self.assertEqual(ids[-1], HF_MODERNBERT_SEP_ID)
        self.assertEqual(offsets[0], (-1, -1))
        self.assertEqual(offsets[ctx_start - 1], (-1, -1))
        self.assertEqual(offsets[-1], (-1, -1))

        # Every context token offset maps cleanly into `context`.
        ctx_slices = [context[s:e] for (s, e) in offsets[ctx_start:-1] if s >= 0 and e > s]
        self.assertIn("8791", "".join(ctx_slices))

        tool_ids = tok.encode_tool_input("search the web", max_len=64)
        self.assertEqual(tool_ids[0], HF_MODERNBERT_CLS_ID)
        self.assertEqual(tool_ids[-1], HF_MODERNBERT_SEP_ID)
        self.assertGreater(len(tool_ids), 2)

    @unittest.skipUnless(
        HAS_HF_TOKENIZERS and MODERNBERT_TOK_PATH.exists(),
        "requires `tokenizers` package and .cache/modernbert-base/tokenizer.json",
    )
    def test_hf_encode_pair_reserves_budget_for_hypothesis(self):
        tok = HfTokenizerAdapter(MODERNBERT_TOK_PATH)
        premise = "The API server listens on port 8791. " * 200
        hypothesis = "The server uses port 8791."
        max_len = 128
        ids, offsets, ctx_start = tok.encode_pair(
            premise, hypothesis, max_len=max_len)

        self.assertLessEqual(len(ids), max_len)
        hyp_ids, hyp_offsets = tok.encode_with_offsets(hypothesis)
        n_hyp = len(ids) - ctx_start - 1
        self.assertGreater(n_hyp, 0, "hypothesis was truncated away")
        self.assertEqual(ids[ctx_start:-1], hyp_ids[:n_hyp])
        self.assertEqual(offsets[ctx_start:-1], hyp_offsets[:n_hyp])
        # Hypothesis offsets index the hypothesis, not the premise.
        for start, end in offsets[ctx_start:-1]:
            self.assertGreaterEqual(start, 0)
            self.assertGreater(end, start)
            self.assertTrue(hypothesis[start:end])
        # Premise offsets are masked: they index a different text.
        self.assertTrue(all(o == (-1, -1) for o in offsets[:ctx_start]))
        self.assertEqual(offsets[-1], (-1, -1))

    @unittest.skipUnless(
        HAS_HF_TOKENIZERS and MODERNBERT_TOK_PATH.exists(),
        "requires `tokenizers` package and .cache/modernbert-base/tokenizer.json",
    )
    def test_hf_encode_pair_matches_manual_encoding_when_it_fits(self):
        tok = HfTokenizerAdapter(MODERNBERT_TOK_PATH)
        text_a = "first short text"
        text_b = "second short text"
        ids, offsets, ctx_start = tok.encode_pair(text_a, text_b, max_len=64)

        a_ids, _ = tok.encode_with_offsets(text_a)
        b_ids, b_offsets = tok.encode_with_offsets(text_b)
        self.assertEqual(ids, [tok.cls_id, *a_ids, tok.sep_id, *b_ids, tok.sep_id])
        self.assertEqual(ctx_start, 1 + len(a_ids) + 1)
        self.assertEqual(offsets[ctx_start:-1], b_offsets)

    def test_load_default_cq_backend_env_disable_and_missing(self):
        old = os.environ.get("REBAR_CQ_MODEL")
        try:
            os.environ["REBAR_CQ_MODEL"] = "none"
            self.assertIsNone(load_default_cq_backend())

            os.environ["REBAR_CQ_MODEL"] = "/nonexistent/does_not_exist.rbcq"
            with self.assertRaises(FileNotFoundError):
                load_default_cq_backend()
        finally:
            if old is None:
                os.environ.pop("REBAR_CQ_MODEL", None)
            else:
                os.environ["REBAR_CQ_MODEL"] = old

    def test_load_default_cq_backend_real_model(self):
        old = os.environ.pop("REBAR_CQ_MODEL", None)
        backend = None
        try:
            backend = load_default_cq_backend()
            if backend is None:
                self.skipTest("no .rbcq model or librebar_decoder.so available")
            info = backend.info()
            self.assertTrue(info["zero_pytorch"])
            self.assertGreater(info["size_mb"], 0.0)
            self.assertGreater(info["threads"], 0)
            if HAS_HF_TOKENIZERS and MODERNBERT_CQ3_PATH.exists():
                self.assertEqual(info["architecture"], "modernbert_4head_cq3")
                self.assertAlmostEqual(info["size_mb"], 64.77, delta=0.5)

            # Rerank
            spans = [
                EvidenceSpan(span_id="s1", source="docs.md", text="The HTTP server binds to port 8791.", line_start=10, line_end=10),
                EvidenceSpan(span_id="s2", source="misc.md", text="Bananas grow in tropical climates.", line_start=1, line_end=1),
            ]
            ranked = backend.rerank("What port does the HTTP server bind to?", spans, top_k=2)
            self.assertEqual(len(ranked), 2)
            self.assertEqual(ranked[0].span.span_id, "s1")

            # NLI
            p_ent, p_con, p_ins = backend.verify_nli(
                "The HTTP server binds to port 8791.",
                "The server uses port 8791.",
            )
            self.assertAlmostEqual(p_ent + p_con + p_ins, 1.0, places=3)

            # Tool route
            best_idx, scores = backend.route_tool(
                "search the web for python documentation",
                ["search the internet for web pages and articles", "read a local file from disk"],
            )
            self.assertEqual(best_idx, 0)
            self.assertEqual(len(scores), 2)
        finally:
            if backend is not None:
                backend.close()
            if old is not None:
                os.environ["REBAR_CQ_MODEL"] = old


class TestHfPairBudget(unittest.TestCase):
    """Pure budget-split tests; no tokenizer files or model needed."""

    def test_split_pair_budget_keeps_both_sides(self):
        split = HfTokenizerAdapter._split_pair_budget
        # Long premise, short hypothesis: hypothesis is fully kept.
        self.assertEqual(split(1000, 50, 509), (459, 50))
        # Short premise, long hypothesis: premise is kept, remainder goes to b.
        self.assertEqual(split(10, 1000, 509), (10, 499))
        # Both long: balanced split, no token wasted.
        self.assertEqual(split(1000, 1000, 509), (255, 254))
        self.assertEqual(sum(split(1000, 1000, 509)), 509)
        # Empty sides and degenerate budgets.
        self.assertEqual(split(0, 10, 5), (0, 5))
        self.assertEqual(split(10, 0, 5), (5, 0))
        self.assertEqual(split(1, 1, 1), (0, 1))
        self.assertEqual(split(1, 1, 0), (0, 0))
        self.assertEqual(split(3, 4, 2), (1, 1))


class FakeCqBackend:
    """A stand-in for the loaded CQ model, with the methods the routes call.

    Ranking, extraction and grounding are the code-only components of the
    pipeline; the NLI and tool scores are simple rules that the tests can read.
    """

    architecture = "fake_cq"
    rbcq_path = "fake.rbcq"
    size_mb = 0.0
    threads = 1

    def __init__(self):
        self._rank = LexicalReranker()
        self._extract = ExtractiveSentenceSpanExtractor()
        self._verify = CopyGroundingVerifier()

    def info(self):
        return {"path": self.rbcq_path, "size_mb": 0.0, "architecture": self.architecture,
                "threads": 1, "zero_pytorch": True}

    def rerank(self, query, spans, top_k=5):
        return self._rank.rerank(query, spans, top_k=top_k)

    def extract_candidates(self, query, ranked):
        return self._extract.extract_candidates(query, ranked)

    def extract(self, query, ranked):
        return self._extract.extract(query, ranked)

    def verify(self, query, candidate, ranked):
        return self._verify.verify(query, candidate, ranked)

    def verify_nli(self, evidence, claim):
        claim_nums = set(re.findall(r"\d+", claim))
        if claim_nums and not claim_nums <= set(re.findall(r"\d+", evidence)):
            return 0.08, 0.80, 0.12
        if claim.strip().lower() in evidence.strip().lower():
            return 0.90, 0.03, 0.07
        return 0.40, 0.10, 0.50

    def route_tool(self, query, descriptions):
        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        scores = []
        for text in descriptions:
            d = set(re.findall(r"[a-z0-9]+", text.lower()))
            scores.append(len(q & d) / max(1.0, (len(q) * len(d)) ** 0.5))
        return max(range(len(scores)), key=lambda i: scores[i]), scores


MODEL_UNAVAILABLE = {"error": {"message": api_cq.MODEL_MISSING, "type": "model_unavailable"}}


class TestApiCqUnit(unittest.TestCase):
    def test_capabilities_without_model_names_nothing_invented(self):
        cap = api_cq.build_capabilities_payload(None)
        self.assertFalse(cap["loaded"])
        self.assertTrue(cap["zero_pytorch"])
        self.assertIsNone(cap["engine"])
        self.assertIsNone(cap["architecture"])
        self.assertEqual(cap["supported_flows"], [])

    def test_answer_routes_say_503_without_model(self):
        spans = [{"span_id": "s1", "source": "a.md", "text": "The port is 8791."}]
        cases = [
            (api_cq.run_cq_ask, {"query": "What port?", "spans": spans}),
            (api_cq.run_cq_rerank, {"query": "port", "spans": spans}),
            (api_cq.run_cq_verify, {"evidence": "port 8791", "claim": "port 8791"}),
            (api_cq.run_cq_route_tool, {"query": "read", "tools": [{"name": "read_file"}]}),
        ]
        for run, body in cases:
            status, payload = run(body, None)
            self.assertEqual(status, 503, run.__name__)
            self.assertEqual(payload, MODEL_UNAVAILABLE, run.__name__)

    def test_validation_still_400_without_model(self):
        status, payload = api_cq.run_cq_ask({"query": ""}, None)
        self.assertEqual(status, 400)
        status, payload = api_cq.run_cq_verify({"evidence": 1, "claim": "x"}, None)
        self.assertEqual(status, 400)
        status, payload = api_cq.run_cq_route_tool({"query": "x", "tools": []}, None)
        self.assertEqual(status, 400)

    def test_ask_answered_and_abstained(self):
        status, card = api_cq.run_cq_ask(
            {
                "query": "What port does the server listen on?",
                "spans": [
                    {
                        "span_id": "s1",
                        "source": "config.md",
                        "text": "The server listens on port 8791 by default.",
                        "line_start": 4,
                        "line_end": 4,
                    },
                    {
                        "span_id": "s2",
                        "source": "notes.md",
                        "text": "Unrelated gardening notes about tomatoes.",
                        "line_start": 1,
                        "line_end": 1,
                    },
                ],
                "top_k": 2,
            },
            backend=FakeCqBackend(),
        )
        self.assertEqual(status, 200)
        self.assertTrue(card["answered"])
        self.assertIn("8791", card["answer"])
        self.assertEqual(card["quote"], card["answer"])
        self.assertEqual(card["engine"], "cq_core")
        self.assertEqual(card["verdict"]["accepted"], True)
        self.assertEqual(card["verdict"]["label"], "entails")
        self.assertEqual(card["abstain_reason"], None)
        self.assertEqual(card["next_actions"], [])
        self.assertEqual(len(card["citations"]), 1)
        self.assertEqual(card["citations"][0]["span_id"], "s1")
        self.assertEqual(card["citations"][0]["line_start"], 4)
        self.assertIn("rerank", card["stage_ms"])

        # Empty spans -> abstain with helpful next_actions
        status2, card2 = api_cq.run_cq_ask({"query": "Who won the 2099 cup?"}, backend=FakeCqBackend())
        self.assertEqual(status2, 200)
        self.assertFalse(card2["answered"])
        self.assertIsNone(card2["answer"])
        self.assertIsNone(card2["quote"])
        self.assertEqual(card2["abstain_reason"], "no_evidence")
        actions = {a["action"] for a in card2["next_actions"]}
        self.assertTrue({"web_search", "inspect_workspace", "handoff_llm"}.issubset(actions))

    def test_verify_cases(self):
        s1, r1 = api_cq.run_cq_verify(
            {"evidence": "Rebar listens on port 8791.", "claim": "port 8791"},
            backend=FakeCqBackend(),
        )
        self.assertEqual(s1, 200)
        self.assertEqual(r1["label"], "entails")
        self.assertGreater(r1["probs"]["entails"], r1["probs"]["contradicts"])

        s2, r2 = api_cq.run_cq_verify(
            {"evidence": "Rebar listens on port 8791.", "claim": "Rebar listens on port 9999."},
            backend=FakeCqBackend(),
        )
        self.assertEqual(s2, 200)
        self.assertEqual(r2["label"], "contradicts")

    def test_route_tool_picks_best_description(self):
        status, res = api_cq.run_cq_route_tool(
            {
                "query": "read file contents from disk",
                "tools": [
                    {"name": "web_search", "description": "search the internet"},
                    {"name": "read_file", "description": "read file contents from local disk"},
                ],
            },
            backend=FakeCqBackend(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(res["selected_tool"], "read_file")
        self.assertEqual(len(res["scores"]), 2)
        self.assertIn("latency_ms", res)


class TestApiCqHttpIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_allow_anon = rebar_api.ALLOW_ANONYMOUS
        cls._orig_api_key = rebar_api.API_KEY
        cls._orig_api_keys = rebar_api.API_KEYS
        rebar_api.ALLOW_ANONYMOUS = True
        rebar_api.API_KEY = ""
        rebar_api.API_KEYS = {}

        cls.server = rebar_api.ThreadingHTTPServer(("127.0.0.1", 0), rebar_api.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        rebar_api.ALLOW_ANONYMOUS = cls._orig_allow_anon
        rebar_api.API_KEY = cls._orig_api_key
        rebar_api.API_KEYS = cls._orig_api_keys
        api_cq.reset_cq_backend()

    def setUp(self):
        # The contract tests answer through a fake model; the real Rust CQ backend
        # is exercised by test_http_real_cq_backend_end_to_end, and the no-model
        # 503 answers by test_http_routes_503_without_model.
        api_cq.set_cq_backend(FakeCqBackend())

    def test_http_routes_503_without_model(self):
        api_cq.set_cq_backend(None)
        spans = [{"span_id": "s1", "source": "a.md", "text": "The port is 8791."}]
        routes = [
            ("/v1/rebar/ask", {"query": "What port?", "spans": spans}),
            ("/v1/rebar/rerank", {"query": "port", "spans": spans}),
            ("/v1/rebar/verify", {"evidence": "port 8791", "claim": "port 8791"}),
            ("/v1/rebar/route-tool", {"query": "read", "tools": [{"name": "read_file"}]}),
        ]
        for path, body in routes:
            code, data = self._request("POST", path, body)
            self.assertEqual(code, 503, path)
            self.assertEqual(data["error"]["type"], "model_unavailable", path)
            self.assertEqual(data["error"]["message"], api_cq.MODEL_MISSING, path)
        code, data = self._request("GET", "/v1/rebar/capabilities")
        self.assertEqual(code, 200)
        self.assertFalse(data["loaded"])
        self.assertIsNone(data["engine"])
        self.assertIsNone(data["architecture"])

    def _request(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        hdrs = dict(headers or {})
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        try:
            conn.request(method, path, body=raw, headers=hdrs)
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status, data
        finally:
            conn.close()

    def test_http_capabilities(self):
        code, data = self._request("GET", "/v1/rebar/capabilities")
        self.assertEqual(code, 200)
        self.assertTrue(data["zero_pytorch"])
        self.assertIn("architecture", data)
        self.assertIn("threads", data)
        self.assertIn("size_mb", data)
        self.assertIn("path", data)
        self.assertEqual(
            data["supported_flows"],
            ["semantic_rerank", "verbatim_span", "nli_verify", "tool_route", "copy_grounded_ask"],
        )

    def test_http_ask_answered_and_abstained_and_validation(self):
        code, data = self._request(
            "POST",
            "/v1/rebar/ask",
            {
                "query": "Where are backups stored?",
                "spans": [
                    {
                        "span_id": "b1",
                        "source": "ops.md",
                        "text": "Nightly backups are stored in /var/backups/rebar.",
                        "line_start": 12,
                        "line_end": 12,
                    }
                ],
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(data["answered"])
        self.assertIn("/var/backups/rebar", data["answer"])
        self.assertEqual(data["quote"], data["answer"])
        self.assertEqual(data["citations"][0]["source"], "ops.md")
        self.assertEqual(data["citations"][0]["line_start"], 12)
        self.assertEqual(data["verdict"]["accepted"], True)

        code2, data2 = self._request("POST", "/v1/rebar/ask", {"query": "Unanswerable question"})
        self.assertEqual(code2, 200)
        self.assertFalse(data2["answered"])
        self.assertGreaterEqual(len(data2["next_actions"]), 3)

        code3, err3 = self._request("POST", "/v1/rebar/ask", {"query": ""})
        self.assertEqual(code3, 400)
        self.assertIn("error", err3)

    def test_http_rerank(self):
        code, data = self._request(
            "POST",
            "/v1/rebar/rerank",
            {
                "query": "python virtual environment setup",
                "spans": [
                    {"span_id": "a", "source": "a.md", "text": "Gardening tips for spring."},
                    {"span_id": "b", "source": "b.md", "text": "Run python -m venv .venv to set up a virtual environment."},
                ],
                "top_k": 2,
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(len(data["spans"]), 2)
        self.assertEqual(data["spans"][0]["span_id"], "b")
        self.assertIn("latency_ms", data)

    def test_http_verify_nli_and_legacy_receipt_compat(self):
        code, data = self._request(
            "POST",
            "/v1/rebar/verify",
            {"evidence": "The timeout is 30 seconds.", "claim": "30 seconds"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(data["label"], "entails")
        self.assertEqual(set(data["probs"].keys()), {"entails", "contradicts", "insufficient"})
        self.assertIn("latency_ms", data)

        # Legacy receipt verification must remain intact
        code_legacy, data_legacy = self._request(
            "POST",
            "/v1/rebar/verify",
            {"receipt": {"id": "r1"}},
        )
        self.assertEqual(code_legacy, 200)
        self.assertNotIn("probs", data_legacy)

    def test_http_route_tool(self):
        code, data = self._request(
            "POST",
            "/v1/rebar/route-tool",
            {
                "query": "search web for weather forecast",
                "tools": [
                    {"name": "shell_exec", "description": "execute bash commands"},
                    {"name": "web_search", "description": "search the web for live information"},
                ],
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(data["selected_tool"], "web_search")
        self.assertEqual(len(data["scores"]), 2)
        self.assertIn("latency_ms", data)

        code_bad, err_bad = self._request(
            "POST",
            "/v1/rebar/route-tool",
            {"query": "hello", "tools": []},
        )
        self.assertEqual(code_bad, 400)
        self.assertIn("error", err_bad)

    def test_http_auth_gate(self):
        rebar_api.API_KEY = "cq-test-secret"
        rebar_api.ALLOW_ANONYMOUS = False
        try:
            code_unauth, _ = self._request("GET", "/v1/rebar/capabilities")
            self.assertEqual(code_unauth, 401)

            code_ok, data_ok = self._request(
                "GET",
                "/v1/rebar/capabilities",
                headers={"Authorization": "Bearer cq-test-secret"},
            )
            self.assertEqual(code_ok, 200)
            self.assertTrue(data_ok["zero_pytorch"])
        finally:
            rebar_api.API_KEY = ""
            rebar_api.ALLOW_ANONYMOUS = True

    def test_http_real_cq_backend_end_to_end(self):
        old = os.environ.pop("REBAR_CQ_MODEL", None)
        backend = None
        try:
            backend = load_default_cq_backend()
            if backend is None:
                self.skipTest("no .rbcq model or librebar_decoder.so available")
            api_cq.set_cq_backend(backend)

            code_cap, cap = self._request("GET", "/v1/rebar/capabilities")
            self.assertEqual(code_cap, 200)
            self.assertTrue(cap["loaded"])
            self.assertEqual(cap["engine"], "cq_core")
            self.assertTrue(cap["zero_pytorch"])

            code_rr, rr = self._request(
                "POST",
                "/v1/rebar/rerank",
                {
                    "query": "What port does the server listen on?",
                    "spans": [
                        {"span_id": "s1", "source": "srv.md", "text": "The server listens on port 8080 by default."},
                        {"span_id": "s2", "source": "fruit.md", "text": "Oranges are citrus fruits rich in vitamin C."},
                    ],
                },
            )
            self.assertEqual(code_rr, 200)
            self.assertEqual(rr["engine"], "cq_core")
            self.assertEqual(len(rr["spans"]), 2)
            self.assertGreaterEqual(rr["spans"][0]["score"], rr["spans"][1]["score"])
            self.assertGreaterEqual(rr["latency_ms"], 0.0)
            if HAS_HF_TOKENIZERS and MODERNBERT_CQ3_PATH.exists():
                self.assertEqual(rr["spans"][0]["span_id"], "s1")

            code_nli, nli = self._request(
                "POST",
                "/v1/rebar/verify",
                {
                    "evidence": "The server listens on port 8080 by default.",
                    "claim": "The server uses port 8080.",
                },
            )
            self.assertEqual(code_nli, 200)
            self.assertEqual(nli["engine"], "cq_core")
            self.assertIn(nli["label"], ("entails", "contradicts", "insufficient"))

            code_rt, rt = self._request(
                "POST",
                "/v1/rebar/route-tool",
                {
                    "query": "search web for python asyncio tutorial",
                    "tools": [
                        {"name": "web_search", "description": "search the internet for web pages"},
                        {"name": "read_file", "description": "read a local file from disk"},
                    ],
                },
            )
            self.assertEqual(code_rt, 200)
            self.assertEqual(rt["engine"], "cq_core")
            self.assertEqual(rt["selected_tool"], "web_search")

            code_ask, ask = self._request(
                "POST",
                "/v1/rebar/ask",
                {
                    "query": "What port does the server listen on?",
                    "spans": [
                        {
                            "span_id": "s1",
                            "source": "srv.md",
                            "text": "The server listens on port 8080 by default.",
                            "line_start": 1,
                            "line_end": 1,
                        }
                    ],
                },
            )
            self.assertEqual(code_ask, 200)
            self.assertEqual(ask["engine"], "cq_core")
            self.assertIn("verdict", ask)
            self.assertIn("stage_ms", ask)
            if HAS_HF_TOKENIZERS and MODERNBERT_CQ3_PATH.exists():
                self.assertTrue(ask["answered"])
                self.assertIn("8080", ask["answer"])
        finally:
            api_cq.set_cq_backend(None)
            if backend is not None:
                backend.close()
            if old is not None:
                os.environ["REBAR_CQ_MODEL"] = old


class TestCqGroundedVerificationAndLatency(unittest.TestCase):
    """Dedicated regression tests for CE-1..CE-5, CC-1..CC-2, and 22-chunk latency."""

    @classmethod
    def setUpClass(cls):
        cls._old_env = os.environ.pop("REBAR_CQ_MODEL", None)
        cls.backend = load_default_cq_backend()

    @classmethod
    def tearDownClass(cls):
        api_cq.reset_cq_backend()
        if cls.backend is not None:
            cls.backend.close()
        if cls._old_env is not None:
            os.environ["REBAR_CQ_MODEL"] = cls._old_env

    def test_ce1_conflicting_numeric_spans_abstain_with_conflicts(self):
        if self.backend is None:
            self.skipTest("no .rbcq model or librebar_decoder.so available")
        code, res = api_cq.run_cq_ask(
            {
                "query": "How much is Invoice #402?",
                "spans": [
                    {"span_id": "s1", "source": "ledger_a.txt", "text": "Invoice #402 total is $185.00."},
                    {"span_id": "s2", "source": "ledger_b.txt", "text": "Invoice #402 total is $210.00."},
                ],
            },
            self.backend,
        )
        self.assertEqual(code, 200)
        self.assertFalse(res["answered"])
        self.assertIsNone(res["answer"])
        self.assertEqual(res["abstain_reason"], "conflicting_evidence")
        self.assertGreaterEqual(len(res["citations"]), 2)
        self.assertIn("conflicts", res)
        self.assertEqual(len(res["conflicts"]), 2)

    def test_ce2_and_cc1_and_cc2_negation_polarity_in_ask(self):
        if self.backend is None:
            self.skipTest("no .rbcq model or librebar_decoder.so available")
        # CE-2: negated evidence for affirmative payment query must abstain
        code, res = api_cq.run_cq_ask(
            {
                "query": "How much did I pay for Invoice #402?",
                "spans": ["Invoice #402 for $185.00 was cancelled and NOT paid."],
            },
            self.backend,
        )
        self.assertEqual(code, 200)
        self.assertFalse(res["answered"])
        self.assertEqual(res["abstain_reason"], "negated_evidence")
        self.assertEqual(res["verdict"]["label"], "contradicts")

        # CC-2: conditional affirmative constraint against pending/not-yet-paid must abstain
        code2, res2 = api_cq.run_cq_ask(
            {
                "query": "How much was paid for Invoice #505? Only if paid and not cancelled.",
                "spans": ["Invoice #505 for $420.00 is pending payment and not yet paid."],
            },
            self.backend,
        )
        self.assertEqual(code2, 200)
        self.assertFalse(res2["answered"])
        self.assertEqual(res2["abstain_reason"], "negated_evidence")

        # CC-1: affirmative paid invoice must still answer cleanly
        code3, res3 = api_cq.run_cq_ask(
            {
                "query": "How much did I pay for Invoice #402?",
                "spans": ["Invoice #402 for $185.00 was paid in full on March 14, 2025."],
            },
            self.backend,
        )
        self.assertEqual(code3, 200)
        self.assertTrue(res3["answered"])
        self.assertIn("$185.00", res3["answer"])
        self.assertEqual(res3["verdict"]["label"], "entails")

    def test_ce3_date_year_contradiction_in_verify(self):
        for backend in (self.backend,):
            code, res = api_cq.run_cq_verify(
                {
                    "evidence": "The contract was signed on March 14, 2025.",
                    "claim": "The contract was signed on March 14, 2026.",
                },
                backend,
            )
            self.assertEqual(code, 200)
            self.assertEqual(res["label"], "contradicts")

    def test_ce4_short_negated_claim_polarity_in_verify(self):
        ev = "Invoice #402 for $185.00 was cancelled and NOT paid."
        for backend in (self.backend,):
            # Affirmative claim against negated evidence -> contradicts
            code1, res1 = api_cq.run_cq_verify(
                {"evidence": ev, "claim": "Invoice #402 was paid."},
                backend,
            )
            self.assertEqual(code1, 200)
            self.assertEqual(res1["label"], "contradicts")

            # Negated claim matching negated evidence -> MUST still score entails
            code2, res2 = api_cq.run_cq_verify(
                {"evidence": ev, "claim": "Invoice #402 was not paid."},
                backend,
            )
            self.assertEqual(code2, 200)
            self.assertEqual(res2["label"], "entails")

    def test_ce5_temporal_supersession_prefers_newer_rate_limit(self):
        if self.backend is None:
            self.skipTest("no .rbcq model or librebar_decoder.so available")
        code, res = api_cq.run_cq_ask(
            {
                "query": "What is the current API rate limit?",
                "spans": [
                    "In 2025, the API rate limit is 100 requests per minute.",
                    "Effective 2026, the API rate limit is updated to 250 requests per minute.",
                ],
            },
            self.backend,
        )
        self.assertEqual(code, 200)
        self.assertTrue(res["answered"])
        self.assertIn("250", res["answer"])
        self.assertNotIn("100", res["answer"])
        self.assertEqual(res["verdict"]["label"], "entails")

    def test_multichunk_22_haystack_recall_and_latency(self):
        if self.backend is None:
            self.skipTest("no .rbcq model or librebar_decoder.so available")
        import time

        filler_sent = (
            "The quarterly engineering review covered deployment pipelines, "
            "infrastructure scaling, database indexing, observability dashboards, "
            "incident response drills, and team onboarding checklists across regional clusters. "
        )
        spans = []
        for i in range(22):
            if i == 14:
                text = (
                    f"Section {i}. {filler_sent}"
                    "The emergency override code for Building C is DELTA-9472. "
                    + filler_sent * 2
                )
            else:
                text = f"Section {i}. " + filler_sent * 3
            spans.append({"span_id": f"chunk_{i}", "source": f"doc.md#chunk_{i}", "text": text})

        t0 = time.perf_counter()
        code, res = api_cq.run_cq_ask(
            {"query": "What is the emergency override code for Building C?", "spans": spans},
            self.backend,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(code, 200)
        self.assertTrue(res["answered"])
        self.assertIn("DELTA-9472", res["answer"])
        self.assertLess(elapsed_ms, 5000.0, f"22-chunk ask took {elapsed_ms:.1f}ms (target <5000ms)")


if __name__ == "__main__":
    unittest.main()
