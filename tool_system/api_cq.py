"""Part of rebar_api: CqRoutes — HTTP surface for the 4-head Rust Cactus CQ core.

Exposes all non-generative capabilities cleanly for `dsh-rebar` and external
clients:
  - GET  /v1/rebar/capabilities  Active CQ model info & supported flows
  - POST /v1/rebar/ask           4-stage copy-grounded Spotlight Answer Card
  - POST /v1/rebar/rerank        Cross-encoder semantic reranking
  - POST /v1/rebar/verify        NLI evidence/claim verification (alongside
                                 legacy receipt verification)
  - POST /v1/rebar/route-tool    Description-conditioned tool routing

Falls back gracefully to deterministic lexical/copy implementations when no
`.rbcq` model is loaded (zero PyTorch required in all modes).
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import os
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

get_cq_backend = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.cq_core_backend', 'get_cq_backend')
load_default_cq_backend = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.cq_core_backend', 'load_default_cq_backend')
reset_cq_backend = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.cq_core_backend', 'reset_cq_backend')
set_cq_backend = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.cq_core_backend', 'set_cq_backend')
CopyGroundingVerifier = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.non_generative_pipeline', 'CopyGroundingVerifier')
EvidenceSpan = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.non_generative_pipeline', 'EvidenceSpan')
ExtractiveSentenceSpanExtractor = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.non_generative_pipeline', 'ExtractiveSentenceSpanExtractor')
LexicalReranker = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.non_generative_pipeline', 'LexicalReranker')
NonGenerativePipeline = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.non_generative_pipeline', 'NonGenerativePipeline')
RankedSpan = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.non_generative_pipeline', 'RankedSpan')
verify_nli_deterministic_override = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.non_generative_pipeline', 'verify_nli_deterministic_override')

SUPPORTED_FLOWS: Tuple[str, ...] = (
    "semantic_rerank",
    "verbatim_span",
    "nli_verify",
    "tool_route",
    "copy_grounded_ask",
)

_WORD_RE = re.compile(r"[a-z0-9]+", re.I)
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")


def _tokens(text: str) -> set[str]:
    return {m.group(0).lower() for m in _WORD_RE.finditer(text) if len(m.group(0)) > 1}


def _parse_spans(raw_spans: Any) -> Tuple[Optional[List[EvidenceSpan]], Optional[str]]:
    if raw_spans is None:
        return [], None
    if not isinstance(raw_spans, list):
        return None, "spans must be a list"
    out: List[EvidenceSpan] = []
    for idx, item in enumerate(raw_spans):
        if isinstance(item, str):
            text = item
            span_id = f"span_{idx}"
            source = "inline"
            line_start = None
            line_end = None
            retrieval_score = 0.0
        elif isinstance(item, dict):
            text = item.get("text")
            if not isinstance(text, str):
                return None, f"spans[{idx}].text must be a string"
            span_id = str(item.get("span_id") or f"span_{idx}")
            source = str(item.get("source") or "inline")
            ls = item.get("line_start")
            le = item.get("line_end")
            line_start = int(ls) if isinstance(ls, int) and not isinstance(ls, bool) else None
            line_end = int(le) if isinstance(le, int) and not isinstance(le, bool) else None
            rs = item.get("retrieval_score", 0.0)
            try:
                retrieval_score = float(rs)
            except (TypeError, ValueError):
                retrieval_score = 0.0
        else:
            return None, f"spans[{idx}] must be an object or string"
        out.append(
            EvidenceSpan(
                span_id=span_id,
                source=source,
                text=text,
                retrieval_score=retrieval_score,
                line_start=line_start,
                line_end=line_end,
            )
        )
    return out, None


def _parse_top_k(raw: Any, default: int, maximum: int = 100) -> Tuple[Optional[int], Optional[str]]:
    if raw is None:
        return default, None
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None, "top_k must be an integer"
    if raw < 1:
        return None, "top_k must be >= 1"
    return min(raw, maximum), None


class _InlineRetriever:
    def __init__(self, spans: Sequence[EvidenceSpan]):
        self._spans = list(spans)

    def retrieve(self, query: str, limit: int = 20) -> Sequence[EvidenceSpan]:
        del query
        return self._spans[:limit]


class _ScoreCapturingReranker:
    def __init__(self, inner: Any):
        self._inner = inner
        self.scores: Dict[str, float] = {}

    def rerank(self, query: str, spans: Sequence[EvidenceSpan], top_k: int = 5) -> List[RankedSpan]:
        ranked = self._inner.rerank(query, spans, top_k=top_k)
        for item in ranked:
            self.scores[item.span.span_id] = float(item.rerank_score)
        return ranked


def _fallback_next_actions(query: str) -> List[Dict[str, str]]:
    return [
        {
            "id": "web_search",
            "label": "Search the web",
            "action": "web_search",
            "query": query,
        },
        {
            "id": "inspect_workspace",
            "label": "Inspect workspace",
            "action": "inspect_workspace",
            "query": query,
        },
        {
            "id": "handoff_large_model",
            "label": "Hand off to large model",
            "action": "handoff_llm",
            "query": query,
        },
    ]


def _lexical_nli(evidence: str, claim: str) -> Tuple[str, Dict[str, float]]:
    ev_norm = evidence.strip().lower()
    cl_norm = claim.strip().lower()
    if not cl_norm:
        return "insufficient", {"entails": 0.05, "contradicts": 0.05, "insufficient": 0.90}
    if cl_norm in ev_norm:
        p_ent, p_con, p_ins = 0.90, 0.03, 0.07
    else:
        ev_nums = set(_NUM_RE.findall(evidence))
        cl_nums = set(_NUM_RE.findall(claim))
        if cl_nums and not cl_nums.issubset(ev_nums):
            p_ent, p_con, p_ins = 0.08, 0.80, 0.12
        else:
            ev_toks = _tokens(evidence)
            cl_toks = _tokens(claim)
            overlap = len(ev_toks & cl_toks) / max(1, len(cl_toks))
            if overlap >= 0.55:
                p_ent = min(0.85, round(0.45 + 0.4 * overlap, 4))
                p_con = 0.05
                p_ins = round(max(0.0, 1.0 - p_ent - p_con), 4)
            else:
                p_ins = round(max(0.55, 1.0 - 0.4 * overlap), 4)
                p_ent = round(0.35 * overlap, 4)
                p_con = round(max(0.0, 1.0 - p_ins - p_ent), 4)

    p_ent, p_con, p_ins, _ = verify_nli_deterministic_override(evidence, claim, p_ent, p_con, p_ins)
    probs = {
        "entails": round(float(p_ent), 4),
        "contradicts": round(float(p_con), 4),
        "insufficient": round(float(p_ins), 4),
    }
    label = max(probs.items(), key=lambda kv: kv[1])[0]
    return label, probs


def _lexical_route_tool(query: str, tools: Sequence[Dict[str, str]]) -> Tuple[int, List[float]]:
    q_toks = _tokens(query)
    scores: List[float] = []
    for t in tools:
        desc_toks = _tokens(f"{t['name']} {t['description']}")
        if not q_toks or not desc_toks:
            scores.append(0.0)
        else:
            inter = len(q_toks & desc_toks)
            denom = (len(q_toks) * len(desc_toks)) ** 0.5
            scores.append(round(inter / denom, 6))
    best_idx = max(range(len(scores)), key=lambda i: scores[i])
    return best_idx, scores


def build_capabilities_payload(backend: Any) -> Dict[str, Any]:
    threads = int(os.environ.get("RAYON_NUM_THREADS") or os.cpu_count() or 1)
    try:
        visual_organ_status = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.visual_organ', 'visual_organ_status')
        vis_status = visual_organ_status()
    except Exception:
        _fell_back()
        vis_status = {"ready": False, "ocr_available": False}
    try:
        pointer_copy_status = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.pointer_copy_runtime', 'pointer_copy_status')
        pc_status = pointer_copy_status()
    except Exception:
        _fell_back()
        pc_status = {"enabled": False, "ready": False, "loaded": False}
    if backend is not None:
        info = backend.info() if hasattr(backend, "info") else {
            "path": str(getattr(backend, "rbcq_path", "")),
            "size_mb": float(getattr(backend, "size_mb", 0.0)),
            "architecture": str(getattr(backend, "architecture", "cq_core")),
            "threads": int(getattr(backend, "threads", threads)),
            "zero_pytorch": True,
        }
        return {
            "path": info.get("path"),
            "size_mb": info.get("size_mb", 0.0),
            "architecture": info.get("architecture", "cq_core"),
            "threads": info.get("threads", threads),
            "zero_pytorch": True,
            "loaded": True,
            "engine": "cq_core",
            "model": info,
            "supported_flows": list(SUPPORTED_FLOWS),
            "visual_organ": vis_status,
            "pointer_copy_gen_head": pc_status,
        }
    fallback_info = {
        "path": None,
        "size_mb": 0.0,
        "architecture": "lexical_copy_fallback",
        "threads": threads,
        "zero_pytorch": True,
    }
    return {
        "path": None,
        "size_mb": 0.0,
        "architecture": "lexical_copy_fallback",
        "threads": threads,
        "zero_pytorch": True,
        "loaded": False,
        "engine": "lexical_fallback",
        "model": fallback_info,
        "supported_flows": list(SUPPORTED_FLOWS),
        "visual_organ": vis_status,
        "pointer_copy_gen_head": pc_status,
    }


def run_cq_ask(body: Dict[str, Any], backend: Any) -> Tuple[int, Dict[str, Any]]:
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        return 400, {"error": {"message": "query is required"}}
    query = query.strip()

    spans, err = _parse_spans(body.get("spans"))
    if err is not None:
        return 400, {"error": {"message": err}}
    assert spans is not None

    top_k, err = _parse_top_k(body.get("top_k"), default=5, maximum=50)
    if err is not None:
        return 400, {"error": {"message": err}}
    assert top_k is not None

    engine = "cq_core" if backend is not None else "lexical_fallback"
    raw_reranker = backend if backend is not None else LexicalReranker()
    reranker = _ScoreCapturingReranker(raw_reranker)
    extractor = backend if backend is not None else ExtractiveSentenceSpanExtractor()
    verifier = backend if backend is not None else CopyGroundingVerifier()

    pipeline = NonGenerativePipeline(
        retriever=_InlineRetriever(spans),
        reranker=reranker,
        extractor=extractor,
        verifier=verifier,
        retrieve_limit=max(20, len(spans)),
        rerank_top_k=top_k,
    )
    res = pipeline.run(query)

    citations = [
        {
            "span_id": sp.span_id,
            "source": sp.source,
            "line_start": sp.line_start,
            "line_end": sp.line_end,
            "snippet": sp.text,
            "score": round(float(reranker.scores.get(sp.span_id, sp.retrieval_score)), 4),
        }
        for sp in res.citations
    ]
    stage_ms = {k: round(float(v), 3) for k, v in res.stage_ms.items()}
    verdict_obj: Dict[str, Any] = {
        "accepted": bool(res.verdict.accepted),
        "label": str(res.verdict.label),
        "confidence": round(float(res.verdict.confidence), 4),
    }
    if res.verdict.metadata:
        verdict_obj["metadata"] = dict(res.verdict.metadata)
    quote = res.answer if res.answered else None
    next_actions = [] if res.answered else _fallback_next_actions(query)

    payload: Dict[str, Any] = {
        "answered": bool(res.answered),
        "answer": res.answer,
        "formatted_answer": res.formatted_answer,
        "quote": quote,
        "citations": citations,
        "verdict": verdict_obj,
        "abstain_reason": res.abstain_reason,
        "next_actions": next_actions,
        "stage_ms": stage_ms,
        "engine": engine,
    }
    if res.verdict.metadata:
        if "conflicting_values" in res.verdict.metadata:
            payload["conflicts"] = list(res.verdict.metadata["conflicting_values"])
        mode = res.verdict.metadata.get("mode")
        if mode == "symbolic_aggregation":
            payload["aggregation"] = dict(res.verdict.metadata)
        elif mode in ("cross_source_count", "cross_source_list", "cross_source_summary"):
            payload["synthesis"] = dict(res.verdict.metadata)
    return 200, payload


def run_cq_rerank(body: Dict[str, Any], backend: Any) -> Tuple[int, Dict[str, Any]]:
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        return 400, {"error": {"message": "query is required"}}
    query = query.strip()

    if "spans" not in body:
        return 400, {"error": {"message": "spans is required"}}
    spans, err = _parse_spans(body.get("spans"))
    if err is not None:
        return 400, {"error": {"message": err}}
    assert spans is not None

    default_k = max(1, min(len(spans), 20)) if spans else 5
    top_k, err = _parse_top_k(body.get("top_k"), default=default_k, maximum=100)
    if err is not None:
        return 400, {"error": {"message": err}}
    assert top_k is not None

    engine = "cq_core" if backend is not None else "lexical_fallback"
    reranker = backend if backend is not None else LexicalReranker()

    t0 = time.perf_counter()
    ranked = reranker.rerank(query, spans, top_k=top_k) if spans else []
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return 200, {
        "query": query,
        "spans": [
            {
                "span_id": item.span.span_id,
                "source": item.span.source,
                "text": item.span.text,
                "line_start": item.span.line_start,
                "line_end": item.span.line_end,
                "score": round(float(item.rerank_score), 6),
            }
            for item in ranked
        ],
        "latency_ms": latency_ms,
        "engine": engine,
    }


def run_cq_verify(body: Dict[str, Any], backend: Any) -> Tuple[int, Dict[str, Any]]:
    evidence = body.get("evidence")
    claim = body.get("claim")
    if not isinstance(evidence, str) or not isinstance(claim, str):
        return 400, {"error": {"message": "evidence and claim must be strings"}}

    engine = "cq_core" if backend is not None else "lexical_fallback"
    t0 = time.perf_counter()
    override_reason: Optional[str] = None
    if backend is not None:
        if hasattr(backend, "verify_nli_grounded"):
            p_ent, p_con, p_ins, override_reason = backend.verify_nli_grounded(evidence, claim)
        else:
            p_ent, p_con, p_ins = backend.verify_nli(evidence, claim)
            p_ent, p_con, p_ins, override_reason = verify_nli_deterministic_override(
                evidence, claim, p_ent, p_con, p_ins
            )
        probs = {
            "entails": round(float(p_ent), 6),
            "contradicts": round(float(p_con), 6),
            "insufficient": round(float(p_ins), 6),
        }
        label = max(probs.items(), key=lambda kv: kv[1])[0]
    else:
        label, probs = _lexical_nli(evidence, claim)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    payload: Dict[str, Any] = {
        "label": label,
        "probs": probs,
        "latency_ms": latency_ms,
        "engine": engine,
    }
    if override_reason:
        payload["override_reason"] = override_reason
    return 200, payload


def run_cq_route_tool(body: Dict[str, Any], backend: Any) -> Tuple[int, Dict[str, Any]]:
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        return 400, {"error": {"message": "query is required"}}
    query = query.strip()

    raw_tools = body.get("tools")
    if not isinstance(raw_tools, list) or not raw_tools:
        return 400, {"error": {"message": "tools must be a non-empty list"}}

    tools: List[Dict[str, str]] = []
    for idx, item in enumerate(raw_tools):
        if not isinstance(item, dict):
            return 400, {"error": {"message": f"tools[{idx}] must be an object"}}
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            return 400, {"error": {"message": f"tools[{idx}].name is required"}}
        desc = item.get("description")
        if desc is None:
            desc = name
        elif not isinstance(desc, str):
            return 400, {"error": {"message": f"tools[{idx}].description must be a string"}}
        tools.append({"name": name.strip(), "description": desc})

    engine = "cq_core" if backend is not None else "lexical_fallback"
    t0 = time.perf_counter()
    if backend is not None:
        descriptions = [f"{t['name']}: {t['description']}" if t["description"] != t["name"] else t["name"] for t in tools]
        best_idx, raw_scores = backend.route_tool(query, descriptions)
    else:
        best_idx, raw_scores = _lexical_route_tool(query, tools)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    scored = [
        {"name": tools[i]["name"], "score": round(float(raw_scores[i]), 6)}
        for i in range(len(tools))
    ]
    selected_tool = tools[best_idx]["name"] if 0 <= best_idx < len(tools) else None

    return 200, {
        "selected_tool": selected_tool,
        "scores": scored,
        "latency_ms": latency_ms,
        "engine": engine,
    }


class CqRoutes:
    """HTTP route handlers mixed into `HttpRoutes` / `rebar_api.Handler`."""

    def _cq_backend(self) -> Any:
        return get_cq_backend()

    def _cq_capabilities_get(self):
        return self._json(200, build_capabilities_payload(self._cq_backend()))

    def _cq_ask_post(self):
        body = self._read_body()
        if body is None:
            return
        status, payload = run_cq_ask(body, self._cq_backend())
        return self._json(status, payload)

    def _cq_rerank_post(self):
        body = self._read_body()
        if body is None:
            return
        status, payload = run_cq_rerank(body, self._cq_backend())
        return self._json(status, payload)

    def _cq_verify_body(self, body: Dict[str, Any]):
        status, payload = run_cq_verify(body, self._cq_backend())
        return self._json(status, payload)

    def _cq_route_tool_post(self):
        body = self._read_body()
        if body is None:
            return
        status, payload = run_cq_route_tool(body, self._cq_backend())
        return self._json(status, payload)

    def _cq_vision_post(self):
        body = self._read_body()
        if body is None:
            return
        ctl_obj = self._turn_ctl() if hasattr(self, "_turn_ctl") else None
        status, payload = run_cq_vision(body, self._cq_backend(), ctl=ctl_obj)
        return self._json(status, payload)

    def _cq_ocr_train_post(self):
        body = self._read_body()
        if body is None:
            return
        default_user = self._auth_user() if hasattr(self, "_auth_user") else "default"
        status, payload = run_cq_ocr_train(body, default_user=default_user)
        return self._json(status, payload)

    def _cq_ocr_status_get(self):
        import urllib.parse
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(getattr(self, "path", "")).query)
        default_user = self._auth_user() if hasattr(self, "_auth_user") else "default"
        user = (qs.get("user") or [default_user])[0] or default_user
        status, payload = run_cq_ocr_status(user=user)
        return self._json(status, payload)


def run_cq_vision(
    body: Dict[str, Any],
    backend: Any,
    ctl: Any = None,
) -> Tuple[int, Dict[str, Any]]:
    if not isinstance(body, dict):
        return 400, {"error": {"message": "body must be an object"}}

    source = None
    for key in ("image_url", "image_base64", "image", "path", "url"):
        val = body.get(key)
        if val is not None:
            source = val
            break
    if source is None:
        return 400, {
            "error": {
                "message": "one of image_url, image_base64, image, or path is required"
            }
        }

    question = body.get("question") or body.get("query") or ""
    if not isinstance(question, str):
        return 400, {"error": {"message": "question must be a string"}}

    labels = body.get("labels")
    if labels is not None:
        if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
            return 400, {"error": {"message": "labels must be a list of strings"}}

    lang = body.get("lang") or "eng"
    if not isinstance(lang, str):
        return 400, {"error": {"message": "lang must be a string"}}

    include_embedding = bool(body.get("include_embedding", False))

    analyze_image = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.visual_organ', 'analyze_image')

    try:
        result = analyze_image(
            source,
            question=question,
            labels=labels,
            lang=lang,
            include_embedding=include_embedding,
            ctl=ctl,
            cq_backend=backend,
        )
        return 200, result
    except ValueError as exc:
        return 400, {"error": {"message": str(exc)}}
    except Exception as exc:
        _fell_back()
        return 500, {"error": {"message": f"visual organ error: {exc}"}}


def run_cq_ocr_train(
    body: Dict[str, Any],
    default_user: str = "default",
) -> Tuple[int, Dict[str, Any]]:
    if not isinstance(body, dict):
        return 400, {"error": {"message": "body must be an object"}}

    source = None
    for key in ("image", "image_base64", "image_url", "path", "url"):
        val = body.get(key)
        if val is not None:
            source = val
            break
    if source is None:
        return 400, {"error": {"message": "image (b64 or path) is required"}}

    corrected_text = body.get("corrected_text")
    if not isinstance(corrected_text, str) or not corrected_text.strip():
        return 400, {"error": {"message": "corrected_text must be a non-empty string"}}

    user = body.get("user") or default_user or "default"
    if not isinstance(user, str):
        return 400, {"error": {"message": "user must be a string"}}

    tags = body.get("tags") or body.get("domain_tags")
    if tags is not None:
        if not isinstance(tags, list) or not all(isinstance(x, str) for x in tags):
            return 400, {"error": {"message": "tags must be a list of strings"}}

    lang = body.get("lang") or "eng"
    if not isinstance(lang, str):
        return 400, {"error": {"message": "lang must be a string"}}

    add_ocr_training_sample = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.ocr_self_train', 'add_ocr_training_sample')

    try:
        result = add_ocr_training_sample(
            source,
            corrected_text=corrected_text,
            user=user,
            tags=tags,
            lang=lang,
        )
        return 200, {"ok": True, **result}
    except ValueError as exc:
        return 400, {"error": {"message": str(exc)}}
    except Exception as exc:
        _fell_back()
        return 500, {"error": {"message": f"ocr train error: {exc}"}}


def run_cq_ocr_status(user: str = "default") -> Tuple[int, Dict[str, Any]]:
    get_ocr_trainer_status = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.ocr_self_train', 'get_ocr_trainer_status')

    try:
        result = get_ocr_trainer_status(user=user)
        return 200, {"ok": True, **result}
    except Exception as exc:
        _fell_back()
        return 500, {"error": {"message": f"ocr status error: {exc}"}}
