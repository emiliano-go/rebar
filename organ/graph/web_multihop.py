# Proven in proofs/RebarWriter.lean
"""Multi-hop web search with parallel page escalation and schema-chained tool repair."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
from typing import Any

from organ.graph.parallel_fanout import ReadOnlyOrganTask, run_parallel_readonly
from organ.graph.turn_graph import TurnGraph

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WebHopResult:
    """Structured outcome of a single hop in a multi-hop web search."""

    hop_index: int
    query: str
    snippets: list[dict[str, Any]]
    best_score: float
    extracted_entity: str
    escalated: bool
    fetched_pages: list[dict[str, Any]]
    evidence_node_ids: list[str]


@dataclass(frozen=True)
class ToolChainResult:
    """Structured outcome of a schema-validated, self-repairing tool invocation."""

    tool_name: str
    ok: bool
    rounds_used: int
    final_args: dict[str, Any]
    result: Any
    error: str
    node_ids: list[str]


def _score_of(snippet: dict[str, Any]) -> float:
    raw = snippet.get("score", 0.0)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def _extract_entity(
    snippets: Sequence[dict[str, Any]],
    fetched_pages: Sequence[dict[str, Any]] = (),
) -> str:
    """Extract the highest-signal entity to carry into the next hop."""
    for page in fetched_pages:
        entity = str(page.get("entity", "") or "").strip()
        if entity:
            return entity
    ranked = sorted(snippets, key=_score_of, reverse=True)
    for item in ranked:
        entity = str(item.get("entity", "") or "").strip()
        if entity:
            return entity
    for item in ranked:
        title = str(item.get("title", "") or "").strip()
        if title:
            return title
    return ""


def _top_urls(snippets: Sequence[dict[str, Any]], max_pages: int) -> list[str]:
    ranked = sorted(snippets, key=_score_of, reverse=True)
    urls: list[str] = []
    seen: set[str] = set()
    for item in ranked:
        url = str(item.get("url", "") or "").strip()
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
            if len(urls) >= max_pages:
                break
    return urls


def run_multihop_web_search(
    sub_queries: Sequence[str],
    search_fn: Callable[[str], Sequence[dict[str, Any]]],
    fetch_page_fn: Callable[[str], Any],
    graph: TurnGraph,
    *,
    min_snippet_score: float = 0.6,
    max_pages: int = 2,
    for_: str = "",
    move: str = "web_multihop",
) -> list[WebHopResult]:
    """Execute sequential web search hops with entity carry-over and parallel page escalation.

    Each hop substitutes ``{prev_entity}`` from the prior hop, commits search
    ``evidence`` into ``graph``, and when the best snippet score is below
    ``min_snippet_score``, escalates by fetching up to ``max_pages`` top URLs
    in parallel via ``run_parallel_readonly``.
    """
    results: list[WebHopResult] = []
    prev_entity = ""

    for hop_idx, template in enumerate(sub_queries):
        node_ids: list[str] = []
        if "{prev_entity}" in template and not prev_entity:
            miss_id = graph.add(
                "miss",
                {
                    "hop": hop_idx,
                    "query": template,
                    "subtype": "web_missing_prev_entity",
                    "status": "miss",
                },
                move,
                for_=for_,
                reason=f"web search hop {hop_idx} skipped: missing prev_entity",
            )
            node_ids.append(miss_id)
            results.append(
                WebHopResult(
                    hop_index=hop_idx,
                    query=template,
                    snippets=[],
                    best_score=0.0,
                    extracted_entity="",
                    escalated=False,
                    fetched_pages=[],
                    evidence_node_ids=node_ids,
                )
            )
            prev_entity = ""
            continue

        query = template.replace("{prev_entity}", prev_entity) if "{prev_entity}" in template else template

        try:
            raw_snippets = search_fn(query)
            snippets = [dict(item) for item in raw_snippets]
        except Exception as exc:
            logger.exception("Web search hop %d failed for query %r", hop_idx, query)
            miss_id = graph.add(
                "miss",
                {
                    "hop": hop_idx,
                    "query": query,
                    "error": f"{type(exc).__name__}: {exc}",
                    "status": "miss",
                },
                move,
                for_=for_,
                reason=f"web search hop {hop_idx} raised {type(exc).__name__}",
            )
            node_ids.append(miss_id)
            results.append(
                WebHopResult(
                    hop_index=hop_idx,
                    query=query,
                    snippets=[],
                    best_score=0.0,
                    extracted_entity="",
                    escalated=False,
                    fetched_pages=[],
                    evidence_node_ids=node_ids,
                )
            )
            prev_entity = ""
            continue

        if not snippets:
            miss_id = graph.add(
                "miss",
                {
                    "hop": hop_idx,
                    "query": query,
                    "subtype": "web_empty_results",
                    "status": "miss",
                },
                move,
                for_=for_,
                reason=f"web search hop {hop_idx} returned no results",
            )
            node_ids.append(miss_id)
            results.append(
                WebHopResult(
                    hop_index=hop_idx,
                    query=query,
                    snippets=[],
                    best_score=0.0,
                    extracted_entity="",
                    escalated=False,
                    fetched_pages=[],
                    evidence_node_ids=node_ids,
                )
            )
            prev_entity = ""
            continue

        best_score = max((_score_of(s) for s in snippets), default=0.0)
        extracted_entity = _extract_entity(snippets)

        search_node_id = graph.add(
            "evidence",
            {
                "hop": hop_idx,
                "query": query,
                "best_score": best_score,
                "snippets": snippets,
                "extracted_entity": extracted_entity,
                "status": "done",
            },
            move,
            for_=for_,
        )
        node_ids.append(search_node_id)

        escalated = False
        fetched_pages: list[dict[str, Any]] = []

        if best_score < min_snippet_score and max_pages > 0:
            urls = _top_urls(snippets, max_pages)
            if urls:
                escalated = True

                def _make_fetch_task(target_url: str, page_idx: int) -> ReadOnlyOrganTask:
                    def _fetch() -> tuple[str, dict[str, Any]]:
                        raw = fetch_page_fn(target_url)
                        if isinstance(raw, dict):
                            payload = dict(raw)
                            payload.setdefault("url", target_url)
                            payload.setdefault("hop", hop_idx)
                            payload.setdefault("query", query)
                            return ("evidence", payload)
                        return (
                            "evidence",
                            {
                                "url": target_url,
                                "text": str(raw),
                                "hop": hop_idx,
                                "query": query,
                            },
                        )

                    return ReadOnlyOrganTask(
                        name=f"web_fetch_hop{hop_idx}_{page_idx}",
                        fn=_fetch,
                    )

                tasks = [_make_fetch_task(url, idx) for idx, url in enumerate(urls)]
                page_node_ids = run_parallel_readonly(
                    tasks,
                    graph,
                    max_workers=len(tasks),
                    for_=for_,
                    move=move,
                )
                node_ids.extend(page_node_ids)

                nodes = graph.nodes()
                for nid in page_node_ids:
                    node = nodes[nid]
                    if node["kind"] == "evidence":
                        fetched_pages.append(dict(node["data"]))

                page_entity = _extract_entity(snippets, fetched_pages)
                if page_entity:
                    extracted_entity = page_entity

        results.append(
            WebHopResult(
                hop_index=hop_idx,
                query=query,
                snippets=snippets,
                best_score=best_score,
                extracted_entity=extracted_entity,
                escalated=escalated,
                fetched_pages=fetched_pages,
                evidence_node_ids=node_ids,
            )
        )
        prev_entity = extracted_entity

    return results


def _validate_schema_args(schema: dict[str, Any], args: dict[str, Any]) -> list[str]:
    """Validate tool arguments against required fields and basic JSON-schema types."""
    params = schema.get("parameters") if isinstance(schema.get("parameters"), dict) else schema
    required = params.get("required", ()) if isinstance(params, dict) else ()
    properties = params.get("properties", {}) if isinstance(params, dict) else {}

    errors: list[str] = []
    for field in required:
        if field not in args or args[field] is None:
            errors.append(f"missing required field: {field}")
        elif isinstance(args[field], str) and not args[field].strip():
            errors.append(f"empty required field: {field}")

    type_checks: dict[str, Callable[[Any], bool]] = {
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "array": lambda v: isinstance(v, list),
        "object": lambda v: isinstance(v, dict),
    }

    if isinstance(properties, dict):
        for field, spec in properties.items():
            if field not in args or args[field] is None or not isinstance(spec, dict):
                continue
            expected_type = spec.get("type")
            checker = type_checks.get(expected_type)
            if checker is not None and not checker(args[field]):
                errors.append(
                    f"invalid type for {field}: expected {expected_type}, got {type(args[field]).__name__}"
                )

    return errors


def run_schema_chained_tool(
    tool_name: str,
    schema: dict[str, Any],
    initial_args: dict[str, Any],
    call_fn: Callable[[str, dict[str, Any]], Any],
    repair_fn: Callable[[dict[str, Any], str], dict[str, Any]],
    graph: TurnGraph,
    *,
    max_rounds: int = 3,
    for_: str = "",
    move: str = "web_multihop",
) -> ToolChainResult:
    """Validate tool arguments, invoke ``call_fn``, and repair via ``repair_fn`` on error.

    Each schema validation failure or tool execution error is committed as a
    structured ``miss`` node in ``graph`` before invoking ``repair_fn`` for the
    next round (up to ``max_rounds``). A successful call commits an ``evidence``
    node and returns immediately.
    """
    rounds_limit = max(1, int(max_rounds))
    current_args = dict(initial_args)
    node_ids: list[str] = []
    last_error = ""

    for round_idx in range(1, rounds_limit + 1):
        validation_errors = _validate_schema_args(schema, current_args)
        if validation_errors:
            last_error = "; ".join(validation_errors)
            miss_id = graph.add(
                "miss",
                {
                    "tool": tool_name,
                    "round": round_idx,
                    "stage": "schema_validation",
                    "args": dict(current_args),
                    "error": last_error,
                    "status": "miss",
                },
                move,
                for_=for_,
                reason=f"{tool_name} schema validation failed on round {round_idx}: {last_error}",
            )
            node_ids.append(miss_id)
            if round_idx < rounds_limit:
                current_args = dict(repair_fn(dict(current_args), last_error))
                continue
            return ToolChainResult(
                tool_name=tool_name,
                ok=False,
                rounds_used=round_idx,
                final_args=dict(current_args),
                result=None,
                error=last_error,
                node_ids=node_ids,
            )

        try:
            output = call_fn(tool_name, dict(current_args))
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            logger.exception("Tool %r failed on round %d", tool_name, round_idx)
            miss_id = graph.add(
                "miss",
                {
                    "tool": tool_name,
                    "round": round_idx,
                    "stage": "tool_execution",
                    "args": dict(current_args),
                    "error": last_error,
                    "status": "miss",
                },
                move,
                for_=for_,
                reason=f"{tool_name} execution failed on round {round_idx}: {last_error}",
            )
            node_ids.append(miss_id)
            if round_idx < rounds_limit:
                current_args = dict(repair_fn(dict(current_args), last_error))
                continue
            return ToolChainResult(
                tool_name=tool_name,
                ok=False,
                rounds_used=round_idx,
                final_args=dict(current_args),
                result=None,
                error=last_error,
                node_ids=node_ids,
            )

        if isinstance(output, dict) and output.get("ok") is False:
            last_error = str(output.get("error", "tool returned ok=False"))
            miss_id = graph.add(
                "miss",
                {
                    "tool": tool_name,
                    "round": round_idx,
                    "stage": "tool_execution",
                    "args": dict(current_args),
                    "error": last_error,
                    "status": "miss",
                },
                move,
                for_=for_,
                reason=f"{tool_name} returned error on round {round_idx}: {last_error}",
            )
            node_ids.append(miss_id)
            if round_idx < rounds_limit:
                current_args = dict(repair_fn(dict(current_args), last_error))
                continue
            return ToolChainResult(
                tool_name=tool_name,
                ok=False,
                rounds_used=round_idx,
                final_args=dict(current_args),
                result=output,
                error=last_error,
                node_ids=node_ids,
            )

        ev_id = graph.add(
            "evidence",
            {
                "tool": tool_name,
                "round": round_idx,
                "args": dict(current_args),
                "result": output,
                "status": "done",
            },
            move,
            for_=for_,
        )
        node_ids.append(ev_id)
        return ToolChainResult(
            tool_name=tool_name,
            ok=True,
            rounds_used=round_idx,
            final_args=dict(current_args),
            result=output,
            error="",
            node_ids=node_ids,
        )

    return ToolChainResult(
        tool_name=tool_name,
        ok=False,
        rounds_used=rounds_limit,
        final_args=dict(current_args),
        result=None,
        error=last_error,
        node_ids=node_ids,
    )
