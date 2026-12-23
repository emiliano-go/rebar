#!/usr/bin/env python3
"""Official BFCL v4 evaluation surface for Rebar.

What this runs
--------------
The v4 category inventory from ``bfcl_eval.constants.category_mapping``:

  non-live AST:  simple_python, simple_java, simple_javascript, multiple,
                 parallel, parallel_multiple, irrelevance
  live AST:      live_simple, live_multiple, live_parallel,
                 live_parallel_multiple, live_irrelevance, live_relevance
  multi-turn:    multi_turn_base, multi_turn_miss_func,
                 multi_turn_miss_param, multi_turn_long_context
  agentic:       web_search_base, web_search_no_snippet, memory_kv,
                 memory_vector, memory_rec_sum
  non-scoring:   format_sensitivity

The single-turn, relevance/irrelevance and multi-turn work reuses the Rebar
adapter in :mod:`bfcl_official` (the v3 entry point) but loads only official
v4 files and uses v4 category names.  The official v4 checkers are imported
from ``bfcl_eval`` unchanged.  The v4 overall score is implemented here
from the exact formula in ``eval_runner_helper.generate_leaderboard_csv``.

The v3 harness is not assumed to be v4-correct: this module owns the v4
category partition, data-file prefix, language mapping and score formula.

Environment
-----------
``BFCL_OFFICIAL_DATA`` points at the official v4 data directory (it must
contain ``BFCL_v4_*.json`` and ``possible_answer/BFCL_v4_*.json``).
``BFCL_OFFICIAL_CATEGORIES`` selects a space/comma separated subset;
``BFCL_OFFICIAL_LIMIT`` limits entries per category; ``BFCL_OFFICIAL_JSON``
is the summary output path.  Rebar's own knobs (function planner checkpoint,
schema decoder mode, fastpath library) are the usual environment variables.

Usage::

    export PYTHONPATH=tool_system:.
    export BFCL_OFFICIAL_DATA=/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data
    export REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so
    export REBAR_BFCL_FUNCTION_PLANNER=1
    export REBAR_BFCL_SCHEMA_DECODER_MODE=fallback
    export REBAR_FUNCTION_PLANNER_CKPT=/data/agent-work/tmp/function_planner_gpu2.pt
    /home/eclipse/Documents/GitHub/rebar/.venv/bin/python tool_system/bfcl_v4_official.py

Unsupported categories are reported as ``N/A`` with a reason.  They are
never estimated or silently scored as if they had run.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import bfcl_official as V3  # noqa: E402

# -- official v4 category inventory -----------------------------------------
NON_LIVE = [
    "simple_python", "simple_java", "simple_javascript", "multiple",
    "parallel", "parallel_multiple", "irrelevance",
]
LIVE = [
    "live_simple", "live_multiple", "live_parallel",
    "live_parallel_multiple", "live_irrelevance", "live_relevance",
]
MULTI_TURN = [
    "multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param",
    "multi_turn_long_context",
]
WEB_SEARCH = ["web_search_base", "web_search_no_snippet"]
MEMORY = ["memory_kv", "memory_vector", "memory_rec_sum"]
FORMAT_SENSITIVITY = ["format_sensitivity"]

SINGLE_TURN = NON_LIVE + LIVE
AGENTIC = WEB_SEARCH + MEMORY
SCORING = SINGLE_TURN + MULTI_TURN + AGENTIC
ALL_CATEGORIES = SCORING + FORMAT_SENSITIVITY

#: Categories this adapter can actually execute today.  Agentic categories
#: need the official interactive API/judge loop and prompt variations need
#: the official prompt-format harness; neither is wired into Rebar here.
SUPPORTED = SINGLE_TURN + MULTI_TURN

#: Why a category is not scored, stated instead of guessed.
UNSUPPORTED_REASONS = {
    "web_search_base": (
        "requires the official WebSearchAPI agent loop (SERPAPI_API_KEY and "
        "live web access); no SerpAPI key is configured in this environment"
    ),
    "web_search_no_snippet": (
        "requires the official WebSearchAPI agent loop (SERPAPI_API_KEY and "
        "live web access); no SerpAPI key is configured in this environment"
    ),
    "memory_kv": (
        "requires the official MemoryAPI prerequisite conversation and "
        "free-text answer loop; Rebar's adapter emits tool calls, not the "
        "final chat answer the agentic checker scores"
    ),
    "memory_vector": (
        "requires the official MemoryAPI prerequisite conversation and "
        "free-text answer loop; Rebar's adapter emits tool calls, not the "
        "final chat answer the agentic checker scores"
    ),
    "memory_rec_sum": (
        "requires the official MemoryAPI prerequisite conversation and "
        "free-text answer loop; Rebar's adapter emits tool calls, not the "
        "final chat answer the agentic checker scores"
    ),
    "format_sensitivity": (
        "non-scoring prompt-variation harness; Rebar consumes tool schemas "
        "directly and does not take BFCL's rendered prompt/document formats"
    ),
}


def _language(category):
    """BFCL v4 language from its category name.

    v3 used ``java``/``javascript``; v4 uses ``simple_java`` and
    ``simple_javascript``, so exact equality would misclassify both.
    """
    if "javascript" in category:
        return "JavaScript"
    if "java" in category:
        return "Java"
    return "Python"


# The reused single-turn adapter resolves this through its module globals.
V3._language = _language
# Keep the v4 work directory separate from a concurrent v3 run.
V3.WORK = os.path.join(V3.tempfile.gettempdir(), "bfcl_v4_rebar")


# -- data -------------------------------------------------------------------
def data_dir():
    return V3._data_dir()


def dataset_path(category, directory=None):
    return os.path.join(directory or data_dir(),
                        "BFCL_v4_%s.json" % category)


def load_instances(path):
    return V3.load_instances(path)


def load_possible_answers(category, directory=None):
    path = os.path.join(directory or data_dir(), "possible_answer",
                        "BFCL_v4_%s.json" % category)
    if not os.path.exists(path):
        return {}
    return {d["id"]: d["ground_truth"] for d in load_instances(path)}


def load_category(category, directory=None):
    path = dataset_path(category, directory)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return load_instances(path)


# -- official v4 aggregation ------------------------------------------------
def _entry(score):
    """One leaderboard cell, preserving the official N/A convention."""
    if score is None:
        return {"accuracy": 0.0, "total_count": 0,
                "display_accuracy": "N/A"}
    if isinstance(score, (int, float)):
        return {"accuracy": float(score), "total_count": 0,
                "display_accuracy": float(score)}
    if "display_accuracy" in score:
        return score
    return {"accuracy": score["accuracy"],
            "total_count": score["total_count"],
            "display_accuracy": score["accuracy"]}


def _unweighted(items, display_na_if_category_missing=True):
    """Exact copy of eval_runner_helper.calculate_unweighted_accuracy."""
    has_na = False
    total_count = 0
    total_accuracy = 0.0
    for item in items:
        accuracy = _entry(item)["accuracy"]
        count = _entry(item)["total_count"]
        if _entry(item)["display_accuracy"] == "N/A":
            has_na = True
        total_count += count
        total_accuracy += accuracy
    result = {"accuracy": total_accuracy / len(items),
              "total_count": total_count}
    if has_na and display_na_if_category_missing:
        result["display_accuracy"] = "N/A"
    else:
        result["display_accuracy"] = result["accuracy"]
    return result


def _weighted(items, display_na_if_category_missing=True):
    """Exact copy of eval_runner_helper.calculate_weighted_accuracy."""
    has_na = False
    total_count = 0
    total_accuracy = 0.0
    for item in items:
        accuracy = _entry(item)["accuracy"]
        count = _entry(item)["total_count"]
        if _entry(item)["display_accuracy"] == "N/A":
            has_na = True
        total_count += count
        total_accuracy += accuracy * count
    result = {"accuracy": total_accuracy / total_count
              if total_count else 0.0,
              "total_count": total_count}
    if has_na and display_na_if_category_missing:
        result["display_accuracy"] = "N/A"
    else:
        result["display_accuracy"] = result["accuracy"]
    return result


def _percentage_weighted(items, weights,
                         display_na_if_category_missing=True):
    """Exact copy of calculate_percentage_weighted_accuracy."""
    assert len(items) == len(weights)
    has_na = False
    total_count = 0
    total_accuracy = 0.0
    weight_sum = sum(weights)
    if weight_sum == 0:
        raise ValueError("Sum of weights must be greater than 0")
    weights_norm = [w / weight_sum for w in weights]
    for item, weight in zip(items, weights_norm):
        accuracy = _entry(item)["accuracy"]
        count = _entry(item)["total_count"]
        if _entry(item)["display_accuracy"] == "N/A":
            has_na = True
        total_count += count
        total_accuracy += accuracy * weight
    result = {"accuracy": total_accuracy, "total_count": total_count}
    if has_na and display_na_if_category_missing:
        result["display_accuracy"] = "N/A"
    else:
        result["display_accuracy"] = result["accuracy"]
    return result


def section_scores(scores, category_counts=None):
    """The official BFCL v4 columns and overall score.

    Mirrors ``generate_leaderboard_csv`` exactly: non-live (10%), live
    (10%), relevance+irrelevance (10%), multi-turn (30%) and agentic (40%),
    with each section's own unweighted/weighted rule.  A missing category
    contributes zero to the numeric overall but is displayed as N/A, which
    is the official helper's convention.
    """
    simple = _unweighted([
        scores.get("simple_python"), scores.get("simple_java"),
        scores.get("simple_javascript"),
    ])
    summary_non_live = _unweighted([
        simple, scores.get("multiple"), scores.get("parallel"),
        scores.get("parallel_multiple"),
    ])
    overall_non_live = _unweighted([
        simple, scores.get("multiple"), scores.get("parallel"),
        scores.get("parallel_multiple"),
    ], display_na_if_category_missing=False)

    counts = category_counts or {}

    def live_item(name):
        # get_category_score keeps the real entry count for a missing
        # category, so a missing live category is zero over its full count,
        # not dropped from the weighted denominator.
        if scores.get(name) is not None:
            return scores[name]
        return {"accuracy": 0.0, "total_count": counts.get(name, 0),
                "display_accuracy": "N/A"}

    live_items = [live_item(name) for name in (
        "live_simple", "live_multiple", "live_parallel",
        "live_parallel_multiple")]
    live_summary = _weighted(live_items)
    overall_live = _weighted(
        live_items, display_na_if_category_missing=False)

    multi_turn = _unweighted([
        scores.get("multi_turn_base"), scores.get("multi_turn_miss_func"),
        scores.get("multi_turn_miss_param"),
        scores.get("multi_turn_long_context"),
    ], display_na_if_category_missing=False)

    web_search = _unweighted([
        scores.get("web_search_base"), scores.get("web_search_no_snippet"),
    ])
    memory = _unweighted([
        scores.get("memory_kv"), scores.get("memory_vector"),
        scores.get("memory_rec_sum"),
    ])
    agentic = _unweighted([web_search, memory],
                          display_na_if_category_missing=False)

    irrelevance = _unweighted([
        scores.get("irrelevance"), scores.get("live_irrelevance"),
    ])
    relevance = _entry(scores.get("live_relevance"))

    overall = _percentage_weighted(
        [overall_non_live, overall_live, irrelevance, multi_turn, agentic],
        [10, 10, 10, 30, 40],
        display_na_if_category_missing=False,
    )

    # Format sensitivity is informative only and never enters the score.
    return {
        "simple_ast_non_live": simple,
        "ast_summary_non_live": summary_non_live,
        "non_live": overall_non_live,
        "ast_summary_live": live_summary,
        "live": overall_live,
        "multi_turn": multi_turn,
        "web_search": web_search,
        "memory": memory,
        "agentic": agentic,
        "irrelevance": irrelevance,
        "relevance": relevance,
        "overall": overall,
    }


# -- execution --------------------------------------------------------------
def _selected_categories(raw=None):
    raw = (raw if raw is not None
           else os.environ.get("BFCL_OFFICIAL_CATEGORIES") or "")
    raw = raw.replace(",", " ")
    wanted = raw.split()
    if not wanted:
        return list(SUPPORTED)
    unknown = [c for c in wanted if c not in ALL_CATEGORIES]
    if unknown:
        raise SystemExit("unknown BFCL v4 category: %s" % ", ".join(unknown))
    return wanted


def run_category(category, instances, possible, directory, limit=0):
    if category in MULTI_TURN:
        return V3.run_multi_turn(category, instances, possible, directory,
                                 limit)
    if category in SINGLE_TURN:
        return V3.run_single_turn(category, instances, possible, directory,
                                  limit)
    raise NotImplementedError(UNSUPPORTED_REASONS.get(
        category, "no v4 adapter for %s" % category))


def _public(detail):
    return {k: v for k, v in detail.items() if k != "rows"}


def finalize_payload(payload):
    """Fill every v4 column and recompute sections from available scores.

    A category that was not run stays ``N/A`` with the reason recorded; it is
    never assigned an estimate.  This makes a report built from a partial run
    (or ``--from-json``) carry the same complete column set as a live run.
    """
    categories = payload.get("categories") or {}
    unsupported = payload.get("unsupported") or {}
    counts = {}
    for category in ALL_CATEGORIES:
        item = categories.get(category)
        if item and "total_count" in item:
            counts[category] = item["total_count"]
            continue
        if item and item.get("display_accuracy") == "N/A":
            categories[category] = item
            if item.get("reason"):
                unsupported[category] = item["reason"]
            continue
        reason = unsupported.get(
            category, UNSUPPORTED_REASONS.get(category, "not run"))
        categories[category] = {"display_accuracy": "N/A",
                                "reason": reason}
        unsupported[category] = reason
    scores = {category: (item if "accuracy" in item and "total_count" in item
                         else None)
              for category, item in categories.items()}
    payload["categories"] = categories
    payload["unsupported"] = unsupported
    payload["sections"] = section_scores(scores, counts)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--categories", default=None,
                        help="space/comma separated v4 category subset")
    parser.add_argument("--limit", type=int, default=None,
                        help="per-category instance limit")
    parser.add_argument("--json", default=None, help="summary JSON path")
    parser.add_argument("--md", default=None, help="summary Markdown path")
    parser.add_argument("--from-json", default=None,
                        help="finalize an existing summary instead of running")
    args = parser.parse_args(argv)

    if args.from_json:
        with open(args.from_json, encoding="utf-8") as fh:
            payload = finalize_payload(json.load(fh))
        out_json = args.json or args.from_json
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        print("SUMMARY_JSON %s" % out_json)
        if args.md:
            write_markdown(payload, args.md)
            print("SUMMARY_MD %s" % args.md)
        return payload

    V3._prepare_bfcl()
    V3._setup_work()
    directory = data_dir()
    limit = (args.limit if args.limit is not None
             else int(os.environ.get("BFCL_OFFICIAL_LIMIT") or 0))
    categories = _selected_categories(args.categories)
    out_json = (args.json or os.environ.get("BFCL_OFFICIAL_JSON")
                or os.path.join(V3.WORK, "summary_v4.json"))

    scores, details, unsupported = {}, {}, {}
    for category in categories:
        if category not in SUPPORTED:
            reason = UNSUPPORTED_REASONS.get(category, "no v4 adapter")
            unsupported[category] = reason
            scores[category] = None
            print("UNSUPPORTED %-26s %s" % (category, reason))
            continue
        path = dataset_path(category, directory)
        if not os.path.exists(path):
            unsupported[category] = "missing official data file %s" % path
            scores[category] = None
            print("MISSING     %-26s %s" % (category, path))
            continue
        instances = load_instances(path)
        possible = load_possible_answers(category, directory)
        got = run_category(category, instances, possible, directory, limit)
        scores[category] = got
        details[category] = got
        print("CATEGORY %-26s %5d/%5d = %6.2f%%  calls-in %d  errors %s"
              % (category, got["correct_count"], got["total_count"],
                 100.0 * got["accuracy"], got.get("instances_with_calls", 0),
                 dict(list(got["error_types"].items())[:5])))

    sections = section_scores(scores)
    print()
    print("OFFICIAL BFCL v4 columns")
    for name in ("non_live", "live", "multi_turn", "web_search", "memory",
                 "agentic", "irrelevance", "relevance", "overall"):
        item = sections[name]
        shown = item["display_accuracy"]
        print("  %-12s %s" % (name.upper(),
                              "N/A" if shown == "N/A"
                              else "%6.2f%%" % (100.0 * shown)))

    payload = {
        "model": V3.MODEL_NAME,
        "benchmark": "BFCL v4",
        "data_dir": directory,
        "limit": limit,
        "categories": {k: (_public(v) if v is not None
                            else {"display_accuracy": "N/A",
                                  "reason": unsupported.get(k)})
                       for k, v in details.items()},
        "unsupported": unsupported,
        "sections": sections,
        "config": {
            key: os.environ.get(key)
            for key in (
                "REBAR_BFCL_FUNCTION_PLANNER",
                "REBAR_BFCL_SCHEMA_DECODER_MODE",
                "REBAR_FUNCTION_PLANNER_CKPT",
                "REBAR_FASTPATH_LIB",
            )
        },
        "rows": {k: v["rows"] for k, v in details.items()},
    }
    finalize_payload(payload)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print("SUMMARY_JSON %s" % out_json)
    if args.md:
        write_markdown(payload, args.md)
        print("SUMMARY_MD %s" % args.md)
    print("BFCL-V4-OFFICIAL-DONE")
    return payload


def _pct(value):
    if value == "N/A" or value is None:
        return "N/A"
    return "%.2f%%" % (100.0 * float(value))


def write_markdown(payload, path):
    """Write the summary table without dropping any official column."""
    limit = payload.get("limit") or 0
    lines = [
        "# BFCL v4 results for Rebar",
        "",
        "Model: `%s`  " % payload["model"],
        "Official data: `%s`  " % payload["data_dir"],
        "Entries per category limit: `%s`" % (limit or "none"),
        "",
        "## How to run",
        "",
        "```bash",
        "export PYTHONPATH=tool_system:.",
        "export BFCL_OFFICIAL_DATA=/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data",
        "export REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so",
        "export REBAR_BFCL_FUNCTION_PLANNER=1",
        "export REBAR_BFCL_SCHEMA_DECODER_MODE=fallback",
        "export REBAR_FUNCTION_PLANNER_CKPT=/data/agent-work/tmp/function_planner_gpu2.pt",
        "/home/eclipse/Documents/GitHub/rebar/.venv/bin/python tool_system/bfcl_v4_official.py",
        "```",
        "",
        "Use `--categories` for an exact subset, `--limit N` for a documented",
        "subset, or `--from-json FILE --md OUT.md` to rebuild this report.",
        "",
        "## Per-category",
        "",
        "| Category | Correct | Total | Accuracy | Top errors |",
        "|---|---:|---:|---:|---|",
    ]
    for category in ALL_CATEGORIES:
        item = payload["categories"].get(category)
        if not item:
            lines.append("| %s | - | - | N/A | - |" % category)
        elif "correct_count" in item:
            errors = ", ".join(
                "%s (%d)" % (k, v)
                for k, v in list((item.get("error_types") or {}).items())[:3])
            lines.append("| %s | %d | %d | %s | %s |" % (
                category, item["correct_count"], item["total_count"],
                _pct(item["accuracy"]), errors or "-"))
        else:
            lines.append("| %s | - | - | N/A | - |" % category)
    lines += [
        "",
        "## Official v4 columns",
        "",
        "| Column | Accuracy | Total |",
        "|---|---:|---:|",
    ]
    labels = {
        "simple_ast_non_live": "Non-Live Simple AST",
        "ast_summary_non_live": "Non-Live AST Summary",
        "non_live": "Non-Live Overall Acc",
        "ast_summary_live": "Live AST Summary",
        "live": "Live Overall Acc",
        "multi_turn": "Multi-Turn Overall Acc",
        "web_search": "Web Search Summary",
        "memory": "Memory Summary",
        "agentic": "Agentic Overall Acc",
        "irrelevance": "Irrelevance Detection",
        "relevance": "Relevance Detection",
        "overall": "Overall Acc",
    }
    for key, label in labels.items():
        item = payload["sections"][key]
        lines.append("| %s | %s | %d |" % (
            label, _pct(item["display_accuracy"]), item["total_count"]))
    lines += [
        "",
        "The official v4 overall is",
        "`10/10/10/30/40` over non-live, live, relevance+irrelevance,",
        "multi-turn and agentic. A category that did not run contributes",
        "numeric zero to that overall while its own column displays `N/A`",
        "(the official helper's convention). The overall above is therefore",
        "an official-formula value on a partial field, not a full BFCL v4",
        "score. Agentic displays numeric `0` when both web search and memory",
        "are `N/A`; that is not a measured zero.",
    ]
    if payload["unsupported"]:
        lines += ["", "## Unsupported", ""]
        for category, reason in payload["unsupported"].items():
            lines.append("- **%s**: %s" % (category, reason))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
