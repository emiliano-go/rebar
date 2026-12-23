"""BFCL v4 adapter gates: the v4 inventory, language mapping, official
section arithmetic, N/A semantics, and multi-turn dispatch."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bfcl_v4_official as V4  # noqa: E402

V3 = V4.V3
fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:240]))
    if not ok:
        fails += 1


def score(accuracy, total=1):
    return {"accuracy": accuracy, "total_count": total,
            "display_accuracy": accuracy}


# -- v4 inventory -----------------------------------------------------------
gate("non-live is the official v4 list",
     V4.NON_LIVE == ["simple_python", "simple_java", "simple_javascript",
                     "multiple", "parallel", "parallel_multiple",
                     "irrelevance"], V4.NON_LIVE)
gate("live is the official v4 list",
     V4.LIVE == ["live_simple", "live_multiple", "live_parallel",
                 "live_parallel_multiple", "live_irrelevance",
                 "live_relevance"], V4.LIVE)
gate("agentic is web search plus three memory backends",
     V4.AGENTIC == ["web_search_base", "web_search_no_snippet", "memory_kv",
                    "memory_vector", "memory_rec_sum"], V4.AGENTIC)
gate("format sensitivity is not in the scoring set",
     "format_sensitivity" not in V4.SCORING
     and "format_sensitivity" in V4.ALL_CATEGORIES)

# -- language mapping -------------------------------------------------------
gate("v4 simple_python is Python",
     V4._language("simple_python") == "Python")
gate("v4 simple_java is Java, not JavaScript",
     V4._language("simple_java") == "Java")
gate("v4 simple_javascript is JavaScript",
     V4._language("simple_javascript") == "JavaScript")
gate("live categories stay Python",
     V4._language("live_multiple") == "Python")

# -- official v4 arithmetic -------------------------------------------------
full = {c: score(1.0) for c in V4.SCORING}
sections = V4.section_scores(full)
gate("a clean sweep is 100% overall",
     sections["overall"]["accuracy"] == 1.0,
     sections["overall"])

mixed = {
    "simple_python": score(1.0), "simple_java": score(0.5),
    "simple_javascript": score(0.0),
    "multiple": score(1.0), "parallel": score(0.5),
    "parallel_multiple": score(0.0), "irrelevance": score(1.0),
    "live_simple": score(1.0), "live_multiple": score(0.5),
    "live_parallel": score(0.0), "live_parallel_multiple": score(1.0),
    "live_irrelevance": score(0.5), "live_relevance": score(1.0),
    "multi_turn_base": score(1.0), "multi_turn_miss_func": score(0.5),
    "multi_turn_miss_param": score(0.0),
    "multi_turn_long_context": score(1.0),
    "web_search_base": score(1.0),
    "web_search_no_snippet": score(0.5),
    "memory_kv": score(1.0), "memory_vector": score(0.0),
    "memory_rec_sum": score(0.5),
}
sections = V4.section_scores(mixed)
gate("simple AST is the mean of python/java/javascript",
     sections["simple_ast_non_live"]["accuracy"] == 0.5,
     sections["simple_ast_non_live"])
gate("non-live excludes irrelevance from its weighted contribution",
     sections["non_live"]["accuracy"] == 0.5, sections["non_live"])
gate("live summary is count-weighted over the four AST categories",
     sections["live"]["accuracy"] == 0.625, sections["live"])
gate("irrelevance combines non-live and live",
     sections["irrelevance"]["accuracy"] == 0.75,
     sections["irrelevance"])
gate("multi-turn is unweighted over four categories",
     sections["multi_turn"]["accuracy"] == 0.625,
     sections["multi_turn"])
gate("agentic is the mean of web-search and memory summaries",
     sections["agentic"]["accuracy"] == 0.625, sections["agentic"])
gate("overall uses the official 10/10/10/30/40 weights",
     abs(sections["overall"]["accuracy"] - 0.625) < 1e-12,
     sections["overall"])

# -- missing categories keep the official N/A convention -------------------
partial = {"simple_python": score(1.0)}
sections = V4.section_scores(partial)
gate("a missing category displays N/A in its own section",
     sections["web_search"]["display_accuracy"] == "N/A",
     sections["web_search"])
gate("the weighted overall stays numeric when a category is missing",
     sections["overall"]["display_accuracy"] != "N/A"
     and abs(sections["overall"]["accuracy"] - (0.1 / 3 / 4)) < 1e-12,
     sections["overall"])
gate("a fully missing section contributes zero",
     sections["agentic"]["accuracy"] == 0.0, sections["agentic"])

weighted_counts = {
    "live_simple": score(1.0), "live_multiple": score(1.0),
    "live_parallel_multiple": score(1.0),
}
weighted = V4.section_scores(
    weighted_counts, {"live_parallel": 4})["live"]
gate("a missing live category keeps its official count in the denominator",
     abs(weighted["accuracy"] - 3 / 7) < 1e-12, weighted)

# -- data prefix ------------------------------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    os.makedirs(os.path.join(tmp, "possible_answer"))
    with open(os.path.join(tmp, "possible_answer",
                           "BFCL_v4_multiple.json"), "w") as fh:
        fh.write(json.dumps({"id": "multiple_0",
                             "ground_truth": [{"f": {"x": [1]}}]}) + "\n")
    with open(os.path.join(tmp, "possible_answer",
                           "BFCL_v3_multiple.json"), "w") as fh:
        fh.write(json.dumps({"id": "wrong_prefix",
                             "ground_truth": [{"g": {"x": [2]}}]}) + "\n")
    got = V4.load_possible_answers("multiple", tmp)
    gate("possible answers are read from the v4 prefix only",
         got == {"multiple_0": [{"f": {"x": [1]}}]}, got)

# -- dispatch ---------------------------------------------------------------
called = []
original_single, original_multi = V3.run_single_turn, V3.run_multi_turn


def fake_single(category, instances, possible, directory, limit=0):
    called.append(("single", category))
    return {"category": category}


def fake_multi(category, instances, possible, directory, limit=0):
    called.append(("multi", category))
    return {"category": category}


V4.V3.run_single_turn = fake_single
V4.V3.run_multi_turn = fake_multi
try:
    V4.run_category("simple_python", [], {}, "/tmp")
    V4.run_category("multi_turn_base", [], {}, "/tmp")
finally:
    V4.V3.run_single_turn = original_single
    V4.V3.run_multi_turn = original_multi
gate("single-turn categories use the AST adapter",
     called == [("single", "simple_python"), ("multi", "multi_turn_base")],
     called)

try:
    V4.run_category("web_search_base", [], {}, "/tmp")
    refused = False
except NotImplementedError as exc:
    refused = "WebSearchAPI" in str(exc)
gate("an unsupported category refuses instead of estimating", refused)

payload = V4.finalize_payload({
    "categories": {"simple_python": score(1.0)},
    "unsupported": {},
})
gate("finalizing fills every v4 category",
     set(payload["categories"]) == set(V4.ALL_CATEGORIES),
     sorted(payload["categories"]))
gate("finalizing keeps unrun categories as N/A with a reason",
     payload["categories"]["web_search_base"]["display_accuracy"] == "N/A"
     and "SERPAPI" in payload["categories"]["web_search_base"]["reason"],
     payload["categories"]["web_search_base"])
gate("finalizing preserves a measured category",
     payload["categories"]["simple_python"]["accuracy"] == 1.0)

print("BFCL-V4-ADAPTER-TESTS", "FAIL" if fails else "PASS", "fails=%d" % fails)
sys.exit(1 if fails else 0)
