#!/usr/bin/env python3
"""Gates for the conservative multi-hop repair (multihop.py).

A fake organ stands in for the Rust index: the contract is about which
queries are asked, under which scope, and how their evidence is appended -
not about BM25.  The failure modes pinned here are the ones that would make
the conservative path unsafe: evicting production evidence, growing past the
append cap, querying outside the caller's document scope, spending budget
the package did not leave unused, or turning an organ error into a lost
retrieval.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))

from organ.consumer import multihop as MH  # noqa: E402
from organ.consumer import consumer_text as CT  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:200]))
    if not cond:
        fails += 1


def item(doc, start, size, text=None):
    return {"doc_id": doc, "version": 1, "start": start, "end": start + size,
            "section": "s", "excerpt": text if text is not None else "z" * size}


def pkg(evidence, dropped=0):
    return {"evidence": evidence,
            "verification": {"abstained": not evidence,
                             "dropped_by_budget": dropped,
                             "conflicts": []}}


class FakeOrgan:
    def __init__(self, respond, fail_after=None):
        self.respond = respond
        self.calls = []
        self.fail_after = fail_after

    def context_package(self, query=None, k=20, doc_ids=None, budget=32768,
                        intent="answer", refs=None, include_versions=False):
        self.calls.append({"query": query, "k": k, "doc_ids": doc_ids,
                           "budget": budget, "intent": intent})
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise RuntimeError("organ down")
        return self.respond(query, len(self.calls), doc_ids)


# ------------------------------------------------------------- aspects

gate("a month word used as a modal is not a date",
     MH.temporal_phrases("How long may a request wait?") == [],
     MH.temporal_phrases("How long may a request wait?"))
gate("a month with a year is a date",
     MH.temporal_phrases("What did I do in May 2023?") == ["May 2023"],
     MH.temporal_phrases("What did I do in May 2023?"))
asp = MH.question_aspects("What is the cache size of the Zephyr project?")
gate("the full query is always first", asp and asp[0]["kind"] == "full", asp[:1])
gate("aspects are unique by text",
     len({a["text"].lower() for a in asp}) == len(asp), asp)

cov = MH.coverage(
    [{"kind": "a", "text": "database tuning", "weight": 1.0},
     {"kind": "b", "text": "zephyr project", "weight": 1.0}],
    "the zephyr project notes mention nothing else")
gate("a covered aspect scores 1", cov["per"]["b"] == 1.0, cov)
gate("a missing aspect is reported", "a" in cov["uncovered"], cov)

# ------------------------------------------------------------- config

cfg = MH.multihop_config({"REBAR_MULTIHOP_MODE": "nonsense",
                          "REBAR_MULTIHOP_EXTRA_BUDGET": "999999"})
gate("the extra budget can never exceed the module cap",
     cfg["extra_budget"] == MH.MAX_EXTRA_BYTES, cfg)
gate("an unknown mode degrades to repair", cfg["mode"] == "repair", cfg)
cfg = MH.multihop_config({"REBAR_MULTIHOP_EXTRA_BUDGET": "-5"})
gate("a negative append budget clamps to zero", cfg["extra_budget"] == 0, cfg)

# ------------------------------------------------------------- repair

QUESTION = "What is the cache size of the Zephyr project?"


def base_only(query, n, doc_ids):
    return pkg([item("base0", 0, 500, "the weather was nice")])


organ = FakeOrgan(base_only)
res = MH.retrieve_multihop(organ, QUESTION, doc_ids=["base0"], budget=32768)
gate("the production budget is 32 KiB by default",
     organ.calls and organ.calls[0]["budget"] == 32768, organ.calls[:1])
gate("the first query is the production retrieval query",
     organ.calls[0]["query"] == CT.retrieval_query(QUESTION), organ.calls[:1])
gate("a package that covers nothing asks more aspects",
     len(organ.calls) > 1, [c["query"] for c in organ.calls])
gate("every repair query keeps the caller's document scope",
     all(c["doc_ids"] == ["base0"] for c in organ.calls),
     [c["doc_ids"] for c in organ.calls])
base_ev = res["package"]["evidence"]
gate("production evidence is kept first and unchanged",
     base_ev[0] == item("base0", 0, 500, "the weather was nice"), base_ev[:1])
gate("the base package's verification block is preserved",
     res["package"]["verification"]["dropped_by_budget"] == 0,
     res["package"].get("verification"))

# bounded append: every aspect query returns 2 KiB sections
def big(query, n, doc_ids):
    if n == 1:
        return pkg([item("base0", 0, 100, "unrelated")])
    return pkg([item("extra%d" % n, 0, 2048), item("extra%db" % n, 0, 2048)])


organ = FakeOrgan(big)
res = MH.retrieve_multihop(organ, QUESTION, doc_ids=["base0"], budget=100000)
gate("the append never exceeds 6 KiB",
     res["stats"]["appended_bytes"] <= MH.MAX_EXTRA_BYTES,
     res["stats"])
gate("the per-aspect cap holds",
     res["stats"]["appended"] <= 3 * 2, res["stats"])

# no headroom -> no extra query, no eviction
organ = FakeOrgan(lambda q, n, d: pkg([item("base0", 0, 1000, "u" * 1000)]))
res = MH.retrieve_multihop(organ, QUESTION, doc_ids=["base0"], budget=1000)
gate("a full package asks no repair query", len(organ.calls) == 1,
     [c["query"] for c in organ.calls])
gate("a full package keeps all its evidence",
     len(res["package"]["evidence"]) == 1, res["package"]["evidence"])

# empty scope means no documents: never query the whole archive
organ = FakeOrgan(base_only)
res = MH.retrieve_multihop(organ, QUESTION, doc_ids=[], budget=32768)
gate("an empty document scope runs no repair query",
     len(organ.calls) == 1, [c["query"] for c in organ.calls])

# out-of-scope evidence is dropped (access boundary, even if the organ leaks)
def leaky(query, n, doc_ids):
    if n == 1:
        return pkg([item("base0", 0, 100, "unrelated")])
    return pkg([item("other-owner", 0, 100, "secret"),
                item("base0", 100, 100, "new turn")])


organ = FakeOrgan(leaky)
res = MH.retrieve_multihop(organ, QUESTION, doc_ids=["base0"], budget=32768)
ids = [e["doc_id"] for e in res["package"]["evidence"]]
gate("out-of-scope evidence never reaches the package",
     "other-owner" not in ids, ids)
gate("the drop is counted", res["stats"]["dropped_out_of_scope"] >= 1,
     res["stats"])

# deterministic fallback: an organ error mid-repair keeps the base package
organ = FakeOrgan(lambda q, n, d: pkg([item("base0", 0, 100, "unrelated")]),
                  fail_after=1)
res = MH.retrieve_multihop(organ, QUESTION, doc_ids=["base0"], budget=32768)
gate("an organ error falls back to the production package",
     [e["doc_id"] for e in res["package"]["evidence"]] == ["base0"],
     res["package"]["evidence"])
gate("the fallback is reported", res["stats"].get("fallback") is True,
     res["stats"])

# deterministic: same inputs, same package
def run_once():
    organ = FakeOrgan(lambda q, n, d: (
        pkg([item("base0", 0, 100, "unrelated")]) if n == 1 else
        pkg([item("e%d" % n, 0, 200, "zephyr cache size")])))
    return MH.retrieve_multihop(organ, QUESTION, doc_ids=["base0"],
                                budget=32768)


a, b = run_once(), run_once()
gate("the same question produces the same evidence",
     [MH._ident(e) for e in a["package"]["evidence"]]
     == [MH._ident(e) for e in b["package"]["evidence"]],
     (a["package"]["evidence"], b["package"]["evidence"]))

# decompose is gated on headroom
def tight(query, n, doc_ids):
    return pkg([item("base0", 0, 32000, "u" * 32000)])


organ = FakeOrgan(tight)
res = MH.retrieve_multihop(organ, QUESTION, doc_ids=["base0"], budget=32768,
                           mode="auto")
gate("decompose does not run without budget headroom",
     not any(t["kind"].startswith("decompose:") for t in res["trace"]),
     res["trace"])


def roomy(query, n, doc_ids):
    if n == 1:
        return pkg([item("base0", 0, 100, "unrelated")])
    return pkg([item("e%d" % n, 0, 200, "zzz")])


organ = FakeOrgan(roomy)
res = MH.retrieve_multihop(organ, QUESTION, doc_ids=["base0"], budget=32768,
                           mode="auto", config={"max_aspects": 1})
gate("decompose runs when the budget has headroom",
     any(t["kind"].startswith("decompose:") for t in res["trace"]),
     res["trace"])
gate("decompose still respects the 6 KiB append cap",
     res["stats"]["appended_bytes"] <= MH.MAX_EXTRA_BYTES, res["stats"])

# ------------------------------------------------------- consumer wiring

saved = os.environ.get("REBAR_MULTIHOP"), os.environ.get("REBAR_DOC_CONTEXT_BUDGET")
try:
    os.environ["REBAR_DOC_CONTEXT_BUDGET"] = "4096"
    organ = FakeOrgan(base_only)
    ctx = {"rust": organ, "rust_doc_ids": ["base0"],
           "rust_filemap": {"base0": "s000.md"}}
    os.environ.pop("REBAR_MULTIHOP", None)
    spans = CT.ranked_spans(QUESTION, None, ctx)
    gate("with the flag off ranked_spans asks exactly once",
         len(organ.calls) == 1, [c["query"] for c in organ.calls])
    gate("with the flag off the production call is unchanged",
         organ.calls[0]["query"] == CT.retrieval_query(QUESTION),
         organ.calls[:1])
    for off in ("0", "false", "off", ""):
        os.environ["REBAR_MULTIHOP"] = off
        organ = FakeOrgan(base_only)
        ctx = {"rust": organ, "rust_doc_ids": ["base0"],
               "rust_filemap": {"base0": "s000.md"}}
        CT.ranked_spans(QUESTION, None, ctx)
        gate("REBAR_MULTIHOP=%r is off" % off, len(organ.calls) == 1,
             [c["query"] for c in organ.calls])
    organ = FakeOrgan(base_only)
    ctx = {"rust": organ, "rust_doc_ids": ["base0"],
           "rust_filemap": {"base0": "s000.md"}}
    os.environ["REBAR_MULTIHOP"] = "1"
    spans = CT.ranked_spans(QUESTION, None, ctx)
    gate("with the flag on ranked_spans repairs", len(organ.calls) > 1,
         [c["query"] for c in organ.calls])
    gate("ranked_spans still returns spans", len(spans) >= 1, spans)
    gate("the package is left for citation code",
         ctx.get("_context_package") is not None, ctx.get("_context_package"))
finally:
    for name, value in zip(("REBAR_MULTIHOP", "REBAR_DOC_CONTEXT_BUDGET"), saved):
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
