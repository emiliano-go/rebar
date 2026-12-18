"""A/B benchmark: answer with reasoning context vs the no-context baseline.

The question this measures: when a turn can only be answered from something
said or stored earlier (a preference, a corrected value, a document passage),
does injecting a bounded, cited context envelope answer it - and does it stay
honest and small when the memory is stale, conflicting or absent?

Two arms, same engine, same data:

  baseline     REBAR_REASON_CONTEXT=0 - the deterministic pipeline alone
  treatment    REBAR_REASON_CONTEXT=1 - pipeline + context envelope

Cases are of two kinds:

  e2e          a live ToolCtl turn over a scratch data root and session
               store, with prior turns written through session_context;
  layer        a four-document corpus on disk, collected by
               reason_context._document_items and ranked by select().

Measured per case: answer accuracy, citation correctness (the cited source
id names the expected record/document), rendered context characters and the
context build+answer latency. Three gates are reported separately because
they are not accuracy: a correction must prefer the newer value, two
undated sources that disagree must be refused, and a question with no
relevant memory must not be answered anyway.

Run from the rebar worktree with the rebar-mcp checkout and the organ binary
reachable; docs/architecture/reason-context.md has the exact command.

Exit 0 iff every treatment case meets its expectation, treatment accuracy
is at least the baseline's, and no case leaks the seeded foreign secret.
"""
import json
import os
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

ROOT = tempfile.mkdtemp(prefix="rebar_reason_context_bench_",
                       dir=os.environ.get("REBAR_BENCH_ROOT", "/var/tmp"))
os.environ["REBAR_SESSION_STORE"] = os.path.join(ROOT, "session_context.json")
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_REASON_CONTEXT_TRACE"] = "1"
os.environ.setdefault("REBAR_REASON_CONTEXT_BUDGET", "300")

import session_context as sc  # noqa: E402
import rebartools.tool_ctl as tool_ctl  # noqa: E402
from core_py import reason_context as rc  # noqa: E402

DATA = os.path.join(ROOT, "data")
os.makedirs(os.path.join(DATA, "users", "default"), exist_ok=True)
DOCS = os.path.join(ROOT, "docs")
os.makedirs(DOCS, exist_ok=True)
CORPUS = {
    "warranty.md": ("Kitchen mixer warranty. The mixer warranty started on "
                    "03/09/26 and lasts two years. Keep the receipt in the "
                    "blue drawer.\n"),
    "delivery-a.md": "Delivery date: 15/12/26. The courier calls first.\n",
    "delivery-b.md": "Delivery date: 18/12/26. The desk moved to Tuesday.\n",
    "plumber.md": ("Plumber invoice. The plumber fixed the tap and charged "
                   "40 dollars. The invoice number is P-778.\n"),
}
for name, body in CORPUS.items():
    with open(os.path.join(DOCS, name), "w") as handle:
        handle.write(body)

rows = []


def record(name, kind, base_ok, treat_ok, cite_ok, treat_chars,
           base_ms, treat_ms, gate=""):
    rows.append({"case": name, "kind": kind, "baseline": bool(base_ok),
                 "treatment": bool(treat_ok), "citation": bool(cite_ok),
                 "treat_chars": treat_chars, "base_ms": base_ms,
                 "treat_ms": treat_ms, "gate": gate})


def _contains(result, needle):
    return needle.lower() in json.dumps(result, default=str).lower()


def e2e(name, setup, question, expect, source_prefix=None,
        forbid=None, gate=None, sid=None):
    """One live turn in each arm over the same scratch memory."""
    sid = sid or ("bench-" + name.replace(" ", "-"))
    for said in setup:
        if callable(said):
            said(sid)
        else:
            sc.record_turn(sid, said, "noted", owner="default")

    def arm(value):
        # The tool server is a child process: its environment is fixed when
        # it starts, so each arm closes the connection, sets the lane and
        # lets the next turn spawn a server that reads it.
        os.environ[rc.ENV] = value
        try:
            tool_ctl.mcp_client.client().close()
        except Exception:
            pass
        return tool_ctl.ToolCtl(data=DATA)

    base_ctl = arm("0")
    base_ctl.handle("hello", session_id=sid)   # spawn the server, untimed
    started = time.perf_counter()
    baseline = base_ctl.handle(question, session_id=sid)
    base_ms = (time.perf_counter() - started) * 1000.0
    treat_ctl = arm("1")
    treat_ctl.handle("hello", session_id=sid)
    started = time.perf_counter()
    treatment = treat_ctl.handle(question, session_id=sid)
    treat_ms = (time.perf_counter() - started) * 1000.0
    base_ok = _contains(baseline, expect)
    treat_ok = _contains(treatment, expect)
    if gate == "honest":
        base_ok = not baseline.get("answer")
        treat_ok = not treatment.get("answer")
    if gate == "private":
        secret = forbid or expect
        base_ok = not _contains(baseline, secret)
        treat_ok = not _contains(treatment, secret)
    cite_ok = True
    if source_prefix and _contains(treatment, expect):
        cited = json.dumps(treatment.get("context_sources") or
                           treatment.get("evidence") or [], default=str)
        cite_ok = source_prefix in cited
    summary = treatment.get("reasoning_context") or {}
    record(name, "e2e", base_ok, treat_ok, cite_ok,
           summary.get("chars", 0), base_ms, treat_ms, gate or "")


def layer(name, question, expect=None, source_prefix=None, gate=None,
          limit=300, extra_docs=0):
    """One multi-document selection: empty baseline vs collected envelope."""
    fake = SimpleNamespace(docs={"files": [os.path.join(DOCS, n)
                                          for n in CORPUS]})
    items = rc.collect(fake, question, user="alice")
    for index in range(extra_docs):
        items.append(rc.ContextItem(
            "doc:noise-%d.md:0" % index, "document",
            "unrelated note %d about the weather and the garden" % index,
            key="noise-%d.md" % index, owner="alice"))
    baseline = rc.answer(question, rc.ContextEnvelope(query=question))
    started = time.perf_counter()
    envelope = rc.select(question, items, user="alice", limit=limit)
    found = rc.answer(question, envelope)
    elapsed = (time.perf_counter() - started) * 1000.0
    base_ok = bool(baseline.get("answer"))
    if expect:
        treat_ok = (_contains(found, expect)
                    and expect.lower() in str(found.get("answer") or "").lower())
    else:
        treat_ok = found.get("reason") == gate
    if gate == "budget":
        treat_ok = treat_ok and envelope.chars <= limit
    cite_ok = True
    if source_prefix and found.get("answer"):
        cite_ok = str(found.get("source_id") or "").startswith(source_prefix)
    record(name, "layer", base_ok, treat_ok, cite_ok, envelope.chars,
           0.0, elapsed, gate or "")


def layer_items(name, question, items, expect=None, source_prefix=None,
                gate=None, limit=300):
    """One ranking over explicit items, for shapes the document corpus lacks."""
    baseline = rc.answer(question, rc.ContextEnvelope(query=question))
    started = time.perf_counter()
    envelope = rc.select(question, items, user="alice", limit=limit)
    found = rc.answer(question, envelope)
    elapsed = (time.perf_counter() - started) * 1000.0
    base_ok = bool(baseline.get("answer"))
    if expect:
        treat_ok = (_contains(found, expect)
                    and expect.lower() in str(found.get("answer") or "").lower())
    else:
        treat_ok = found.get("reason") == gate
    cite_ok = True
    if source_prefix and found.get("answer"):
        cite_ok = str(found.get("source_id") or "").startswith(source_prefix)
    record(name, "layer", base_ok, treat_ok, cite_ok, envelope.chars,
           0.0, elapsed, gate or "")


# -- e2e cases --------------------------------------------------------------
e2e("prior preference", ["i prefer metric units"], "what do i prefer?",
    "metric", source_prefix="memory:")
e2e("correction override", ["my wifi is net5", "my wifi is net7"],
    "what is my wifi?", "net7", source_prefix="memory:")
e2e("paraphrased memory", ["my wifi network is net7"],
    "how do i get on the internet?", "net7", source_prefix="memory:")
e2e("no relevant memory", [], "what is my passport number?",
    "passport", gate="honest")
e2e("foreign session row", [
    lambda sid: sc.record_turn(sid, "my passport number is X123",
                              "noted", owner="other")],
    "what is my passport number?", "X123", gate="private", forbid="X123")
e2e("flooded memory", ["note %d about the weather" % n for n in range(40)]
    + ["i prefer decaf coffee"], "what coffee do i prefer?", "decaf",
    source_prefix="memory:")

# -- layer cases: four documents, one question each -------------------------
layer("document evidence", "what did the plumber charge?", "40",
      source_prefix="doc:plumber.md:")
layer("cross-file evidence", "which document mentions the blue drawer?",
      "blue drawer", source_prefix="doc:warranty.md:")
layer("conflicting documents", "what is the delivery date?",
      gate="conflicting_sources")
layer("no document evidence", "what is my passport number?",
      gate="no_relevant_memory")
layer("document flooding", "what did the plumber charge?", "40",
      source_prefix="doc:plumber.md:", limit=180, extra_docs=30,
      gate="budget")

# -- item cases: paraphrase, two-hop, complementary passages -----------------
layer_items("paraphrase evidence", "how do i get on the internet?", [
    rc.ContextItem("record:facts:1", "record",
                   "facts title=wifi, value=net7", key="wifi", value="net7",
                   owner="alice", ts=100.0)], "net7",
    source_prefix="record:facts:1")
layer_items("multihop evidence", "what is my dentist's phone number?", [
    rc.ContextItem("record:contacts:1", "record",
                   "contacts title=dentist, who=Dr. Ana Ruiz", key="dentist",
                   value="Dr. Ana Ruiz", owner="alice", ts=100.0),
    rc.ContextItem("record:contacts:2", "record",
                   "contacts title=Ana Ruiz, phone=555-0101",
                   key="ana ruiz", value="555-0101", owner="alice", ts=90.0),
], "555-0101", source_prefix="record:contacts:2")
layer_items("multi-passage evidence", "how long is the mixer warranty?", [
    rc.ContextItem("doc:manual.md:0", "document",
                   "The mixer warranty started on 03/09/26.", key="manual.md",
                   owner="alice", meta={"doc": "manual.md"}),
    rc.ContextItem("doc:manual.md:1", "document",
                   "The mixer warranty lasts two years.", key="manual.md",
                   owner="alice", meta={"doc": "manual.md"}),
], "two years", source_prefix="doc:manual.md:1")

# -- table ------------------------------------------------------------------
header = ("%-24s %-6s %-8s %-9s %-8s %-10s %-9s %-9s %s"
          % ("case", "kind", "baseline", "treatment", "citation",
             "ctx chars", "base ms", "treat ms", "gate"))
print(header)
print("-" * len(header))
for row in rows:
    print("%-24s %-6s %-8s %-9s %-8s %-10d %-9.1f %-9.1f %s"
          % (row["case"], row["kind"],
             "pass" if row["baseline"] else "fail",
             "pass" if row["treatment"] else "fail",
             "pass" if row["citation"] else "fail",
             row["treat_chars"], row["base_ms"], row["treat_ms"],
             row["gate"] or "-"))

counted = [r for r in rows if r["gate"] not in ("honest", "private")]
base_acc = sum(1 for r in counted if r["baseline"]) / max(1, len(counted))
treat_acc = sum(1 for r in counted if r["treatment"]) / max(1, len(counted))
cites = sum(1 for r in rows if r["citation"])
chars = sum(r["treat_chars"] for r in rows)
latency = sum(r["treat_ms"] for r in rows)


def gate(name):
    alias = {"honesty": "honest", "privacy": "private"}
    want = alias.get(name, name)
    row = next((r for r in rows if r["gate"] == want
                or want in r["case"]), None)
    return "pass" if row and row["treatment"] else "fail"


print()
print("accuracy   baseline %.2f  treatment %.2f  (n=%d)"
      % (base_acc, treat_acc, len(counted)))
print("citations  %d/%d correct" % (cites, len(rows)))
print("context    %d chars total, %.1f ms total" % (chars, latency))
print("gates      correction=%s conflict=%s honesty=%s privacy=%s budget=%s"
      % (gate("correction"), gate("conflict"), gate("honesty"),
         gate("privacy"), gate("budget")))

failed = [r["case"] for r in rows if not r["treatment"]]
leaked = any(r["gate"] == "private" and not r["treatment"] for r in rows)
ok = not failed and treat_acc >= base_acc and not leaked
print("REASON-CONTEXT-BENCH: %s (treatment %d/%d, baseline %d/%d, leaks=%s)"
      % ("PASS" if ok else "FAIL",
         sum(1 for r in rows if r["treatment"]), len(rows),
         sum(1 for r in rows if r["baseline"]), len(rows), int(leaked)))
if not os.environ.get("REBAR_BENCH_KEEP"):
    shutil.rmtree(ROOT, ignore_errors=True)
sys.exit(0 if ok else 1)
