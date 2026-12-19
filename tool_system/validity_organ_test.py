#!/usr/bin/env python3
"""Bi-temporal validity organ + session-complete assembly gates.

Three layers, each named by its own gate:

* pure Python - day arithmetic, operand text, the REBAR_VALIDITY gate and
  the in-memory as-of fallback of LedgerIndex;
* the RustOrgan adapter against a real `rebar-organ serve` daemon - claim
  ingest/as_of/chain/conflicts/revoke, persistence across a daemon restart,
  owner isolation, and the batched search / session-complete ops;
* the plan verifier - covered_operands feeding the operand coverage check
  (uncovered operand abstains, conflicting operand refuses to pick).

The daemon block skips, never fails, when the organ binary is not built:
that is an integration gate, not a unit test.

Run: python3 tool_system/validity_organ_test.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "organ", "consumer"))

from organ.consumer import ledger as LG              # noqa: E402
from organ.consumer import rust_organ as RO          # noqa: E402
from organ.consumer.ingest import session_markdown    # noqa: E402

FAILS, PASSES = [], []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if ok:
        PASSES.append(name)
        return
    FAILS.append(name)
    if detail is not None:
        print("       " + repr(detail)[:400])


# ---- pure Python --------------------------------------------------------

def operands():
    gate("an ISO day maps to the Rust Ts",
         LG.day_ordinal("1970-01-02") == 1
         and LG.day_ordinal("2023-05-01") == 19478, LG.day_ordinal("2023-05-01"))
    gate("an unparseable day is None", LG.day_ordinal("not a date") is None)
    gate("a plan arg operand reads its text",
         LG.operand_text({"entity": "sister", "query": "x"}) == "sister")
    gate("a bare operand is its string", LG.operand_text("weddings") == "weddings")


def in_memory_scope():
    raw = session_markdown("s1", "2023/05/01 (Mon) 10:00", [
        {"role": "user", "content": "I live in Porto."},
    ]).decode("latin-1")
    led = LG.LedgerIndex()
    led.add_documents([("s1", raw)])
    early = led.validity_scope("2023-04-01")
    late = led.validity_scope("2023-06-01")
    gate("no claim is in scope before it was said", not early)
    gate("the claim is in scope after its session date", bool(late), late)
    cov = led.covered_operands(["live porto"], t="2023-06-01")
    gate("a covered operand is reported covered", cov["covered"] == [0], cov)
    cov2 = led.covered_operands(["unicycle"], t="2023-06-01")
    gate("an unrelated operand is uncovered", cov2["uncovered"] == [0], cov2)
    gate("the fallback names itself",
         cov["source"] == "claims" and not cov["conflict"], cov)


# ---- daemon integration -------------------------------------------------

def find_paths():
    bin_ = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
        ROOT, "organ-rs", "target", "release", "rebar-organ")
    return bin_ if os.path.exists(bin_) else None


def daemon_block(binary):
    if not binary:
        print("  SKIP validity daemon: organ binary missing")
        return
    archive = tempfile.mkdtemp(prefix="validity_arch_")
    corpus = tempfile.mkdtemp(prefix="validity_docs_")
    try:
        rust = RO.RustOrgan(binary, archive)
        rust.ensure()
        res = rust.claim_ingest([
            {"subject": "sister", "relation": "live in", "value": "Porto",
             "valid_from": LG.day_ordinal("2023-01-01"),
             "observed_at": LG.day_ordinal("2023-01-01"), "source": "s0"},
            {"subject": "sister", "relation": "live in", "value": "Lisbon",
             "valid_from": LG.day_ordinal("2023-06-01"),
             "observed_at": LG.day_ordinal("2023-06-01"), "source": "s1"},
        ], owner="alice")
        gate("the daemon ingests claims", isinstance(res, list) and len(res) == 2, res)
        gate("the second claim supersedes the first",
             res and res[1].get("status") == "superseded"
             and res[1].get("closed") == [0], res)
        got = rust.as_of(LG.day_ordinal("2023-03-01"),
                         "Sister", "LIVE in", owner="alice")
        gate("as-of before the move answers the old value",
             got and [c["value"] for c in got] == ["Porto"], got)
        got = rust.as_of(LG.day_ordinal("2023-07-01"),
                         "sister", "live in", owner="alice")
        gate("as-of after the move answers the new value",
             got and [c["value"] for c in got] == ["Lisbon"], got)
        chain = rust.chain(1, owner="alice")
        gate("the chain is oldest first and complete",
             chain and [c["value"] for c in chain] == ["Porto", "Lisbon"], chain)
        gate("another owner cannot read the chain",
             not rust.chain(1, owner="bob"))
        gate("another owner's as-of scope is empty",
             rust.as_of(LG.day_ordinal("2023-07-01"), owner="bob") == [])
        # A same-instant disagreement stays a conflict, never a pick.
        rust.claim_ingest([
            {"subject": "sister", "relation": "live in", "value": "Madrid",
             "valid_from": LG.day_ordinal("2023-06-01"),
             "observed_at": LG.day_ordinal("2023-07-01")}], owner="alice")
        conf = rust.conflicts(owner="alice")
        gate("two values at one instant are a reported conflict",
             conf and len(conf[0]["claims"]) == 2, conf)
        gate("the conflict is owner scoped", rust.conflicts(owner="bob") == [])
        # Restart: the journal replays.
        rust.close()
        rust2 = RO.RustOrgan(binary, archive)
        again = rust2.as_of(LG.day_ordinal("2023-07-01"),
                            "sister", "live in", owner="alice")
        gate("claims survive a daemon restart",
             again and sorted(c["value"] for c in again) == ["Lisbon", "Madrid"],
             again)
        cert = rust2.certain(LG.day_ordinal("2023-07-01"), owner="alice")
        gate("a conflicted key is undetermined, not a pick",
             cert and not cert["certain"] and len(cert["undetermined"]) == 1
             and len(cert["undetermined"][0]["claims"]) == 2, cert)
        cert_bob = rust2.certain(LG.day_ordinal("2023-07-01"), owner="bob")
        gate("certain answers are owner scoped",
             cert_bob == {"certain": [], "undetermined": []}, cert_bob)
        stats = rust2.validity_stats()
        gate("stats count the replayed journal",
             stats and stats.get("claims") == 3
             and stats.get("replayed", 0) >= 3, stats)
        gate("a revoke is persisted and hides the claim",
             rust2.claim_revoke(2, LG.day_ordinal("2023-08-01"), owner="alice")
             is True
             and all(c["value"] != "Madrid" for c in (
                 rust2.as_of(LG.day_ordinal("2023-09-01"),
                             "sister", "live in", owner="alice") or [])))
        gate("an id from another owner is refused",
             rust2.claim_revoke(0, 1, owner="bob") is False)
        cert_after = rust2.certain(LG.day_ordinal("2023-09-01"), owner="alice")
        gate("after the revoke the remaining value is certain",
             cert_after and [c["value"] for c in cert_after["certain"]] == ["Lisbon"]
             and not cert_after["undetermined"], cert_after)

        # -- session-complete assembly and batched search -----------------
        with open(os.path.join(corpus, "day.md"), "w", encoding="utf-8") as fh:
            fh.write("# Day notes\n\n## Morning\n\nI fed the cat.\n\n"
                     "## Evening\n\nI walked the dog by the river.\n")
        rust2.ingest(os.path.join(corpus, "day.md"))
        secs = rust2.sessions_for(["day"])
        gate("sessions_for returns every section of the document",
             secs is not None and len(secs) >= 2
             and any(s["section"].endswith("Morning") for s in secs)
             and any(s["section"].endswith("Evening") for s in secs), secs)
        gate("sessions_for of an unknown document is empty",
             rust2.sessions_for(["no-such-doc"]) == [])
        batch = rust2.search_batch(["cat", "river"])
        gate("search_batch returns one hit list per query",
             isinstance(batch, list) and len(batch) == 2
             and any("cat" in h.get("text", "").lower() for h in batch[0]),
             [len(b) for b in batch])
        gate("search_batch keeps an empty query list", rust2.search_batch([]) == [])
        rust2.close()
    finally:
        shutil.rmtree(archive, ignore_errors=True)
        shutil.rmtree(corpus, ignore_errors=True)


# ---- plan verifier ------------------------------------------------------

def verifier_block():
    os.environ.pop("REBAR_OPERAND_VERIFY", None)
    try:
        from organ.consumer import consumer_plan_exec as X
        plan_doc = {"question": "where does my sister live",
                    "qdate": "2023-06-01",
                    "plan": [{"id": "g1", "op": "lookup", "args": {
                        "entity": "sister", "want": "span"}}],
                    "frame": {"answer_kind": "span"}}
        ex = {"steps": {"g1": {"op": "lookup", "status": "found", "value": [
            {"value": "Porto", "evidence": ["e"]}], "evidence": ["e"],
            "complete": True}},
            "answer": "g1", "ledger": [{"id": "e", "text": "sister Porto"}]}
        base = X.verify_plan(plan_doc, ex)
        gate("without the gate the coverage check is inert",
             base["operands_ok"] is True, base)
        ex["coverage"] = {"g1": {"covered": False, "conflict": False,
                                 "values": []}}
        os.environ["REBAR_OPERAND_VERIFY"] = "1"
        settled = X.verify_plan(plan_doc, ex)
        gate("a found step is not second-guessed by coverage",
             settled["operands_ok"] is True, settled)
        ex["steps"]["g1"]["status"] = "missing"
        bad = X.verify_plan(plan_doc, ex)
        gate("an uncovered unsettled operand abstains", bad["ok"] is False
             and any("uncovered" in r for r in bad["reasons"]), bad)
        ex["coverage"] = {"g1": {"covered": True, "conflict": True,
                                 "values": ["Porto", "Lisbon"]}}
        conf = X.verify_plan(plan_doc, ex)
        gate("a conflicting unsettled operand refuses to pick",
             conf["ok"] is False
             and any("conflict" in r for r in conf["reasons"]), conf)
    finally:
        os.environ.pop("REBAR_OPERAND_VERIFY", None)


def main():
    print("validity organ")
    operands()
    in_memory_scope()
    daemon_block(find_paths())
    verifier_block()
    print("PASS %d FAIL %d" % (len(PASSES), len(FAILS)))
    if FAILS:
        print("FAILED: %s" % ", ".join(FAILS))
        return 1
    print("VALIDITY-ORGAN-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
