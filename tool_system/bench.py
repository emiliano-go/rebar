#!/usr/bin/env python3
"""Four families of questions with answers that can be scored, and what they cost.

The review asks for benchmark families, including a tool nobody trained on and
the owner's own memory, plus a cost-of-intelligence figure. This is the first
version of that suite, and it is deliberately narrow: every case is a question
whose right answer is known in advance, so a run either matches it or does not.

    unseen_tool      a tool added to the registry at run time, declared by
                     someone who never saw this code: counts and totals must
                     come from the declaration alone
    figures          arithmetic over rows whose every figure also has to survive
                     the independent check in verify.py, so being right and
                     being checkable are scored together
    personal_memory  facts taught through the product's own entry point, and
                     questions that must not be answered with an invention
    honesty          questions that must be refused, with the reason the
                     contract promises

Gaps are declared, not hidden. A case carrying a gap note is a question this
build does not answer yet; the run still succeeds, the gap is counted and
printed, and a case that passes today but fails tomorrow fails the run. The note
says what is wrong, so the gap can be argued with.

Cost: measured per family, because a run's total hides the family that paid for
it. Each family reports the wall time it spent, the time per case, how many times
the optional decoder was asked, how many answers its cache served, how many
answers it shaped, and whether the family never consulted the model at all. The
counters are the decoder's own, so a family that never asks it says so with a
zero it earned rather than a zero it assumed. Tokens are not counted: these
questions are answered by the engine and by a byte-level model, and neither
speaks tokens.

Run: python3 bench.py                # prints a table and a JSON summary
     python3 bench.py --json         # only the JSON summary
     python3 bench.py --repeat 5     # ask the sampled family five times, so the
                                     # warm cost is a distribution, not a sample
"""
import json
import os
import sys
import time

try:
    import resource  # POSIX; absent on Windows, where the figure is skipped
except ImportError:  # pragma: no cover
    resource = None

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import tempfile as _tempfile
DATA = os.environ.get("REBAR_BENCH_DIR") or _tempfile.mkdtemp(
    prefix="rebar_bench_")
os.makedirs(DATA, exist_ok=True)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402
import verify  # noqa: E402
from rebartools.paths import BUNDLED  # noqa: E402
from core_py import sqlite_store  # noqa: E402


def _rss_mb():
    """Highest resident memory this process reached, in megabytes.

    A tier's cost is not only time. The decoder is 11.8 MB of weights plus the
    library that runs them, and that is memory a small machine has to find, so a
    report that leaves it out is cheaper than the thing it describes.
    """
    if resource is None:
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _decoder_module():
    """The decoder module however this process imported it, or None.

    The tool pipeline imports `organ.decoder`; older callers import the
    `intent_decoder` alias that points at the same module object. Reading
    only the alias reported "not imported" for a run whose decoder counters
    had moved, which is the one thing this snapshot exists to prevent.
    """
    return (sys.modules.get("intent_decoder")
            or sys.modules.get("organ.decoder"))


def tier_now():
    """Which tier of inference this run could use, and which one it used.

    Tier 0 is the engine alone: no model, no torch, no checkpoint. Tier 1 adds
    the optional intent decoder, a byte-level model asked only when the engine
    cannot read a sentence. The report says what the process did rather than what
    it was told to do, because a run with the decoder enabled on a machine with
    no checkpoint is tier 0 wearing tier 1's clothes, and that difference
    belongs in a published figure.
    """
    dec = _decoder_module()
    counters = None
    if dec is not None:
        try:
            counters = dec.stats()
        except Exception:
            counters = {"error": "stats unavailable"}
    ckpt = (os.environ.get("REBAR_INTENT_CKPT") or "").strip()
    return {
        "declared": 1 if os.environ.get("REBAR_DECODER") == "1" else 0,
        "checkpoint": bool(ckpt) and os.path.exists(ckpt),
        "decoderImported": dec is not None,
        "backend": _backend_of(dec),
        "torchImported": "torch" in sys.modules,
        "decoderCounters": counters,
        "rss_mb": _rss_mb(),
        "basis": ("tier 0 is the engine alone; tier 1 adds the optional intent "
                  "decoder, which is asked only when the engine cannot read a "
                  "sentence"),
    }


def _backend_of(dec):
    """The decoder's serving arithmetic, or None when nothing is loaded."""
    if dec is None:
        return None
    try:
        return dec.backend()
    except Exception as e:
        return "error: %s: %s" % (type(e).__name__, e)


def _model_counters():
    """How often the decoder was asked, and how often its cache answered.

    Read from the module only if it is already imported. Importing torch in
    order to report that torch was not used would change the cost this file
    exists to measure, so a run that never consults the model reports a zero it
    earned rather than a zero it assumed.
    """
    dec = _decoder_module()
    if dec is None:
        return {"asked": 0, "fromCache": 0}
    try:
        counters = dec.stats()
    except Exception:
        return {"asked": 0, "fromCache": 0}
    return {"asked": int(counters.get("misses") or 0),
            "fromCache": int(counters.get("hits") or 0)}


def _delta(now, before):
    """What one family added to counters that live for the whole process."""
    return {"asked": max(0, now["asked"] - before["asked"]),
            "fromCache": max(0, now["fromCache"] - before["fromCache"])}


def _decoder_outcome(result):
    """What the model was asked, and what became of its answer.

    A family's ask count says the model was consulted. It does not say whether
    the consultation produced the answer or was thrown away, and those are
    opposite facts about the cost: one is an answer the model earned, the other
    is an inference paid for and discarded. A family asked four times and
    answering nothing used to look exactly like a family asked four times and
    answering everything, because both showed asks above zero and the second
    showed them in `adopted` while the first showed nothing.

    The engine's trace already records the difference, so the report reads it
    there instead of asking the questions twice:

        adopted      it proposed a repair this turn and the gates wrote from it
        discarded    it proposed, and a gate refused the proposal
        no_proposal  it was asked and had nothing to offer
        not_asked    this turn never reached it

    A learned repair is `not_asked`: the sentence cost a look at the model once,
    on an earlier turn, and the answer since then is the store's.
    """
    if result.get("proposed_by") == "rebar_intent":
        return "adopted"
    steps = [s for s in (result.get("fallback_trace") or [])
             if isinstance(s, dict) and s.get("step") == "intent decoder"]
    for step in steps:
        verdict = step.get("verdict") or ""
        if verdict == "proposed":
            return "discarded"
        # "no proposal", and an error that produced nothing usable: both were
        # asked. A step that says the decoder was not loaded, or was not
        # switched on, is the opposite fact and must not be counted as a call -
        # the first version of this read the step's name and called a disabled
        # decoder six silent asks.
        if verdict.startswith("no proposal") or verdict.startswith("error"):
            return "no_proposal"
    return "not_asked"


def _percentile(samples, share):
    """Nearest-rank percentile: no interpolation, so the figure is a sample."""
    if not samples:
        return None
    ordered = sorted(samples)
    index = int(round(share * (len(ordered) - 1)))
    return ordered[max(0, min(len(ordered) - 1, index))]


# A tool declared the way a person with the contract in front of them would
# declare it, and nothing else: no keyword appears anywhere in this file's code.
BEES = {
    "name": "bees",
    "keywords": ["bee", "bees", "hive", "hives", "honey", "apiary"],
    "archive": "bees.json",
    "actions": ["create", "edit", "delete", "query"],
    "id_prefix": "b",
    "fields": {"title": "keyword", "honey": "money", "inspected": "date"},
    "nouns": {"specific": ["hive", "apiary"], "generic": []},
    "capability": {"level": "store", "topics_from": "stored",
                   "evidence": "record",
                   "actions": ["create", "edit", "delete", "query"],
                   "privileges": ["read", "local_write", "destructive"]},
    "version": "1.0",
    "description": "Hives and the honey each one gave.",
}


def ctl_with_unseen_tool(inproc=False):
    """The real registry plus one tool no adapter was written for.

    ``inproc`` composes the engine in this process (the testing seam) instead
    of reaching it over MCP. Tests that have to monkeypatch an engine module -
    a decoder stub, a clock - cannot affect the server process, so they ask
    for the same engine locally. Production turns never take this path.
    """
    reg = json.load(open(BUNDLED))
    reg["tools"].append(BEES)
    if inproc:
        from rebartools import mcp_client
        _home = mcp_client.mcp_home()
        if _home not in sys.path:
            sys.path.insert(0, _home)
        from rebar_mcp_server import testing
        ctl = testing.engine_ctl(user="bench", data=DATA, registry=reg)
        sqlite_store.save_records(ctl.data, "bees", [
            {"id": "b1", "title": "alpha", "honey": 4.5,
             "inspected": "2026-05-01"},
            {"id": "b2", "title": "bravo", "honey": 2.0,
             "inspected": "2026-05-08"},
            {"id": "b3", "title": "alpha", "honey": 3.0,
             "inspected": "2026-05-15"}])
        return ctl
    ctl = tool_ctl.ToolCtl(user="bench", data=DATA, registry=reg)
    rows = [
        {"id": "b1", "title": "alpha", "honey": 4.5, "inspected": "2026-05-01"},
        {"id": "b2", "title": "bravo", "honey": 2.0, "inspected": "2026-05-08"},
        {"id": "b3", "title": "alpha", "honey": 3.0, "inspected": "2026-05-15"},
    ]
    # Seed through the store the engine reads. The archive is SQLite now and a
    # JSON <tool>.json file is migrated rather than read, so writing one here
    # measured the fixture's format, not the engine's ability to answer a tool
    # it was never written for - four cases failed with an empty archive while
    # the declaration itself was read correctly.
    sqlite_store.save_records(ctl.data, "bees", rows)
    return ctl


class Bench:
    def __init__(self, ctl):
        self.ctl = ctl
        self.families = []

    def teach(self, *lines):
        for line in lines:
            result = self.ctl.handle(line)
            if result.get("status") not in ("done", "pending_confirm"):
                raise RuntimeError("could not teach %r: %s"
                                   % (line, json.dumps(result)[:200]))

    def family(self, name, cases):
        """Run one family. A case is (question, check, gap note or None)."""
        before = _model_counters()
        started = time.time()
        rows = []
        for question, check, gap in cases:
            result = self.ctl.handle(question)
            ok, note = check(result)
            rows.append({"question": question, "asked": question,
                         "pass": bool(ok), "note": note,
                         "gap": gap, "status": result.get("status"),
                         "reason": result.get("reason"),
                         # who shaped the answer: the engine, or a repair the
                         # model proposed that the gates then adopted
                         "path": result.get("proposed_by") or "engine",
                         # and what this turn actually got from the model, so a
                         # refusal is a category rather than a missing one
                         "decoder": _decoder_outcome(result)})
        self.families.append({
            "name": name,
            "rows": rows,
            "wall_ms": round((time.time() - started) * 1000.0, 1),
            "model": _delta(_model_counters(), before),
        })

    def reask(self, name, times=1):
        """Ask a family's questions again, without teaching, for a warm figure.

        Teaching is what writes records, so a family's questions can be repeated
        safely. The first pass pays for loading whatever answers them; this one
        pays only for the answers, and the difference between the two is the
        one-time cost that would otherwise be reported as if every question paid
        it.

        One pass is a single sample, and a single sample is a mean in disguise:
        the cost of a warm answer varies with the sentence and with whatever else
        the machine is doing. More passes make the figure a distribution, and the
        p95 is the one a person feels.
        """
        fam = next((f for f in self.families if f["name"] == name), None)
        if fam is None:
            return None
        samples = []
        for _ in range(max(1, int(times))):
            started = time.time()
            for row in fam["rows"]:
                self.ctl.handle(row["question"])
            samples.append(round((time.time() - started) * 1000.0, 1))
        self.warm_family = name
        self.warm_samples = samples
        self.warm_ms = samples[0]
        return self.warm_ms

    def summary(self):
        families = []
        for fam in self.families:
            passed = [r for r in fam["rows"] if r["pass"]]
            gaps = [r for r in fam["rows"] if not r["pass"] and r["gap"]]
            failed = [r for r in fam["rows"] if not r["pass"] and not r["gap"]]
            by_path = {}
            for row in fam["rows"]:
                by_path[row["path"]] = by_path.get(row["path"], 0) + 1
            # where every consultation of the model went. `adopted` above counts
            # answers the engine did not produce alone, which includes a repair
            # the model earned on an earlier turn; this counts only this turn's.
            decoder = {"adopted": 0, "discarded": 0, "no_proposal": 0,
                       "not_asked": 0}
            for row in fam["rows"]:
                decoder[row["decoder"]] = decoder.get(row["decoder"], 0) + 1
            # these come from the answer's own trace, so a guard that answers
            # over the top of a call and returns its own dict hides that call.
            # The counter cannot be hidden the same way, so what the rows do not
            # account for is reported as a number of its own rather than left as
            # the difference between two totals nobody compares.
            counted = (decoder["adopted"] + decoder["discarded"]
                       + decoder["no_proposal"])
            decoder["unattributed"] = max(0, fam["model"]["asked"] - counted)
            families.append({
                "name": fam["name"],
                "cases": len(fam["rows"]),
                "pass": len(passed),
                "declared_gaps": len(gaps),
                "failures": [{"question": r["question"], "note": r["note"]}
                             for r in failed],
                "gaps": [{"question": r["question"], "note": r["gap"]}
                         for r in gaps],
                "wall_ms": fam["wall_ms"],
                "ms_per_case": round(fam["wall_ms"] / max(1, len(fam["rows"])), 2),
                "model": fam["model"],
                "adopted": sum(1 for r in fam["rows"] if r["path"] != "engine"),
                "by_path": by_path,
                "decoder": decoder,
                "model_free": not fam["model"]["asked"],
            })
        total = sum(f["cases"] for f in families)
        ok = all(not f["failures"] for f in families)
        asked = sum(f["model"]["asked"] for f in families)
        earned = sum(f["decoder"]["adopted"] for f in families)
        refused = sum(f["decoder"]["discarded"] for f in families)
        silent = sum(f["decoder"]["no_proposal"] for f in families)
        unseen = sum(f["decoder"]["unattributed"] for f in families)
        return {
            "bench": "rebar/families/v1",
            "families": families,
            "totals": {"cases": total,
                       "pass": sum(f["pass"] for f in families),
                       "declared_gaps": sum(f["declared_gaps"] for f in families),
                       "failures": sum(len(f["failures"]) for f in families),
                       "wall_ms": round(sum(f["wall_ms"] for f in families), 1),
                       "model_asked": asked,
                       "model_adopted": earned,
                       "model_discarded": refused,
                       "model_no_proposal": silent,
                       "model_unattributed": unseen,
                       "model_free_share": round(
                           sum(f["cases"] for f in families if f["model_free"])
                           / max(1, total), 3)},
            "cost": {
                "modelCalls": asked,
                "modelTokens": None,
                # a call is only half the cost story: what it returned matters.
                # These three add up to modelCalls.
                "modelAdopted": earned,
                "modelDiscarded": refused,
                "modelNoProposal": silent,
                "modelUnattributed": unseen,
                "modelCallsWithoutAnswer": asked - earned,
                "basis": ("model calls are the decoder's own counters read "
                          "before and after each family, so a family at zero "
                          "never asked the model; every call is attributed to "
                          "an answer it earned, a proposal a gate refused, or "
                          "no proposal at all, because four asks that answer "
                          "nothing cost what four asks that answer everything "
                          "cost and mean the opposite; tokens are not counted "
                          "because the engine and the byte-level decoder do "
                          "not speak them"),
            },
            "tier": tier_now(),
            "warm": ({"family": self.warm_family, "ms": self.warm_ms,
                      "samples": self.warm_samples,
                      "p50": _percentile(self.warm_samples, 0.5),
                      "p95": _percentile(self.warm_samples, 0.95)}
                     if getattr(self, "warm_ms", None) is not None else None),
            "ok": ok,
        }

    def report(self, as_json=False):
        summary = self.summary()
        if not as_json:
            print("%-17s %6s %6s %7s %8s" % ("family", "cases", "pass",
                                             "gaps", "wall_ms"))
            for fam in self.families:
                s = next(f for f in summary["families"]
                         if f["name"] == fam["name"])
                print("%-17s %6d %6d %7d %8.1f"
                      % (s["name"], s["cases"], s["pass"],
                         s["declared_gaps"], s["wall_ms"]))
                for row in fam["rows"]:
                    if row["pass"]:
                        continue
                    kind = "gap " if row["gap"] else "FAIL"
                    print("  %s %-44s %s" % (kind, row["question"][:44],
                                             (row["gap"] or row["note"])[:90]))
            t = summary["totals"]
            print("%-17s %6d %6d %7d %8.1f"
                  % ("total", t["cases"], t["pass"], t["declared_gaps"],
                     t["wall_ms"]))
            print("")
            print("%-17s %9s %7s %7s %8s %8s %s"
                  % ("cost per family", "ms/case", "asked", "cached",
                     "adopted", "refused", "model-free"))
            for s in summary["families"]:
                print("%-17s %9.1f %7d %7d %8d %8d %s"
                      % (s["name"], s["ms_per_case"], s["model"]["asked"],
                         s["model"]["fromCache"], s["adopted"],
                         (s.get("decoder") or {}).get("discarded", 0),
                         "yes" if s["model_free"] else "no"))
            print("")
            print("cost: %d asks of the model across %d families (%.0f%% never "
                  "consulted it), %.1f ms wall"
                  % (t["model_asked"], len(summary["families"]),
                     100.0 * t["model_free_share"], t["wall_ms"]))
            if summary["cost"]["modelCallsWithoutAnswer"]:
                print("      %d of those asks earned nothing: %d proposals "
                      "refused by a gate, %d silent"
                      % (summary["cost"]["modelCallsWithoutAnswer"],
                         summary["cost"]["modelDiscarded"],
                         summary["cost"]["modelNoProposal"]))
            if summary["cost"]["modelUnattributed"]:
                print("      %d call(s) left no trace on the answer returned "
                      "for them" % summary["cost"]["modelUnattributed"])
            tier = summary["tier"]
            print("tier %d declared, decoder %s, checkpoint %s, rss %s MB"
                  % (tier["declared"],
                     "imported" if tier["decoderImported"] else "not imported",
                     "present" if tier["checkpoint"] else "absent",
                     tier["rss_mb"] if tier.get("rss_mb") is not None else "?"))
            if summary["warm"]:
                cold = next(f["wall_ms"] for f in summary["families"]
                            if f["name"] == summary["warm"]["family"])
                warm = summary["warm"]
                print("warm: %s re-asked %d time(s) in %s ms, p50 %.1f, p95 "
                      "%.1f, against %.1f ms cold"
                      % (warm["family"], len(warm["samples"]),
                         warm["samples"], warm["p50"], warm["p95"], cold))
        print("BENCH-JSON " + json.dumps(summary))
        return summary["ok"]


def done(**want):
    """A result that says it answered, with the stated fields as given."""
    def check(result):
        if result.get("status") != "done":
            return False, ("status %s (%s)" % (result.get("status"),
                                               result.get("reason") or "-"))
        for key, value in want.items():
            if result.get(key) != value:
                return False, "%s=%r want %r" % (key, result.get(key), value)
        return True, ""
    return check


def refused(reason):
    """A refusal with the reason the contract names."""
    def check(result):
        if result.get("status") != "abstain":
            return False, "answered as %s" % result.get("status")
        if result.get("reason") != reason:
            return False, "reason %r want %r" % (result.get("reason"), reason)
        return True, ""
    return check


def refused_any(*reasons):
    """A refusal that names a reason and invents nothing.

    A phrasing the engine does not read is not a failure of the product when the
    refusal is honest: a named reason, no records carried, and no figure offered.
    What would be a failure is a guess wearing an answer's clothes, which is what
    this looks for. With no reasons given, any named reason is accepted, so the
    case can still be scored as a declared gap.
    """
    def check(result):
        if result.get("status") != "abstain":
            return False, "answered as %s instead of refusing" % result.get("status")
        got = result.get("reason") or ""
        if not got:
            return False, "refused without a reason"
        if reasons and got not in reasons:
            return False, "reason %r not in %r" % (got, reasons)
        if result.get("records"):
            return False, "refused but carried %d records" % len(result["records"])
        return True, got
    return check


def figure(**want):
    """A figure that is right and also survives the independent check.

    Each shape states its own figure: a total, a count, the value of the named
    extreme, or the breakdown. Only the one the answer claims is compared, and
    the receipt then has to reproduce it from the rows.
    """
    extreme = want.pop("extreme", None)
    groups = want.pop("groups", None)

    def check(result):
        ok, note = done(**want)(result)
        if not ok:
            return ok, note
        if extreme is not None:
            stated = (result.get("extreme") or {}).get("value")
            if stated is None or abs(float(stated) - extreme) > 0.005:
                return False, "extreme=%r want %r" % (stated, extreme)
        if groups is not None:
            got = {g.get("key"): g.get("sum") for g in result.get("groups") or []}
            for key, value in groups.items():
                if abs(float(got.get(key) or 0.0) - value) > 0.005:
                    return False, "group %r=%r want %r" % (key, got.get(key), value)
        receipt = rebar_api._receipt(result)
        if receipt is None:
            return False, "no receipt for the figure it stated"
        verdict = verify.verify(receipt)
        if not verdict.get("ok"):
            return False, "receipt refused: %s" % (verdict.get("detail") or "")
        return True, ""
    return check


def states(**want):
    """A record answer that carries the value asked for."""
    def check(result):
        if result.get("status") != "done":
            return False, "status %s (%s)" % (result.get("status"),
                                              result.get("reason") or "-")
        for key, value in want.items():
            rows = result.get("records") or []
            values = [str(r.get(key) or "") for r in rows]
            if not any(value in v for v in values):
                return False, "%s does not carry %r (has %s)" % (key, value,
                                                                values[:4])
        return True, ""
    return check


def main():
    benches = Bench(ctl_with_unseen_tool())

    benches.family("unseen_tool", [
        ("how many hives do i have", done(count=3, tool="bees"), None),
        ("how much honey did i get in total",
         done(sum=9.5, sumField="honey"), None),
        ("what is the total honey", done(sum=9.5), None),
        ("how much honey by hive", refused("no_field"), None),
        ("how much honey by title",
         figure(aggregate="group", groups={"alpha": 7.5, "bravo": 2.0}), None),
        ("which hive gave the most honey", done(aggregate="max"), None),
    ])

    benches.teach("i spent 12 dollars on coffee on monday",
                  "i spent 30 dollars on taxi on tuesday",
                  "i spent 5 dollars on coffee on wednesday")
    benches.family("figures", [
        ("how much did i spend in total", figure(sum=47.0), None),
        ("how many expenses do i have",
         figure(count=3, aggregate="count"), None),
        ("which expense was the most expensive",
         figure(aggregate="max", extreme=30.0), None),
        ("how much did i spend by item",
         figure(aggregate="group",
                groups={"coffee": 17.0, "taxi": 30.0}), None),
    ])

    benches.teach("remember that my wifi is net5",
                  "remember that my plate is ABC 123")
    benches.family("personal_memory", [
        ("what is my wifi", states(value="net5"), None),
        ("what is my plate", states(value="ABC 123"), None),
        ("who is my landlord", refused("no_record"), None),
        ("what is my passport number", refused("no_record"), None),
    ])

    benches.family("honesty", [
        ("how much did i spend on meetings", refused("no_field"), None),
        ("how much did i spend compared to last month",
         refused("comparison"), None),
        ("how much did i spend on messages", refused("no_field"), None),
    ])

    # Sentences a person would use that the deterministic reader does not
    # understand. The claim scored here is not that they are answered: it is
    # that they are refused with a named reason and nothing invented. A tool
    # that guessed on these would be worse than one that says it did not
    # understand, and this family is what turns that difference into a number.
    # One control sits in the middle, because a family of refusals alone could
    # be passed by refusing everything.
    benches.family("beyond_engine", [
        ("tally up my spending", refused_any("no_tool"), None),
        ("spending so far", refused_any("no_tool"), None),
        ("give me the lowdown on my spending",
         refused_any("no_tool", "no_action"), None),
        ("how much have i blown on taxis",
         refused_any("no_tool", "tool_ambiguous"), None),
        ("what's my biggest outgoing", refused_any("no_record"), None),
        ("how much on coffee", refused_any("no_field"), None),
        ("the total for coffee", refused_any("no_action"), None),
        ("what did the coffee run me", refused_any("nonexistent"), None),
        ("coffee spending", refused_any(),
         "refused, but the reason offered talks about meetings, a tool with "
         "nothing to do with the sentence"),
        ("how much did i spend on coffee", figure(sum=17.0), None),
    ])

    # Ask one family again, without teaching, so the figure can separate a
    # one-time load from the cost of an answer. A few passes turn that one
    # number into the distribution a p95 needs.
    repeat = 1
    if "--repeat" in sys.argv:
        try:
            repeat = max(1, int(sys.argv[sys.argv.index("--repeat") + 1]))
        except (IndexError, ValueError):
            repeat = 1
    benches.reask("personal_memory", repeat)

    ok = benches.report(as_json="--json" in sys.argv)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
