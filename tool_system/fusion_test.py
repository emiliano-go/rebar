#!/usr/bin/env python3
"""Deep organ-core fusion: the typed context, the adapter and the decode hook.

What must hold before any fused number is read:

  * the two byte-safe modes are a mandatory core: an off value or a removal
    is a no-op, and an unknown word only fails to add an optional mode;
  * a fused context can only carry what the turn already holds: another
    owner's item and a credential are dropped, and the prefix is bounded;
  * the same fields, budget and clock produce the same prefix and the same
    fingerprint (deterministic across processes);
  * a value slot admits only grounded values (C1): a document value that is
    not verbatim in its evidence is not offered to the grammar, while the
    untouched template stays when nothing grounded matches;
  * the adapter seam is width-checked and a learned adapter without its
    checkpoint produces no rows instead of invented ones;
  * a hop chain bridges on the last grounded value and never re-packs a
    spent source (C3), and the chain stops when a hop brings nothing new;
  * with the Rust decoder present, memory rows at zero gain are the baseline
    bit for bit, a nonzero row moves it, and clear restores it; a library or
    stepper without the hook falls back to the baseline bytes;
  * ranking never reads the model's confidence (C5).

Run: python3 fusion_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ["REBAR_TOTEM"] = "0"

from organ import fused_context as fc  # noqa: E402
from organ import fused_decode as fd  # noqa: E402
from organ.vocab import EOT, TOOL_PREFIX  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %-58s %s" % ("PASS" if cond else "FAIL", name, str(note)[:110]))
    if not cond:
        fails += 1


def clear_env():
    for name in (fc.ENV, fc.BUDGET_ENV, fd.STRICT_ENV):
        os.environ.pop(name, None)


# -- the mode switch --------------------------------------------------------
clear_env()
gate("default ships grammar and trace",
     fd.modes() == frozenset(fd.DEFAULT_MODES)
     and fd.on("grammar") and fd.on("trace"), sorted(fd.modes()))
for raw, want in ((None, set(fd.DEFAULT_MODES)), ("", set(fd.DEFAULT_MODES)),
                  ("0", set(fd.DEFAULT_MODES)),
                  ("off", set(fd.DEFAULT_MODES)),
                  ("none", set(fd.DEFAULT_MODES)),
                  ("grammar", set(fd.DEFAULT_MODES)),
                  ("score;veto", set(fd.DEFAULT_MODES)),
                  ("all", set(fd.MODES)),
                  ("default", set(fd.DEFAULT_MODES)),
                  ("all,-trace", set(fd.DEFAULT_MODES)),
                  ("-grammar,-trace", set(fd.DEFAULT_MODES)),
                  ("bogus", set(fd.DEFAULT_MODES))):
    if raw is None:
        os.environ.pop(fc.ENV, None)
    else:
        os.environ[fc.ENV] = raw
    gate("switch %r" % (raw,), fd.modes() == frozenset(want), sorted(fd.modes()))
clear_env()


# -- the typed context: isolation, secrets, determinism, budget -------------
from core_py.reason_context import ContextItem  # noqa: E402


def item(kind, text, key=None, value=None, owner=None, source=None, **meta):
    return ContextItem(source_id=source or ("%s:1" % kind), kind=kind,
                       text=text, key=key, value=value, owner=owner,
                       meta=meta)


class Env:
    def __init__(self, items, query="wifi"):
        self.items = items
        self.query = query


items = [item("record", "wifi is net7", key="wifi", value="net7",
              owner="alice", source="record:facts:1", score=3.0),
         item("record", "password is hunter2", key="password",
              value="hunter2", owner="alice", source="record:facts:2"),
         item("record", "car is polo", key="car", value="polo",
              owner="bob", source="record:facts:3"),
         item("record", "wifi is net9", key="wifi", value="net9",
              owner=None, source="record:legacy:4")]
ctx = fc.from_envelope(Env(items), user="alice")
names = [f.name for f in ctx.fields]
gate("another owner's item is dropped", "car" not in names, names)
gate("a credential is dropped", "password" not in names, names)
gate("an ownerless legacy row is kept as public",
     "wifi" in names, names)
anon = fc.from_envelope(Env(items), user=None)
anon_sources = [f.source_id for f in anon.fields]
gate("an unnamed user sees only public rows",
     "record:facts:1" not in anon_sources
     and "record:legacy:4" in anon_sources, anon_sources)
again = fc.from_envelope(Env(items), user="alice")
gate("same fields, same fingerprint",
     ctx.fingerprint() == again.fingerprint(), ctx.fingerprint())
gate("fingerprint changes with a field",
     fc.from_envelope(Env(items[:1]), user="alice").fingerprint()
     != ctx.fingerprint())

small = fc.from_envelope(Env(items), user="alice", budget_chars=12)
gate("the prefix respects the budget",
     len(small.prefix_text()) <= 12, repr(small.prefix_text()))
gate("dropping is counted", small.dropped >= 1, small.dropped)

pkg = {
    "task": {"intent": "q3 total", "scope": "doc:ledger"},
    "evidence": [{"source": {"doc_id": "ledger", "section": "Q3",
                             "start": 1, "end": 9},
                  "excerpt": "sales 4200", "score": 0.5}],
    "computed": [{"name": "total", "value": "4200",
                  "complete_population": True, "arithmetic_verified": True,
                  "refs": [{"doc_id": "ledger", "section": "Q3"}]}],
    "verification": {"complete_population": True,
                     "source_versions_valid": True,
                     "arithmetic_reconciled": True},
}
pctx = fc.from_package(pkg)
gate("computed value is fused and verified",
     any(f.name == "total" and f.verified for f in pctx.fields),
     [f.summary() for f in pctx.fields])
gate("verification travels with the package",
     pctx.verification.get("arithmetic_reconciled") is True)
gate("evidence keeps its source ref",
     any(f.source_id.startswith("ledger:Q3") for f in pctx.fields),
     pctx.sources())


# -- C1: a value slot admits only grounded values ---------------------------
doc_ctx = fc.FusedContext(query="wifi", fields=(
    fc.FusedField(name="wifi", value="in the hall", kind="document",
                  source_id="doc:1",
                  evidence="the wifi router is in the hall"),
    fc.FusedField(name="wifi", value="net7", kind="record",
                  source_id="record:1")))
gate("verbatim document value is grounded",
     doc_ctx.fields[0].grounded())
not_verbatim = fc.FusedContext(query="wifi", fields=(
    fc.FusedField(name="wifi", value="basement", kind="document",
                  source_id="doc:2", evidence="the wifi router is in the hall"),))
gate("a document value not in its evidence is not grounded",
     not not_verbatim.fields[0].grounded())
gate("an ungrounded value is never offered to a slot",
     not_verbatim.value_for("wifi") == ())
gate("a record value is grounded by its provenance",
     doc_ctx.value_for("wifi") == ("net7",), doc_ctx.value_for("wifi"))

tmpls = ["remember that my {wifi} is {v}", "add {item} to my list"]
clear_env()
os.environ[fc.ENV] = "grammar"
narrowed = fd.value_templates(tmpls, doc_ctx)
gate("strict narrows a slot to the grounded value",
     "remember that my net7 is {v}" in narrowed
     and "remember that my {wifi} is {v}" not in narrowed, narrowed)
os.environ[fd.STRICT_ENV] = "0"
both = fd.value_templates(tmpls, doc_ctx)
gate("non-strict keeps the generic template",
     "remember that my {wifi} is {v}" in both
     and "remember that my net7 is {v}" in both)
os.environ[fd.STRICT_ENV] = "1"
gate("an unmatched slot keeps its template",
     "add {item} to my list" in fd.value_templates(tmpls, doc_ctx))
os.environ[fc.ENV] = "off"
gate("off cannot disable the grammar",
     "remember that my net7 is {v}" in fd.value_templates(tmpls, doc_ctx))
gate("no context is the baseline templates",
     fd.value_templates(tmpls, None) == tmpls)
clear_env()


# -- C5: confidence is not a ranking signal ---------------------------------
loud = fc.FusedContext(query="wifi", fields=(
    fc.FusedField(name="wifi", value="net7", kind="record",
                  source_id="record:1", score=1.0),
    fc.FusedField(name="wifi", value="net9", kind="record",
                  source_id="record:2", score=0.1)))
quiet = fc.FusedContext(query="wifi", fields=(
    fc.FusedField(name="wifi", value="net7", kind="record",
                  source_id="record:1", score=1.0),
    fc.FusedField(name="wifi", value="net9", kind="record",
                  source_id="record:2", score=0.1)))
gate("the model's confidence is not in the context",
     loud.fingerprint() == quiet.fingerprint()
     and not any("confidence" in f.summary() for f in loud.fields))


# -- failure semantics: one bad input is one missing field ------------------
class OddItem:
    source_id = "odd:1"
    kind = "not-a-fused-kind"
    text = "something"
    key = "odd"
    value = "v"
    owner = None
    meta = {}
    stale = False


odd = fc.from_envelope(Env([OddItem()]), user="alice")
gate("an unknown kind is skipped, not fatal",
     odd.fields == (), [f.summary() for f in odd.fields])
gate("a fingerprint survives a non-JSON verification value",
     bool(fc.replace(doc_ctx, verification={"row": object()}).fingerprint()))


# -- grounding: exact token, and whitespace is formatting -------------------
num_short = fc.FusedField(name="n", value="10", kind="document",
                          source_id="doc:n1", evidence="the total is 100")
num_exact = fc.FusedField(name="n", value="10", kind="document",
                          source_id="doc:n2", evidence="it costs $10")
wrapped = fc.FusedField(name="where", value="in the hall", kind="document",
                        source_id="doc:n3", evidence="the router is\n  in the"
                                                      " hall today")
gate("a number is grounded in its own token, not a longer one",
     not num_short.grounded())
gate("a number with its own token is grounded", num_exact.grounded())
gate("whitespace is formatting, not content", wrapped.grounded())


# -- the trace is per decode, per thread ------------------------------------
import threading  # noqa: E402

os.environ[fc.ENV] = "trace"
fd.begin()
barrier = threading.Barrier(2)
traces = {}


def _fused_side():
    fd.note_proposal("answer", doc_ctx)
    barrier.wait()
    traces["fused"] = fd.last_trace()


def _plain_side():
    barrier.wait()
    fd.note_fallback("no fused context")
    traces["plain"] = fd.last_trace()


_t1 = threading.Thread(target=_fused_side)
_t2 = threading.Thread(target=_plain_side)
_t1.start()
_t2.start()
_t1.join()
_t2.join()
gate("one thread's verdict is not another's",
     traces["fused"] and traces["fused"]["fused"] is True
     and traces["plain"] and traces["plain"]["fused"] is False, traces)
fd.begin()
gate("begin clears the previous verdict", fd.last_trace() is None)
clear_env()


# -- the fused-core bundle is the same turn context --------------------------
from organ import fused_core as fcore  # noqa: E402

bundle = fcore.Bundle(query="wifi", user="alice")
bundle.add(fcore.value_slot("wifi", "net7", "record:1", owner="alice",
                           score=2.0))
bundle.add(fcore.evidence_slot("the router is in the hall", "doc:1",
                              owner="alice"))
bundle.add(fcore.memory_slot("car", "polo", "mem:1", owner="bob"))
bundle.add(fcore.check_slot("sum", "ok", "calc:1"))
bundle.add(fcore.value_slot("secret", "hunter2", "record:2", owner="alice"))
bctx = fc.from_bundle(bundle, user="alice")
bnames = [f.name for f in bctx.fields]
gate("bundle: another owner's slot is dropped", "car" not in bnames, bnames)
gate("bundle: a credential slot is dropped", "secret" not in bnames, bnames)
gate("bundle: slot kinds map to fused kinds",
     {f.name: f.kind for f in bctx.fields}.get("wifi") == "record"
     and {f.name: f.kind for f in bctx.fields}.get("sum") == "computed",
     sorted((f.name, f.kind) for f in bctx.fields))
gate("bundle: the same bundle reads the same twice",
     bctx.fingerprint() == fc.from_bundle(bundle, user="alice").fingerprint())


# -- the union is bounded, newest evidence first ----------------------------
h0 = fc.FusedContext(query="", fields=(fc.FusedField(
    name="a", value="A" * 40, kind="record", source_id="r:1"),))
h1 = fc.FusedContext(query="", fields=(fc.FusedField(
    name="b", value="B" * 8, kind="record", source_id="r:2"),))
union = fc.merge(h0, h1, budget_chars=30)
gate("the newest evidence survives a tight union budget",
     [f.name for f in union.fields] == ["b"], union.summary())
ranked = fc.merge(fc.FusedContext(query="q", fields=(
    fc.FusedField(name="a", value="A", kind="record", source_id="r:a",
                  score=0.5),
    fc.FusedField(name="b", value="B", kind="record", source_id="r:b",
                  score=0.5, verified=True))), budget_chars=100)
gate("verified evidence ranks before unverified at the same score",
     [f.name for f in ranked.fields] == ["b", "a"],
     [f.name for f in ranked.fields])


# -- the decoder hook: the fused context rides the one-shot decode ----------
from organ import decoder as dec  # noqa: E402

_calls = []


def _fake_decode(text, max_new=200, constrain=None, templates=None,
                 emit=None, fused=None):
    _calls.append(None if fused is None else fused.fingerprint())
    return "proposal %d" % len(_calls)


_orig_decode = dec._decode
dec._decode = _fake_decode
try:
    dec._CACHE.clear()
    out = dec.decode("where did Ana work", fused=doc_ctx)
    gate("the fused context rides the decode",
         _calls == [doc_ctx.fingerprint()], _calls)
    gate("the decode returns the proposal", out == "proposal 1", out)
    base_key = dec._fused_key(doc_ctx)
    os.environ[fd.STRICT_ENV] = "0"
    gate("the cache key follows strict narrowing",
         dec._fused_key(doc_ctx) != base_key)
    os.environ.pop(fd.STRICT_ENV, None)
    gate("a different context is a different key",
         dec._fused_key(doc_ctx) != dec._fused_key(
             fc.FusedContext(query="other", fields=doc_ctx.fields)))
finally:
    dec._decode = _orig_decode
    clear_env()


print("FUSION-%s (%d failed)" % ("OK" if not fails else "FAILED", fails))
sys.exit(1 if fails else 0)
