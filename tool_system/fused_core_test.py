#!/usr/bin/env python3
"""Gates for the fused core (organ/fused_core.py).

Every gate is a property the mechanism promises, not a number it happened to
produce: the deterministic default stays off, another owner's memory never
reaches the encoding, guidance can never ground a value, the grammar only
closes a prefix of slots, and a failed adapter or bundle falls back instead of
raising into the turn.

Needs no checkpoint and no organ binary: the slots, encoding, grammar and
selection are pure functions. Decoder-backed measurements live in
fused_core_eval.py.

Run: python3 fused_core_test.py
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ["REBAR_TOTEM"] = "0"
os.environ.pop("REBAR_FUSED_CORE", None)
os.environ.pop("REBAR_FUSED_ADAPTER", None)

from core_py.reason_context import ContextEnvelope, ContextItem  # noqa: E402
from organ import fused_core as fc  # noqa: E402
from organ.contract import check_slots, slot_report  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %-58s %s" % ("PASS" if cond else "FAIL", name, str(note)[:100]))
    if not cond:
        fails += 1


# ------------------------------------------------------------------ modes
gate("default is the deterministic path", fc.modes() == frozenset())
os.environ[fc.ENV] = "all"
gate("all enables every mode", fc.modes() == frozenset(fc.MODES))
os.environ[fc.ENV] = "all,-select"
gate("-name removes one", fc.modes() == frozenset(fc.MODES) - {"select"})
os.environ[fc.ENV] = "off"
gate("off is the explicit opt-out", fc.modes() == frozenset())
os.environ[fc.ENV] = "bogus"
gate("an unknown word enables nothing", fc.modes() == frozenset())
os.environ.pop(fc.ENV, None)

# --------------------------------------------------------------- typed text
b = fc.from_text("i spent 16.5 dollars on ferry on 2026-12-18 at 7pm")
kinds = {(s.ftype, s.value) for s in b.values()}
gate("text declares amount, date and time",
     ("amount", "16.5") in kinds and ("date", "2026-12-18") in kinds
     and ("time", "7pm") in kinds, kinds)
gate("text values are the user's authority",
     all(s.authority == "user" for s in b.values()))
gate("a bare number with no measure is not an amount",
     not fc.from_text("order 3 boxes").by_name("amount"))


# --------------------------------------------------------------- envelope
def item(kind, text, sid, key=None, value=None, owner=None, ts=None,
         stale=False, score=0.5):
    return ContextItem(source_id=sid, kind=kind, text=text, key=key,
                       value=value, owner=owner, ts=ts, stale=stale,
                       meta={"score": score})


env = ContextEnvelope(query="wifi password", items=[
    item("record", "wifi is net7", "record:facts:1", key="wifi", value="net7"),
    item("record", "wifi is net5", "record:facts:2", key="wifi", value="net5",
         stale=True),
    item("record", "secret is hunter2", "record:facts:3", key="secret",
         value="hunter2", owner="other"),
    item("document", "the router label says net7", "doc:p1:2", key="wifi"),
    item("imprint", "the owner prefers net7", "imprint:1", key="pref",
         value="net7"),
    item("organ", "public fact", "organ:1", key="city", value="Montevideo"),
])
eb = fc.from_envelope(env, user="default")
gate("another owner's record is dropped before encoding",
     not any(s.value == "hunter2" for s in eb.slots)
     and eb.dropped.get("private") == 1, eb.dropped)
eanon = fc.from_envelope(env, user=None)
gate("an unnamed user's envelope drops owned items",
     not any(s.value == "hunter2" for s in eanon.slots), eanon.dropped)
gate("record values are citable",
     [s.authority for s in eb.by_name("wifi")] == ["record"])
gate("imprint is guidance, never citable",
     eb.memories() and not any(s.citable for s in eb.memories()))
gate("document is evidence",
     eb.evidence() and eb.evidence()[0].authority == "document")
gate("a stale entry adds a verification slot",
     any(v.value == "stale" for v in eb.verifications()))
gate("organ facts keep the organ authority",
     eb.by_name("city") and eb.by_name("city")[0].authority == "organ")


# ------------------------------------------------------------------ encode
long_env = ContextEnvelope(query="q", items=[
    item("record", "k%d is v%d" % (i, i), "record:r:%d" % i,
         key="k%d" % i, value="v%d" % i) for i in range(10)])
lb = fc.from_envelope(long_env, user="default")
line = fc.encode(lb, max_chars=120)
gate("encoding respects the character budget", len(line) <= 120, len(line))
gate("encoding is deterministic", line == fc.encode(lb, max_chars=120))
gate("encoding keeps whole slots", all("=" in p for p in
                                      line[len("fused:"):].split(";")))
gate("a smaller budget drops slots, never cuts one",
     len(fc.encode(lb, max_chars=60)) <= 60)
gate("the most important slot is nearest the query",
     fc.encode(fc.Bundle(slots=[
         fc.value_slot("amount", "42", "r1", authority="user"),
         fc.memory_slot("pref", "dark", "m1")]), max_chars=200)
     .endswith("v:amount=42"))
gate("empty bundle encodes to nothing", fc.encode(fc.Bundle()) == "")
os.environ[fc.PROMPT_ENV] = "not-a-number"
gate("a malformed prompt budget falls back, not to empty",
     fc.encode(lb) != "")
os.environ[fc.PROMPT_ENV] = "-5"
gate("a negative prompt budget is bounded, not unbounded",
     len(fc.encode(lb)) <= 1)
os.environ.pop(fc.PROMPT_ENV, None)

# --------------------------------------------------------------- matching
gate("a title slot is not a time slot",
     fc._slot_family("title", (("lit", "i took my "), ("slot", "title"),
                              ("lit", " at "), ("slot", "time")), 1)
     == "text")
gate("a t slot is a time slot",
     fc._slot_family("t", (("lit", " at "), ("slot", "t")), 1) == "time")
gate("a meeting with slot is a person",
     fc._slot_family("p", (("lit", "meeting with "), ("slot", "p")), 1)
     == "person")

# A text field is not a rival of another text field just because both are
# text; the hard-negative list is opt-in so the gym/thinkpad repair cannot
# come back through the default path.
rb = fc.Bundle()
rb.add(fc.value_slot("value", "thinkpad", "record:1", authority="record"))
rb.add(fc.value_slot("key", "gym", "record:1", authority="record"))
rsegs = [("lit", "remember that my "), ("slot", "c"), ("lit", " is "),
         ("slot", "v")]
gate("a text field is not a rival by family alone",
     [c.value for c in fc.candidates_for("remember that my {c} is {v}", rb, 3,
                                        rsegs, command=False)] == ["thinkpad"])
gate("rivals exposes the hard negative on request",
     {c.value for c in fc.candidates_for("remember that my {c} is {v}", rb, 3,
                                        rsegs, command=False, rivals=True)}
     == {"thinkpad", "gym"})
tb = fc.Bundle()
tb.add(fc.value_slot("amount", "42", "r1", authority="record"))
tb.add(fc.value_slot("cost", "19", "r2", authority="record"))
gate("a typed synonym is still a rival",
     {c.value for c in fc.candidates_for(
         "i spent {n} dollars", tb, 1, [("lit", "i spent "), ("slot", "n")],
         command=False)} == {"42", "19"})
gate("field_match reads the template field, not the gold",
     fc.features("42", "", fc.value_slot("amount", "42", "r1"),
                 fc.Bundle(), field="n")["field_match"] == 1.0
     and fc.features("42", "", fc.value_slot("cost", "42", "r1"),
                     fc.Bundle(), field="n")["field_match"] == 0.0)

# --------------------------------------------------------------- specialize
sb = fc.Bundle()
sb.add(fc.value_slot("time", "19:45", "request", authority="user"))
spec = fc.specialize(["log my {m} dose at {t}"], sb)
gate("an open earlier slot stops specialisation",
     spec == ["log my {m} dose at {t}"], spec)
sb.add(fc.value_slot("m", "ibuprofen", "memory:1", authority="memory"))
spec = fc.specialize(["log my {m} dose at {t}"], sb)
gate("a closed prefix is specialised",
     spec == ["log my ibuprofen dose at 19:45"], spec)


class _Brace:
    pass


sb2 = fc.Bundle()
sb2.add(fc.value_slot("item", "a{b}", "request", authority="user"))
gate("a value with template syntax never becomes a literal",
     fc.specialize(["add {item} to my list"], sb2)
     == ["add {item} to my list"])
gate("no candidates leaves the grammar unchanged",
     fc.specialize(["add {item} to my list"], fc.Bundle())
     == ["add {item} to my list"])

many = fc.Bundle()
for i in range(8):
    many.add(fc.value_slot("item", "thing%d" % i, "r:%d" % i,
                           authority="record"))
capped = fc.specialize(["add {item} to my list"], many, cap=3)
gate("the hard union is capped", len(capped) <= 3, len(capped))
soft = fc.specialize(["add {item} to my list"], many, cap=8, keep=2)
gate("the soft cap keeps fewer variants", len(soft) == 2, len(soft))

# ------------------------------------------------------------------ select
sel_b = fc.from_text("log my ibuprofen dose at 19:45")
prop = "log my ibuprofen dose at 14:30"
templates = ["log my {m} dose at {t}"]
new, decisions = fc.select(sel_b, prop, templates,
                           context="log my ibuprofen dose at 19:45")
gate("selection re-picks the typed value", new.endswith("19:45"), new)
gate("selection records why", decisions and decisions[0]["now"] == "19:45")
gate("selection is deterministic",
     fc.select(sel_b, prop, templates,
               context="log my ibuprofen dose at 19:45")[0] == new)
gate("selection never invents bytes outside the source",
     fc.select(sel_b, prop, templates, context="")[0] == prop)
os.environ[fc.MARGIN_ENV] = "nan"
gate("a non-finite margin is refused, not always-replace",
     fc._margin() == 0.0)
os.environ.pop(fc.MARGIN_ENV, None)

# ---------------------------------------------------------------- verify
vb = fc.Bundle()
vb.add(fc.value_slot("item", "yogurt", "record:1", authority="record"))
v_ev = fc.verify(vb, "add yogurt to my shopping list",
                 ["add {a} to my shopping list"], source="add it to my list",
                 allow_evidence=True)
gate("evidence-backed value verifies on the answer surface",
     v_ev["ok"] and v_ev["slots"][0]["grounded_by"] == "fused", v_ev)
v_tx = fc.verify(vb, "add yogurt to my shopping list",
                 ["add {a} to my shopping list"], source="add it to my list")
gate("the same value is refused on the command surface", not v_tx["ok"])
v_mem = fc.Bundle()
v_mem.add(fc.memory_slot("item", "yogurt", "imprint:1", authority="imprint"))
v_m = fc.verify(v_mem, "add yogurt to my shopping list",
                ["add {a} to my shopping list"], source="add it to my list",
                allow_evidence=True)
gate("guidance-only memory never grounds", not v_m["ok"], v_m)
v_ok = fc.verify(fc.Bundle(), "add milk to my shopping list",
                 ["add {a} to my shopping list"],
                 source="add milk to my shopping list")
gate("a value in the user's words verifies", v_ok["ok"], v_ok)

# ----------------------------------------------------------------- adapter
lin = fc.LinearAdapter(weights={"exact_cur": 2.0}, bias=0.5)
gate("a linear adapter is a weighted sum",
     lin.score({"exact_cur": 1.0, "other": 9.0}) == 2.5)
tmp = tempfile.mkdtemp(prefix="fused_adapter_")
path = os.path.join(tmp, "a.json")
json.dump(lin.to_dict(), open(path, "w"))
os.environ[fc.ADAPTER_ENV] = path
gate("an adapter file round-trips", fc.adapter().score({"exact_cur": 1.0})
     == 2.5)
open(path, "w").write("{not json")
os.environ[fc.ADAPTER_ENV] = path + "x"
gate("a missing adapter falls back to the prior",
     fc.adapter().score({"exact_cur": 1.0}) == fc.DEFAULT_WEIGHTS["exact_cur"])
os.environ.pop(fc.ADAPTER_ENV, None)

# ------------------------------------------------------------------ answer
ab = fc.Bundle()
ab.add(fc.value_slot("wifi", "net7", "record:1", authority="record"))
gate("a single candidate answers", fc.answer("wifi", ab)["answer"] == "net7")
ab2 = fc.Bundle()
ab2.add(fc.value_slot("wifi", "net7", "record:1", authority="record"))
ab2.add(fc.value_slot("wifi", "net5", "record:2", authority="record"))
gate("undated disagreement refuses",
     fc.answer("wifi", ab2).get("reason") == "conflicting_sources")
ab3 = fc.Bundle()
ab3.add(fc.value_slot("wifi", "net5", "record:1", authority="record", ts=1))
ab3.add(fc.value_slot("wifi", "net7", "record:2", authority="record", ts=2))
gate("a dated disagreement corrects to the newest",
     fc.answer("wifi", ab3)["answer"] == "net7")
gate("no memory refuses", fc.answer("wifi", fc.Bundle()).get("reason")
     == "no_relevant_memory")

# ------------------------------------------------------------- fallback
class _Broken:
    user = "default"


broken = fc.bundle_for(_Broken(), "add milk", {"record": object()},
                       envelope=object())
gate("a malformed turn yields a bundle, never an exception",
     isinstance(broken, fc.Bundle) and broken.query == "add milk")


# ---------------------------------------------- contract refactor parity
cases = [
    ("add milk to my list", "add milk to my list", "add {a} to my list"),
    ("add milk to my list", "add juice to my list", "add {a} to my list"),
    ("i spent 42 dollars", "i spent 24 dollars", "i spent {n} dollars on {b}"),
    ("schedule at 5pm", "schedule at 5:45pm", "schedule at {t}"),
    ("my a is a", "my a is a", "my {c} is {v}"),
]
parity = True
for source, proposal, template in cases:
    rep = slot_report(source, proposal, template)
    ok, why, fixes = check_slots(source, proposal, template)
    if (ok, why) != (rep["ok"], rep["reason"]) or fixes != []:
        parity = False
gate("slot_report and check_slots agree on every case", parity)
gate("a report names the failing slot",
     slot_report("add milk to my list", "add juice to my list",
                 "add {a} to my list")["slots"][0]["slot"] == "a")

print("FUSED-CORE-OK" if not fails else "FUSED-CORE-FAIL %d" % fails)
sys.exit(1 if fails else 0)
