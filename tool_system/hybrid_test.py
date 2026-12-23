"""Hybrid slot filling (organ/hybrid.py) through its own gates.

The decoder's known failure is substituting a memorized value for an
unseen one (fluoxetine -> ibuprofen); the copy gate then dead-ends the
turn. Hybrid repair re-picks an invented slot value as a verbatim span of
the person's words before the gate sees the proposal. These gates hold
the three contracts: invented values come back verbatim from the source,
values already in the source are never replaced, and anything that does
not align to a template passes through untouched (the gate decides).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

passed, failed = 0, 0


def gate(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print("PASS %s" % name)
    else:
        failed += 1
        print("FAIL %s | %s" % (name, detail))


from organ.hybrid import align, repair  # noqa: E402

# The registry canonicals this suite exercises, stated here instead of read
# from a decoder battery: the byte-level arm that used to ship them is gone.
TMPLS = [
    "add {item} to my shopping list",
    "remove {item} from my shopping list",
    "mark {item} as bought",
    "i spent {amount} dollars on {item}",
    "schedule a meeting with {person} on {day} at {time}",
]


def tmpl_with(*subs):
    for t in TMPLS:
        if all(s in t for s in subs):
            return t
    return None


# ---- alignment -----------------------------------------------------------
shop = tmpl_with("shopping list")
segs, vals = align("add milk to my shopping list", [shop]) if shop else (None, None)
gate("a filled template aligns to its segments",
     segs is not None and vals == ["milk"], (segs, vals))
gate("a misaligned proposal aligns to nothing",
     align("add milk somewhere else entirely", [shop]) is None if shop else True)

# ---- invented value re-picked verbatim -----------------------------------
if shop:
    new, fixes = repair("add miel to my shopping list",
                        "add milk to my shopping list", TMPLS)
    gate("an invented shopping value comes back as the person's word",
         new == "add miel to my shopping list" and fixes == [("milk", "miel")],
         (new, fixes))

# ---- verbatim value never replaced ---------------------------------------
if shop:
    src = "add milk and miel to my shopping list"
    new, fixes = repair(src, "add milk to my shopping list", TMPLS)
    gate("a value already in the source is kept, not re-picked",
         new == "add milk to my shopping list" and fixes == [], (new, fixes))

# ---- clean canonical value over a typo'd source is kept --------------------
# The copy gate accepts "milk" over "mlk" (edit distance 1); replacing it
# with the typo measured -22 exact on intent val. Only gate-failing
# values are re-picked.
if shop:
    new, fixes = repair("add mlk to my shopping list",
                        "add milk to my shopping list", TMPLS)
    gate("a clean value within the gate's edit allowance is kept",
         new == "add milk to my shopping list" and fixes == [], (new, fixes))

# ---- digits slot: the measure literal selects the run ---------------------
dollars = tmpl_with("dollars")
if dollars:
    src = "i spent 404 dollars on beowulf"
    new, fixes = repair(src, "i spent 999 dollars on zz", [dollars])
    gate("an invented amount is re-picked from the dollars run",
         "404 dollars" in new and ("999", "404") in fixes, (new, fixes))

# ---- multi-slot: invented person replaced, real date kept -----------------
meet = tmpl_with("meeting with")
if meet:
    src = "schedule a meeting with isla on friday at 3pm"
    prop = src.replace("isla", "ravi")
    new, fixes = repair(src, prop, TMPLS)
    gate("an invented person is re-picked; the real date stays",
         "isla" in new and "friday" in new and fixes == [("ravi", "isla")],
         (new, fixes))

# ---- template literals/stopwords are not slot values ----------------------
new, fixes = repair("120 dollars for medicine today",
                    "i spent 120 dollars on taxi", TMPLS)
gate("a stopword/template candidate does not outrank the slot value",
     new == "i spent 120 dollars on medicine"
     and fixes == [("taxi", "medicine")], (new, fixes))
new, fixes = repair("take harina off the list",
                    "remove honey from my shopping list", TMPLS)
gate("a literal word from the sentence is not re-picked as the value",
     new == "remove harina from my shopping list"
     and fixes == [("honey", "harina")], (new, fixes))
new, fixes = repair("flag azafrán as purchased", "mark salt as bought", TMPLS)
gate("a template 'as' does not shadow an accented value",
     new == "mark azafrán as bought" and fixes == [("salt", "azafrán")],
     (new, fixes))

# ---- passthrough cases -----------------------------------------------------
new, fixes = repair("add miel to my shopping list",
                    "some sentence no template covers", TMPLS)
gate("an unaligned proposal passes through untouched",
     new == "some sentence no template covers" and fixes == [], (new, fixes))
new, fixes = repair("", "add milk to my shopping list", TMPLS)
gate("an empty source passes through untouched",
     new == "add milk to my shopping list" and fixes == [], (new, fixes))

# ---- registry-derived templates (step 2) --------------------------------
from organ.hybrid import templates_from_specs  # noqa: E402

_orders = [{"name": "orders", "version": 1,
            "phrasing": [["create an order for {item}",
                          {"amount": "amount {v} dollars"}]]}]
_derived = templates_from_specs(_orders)
gate("registry phrasing derives lead and anchored variants",
     "create an order for {item}" in _derived
     and "create an order for {item} amount {amount} dollars" in _derived,
     _derived)
new, fixes = repair("create an order for tuna amount 2400 dollars",
                    "create an order for tuna amount 999 dollars", _derived)
gate("an invented registry amount is re-picked verbatim",
     new == "create an order for tuna amount 2400 dollars"
     and fixes == [("999", "2400")], (new, fixes))

# ---- caller-supplied grammar templates (benchmarks step 3) ----------------
from organ.grammar import Grammar  # noqa: E402

_g = Grammar(["create an order for {item} amount {amount} dollars"])
gate("a caller-supplied grammar accepts a registry canonical",
     _g is not None
     and _g.feed("create an order for tuna amount 2400 dollars") is True)

# ---- replay trust: hybrid values survive _novel_noun -----------------------
os.environ.setdefault("REBAR_TOTEM", "0")
import tempfile  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

_ctl = ToolCtl(user="hyb-unit", data=tempfile.mkdtemp(prefix="hybunit_"))
_spec = _ctl.tools.get("shopping") or {}
gate("an unmarked near-miss noun is still refused as a typo",
     _ctl._novel_noun("add miel to my shopping list", "shopping", _spec) is None)
_ctl._hybrid_values = {"miel"}
gate("a hybrid-re-picked value is a named novel noun on replay",
     _ctl._novel_noun("add miel to my shopping list", "shopping", _spec)
     == "miel")

# ---- deterministic reranking of sampled proposals -------------------------
from organ.rerank import best as _rerank_best, parse_proposal as _parse_prop, rank as _rerank_rank  # noqa: E402

_rt = ["add {item} to my shopping list"]
_rsrc = "add miel to my shopping list"
_rprops = ["add miel to my shopping list", "add milk to my shopping list",
           "add miel to list", ""]
_ranked = _rerank_rank(_rsrc, _rprops, _rt)
gate("reranking keeps only grammar-valid grounded proposals",
     _ranked == ["add miel to my shopping list"], _ranked)
gate("the best valid proposal is the grounded source span",
     _rerank_best(_rsrc, _rprops, _rt) == "add miel to my shopping list")
gate("reranking returns None when every candidate fails verification",
     _rerank_best(_rsrc, ["add milk elsewhere", "add zzzz to my shopping list"],
                  _rt) is None)
gate("a supplied copy gate can reject an otherwise valid candidate",
     _rerank_best(_rsrc, ["add miel to my shopping list"], _rt,
                  copy_ok=lambda _s, _p: False) is None)
gate("the raw trace tail is stripped to the canonical proposal",
     _parse_prop("tool shopping >> add miel to my shopping list")
     == "add miel to my shopping list")

# ---- span-index constrained grammar --------------------------------------
from organ.grammar import SourceGrammar  # noqa: E402

_sg = SourceGrammar("add miel to my shopping list", _rt)
gate("source grammar accepts a grounded value",
     _sg.feed("add miel to my shopping list"))
_sg2 = SourceGrammar("add miel to my shopping list", _rt)
gate("source grammar rejects a value byte absent from source candidates",
     not _sg2.feed("add zzz to my shopping list"))
_sg3 = SourceGrammar("", _rt)
gate("source grammar falls back to the free slot class when no span exists",
     _sg3.feed("add milk to my shopping list") and _sg3.fallbacks > 0)

print("HYBRID-DONE %d pass, %d fail" % (passed, failed))
sys.exit(1 if failed else 0)
