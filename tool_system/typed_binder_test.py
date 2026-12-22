"""Typed candidate-span binder: type-filtered binding with abstention.

The binder is opt-in (REBAR_TYPED_BINDER). These gates pin the rules that
matter when it is on: a field takes only a span of an accepted kind and base
type, optional fields need stronger evidence (or their own anchor nearby), an
ambiguous tie is refused, and a refusal is recorded rather than silently
turning into an invented argument.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

from core_py.call_plan import bind_candidates  # noqa: E402
from core_py.extraction_bind import (  # noqa: E402
    TYPED_BINDER_ENV, _value_fits_base, bind_typed, typed_binder_on,
    typed_candidates)
from core_py.extraction_parts.anchor import AnchorMixin  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:180]))
    if not ok:
        fails += 1


def cand(kind, value, start, end, score):
    return {"kind": kind, "value": value, "start": start, "end": end,
            "score": score}


# -- the flag ----------------------------------------------------------------
saved = os.environ.pop(TYPED_BINDER_ENV, None)
gate("the typed binder is off by default", typed_binder_on() is False)
os.environ[TYPED_BINDER_ENV] = "1"
gate("the typed binder opts in", typed_binder_on() is True)
os.environ[TYPED_BINDER_ENV] = "0"
gate("an explicit 0 keeps the legacy pass", typed_binder_on() is False)
if saved is None:
    os.environ.pop(TYPED_BINDER_ENV, None)
else:
    os.environ[TYPED_BINDER_ENV] = saved

# -- base-type compatibility -------------------------------------------------
gate("a number field refuses a name",
     not _value_fits_base("Paris", "number"))
gate("a number field takes a figure", _value_fits_base(4, "number"))
gate("a boolean field refuses a figure",
     not _value_fits_base(4, "boolean"))
gate("a boolean field takes yes", _value_fits_base("yes", "boolean"))
gate("an enum field holds only declared values",
     _value_fits_base("all", "value", {"enum": ["all", "one"]})
     and not _value_fits_base("some", "value", {"enum": ["all", "one"]}))

# -- bind_candidates: thresholds, ties, span reuse ---------------------------
two_titles = [cand("title", "Alpha", 0, 5, 1.0),
              cand("title", "Beta", 10, 14, 1.0)]
r = bind_candidates(two_titles, ["title"], {"title": ["title"]},
                    required=["title"])
gate("a tie between equal spans abstains",
     not r["bindings"] and r["abstained"][0]["reason"] == "ambiguous_span", r)

one = [cand("title", "Alpha", 0, 5, 1.0)]
r = bind_candidates(one, ["note"], {"note": ["title"]})
gate("an optional field refuses a single weak hit",
     not r["bindings"] and r["abstained"][0]["reason"] == "low_confidence", r)
r = bind_candidates(one, ["note"], {"note": ["title"]},
                    anchor_ok=lambda f, c: True)
gate("the field's own anchor lowers the optional bar",
     r["bindings"].get("note", {}).get("value") == "Alpha", r)
r = bind_candidates(one, ["title"], {"title": ["title"]}, required=["title"])
gate("a required field takes one hit",
     r["bindings"].get("title", {}).get("value") == "Alpha", r)
r = bind_candidates(one, ["a", "b"], {"a": ["title"], "b": ["title"]},
                    required=["a", "b"])
gate("one span is bound once",
     "a" in r["bindings"] and "b" not in r["bindings"]
     and r["abstained"][0]["reason"] == "span_already_bound", r)
r = bind_candidates([], ["title"], {"title": ["title"]}, required=["title"])
gate("no candidate is an abstention, not a value",
     not r["bindings"] and r["abstained"][0]["reason"] == "no_typed_candidate",
     r)

# -- typed_candidates: real readers, typed kinds -----------------------------
cands = typed_candidates("book a table for four at City Tavern")
kinds = {c["kind"] for c in cands}
gate("the party size is a typed number candidate",
     any(c["kind"] == "party_num" and c["value"] == 4 for c in cands), kinds)
gate("the venue is a typed candidate",
     any(c["kind"] == "venue" and c["value"] == "City Tavern"
         for c in cands), kinds)
gate("every candidate carries a span",
     all(isinstance(c["start"], int) and c["end"] >= c["start"]
         for c in cands))

# -- bind_typed: wiring, type filter, abstention -----------------------------
class _Engine:
    """Only the anchor helper the binder needs."""

    def _anchor_matches(self, anchor, text):
        parts = [p for p in re.split(r"[_ ]+", anchor.lower()) if p]
        if not parts:
            return []
        pat = r"\b" + r"[_ ]+".join(re.escape(p) for p in parts) + r"\b"
        return [(m.start(), m.end()) for m in re.finditer(pat, text, re.I)]

    _anchor_evidence = AnchorMixin._anchor_evidence


t = {"verbs": {"create": ["book"]},
     "fields": {"party_size": "number@party size",
                "venue": "value@venue",
                "rating": "number@rating"},
     "field_meta": {},
     "parameters": {"required": ["party_size"]}}
out = {}
bind_typed(_Engine(), t, out, "book a table for four at City Tavern")
gate("a required number binds its typed span", out.get("party_size") == 4, out)
gate("a compatible optional span binds", out.get("venue") == "City Tavern",
     out)
gate("a field with no span abstains",
     "rating" not in out and any(a["field"] == "rating"
                                and a["reason"] == "no_typed_candidate"
                                for a in out.get("_bind_abstained") or ()),
     out.get("_bind_abstained"))

# a weak optional hit without its anchor is refused; with the anchor it binds
t2 = {"verbs": {"create": ["find"]},
      "fields": {"sort": "value@sort"},
      "field_meta": {}, "parameters": {}}
out = {}
bind_typed(_Engine(), t2, out, "find the best bistro")
gate("a weak optional span without its anchor abstains",
     "sort" not in out and any(a["field"] == "sort"
                              and a["reason"] == "low_confidence"
                              for a in out.get("_bind_abstained") or ()), out)
out = {}
bind_typed(_Engine(), t2, out, "find the best bistro, sort by quality")
gate("the anchor beside the span lets the optional field bind",
     out.get("sort") == "best", out)

# a value of the wrong base type is never bound, even with an accepted kind
t3 = {"verbs": {"create": ["add"]},
      "fields": {"year": "number@year"},
      "field_meta": {}, "parameters": {"required": ["year"]}}
out = {}
bind_typed(_Engine(), t3, out, "add the song Alpha")
gate("a title span is not bound to a number field", "year" not in out, out)

print("TYPED-BINDER-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
