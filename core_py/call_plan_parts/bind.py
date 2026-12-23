"""Typed candidate binding with abstention on weak evidence."""
from __future__ import annotations



# -- typed candidate binding -------------------------------------------------
# A candidate is a span the sentence states with a type:
# ``{"kind", "value", "start", "end", "score"}``.  Binding assigns one
# candidate per declared field by type compatibility.  The rule that keeps it
# from inventing arguments: a field is filled only when its evidence clears a
# threshold, and an ambiguous tie is an abstention, not a coin flip.  Optional
# fields have the higher bar, because a call that omits an optional argument
# is still the call the author specified.

def bind_candidates(candidates, fields, accept, required=(), min_score=1.0,
                    optional_min=2.0, anchor_ok=None, compatible=None,
                    strong=None, optional_requires_evidence=False):
    """Bind typed spans to declared fields, abstaining on weak evidence.

    ``accept`` maps a field to the candidate kinds it may take, in priority
    order.  ``required`` names the fields whose absence breaks the call, so
    they use ``min_score``; every other field uses ``optional_min`` unless
    ``anchor_ok(field, candidate)`` says the sentence names that field next
    to the span.  ``compatible(field, candidate)`` is an extra type check.

    Returns ``{"bindings": {field: candidate}, "abstained": [...]}``; each
    abstention names the field, why it was refused and the candidate it
    refused, so a trace can show the decision instead of a silent omission.
    """
    required = {str(f) for f in required or ()}
    cands = [dict(c) for c in candidates or ()]
    used = set()
    bindings = {}
    abstained = []

    def key(c):
        return (str(c.get("value", "")).lower(), c.get("start"),
                c.get("end"))

    for field in fields or ():
        kinds = list(accept.get(field) or ())
        if not kinds:
            continue
        # a span already bound to another field is spoken for: it is not a
        # rival reading of this field, it is the previous field's answer.
        pool = [c for c in cands if c.get("kind") in kinds
                and key(c) not in used
                and (compatible is None or compatible(field, c))]
        if not pool:
            abstained.append({"field": field, "reason": "no_typed_candidate",
                              "required": field in required})
            continue
        def rank(c):
            """Order by kind, then evidence: score plus anchor proximity.

            Two spans of the same kind and score are not a tie when only one
            of them sits next to the field's own anchor word - the sentence
            said which field that span is for, so the anchored one is first.
            """
            bonus = (float(anchor_ok(field, c) or 0.0)
                     if anchor_ok is not None else 0.0)
            return (kinds.index(c["kind"]),
                    -(float(c.get("score") or 0.0) + bonus),
                    c.get("start") or 0, c.get("end") or 0)

        pool.sort(key=rank)
        best = pool[0]
        rival = next((c for c in pool[1:]
                      if c.get("kind") == best["kind"]
                      and key(c) != key(best)
                      and rank(c)[:2] == rank(best)[:2]), None)
        threshold = min_score
        if field not in required \
                and not (anchor_ok is not None and anchor_ok(field, best)) \
                and not (strong is not None and strong(best)):
            # an optional argument is only bound when the sentence names it
            # (its anchor is beside the span) or the span is self-evidently
            # that argument (a declared enum member, an explicit quotation):
            # otherwise an omission is the honest answer.
            threshold = (float("inf") if optional_requires_evidence
                         else optional_min)
        if float(best.get("score") or 0.0) < threshold:
            abstained.append({"field": field, "reason": "low_confidence",
                              "required": field in required,
                              "kind": best["kind"],
                              "score": best.get("score"),
                              "rejected": best.get("value")})
            continue
        if rival is not None:
            abstained.append({"field": field, "reason": "ambiguous_span",
                              "required": field in required,
                              "kind": best["kind"],
                              "score": best.get("score"),
                              "rejected": best.get("value")})
            continue
        if key(best) in used:
            abstained.append({"field": field, "reason": "span_already_bound",
                              "required": field in required,
                              "kind": best["kind"],
                              "score": best.get("score"),
                              "rejected": best.get("value")})
            continue
        bindings[field] = best
        used.add(key(best))
    return {"bindings": bindings, "abstained": abstained}
