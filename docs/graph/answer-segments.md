<!-- description: Checked answer segments: the closed set of pieces the composer may emit, how the checker recomputes each one from evidence, and what the check does and does not establish. -->

# Answer segments

**An answer is a list of segments. Each segment must be proven from the evidence store, or the answer is refused.**

`organ/graph/segments.py` defines the segment types and `render()`, the checker.
The composer, which is planned, may emit these segments and nothing else. There
is no free-text segment. `render()` either returns the whole answer or raises a
`SegmentError`. It never drops a segment and never repairs one.

## Segment types

| Type | Fields | What it proves |
|---|---|---|
| `Span` | `evidence_id`, `start`, `end` | the text is `source[start:end]` of a text evidence item |
| `Field` | `evidence_id`, `path` | the value found at `path` inside an evidence item |
| `Aggregate` | `op`, `evidence_ids` | a result computed from numeric evidence items |
| `Connective` | `name` | a fixed opening or punctuation mark from a closed list |
| `Frame` | `frame_id`, `slots` | a reviewed sentence frame with its slots filled by other segments |

Connectives are `also`, `summary`, `period`, `comma` and `colon`. Their text is
fixed, and none of them asserts a relation. Aggregates are `sum`, `count`,
`difference`, `max` and `min`. Only `difference` takes exactly two operands.
Aggregate operands must share one unit, and they may not repeat.

A `Frame` needs a `FrameSpec` in the `frames` argument of `render()`. A spec
gives the sentence text and the relation it asserts. A comparison spec has to
use the slots `{a}` and `{b}`. The relations are `gt`, `lt`, `eq`, `label`, and
the six spatial relations: `left_of`, `right_of`, `above`, `below`, `inside`
and `overlaps`. A `label` frame asserts no relation.

## Example

```python
from organ.graph.errors import GraphError
from organ.graph.segments import (Aggregate, Connective, Field, Frame, FrameSpec, Span,
                                  render)
from organ.graph.store import EvidenceStore

store = EvidenceStore()
doc = store.add("text", "Total due: 120 EUR", "reader", source={"uri": "invoice.pdf"})
a = store.add("number", {"value": 70, "unit": "EUR"}, "reader")
b = store.add("number", {"value": 50, "unit": "EUR"}, "reader")
frames = {"more": FrameSpec("{a} is more than {b}", "gt")}

parts = [
    Connective("summary"),
    Span(doc, 11, 14),
    Connective("period"),
]
print(render(parts, store))

parts = [Aggregate("difference", (a, b)), Connective("period")]
print(render(parts, store))

parts = [Frame("more", (("a", Field(a, ())), ("b", Field(b, ()))))]
print(render(parts, store, frames))

try:
    render([Frame("more", (("a", Field(b, ())), ("b", Field(a, ()))))], store, frames)
except GraphError as exc:
    print(exc.reason)
```

The first call prints `In short: 120.`. The `Span` covers characters 11 to 14
of `Total due: 120 EUR`. The second prints `20 EUR.`. The third prints
`70 EUR is more than 50 EUR`. The fourth raises `relation_not_proven`, because
50 is not greater than 70.

## Checker rules

`render()` builds each segment's text from the store. It never takes text from
the segment itself. The checks, by segment type:

- **Span:** the evidence item must not be `contested`, its value must be a
  string, and the range must lie inside that string. Otherwise
  `contested_evidence` or `bad_span`.
- **Field:** each key must exist in the value. Otherwise `missing_path`.
- **Aggregate:** the op must be known (`unknown_aggregate`), there must be
  operands (`empty_aggregate`), no operand may repeat (`duplicate_operand`), every
  operand must be a number (`not_a_number`), and all must share one unit
  (`mixed_units`). `difference` takes exactly two operands (`bad_arity`).
- **Frame:** the frame id must be known (`unknown_frame`). The slots must match
  the spec's slots (`slot_mismatch`). A comparison must hold (`relation_not_proven`).
  A spatial relation needs both slots to be `Field`s whose evidence has a `box`
  and the same `uri` and `page` (`unlocated_operand`), and the boxes must satisfy
  the relation.
- **Values** are rendered as text. A non-scalar value is refused (`not_scalar`).
  A number with a unit is shown as the number, a space, and the unit.

Glue between segments is a single space, except before `.`, `,` and `:`.

## What the check establishes

The check establishes that each piece of the answer is traceable to a named
evidence item, and that any comparison or spatial claim held for the values in
the store. That is all.

It does not establish that the evidence is true. An extractor that reads
`120` where the invoice says `210` produces a traceable and wrong answer. The
store keeps the source so that a person can check it.

The checker does not cover names, negation, or anything outside the closed set
of segments. The Lean proofs in `proofs/` do not cover this module.
