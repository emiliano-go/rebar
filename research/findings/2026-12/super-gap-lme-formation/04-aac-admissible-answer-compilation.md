# 04 - AAC: Admissible Answer Compilation (delivery, not an independent gain)

## Claim

Compile the manufactured answer closure into a grammar and constrain the
decoder to it: the reader chooses a **value family and a rendering**, not free
tokens. This is the delivery layer that makes CAP's computed values emittable
and checkable by a 3M byte-level decoder. It is **not** an independent source of
points: on 500 saved rows there are **zero** EM losses that are purely
formatting (canon-equal prediction but EM 0), so a grammar that only fixes form
can recover nothing that is currently lost to form.

## The wall it targets

- The emitted answer equals a fused candidate in .7% of rows (finding 13). The
  problem is not that the value is formatted wrong; it is that the value is not
  produced at all.
- Constrained decoding fixes form, not content: the 2026 audit "Form Rescued Is
  Not Content Gained" finds accuracy gains are smaller and less consistent than
  format gains, and the sign depends on the baseline and the metric.
- Super-decode finding 04: grammar branchpoints are 60.1% of emitted bytes with
  exact parity, but tree verify costs 2.96x for 7 rows - the grammar is cheap to
  enforce and expensive to *search*.

## Mechanism

1. The executor produces a typed value set `V = {(value, unit, certificate)}`
   plus, for each value, its legal renderings `R(v)` (currency form, date form,
   plural, list join, quote policy).
2. Build a byte trie over `R(V)` with a payload edge for the free-form escape.
3. A small program/skeleton head (or the intent router) restricts the trie to the
   demanded family before decoding, so the decoder usually faces 10-100 leaves,
   not thousands.
4. Decode with trie masking. Every accepted string maps back to a value and its
   certificate; escape strings carry no certificate and rank below all
   certified strings.
5. If no leaf is accepted, fall back to free generation with the ordinary
   decoder and mark the answer uncertified (never silently).

## Novelty versus specific prior work

| Prior | What it does | AAC adds |
|---|---|---|
| CopySpec (super-transformers 07) | drafts from copy/engram candidates; measured 0.47 accepted bytes per verify | drafts from **computed** values that are not in the input at all |
| Super-decode 11 (provenance FSM) | compiles argument provenance into the grammar for tool calls | compiles **answer-value provenance** for QA, with a certificate payload |
| Super-decode 04 (branch-tree grammar verify) | speeds structured spans | AAC is a correctness/delivery mechanism, and its speed claim is bounded by the existing grammar measurements |
| "Form Rescued Is Not Content Gained" (2026) | constrained decoding improves form more than accuracy | AAC concedes the point: it claims no content gain, only that CAP's content can be emitted |
| Schema-constrained JSON decoding | constrains shape | constrains to a **finite evidence-derived value set** |

## Expected LME effect

Independent: **0**. As CAP's delivery: the ceiling is CAP's selection accuracy
(predicted .25-.35 on manufactured cases). A secondary effect is that every
emitted answer is checkable, which raises the precision of a high-confidence
subset and enables a principled abstention band. Decode cost falls for short
answers (2-4 tokens instead of a sentence), which matters on CPU.

## Falsifiable predictions

1. For >= 90% of cases the admissible closure has <= 1000 rendered strings, so
   trie masking is O(1) per token. If the closure is much larger, the executor
   must prune before compilation.
2. Grammar-constrained decode does not lower judge score versus free decode on
   the same program outputs. If it does, the closure is missing legal
   renderings - a measurable, fixable failure.
3. The form-loss share of current EM errors stays near zero (measured: 0/500).
   Any report claiming EM gains from constrained decoding alone is therefore
   suspect and must show the form-loss baseline first.
4. On BFCL-style argument generation the same compilation gives a provenance
   check per argument (the existing provenance-FSM result), with no accuracy
   claim beyond it.

## Prototype evidence

No decoder was run in this session. The form-loss measurement (0 canonical-only
EM losses in 500 rows) is the relevant executed evidence, and it bounds AAC's
independent value at zero. Trie compilation is specified, not implemented.

## Risks

- A tight closure can block a correct free-form answer; the escape must exist.
- The certificate mapping must be exact or the grammar becomes an answer-lookup
  machine for its own pool (a candidate that renders to a value it does not
  come from).
- Decoder masking cost on the byte-level 3M model is unmeasured.
