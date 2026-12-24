<!-- description: What the REBAR model is: a small set of learned heads attached to deterministic organs, with a copy-first output path. -->

# The model

REBAR is a small multi-head model attached to deterministic organs. The model
does not try to carry the answer in its weights; it judges evidence that the
organs retrieve.

## What the model is

The model is the active heads plus the organs that run them through the
production path. It is not one weight file, and the 150M encoder is one part of
it, not the whole system.

The learned heads are:

- **Discriminative heads**: relevance, span selection, verification, and
  abstention.
- **Pointer-copy head**: produces an answer by copying from the evidence.
- **Vision and OCR heads**: read images, documents, charts, and handwriting.
- **Tool-use heads**: plan a call, select a function, bind its arguments, and
  keep state across turns.
- **Verification head**: an optional NLI judge over an evidence sentence.

A head makes a judgment or proposes a value. The owning organ applies its
contract, grounding, and safety gates before the value is emitted.

## What a head is not

A head is not an organ and not a generated narrative. It does not replace the
retrieval that found the evidence, and it does not get the last word on whether
an answer is adopted. A research artifact that is not on the shipped serving
path is not a production head.

## The output path

1. The organ retrieves evidence and offers it to the relevant head.
2. The head scores candidates, selects a span or value, and verifies support.
3. The pointer-copy path emits the selected value; the renderer adds the
   evidence and citation.
4. A tool head emits a structured call with arguments bound from the request
   and the schema.
5. If the evidence or a required argument is missing, the organ abstains with a
   reason.

The answer is chosen from evidence first and copied second. This is why the
model can be small: its job is selection and verification, not free-form
writing.

## The body

Heads attach to organs. Organs own jobs end to end and are built from
organelles. See [The Body](../body/index.md) for the full map and
[Heads](../body/heads.md) and [Organs and organelles](../body/organs.md) for the
directory.

## Runtime

The serving path runs the model and organs locally. The HTTP API, the MCP
server, and the UI call the same engine through `ToolCtl`. The reference pages
describe the exact surfaces and configuration.

## Boundaries

The model reads what it can retrieve. Retrieval misses become abstentions, not
guesses. [Limits](limits.md) describes the operational boundaries.
