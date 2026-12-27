<!-- description: The learned parts of REBAR: discriminative, pointer-copy, vision/OCR, tool-use, and verification heads, and what each one decides. -->

# Heads

Heads are the learned parts of the body. They attach to organs and change what
an organ can see or propose. They do not replace the organ's gates: a head
changes the probability of an answer; the organ decides whether the answer is
accepted.

A head is measured as part of the body, through the production path. A
single-head run is an ablation, not a product measurement.

## Discriminative core

The core is a frozen encoder with four task heads. It answers the four
judgments every grounded answer needs:

| Sub-head | Question |
|---|---|
| Relevance | Which passages are about this request? |
| Span | Which span is the answer? |
| Verification | Does the evidence support or contradict the claim? |
| Abstention | Should this turn answer or abstain? |

The core scores passages, selects spans, checks support, and calibrates
abstention. Deterministic guards and gates in the owning organ still decide
what is emitted.

## Pointer-copy head

The pointer-copy head turns verified evidence into an answer. It attends over
the evidence and copies spans or values rather than writing from parametric
memory. Numeric and structured output is constrained to values present in the
evidence or produced by exact calculation.

The long-form variant adds 2 to 4 sentence grounded realization, an optional
bullet list, a source line, and `[STYLE: BRIEF|EXPLAIN|BULLETS]` control. It
is still grounded in the verified span; the runtime rejects output that drops
the span or invents a number. The deterministic answer card remains the
default formatting layer.

## Vision and OCR heads

The vision stack reads images, documents, charts, and handwriting:

- a vision encoder and small classifiers for page type, concepts, and image
  classification;
- OCR/HTR for printed and handwritten text;
- chart and table readers for values, series, and layout.

A vision answer is returned only when the image supports it. Low-confidence OCR
or chart extraction abstains.

## Tool-use heads

The tool-use layer chooses a function, builds a call, and binds arguments:

- function planning and schema-conditioned call selection;
- schema-call decoding and argument-span selection;
- value completion for arguments that need a typed value;
- toolset and method selection;
- multi-turn planning and state;
- schema-conditioned actionability: call / no-call / clarify and
  missing-method / missing-parameter, with offered schemas in the input.

Tool heads run when their checkpoint is present and their switch is enabled.
The deterministic binder and planner remain the floor.

## Verification head

Claim verification can use a small NLI head to label an evidence sentence as
entailment, contradiction, or neutral. It is a judge for the Verification organ,
not a generator.

## How heads are used

1. A head proposes a judgment or candidate.
2. The organ checks it against the evidence, type contract, and gates.
3. The value is copied or the call is emitted only if the proposal survives.

Research artifacts that are not part of the shipped serving path are not
production heads. CQ kernels, grammars, and copy gates are runtime parts, not
heads of their own.

## See also

- [Organs and organelles](organs.md)
- [The model](../architecture/model.md)
- [Component evaluation](policy.md)
