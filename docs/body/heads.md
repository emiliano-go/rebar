<!-- description: The learned parts of REBAR: Brain (<1M shared Graph-JEPA), Senses (specialist encoders), and Voice and Hands (350M Graph-Bound Writer). -->

# Heads

Heads and encoders are the learned parts of the body. They attach to organs and change what an organ can see or propose. They do not replace the organ's gates: a head changes the probability of an answer; the organ decides whether the answer is accepted.

A head is measured as part of the body, through the production path. A single-head run is an ablation, not a product measurement.

## Brain: Shared Graph-JEPA (`jepa_organs.py`)

The `<1M` parameter shared Graph-JEPA encoder runs inside `big_loop.py` on CPU. It encodes `TurnGraph` (`State.known`) so organs and heads share a compact representation of observed facts and tool results.

## Senses: Specialist encoders

Senses gather evidence from local state, files, images, and MCP-only external tools:

| Encoder / Head | Question |
|---|---|
| Retrieval and reader | Which passages are relevant, and which span answers the request? |
| NLI verification | Does the evidence support or contradict the claim? |
| Abstention | Should this turn answer or abstain? |
| Vision and HTR | What is in the image, document, chart, or handwriting? |

Deterministic guards and gates in the owning organ decide what is committed to `State.known` and what is emitted.

## Voice and Hands: 350M Graph-Bound Writer (`jepa_writer.py`, `decoder-rs`)

The 350M Graph-Bound Writer turns `State.known` into `ANSWER`, `COMPUTE`, `CODE`, or `BASH` output under Rust `llguidance` grammar masks and `CQ3`/`CQ4` quantization. It does not invent facts or numbers outside `State.known`; the runtime rejects output that drops grounding or violates the active grammar mask.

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
