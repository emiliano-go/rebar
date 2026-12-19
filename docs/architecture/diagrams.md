# Diagrams in explanations

A multi-step explanation is easier to follow as a picture, but only when the
text actually has structure. Rebar's rule is the same one the archive diagram
handler keeps: a diagram is built from attested structure, never invented, and
a simple answer never gets one forced onto it.

## Where it lives

| Piece | File | Job |
|---|---|---|
| General mechanism | `core_py/mermaid.py` | validate a Mermaid candidate, read explanation text into one shape, build a diagram, decide when it is worth attaching, run the model-assisted repair loop |
| Consumer route | `organ/consumer/consumer_process.py` | answer "how does X work" from archived spans with a prose walk-through plus a diagram |
| Render hook | `tool_system/rebar_api.py` (`render`) | attach a validated diagram to any multi-step answer that reaches the chat surface |
| Evaluation | `tool_system/mermaid_eval.py` | synthetic topics, controls, real workflow, model-assisted repair, engine baseline |
| Gates | `tool_system/mermaid_test.py` | validator, structure, builders, repair, process route |

## Four families, one per shape

| Shape in the text | Mermaid family | Example |
|---|---|---|
| ordered steps, with a conditional step as a decision | `flowchart` | a retry queue, a migration script, a CI pipeline |
| messages between participants | `sequenceDiagram` | browser -> auth server -> consent page |
| transitions with events | `stateDiagram-v2` | draft -> paid -> shipped -> delivered |
| dated events | `timeline` | an incident response |

`structure()` prefers the shape the question names ("timeline", "state
machine", "flowchart"), then state, sequence, timeline, flowchart when several
are attested. `build()` writes the diagram from those items only. Every label is
sanitized (one line, no fence or delimiter characters, word-boundary
truncation), and node ids are generated (`n1`, `s1`, `p1`), so a quoted label
can never break the fence.

## The usefulness gate

`useful()` attaches a diagram only when one shape has at least three items
(two for a timeline) and either:

- the question asks for an explanation (`explain`, `how`, `why`, `process`,
  `steps`, `walk`, `flow`, `sequence`, `state`, `timeline`, `lifecycle`,
  `pipeline`), or
- the text is unmistakably a process on its own: a state, sequence or
  timeline shape, or a flowchart with at least four items, 240 characters and
  two explicit sequence cues.

A numbered shopping list has the same shape as numbered steps, which is why a
bare list is not enough. An answer that already carries a Mermaid fence is left
alone, and a serialized `{"status": ...}` result envelope is never diagrammed.

## Validation and repair

`validate()` is independent of `build()`. It accepts the four families and
rejects an unsupported type, an empty body, an unclosed node shape, subgraph,
sequence block or state block, a malformed edge, a sequence message without a
colon, a timeline line that is neither a period nor `period : event`, and a
state diagram with no transition. Errors carry a line number.

`assist()` has two modes:

- `deterministic` builds the template and validates it. A template that fails
  validation is a bug, so the result is refused rather than shipped; a
  three-node fallback is tried first.
- `model-assisted` accepts a `generator(text, errors)` callable. The candidate
  is validated; when it fails, the errors are fed back and it is regenerated,
  up to `max_repairs`. A candidate that never validates falls back to the
  deterministic diagram and is recorded as a failure, so a model can improve a
  picture but never make the answer worse.

## Rendering

The mechanism emits a plain ```` ```mermaid ```` fence. The HTTP surface's
`_diagram_envelope` (`tool_system/api_text.py`) re-emits it as a
`diagram` JSON block for native harnesses, and the dashboard
(`dsh-rebar`, `MermaidFence.tsx`) renders both the plain fence and the JSON
envelope with the Mermaid engine, falling back to the source if rendering
fails. No dashboard change is needed for a new diagram family.

## Measured

`tool_system/mermaid_eval.py` on 18/12/2026 (host A, venv python, Rust organ
binary from `organ-rs/target/release`):

| Layer | Measure | Result |
|---|---|---|
| unit (5 structured topics) | syntax valid | 5/5 |
| unit | semantic accuracy (expected nodes/edges/labels) | 0.97 mean |
| unit | clarity (bounded, unique, non-empty labels) | 0.96 mean |
| unit | usefulness (right family, enough structure, no forced picture) | 1.00 mean |
| unit | latency | under 1 ms mean |
| controls (3 simple prompts) | diagrams produced | 0/3 |
| model-assisted (5 cases, broken first candidate) | first-pass valid / repaired / failed | 0.00 / 1.00 / 0.00 |
| model-assisted | hopeless generator falls back to a valid diagram | 5/5 |
| engine (5 synthetic + 1 real workflow) | diagram attached / syntax valid | 6/6 / 6/6 |
| engine | semantic accuracy | 0.98 mean |
| engine | definition-only baseline produced diagrams | 0/6 |
| engine | simple controls produced diagrams | 0/3 |
| unit + engine | official Mermaid parser cross-check | 11/11 |
| engine | latency, process vs baseline | ~4 ms vs ~7 ms mean |

The official cross-check runs the real Mermaid package (`mermaid.parse` under
jsdom) over every emitted diagram when a Node install is pointed at with
`--mermaid-node`; it is optional so the evaluation still runs in a checkout
with no Node dependencies. The latency columns are descriptive, not a gate:
both paths were warmed and their order alternated per case, but a single run
on one machine is a rough figure. The model-assisted row measures the repair
loop through a scripted generator, not a checkpoint: the shipped intent arm is
a router/repair model, and no torch job was run for this measurement.

The engine row's real workflow is this repository's
[consumer](consumer.md) page: "walk me through how the consumer dispatcher
answers a question" produces a five-step flowchart with the source cited. The
definition-only baseline is the same archive with `REBAR_PROCESS_EXPLAIN=0`.

## Running it

```bash
PY=.venv/bin/python
REBAR_ORGAN_RS_BIN=$PWD/organ-rs/target/release/rebar-organ \
  $PY tool_system/mermaid_eval.py --mermaid-node ../dsh-rebar
$PY tool_system/mermaid_test.py
```

`--no-engine` runs the unit and model-assisted layers without the Rust organ;
`--json PATH` writes the full per-case table.
