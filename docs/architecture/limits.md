<!-- description: The operational boundaries of REBAR: what the model cannot see, when it abstains, and what the local runtime does and does not touch. -->

# Limits

REBAR is an evidence engine, not a promise of universal correctness. These are
the boundaries that follow from that design.

## What it can and cannot see

| Area | Boundary |
|---|---|
| **Evidence** | The model can answer only from evidence an organ retrieves or a tool returns. If retrieval misses, the turn abstains. |
| **Model knowledge** | The small heads do not carry a world of facts. They rank, select, verify, and copy; they are not a general-purpose reasoner. |
| **Generated output** | The copy-first head is constrained to evidence and structured values. It cannot invent an ungrounded value. |
| **Vision** | OCR and chart readers handle printed text and structured graphics; low-confidence extraction abstains. They are not a general-purpose vision-language model. |
| **Web** | Web answers depend on the search backend and the pages it returns. A page that is wrong or missing produces a wrong or absent answer. |
| **Tools** | A tool call executes only after its arguments are bound and its gates pass. A call with missing required arguments is refused. |

## Behavior boundaries

- **Named abstentions.** Every failure returns a machine-readable reason. See
  [Reasons](../reference/reasons.md).
- **No invented values.** Required record fields must come from the user; numeric
  answers must match evidence or exact calculation.
- **No silent writes.** A destructive write waits for confirmation; a refused
  write leaves the archive unchanged.
- **No secret exfiltration.** Hostile document text cannot call privileged tools
  or print secrets.
- **Local-first network.** Nothing leaves the machine unless an explicit web or
  external tool path is enabled and allowed.

## Runtime boundaries

- The weights do not change during a live turn. Runtime learning changes the
  evidence and state, not the parameters.
- Optional neural components load only when their checkpoint and switch are
  present. The deterministic path remains the floor.
- A missing archive or retrieval backend produces an abstention, not a quieter
  fallback index.

See [Runtime learning](../start-here/learns-at-runtime.md) and [Component
evaluation](../body/policy.md).
