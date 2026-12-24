# The Body of Rebar

**A body, not a single network.**

REBAR is a multi-head architecture. It has **heads** that judge, **organs** that do the work, and **organelles** that carry the specialized mechanisms inside an organ. The 150M `ModernBERT` encoder is one head of this body; it is not the whole body, and its parameter count is not the limit of the system.

A request enters through a surface, is routed, is grounded, is judged by the heads, and is answered by the organ that owns the question. Every answer either carries its evidence or names why it abstained.

## Three layers, three words

| Word | What it is | What it is not | Example |
|---|---|---|---|
| **Head** | A learned component with weights. It attaches to an organ and changes the probability of an answer. | An organ or an organelle | `ModernBERT` 4-head core, 5th pointer-copy head, `SigLIP 2` head |
| **Organ** | A subsystem that owns a job end to end. An organ is **composed of organelles**. | A single model file or a head | Router and Policy, Archive and Retrieval, Document and Consumer QA |
| **Organelle** | A specialized mechanism inside an organ. It does one job and is tested on the failure it attacks. | An organ or a head | Answer-selection, coverage-first, event-ledger, schema-slot binder |

!!! note "The rule of the body"
    Organs are composed of organelles. Heads attach to organs; they are not organelles. A head is not an organ, and an organelle is not a head.

## The body at a glance

```mermaid
flowchart LR
    REQ[Request] --> SHELL[Surfaces: API / MCP / UI]
    SHELL --> ROUTER[Router and Policy]
    ROUTER --> ARCHIVE[Archive and Retrieval]
    ROUTER --> VISUAL[Visual]
    ROUTER --> TOOLS[Tool-Use]
    ARCHIVE --> READER[Document and Consumer QA / Memory]
    READER --> CALC[Symbolic Calculation]
    READER --> CLAIM[Claim Verification]
    READER --> WEB[Web Research]
    VISUAL --> VQA[Visual QA]
    TOOLS --> ACT[Actions and records]
    CALC --> OUT[Grounded answer + citations or named abstention]
    CLAIM --> OUT
    WEB --> OUT
    VQA --> OUT
    ACT --> OUT
    HEADS[Heads: 4-head core / 5th head / visual / tool heads] -.-> ROUTER
    HEADS -.-> READER
    HEADS -.-> VISUAL
    HEADS -.-> TOOLS
```

| Organ | Job | Organelles (examples) | Main failure it attacks |
|---|---|---|---|
| **Router and Policy** | Decide what a request is and whether it may run | routing, call gate, relevance gate, memory gate, contract, abstention, access and caps | Wrong tool, unsafe call, hidden archive answer |
| **Archive and Retrieval** | Find and keep the right evidence | multi-channel archive, prefilter, compose, code index, coverage-first, multihop | Retrieval misses, lost sessions, long documents |
| **Document and Consumer QA** | Turn evidence into an answer | structured QA, open QA, answer-selection, event-ledger, dialogue-recall, state-resolve, preference | Wrong answer type, missing evidence, multi-session and temporal questions |
| **Memory and Records** | Keep durable facts, documents, procedures and episodes | fact store, memory imprint, capture, ledger, state keys, latent context | Stale facts, state changes, personal-history recall |
| **Tool-Use** | Choose and call tools with correct arguments, count and state | call binder, schema-slot binder, value completion, multi-call, tool selection, method selector, multi-turn agenda | Wrong function, wrong argument role/unit, wrong call count |
| **Symbolic Calculation** | Do exact arithmetic and aggregation | business calc, cross-session aggregate, event-ledger algebra, synthesis, calendar | Counts, sums, averages, intervals, table questions |
| **Claim Verification** | Decide whether evidence supports a claim | claim-verify, claim-NLI, canonical-verify, grounding, verifier | Unsupported claims, contradictions, invented arguments |
| **Web Research** | Answer open questions from the web when documents fail | web-research, web-reasoning, research-plan, open QA/answer | Single-snippet answers, multi-source comparison |
| **Visual** | Read images, documents, charts and handwriting | visual-intent router, document reader, chart reader, OCR, VQA, classifier | DocVQA, ChartQA, OCRBench, CIFAR/VQA |
| **Runtime Learning** | Learn from corrections and use what was learned | memory imprint, capture, songe sleep cycle, head training, OCR self-training | Cold start, no-feedback loop, personal adaptation |
| **Safety and Contract** | Keep actions legal and confirmed | contract, abstention, call gate, access, caps, effects, ACL, safe bash | Unsafe execution, unauthorized calls, unconfirmed writes |

## How a turn moves through the body

1. **Surface.** The request arrives through the HTTP API, the `rebar-code` MCP server, or the `dsh-rebar` UI.
2. **Router and Policy.** The doorman decides whether this is a tool call, a document question, a memory question, an image question, a claim, or a refusal. Routing, the relevance gate, the call gate, the memory gate, access and caps all vote here.
3. **Retrieval.** The Archive and Retrieval organ finds passages, sessions, scopes and documents. The Visual organ takes over when the request carries an image. The Web Research organ runs only after the documents fail.
4. **Heads judge.** The 4-head core scores passages, selects spans, checks support and calibrates abstention. Task heads propose tool calls and arguments. Visual heads classify pages and read charts and text. The 5th head realizes a verified answer from the evidence.
5. **Organelles answer.** The organ that owns the question runs its organelles: answer-selection, coverage-first, event-ledger, dialogue-recall, state-resolve and fact gates in the reader; the schema-slot binder, tool selection, multi-call planner and multi-turn agenda in Tool-Use; arithmetic in Symbolic Calculation; claim checks in Claim Verification.
6. **Gates decide.** The contract gate, the abstention organ, the neural gate and the QA gate decide whether a proposed answer or call is adopted. A neural proposal is adopted only when it is verified or grounded; the organ's gates keep the last word.
7. **Answer.** The turn returns a grounded answer with citations, or a named abstention. A write passes required fields, confirm gates and before/after journaling.

## The rule of the body

A new head, organ, or organelle must **earn its place with a big win**: at least 10 points on the benchmark metric it targets, or at least a 10% reduction in the failure class it names, measured on the full body through the production path. If the body is already above 80% on that metric, smaller gains are acceptable because the remaining headroom is small. If the gain is small and the metric is below 80%, the component is not shipped as-is: go back and find the more general mechanism that fits the failure class. See [What counts as a win](policy.md).

## Go deeper

- [Heads](heads.md): every learned head, what it attacks, how it works, and whether it is active or opt-in.
- [Organs and organelles](organs.md): the full directory, organ by organ, with the failure each organelle attacks.
- [What counts as a win](policy.md): the 10% rule, the full-body measurement, and how to add a head, organ or organelle.
- [Architecture overview](../architecture/index.md), [The model](../architecture/model.md), [The router](../architecture/router.md), [Organ retrieval](../architecture/organ-retrieval.md), [Consumer and resolution](../architecture/consumer.md), [Memory and records](../architecture/memory.md), [Tools and policy](../architecture/tools-and-policy.md), [Web reasoning](../architecture/web-reasoning.md), [The Rust boundary](../architecture/rust-boundary.md).
