<!-- description: The organs of REBAR and the organelles inside them: routing, retrieval, document QA, memory, tool use, calculation, verification, web research, vision, runtime learning, and safety. -->

# Organs and organelles

An **organ** owns a job end to end. An **organelle** is a specialized mechanism
inside an organ. This page is the organ map; [Heads](heads.md) lists the learned
parts.

## Router and Policy

**Job:** decide what the request is, which organ should own it, and whether it
may run at all.

| Organelle | What it does |
|---|---|
| Routing | Recognizes the request shape and chooses the tool, organ, or answer path. |
| Call gate | Checks argument provenance before a call can execute. |
| Relevance gate | Prevents an over-eager tool call or an unrelated answer. |
| Memory gate | Allows a personal-history question to reach the archive when the record store cannot answer it. |
| Contract | Accepts or rejects a proposed canonical command. |
| Abstention | Provides the independent veto that a false answer must pass. |
| Access and caps | Enforces policy, workspace boundaries, and bounded resources. |
| Referents and elaboration | Resolves pronouns, follow-up references, and shape-based elaboration. |

See [The router](../architecture/router.md) and [Tools and policy](../architecture/tools-and-policy.md).

## Archive and Retrieval

**Job:** find the right passages, sessions, and documents, and keep them scoped.

| Organelle | What it does |
|---|---|
| Multi-channel archive | Retrieves by BM25, exact, field, date, and byte-trigram channels, with hard document scopes. |
| Prefilter and fastpath | Runs lexical prefiltering before neural scoring. |
| Compose | Builds evidence from small-to-big document regions. |
| Code index | Indexes files, symbols, and calls for code questions. |
| Coverage-first | Keeps every retrieved session in view for multi-session questions. |
| Multihop | Performs a second retrieval when the first hop does not contain the chain. |
| Folder watch and ingest | Keeps the archive in step with local files. |

See [Organ retrieval](../architecture/organ-retrieval.md).

## Document and Consumer QA

**Job:** turn retrieved evidence into an answer, and know when the answer is not
there.

| Organelle | What it does |
|---|---|
| Structured QA | Answers structured queries with an exact span and citation. |
| Open QA and open answer | Runs a docs-first gather, read, extract, and verify loop for open questions. |
| Consumer extraction and answer | Applies question-type branches and typed extraction to passages. |
| Answer selection | Collects candidates and enforces the answer-type and QA contracts. |
| Answer normalisation | Canonicalizes currency, units, dates, and percentages at the answer boundary. |
| Plan execution | Splits a multi-part request into sub-goals and keeps evidence per sub-goal. |
| Event ledger | Stores typed events and answers count, sum, difference, interval, and order questions. |
| State resolve | Reads the latest valid value and handles updates and supersessions. |
| Dialogue recall | Indexes user-question to assistant-answer exchanges. |
| Preference | Builds a preference profile when the question asks for a recommendation. |
| Verifier | Independently checks a produced answer or argument. |
| Neural gate | Accepts an answer-changing neural proposal only when it is verified or grounded. |

See [Consumer and resolution](../architecture/consumer.md) and [Memory and records](../architecture/memory.md).

## Memory and Records

**Job:** keep durable facts, documents, procedures, and episodes with provenance.

| Organelle | What it does |
|---|---|
| Fact store | Stores typed facts and supports latest-valid reads. |
| Memory imprint | Distills durable claims from turns and documents into the owner-scoped store. |
| Capture | Records abstentions and failures for optional offline adaptation. |
| Ledger | Keeps event and state evidence beside the archive. |
| State keys and state resolve | Handle append-only updates and supersedes chains. |
| Latent context | Keeps typed tool state and compact context mounts. |
| Session referents | Holds the explicit entity table for multi-turn conversation. |

See [Memory and records](../architecture/memory.md).

## Tool-Use

**Job:** choose the right tool, bind the right arguments, and keep state across
turns.

| Organelle | What it does |
|---|---|
| Call binder | Reconciles a tool call against spans in the request; copies only what was said. |
| Argument binding | Binds identifiers, roles, values, and schema fields. |
| Schema surface | Compiles a tool schema into a compact, readable surface. |
| Schema-slot binder | Reconciles units, roles, magnitudes, nested objects, and multilingual values. |
| Value completion | Finishes a typed value from the schema and the request. |
| Call plan and multi-call planner | Enforces required-call completeness and correct call count. |
| Tool selection | Shortlists tools and reranks them with a learned head. |
| Method selector | Chooses the intended method or substitute method for a clause. |
| Multi-turn agenda | Tracks pending orders, state, and next calls across turns. |
| Effects and policy | Checks what a call does and whether its footprint is legal. |

See [Tools and policy](../architecture/tools-and-policy.md), [Container argument
binding](../architecture/container-binding.md), and [Schema-conditioned call
decoder](../architecture/schema-call-decoder.md).

## Symbolic Calculation

**Job:** do exact arithmetic and aggregation over evidence; never estimate.

| Organelle | What it does |
|---|---|
| Business calculation | Parses money and table operations and computes them in exact decimal. |
| Cross-session aggregate | Counts, sums, averages, and differences turns by entity. |
| Event-ledger algebra | Supports window, distinct, count, sum, average, difference, interval, order, and frequency. |
| Temporal synthesis | Composes a temporal plan over the ledger, then verifies it. |
| Calendar | Resolves relative dates and holidays. |
| Sources | Chooses which table can answer when several are present. |

## Verification

**Job:** decide whether evidence supports a claim, and refuse when it does not.

| Organelle | What it does |
|---|---|
| Claim verification | Parses a claim, finds grounded evidence, and returns yes, no, or unknown. |
| Claim NLI | Optional cross-encoder judge for entailment and contradiction. |
| Canonical verification | Checks that a proposed command keeps its arguments. |
| Grounding | Shared copy, edit-distance, and grounding predicates. |
| Verifier | Independent symbolic checker; never generates a value. |
| Abstention | Frozen veto for unsupported answers. |

See [Reasoning under tools](../architecture/reasoning.md).

## Web Research

**Job:** answer open questions from the web when documents fail.

| Organelle | What it does |
|---|---|
| Web research | Multi-page grounded research with follow-ups and citations. |
| Web reasoning | Multi-hop reader between web search and the answer. |
| Research plan | Diversifies queries and aggregates an evidence pack. |
| Open QA and open answer | Docs-first policy; web only when documents fail. |
| Explain web | Web-backed recipes for command and concept questions. |
| CQ chat fallback | Semantic fallback through the CQ core, contract-gated. |
| Subagent planning | Decomposes complex multi-part tasks. |

See [Web reasoning](../architecture/web-reasoning.md).

## Visual

**Job:** read images, documents, charts, and handwriting; answer only from what
the image supports.

| Organelle | What it does |
|---|---|
| Visual-intent router | Classifies the page and the question intent, then routes to the right reader. |
| Document reader | Extracts typed spans, label-value pairs, tables, and relations. |
| Chart reader | Reads chart OCR, axes, ticks, legends, and bar/line/pie geometry. |
| OCR and HTR | Reads printed text and handwriting, with confidence gating. |
| VQA | Answers visual questions through the selected visual reader. |
| Page classifier and visual concepts | Classifies page type and visual concepts over frozen features. |
| Image organ | Turns an image into a command or an abstention. |

See [The model](../architecture/model.md).

## Runtime Learning

**Job:** use corrections and workspace state without retraining the whole body.

| Organelle | What it does |
|---|---|
| Memory imprint | Distills durable claims into the owner-scoped store. |
| Capture | Records abstentions and failures for the sleep cycle. |
| Songe sleep cycle | Optional offline personal head training with scrubbing, rehearsal, and dual-veto rollback. |
| Head training | Trains interchangeable linear/softmax heads. |
| OCR self-training | Personal handwriting and custom OCR adaptation. |
| Value memory | Stores scalar values learned from tool results. |

See [Runtime learning](../start-here/learns-at-runtime.md) and [Songe sleep
cycle](../start-here/songe-loop.md).

## Safety and Contract

**Job:** keep actions legal, confirmed, and inside the workspace.

| Organelle | What it does |
|---|---|
| Contract | Deterministic semantic check on a proposed command. |
| Call gate | Rejects invented or missing arguments. |
| Access and harness caps | Enforce policy and bounded resource use. |
| Effects | Declare what a call does and whether its footprint is legal. |
| Spaces, ACLs, and tenants | Keep workspace and tenant data isolated. |
| Safe bash | Provides a constrained file and shell interface instead of an unrestricted shell. |

See [Tools and policy](../architecture/tools-and-policy.md) and [Limits](../architecture/limits.md).

## The engine under the body

The serving path is not Python-only. The Rust crates run retrieval, inference,
and the hot path without a PyTorch runtime:

| Crate | Responsibility |
|---|---|
| `decoder-rs` | Quantized inference, decode/prefill, pointer-copy, vision, and call grammar. |
| `organ-rs` | Archive, retrieval, chart geometry, events, fact store, ledger, and code index. |
| `core-rs` | Routing fastpath, binding, call planning, catalogue, and span selection. |
| `calc/` | Exact decimal business arithmetic and symbolic aggregation. |

The surfaces are the shell, not organs: HTTP API (`tool_system/rebar_api.py`),
`rebar-code` MCP (`tool_system/rebar_mcp.py`), and the `dsh-rebar` UI. They call
the body through `ToolCtl` and report its answers, citations, and abstention
reasons.
