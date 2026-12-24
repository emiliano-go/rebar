# Organs and organelles

An **organ** owns a job end to end. An **organelle** is a specialized mechanism inside an organ. The table names the organelles that do a job; helper modules are grouped under the organelle they serve. Heads are listed separately in [Heads](heads.md).

This is the body's directory. Each organ has a short "what it attacks" line, then a table of its organelles with the failure each one attacks and how it works.

## Router and Policy

**Job:** decide what the request is, which organ should own it, and whether it may run at all.

**Attacks:** wrong tool or surface, unsafe or unauthorized calls, an invented argument, a refused personal-history turn that the archive could answer, an over-eager call, and an over-eager refusal.

See [The router](../architecture/router.md) and [Tools and policy](../architecture/tools-and-policy.md).

| Organelle | What it attacks | How it works |
|---|---|---|
| **Routing** (`core_py/routing.py`, `core_py/route_rs.py`, `organ/dense_route.py`, `organ/hybrid.py`, `core_py/cascade_router.py`) | Wrong tool/action, keyword misses, paraphrase, low-confidence route | Lexical and schema-aware scores, dense/hybrid scoring, a cascade decision, Rust fastpath. The hybrid path lets the model propose a template and the organ pick the verbatim value. |
| **Call gate** (`core_py/call_gate.py`) | A call with an invented or missing argument | Argument provenance in, `execute` / `ask` / `retrieve` / `decline` out. A chosen tool is not enough; the arguments must be grounded. |
| **Relevance gate** (`organ/relevance_gate.py`) | Over-eager tool calls and `no_tool` confusion | A deterministic relevance check before a tool is called or kept. |
| **Memory gate** (`core_py/memory_gate.py`) | A record-store refusal hiding an archive answer | Decides when a refused personal-history turn may read the archive; matches the fact's attribute, not just a shared word. |
| **Contract** (`organ/contract.py`) | An invalid tiny-model command proposal | A deterministic semantic contract accepts or rejects a canonical sentence proposed by a small model. |
| **Abstention organ** (`organ/abstain_organ.py`) | A false answer | A frozen veto kept separate from the answer producer, the model and the tool adapter. |
| **Access and caps** (`core_py/rebar_access.py`, `core_py/harness_caps.py`, `core_py/effects.py`, `core_py/space_acl.py`, `core_py/tenant_store.py`) | Unauthorized, unsafe or over-budget calls | Policy enforcement, tool-effect legality, workspace and org isolation, bounded resource schema. |
| **Referents and elaboration** (`core_py/referents.py`, `core_py/session_referents.py`, `core_py/elaboration.py`) | Wrong "it/that" resolution, follow-up drift | A structured last-turn referent record, an explicit session referent table, and shape-based elaboration recognition. |

## Archive and Retrieval

**Job:** find the right passages, sessions and documents, and keep every retrieved session in view.

**Attacks:** retrieval misses, lost sessions, fragmented documents, code questions over flat text, multi-hop questions, and evidence that is present but never read.

See [Organ retrieval](../architecture/organ-retrieval.md).

| Organelle | What it attacks | How it works |
|---|---|---|
| **Multi-channel archive** (`organ-rs/src/archive_search.rs`, `retrieval.rs`, `shard.rs`, `segment.rs`) | Retrieval misses, scope leaks, long-document reach | BM25, exact, field, date and byte-trigram channels fused with RRF; document scopes are hard filters; shards keep the archive out of core. |
| **Prefilter and fastpath** (`organ-rs` BM25 prefilter, `core-rs` fastpath) | Latency and candidate loss | A BM25 prefilter before neural scoring; Rust routing and scoring kernels on the hot path. |
| **Compose** (`organ/compose.py`, Rust compose) | Fragmented document context | Small-to-big composition: sentence split, conclusion lift, merge grounding, assembly. |
| **Code index** (`core_py/code_index.py`, `organ-rs/src/codeindex.rs`) | Code questions over flat text | A deterministic code-structure index (files, symbols, calls) instead of treating code as prose. |
| **Engram sidecar** (`organ/consumer/engram_sidecar.py`, `organ-rs/src/engram.rs`) | Lexical mismatch and recall | A document-retrieval n-gram sidecar; it scores documents, it is never a routing authority. |
| **Multihop** (`organ/consumer/multihop.py`) | An answer that needs a second retrieval hop | Conservative repair when the first retrieval lacks the chain. |
| **Coverage-first** (`organ/consumer/coverage_first.py`) | "Evidence present, one sentence read" | Interleaves retrieved turns by session, keeps one span per retrieved session, and unions context packages. Default mode is `all` on the coverage-first branch. |
| **Span hit** (`organ/consumer/span_hit.py`, `organ/consumer/rust_organ.py`) | Lost citation or hit mapping | Keeps the organ hit on the span and adapts the Rust organ to the consumer's span shape. |
| **Folder watch and ingest** (`organ/consumer/folder_watch.py`, `organ/consumer/ingest.py`) | Stale archives, unsupported files | An opt-in folder watcher keeps an `organ-rs` archive in step; file ingestion reads literal bytes. |
| **Coverage trace** (`organ/consumer/coverage_trace.py`) | Invisible evidence loss | A JSONL record of what each answer stage kept, written when asked. |

## Document and Consumer QA

**Job:** turn retrieved evidence into an answer, and know when the answer is not there.

**Attacks:** wrong answer type, fragments, missing evidence, multi-session counting, temporal intervals, knowledge updates, prior-chat recall, preference synthesis, structured archive queries, open questions, and multi-part plans.

See [Consumer and resolution](../architecture/consumer.md) and [Memory and records](../architecture/memory.md).

| Organelle | What it attacks | How it works |
|---|---|---|
| **Structured QA** (`organ/consumer/structured_qa.py`, `answer_style.py`) | Structured scripture and verse queries | A cached structural index (books, chapters, verses), deterministic proof, exact span and citation; `answer_style` turns the verified answer into a natural sentence while keeping the span underneath. |
| **Open QA and open answer** (`organ/consumer/open_qa.py`, `open_answer.py`) | Open or out-of-archive questions | A deterministic docs-first policy; the web runs only when documents fail. A bounded gather → read → extract/compare → verify loop produces a concise cited answer and qualifies subjective questions. |
| **Consumer extraction and answer** (`organ/consumer/consumer_extract.py`, `consumer_answer.py`, `consumer_span.py`, `consumer_text.py`) | Wrong answer type or shape | Typed extraction, question-type branches, a minimal-span extractive view, and text preparation. |
| **Answer-selection** (`organ/consumer/answer_select.py`) | Wrong candidate, fragments, over-abstention | Collects candidates from the primary reader, ledger, aggregate, synthesis, state and Rust hints; applies the type contract and the QA gate; replaces only weak or wrong-kind answers. Default mode is `on` on the answer-select branch. |
| **Answer-normalisation** (`organ/answer_normalize.py`) | Surface-form mismatch (currency, units, dates, percentages) | Canonical values at the answer and comparison boundary; the display form is kept when precision matters. |
| **Plan execution** (`organ/consumer/consumer_plan.py`, `consumer_plan_exec.py`, `plan_ledger.py`) | Multi-part questions and missing sub-goal evidence | Plan IR and DAG execution; each sub-goal retrieves with its own query and writes its evidence to a typed ledger. |
| **Multi-view** (`organ/consumer/multiview.py`) | Supply shortage, not ranking | Manufactures several answer views before selection, so the selector has something to choose. |
| **Prose reader** (`organ/consumer/prose_reader.py`) | Transcript readers failing on prose | A typed sentence reader for prose documents, separate from the transcript reader. |
| **Relation chain** (`organ/consumer/relation_chain.py`) | Possessive and relationship chains | Bounded relation chains over stated facts. |
| **Synthesis** (`organ/consumer/synthesis.py`) | Temporal plans that cannot be replayed or verified | Typed temporal answer plans over the evidence ledger: compose, then verify. |
| **Event organ and event ledger** (`organ/consumer/event_organ.py`, `event_ledger.py`) | Multi-session counting, intervals, order, sums, averages | A typed event inventory over the whole archive (entity, attribute, action, value, quantity, date, session, turn) and a query algebra: window, distinct, count, sum/avg/min/max, diff, interval, order, frequency. |
| **Episodic** (`organ/consumer/episodic_extract.py`, `episodic_ledger.py`, `episodic_scoring.py`, `episodic_temporal.py`, `episodic_turns.py`) | Dated transcript temporal reasoning | Turns, dates, durations, ordering and the episodic reader's scoring; the temporal branch handles "how long before/after", "how many days between" and "how long ago". |
| **Dialogue recall** (`organ/consumer/dialogue_recall.py`) | "Previous chat", "remind me", "you told me" | A user-question → assistant-answer exchange index; ranks exchanges by content and rare terms, separates topic preamble from the ask, and extracts the prior assistant answer. |
| **Memory answer and evidence** (`organ/consumer/memory_answer.py`, `memory_evidence.py`) | Personal-memory questions | The memory reader, span scoring and source hints. |
| **State resolve and state keys** (`organ/consumer/state_resolve.py`, `state_keys.py`) | Stale values, knowledge updates | The latest stated value by date, message order and update cues (`now`, `recent`, `changed`, `back to`, `again`); append-only updates, supersedes chains and latest-valid reads. |
| **Cross-session aggregate** (`organ/consumer/consumer_aggregate.py`) | Multi-session arithmetic | Turns as the evidence unit; entries keyed by the entity a quantity belongs to; the question's operation decides sum/count/difference/average. |
| **Consumer calendar** (`organ/consumer/consumer_calendar.py`) | Relative dates and holidays | Calendar expressions read out of a dated archive as dates (last week, a week before a holiday, Black Friday). |
| **Preference** (`organ/consumer/consumer_preference.py`, `preference_profile.py`, `preference_plan.py`, `preference_text.py`) | Subjective and recommendation questions | Transcript → preference profile → rubric planning → answer. |
| **Architecture and process answers** (`organ/consumer/consumer_arch.py`, `consumer_process.py`) | Architecture, diagram and process questions | Diagram and process recipes with cited spans. |
| **Claims and claim rules** (`organ/consumer/claims.py`, `claim_rules.py`) | Unstructured turn memory | Typed memory claims (events, states, dates, relations) extracted from a turn. |
| **Fact store and payload** (`organ/consumer/fact_store.py`, `fact_payload.py`) | Fact recall and serialization | The Rust fact-object store bridge and a compact self-describing fact payload. |
| **Verifier** (`organ/consumer/verifier.py`) | Invented arguments and answers | An independent symbolic checker; it never generates a value. |
| **Neural gate** (`organ/consumer/neural_gate.py`) | Neural overreach and underreach | Gates answer-changing neural arms; `agree`, `grounded` and `off` modes; a verified or corroborated proposal may replace a wrong rules answer. |
| **Step controller** (`organ/consumer/step_controller.py`) | Multi-step reasoning without a verifier | A typed step ledger, a verifier bus and a bounded planner. |
| **Plan state** (`organ/consumer/plan_state.py`) | Plans that cannot say what changed or why | A hierarchical, editable plan state for an executing agent. |

## Memory and Records

**Job:** keep durable facts, documents, procedures and episodes, with provenance and the latest state.

**Attacks:** stale facts, wrong state after an update, a personal-history answer that exists only in the archive, an unrelated fact record answering a question, memory capacity, and lost tool context.

See [Memory and records](../architecture/memory.md).

| Organelle | What it attacks | How it works |
|---|---|---|
| **Fact store** (`organ/consumer/fact_store.py`, `organ-rs/src/factstore.rs`) | Fact recall and staleness | Typed fact objects in a Rust store with a hard fallback rule when the shared library is absent. |
| **Fact payload** (`organ/consumer/fact_payload.py`) | Lossy or opaque memory serialization | A compact, self-describing string for a memory. |
| **Memory imprint** (`core_py/memory_imprint.py`) | "Only the session window remembers" | Distils durable claims (fact, preference, episode, procedure) from turns and documents into an owner-scoped store. |
| **Capture** (`core_py/capture.py`) | Blind spots in what the model failed to understand | Records abstains and failures for the `songe` loop. |
| **Value memory** (`core_py/value_memory.py`) | Repeated value lookup | Scalar values learned by name from tool results. |
| **Ledger** (`organ/consumer/ledger.py`, `organ-rs/src/ledger.rs`) | Flat retrieval missing event/state structure | An `EvidenceLedger` event/state sidecar over the archive. |
| **State keys and state resolve** (`organ/consumer/state_keys.py`, `state_resolve.py`) | Stale state | Append-only updates, supersedes chains, latest-valid reads, and the latest stated value by date and order. |
| **Episodic ledger and extract** (`organ/consumer/episodic_ledger.py`, `episodic_extract.py`) | Temporal state | Dated events and episodes extracted from turns. |
| **Latent context** (`organ/latent_context.py`) | Context bloat and lost tool state | A typed store, compact mounts and exact replay. |
| **Depth state** (`organ/depth_state.py`) | Memory capacity | Exact boundary tier plus compact interior tier. |
| **Session referents** (`core_py/session_referents.py`) | Wrong entity across turns | An explicit referent table for multi-turn conversation. |
| **Fact-attribute gate** (in flight, `opt/fact-router`) | An unrelated fact record answering a question | Requires the record's title/attribute to match the question's possessive attribute phrase; history questions prefer a grounded archive answer. |

## Tool-Use

**Job:** choose the right tool, call it with the right arguments, count the calls, and keep state across turns.

**Attacks:** wrong function, wrong argument role/unit/type, nested objects and arrays, missing required arguments, wrong call count, crossed arguments, wrong method, multi-turn state mismatch and empty turns.

See [Tools and policy](../architecture/tools-and-policy.md), [Container argument binding](../architecture/container-binding.md) and [Schema-conditioned call decoder](../architecture/schema-call-decoder.md).

| Organelle | What it attacks | How it works |
|---|---|---|
| **Call binder** (`organ/call_binder.py`, `organ/call_binder_parts/`) | Invented or missing arguments | Reconciles a tool call against the query's typed spans; the copy gate refuses an argument the user never said. |
| **Argument binding** (`core_py/argument_binding.py`, `extraction_bind.py`, `extraction_roles.py`, `extraction_values.py`, `schema_bind.py`) | Wrong or missing arguments | Identifier-shaped binding, role-based fallback, value readers, and schema-guided binding through the shared Rust binder. |
| **Schema surface** (`core_py/schema_surface.py`) | Schema vocabulary mismatch | Compiles a spec to compact text, gives it readable aliases, and builds a bounded shortlist. |
| **Schema-slot binder** (`core_py/argument_reconcile.py`, `organ/value_completion.py`) | Wrong units, roles, magnitudes, nested objects, multilingual values | Schema-conditioned reconciliation after planning: units and synonyms, numeric role binding by anchor/unit family, optional-scalar pruning, place/state/date repairs, DB condition lists, nested-object field roles. |
| **Value completion** (`organ/value_completion.py`) | Arguments the pointer cannot copy | Finishes a typed value from the schema and the request; opt-in (`REBAR_VALUE_COMPLETION`). |
| **Call plan** (`core_py/call_plan.py`, `core_py/call_plan_parts/`) | Missing or extra calls, loops | Required-call completeness, step fusion and a loop guard. |
| **Multi-call planner** (`tool_system/bfcl_parallel.py`, `core_py/handle_exec_parts/create.py`) | Wrong call count and crossed arguments | Required-call multiset and count, clause/entity grouping, described-value arrays, entity-kind pairing, range/numeric-array binding, per-call argument attribution. |
| **Tool selection** (`core_py/routing.py`, `organ/function_call_head.py`, `organ/toolset_select.py`, `organ/dense_route.py`, `tool_system/bfcl_shortlist.py`) | Wrong function, multilingual cue, duplicate names | Lexical shortlist plus a neural head reranker; canonical multilingual evidence tokens; duplicate-safe scores; set-level selection. |
| **Method selector** (`organ/method_select.py`) | Wrong method or substitute method | Supervised selector over method descriptions. |
| **Multi-turn agenda** (`organ/mt_plan.py`, `tool_system/bfcl_mt_agent.py`, `organ/consumer/plan_state.py`, `step_controller.py`) | Multi-turn state mismatch, pending order, future-context bleed | A typed agenda and pending FIFO, fragment ordering, compound action sequencing (`find X and move it`), state replay and no-file/no-method resume guards. |
| **Effects and policy** (`core_py/effects.py`, `core_py/rebar_access.py`, `core_py/registry_api.py`) | Unsafe or unauthorized calls | Tool-effect knowledge, access policy and registry validation. |

## Symbolic Calculation

**Job:** do exact arithmetic and aggregation over evidence; never estimate.

**Attacks:** counts, sums, averages, differences, intervals, totals, table questions and arithmetic over many sessions.

See [Consumer and resolution](../architecture/consumer.md).

| Organelle | What it attacks | How it works |
|---|---|---|
| **Business calculation** (`calc/business.py`, `business_answer.py`, `business_parse.py`, `business_vocab.py`) | Money and table questions | Parses the operation and table, computes per-group and cohort arithmetic, and reports the operation in the open. |
| **Cross-session aggregate** (`organ/consumer/consumer_aggregate.py`) | Counts, sums, averages, differences | Turns as the evidence unit; entity-keyed entries; the operation comes from the question. |
| **Event-ledger algebra** (`organ/consumer/event_ledger.py`) | Multi-session and temporal arithmetic | Window, distinct, count, sum/avg/min/max, diff, interval, order and frequency over the typed ledger. |
| **Temporal synthesis** (`organ/consumer/synthesis.py`) | Temporal plans that cannot be verified | Compose the plan over the ledger, then verify it. |
| **Calendar** (`organ/consumer/consumer_calendar.py`) | Relative dates and holidays | Calendar expressions as dates. |
| **Sources** (`calc/sources.py`) | Choosing the wrong table | Finds which table can answer when there are several. |
| **Plan ledger** (`organ/consumer/plan_ledger.py`) | Unverifiable arithmetic | Per-sub-goal evidence ledger. |

## Claim Verification

**Job:** decide whether evidence supports a claim, and refuse when it does not.

**Attacks:** true/false questions that need a verdict, unsupported claims, contradictions, invented arguments, false agreement, and over-refusal.

See [Reasoning under tools](../architecture/reasoning.md) and [Web reasoning](../architecture/web-reasoning.md).

| Organelle | What it attacks | How it works |
|---|---|---|
| **Claim verification** (`organ/claim_verify.py`) | True/false questions that need a verdict, not a summary | Parses the claim, finds grounded evidence, and returns yes/no/unknown with the evidence. |
| **Claim NLI** (`organ/claim_nli.py`) | Entailment and contradiction | An optional cross-encoder judge over an evidence sentence; see [Heads](heads.md#claim-nli-head). |
| **Canonical verification** (`organ/canonical_verify.py`) | Decoder proposals that lose or invent an argument | Source-grounded verification of the proposed canonical sentence. |
| **Grounding** (`organ/grounding.py`) | Ungrounded tokens | Shared copy, edit-distance and grounding predicates. |
| **Verifier** (`organ/consumer/verifier.py`) | Fabricated arguments and answers | An independent symbolic checker. |
| **Neural gate** (`organ/consumer/neural_gate.py`) | Neural overreach | Accepts a neural answer change only when it is verified or grounded. |
| **Abstention organ** (`organ/abstain_organ.py`) | False answers | A frozen veto. |
| **Relevance gate** (`organ/relevance_gate.py`) | Answering a request that should not reach a tool | A deterministic relevance decision. |

## Web Research

**Job:** answer open questions from the web when the documents fail, with multiple sources and citations.

**Attacks:** single-snippet answers, open questions with no archive evidence, multi-source comparison and conflicts, and "docs-first" drift (searching the web before the documents).

See [Web reasoning](../architecture/web-reasoning.md).

| Organelle | What it attacks | How it works |
|---|---|---|
| **Web research** (`organ/web_research.py`) | Single-snippet answers | Multi-page grounded research, follow-ups and archive persistence. |
| **Web reasoning** (`organ/web_reasoning.py`) | Multi-source comparison and conflicts | A multi-hop reader between web search and the answer. |
| **Research plan** (`organ/research_plan.py`) | Single-query coverage | Diversified research lanes and one aggregated evidence pack. |
| **Open QA and open answer** (`organ/consumer/open_qa.py`, `open_answer.py`) | Open questions with no archive answer | Docs-first policy; bounded gather/read/compare/verify; concise cited answer; explicit qualification for subjective questions. |
| **Explain web** (`organ/explain_web.py`) | Command, concept and A-vs-B questions | Web-backed recipes; CLI help is allowlisted and read without a shell. |
| **CQ chat fallback** (`organ/cq_chat_fallback.py`) | `no_tool`, `no_record`, `no_value` | Tier-1 semantic fallback through the Rust CQ core; contract-gated. |
| **Subagent planning** (`organ/subagent_plan.py`, `organ/subagent_route.py`) | Complex multi-part tasks | Deterministic decomposition and routing to bounded workers. |

## Visual

**Job:** read images, documents, charts and handwriting; answer only from what the image supports.

**Attacks:** DocVQA layout and label-value questions, ChartQA colour/series/value questions, OCRBench printed and handwritten text, CIFAR and VQA classification, and surface-form mismatches.

See [The model](../architecture/model.md).

| Organelle | What it attacks | How it works |
|---|---|---|
| **Visual-intent router** (`organ/visual_classify.py`, `organ/visual_reader.py`, `organ/visual_answer.py`) | Chart/document/photo misrouting; chart questions that never reach the chart reader | Classifies the page by OCR layout and ink cues, independent of question keywords; combines the page kind with the question intent and threads the image and classification into the readers. |
| **Document reader** (`organ/visual_reader.py`, `visual_layout.py`, `visual_grid.py`, `visual_relational.py`) | DocVQA layout, key-value, table and typed answers | Typed span reader, label→value layout pairing, row/column grid and relational join. |
| **Chart reader** (`organ/visual_chart.py`, `visual_chart_geom.py`, `visual_relational.py`) | ChartQA values, colour, series, legend, median, extremes | Chart OCR plus Rust chart geometry (axes, ticks, colour clusters, bars, lines, pie); legend/end-label → series and colour; OCR/geometry reconciliation; image passed into the primary path. |
| **OCR** (`organ/visual_ocr.py`, `organ/htr_organ.py`) | Printed and handwritten OCR errors | Verify-first Tesseract, foreground-aware preprocessing, a gated multi-PSM ensemble, a confidence-gated lexicon repair and the HTR head in `auto` mode; a line-mode extension is in flight. |
| **VQA** (`organ/visual_vqa.py`, `organ/visual_vqa_head.py`) | Visual question answering | Chooses the reader for the visual question; the VQA head is an optional high-confidence path. |
| **Answer-normalisation** (`organ/answer_normalize.py`) | Currency, units, dates, percentages and surface forms | Canonical values for comparison and display; see [What counts as a win](policy.md) for the metric rule. |
| **Page classifier** (`organ/visual_classify.py`, `visual_head.py`, `visual_probe.py`) | Page type and visual concept classification | Zero-shot prompt bank, small heads over frozen features, and linear/MLP probes. |
| **Visual concepts** (`organ/visual_concepts.py`, `visual_prompts.py`) | Concept and spatial-region questions | A prompt bank, local CLIP/SigLIP encoding and left/center/right region description. |
| **Image organ** (`organ/image_organ.py`) | An image that should become a command or an abstention | Turns an image into a canonical command or abstains; on by default. |
| **Visual image and encoding** (`organ/visual_image.py`, `visual_core.py`, `visual_encoding.py`, `vision_cq_runtime.py`) | Image parsing, feature extraction and encoder serving | Header/pixel statistics, shared state and types, CLIP/SigLIP encoding, and the Rust CQ runtime. |

## Runtime Learning

**Job:** learn from corrections and use what was learned without retraining the whole body.

**Attacks:** cold start, a no-feedback loop, personal adaptation, and stale value lookup.

See [Training](../architecture/training.md) and [Memory and records](../architecture/memory.md).

| Organelle | What it attacks | How it works |
|---|---|---|
| **Memory imprint** (`core_py/memory_imprint.py`) | Conversation-only memory | Distils durable claims into the owner-scoped store. |
| **Capture** (`core_py/capture.py`) | Blind spots | Records abstains and failures for the sleep cycle. |
| **Songe sleep cycle** (`training/songe_sleep_cycle.py`) | Personal head adaptation | An opt-in offline cycle with secret scrubbing, REM anchor rehearsal and dual-veto rollback. |
| **Head training** (`organ/head_train.py`) | Semantic routing head training | Interchangeable Rust, NumPy and torch linear-softmax backends. |
| **OCR self-training** (`organ/ocr_self_train.py`) | Personal handwriting and custom OCR | Two-layer zero-retrain personal OCR adaptation. |
| **Value memory** (`core_py/value_memory.py`) | Repeated value lookup | Scalar values learned from tool results. |
| **Latent context** (`organ/latent_context.py`) | Context bloat and lost tool state | A typed store, compact mounts and exact replay. |

## Safety and Contract

**Job:** keep actions legal, confirmed and inside the workspace.

**Attacks:** unsafe execution, unauthorized calls, unconfirmed destructive writes, cross-tenant leaks, runaway loops and unhelpful refusals.

See [Tools and policy](../architecture/tools-and-policy.md) and [Limits](../architecture/limits.md).

| Organelle | What it attacks | How it works |
|---|---|---|
| **Contract** (`organ/contract.py`) | Invalid or hallucinated command proposals | A deterministic semantic contract on the proposed sentence. |
| **Abstention organ** (`organ/abstain_organ.py`) | False answers | A frozen veto. |
| **Call gate** (`core_py/call_gate.py`) | Invented arguments | Argument provenance before execution. |
| **Access** (`core_py/rebar_access.py`) | Unauthorized actions | A policy abstraction: the model enforces, the harness decides. |
| **Harness caps** (`core_py/harness_caps.py`) | Runaway loops and cost | One schema for every bounded resource a turn may spend. |
| **Effects** (`core_py/effects.py`) | Illegal footprints | Tool-effect knowledge: what a call does and whether its footprint is legal. |
| **Spaces, ACLs and tenants** (`core_py/space_acl.py`, `core_py/tenant_store.py`) | Cross-workspace and cross-tenant leaks | Org spaces, record ACLs and one SQLite store per tenant. |
| **Safe bash** (`core_py/safe_bash_turn.py`, `core_py/safe_bash/`) | Unsafe shell execution | A safe bash/file DSL instead of an unrestricted shell. |
| **Offers** (`core_py/offers.py`) | Unhelpful refusals | The vocabulary behind a refusal's offer buttons. |

## The engine under the body

The body is not a Python-only system. The Rust crates are how it runs without a PyTorch runtime:

| Crate | Responsibility |
|---|---|
| `decoder-rs` | Zero-PyTorch inference: CQ2/CQ3/CQ4 kernels, decode/prefill, pointer-copy, vision and call-grammar ABI. |
| `organ-rs` | Archive and retrieval, chart geometry, events, fact store, ledger, reader, shortlist, toolset, vision, engram, code index, sheets. |
| `core-rs` | Routing fastpath, binding, call planning, catalogue, head training, reasoning, span selection, text. |
| `calc/` | Exact decimal business arithmetic and symbolic aggregation. |
| `proofs/` | Lean 4 proofs for the CQ kernels (`RebarCqPerformance.lean`). |

## Surfaces

The surfaces are the shell, not organs: the HTTP API (`tool_system/rebar_api.py`), the `rebar-code` MCP server (`tool_system/rebar_mcp.py`), and the `dsh-rebar` UI. They call the body through `ToolCtl` and report its answer, citations and abstention reasons.
