# 11 - Provenance-typed FSM: compile the argument ledger into constrained decoding

**Second pass. Rank 4. Expected: lowers wrong-args failures; decode cost rises only at slot boundaries.**

## Claim
The constrained-decoding grammar should encode not only syntax but provenance: each slot has an allowed source set (user text, tool result, memory record, must-ask). Bytes are only expandable if some admissible source can supply them; when none can, the "ask" or "decline" branch is forced. The post-hoc copy gate becomes a decoding-time invariant.

## Cross-domain evidence
- `tool-calling` finding 01 (argument provenance and state ledger): wrong_args is ~60% of BFCL failures; route 97.0%, action 69.0%, args 19.5-23.2%. SAP/StateAlign/CAREFUL converge on per-argument provenance.
- `tool-calling` finding 13 (structured decoding trade-offs): grammar-forced drafts help latency; never parallel-fill dependent slots.
- `memory-organs` finding 01 (authority is a hard gate, separate from utility) and `super-memory` CAG: admissibility is query- and consumer-conditioned; authority is not a ranking feature.
- super-decode 04 (branch-tree grammar verify): the tree is built from the grammar frontier; a provenance-typed frontier is a strict subset.
- Repo docs: the copy gate rejects ungrounded slot values after decode; hybrid repair re-picks invented values as verbatim spans.

## New conclusion
Rebar's grounding enforcement is currently *post hoc*: decode freely, then reject or repair. A provenance-typed FSM moves the same predicate before the byte: the allowed-source set determines which bytes can be generated at all. That changes the failure mode from "rejected proposal" to "forced question", and it makes the argument ledger executable rather than advisory. No scanned paper compiles provenance into the grammar itself; GaaD compiles grammar into the draft, and Structured Decoding trade-offs compiles schema into masks.

## Novelty vs prior work
SAP/StateAlign/CAREFUL enforce argument provenance after generation; the repo's copy gate rejects ungrounded spans post hoc; GaaD compiles grammar into the draft. This compiles the provenance ledger into the FSM itself, so inadmissible bytes are unrepresentable rather than rejected.

## Mechanism
For each slot, a source descriptor `{kind, span ids, authority, freshness}`. The FSM state carries the admissible span set; byte expansion is allowed only if some span contains a matching continuation (a trie over source spans). If the set is empty, the only transitions are `ask` and `decline`. On commit, the chosen span id is recorded in the ledger.

## Expected effects
- Wrong-args share falls; copy-gate/hybrid-repair counts fall (they should become rare).
- BFCL args category up; overall is gated by the official aggregation (see `tool-calling` INDEX).
- Decode cost: a trie lookup per byte at slot boundaries; free-text spans unchanged.
- Risk of more abstention: an empty source set forces a question, which may be scored wrong on BFCL.

## Falsifiable predictions
1. On Rebar's local BFCL subset, `gate_rejected` and hybrid repairs drop by >50% with the typed FSM.
2. Args accuracy rises more than route/action (which the FSM does not touch).
3. Abstention rises on cases where the ledger is empty; the net score depends on whether BFCL credits the question - measure both.
4. Decode time rises <10% on tool-call prompts because most bytes are outside slots.

## Implementation sketch and risks
Slot schema with source kinds, a span trie per slot, FSM integration, ledger commit. Risks: the ledger must be correct or the model is forced to ask; dependent slots need ordering (never parallel-fill); the copy gate's edit-distance tolerance must be preserved or legitimate morphological variants are blocked.
