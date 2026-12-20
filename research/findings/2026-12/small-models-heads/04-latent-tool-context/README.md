# 04 - Latent tools + latent context: organs as server-side calls mounted into attention

**Confidence:** medium (one detailed paper, two backbones, plus a converging distillation paper)
**Promise for Rebar:** very high - this is Rebar's own architecture pattern, validated at 9B and on a byte-level hybrid.

## Claim

A small model does not need the answer in its weights if it can *request* the answer from a
deterministic source at generation time. The strongest form is: the model writes a short tool
instruction inside its thinking, an inference server executes it in place against a deterministic
store, and the result is encoded by the model itself into K/V that are mounted on the full-attention
layers - never entering the token sequence or conversation. This preserves exactness (the source is
deterministic), keeps prefill O(1) per query, and makes knowledge updates instantaneous (edit the store,
not the weights).

## Cross-paper evidence

- **zmem / Latent Tools and Latent Context (2612.00790)** - evaluated on LD3, a byte-level
  hybrid-attention model, and on Qwen3.5-9B.
  - Private tool table: 3/16 correct without sources and "every wrong answer is fabricated"; 15/16 with
    pages mounted. Engineering handbook: 0/12 -> 9/12. Prompts 10-14x shorter than putting the source
    text in context.
  - Self-issued search instructions: 44/48 held-out questions on synthetic memos, 11/13 on the private
    handbook and tool table.
  - Cost: the server's inverted literal index searches 312 MB of sources in 1.2 ms on average; over 8
    turns of source-based QA, prefill per turn drops from 2.7-2.9 s to 0.49 s; a page cache hit cuts
    time-to-first-token from 2.0 s to 0.23 s.
  - Training matters for trust: with pages mounted mid-thinking and digits on pages, the model copies
    verbatim only after training; on-policy preference training forms the habit of using sources.
    On Qwen3.5-9B the same framework raises held-out QA on synthetic memos from 0/48 to 42/48.
  - Mounting: 32 pages score 9/30 when encoded separately but 30/30 when encoded together.
- **Artifact Distillation (2610.37680)** - a training-free analogue: a teacher externalizes its
  procedure into an artifact bank the student queries at inference. Claude Haiku 4.5 with a
  Claude-Opus-4.5-written bank reaches 0.707 vs 0.647 for unaided Sonnet 4.5 on spatial reasoning at
  60% of its cost, and ties Sonnet on table joining (0.675 vs 0.698) at 89% cost. The same raw bank
  raises Qwen3.5-27B pooled 0.730 -> 0.800. Transfer is predicted not by the teacher-student gap but
  by whether an artifact "applies across instances and supplies a step the student is missing".
  Cleaning the bank hurts small models: Haiku's pooled gain falls +0.071 -> +0.039 because
  redundancy is functional (repeated exposure), while big models gain less from the raw bank
  (+0.020 Sonnet, +0.026 Opus).
- **PRECOG (2608.02560)** - the same principle with recurrent state: the server injects a
  precomputed state instead of re-ingesting text, exactly for position-agnostic SSMs. It shows the
  boundary condition: this works because the state is position-agnostic; a Transformer KV-cache is
  position-entangled.

## Synthesis

Three papers describe one architecture family: *external deterministic source + model-internal
representation of the retrieved page + no context growth*. The critical design variables are
(i) who issues the request (model vs server), (ii) how the page is encoded (by the model itself vs by
a separate encoder), and (iii) how much training is needed to trust the page (none for pre-mounted
text pages; on-policy training for mid-thinking KV mounts and for digits).

## Applicability to Rebar

- Rebar's Rust organs are exactly the "deterministic sources". The paper's evidence says the interface
  should be: model emits a typed call -> organ executes -> result is encoded by Rebar's own forward
  pass and mounted as K/V at the full-attention layers, not appended as bytes.
- The 10-14x prompt-length reduction and O(1) prefill are directly relevant to a 3.08M byte-level model
  where context is expensive.
- The fabrication result is the caution: without sources the model answers confidently and wrongly
  (3/16 with all wrong answers fabricated). Rebar's abstention organ (finding 06) must be able to say
  "no source" rather than guess.
- The artifact-distillation result suggests keeping multiple redundant copies of an organ's guidance in
  the bank for a small model, not a deduplicated minimal set.

## Expected gain / risk

- Gain: potentially the largest single lever - exact knowledge with no weight updates, plus large
  prefill savings on reuse. On LME-style tasks, sources could move a small model from near-guess to
  parity with in-context text.
- Risk: requires inference-server integration (Rebar's harness must support in-place execution); and
  the model must be trained to trust/copy pages, which is a new training objective (on-policy
  preference), not free.
- Risk: 32 separately encoded pages collapse (9/30), so mounting must batch pages together - a
  concrete implementation constraint.
- Risk: all evidence is at 9B / 27B / Haiku scale; a 3.08M model may lack the capacity to both reason
  and use pages. But the byte-level LD3 result is the closest architectural match.

## Open questions
- Can a 3.08M model learn the latent-tool grammar at all, or does it need the source text pre-mounted?
- Is one organ call per turn enough, or does the model need multi-call planning?
- Does the organ output need to be K/V, or would a small dedicated reader head over the organ output be cheaper at this scale?
