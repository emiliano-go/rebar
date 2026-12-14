# The decoder

The decoder is the byte model used as a repair loop, never as an
authority. The rules answer everything they can; the network sees only
refusals, and even then it may only propose a canonical rephrasing of what
the user already said.

## The contract, step by step

1. **Abstain gate.** The doorman handles the text first. Only abstentions
   with reasons `no_tool`, `no_action`, `no_subject`, `no_value`,
   `action_not_allowed`, `ambiguous`, or `unsupported_field` reach the
   decoder (`REBAR_DECODER=1`).
2. **Constrained decode.** Decoding runs under a finite-state grammar
   (`organ/grammar.py`): battery templates for personal tools, a bench
   grammar for cross-tool canonicals (`verb handle anchor value, ...`
   pairs), and a segmented grammar that derives candidates freely but
   constrains values to canonical shapes. UTF-8 continuation is tracked
   strictly, so broken sequences are unrepresentable rather than merely
   unlikely. Decode carries a confidence score (mean token probability);
   proposals below the floor (default 0.98, `REBAR_DECODER_MIN_CONFIDENCE`)
   count as no proposal.
3. **Copy gate.** Proposed values must echo the user's words: numeric
   tokens exact, alpha tokens within edit distance 1 (length under 6) or
   2 (length 6+). Registry grammar tokens are exempt because they come
   from the grammar, not from invention. `REBAR_COPYGATE` tunes the gate.
4. **Replay.** The proposal re-runs the full pipeline: secret scan,
   validators, confirm gates, journaling. A blocked proposal keeps the
   original refusal; failures degrade to the doorman's answer.

Schema-conditioned decoding (v2, `REBAR_DECODER_V2`) may render candidate
tool specs into the prompt so the proposal is conditioned on the live
registry templates. Long prompts stay on the torch prefill path; the Rust
decoder serves the repair path it is measured for.

## Backends

- **Torch** (`organ/decoder.py`): the reference implementation.
- **Rust** (`decoder-rs`, `REBAR_DECODER_BACKEND=rust`,
  `REBAR_DECODER_RS_LIB`): ring-buffer KV carry across steps, shared RoPE
  trig, grouped pool experts, a 4-row shared-x matvec, and a persistent
  thread pool for prefill. Logits are parity-gated against torch on a
  fixed battery; a backend that drifts fails the gate instead of shipping
  quietly. Weights are dumped from the checkpoint by
  `tool_system/dump_decoder_weights.py` at bootstrap.
- **Speculative verification** (`step_all` plus snapshot and rollback in
  `decoder-rs`) is implemented and measured parity-identical, but not
  enabled in serving: prompt-lookup acceptance was too low to pay for
  itself on the repair shapes that actually occur.

Window honesty: the trained window is 128 bytes. Larger windows
(`REBAR_WINDOW`, `RB_WINDOW`) are configuration for experiments and are
labelled *extrapolated* everywhere they appear; nothing claims 32K as a
trained property.

## Hybrid slot filling and the pointer head

Grammar decides the shape of a command; values still have to come from
the user's sentence. Two mechanisms copy instead of generating:

- **Slot extractor** (`REBAR_SLOT=1`): a copy-only span tagger (same byte
  model class, no generation) marks value spans in the request text.
  Filling runs in two passes: anchor-proximity first (a span binds to the
  nearest missing field whose anchor word precedes it within 40 bytes,
  as in "base 10, height 5"), order-based only as fallback. String spans
  never cross commas (the pair separator); numeric spans parse to numbers.
  A span is a copy, so the hallucination class cannot occur by
  construction. The hybrid path (`REBAR_HYBRID`) re-picks invented values
  verbatim from the request when a span covers them.
- **Pointer head**: a copy head on the model that points into the input
  instead of emitting bytes, trained by an auxiliary copy loss with its
  own learning-rate group (probe-proven at 1e-3, cosine schedule) while
  the trunk trains at the base rate. Pointer attention is blocked over
  query positions so long sequences stay bounded, and gradient
  checkpointing keeps the joint-chunk path in memory. Its checkpoints are
  scored by the same gates as every other proposal.

## Arms

Checkpoints live outside the repo (`/data/ornith-byte/`); the published arm
is documented in [The model](model.md). The current serving arm is the
battery arm (personal tools). Cross-tool arms track the bench grammars and
are reported with their battery numbers wherever they are quoted; an arm
without a current battery row is not quoted at all.
