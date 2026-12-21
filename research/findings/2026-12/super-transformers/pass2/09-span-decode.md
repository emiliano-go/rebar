# 09 - SpanDecode: an extractive output space with a template grammar

**Status:** candidate with local evidence (pointer probe, coverage decomposition, attention probe); not yet
trained end to end. **Promise:** very high. **Confidence:** high. **Why not incremental:** it changes the
output alphabet, not a coefficient.

## Claim

For Rebar's task the target is almost entirely a function of two things: a canonical template and spans of
the user's own bytes. The decoder should emit exactly those - template segments from a closed trie plus
pointer tokens that copy a source span - instead of generating bytes freely. A 3M model then spends its
capacity on *selection and ordering*, which is the part that is actually hard, instead of on re-typing
bytes it can already see.

## Local evidence (this scan)

| Measurement | Value |
|---|---|
| Val target bytes that are verbatim substrings (len >= 2) of the user text | 68.7% |
| Val target bytes covered by prompt copy OR a 4-gram template dictionary from train targets (1,977 entries) | **99.7%** |
| Val target 4-grams that recur in >= 5 other targets | 97.3% |
| Attention mass on the source position of a copied byte (chance 1/64 = 0.0156) | 0.001-0.022, rank ~30/64 |
| Bilinear pointer head on frozen hidden states, 32k params, held-out rows | **top-1 93.97%, top-5 99.8%** (chance 2.98%) |

The two halves matter together: the output space is nearly closed (99.7%), and the alignment needed to
fill it is already linearly present in the representation (94% top-1) even though the attention circuit
does not expose it (chance). The current decoder has to re-derive from scratch what the hidden state
already knows.

## Mechanism

Output alphabet `A = T u P` where `T` is a trie of template segments (byte strings, ~2k entries) and `P` is
a pointer token. Decoding:

1. The decoder state `h_t` chooses a template continuation from the trie (constrained to valid prefixes) or
   opens a pointer.
2. A pointer emits `(start, length)`: `start` is scored bilinearly `h_t^T Wq Wk h_j` over source positions
   `j` (the 32k-param head measured above), `length` is a small categorical head.
3. The grammar FSM is over template-trie states and pointer states, so invalid outputs are unrepresentable
   exactly as today.
4. The byte-1 head is retained as a fallback for out-of-vocabulary bytes, so the model can still emit
   anything (no hard ceiling).

Parameter accounting: the pointer head is 32k (1% of the model); the trie is data, not parameters; the
template-selection logits can share the existing tied head over the trie's first bytes.

## Novelty versus prior work

- Pointer Networks and CopyNet add a copy distribution to a seq2seq decoder; Rebar's pointer head
  (`pc_head`, `pointer_head=1`) is an *auxiliary* mix with the vocabulary distribution, and the hybrid slot
  repair is a deterministic post-hoc re-pick. SpanDecode makes spans the *primary* output alphabet with a
  grammar over template and pointer states.
- The repo's copy gate checks that generated values are grounded; SpanDecode guarantees it by construction
  (a pointer cannot emit an ungrounded byte).
- Differential: recent span-based and edit-based decoders operate on subword tokens; this is byte-level,
  where a span is the natural unit because the prompt is the vocabulary.
- Cross-reference: super-decode's branch-tree grammar verification is the decode-side machinery that
  makes a pointer grammar cheap to verify.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| BFCL argument EM | +5 to +15pp | argument values become copies instead of generations |
| LME EM/F1 | +2 to +5pp | answers are often spans of the context |
| perplexity | not comparable | the output space changes; report target reconstruction rate instead |
| decode speed | +20% to +50% | a pointer token replaces many byte steps |
| parameters | +32k to +50k | pointer and length heads |

## Falsifiable predictions

1. With a 2k-entry template trie built from train targets and the frozen arm's hidden states, >=95% of val
   target bytes are reconstructible as template + pointer spans (the 99.7% greedy bound is optimistic;
   this is the constrained-decoder number).
2. The pointer head's top-5 source accuracy stays >=95% when trained end to end with the template grammar
   (it is 99.8% frozen).
3. BFCL argument EM improves >=3pp over the byte decoder at equal decode budget; if <2pp the candidate is
   killed.
4. The fallback byte path is used on <5% of target bytes; if it is used more, the template dictionary is
   too small and the result is a dictionary artifact.

## Implementation sketch

- Python: template trie from the training targets, pointer head, grammar over (trie state | pointer state),
  training loss over pointer targets derived from the existing alignment.
- Rust: new grammar state kind `SPAN(start,len)`; the copy is a memcpy from the band buffer into the output,
  and the KV cache advances by the span length (reuse forced-run batching). The pointer scores reuse the
  existing `pc_head`-style matmul.
- Evaluation: BFCL and LME through the normal harness, no scorer changes.

## Risks

- The template trie may overfit the train distribution and fail on novel tool schemas. Mitigate with the
  byte fallback and a schema-conditioned trie.
- Span alignment (which source span a target byte came from) is ambiguous when the text repeats a value;
  use the pointer probe's 94% as the noise floor, not 100%.
- The grammar over spans makes the FSM state larger; verify against the existing FSM tests.
