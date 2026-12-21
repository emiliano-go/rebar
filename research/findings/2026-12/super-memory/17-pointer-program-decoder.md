# 17 - Pointer-program decoder: emit typed pointers and an operator, not an answer string

**Claim.** The measured wall is operand binding, not answer algebra. A 3M decoder
should therefore emit a short **typed program whose operands are pointer tokens
into the evidence**, and a deterministic executor should manufacture the value.
The output alphabet becomes `{operator, pointer*, render}` instead of free bytes.
This is the only candidate that attacks binding with a mechanism that has already
been measured to work on this arm: a bilinear pointer head over frozen hidden
states reaches **93.97% top-1** (99.8% top-5) for copied source spans, against
2.98% chance (`super-transformers/pass2/09-span-decode.md`).

**Why this is not incremental.** SpanDecode changes the output alphabet to
template plus pointer. CAP emits a typed answer program with a certificate. TSR
ranks certificates. None of them makes the program's operands *pointers*, and
none combines the pointer head (a measured 32k-parameter binding circuit) with an
executor that computes aggregates. This is a different object: the model selects
operands, the executor computes, the certificate types the result.

**Cross-domain inputs.**
- `super-gap-lme-formation/01`: manufactured pool reaches .514 exact recall but a
  lexical/type prior selects it at r@25 .098. Operand binding is the bottleneck.
- `super-gap-lme-formation/02` CAP: typed ledger + closed program grammar +
  executor + manufacture certificate.
- `super-gap-lme-formation/03` TSR: rank by certificate (operator type, operand
  authority, recomputation), not surface similarity.
- `super-gap-lme-formation/04` AAC: grammar delivery has zero independent EM gain;
  it is a delivery layer, so the value must come from binding and execution.
- `super-gap-lme-formation/06`: nearest-noun binding scores .000 pool recall;
  authority filtering is the only binding signal that worked (.594 vs .281);
  dedupe is not the lever.
- `super-transformers/pass2/09` SpanDecode: 68.7% of target bytes are verbatim
  substrings; 99.7% are covered by prompt copy or a 4-gram template dictionary;
  pointer head top-1 93.97% on frozen states while attention mass on the copied
  source is at chance (rank ~30/64).
- `super-decode/01`: row packing means a batch of pointer candidates is cheap in
  weight traffic.

**Novelty versus specific prior work.**

| Prior | What it does | What this adds |
|---|---|---|
| SpanDecode (pass2 09) | template trie + pointer tokens for copied spans | the pointer selects **operands of an operator**, not just copied answer bytes; the value may not appear in the source at all |
| CAP (super-gap 02) | program with typed operands and a certificate | operands are **pointer distributions** over evidence positions, so binding is learned rather than extracted by string match |
| TSR (super-gap 03) | certificate-based ranker | consumes the pointer program's certificate; pointer confidence is an additional feature |
| PCR (super-memory 3.3) | retrieval plan with insufficiency certificate | the program **constructs the answer**, not the evidence set |
| PoT / PAL | free-form code generation | closed typed grammar, pointer-only operands, deterministic executor, no arbitrary code |
| AWA (super-gap 05) | witness structures for absence/preference | a witness is a program with a nearest-mention pointer or a criterion set |

**Mechanism.**

```
grammar P := OP ptr+ (render)
OP := COUNT | SUM | DIFF | LATEST | ORDER | DATE_DIFF | UNION | EXISTS | ABSENT | PREF

decode step:
  h_t -> operator head (small softmax over 10 ops)
  h_t -> pointer head: score_j = h_t^T Wq Wk h_j for source positions j
         (32k params; measured 94% top-1 for copy)
  h_t -> render head: template trie over legal surface forms
execute:
  operands = top-k pointer spans (deduped, authority filtered)
  value, unit, residual = eval(OP, operands, ledger)
certificate:
  {program, operand_ids, operator, value, unit, reexecution_ok, residuals}
select:
  rank by certificate completeness, pointer margin, operand authority, type match
```

- The pointer head can emit *multiple* operands for COUNT/SUM/UNION; a stop token
  ends the list.
- ABSENT/PREF use the AWA witness: nearest mention pointer, or positive/negative
  criterion pointers.
- If no operand clears the pointer margin, the program is `UNKNOWN` and the
  answer is qualified or abstained, never free-generated.
- The byte head remains as a fallback only for render templates, so the model
  cannot invent numbers outside the executor.

**Quick evidence and the binding wall.** Three lexical binding probes all fail:
raw-document keyword counts match gold exactly on 9.8% (sentences) and 19.5%
(sessions) of 41 multi-session count rows; imprint-entry overlap matches on 2.4%
with a mean absolute error of 17 entries. Structured memory does not make
lexical binding work. The pointer head is the only measured binding circuit on
this arm, and it is not lexical: it reads the hidden state's existing alignment
(94% top-1) that the attention circuit does not expose.

**Expected gain (arithmetic, not a measurement).** Multi-session has 133 rows and
89 count-like questions; the manufactured pool on oracle evidence reaches .564.
If the pointer program binds operands correctly on a fraction `b` of count rows
and the executor is exact, MS EM rises by roughly `.564 * b * 89/133` over the
current .098. At `b=.3`: +.113 MS (+3.0 overall). At `b=.5`: +.188 MS (+5.0
overall). At `b=.7`: +.264 MS (+7.0 overall). The executor is the part we can
make exact; `b` is the unknown.

**Falsifiable predictions.**
1. A 32k-param pointer head trained on synthetic operand-selection tasks (not
   LongMemEval) reaches >=.70 top-1 on held-out synthetic operands; if it is at
   chance, the 94% copy result does not transfer to semantic operands and the
   candidate is dead.
2. With oracle operator and oracle operand count, the executor reproduces gold
   on >=.8 of addressable multi-session count rows; if not, the ledger/table is
   the bottleneck, not binding.
3. Injecting pointer-program candidates into the saved pool raises MS EM above
   the ASC-BV verifier's .1053 baseline and above the .1128 incumbent; the
   random-score control must not.
4. If pointer top-1 is between .3 and .5, the gain is positive but below +2
   overall; report it as a mechanism win, not a breakthrough.

**Test assignment.** Larger test, half a day: generate synthetic operand tasks
from event logs (entities, counts, near-miss spans), train the 32k pointer head
on CPU against frozen hidden states, evaluate held-out operand top-1. If >=.70,
run the executor on the saved multi-session rows with oracle operators. Owner: a
test agent that can load the shipped arm and train a tiny head; no model server.

**Risks.**
- The 94% copy result is for spans that literally appear in the source; aggregate
  operands are scattered and may not be contiguous.
- The operator may be wrong even when the operands are right.
- The ledger may not contain the events, so the executor returns empty.
- Pointer training labels are synthetic; the transfer to LME operands is the
  entire bet.
- The head is 1% of the model; at 3M, 32k parameters is real capacity.

**Implementation sketch.** Add a pointer head to the existing decoder state, a
grammar FSM for operator/pointer/render, and a Python executor over the saved
event ledger. Prototype entirely in `research/prototypes/super-memory/`; no
product code.
