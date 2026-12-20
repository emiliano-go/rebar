# 06 - Abstention is eroded by tool fine-tuning; protect it in a separate organ

**Confidence:** high (direct measurement in 6 small models + a fabrication result + a verifier design + my toy replication)
**Promise for Rebar:** high - BFCL irrelevance is a scored category and Rebar's 23.96% overall leaves it exposed.

## Claim

Learning to call tools through the weights reliably destroys the complementary skill of *not* calling
them. The erosion is large (30-75 points of correct abstention), it happens under both expert-teacher
and self-judged feedback, and replay only partially prevents it. A separate, frozen (or independently
trained) decision organ that gates the tool head preserves abstention, whereas a shared head cannot
have both.

## Cross-paper evidence

- **SLM on the job (2612.28037)** - across six 0.8B-1.7B models, "Correct abstention fell by 31 to 75
  points for all six models under teaching, and by 30 for LFM2.5 and 63 for Qwen3.5 under judging, all
  significant." Models learned to call a tool even when none fitted. The one arm that did not harm the
  reasoning model's other skills was learning from its own verified successes.
- **zmem (2612.00790)** - without source access the byte-level model answers 3/16 and 0/12, and
  "every wrong answer is fabricated". With deterministic pages mounted it reaches 15/16 and 9/12. The
  model's failure mode is confident invention, not silence.
- **Typed Plans, Lightweight Judges (2612.17231)** - a decision-only verifier (JEV) that returns label
  probabilities with a fixed threshold, screening a typed IR plan before and after each step, matches a
  large reviewer system on BFCL Non-Live (91.2 vs 91.8 relevance; GPT-4o alone 90.9) with 9.5x fewer
  reviewer calls, 19x less harm (0.6% vs 11.7%) and a 2.9x better help:harm ratio (9.1:1 vs 3.1:1).
  LoRA tuning raises relevance to 94.9. A typed IR is broken less by the reviewer than a graph plan
  (9.1:1 vs 3.7:1).
- **When the Loop Closes (2612.11854)** - single-turn RLVR rewards are blind to the trajectory
  pathologies that dominate evaluation; the reward never observes a no-tool decision in context.
- **SkipStop (2612.25461)** - the model can supervise *itself* on whether more thinking helps: "thinking
  that leaves its answer distribution unchanged cannot change its expected accuracy". A frozen copy of
  the model acts as a teacher without reference answers, saving 40% of tokens at nearly the same
  accuracy and >20% on multi-turn code/tool use.

## Synthesis

The tool-calling head and the abstention head optimize different losses on overlapping features.
Continued training on tool positives moves the shared representation toward "always call", and any
downstream head reading that representation inherits the bias. The fix that the evidence supports is
architectural separation plus a calibrated decision rule (fixed threshold on a probabilistic verifier),
not more data balancing - replay helped only partially in the paper and in my toy.

## Applicability to Rebar

- Implement abstention as a deterministic Rust organ with its own inputs (plan validity, tool
  existence, argument type-check, source availability) and a fixed threshold, not as a few extra logits
  on the shared head. It can veto a tool call and force a natural-language answer.
- The verifier's inputs should be *typed* (tool name, arg types, return type, safe/danger tag), which a
  Rust organ can check exactly - this is cheaper and more reliable than a learned judge at 3.08M.
- Train the tool head on positives while keeping the abstention organ frozen or trained on a balanced
  stream; my toy shows this fully preserves abstention at the cost of no tool-head improvement unless
  the gate is combined with a calibrated threshold.
- Use self-supervised "does more thinking change the answer?" as a cheap stopping signal (SkipStop):
  a deterministic comparison of answer distributions before/after a think step is computable in Rust.

## Expected gain / risk

- Gain: preserving BFCL irrelevance (a category weight) while gaining multi-turn points; lower harm
  rate on tool calls; possibly a few points overall.
- Risk: a frozen gate caps tool recall (toy: 0.778 vs 1.000); a threshold restores abstention but costs
  tool recall (0.625). The right design is a gate with its own features, not a copy of the tool head.
- Risk: at 3.08M the two heads may not have enough capacity to be independent; then a single head with
  an explicit "no-source" token may be better.

## Open questions
- Is the abstention erosion a representation-level effect (shared trunk) or a head-level effect? Test by
  freezing the trunk during tool adaptation.
- Can a deterministic rule-based abstention organ reach the JEV help:harm ratio without any learned head?
