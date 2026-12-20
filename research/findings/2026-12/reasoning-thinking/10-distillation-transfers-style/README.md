# 10 - Distillation transfers format before capability; on-policy and byte-clock targets are the honest levers

**Confidence:** medium-high (a provenance-controlled ablation + on-policy studies + one byte-level distillation study)
**Promise for Rebar:** high - Rebar is a byte-level student and this is its most realistic training path

## Claim

A small student distilled from a stronger teacher learns the teacher's *style* before, and more reliably than, its
capability. Reported gains can be formatting gains that survive question-type invariance tests; teacher top-1
tokens are not always the right target for a weaker student; and self-distilling on the model's own rollouts can
shorten reasoning into collapse. The levers that hold up are dense on-policy supervision at the right granularity,
contrasting a teacher against a deliberately worse version of itself, and - for a byte-level student - hidden-state
targets aligned on the UTF-8 byte clock rather than logits.

## Cross-paper evidence

- **Style, Not Capability (2612.10488)** - a full-data 2x2x2 provenance ablation on Qwen3.5-9B (SFT background x CoT
  source x final-answer source; 8 cells of 7,999 rows), 64,000 generations and four LLM judges. Regenerated
  answers contain markdown in 97.0% of training rows versus 0.0% for originals, and students inherit it almost
  exactly (95.9-98.1% vs 0.0% in thinking mode). A style classifier recovers the answer source with AUC 1.000
  after length removal (length alone: 0.772). The effect is as large on factoid questions as on reasoning
  questions and vanishes in non-thinking mode. Stripping markdown while keeping every character of prose collapses
  one judge's measured effect from +0.192 to +0.005, while two other judges barely move; across judges the effect
  spans +0.131 to +0.292.
- **SCOUT-OPD (2612.21617)** - teacher top-1 tokens sometimes lead the student to wrong final answers: replacing top-1 with a top-2..4 candidate rescues up to 23.6% of failed branches, concentrated at high student-entropy / low student-teacher-KL prefixes where top-1 and top-2 success nearly tie (16.8% vs 16.6%). Correcting only ~0.004% of tokens gives Pass@8 gains of +2.95, +4.20 and +4.66 for Qwen3-0.6B/1.7B/4B, 2.0-7.6x cheaper than three outcome-corrected OPD baselines.
- **OPSD as Automatisation (2612.17319)** - on-policy self-distillation with privileged context shortens reasoning most when the context is long and answer-relevant, and collapses it when the context is a model-generated rollout, most strongly the model's own. The shortening is largest where the model reasoned longest, so accuracy degrades with difficulty and outside the training domain. It also transfers the teacher's trust in context, which is a robustness and safety failure.
- **DIGE (2612.20878)** - decouples the privileged distillation signal into a token-level imitation term and a step-level information term (how much each token changes the teacher's belief in the answer), with discounted future-information returns for credit. Stage II then removes the teacher and continues with RLVR. Across nine benchmarks it improves Qwen3-4B/8B by 24.33/21.77 points, and the resulting non-thinking models match thinking-mode counterparts.
- **CRISP (2612.15491)** - contrasts a strong teacher with a negatively steered copy of itself (a natural-language description of undesirable behavior) instead of an RL-trained teacher against its base. Negative steering substantially improves the contrastive reward, positive steering gives only marginal gains, and the Steering-Success Rate predicts final student win rate. Gains scale from a 14B to a 32B teacher for negative steering but not for positive.
- **Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock (2611.39489)** - 98 controlled runs distilling three quantized subword teachers into a 54.7M byte-level (260-vocab) student and an 86.7M GPT-2 student, on hidden-state targets aligned at shared UTF-8 byte boundaries. Centered top-64 PCA modes in group-32 INT4 (110 bytes/token) lower 3-seed GPT-2 perplexity from 150.06+/-1.08 (CE-only) to 134.76+/-0.40 (Welch p=5.05e-4), beating offline ULD, tuned BLD, regularized CE-only and five non-pretrained controls. A same-tokenizer 124M teacher recovers 84.6% of the gain; a cross-tokenizer Llama-3.2-3B teacher still adds -2.35 PPL (p=0.010). PCA truncation (256->64) is the accuracy driver while INT4 is lossless (p=0.52), and discrete StepAlign matches or beats continuous wave smoothing.
- **Nanbeige4.3-3B (2612.22025)** - a 3B non-embedding Looped Transformer using a 33B teacher for OPD between SFT and RL, with reward-weighted token-level reverse-KL and data curation that upsamples critical/error turns and filters unreliable teacher or already-mastered student turns. Over 41 benchmarks it beats every <=4B baseline and leads 9B/15B models overall, and is robust across nine benchmark-harness combinations.

## Synthesis

The distillation papers split cleanly into a measurement problem and a method problem. The measurement problem:
judge-scored gains are contaminated by format, and question-type invariance plus a markdown-stripping intervention
is the cheapest way to detect it. The method problem: what should the student imitate? The evidence favors
student-visited states (on-policy), a granularity matched to the signal (tokens for style, steps for information),
a contrast that cancels the teacher's shared quirks, and a target representation the student can actually consume
(byte-aligned hidden states for a byte model). Self-distillation on unverified own rollouts is the one method that
reliably backfires.

## Applicability to Rebar

- Byte-clock distillation is the most directly applicable training lever in this scan: Rebar is byte-level, its
  student vocabulary is exactly the 260-byte case in 2611.39489, and the method needs no teacher VRAM at training
  time. The recipe: align teacher hidden states at UTF-8 byte boundaries, project to top-64 PCA, quantize INT4,
  train the student to match, and evaluate BPB on a fresh split against a CE-only control.
- Do not judge distillation by a single LLM judge from the teacher's family. Use question-type stratification,
  report answer length and format rate, and strip formatting as an intervention (2612.10488). This applies to Rebar's LME judge too.
- If Rebar self-trains on its own traces, verify them first (the doorman); unverified self-distillation is the
  thinking-collapse recipe (2612.17319).
- Teacher targets should be filtered by whether the *student* can succeed from that prefix, not by teacher
  likelihood alone (2612.21617) - at 3M this mismatch is maximal.
- Prefer a contrastive teacher pair (strong vs deliberately degraded) over a plain imitation objective when the
  teacher's style is a confound (2612.15491).

## Expected gain / risk

- Gain: potentially large on BPB and downstream LME-style reading; distillation is the only training path that has repeatedly moved sub-billion students.
- Risk: the teacher's tokenizer and the byte alignment can lose information; the 2611.39489 result is at 54.7M-86.7M students, not 3M.
- Risk: format gains masquerade as capability; run the invariance checks.
- Risk: cross-tokenizer teacher gains are smaller than same-tokenizer ones; a 3M student may not have the capacity to consume the target at all.

## Open questions

- Does byte-clock hidden-state distillation improve Rebar at 3.08M, or is the student below the capacity floor?
- Which teacher layer and PCA rank are optimal for a 3M byte student?
- Does the format-invariance check show that Rebar's existing distillation gains are real?
