# Web-search systems: synthesis for Rebar

Source set: 12 full papers fetched from arXiv on 2026-12-25; PDFs and extracted
text are in this directory. See `README.md` for the per-paper links.

## What the literature converges on

Every strong web-search agent uses the same basic loop: **plan/reason -> search
or visit -> read observation -> update state -> repeat -> answer**. ReAct
(2210.03629) established the thought/action/observation loop. Self-Ask
(2210.03350) makes the decomposition explicit as follow-up subquestions. IRCoT
(2212.10509) interleaves retrieval with chain-of-thought reasoning instead of
retrieving once up front; it reports gains on four multi-hop QA datasets and
works with a much smaller Flan-T5-large backbone. This is the direct antidote
to Rebar's current failure: it plans hops but does not actually ask and
resolve the next subquestion from the evidence it just read.

## The current training recipe

The 2025/2026 agent papers add scale and training:

- **Search-R1** (2503.09516): extends RL to multi-turn search, masks loss on
  retrieved tokens, and uses an outcome/EM reward with PPO or GRPO. Trains
  Qwen2.5-3B and 7B.
- **WebDancer** (2505.22648): four stages - browsing data construction,
  trajectory sampling, SFT cold start, then on-policy RL. Uses ReAct actions
  and a reward of `0.1 * format + 0.9 * answer`.
- **WebSailor** (2507.02592): synthesises high-uncertainty tasks by subgraph
  sampling and information obfuscation, uses rejection-sampling fine-tuning
  (RFT) as a cold start, then DUPO agentic RL. Trains 3B through 72B models.
- **DeepResearcher** (2504.03160): trains a 7B agent against live web search
  with outcome rewards, a specialised multi-agent browsing architecture, and
  reports gains over prompt-engineering and RAG-only RL baselines.
- **MiroThinker** (2511.11793): SFT + DPO + GRPO; 8B/30B/72B variants. Trained
  for interaction scaling (256K context, up to 600 tool calls); the 72B model
  reports 81.9% GAIA and 47.1% BrowseComp.
- **WebThinker** (2504.21776): a Deep Web Explorer plus an
  autonomous think-search-and-draft loop for long reports, trained with
  iterative online DPO. This is the most relevant paper for readable,
  LLM-like long answers.
- **Tongyi DeepResearch** (2510.24701) and the two surveys
  (2501.09136, 2506.18096) confirm the shift from static RAG workflows to
  dynamic, tool-using agents, and the need for trajectory data and RL.

The repeated order is: **synthetic/real multi-hop data -> accepted search
trajectories -> SFT cold start -> outcome-reward RL**. None of the systems
start by RL-training a classifier; they train the search-and-answer policy.
Search agents are large (3B-72B) and are not drop-in replacements for a 150M
stack.

## What Rebar should do

### Fix the web path: small-embodied ReAct + reader

The minimal local fix is not another classifier and not RL-first:

1. Replace the brittle `plan_question`/`hop_query` chain with a **dynamic loop**:
   generate one focused subquestion, search it, fetch/read, extract the answer
   to that subquestion, then generate the next subquestion from the resolved
   entity and the original question.
2. Resolve **one entity per hop**. Do not append `pool[:3]` to the next query.
   Keep alternatives aside.
3. Use an **extractive QA reader** on the fetched passages per hop (a small
   SQuAD-style MiniLM), or a small instruct model as the reader if allowed.
   This replaces the capitalized-span/number heuristic that picks `58` from
   "Super Bowl 58" and misses `7` already present in a page.
4. Track primary selected-answer accuracy, not just the official BFCL
   whole-response checker. The official checker passes when the gold appears
   in evidence or alternatives.

This follows IRCoT/Self-Ask directly and needs no new large model.

### If a larger model is allowed: use it as teacher first

Use an open-source search agent (WebSailor-7B, DeepResearcher-7B,
MiroThinker-8B, or Qwen2.5-7B with a ReAct scaffold) to generate **search
trajectories on open/synthetic questions**, filter them by verified answer and
tool validity, then distill the planner/reader into the local stack. Do not
train on BFCL rows. This is the practical way to borrow the 7B systems without
putting a 7B model on the serving path.

### RL only after the policy exists

RL is the last stage in every paper above: SFT trajectory policy first, then
outcome-reward RL (GRPO/PPO/DAPO/DUPO). For Rebar, start with expert iteration
or rejection sampling on synthetic search trajectories; only add RL when the
loop and reward are reliable. Training individual 0.5M heads with episode
reward remains the wrong target.

## Making answers feel more LLM-like

The current pointer-copy head is a 13.9M grounded rewriter, not a chat LM:

- 3-layer, 384-d decoder on a frozen ModernBERT encoder;
- factorised tied LM head (vocab 50,368, embedding 128);
- training truncates targets to 48 tokens and uses 16k pairs with four
  short fixed templates (`ANSWER`, `VERIFY`, `ELI5`, `NOTE`);
- runtime `realize()` defaults to 48 new tokens.

Training it longer on the same data will not produce LLM-like prose. It is
already fitted to the templates; the target length and target distribution are
the limit.

The cheapest readable upgrade is the existing deterministic answer-card layer:
lead sentence, `**Details**` bullets, `**Sources**` links, optional `**Next**`
chips. That adds structure and readability without hallucination risk. Use the
pointer-copy head for the lead sentence when it helps.

If the generated prose itself must be richer, extend the pointer-copy training
data first:

1. target 2-4 grounded sentences, an optional short bullet list and a source
   line, but keep the verified value first;
2. raise `max_tgt_len` from 48 to 128-256, increase `max_new_tokens`, and
   retrain/export the CQ checkpoint;
3. add a style control token such as `[STYLE: BRIEF|EXPLAIN|BULLETS]`;
4. vary wording/templates across many forms so it learns realization, not one
   sentence pattern.

If that still reads poorly, a small instruction-tuned 0.5B-1.5B model for
realization only is the practical replacement for the 13.9M head. Keep the
facts copy-grounded and verify the answer before generation. Do not trade
primary-answer accuracy for verbosity; the official BFCL checker already
rewards extra evidence text more than a human reader does.

## Suggested first experiment

Run the current system on the five known failing questions with the
`bench/web_failure_diag.py` instrumentation. Replace only the hop loop with
IRCoT-style single-subquestion search + MiniLM SQuAD reader, keeping the
existing search and answer checker. Compare primary and official accuracy.
That isolates the reader/loop effect before any LM-head or RL work.

## Implemented in Rebar

The first experiment is now implemented:

* `organ/web_ircot.py` is the dynamic one-subquestion-per-hop reader.  It
  resolves an embedded subject before the clause that mentions it, rewrites
  the final ask with the resolved entity, and reads each hop with
  `deepset/minilm-uncased-squad2` (`ExtractiveQAReader`).  Snippet mode uses
  the result title as evidence; fetch mode reads page bodies only.
* `tool_system/bfcl_v4_official.py` defaults `REBAR_BFCL_WEB_READER=ircot`;
  `web_reasoning` and `legacy` remain selectable.
* `training/train_pointer_copy_longform.py` builds 2-4 sentence grounded
  targets with a source line from the open SQuAD-style rows only.  It adds
  `[STYLE: BRIEF|EXPLAIN|BULLETS]`, raises `max_tgt_len` to 192 and
  `max_new_tokens` to 160, and enlarges the decoder to ~24.8M parameters.
* `organ/pointer_copy_runtime.py` selects the style prompt from the
  checkpoint's `prompt_style` config/header and accepts an optional `style`
  argument.  Old v2 checkpoints keep the `[TASK: ...]` prompt.
* The deterministic answer card remains the default presentation layer; the
  long-form head is for the prose lead, not for unverified factual text.

Measured caveat: the 13.9M long-form checkpoint trained on 900 open spans
improves validation loss to ~1.19, but greedy output still has token-mixing
noise even with repetition control.  It is opt-in via
`REBAR_GEN_HEAD_CKPT`/`REBAR_GEN_HEAD_RBCQ`, not the default; the deterministic
answer card remains the reliable readable response.
