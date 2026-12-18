# Reasoning methods for Rebar: literature, applicability, and measured A/B

Date: 17/12/2026. Branch `feat/reason-methods`, worktree
`/var/tmp/wt-reason-methods` (engine) and `/var/tmp/wt-reason-methods-mcp`
(tools).

Question: which reasoning techniques from the 2024-2026 literature actually
improve Rebar's answers, given that Rebar is a 3.08M-parameter byte network
plus a deterministic organ and a rules layer - not a frontier chat model?

Short answer, measured: the methods that help are the ones with a **symbolic
verifier** behind them (exact arithmetic, the facts graph, the calculator as
the intermediate-result checker). Methods that need a distribution to sample
from, or more per-byte depth, do not help this arm - and that is consistent
with both the literature below and the earlier depth measurements in
`research/THINK.md`.

Bench: `tool_system/reason_bench_test.py`. One command, five arms, 25 cases:

```bash
PYTHONPATH=$PWD:$PWD/tool_system REBAR_TOTEM=0 \
  .venv/bin/python tool_system/reason_bench_test.py \
  --mcp-home /path/to/rebar-mcp --organ-bin /path/to/rebar-organ
```

## 1. What the literature says (primary sources)

### Test-time compute scaling

- Snell, Lee, Xu, Kumar. "Scaling LLM Test-Time Compute Optimally can be More
  Effective than Scaling Model Parameters." arXiv:2408.03314, 6 Aug 2024.
  Compute-optimal allocation beats best-of-N by >4x in efficiency; on problems
  a smaller model can partly solve, test-time compute can beat a 14x larger
  model.
- Wu, Sun, Li, Welleck, Yang. "Inference Scaling Laws: An Empirical Analysis of
  Compute-Optimal Inference for Problem-Solving with Language Models."
  arXiv:2408.00724, 1 Aug 2024. Smaller models plus better inference
  algorithms are Pareto-optimal in cost and accuracy.
- Brown, Juravsky, Ehrlich, Clark, Le, Ré, Mirhoseini. "Large Language Monkeys:
  Scaling Inference Compute with Repeated Sampling." arXiv:2407.21787,
  31 Jul 2024. Coverage scales log-linearly with samples; majority voting and
  reward models plateau where an automatic verifier does not.
- Agarwal, Sengupta, Chakraborty. "The Art of Scaling Test-Time Compute for
  Large Language Models." arXiv:2512.02008, 1 Dec 2025. No single strategy
  dominates; the best one depends on difficulty, model type and budget.
- Yang, Guo, Zhang, Xu, Li. "Test-time Scaling of LLMs: A Survey from A
  Subproblem Structure Perspective." arXiv:2511.14772, 1 Nov 2025. Unifies
  CoT, Branch-Solve-Merge and Tree-of-Thought by how a problem is decomposed
  into subproblems and how those are organised (sequential, parallel, tree).

### Chain-of-thought, self-consistency, majority voting

- Wei et al. "Chain-of-Thought Prompting Elicits Reasoning in Large Language
  Models." arXiv:2201.11903, 28 Jan 2022 (NeurIPS 2022).
- Wang et al. "Self-Consistency Improves Chain of Thought Reasoning in Language
  Models." arXiv:2203.11171, 21 Mar 2022 (ICLR 2023). Sample several traces and
  take the plurality answer.
- Yang, Li, Zhang, Wojtczak. "When Self-Consistency Hurts: The Hidden Cost of
  Majority Voting in Small Language Models." arXiv:2611.11201, 8 Nov 2026
  (ICONIP 2026). At N=5 on <=1B models, always-SC is dominated: an oracle gate
  reaches 109-174% of its accuracy at 23-30% of its compute, and SC flips
  3-10.5% of correct greedy answers to wrong.
- Althoubi. "Reasoning Concentrates Errors, and Self-Consistency Never
  Notices." arXiv:2609.32035, 25 Sep 2026. Reasoning concentrates errors, so
  agreement is weaker evidence than SC assumes; across 280 method-dataset-model
  combinations no confidence-weighting variant beat plain majority voting after
  correction.

### Verifier-guided and process-supervised search

- Lightman et al. "Let's Verify Step by Step." arXiv:2305.20050 (ICLR 2024).
  Process supervision beats outcome supervision for search over solutions.
- Setlur, Nagpal, Fisch, Geng, Eisenstein, Agarwal, Agarwal, Berant, Kumar.
  "Rewarding Progress: Scaling Automated Process Verifiers for LLM Reasoning."
  arXiv:2410.08146, 10 Oct 2024. A process reward should measure progress under
  a prover distinct from the policy; test-time search against process advantage
  verifiers is >8% more accurate and 1.5-5x more compute-efficient than ORMs.
- Khalifa, Agarwal, Logeswaran, Kim, Peng, Lee, Lee, Wang. "Process Reward
  Models That Think." arXiv:2504.16828, 23 Apr 2025. A generative verifier with
  a verification chain-of-thought scales verification compute with 1% of the
  process labels of PRM800K.

### Reflection and self-correction

- Huang, Chen, Mishra, Zheng, Yu, Song, Zhou. "Large Language Models Cannot
  Self-Correct Reasoning Yet." arXiv:2310.01798, 3 Oct 2023 (ICLR 2024).
  Intrinsic self-correction without external feedback does not work and can
  make reasoning worse.
- Kamoi, Zhang, Zhang, Han, Zhang. "When Can LLMs Actually Correct Their Own
  Mistakes? A Critical Survey of Self-Correction of LLMs." arXiv:2406.01297,
  3 Jun 2024 (TACL 2024). Self-correction works with reliable external feedback
  or large-scale fine-tuning, not from prompted self-critique alone.
- Madaan et al. "Self-Refine: Iterative Refinement with Self-Feedback."
  arXiv:2303.17651 (NeurIPS 2023).
- Shinn, Cassano, Gopinath, Narasimhan, Yao. "Reflexion: Language Agents with
  Verbal Reinforcement Learning." arXiv:2303.11366 (NeurIPS 2023).

### ReAct and tool-augmented reasoning

- Yao, Zhao, Yu, Du, Shafran, Narasimhan, Cao. "ReAct: Synergizing Reasoning
  and Acting in Language Models." arXiv:2210.03629 (ICLR 2023). Interleave
  thought, action and observation; the environment's observation grounds the
  next thought.

### Tree, graph and latent reasoning

- Yao et al. "Tree of Thoughts: Deliberate Problem Solving with Large Language
  Models." arXiv:2305.10601 (NeurIPS 2023).
- Besta et al. "Graph of Thoughts: Solving Elaborate Problems with Large
  Language Models." arXiv:2308.09687 (AAAI 2024).
- Hao, Sukhbaatar, Su, Li, Hu, Weston, Tian. "Training Large Language Models to
  Reason in a Continuous Latent Space." arXiv:2412.06769, 9 Dec 2024.
- Geiping, McLeish, Jain, Kirchenbauer, Singh, Bartoldson, Kailkhura, Bhatele,
  Goldstein. "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent
  Depth Approach." arXiv:2502.05171, 7 Feb 2025.

### Reasoning-effort budgets

- Muennighoff, Yang, Shi, Li, Fei-Fei, Hajishirzi, Zettlemoyer, Liang, Candès,
  Hashimoto. "s1: Simple test-time scaling." arXiv:2501.19393, 31 Jan 2025.
  Budget forcing: stop or extend thinking with "Wait", extrapolating past the
  trained budget.
- Goyal, Xu, Madaan, Wang, Neubig, Yang, Zhou. "Think before you speak:
  Training Language Models With Pause Tokens." arXiv:2310.02226 (ICLR 2024).
  Pause tokens only help when trained in.
- Jaech et al. "OpenAI o1 System Card." arXiv:2412.16720, Dec 2024. Effort
  budgets traded against accuracy in an o-series model.

### Small-model reasoning

- Yang et al. 2026 and Althoubi 2026 above: at small scale, selection and
  gating matter more than more samples, and agreement is not a reliable
  correctness signal.
- Geiping et al. 2025 above: latent recurrence needs training; it is not a
  frozen-checkpoint trick.
- Guo et al. (DeepSeek-AI). "DeepSeek-R1: Incentivizing Reasoning Capability in
  LLMs via Reinforcement Learning." arXiv:2501.12948, 22 Jan 2025; Nature 645,
  633-638 (2025). Verifiable rewards produce emergent self-verification; the
  same paper notes small models can be distilled from the traces.

## 2. What applies to a 3M byte model + deterministic organ

| method family | applies? | why / evidence |
|---|---|---|
| More samples + majority vote | No measurable gain | Already implemented behind `REBAR_REASON_SAMPLES` (`sample_decode`/`_reason_vote`); measured +0-2 on the trace arm and kept opt-in (`research/THINK.md`). The 2026 small-model papers above say N=5 voting can be net negative. |
| Longer CoT, pause tokens, latent thoughts | No | Requires training the arm to use them. Frozen-arm measurements: every think mode lost 8-58 of 120 exact matches; a trained recurrence retrofit only recovered its own deficit (64 -> 65/120 at best) (`research/THINK.md`, citing Goyal 2024, Geiping 2025, Chen arXiv:2605.23872, Shapiro arXiv:2608.11233). |
| Process reward model / PRM search | Not as a learned model | No PRM exists for this tool grammar, and a 3M byte model has no step-level distribution to score. The equivalent that does exist is a **symbolic verifier**: the calculator checks arithmetic, the facts graph checks links, the plan compiler scores resolved steps. |
| Reflection / self-correction without feedback | No | Huang 2024 and Kamoi 2024: it does not work and can degrade. With external feedback (the symbolic verifier) it becomes the bounded self-check implemented here. |
| ReAct / tool-augmented reasoning | Yes, already the architecture | Every answer is a tool call with an observation; the plan layer chains steps (`tool_system/rebar_plan.py`). |
| Tree/graph search over thoughts | No | Needs a policy that can propose multiple thoughts; the arm proposes one byte string. The plan compiler's resolved-fraction score is the only searchable reward and the plan layer already owns it. |
| Reasoning-effort budgets | Yes, as hard step caps | Implemented as `MAX_CHAIN_STEPS = 3` and `MAX_FACT_HOPS = 4`: bounded loops that refuse at the cap instead of running away. |

## 3. The benchmark

`tool_system/reason_bench_test.py` runs a fixed case set through the real MCP
tool server with a fresh data root per arm. It measures:

- **accuracy** - a case passes only when its independently stated expectation
  holds (expected values are literals, e.g. `(5*10 + 3*20)/8 = 13.75`);
- **latency** - median wall ms per category over repeated read-only cases;
- **work** - tool turns + split parts + record rows read (there are no model
  tokens on the deterministic path; when the decoder is enabled its tokens
  would be the extra term);
- **honest refusals** - turns that abstain instead of inventing;
- **failure modes** - each miss is printed with its detail.

Categories: arithmetic (8), logic over taught facts (5), business ledger
arithmetic (5), tool-gated floor (4), code over a small repository (2) and
planning (1) - the last two run only when an organ binary is available and are
reported as skipped otherwise.

Arms are the same cases under different `REBAR_*` flags:
`baseline` (all off), `exact`, `chain`, `multihop`, `improved` (all on). Exit 0
iff `improved` regresses no category and improves at least one.

## 4. Implemented methods

1. **Exact-rational verifier for arithmetic** - `tools/calculator_cmd.py:324`
   (`exact_value`), `:336` (`format_exact`), `:382` (`verified_number`).
   Every arithmetic answer is now computed twice: with 50-digit `Decimal`
   (the existing evaluator) and with exact `Fraction`s. A terminating exact
   result is printed exactly (`1/3 + 1/6` is `0.5`, not `0.500000000000`;
   `100/3*3` is `100`, not `100.000000000`), and if the two evaluations
   disagree beyond 1e-9 relative the turn refuses rather than picking one.
   Gate: `REBAR_EXACT_ARITH` (default on).
2. **Dependent-step chain with tool-verified intermediates** -
   `tools/calculator_cmd.py:426` (`_step_expression`), `:449`
   (`chained_calculation`). "what is 17 plus 26, then multiply that by 3" was
   refused before: the second clause needs the first one's value. The chain
   evaluates each step with the calculator, substitutes the exact intermediate
   (a fraction stays `10/3`, never `3.33333333333`) into the next step, caps at
   `MAX_CHAIN_STEPS = 3` (`:41`), and refuses naming the step that failed.
   Gate: `REBAR_REASON_CHAIN` (default on).
3. **Bounded relation-chain walk over the facts graph** -
   `core_py/reason_chain.py:52` (`facts_chain`), caps at
   `MAX_FACT_HOPS = 4` (`:34`), called from the facts-first path at
   `tools/routines.py:364`. "Solar's provider's provider" was answered with the
   first hop (Solaris LTD) because the flat matcher only sees the record that
   shares words with the question. The walk follows each possessive hop,
   records every hop it read, and abstains with the hops it did read when a hop
   is missing - an earlier hop is never returned as if it were the end. It is a
   new module rather than a method on `ExtractionMixin` because
   `core_py/extraction.py` sits exactly at the repository's 1000-line cap
   (`tests/test_suites_registered.py`), and the walk is one cohesive unit that
   both the engine and the tool server read. Gate: `REBAR_FACTS_CHAIN`
   (default on).

## 5. Before/after (measured)

`reason_bench_test.py`, 25 cases, organ binary from the main checkout,
5 arms. Pass/total:

| arm | arithmetic | logic | business | tool | code | planning | total |
|---|---|---|---|---|---|---|---|
| baseline (all off) | 4/8 | 2/5 | 5/5 | 4/4 | 2/2 | 1/1 | **18/25** |
| exact verifier | 6/8 | 2/5 | 5/5 | 4/4 | 2/2 | 1/1 | 20/25 |
| dependent chain | 6/8 | 2/5 | 5/5 | 4/4 | 2/2 | 1/1 | 20/25 |
| facts chain | 4/8 | 5/5 | 5/5 | 4/4 | 2/2 | 1/1 | 21/25 |
| improved (all on) | 8/8 | 5/5 | 5/5 | 4/4 | 2/2 | 1/1 | **25/25** |

Attribution: exactness fixes `1/3 + 1/6` and `100/3*3`; the chain fixes the two
dependent-step cases; the facts walk fixes the two true multi-hop questions
and turns the unanswerable third hop into an honest refusal. No category
regresses.

Cost (same run): work 60 -> 61 tool turns/rows for baseline -> improved (the
facts walk reads one extra row, the chain one extra step); refusals 3 -> 2.
Latency is dominated by MCP IPC and machine load (per-category medians moved
by more than 2x between arms with identical work), so no arm is claimed
faster or slower; the stable cost is the work count.

## 6. Existing suites (run in the worktree)

| suite | exit | result | note |
|---|---|---|---|
| `tool_system/plan_test.py` | 0 | 33 pass | |
| `tool_system/plan_hard_test.py` | 0 | 27/27 | |
| `tool_system/plan_and_test.py` | 0 | 0 fails | |
| `tool_system/multiturn_test.py` | 0 | 0 fails | |
| `tool_system/renderer_test.py` | 0 | 93/93 | |
| `tool_system/render_test.py` | 0 | OK | |
| `tool_system/average_test.py` | 1 | 1 fail | web gate: no network in this sandbox |
| `tool_system/code_route_test.py` | 1 | 2 gates | same two fail with all methods off: pre-existing |
| `tool_system/code_docs_test.py` | 1 | 1 failure | same with methods off: pre-existing |
| `tool_system/mcp_plan_test.py` | 1 | 4 failures | same with methods off: pre-existing |
| `tool_system/docs_test.py` | 1 | 86/88 | same two gates fail before these changes |
| `tool_system/multihop_test.py` | 1 | AttributeError `databases.connect` | same with methods off: environment |
| `tool_system/semantic_fallback_test.py` | 1 | 13 | model artifact missing in this worktree |
| `tool_system/render_specs_test.py` | 1 | FileNotFoundError registry | worktree lacks the sibling registry file |
| `research/scripts/reason_eval.py rules` | 0 | ran | deterministic rules config |
| `rebar-mcp/tests/test_calculator.py` | 0 | 0 failed | calculator contract after the change |

No suite fails because of these changes: every failing one either fails
identically with `REBAR_EXACT_ARITH=0 REBAR_REASON_CHAIN=0 REBAR_FACTS_CHAIN=0`
or is missing an artifact/network this sandbox does not have.

## 7. Limitations

- The 3M byte decoder is **off** in this benchmark (the reasoning arm is not
  shipped and no decoder checkpoint is in the worktree). The measured methods
  are at the orchestration layer, where the shipped product reasons. The
  depth-based methods were measured earlier on the arm itself
  (`research/THINK.md`) and are cited here rather than re-run.
- No model tokens are spent on the deterministic path, so "token cost" is
  reported as work (tool turns + rows). With `REBAR_DECODER=1` the decoder's
  tokens would be the extra term.
- Latency in this shared sandbox is noise-dominated; only work counts are
  stable.
- The code and planning cases need the Rust organ binary; they are skipped,
  and said to be skipped, without it.
- A loaded document archive changes routing for later turns (measured: the
  facts store answered "who is Solar's provider" until a repo was ingested,
  then the archive took the question). The bench runs record cases before
  ingesting so it measures the reasoning methods, not that interaction; the
  interaction itself is a separate finding, not fixed here.
