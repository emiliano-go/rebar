# Sources

## 2607.02577 - Benchmarking the Benchmarks: A Validity Audit of Tool-Calling Evaluation
- Authors: Jay Vaghasiya, Vishvesh Bhat, Muhammad Ahmed Mohsin, Asad Aali (CoreThink AI / Stanford).
- Date: arXiv:2607.02577, submitted 2026-07.
- URL: https://arxiv.org/abs/2607.02577
- Exact numbers:
  - Abstract: "Across 496 expert-reviewed benchmark tasks, we find 92 evaluator-human
    disagreements, corresponding to an 18.5% misalignment rate."
  - Abstract: "In LiveMCPBench, 23 repeated evaluations of the same setup produce
    scores ranging from 57.9% to 76.8%, a spread of 18.9 percentage points".
  - Audited families: "BFCL v4, tau^2-Bench, LiveMCPBench, and MCP-Atlas".
  - Proposed: decomposed metrics for "tool invocation, task completion, and outcome
    verification"; Tool-Veritas and Harness Lab.

## 2610.40444 - Prefix Executability
- Authors: Amir H. Rezaeian, Weiyi Sun, Yassine Benajiba, Dan Roth (Oracle AI).
- Date: arXiv:2610.40444, submitted 2026-10. URL: https://arxiv.org/abs/2610.40444
- Quoted: "agents whose execution is conditioned on an unverified plan often achieve
  higher point-estimate final success than non-plan-conditioned baselines while
  substantially lowering TER and AUC-PEC"; evaluated on "BFCL-v3 multi-turn and
  ToolSandbox".

## 2610.05830 - Measurement-First Auditing of Agentic Leaderboards
- Authors: Dishu Yang, Qi Su, Hongbo Qin, Hansong Zhang (Northeastern / GWU / Berkeley).
- Date: arXiv:2610.05830, submitted 2026-10. URL: https://arxiv.org/abs/2610.05830
- Exact numbers: "Across nine Holistic Agent Leaderboard (HAL) configurations, none
  of the 27 channel assessments was coded closed, but incidents were confirmed in
  four configurations"; "GPT-4.1 showed a +10.0-point pair-weighted Top-3
  benchmark-associated gap, but the 95% intervals ... included zero, leaving the
  benchmark-associated gap inconclusive"; "The reproduction scorer did not pass its
  validation gate".
- Three channels: "training-time exposure, evaluation-time retrieval, and
  pipeline/scaffold leakage", coded "open, partial, closed, or unknown under a
  fail-closed rule".
