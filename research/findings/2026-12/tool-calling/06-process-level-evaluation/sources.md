# Sources - 06 process-level evaluation

## arXiv:2610.40444 - Prefix Executability: Evaluating Tool-Using Agents Beyond Final Success (2026-10-29)
https://arxiv.org/abs/2610.40444
- "We observe that outcome-only and prefix-level rankings diverge: agents whose execution is conditioned on an unverified plan often achieve higher point success while reducing executability, whereas pre-execution validation consistently improves TER, AUC-PEC, and early PEC across three LLM conditions on BFCL v3 and ToolSandbox." (Abstract)
- "The tau3-bench audit further demonstrates that prefix reliability and terminal success can rank methods differently." (Abstract)
- Metrics: PEC(k) = Pr[FED > k], First-Error Depth, Trajectory Executability Rate (TER = endpoint event FED = T+1), horizon-normalized AUC-PEC, Recovery Rate. (Section 2)

## arXiv:2611.02978 - CAREFUL-Bench (2026-11-02)
https://arxiv.org/abs/2611.02978
- "322 of the 734 reference turns in the base category act destructively without confirmation." (Abstract)
- "A judge-free replay scorer re-scores any logged BFCL run, reproduces BFCL's results on all 800 reference trajectories, and reports, alongside the official score, unrequested destructive calls, duplicate writes, redundant reads, surplus steps and their token cost." (Abstract)
- "On 11 open models the effect-aware score preserves the official ranking (rho = 0.98) but changes the gaps: the leader loses 14.5 points to unrequested destructive calls, and surplus steps account for 2-28% of all input tokens." (Abstract)
- "Effect declarations for all 128 functions are inferred by executing each function in BFCL's own simulators and diffing the state ... four annotators, two humans and two language models (Fleiss' kappa = 0.75)." (Abstract)

## arXiv:2611.18622 - RGFC: Registry Grounded Function Calling with stage-decomposed evaluation (2026-09-17)
https://arxiv.org/abs/2611.18622
- "We introduce RFCD, a registry-scaled function-calling benchmark built from BFCL, Glaive Function Calling v2, and Tool-Call-Data, with standardized JSON-schema registries ranging from 5 to 3,000 functions." (Abstract)
- "SP TAAG pass rate drops from 0.626 +/- 0.184 to 0.091 +/- 0.080 on BFCL, from 0.654 +/- 0.110 to 0.244 +/- 0.231 on Glaive, and from 0.649 +/- 0.069 to 0.133 +/- 0.122 on Tool-Call-Data when moving from small to large registries." (Results)
- "Repeated feedback improves some intrinsic grounding metrics, but it increases token cost substantially and produces smaller, less consistent gains in end-to-end F1." (Abstract)

## arXiv:2509.18420 - Instruction-Following Evaluation in Function Calling for Large Language Models (2025-09-22)
https://arxiv.org/abs/2509.18420
- "We introduce IFEval-FC ... It includes 750 test cases, each consisting of a function with an embedded format for one of its input parameters and a corresponding user query. Evaluation is fully algorithmic." (Abstract)
- "However, no evaluated model surpassed 80% accuracy, suggesting that precise instruction-following in function calling remains an open problem for LLMs, despite being a trivial task for humans." (Section 2.3)

## Local artefact - Rebar BFCL harness
`tool_system/bfcl_official.py` lines 13-22: categories and the official v3 formula ("non-live unweighted, live count-weighted, multi-turn unweighted, overall = mean of the three sections"). Local run `bfcl-official-w04-base.json`: route 97.0%, action 69.0%, args 23.0%, irrelevance 95.4%.
