# Papers scanned - novel reasoning systems

Scan date: 2026-12-20. Window: 2025-12..2026-12 (all IDs below are 25xx/26xx, i.e. inside the
12-month window; month is derived from the arXiv ID prefix, not from a fetched publication date).

Method: 22 web-search batches (44 queries) over arXiv, OpenAlex-indexed mirrors, ACL Anthology,
ICML/NeurIPS pages, Zenodo and publisher PDFs. Discovery only: a search snippet is not evidence.
Depth marks are updated as reading proceeds:

- `[A]` abstract-level (title/snippet only, from search results)
- `[D]` deep read (abstract + intro/results/limitations via `research_collect` excerpting or `web_fetch`)
- `[F]` full text fetched (arXiv HTML or PDF text)

Every entry below was actually returned by a tool in this session. Where a snippet showed no
arXiv ID, the entry keeps its publisher URL and no ID is invented. Where an ID was decoded from an
ADS/scixplorer identifier (`2026arXiv260219509K` -> 2602.19509), it is marked `(decoded)`.
Entries with no captured title are kept as `untitled` rather than guessed.

## Cluster 1 - reasoning, RLVR, latent reasoning, process rewards

- 2604.22074 Outcome Rewards Do Not Guarantee Verifiable or Causally Important Reasoning [A]
- 2606.06447 Latent Reasoning with Normalizing Flows [A]
- 2604.10739 When More Thinking Hurts: Overthinking in LLM Test-Time Compute Scaling [A]
- 2601.17223 Beyond Outcome Verification: Verifiable Process Reward Models for Structured Reasoning [A]
- 2609.03342 Gradients Know What Outcomes Don't: Unlocking RL for LLM Reasoning with Gradient-Aligned Rewards [D]
- 2602.07075 LatentChem: From Textual CoT to Latent Thinking in Chemical Reasoning [A]
- 2608.07424 CoBa: Cost-Effective Test-Time Scaling via Compute-Balanced Routing [A]
- 2606.11209 ProcessThinker: Enhancing Multi-modal LLMs via Rollout-based Process Reward [A]
- 2602.11549 Native Reasoning Models: Training Language Models to Reason on Unverifiable Data [D]
- 2603.18756 Are complicated loss functions necessary for teaching LLMs to reason? [A]
- 2609.32622 Does CoT-Pass@k Really Check the CoT? A Multilingual Mathematical Audit [A]
- 2612.28138 Finite-Sample Inference for Pass@k Differences on Fixed Language Model Benchmarks [A]

## Cluster 2 - verifier errors, cascades, judges, selection

- 2609.35677 Verifier Errors in RLVR: Reward Hacking, Limits of Feedback, and Selective Control [D]
- 2612.06384 From Confidence to Reliability: Error-Controlled Online LLM Judging with Adaptive JEV Cascades [D]
- 2609.38850 Beyond Outcome Rewards: Post-Rationale Distribution Optimization for Selective Prediction in Reasoning Models [A]
- 2605.12474 Reward Hacking in Rubric-Based Reinforcement Learning [A]
- 2604.26940 Select to Think: Unlocking SLM Potential with Local Sufficiency [D]
- 2602.08586 untitled (PDF passage with a best-of-N bound formula) [A]
- 2606.07856 untitled (from a self-improvement paper index) [A]
- Selected-Tail Reliability in Verifier-Guided Best-of-N Inference - NeurIPS 2026 poster, no arXiv ID captured [A]
- 2610.34375 Whether or Where? Tail Calibration Signals Finite-Budget Reward Hacking in Best-of-N Selection [D]
- 2605.29800 Nine Judges, Two Effective Votes: Correlated Errors Undermine LLM Evaluation Panels [D]
- 2611.00491 VoirDire: Counterfactual Calibration for Reliable LLM-as-a-Judge Aggregation [D]
- 2609.34967 Semantic Uncertainty Quantification Needs Factual Equivalence [D]
- 2602.10380 The Alignment Bottleneck in Decomposition-Based Claim Verification [D]
- 2603.10494 Coverage-Controlled Preference Mining from Noisy Claim Verification for Evidence-Grounded Generation [A]
- V1: Unifying Generation and Self-Verification for Parallel Reasoners - ICML 2026 slides, no arXiv ID captured [A]
- Modern Architecture On Advanced LLM: Best-of-N Sampling, Learned Verification and Tree Search - Zenodo record 21936833 [A]

## Cluster 3 - planning, search, budget allocation, test-time compute

- 2601.07577 Beyond Entangled Planning: Task-Decoupled Planning for Long-Horizon Agents [D]
- 2603.21162 Revisiting Tree Search for LLMs: Gumbel and Sequential Halving for Budget-Scalable Reasoning [A]
- 2605.08083 LLMs Improving LLMs: Agentic Discovery for Test-Time Scaling [A]
- 2606.20529 LedgerAgent: Structured State for Policy-Adherent Tool-Calling Agents [D]
- 2602.09574 Aligning Tree-Search Policies with Fixed Token Budgets in Test-Time Scaling of LLMs [A]
- 2605.26849 Uncertainty-Aware Budget Allocation for Adaptive Test-Time Reasoning [D]
- 2608.03961 Interpretable Adaptive Sampling for LLM Test-Time Scaling [D]
- 2505.13438 Optimizing Anytime Reasoning via Budget Relative Policy Optimization [A]
- 2602.18447 ConfSpec: Efficient Step-Level Speculative Reasoning via Confidence-Gated Verification [A]
- 2611.05394 A Feasibility Condition for Confidence-Gated Tiered LLM Inference [D]
- 2603.27403 Conditional Factuality Controlled LLMs with Generalization Certificates via Conformal Sampling [D]
- 2606.08831 Inference-Time Conformal Reasoning with Valid Factuality Control for LLMs [A]
- 2602.19509 Pyramid MoA: A Probabilistic Framework for Cost-Optimized Anytime Inference (decoded) [A]
- 2605.11625 Nice Fold or Hero Call: Learning Budget-Efficient Thinking under Policy-Dependent Solvability (decoded) [A]
- Label Adaptivity in Best-of-n Budget Selection - Zenodo record 23086434 [A]
- 2610.39073 Certified Access: Test-Time Compute on Conservative Physics-Structured AI Memory [A]

## Cluster 4 - stopping, reflection, retry, recovery

- 2608.18884 Training-Free Inference-Time Self-Reflection and Cost-Bounded Early Stopping for LLMs [D]
- 2603.12529 TERMINATOR: Learning Optimal Exit Points for Early Stopping in Chain-of-Thought Reasoning [D]
- 2601.22352 Recoverability Has a Law: The ERR Measure for Tool-Augmented Agents [D]
- 2610.10062 Loud Failures, Quiet Failures: Fault Detection and Recovery in Tool-Using Language Model Agents [D]
- 2612.04034 Sequential Stopping Rules for LLM Reasoning [D]
- 2609.09678 Safe to Stop? Risk-Constrained Stopping for Sequential Clinical Diagnosis Agents [A]
- 2604.01029 Revision or Re-Solving? Decomposing Second-Pass Gains in Multi-LLM Pipelines [A]
- 2610.20175 TreeSpark: Learning to Draft the Trees You Verify for Speculative Decoding [A]
- 2603.01639 Learning to Draft: Adaptive Speculative Decoding with Reinforcement Learning [A]

## Cluster 5 - decomposition, retrieval sufficiency, scaffolds, tool contracts

- 2606.08577 When Should Queries Be Decomposed? A Stage-Aware Study of Query Decomposition for Multi-Condition Retrieval [D]
- 2610.41905 Completeness and Cost of Retrieval Structures for Multi-Tool Requests in LLM Agents [D]
- 2606.07904 Contract2Tool: Learning Preconditions and Effects for Reliable Tool-Augmented LLM Agents [D]
- 2610.23782 Enforcing Code Reasoning in Agentic Scaffold for More Effective Issue Resolution [A]
- 2610.40444 Prefix Executability: Evaluating Tool-Using Agents Beyond Final Success [D]
- 2612.08326 Programmatic Inference: Compiling Language-Model Requests into Self-Verifying Programs [A]
- 2605.18747 Code as Agent Harness: Toward Executable, Verifiable, and Stateful Agent Systems [A]
- 2607.25364 Explanation-Bound Tool Execution for AI Agents: Server-Verified Action Claims Without Trusting Model Rationales [A]
- 2610.18497 Judges Follow the Reference: The Derivation Gap in Verifying Tool-Call Arguments [A]
- StateRAG: Typed State Contracts for Complex Retrieval-Augmented Generation - no arXiv ID captured [A]
- 2607.17108 Evidence Interfaces Shape How Retrieval-Augmented Readers Use Support [D]
- 2607.00725 Recall Is Not Enough: A Reader-Context Diagnostic for Budget-Constrained Retrieval-Augmented Generation [D]
- 2601.08670 Parallel Context-of-Experts Decoding for Retrieval Augmented Generation [A]
- 2603.08329 SPD-RAG: Sub-Agent Per Document Retrieval-Augmented Generation [A]
- 2608.15877 Dear Algo: A Precision-First Agentic Intent Layer for Unified Search and Recommendation [A]
- 2608.00030 SLMs as Multi-Agent Routers: Progressive SFT and RL [A]
- 2608.06701 Online Monitoring and Corrective Steering of Programming Agents [A]
- 2610.12375 OnTrack: Real-Time Monitoring and Intervention in LLM Agent Trajectories [A]

## Cluster 6 - memory, long context, multi-session

- 2605.18421 EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective [A]
- 2609.38021 Auditable Long-Term Memory: A Deterministic Retrieval Chain Measured at 479/475 of 500 on LongMemEval-S [A]
- 2604.21229 EngramaBench: Evaluating Long-Term Conversational Memory with Structured Graph Retrieval (decoded) [A]
- LongMemEval-V2: Benchmarking Agent Memory for Experienced Colleagues - ICML 2026, no arXiv ID captured [A]
- 2608.07429 TEPA: Revoking Stale Memories for Conflict-Robust Language Agents [D]
- 2611.22113 RegimeCouncil: Paired-Evidence Routing for Memory Conflict Governance in LLM Agents [A]
- 2610.38573 CALM: Conflict-Aware Lifecycle Memory Governance for Long-Horizon Language Agents [A]
- 2611.29155 ContextFact: Remembering Facts in Context for Long-Term Conversational Agents [A]
- 2609.25054 MoM: Memory of Memory [A]
- 2611.05255 Going Deeper With Memories [A]
- 2601.02023 Not All Needles Are Found: Fact Distribution and "Don't Make It Up" Prompts in Long-Context LLMs (decoded) [A]
- Beyond the Needle's Illusion: Decoupled Evaluation of Evidence Access and Use at 326M-Token Scale - no arXiv ID captured [A]

## Cluster 7 - small models, byte models, distillation, architecture

- 2609.37326 Solving Without Stopping: On-Policy Distillation at Small Scale [A]
- 2605.07725 SOD: Step-wise On-policy Distillation for Small Language Model Agents [D]
- 2602.01222 FutureMind: Equipping Small Language Models with Strategic Thinking-Pattern Priors via Adaptive Knowledge Distillation [A]
- 2606.16140 VibeThinker-3B: Exploring the Frontier of Verifiable Reasoning in Small Language Models [D]
- 2611.11201 When Self-Consistency Hurts: The Hidden Cost of Majority Voting in Small Language Models [D]
- 2611.13607 One Byte, One Token: Byteifying a 27B Hybrid-Attention LLM with Self-Generated Data [A]
- 2602.13367 Nanbeige4.1-3B: A Small General Model that Reasons, Aligns, and Acts [D]
- 2601.03700 ADEPT: Adaptive Dynamic Early-Exit Process for Transformers [A]
- 2604.07030 MoE Routing Testbed: Expert Specialization and Routing Behavior at Small Scale [A]
- 2603.21376 A transformer architecture alteration to incentivise externalised reasoning [A]
- 2604.13395 Quantifying and Understanding Uncertainty in Large Reasoning Models [A]
- 2601.13368 Recurrent Confidence Chain: Temporal-Aware Uncertainty Quantification in LLMs [A]
- 2511.14275 Let the Model Distribute Its Doubt: Confidence Estimation through Verbalized Probability Distribution [A]
- Scaf-GRPO: Scaffolded Group Relative Policy Optimization - no arXiv ID captured [A]

## Cluster 8 - reward models, preference, rubrics, judges (training side)

- 2610.19832 Rent-Seeking Language Models: Reward Models Set the Prices, Frequent Audits Curb the Rent [A]
- 2602.00846 Omni-RRM: Advancing Omni Reward Modeling via Automatic Rubric-Grounded Preference Synthesis [A]
- 2604.13029 Visual Preference Optimization with Rubric Rewards [A]
- 2602.13576 Rubrics as an Attack Surface: Stealthy Preference Drift in LLM Judges [A]
- 2609.38526 Revisiting scaling laws for reward optimization [A]
- 2603.01221 Epistemic Gain, Aleatoric Cost: Uncertainty Decomposition in Multi-Agent Debate for Math Reasoning [A]
- 2610.04686 When Debate Helps: Proposal Supply and Verification-Aware Readout in Multi-Agent Reasoning [A]
- 2610.13821 Can Language Models Learn When to Abstain? Policy Learning and Calibrated Answer Selection [A]
- 2607.04430 Uncertainty-Aware Abstention in LLMs with Provable Alignment Guarantees (decoded) [A]
- 2508.18760 Answering the Unanswerable Is to Err Knowingly: Analyzing and Mitigating Abstention Failures in Large Reasoning Models [A]
- 2610.28340 DeclineCraft: A RAG Abstention Benchmark [D]
- 2609.00184 Parallel Universes for Temporal Evaluation and Knowledge Updating in LLMs [A]
- 2510.19457 MINED: Probing and Updating with Multimodal Time-Sensitive Knowledge [A]
- 2609.38972 Making LLMs Say What They Think: Measuring and Improving CoT-Interpretability Alignment [A]
- 2605.26893 GeoFaith: A Spatio-Temporal Dual View of Faithful Chain-of-Thought [A]
- 2605.14392 Learning to Build the Environment: Self-Evolving Reasoning RL via Verifiable Environment Synthesis [A]

## Cluster 9 - formal methods, proofs, verification, guarantees

- 2612.24169 PL-Bench: Can LLM Agents Construct Mechanized Proofs of Type System Metatheory? [D]
- 2602.08384 Towards Real-World Industrial-Scale Verification: LLM-Driven Theorem Proving on seL4 [D]
- 2610.42043 Proof-Carrying Evolution: Black-Box Search, White-Box Flight [A]
- 2607.09217 OpenProver: Agentic and Interactive Theorem Proving with Lean 4 [D]
- 2601.03768 Agentic Proof Automation: A Case Study [A]
- 2608.26329 Neuro-symbolic PRM: Enhancing Scientific Reasoning via Structured Traces and Symbolic Verification [A]
- 2606.06681 Online Span Minimization for Flexible Uniform Jobs [A]
- 2608.08372 On Randomized Online Span Minimization [A]
- 2603.01309 PAC Guarantees for Reinforcement Learning: Sample Complexity, Coverage, and Structure [D]
- On learning verifiers and implications to chain-of-thought reasoning - NeurIPS 2025 proceedings, no arXiv ID captured [A]
- Proof carrying agent actions enable verifiable licensing of language model tool use - Nature Scientific Reports, no arXiv ID captured [A]
- 2607.05397 Proof of Execution: Runtime Verification for Governed AI Agent Actions [A]
- 2610.17481 Designing Independent Variation: Guided Iteration Methodology for Price Experiments (submodular concavity remark) [A]
- 2612.12148 Certifiably Optimal D-Optimal Design via Submodular Branch-and-Bound [D]
- 2612.25443 Auditing Recall of Named Entity Recognition Systems via Representative Sentence Sampling [D]

## Cluster 10 - retrieval/answer aggregation, misc. reasoning-side

- 2609.13845 LePlanner: An Iterative Amortized Controller for World Models [A]
- 2511.02424 ReAcTree: Hierarchical LLM Agent Trees with Control Flow for Long-Horizon Task Planning [A]
- 2607.27599 World Action Planner: Generalizable Robot Decision-Making with Action-Conditioned World Models [A]
- 2606.03741 When to Re-Plan: Subgoal Persistence in Hierarchical Latent Reasoning [A]
- 2606.00739 Score x Decoder: A Unified View of Unsupervised Inference-Time Scaling for Hallucination Mitigation (decoded) [A]
- 2512.01556 LEC: Linear Expectation Constraints for Selection-Conditioned Risk Control in Selective Prediction and Routing Systems [A]
- 2612.01797 SAVE-CoT: Stepwise Actionable Verification for Evidence-Grounded Chain-of-Thought [A]
- 2510.11184 Reinforcement Learning for Tool-Integrated Interleaved Thinking towards Cross-Domain Generalization [A]
- 2605.29568 DeepTool: Scaling Interleaved Deliberation in Tool-Integrated Reasoning via Process-Supervised RL [A]
- 2609.35381 MCP Error Messages Written for Developers Hurt the Most Capable Agents Most [A]
- 2610.09788 untitled (experimental setup section, PDF) [A]
- 2611.39968 untitled (PDF) [A]
- 2608.06370 untitled (arXiv API id_list query) [A]
- 2605.29341 untitled (PDF snippet) [A]
- REALM 2026 - EARS overview (ACL Anthology 2026.realm-1) [A]
- Sampling or Coordination? Cost-Accuracy Frontiers for Homogeneous... - Zenodo 24847714 [A]
- Towards Reliable Reasoning in Large Language Models: A Systematic... - Zenodo 19338176 [A]
- SemEval-2026 system paper (ACL Anthology 2026.semeval-1.30) [A]
- LPF pipeline figure paper - Zenodo 19202524 [A]
- MLOps North slides: family metrics band boundaries - Zenodo 24061245 [A]
- Submodular optimization lecture notes (Edinburgh STN) - course slides, not a research paper [A]

## Counts

- Distinct entries recorded here after dedup: 155, of which 132 carry an arXiv ID
  (counted with `grep -c '^- '` and `grep -E '^- 2[0-9]{3}\\.[0-9]{4,5}'`).
- Non-paper / non-arXiv items are kept for honesty and are excluded from any claim.
