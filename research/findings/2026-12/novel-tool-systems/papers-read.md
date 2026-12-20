# Papers read - novel tool systems scan (2026-12-20)

Method. Discovery used the arXiv API: 22 query formulations over function/tool
calling, multi-turn stateful tool use, parallel calls, BFCL, argument binding,
tool retrieval, schemas, tool graphs, harnesses, data synthesis, RLVR, MCP,
planners/verifiers, API orchestration, error recovery and constrained decoding,
sorted by submission date. Nine queries completed before the API began returning
HTTP 429; they produced **368 unique candidates** (2025-10-24..2026-12-17, mostly
the last 12 months). All 368 were screened by title/abstract. The 48 most
relevant were downloaded, converted with pdftotext and digested (abstract,
introduction/method head, and lines carrying results, BFCL, limitation or proof
claims). 34 were read at that level and 8 of those were read further into their
mechanism sections. Prior scans under `../tool-calling`, `../breakthrough-bfcl`,
`../agents-planning` and `../cross-domain` were read first as context, not
re-counted here.

Access notes. The arXiv API rate-limited 13 of 22 queries (HTTP 429); no retry
after the scan point, so themes carried only by the missing queries (MCP,
stateful, planner/verifier, API orchestration, error, benchmark, call graph,
constrained decoding) are covered unevenly by discovery and were supplemented
from prior findings and targeted reading. No GPU, local model server or product
code was used. All prototypes and proofs in this folder are CPU-only and
standalone.


## Read in this scan

| ID | Date | Title | What it contributes | Depth |
|---|---|---|---|---|
| 2611.38108 | 2026-11-27 | StateForge: Synthesizing Verifiable Long-Horizon Data for Tool-Using Agents via State-Change Supervision | **StateForge**: state-change targets unify synthesis, SFT filtering and RL reward; 544 environments, 1,697 tasks; BFCL-v3 MT 27.25 at 4B | deep |
| 2611.16304 | 2026-11-12 | StateAlign: Internalizing State-Aware Decision-Making for Reliable Multi-Turn Tool Agents via Reinforcement Learning | **StateAlign**: task-state construction plus state-contrastive RL; Qwen3-8B BFCL v4 MT 45.5 -> 55.2, lower tool hallucination | deep |
| 2611.02978 | 2026-11-02 | CAREFUL-Bench: Effect-Aware, Judge-Free Evaluation of Multi-Turn LLM Function Calling | **CAREFUL-Bench**: effect-aware, judge-free BFCL rescoring; 322/734 base reference turns destructive without confirmation; confirmation-aware protocol | deep |
| 2610.40444 | 2026-10-29 | Prefix Executability: Evaluating Tool-Using Agents Beyond Final Success | **Prefix Executability**: PEC/FED/TER/AUC-PEC/RR metrics; plan-conditioned agents can raise final success while lowering prefix reliability | deep |
| 2610.23342 | 2026-10-16 | Robust Function Calling for LLM Agents Under Interface Drift | **SchemaShield-Lite**: schema validation + candidate-set retry + one-shot constrained repair; BFCL-200 0.580 -> 0.805 under interface drift | deep |
| 2610.07086 | 2026-10-05 | SchemaFill: Efficient LLM Tool Calling via Slot-Parallel Speculative Decoding | **SchemaFill**: slot-parallel speculative decoding; candidates verified under the real output prefix; BFCL diagnostic | read |
| 2611.01446 | 2026-11-01 | I-PTC: Interactive Programmatic Tool Calling for Stateful Tool-Augmented Agents | **I-PTC**: stateful programmatic tool calling with notebook-cell semantics; PTC-Bench for long-tail dependent API chains | read |
| 2611.36974 | 2026-11-27 | Lightweight Tool Probing: Showing LLM Agents What Their Tools Return | **Lightweight Tool Probing**: probe a toolset once in a sandbox, keep raw responses, retrieve <=3 excerpts per step; BFCL 41.75 -> 49.75 | read |
| 2612.20687 | 2026-12-13 | MSFC: Learning Utility-Aware Context Selection for Tool Calling in Large Language Models | **MSFC**: utility-aware memory selection of demonstrations, reranked for function-name and argument grounding | read |
| 2611.41747 | 2026-11-30 | T-Lens: Explainable Tool-Call Withholding Beyond Uncertainty | **T-Lens**: training-free withholding from uncertainty plus applicability signals in hidden states | read |
| 2610.33568 | 2026-10-24 | Trajectory2Gym: Decision-Grounded Compositional Interaction Synthesis for Tool-Use Agents | **Trajectory2Gym**: compositional coverage + decision grounding for trajectory supervision; BFCL gains concentrate in multi-turn | read |
| 2610.16867 | 2026-10-12 | Davinci-Tool: Scaling Agentic Tool-Use Supervision with Verifiable Executable Environments | **Davinci-Tool**: executable environments with restorable states, traces, outcomes and verifiers; EGTS + EES pipelines | read |
| 2611.39666 | 2026-11-29 | BehaviorPilot: Behavior-Guided Data Synthesis for Tool-Using Agents | **BehaviorPilot**: behaviour-conditioned synthesis and refinement; BFCL V4 MT and tau2 gains | read |
| 2612.05225 | 2026-12-03 | SHARK: A Sequential Head for Agentic Roadmaps over Evolving ToolKits | **SHARK**: executor-grounded sequential planner head over a frozen backbone; non-binding roadmap, evolving toolkits | read |
| 2610.41040 | 2026-10-29 | Capability-Grounded Agentic Planning | **CGAP**: PDDL compilation of the tool catalogue, abstract plan, cited argument sources, deterministic rejection, delivery verifier | deep |
| 2605.29676 | 2026-05-28 | Notation Matters: A Benchmark Study of Token-Optimized Formats in Agentic AI Systems | **Notation Matters**: TOON/TRON token formats across BFCL, MCPToolBenchPP, MCP-Universe, StableToolBench; <=27% tokens, accuracy within 14pp | read |
| 2605.10787 | 2026-05-11 | ComplexMCP: Evaluation of LLM Agents in Dynamic, Interdependent, and Large-Scale Tool Sandbox | **ComplexMCP**: 300+ tools over 7 stateful sandboxes with seeded dynamics and injected failures; best models <60% vs 90% human | read |
| 2612.25069 | 2026-12-15 | AnchorOpt: Structured Runtime Optimization in Agent Harnesses | **AnchorOpt**: structured runtime optimisation of harness decisions (tool invocation, state modification, recovery) | read |
| 2611.37957 | 2026-11-27 | MultiVerse: A Trustworthy Tool-Use Benchmark for Real-World Task Delegation under Harnesses | **MultiVerse**: 35 services, 809 tools, harness-aware multi-turn delegation benchmark with hidden items | read |
| 2610.35981 | 2026-10-26 | Small agents should know what their tools do | **EffectWorld**: effect-typed tools (effect, idempotence, read/write resources), replay verifier and multi-call program executor; LoRA 53 -> 99 | deep |
| 2608.22339 | 2026-08-23 | When Not to Imitate: Boundary-Aware Skill Memory for Reliable Tool-Use LLM Agents | **BASM**: boundary-aware skill memory; unconditional skill retrieval raises wrong-tool margin by 47% | read |
| 2612.15536 | 2026-08-30 | Scaling Enterprise Cloud Agents to Thousands of APIs: An Empirical Study of Agent Architecture and MCP Tool Boundaries | **Operation-Visible Agent**: 280+ SDK clients, ~8K operations; deterministic Operation-Resolver MCP beats planner-hidden and broad-catalogue designs | read |
| 2610.28785 | 2026-10-20 | Measure First, Then Allocate: Calibrated Rollout Budgets for MCP Agents in Reinforcement Learning | **Discord / BRACE**: paired exact inference with decision-preserving early stopping; calibrated rollout allocation | read |
| 2612.07560 | 2026-12-04 | Learning an Independent Repair Agent from Counterfactual Rollouts | **CORA**: independent repair agent from counterfactual rollouts; BFCL MT ~68.6 -> 70.6 | read |
| 2612.28037 | 2026-12-17 | How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use | **Small-model learning potential**: six 0.8-1.7B models, notes vs retrieval vs LoRA on 1,200 BFCL-tool multi-turn tasks; MT competence is a prerequisite | read |
| 2612.12533 | 2026-12-08 | AnyTool-Agent: API-Guided Tool Use for Data-Scarce Ecosystems via Execution-Grounded Policy Optimization | **AnyTool-Agent**: API-guided bottom-up task synthesis plus execution-grounded policy optimisation for data-scarce ecosystems | read |
| 2612.09018 | 2026-12-05 | SpaDAG: Planning and Learning with Checkable Task Graphs for Spatial Reasoning | **SpaDAG**: checkable task graph: nodes declare input/output contracts, edges are data flow, node-boundary checks trigger revision | deep |
| 2612.11826 | 2026-12-04 | Orthogonal Scaling in Agentic AI: Why a 0.8B Small Language Model in the YPipe Full-Stack Neuro-Symbolic AI Platform Outperforms 70B-671B LLMs on Safety Guardrails | **Orthogonal Scaling**: 0.8B YPipe CPU harness vs published BFCL V4 scores; parameter scaling and precondition safety are orthogonal | read |
| 2612.03557 | 2026-12-02 | Living-off-the-Agent: Enforcing MCP-to-Kernel Capability Boundaries | **LotAGuard**: MCP-to-kernel capability boundaries; cross-layer eBPF/Sysmon attribution for agent actions | read |
| 2611.16661 | 2026-11-12 | Reducing Batch Makespan for LLM Agent Workloads through Inference-Environment Coordination | **Batch makespan**: inference-environment coordination and chain-advancing action scheduling for agent batches | read |
| 2610.27234 | 2026-10-19 | EGI-BENCH: An Enterprise General Intelligence Benchmark Suite | **EGI-BENCH**: eight enterprise agent benchmarks behind one runner and an aggregate score | read |
| 2609.40027 | 2026-09-30 | Who Verifies the Graph? Misspecification Attacks on Causal Action Verification for Language Agents | **Misspecified verifiers**: red-teaming a causal action verifier: one bad edge yields 15.3% false executions while certificates stay internally valid | read |
| 2511.01527 | 2025-11-03 | TPS-Bench: Evaluating AI Agents' Tool Planning \& Scheduling Abilities in Compounding Tasks | **TPS-Bench**: tool planning and scheduling in compounding tasks | read |

## Harvested but read only at abstract level

2604.01532, 2612.04598, 2612.07105, 2609.30717, 2611.38796, 2606.11702, 2610.03894, 2510.21618, 2612.16953, 2612.25601, 2511.00074, 2610.22301, 2612.19621, 2602.01550, 2609.21967


## Metadata-only (screened by title and abstract, not harvested)

All remaining candidates from the 368. Off-theme items (voice, medical, vision, security-adjacent domain benchmarks) were dropped after abstract screening; some are listed because their title matched a query.

| ID | Date | Title |
|---|---|---|
| 2612.29384 | 2026-12-17 | Self-Induced Livelock in LLM Agent Harnesses |
| 2612.29305 | 2026-12-17 | ReelBranch: Reinforcement Learning for Long-Horizon Agentic Video Generation |
| 2612.29155 | 2026-12-17 | Building Agentic Inference Platforms: The Case for Storage |
| 2612.29081 | 2026-12-17 | From Relevance to Decision Value: Low-Overhead Trajectory-Grounded Memory Valuation and Selection for LLM Agents |
| 2612.28768 | 2026-12-17 | Pine Voice 1.0: Real-Time Reasoning for Complex Tasks |
| 2612.28644 | 2026-12-17 | MetaGrail: An Agent Guardrail via Meta-Reasoning over Meta-Knowledge |
| 2612.28403 | 2026-12-17 | ContextForge: On-Demand Context Acquisition via Iterative Tool Generation for Multi-Agent Vulnerability Detectio |
| 2612.28359 | 2026-12-17 | Old-Unit Tool Histories and First-Call Encoding Errors After a Contract Upgrade |
| 2612.28153 | 2026-12-17 | LLM-Based Automated Penetration Testing |
| 2612.28085 | 2026-12-17 | Closed-Book Thinking: Cutting the Decoding Cost of Long-Context Reasoning with Notes |
| 2612.28004 | 2026-12-17 | Harvest Early, Cool Late: Thermal-Aware LLM Co-Serving for Tool-Calling Agents on Fanless Devices |
| 2612.27994 | 2026-12-17 | ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents |
| 2612.27983 | 2026-12-17 | Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression |
| 2612.27947 | 2026-12-17 | Decision-Process Cards: Rethinking How RL Claims Are Reported |
| 2612.27713 | 2026-12-17 | REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling |
| 2612.27611 | 2026-12-16 | Uncovering the Agentic Cost of Low-Rank Compression |
| 2612.28507 | 2026-12-16 | One Intent, Many Machines: Context-Grounded, Closed-Loop LLM Orchestration of Heterogeneous Endpoint Fleets Through AI-Free Agents |
| 2612.26617 | 2026-12-16 | BlueprintAgent v2: Relation-Level Agent Control for Constructing Structural Digital Assets from Technical Drawings |
| 2612.26529 | 2026-12-16 | Long-Horizon Security, Short-Horizon Benchmarks: A Critical Review of AI Agent Guardrail Evaluation |
| 2612.26198 | 2026-12-16 | Refining ARUQULA vs. Rebuilding It from Scratch at Text2SPARQL 2026: When Less Is Not (Yet) More |
| 2612.25996 | 2026-12-16 | Software Engineering 3.0: A Specification-Driven Agentic Engineering Paradigm |
| 2612.25827 | 2026-12-16 | Recovering Tool Caches from Mutable Contexts via Projection Steering |
| 2612.25781 | 2026-12-16 | Sensitive Data Retrieval and Transfer in Agents: The Role of Additional Tool Parameters |
| 2612.25663 | 2026-12-16 | NavRSI: Navigating Multi-Objective Recursive Self-Improvement of Agent Harnesses |
| 2612.25607 | 2026-12-15 | A cloud-based scientific agentic system for geophysics analysis |
| 2612.25579 | 2026-12-15 | SafeServe: Securing LLM Agents via Introspective Serving |
| 2612.25461 | 2026-12-15 | SkipStop: Self-Distilling Whether and How Long to Think without a Verifier |
| 2612.25451 | 2026-12-15 | ATTRACK: Attribution-based Taint Tracking with Provable Bounds for Agent Security |
| 2612.25435 | 2026-12-15 | Agent Identity Fabric (AIF): A Distributed Trust Architecture for Agentic AI |
| 2612.25364 | 2026-12-15 | Testing Agent Updates Against Saved Checkpoints: Detecting and Repairing Misassigned Results |
| 2612.27492 | 2026-12-15 | Algorithmic Stability of LTL Safety Specification Mining for LLM Agent Runtime Monitors |
| 2612.24511 | 2026-12-15 | Less Is More: Modern General Agent Paradigm |
| 2612.24434 | 2026-12-15 | MobiWeaver: A Multi-Agent Framework for Human Mobility Generation with Action-Level Credit Assignment |
| 2612.24279 | 2026-12-15 | Agent-Guided Ensemble Planning: nuReasoning Challenge 2026 1st Place Solution |
| 2612.24256 | 2026-12-15 | Object-Grounded Evidence Access for LLM-Based Microservice Diagnosis |
| 2612.24182 | 2026-12-15 | Harness Matters: Code Execution versus Analytical Tools for Agentic Root Cause Analysis |
| 2612.24136 | 2026-12-15 | Reasoning Geometry Guides Agentic Reinforcement Learning |
| 2612.23943 | 2026-12-15 | An AI scientist for verifiable wireless communications research |
| 2612.23866 | 2026-12-15 | jina-decision-v1: Efficient Decisions from a Token the Language Model Never Generates |
| 2612.23555 | 2026-12-15 | DELVE: Learning Model-Tool Arbitration for Medical Reasoning Localization |
| 2612.23541 | 2026-12-15 | Automated Auditing: Expanding Independent Oversight of Frontier AI Companies |
| 2612.23508 | 2026-12-15 | Training LLM Agents to Recover from Tool-Response Interruptions |
| 2612.23339 | 2026-12-14 | Scalable Runtime Safety Enforcement for Tool-Using LLM Agents via Learned Safety Games |
| 2612.23265 | 2026-12-14 | When the Agent's Model Is the Attacker: Prompt-Injection Defenses as Control Protocols |
| 2612.22802 | 2026-12-14 | KV-Cheese: Proactive Learned KV Eviction for Long-Horizon Agents |
| 2612.22614 | 2026-12-14 | AgentTax: Understanding AI Coding Agents as an Emerged Systems Workload |
| 2612.22039 | 2026-12-14 | When to Remember: Working-Set Scheduling for Agentic RL Rollouts |
| 2612.21840 | 2026-12-14 | Think Faster, Act Better: Scaling Down Tool-Free Robot-Use Agents |
| 2612.21809 | 2026-12-14 | Policy-Conditioned Agentic Teaching: LLMs as Teachers that Improve VLA Performance at the Competence Frontier |
| 2612.21664 | 2026-12-14 | Fish Audio Realtime1-Mini Technical Report |
| 2612.21585 | 2026-12-14 | How Many Human Approvals Can an LLM Guardrail Save? A Case Study on Production Agent Logs |
| 2612.21446 | 2026-12-14 | Agentic-DocVQA: From Tool Use to Reliable and Evidence-Grounded DocVQA |
| 2612.21445 | 2026-12-14 | Beyond Coding Agents: Deploying LLM Agents for Production Operations at WhatsApp |
| 2612.21412 | 2026-12-14 | ST-DAG: Verified State-Transition DAG for Efficient Agentic Reinforcement Learning Rollouts |
| 2612.20623 | 2026-12-13 | Clocked HRM: A Two-Timescale Hierarchical Reasoning Model |
| 2612.20556 | 2026-12-13 | vHarness: Formally Verifying AI Agent Harnesses via a Microkernel Architecture |
| 2612.20542 | 2026-12-13 | BioScout: Agentic Evidence Navigation for Biomedical Knowledge Graph Link Prediction |
| 2612.20381 | 2026-12-13 | Interlace: Reclaiming Host KV Cache for LLM Agent Workflows |
| 2612.19988 | 2026-12-12 | Which User Preferences Survive an Agent Migration? A Small Calibration Controller Between the Harness and a Frozen Foundation Model |
| 2612.19882 | 2026-12-12 | AI Agent Governance with Formal Verification |
| 2612.19785 | 2026-12-12 | BlenderArena: A Professional-Pipeline Benchmark for 3D Agents |
| 2612.19734 | 2026-12-12 | The Safety Tax Squeeze: Autonomous Post-Training Agents Pass Safety Gates but Forgo Robustness to Unseen Attacks |
| 2612.19731 | 2026-12-12 | A Calibrated Canary: Per-Input Verification for Sub-8-Bit KV Compression in On-Device Agents |
| 2612.19660 | 2026-12-12 | Decision Models as Safety Judges for LLM Agents: An Empirical Study |
| 2612.19570 | 2026-12-12 | Evidence-Gated Lifecycle Decision Framework for LoRA Adapter Ecosystems |
| 2612.19419 | 2026-12-11 | ToolHammer: Hijacking Agentic AI Tool-Calls via Rowhammer |
| 2612.18312 | 2026-12-11 | Adaptive-TIR: Mitigating Tool Overuse in Tool-Integrated Reasoning through Latent Knowledge Probing |
| 2612.18054 | 2026-12-11 | RefCompiler: Compiling Declarative Specifications over Opaque Data References for Tool-Augmented LLM Agents |
| 2612.17699 | 2026-12-10 | Video-GRASP: Learning to Compose Evidence for Detailed Human Activity Understanding |
| 2612.17347 | 2026-12-10 | MI-MMSearch: Multi-Image Vision Centric Benchmark for Multimodal Agentic Search |
| 2612.17231 | 2026-12-10 | Typed Plans, Lightweight Judges: Rethinking Representation and Verification in Tool-Calling Agents |
| 2612.17172 | 2026-12-10 | PyRUA-Coder 1.0: Towards a Real-Time Open-World Robot-Use Agent |
| 2612.16954 | 2026-12-10 | WindSage: An Agentic Sequential Expert Fusion Framework for Wind Power Forecasting under Extreme Weather |
| 2612.16751 | 2026-12-10 | The Knowledge-Context Protocol for Chemistry |
| 2612.16587 | 2026-12-10 | CF-MoE: Decision-Aligned Credit Factorization for Mixture-of-Experts Agents |
| 2612.16579 | 2026-12-10 | REUSE: REgrasping for USE in Task-Conditioned In-Hand Manipulation |
| 2612.16356 | 2026-12-10 | Unified-RUA: Unifying Multimodal Reasoning and Continuous Trajectory Generation in a Robot-Use Agent |
| 2612.16134 | 2026-12-10 | SnapClaw: Enforcing Stepwise Least Privilege via Permission-Flow Control for Tool-Using LLM Agents |
| 2612.17495 | 2026-12-09 | MetaEnv: Scaling World Complexity in Tool Environment Synthesis |
| 2612.15189 | 2026-12-09 | CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants |
| 2612.15167 | 2026-12-09 | Static Benchmarks Are Not Enough: The Need for Dynamic, Adversarial Evaluation of PHI-Handling Medical Agents |
| 2612.14970 | 2026-12-09 | Mid-Layer Speech Alignment: From 2.4-Second Closed-Form Ridge to Local Full-Duplex Tool-Using Voice Agents |
| 2612.14929 | 2026-12-09 | SpecRUA: Speculative Robot-Use Agents |
| 2612.14890 | 2026-12-09 | One More Step Makes a Difference: Trajectory Shaping via In-Context Self-Guidance for LLM Reinforcement Learning |
| 2612.14829 | 2026-12-09 | X-Live: Concurrent Speaking and Acting in Real-Time Voice Agents |
| 2612.14636 | 2026-12-09 | Scaling Trajectory Evolution for Long-Horizon Search Agents |
| 2612.14114 | 2026-12-09 | Preserving Task Principles in Recursive Self-Play |
| 2612.14029 | 2026-12-08 | DecodingTrust-Lab: A Unified Red-Teaming Platform for Scientific LLM Agents |
| 2612.14019 | 2026-12-08 | KVBytePack: Diagnosing Byte-Level Prompt-Cache Breaks and Modeling Byte-Exact KV-Cache Compression |
| 2612.13699 | 2026-12-08 | TWMI-Bench: Benchmarking Active Visual Agents across Multiple Images |
| 2612.13239 | 2026-12-08 | PhysGuide: Steering Robotic Actions through Active Physical Perception |
| 2612.12986 | 2026-12-08 | MariBench: Benchmarking LLM Agents for Maritime Operational Judgment over Raw AIS Data |
| 2612.12131 | 2026-12-07 | Cekura Bench: Benchmarking Realtime Voice Agents Under Cue-Anchored Perturbations |
| 2612.11646 | 2026-12-07 | Outcome-Gated Reread Credit: Zero-Hyperparameter Token-Level Credit Assignment for Grounded RLVR |
| 2612.10857 | 2026-12-07 | Proximal Actor-Critic |
| 2612.11854 | 2026-12-07 | When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents |
| 2612.10794 | 2026-12-07 | When Do Agents Go Wrong: A Failure-Centric Evaluation of Agentic Systems |
| 2612.10637 | 2026-12-07 | SONATINE: Spatial Audio Understanding via Tool-Integrated Reasoning in Audio LLMs |
| 2612.11850 | 2026-12-07 | Where the Tokens Go: Decision Models and Harness Optimizations in a Production Coding Agent |
| 2612.10360 | 2026-12-07 | A Memory You Can't Recall Is No Memory at All: MEMENTO for Query-Agnostic KV Cache Compression in Multi-Turn Inference |
| 2612.10105 | 2026-12-06 | GALA: Global Amortized Latent Attention for KV Cache Compression |
| 2612.10041 | 2026-12-06 | Bielik 11B v3.2: Multilingual Continual Pre-training and Post-training for European Languages |
| 2612.09790 | 2026-12-06 | FACT: High-throughput Constrained Decoding for Agent Function Call Serving via GPU Acceleration |
| 2612.09588 | 2026-12-06 | MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving |
| 2612.09415 | 2026-12-06 | CoTaP: Co-Evolving Tools and Policy for Medical VLM Agents |
| 2612.09395 | 2026-12-06 | TradeCraft: What Decision Processes Set Profitable Trading Agents Apart? |
| 2612.09022 | 2026-12-05 | From PDF drilling reports to a trusted database: stage-by-stage evaluation of local language models against sensor records and engineer labels |
| 2612.09011 | 2026-12-05 | Desi Agent: Code-Labelled Distillation Makes a 3B Model a Safer Multilingual Banking Agent than Its 14B Teacher |
| 2612.08648 | 2026-12-05 | Retry, Repeat or Quit: What Small Local Agents Do After a Tool Call Fails |
| 2612.08599 | 2026-12-05 | Mega-Prompt: Declarative Context Assembly |
| 2612.08550 | 2026-12-05 | FinAuditor: A Proactive Traceable Auditor for Assessing Financial Decision Credibility and Report Quality |
| 2612.08430 | 2026-12-04 | Trust-region Constraint Improves Continual Learning of Self-distillation Fine-tuning |
| 2612.08251 | 2026-12-04 | Off-Policy Hindsight Distillation |
| 2612.08243 | 2026-12-04 | Benchmarking LLM Agents for SOC Alert Triage: Performance and Failure Modes |
| 2612.07530 | 2026-12-04 | UrbanAtlas: An Agentic Vision-Language Model for Spatio-Temporal Reasoning in Dynamic Urban Sensing |
| 2612.07066 | 2026-12-04 | PaRe: Pareto Frontier Snapshot-Based Resampling for Efficient Agent RL |
| 2612.06954 | 2026-12-04 | Signals of Need: Evaluating LLM Agent Recognition and Adaptation to Vulnerability-Related Signals |
| 2612.06609 | 2026-12-03 | SURGENT: A Benchmark for Tool-Using Agents on Cataract Surgical Videos |
| 2612.06387 | 2026-12-03 | Unlabeled Prompt Optimization Through Multi-Agent Clustering of Execution Trajectories |
| 2612.05647 | 2026-12-03 | Seg-RSI: Harness-Tool Co-Evolution for Reasoning Segmentation |
| 2612.05608 | 2026-12-03 | PRProducer: Automated Video Creation with a Human-Like Creative Workflow |
| 2612.05507 | 2026-12-03 | VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training |
| 2612.05497 | 2026-12-03 | VeilGRPO: Observation-Masked GRPO for Robust Multi-Turn LLM Agents |
| 2612.05236 | 2026-12-03 | Risk-Aware Decision-Making in LLM Agents: Evaluating Abstention, Verification, and Evidence Freshness |
| 2612.05074 | 2026-12-03 | TraceWitness: Evidence-Grounded Evaluation of Chain-of-Thought Reconstructions |
| 2612.04826 | 2026-12-03 | OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant |
| 2612.04768 | 2026-12-03 | QS-Graph: Query-Shot Augmentation and Graph Hyperlink Expansion for Large-Scale Tool Retrieval |
| 2612.04691 | 2026-12-02 | DataSmith: Synthesizing Multilingual Instruction-Tuning Data with the Help of External Tools |
| 2612.04595 | 2026-12-02 | A Game-Integrated On-Device Gaming Assistant |
| 2612.03505 | 2026-12-02 | Optimal Contract Design for Rank Ordered Gain Functions with Modular Costs |
| 2612.04441 | 2026-12-02 | SKILLTIDE: Managing the Tencent Machine Learning Platform Agent with Evolving Skills |
| 2612.03366 | 2026-12-02 | RACE: Rule-evolving Agentic Context Engineering |
| 2612.03206 | 2026-12-02 | DoG: Sniffing Out Overconfidence in LLM Agents via Post-hoc Trajectory Restructuring |
| 2612.03203 | 2026-12-02 | On Tool Use and Selection Under Ambiguity |
| 2612.02447 | 2026-12-01 | SpatialPaw: Delegating Spatial Reasoning for Fast, Lightweight Training-Free Agents |
| 2612.02283 | 2026-12-01 | Anchor: Amortized KV-Cache Compaction for Procedural Skills |
| 2612.01860 | 2026-12-01 | RectifyFlow: Plan Upfront, Rectify Selectively for Cost-Efficient Edge-Cloud Tool-Using Agents |
| 2612.01473 | 2026-12-01 | Help Is Not Always a Cost: Difficulty-Aware RL for Efficient Hybrid Intelligence |
| 2612.01375 | 2026-12-01 | Dependency-Complete Tool Discovery for Enterprise AI Agents |
| 2612.01145 | 2026-12-01 | Refusal Steering Creates Capable and Dangerous Agents |
| 2612.00940 | 2026-12-01 | Speculate Wide, Answer Narrow: Lossless Speculative Tool Execution for Reasoning Agents |
| 2612.08138 | 2026-12-01 | Why Looking Again Works: A Causal Audit of Training-Free Visual Tool Use |
| 2612.00836 | 2026-12-01 | Now You See It, Now You Don't: Manipulating Perception and Attention in Code Vulnerability Detection LLM Agents |
| 2612.00738 | 2026-12-01 | Cognitive Chunking in Digital Brains? Function-Specific Expert Sets in Mixture of Experts Language Models (Preliminary Report) |
| 2611.41901 | 2026-11-30 | EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training |
| 2611.41768 | 2026-11-30 | Nothing Is Harder Than Nothing, Until You Write It Down: Absence Conventions in Stateful Tool Use |
| 2611.41440 | 2026-11-30 | SurvAIval: Measuring Self-Preservation in Multi-Turn, Tool-Using AI Agents |
| 2611.41425 | 2026-11-30 | OpenQlaw-v2: A Unified Agentic AI Assistant for Analysis of 2D Quantum Materials |
| 2612.00074 | 2026-11-30 | Polaris-Mist: Fast Reversible Privacy Gateways for Enterprise Cloud LLM and Agent Workflows |
| 2611.40353 | 2026-11-30 | SheetCraft: Fine-Tuning Code Agents for Execution-Guided Spreadsheet Reasoning and Construction |
| 2611.39048 | 2026-11-28 | An Empirical Study on the Impact of String Interpolation on Program Readability and Comprehension |
| 2611.38882 | 2026-11-28 | Named Commutative Blocks for Parallelization |
| 2611.38583 | 2026-11-28 | Fitting Bayesian stable isotope mixing models in under a second with prior-data fitted networks |
| 2611.38450 | 2026-11-28 | For Research Purpose Only --- Jailbreaking Large Language Models with Jailbreaking Research |
| 2611.37877 | 2026-11-27 | EchoMERIT: Unifying Clinical Experience, Tool Correction, and Deterministic Verification for Echocardiography Agents |
| 2611.37166 | 2026-11-27 | Pacemaker: Keeping Training Fed in Long-Horizon Agentic RL via Progress-Driven Training-Rollout Co-Orchestration |
| 2611.37041 | 2026-11-27 | RoboMite: Benchmarking Agentic Robots in Multi-Turn Manipulation with Cross-Task Dependencies |
| 2611.36820 | 2026-11-27 | Defending FCG-Based Malware Detectors Against Metamorphic Android Variants via LLM-Powered Code Refactoring |
| 2611.36717 | 2026-11-26 | Remembering a Number Without Revealing It: Why Chat and Voice Assistants Cannot Host Bulls-and-Cows and a Commit-Score-Reveal Fix |
| 2611.35311 | 2026-11-25 | An agentic system for automated evidence-grounded echocardiography interpretation |
| 2611.34920 | 2026-11-25 | $μ$-Bench: Benchmarking Multi-User Task Completion in Shared Interaction Voice Agents |
| 2611.34442 | 2026-11-25 | The Weak Negotiation Function |
| 2611.33897 | 2026-11-25 | EATS: Scaling Tool-Use Experience for Medical Reasoning Agents |
| 2611.31586 | 2026-11-23 | SecondChance: Benchmarking Reliable Error Recovery in AI Agents |
| 2611.31427 | 2026-11-23 | Learning What vs. Learning How: Decomposing Task and Interface Competence in Agentic Training |
| 2611.31229 | 2026-11-23 | Central limit theorem for energies of determinantal point processes on complex manifolds I |
| 2611.31088 | 2026-11-23 | MAASAI: A Tool-Augmented Multi-Agent System for Astronomical Data Analysis |
| 2611.30745 | 2026-11-23 | Intent-Conditioned Argument Mediation for Tool-Using LLM Agents: Blocking Trusted-but-Unauthorized Arguments |
| 2611.30624 | 2026-11-23 | Oops!... I Parsed It Again: Tool-Call Smuggling Against LLM Agents |
| 2611.30383 | 2026-11-23 | Bounded Autonomy: A Trust-Anchored Defense Against Resource-Exhaustion Attacks on Tool-Augmented LLM Agents |
| 2611.30034 | 2026-11-23 | STUN-Bench: Truly Unseen Tools for Evaluating Shared Tool Experience |
| 2611.29194 | 2026-11-22 | Unleashing the Value of Raw Point Clouds for 3D Understanding with LLMs |
| 2611.29045 | 2026-11-21 | Path Integrals on Functional Lattices |
| 2611.28349 | 2026-11-20 | Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs |
| 2611.27483 | 2026-11-20 | From Manufacturing Event Logs to Simulation: Enabling SMEs with Agentic AI for SimPy Simulation Generation |
| 2611.27041 | 2026-11-20 | Subverting Tool Arguments: Defense-Evading Metadata Poisoning in LLM Agents |
| 2611.26722 | 2026-11-19 | TOUMAII: A 4.5M-Pair Tool-Calling Preference Dataset and Its Source-Agnostic Generator |
| 2611.26525 | 2026-11-19 | Backtracking Agent Applications Security Incidents |
| 2611.25898 | 2026-11-19 | Verifiable Logic in Medical LLMs: A Critical Review of Agentic Clinical Reasoning Optimization and Neuro-Symbolic Grounding |
| 2611.25868 | 2026-11-19 | Generalist Meets Specialists: An Evolving Multimodal Agent with Persistent Tool Orchestration for Traffic Scenario Understanding |
| 2611.25410 | 2026-11-19 | SGLayout: Schema-Guided Closed-Loop Refinement for LLM-Driven Parameterized Layout Generation |
| 2611.24068 | 2026-11-18 | Benchmarking Reasoning Reliability,Prior_Evidence Contrast,and Spectral Discrimination in Remote-Sensing Geological Image Interpretation |
| 2611.24004 | 2026-11-18 | Space-X: Self-Evolving Spatial Agents Weaving Clues into Evidence Chains |
| 2611.22169 | 2026-11-17 | Not All Evidence Is Admissible: Evidence Governance for Tool-Augmented Medical Agents |
| 2611.21053 | 2026-11-16 | System 1 agents: a method for local, reliable and fast agentic AI |
| 2611.20569 | 2026-11-16 | ToolGraph as a Q-Function for Test-Time Scaling of Tool-Use Agents |
| 2611.18494 | 2026-11-13 | ARCHER: From Rationale Imitation to Executable Reasoning in Small Language Models |
| 2611.17549 | 2026-11-12 | Talk to Act: A Synthetic Multi-Turn Dialogue Benchmark for Human Intent Extraction and Action Planning in Robotics |
| 2611.16889 | 2026-11-12 | Control-Flow Profiling for Workload Representativeness |
| 2611.16053 | 2026-11-11 | Wayfinder: Adaptive Resource Routing from Agent Citations |
| 2611.15680 | 2026-11-11 | SpaceMCP: Vision Language Model Spatial Reasoning via Model Context Protocol |
| 2611.15481 | 2026-11-11 | SkillEarth: Teaching General-Purpose Agents to Act on Earth via Skill Evolution |
| 2611.14298 | 2026-11-10 | Flagged Grothendieck enumerators and ribbon decomposition determinants |
| 2611.13776 | 2026-11-10 | DisasterAgent: An Evidence-Driven Agent for Verifiable Disaster Report Generation From Remote Sensing Imagery |
| 2611.12128 | 2026-11-09 | Toward Sustainable Agentic AI: Carbon Tradeoffs Across Iterative Self-Refinement and Tool-Augmented Coding |
| 2611.11346 | 2026-11-08 | IntentLens: Grounding Underspecified Multimodal Queries for Recommendation via Tool-Augmented Reasoning |
| 2611.11216 | 2026-11-08 | Replay Fidelity in LLM Agent Evaluation: Randomness, Hidden State, and Test Oracles in AppWorld |
| 2611.11192 | 2026-11-08 | Beyond Code Translation: Agentic Android-to-HarmonyOS Migration |
| 2611.10977 | 2026-11-07 | DM-Call: Decision-Model-Guided Function Calling with Cumulative Verification Feedback |
| 2611.12953 | 2026-11-07 | Agent Architecture Cost-Success Trade-offs: A Controlled Evaluation across Enterprise-Style SOPs |
| 2611.10156 | 2026-11-06 | DeepResearch RewardBench: Evaluating Reward Models for Deep Research Report |
| 2611.08638 | 2026-11-05 | MORTIS: Compiler-Guided KV-Cache Management for LLM Agent Programs |
| 2611.10040 | 2026-11-05 | SPRING-5: Measuring Tool Documentation Repair for LLM Agents by Efficiency |
| 2611.06977 | 2026-11-04 | BlockLock: Reproducible LLM Inference with Fixed Batch Geometry |
| 2611.05445 | 2026-11-03 | LIBRA: Programmatic Induction of Executable Tool Libraries |
| 2611.04943 | 2026-11-03 | Learning Where to Look: Observation Policy Optimization for Thinking with Images |
| 2611.03339 | 2026-11-02 | ArabGeoText: Tool-Augmented Vision-Language Models for Arabic Geospatial Text Spotting |
| 2611.02332 | 2026-11-02 | LEANGUARD: Lean-Verified Guardrails for Tool-Using Agents |
| 2611.02075 | 2026-11-01 | Decoupled Predictive Decision Making: A Shared Conditional Predictor for Agents |
| 2611.01836 | 2026-11-01 | NEIGHBOR: Aligning Service Behaviour and Evidence Use in an LLM Agent for Community Resident Services |
| 2611.00877 | 2026-10-31 | What Breaks and What Comes Back: Capability Damage and Recovery in Depth-Pruned Small Language Models |
| 2610.41905 | 2026-10-30 | Completeness and Cost of Retrieval Structures for Multi-Tool Requests in LLM Agents |
| 2610.41885 | 2026-10-30 | How Much Can Tool Calls Reveal About You? Privacy Leakage from Tool-Call Traces |
| 2610.41813 | 2026-10-30 | RECAST: REconstruction of Chain-of-Thought via Auditable Structured Traces |
| 2611.00171 | 2026-10-30 | Reimagining Text-to-SQL: A Survey of Large Language Model Architectures and Strategies |
| 2610.41576 | 2026-10-30 | Saidzoda-Tajik-LFM-2.6B: Adapting a 2.6B Hybrid Model to Tajik Tool Calling, and What Continued Pretraining Takes Away |
| 2610.41401 | 2026-10-30 | When Safety Checks Become Privacy Risks: A Privacy-Preserving Paradigm for LLM Agent Safety Auditing |
| 2610.40738 | 2026-10-29 | Apriel Voice 27B Preview: An Open Model for Speech, Reasoning, and Tool Use |
| 2610.39634 | 2026-10-29 | Evaluating Conversational Explainability in Healthcare: Comparing the Explainability Assistant and a Traditional XAI Dashboard |
| 2610.38620 | 2026-10-28 | Think Before You Act: Decision Gate for LLM Agents |
| 2612.27281 | 2026-10-28 | ToolAssist: An Edge-First Function Calling Framework for Large Language Models with Adaptive Cloud Collaboration |
| 2610.38209 | 2026-10-28 | Is it my preference? Role Grounding Attack against Agent's Memory via Social Interaction |
| 2610.38144 | 2026-10-28 | Decompose, Don't Expand: Capability-Independent AI Systems by Construction |
| 2610.37995 | 2026-10-27 | QMUL_AK at AISA-ArabicFC: Schema-Constrained Function Calling with ALLaM |
| 2610.37871 | 2026-10-27 | ICALL-BENCH: Benchmarking LLM Interprocedural Reasoning in Binary Programs |
| 2610.37609 | 2026-10-27 | EnvSched: Environment-Aware Scheduling for Rollout-Efficient Agent Reinforcement Learning |
| 2610.37244 | 2026-10-27 | Preserving Separation Logic Specifications through Compilation |
| 2610.37121 | 2026-10-27 | Prospector: learning a compact graph traversal policy for scientific reasoning |
| 2610.34594 | 2026-10-25 | NovaFabric: A Black-Box Recorder for AI Agents with Sealed, Replayable, Diffable and Auditable Runs |
| 2610.34582 | 2026-10-25 | HobbyLM: A Sparse Mixture-of-Experts Model Family on a Hobby Budget |
| 2610.32135 | 2026-10-23 | FacilityAudit-Agent: Beyond Mention-as-Usage for Fine-Grained Facility Contribution Attribution in Astrophysics Publications |
| 2610.31096 | 2026-10-22 | GeoAgent: Contract-Constrained LLM Agents for Seismic Data Processing |
| 2610.30920 | 2026-10-22 | DConstrain: Compiling Context-Parameterized Transitions for Diffusion Language Model Constrained Decoding |
| 2610.29060 | 2026-10-21 | Derivation Depth Exposes Reasoning Failures in Tool-Augmented Music Analysis |
| 2610.28989 | 2026-10-20 | AgentPolicyForge: From Executable Environments to Policy Benchmarks and Adaptive Guards |
| 2610.28346 | 2026-10-20 | Auto-Director: Leveraging Multi-Agent Collaboration for Autonomous Video Editing |
| 2610.28282 | 2026-10-20 | ChartEvo: Self-Evolving Agent Harnesses for Long-Tail Chart Reasoning |
| 2610.27119 | 2026-10-19 | PORA: Learning When More Reasoning Pays Off for LLM Agents |
| 2610.26831 | 2026-10-19 | AGR: Agentic Generative Retrieval with Tool-Augmented Search |
| 2610.26233 | 2026-10-19 | Heartbeat Thinking: Speculative Reasoning and Tool Execution While Listening in Realtime Voice Agents |
| 2610.25858 | 2026-10-19 | Are Self-Evolving Agents Continual Learners? |
| 2610.25540 | 2026-10-18 | Auditing Tool Traces in Agentic LLMs: Source Localization and Counterfactual Dependence Testing |
| 2610.26906 | 2026-10-17 | InterType: Breaking the Single-Function Barrier in Neural Binary Type Inference |
| 2610.24346 | 2026-10-17 | Measuring the Task Value of Precision Upgrades in Closed-Loop Agents |
| 2610.33044 | 2026-10-16 | EKT-Router: Expert-Evidence Alignment for Embodied Vision-Language Models |
| 2610.21477 | 2026-10-15 | Tool-Augmented Large Language Models for Reliable Medical Calculation from Patient Notes |
| 2610.20576 | 2026-10-14 | One Task, Many Interfaces: Simple Cross-Interface Consistency Training Improves LLM Agent Robustness |
| 2610.20542 | 2026-10-14 | The quasi-convex Rockafellar theorem |
| 2610.20267 | 2026-10-14 | A new generalization of parking functions: $ρ$-Naples parking functions |
| 2610.19475 | 2026-10-14 | ActICL: Post-Training for Agentic Multimodal In-Context Learning |
| 2610.19349 | 2026-10-14 | Where to Start, How to Move: Analyzing Curricula under GRPO for Long-Horizon LLM Agents |
| 2610.19068 | 2026-10-13 | Plan or Retrieve First? A Scale Study of Tool Discovery Architectures |
| 2610.18831 | 2026-10-13 | AegisAsync: Symbolic Async-Event Simulation for Risks in Python Asynchronous Programs |
| 2610.18766 | 2026-10-13 | Rubrics from the Task, Verdicts from Evidence: Pointwise Rubric Rewards with Tool-Augmented Judges |
| 2610.18745 | 2026-10-13 | SolBehave: Evaluating the Behavioural Correctness of LLM-Generated Smart Contracts |
| 2610.18497 | 2026-10-13 | Judges Follow the Reference: The Derivation Gap in Verifying Tool-Call Arguments |
| 2610.18459 | 2026-10-13 | Teacher-Guided Tool Learning for Small Language Models via Bidirectional KL Constraints |
| 2610.17619 | 2026-10-13 | When Does an ASR Error Matter? Task-Role Diagnostics for Tool-Using Voice Agents |
| 2610.17125 | 2026-10-12 | ToolHACE: A Dataset for Detecting Hallucinations in Tool-Based LLM Responses |
| 2610.16811 | 2026-10-12 | X-Ragent: Tool-Augmented Reinforcement Learning for Evidence-Grounded Chest X-Ray Reasoning |
| 2610.16449 | 2026-10-12 | CryptoFlowBench: Benchmarking Multi-Hop Reasoning on Blockchains for Cryptocurrency Fund Tracing |
| 2610.15993 | 2026-10-11 | Handoff Curves: Initial Selection, Later Handoff, and Supervision Targets in Multi-turn LLM Routing |
| 2610.13889 | 2026-10-09 | RATED: Reliability-Aware AI Agent Tool Retrieval via Execution Dynamics |
| 2610.11030 | 2026-10-08 | NOMOS: Compiling Written Policies into Statically Verified Tool-Call Gates for LLM Agents |
| 2610.09139 | 2026-10-06 | Breaking the Space Barrier and its Application to Language Model Inference |
| 2610.08205 | 2026-10-06 | Tool-calling retrieval versus vector RAG for a small Greek--English knowledge base: accuracy and robustness to how users type Greek |
| 2610.06587 | 2026-10-05 | Mind the Accent Gap: British Accent Robustness in Speech-Driven Financial Voice Assistants |
| 2610.02142 | 2026-10-01 | Keyword Harnesses Fail Open: A Cheap Diagnostic Ladder for Tool-Use Claims in Small Language Models |
| 2609.36570 | 2026-09-29 | CounterSteer: Suppressing Indirect Prompt Injection with Activation Steering |
| 2609.34879 | 2026-09-28 | One Readout, Many Repairs: Diffusion-Guided Hierarchical Search for Tool-Agent Repair |
| 2609.34313 | 2026-09-28 | ControlScope: Workflow Revision and Reliability in LLM Agents |
| 2609.32691 | 2026-09-26 | Silent Failures in Agentic Security Evaluation: A Validated Harness for Tool-Call Mediation Under Indirect Prompt Injection |
| 2609.29251 | 2026-09-24 | Policy as Code: A Coroutine-Bridge Harness for Fast-Reasoning Reliability on CAR-bench |
| 2609.35811 | 2026-09-20 | Lookahead-R: Budget-Aware Tool Retrieval via Execution-Centric Planning |
| 2609.18283 | 2026-09-16 | Where Should Agents Live? Energy-Memory Characterization of Agentic AI for the Edge-Cloud Continuum |
| 2609.08327 | 2026-09-08 | Tool Retrievers Are Underestimated: Annotation Expansion Reveals True Capability |
| 2609.07395 | 2026-09-07 | Uncertainty Quantification for LLM Agents: A Taxonomy, an Evaluation Protocol, and an Empirical Study |
| 2609.04290 | 2026-09-03 | Evidence Integration in Large Language Models |
| 2608.22751 | 2026-08-24 | Risk-Aware Reranking for Agentic Tool Retrieval |
| 2608.22708 | 2026-08-24 | CacheRouter: A Dual-Path Tool Routing Architecture with Cache-Preserving Main-Model Isolation for Long-Tail Tool Discovery |
| 2608.13926 | 2026-08-14 | Never the Number: Structural Abstention for AI Systems Whose Answers Are Consumed as Fact |
| 2608.03214 | 2026-08-04 | The Agent Operating System (AOS): A Reference Operating Architecture for Distributed Agentic Systems |
| 2607.25718 | 2026-07-28 | Tools Are Not Islands: Set-Level Tool Retrieval for LLM Agents via Query-Conditioned Hyperedge Prediction |
| 2607.22926 | 2026-07-24 | SAGE: Safety-First Defense-in-Depth Guardrails for Verified Lifecycle Control of High-Impact Generative AI |
| 2607.21495 | 2026-07-23 | Toward Continuous Assurance for the Democratization of AI Agent Creation in Industry |
| 2607.17751 | 2026-07-20 | MagicSelector: Joint Optimization for Agent Tool Selection via Counterfactual Decomposition and Progressive Reranking |
| 2607.15696 | 2026-07-17 | PCTD: Preference-Guided Counterfactual Task Decomposition for Agent Tool Retrieval |
| 2607.07391 | 2026-07-08 | MIRA-Math: A Benchmark for Minimal Information Requesting and Mathematical Reasoning |
| 2606.25960 | 2026-06-24 | Agentic System as Compressor: Quantifying System Intelligence in Bits |
| 2607.22639 | 2026-06-22 | TRACE: Business Rule-Grounded Reasoning Curriculum for Knowledge-Preserving Parametric Tool Retrieval in Enterprise LLMs |
| 2606.14066 | 2026-06-12 | FastContext: Training Efficient Repository Explorer for Coding Agents |
| 2606.08466 | 2026-06-07 | ToolRec: Calibrated Preference Alignment for Query Recommendation in On-Device Assistants |
| 2606.12451 | 2026-06-04 | ToolSense: A Diagnostic Framework for Auditing Parametric Tool Knowledge in LLMs |
| 2606.04494 | 2026-06-03 | Beyond Prompt-Based Planning: MCP-Native Graph Planning-based Biomedical Agent System |
| 2605.29271 | 2026-05-28 | CoHyDE: Iterative Co-Training of LLM Rewriter & Dense Encoder for Tool Retrieval |
| 2605.26112 | 2026-05-25 | From Model Scaling to System Scaling: Scaling the Harness in Agentic AI |
| 2605.15028 | 2026-05-14 | Multi-Agentic Approach for History Matching of Oil Reservoirs |
| 2606.07538 | 2026-04-29 | Bidirectional Semantic Complementary Tool Retrieval for Remote Sensing Agents |
| 2604.14362 | 2026-04-15 | APEX-MEM: Agentic Semi-Structured Memory with Temporal Reasoning for Long-Term Conversational AI |
| 2604.13787 | 2026-04-15 | ToolOmni: Enabling Open-World Tool Use via Agentic learning with Proactive Retrieval and Grounded Execution |
| 2604.11641 | 2026-04-13 | CodeTracer: Towards Traceable Agent States |
| 2604.07816 | 2026-04-09 | Tool Retrieval Bridge: Aligning Vague Instructions with Retriever Preferences via Bridge Model |
| 2603.08262 | 2026-03-09 | FinToolBench: Evaluating LLM Agents for Real-World Financial Tool Use |
| 2602.14295 | 2026-02-15 | Machine Learning as a Tool (MLAT): A Framework for Integrating Statistical ML Models as Callable Tools within LLM Agent Workflows |
| 2602.07359 | 2026-02-07 | W&D:Scaling Parallel Tool Calling for Efficient Deep Research Agents |
| 2602.05366 | 2026-02-05 | Multi-Field Tool Retrieval |
| 2602.05216 | 2026-02-05 | Semantic Search over 9 Million Mathematical Theorems |
| 2512.11682 | 2025-12-12 | MedAI: Evaluating TxAgent's Therapeutic Agentic Reasoning in the NeurIPS CURE-Bench Competition |
| 2602.17046 | 2025-12-01 | Dynamic System Instructions and Tool Exposure for Efficient Agentic LLMs |
| 2511.00330 | 2025-11-01 | Sherlock: Reliable and Efficient Agentic Workflow Execution |
| 2510.22670 | 2025-10-26 | Tools are under-documented: Simple Document Expansion Boosts Tool Retrieval |
| 2510.19286 | 2025-10-22 | TheMCPCompany: Creating General-purpose Agents with Task-specific Tools |
| 2511.07426 | 2025-10-20 | Network and Systems Performance Characterization of MCP-Enabled LLM Agents |
| 2510.17139 | 2025-10-20 | Rethinking On-policy Optimization for Query Augmentation |
| 2509.04993 | 2025-09-05 | LLM Enabled Multi-Agent System for 6G Networks: Framework and Method of Dual-Loop Edge-Terminal Collaboration |
| 2504.14872 | 2025-04-21 | Efficient Function Orchestration for Large Language Models |
| 2502.00032 | 2025-01-23 | Querying Databases with Function Calling |
| 2501.12432 | 2025-01-21 | Divide-Then-Aggregate: An Efficient Tool Learning Method via Parallel Tool Invocation |
| 2405.17438 | 2024-05-07 | An LLM-Tool Compiler for Fused Parallel Function Calling |
| 2312.04511 | 2023-12-07 | An LLM Compiler for Parallel Function Calling |

## Query coverage and gaps

Completed queries: function calling; tool calling; tool use + language model;
multi-turn + tool; parallel function/tool calling; tool-augmented;
BFCL/Berkeley Function Calling; argument + tool call; tool retrieval.

Rate-limited (not completed): schema + tool calling; tool graph; agent/tool
harness; tool-use data; RLVR + multi-turn; Model Context Protocol; stateful +
tool; planner + tool + verifier; API orchestration + LLM; tool error/failure;
function-calling benchmark; call graph + agent; constrained decoding + tool.

The 368-candidate pool is therefore broad on core function calling and thin on
MCP/state-machine/verifier-specific work; prior findings directories supply
those clusters (StateAlign, StateForge, TwinCheck, CAREFUL, ToolWeave, Davinci,
MCP registry studies, verifier-calibration work).
