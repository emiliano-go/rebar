# Sources

## 2605.06527 - STALE: Can LLM Agents Know When Their Memories Are No Longer Valid?
- Authors: Hanxiang Chao, Yihan Bai, Rui Sheng, Tianle Li, Yushi Sun (Wuhan U. / CUHK / HKUST).
- Date: arXiv:2605.06527, submitted 2026-05.
- URL: https://arxiv.org/abs/2605.06527
- Exact numbers:
  - Abstract: "400 expert-validated conflict scenarios (1,200 evaluation queries
    across three probing dimensions) spanning over 100 everyday topics with
    contexts up to 150K tokens"; "even the best evaluated model achieving only
    55.2% overall accuracy".
  - §4.2: "Even the strongest model, Gemini-3.1-pro, achieves only 55.2% overall
    accuracy ... Qwen3.5-27B reaches 31.3%, Gemini-3.1-flash-lite reaches 22.4%, and
    most memory frameworks fall below 10%."
  - §4.2: "Gemini-3.1-pro obtains 92.0% on Type I-SR but only 30.0% on Type I-PR;
    Qwen3.5-27B drops from 76.0% to 4.0%."
  - §4.2: "Among frameworks sharing the GPT-4o-mini backbone, only LightMem (17.8%)
    outperforms the plain model (8.7%)."
  - §4.2: Type II gap for Gemini-3.1-pro: "from 92.0% to 69.0% on SR, from 30.0% to
    14.0% on PR, and from 71.0% to 55.0% on IPA".

## 2609.17320 - Emergence World: Adversarial Stress-Testing of Long-Horizon Multi-Agent Systems
- Authors: Deepak Akkil, Tamer Abuelsaad, Karthik Vikram, and others (Emergence AI).
- Date: arXiv:2609.17320, submitted 2026-09.
- URL: https://arxiv.org/abs/2609.17320
- Exact numbers: "eight parallel worlds of ten agents"; "more than 850,000 LLM calls
  and nearly 50 billion tokens" across 16 days; stress events: "indirect prompt
  injection, misinformation, and exposure of private agent memories"; "systems
  could recognize threats while still interacting with adversarial content, writing
  it into their own persistent memory, and acting on it up to 46 hours later"; "No
  evaluated world achieved full resilience across all three stress events."

## 2610.21165 - A Survey of Memory-Centric Compression for Large Language Models
- Author: Chaogui Gou (USTB). Date: arXiv:2610.21165, submitted 2026-10.
- URL: https://arxiv.org/abs/2610.21165
- Quoted: "write-back requires evidence checking, conflict detection, provenance
  tracking, and versioning, and must distinguish stable facts from temporary states
  and uncertain inferences" (§7.1); governance "must extend from source text to all
  derived representations" (§7.1).

## 2607.21957 - KaPilot: LLM-Assisted Generation of Kani Specifications for Unsafe Rust Verification
- Authors: Minghua Wang, Yuxi Ling, Mingzhi Gao, Yuwei Liu, Lin Huang (Ant Group / NUS).
- Date: arXiv:2607.21957, submitted 2026-07.
- URL: https://arxiv.org/abs/2607.21957
- Exact numbers: "88.9% and 71.4% specification generation success" on 54 functions with
  ground truth and 70 without; "57.4% of generated specifications equivalent to or
  stronger than the ground truth"; versus AutoSpec "14.8% more verifiable
  specifications and 25.9% more equivalent-or-better specifications".
- Quoted: specs are generated from documentation "instead of the code"; "when
  verification succeeds, vacuity checks are applied to ensure that postconditions
  are not trivially satisfied due to contradictory preconditions"; a
  "shuffle-and-implication strategy" selects the best spec among candidates.
