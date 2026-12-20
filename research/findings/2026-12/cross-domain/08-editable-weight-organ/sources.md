# Sources

## 2612.06650 - BRaiN: Calibrated Closed-Form Direct Knowledge Editing in Language Models
- Author: Martin Schroder (Swedish Embedded AB).
- Date: arXiv:2612.06650, submitted 2026-12 (the paper is dated December 3, 2026).
- URL: https://arxiv.org/abs/2612.06650
- Exact numbers (abstract):
  - "On Qwen3-0.6B every one of 6 invented facts holds after the edit in every run
    (held-out paraphrases 71%); on Qwen3-4B 100% hold."
  - "Ten synthetic associations edited together hold 90%; a hundred hold 5% when
    their relations' other subjects are held in place, because those held rows fill
    the projection's input, and 100% when they are not, at the cost of the
    neighbourhood probes (0% kept)."
  - "Holding a relation's other subjects ... lowers the mean movement of nine
    neighbouring capitals from 1.06 to 0.18 (0.11-0.22) nats when Japan's capital is
    replaced, and from 3.16 to 0.23 (0.18-0.29) when it is erased."
  - "A rank-64 patch of a full fine-tune's difference keeps 88/89/88% of it and
    makes the base hold 2/1/2 of six facts where the fine-tunes themselves held
    3/2/4 (per run)."
  - "The fact sets are small, and the method is not compared with other editing
    methods on CounterFact or zsRE."

## 2609.33534 - ManiEdit: Sequential Unstructured Knowledge Editing from a Manifold Perspective
- Authors: Rui Liu, Chenheng Zhang, Haoxuan Li, Zhouchen Lin (Peking University).
- Date: arXiv:2609.33534, submitted 2026-09.
- URL: https://arxiv.org/abs/2609.33534
- Exact numbers:
  - Abstract: "outperforming the strongest baseline by up to +27.81 BERTScore and
    +8.50 ROUGE-L".
  - §1: "After 500 sequential edits, ManiEdit retains general capabilities within
    1-2% of the pre-edited model on most of the representative downstream tasks,
    whereas all baselines collapse within 100-200 edits."
  - Mechanisms: pivot localization by leverage score; "energy-weighted penalty
    combined with recursive null-space alignment".
