# Sources

## 2608.27782 - Memorization Is Not Extraction: Tight Differential-Privacy Bounds and Audit Blind Spots
- Authors: Xujun Che (UNC Charlotte), Depeng Xu (UNC Charlotte), Shuhan Yuan (Utah State).
- Date: arXiv:2608.27782, submitted 2026-08.
- URL: https://arxiv.org/abs/2608.27782
- Exact claims (abstract):
  - "Under f-DP, every adaptive extraction protocol with list budget m succeeds with
    probability at most 1 - f(kappa)".
  - "H_inf >= epsilon log2 e + log2(m/tau) ... under pure epsilon-DP for every prior".
  - "f-DP caps the counterfactual memorization of any bounded score at an advantage
    functional eta(f), equal to tanh(epsilon/2) under pure DP".
  - "for k >= 2 duplicated copies the naive epsilon -> k epsilon bound ... is
    unattainable, the exact constant being a closed-form staircase attained by
    geometric noisy counting".
  - "one mechanism is memorized yet unextractable, another fully extractable yet
    exactly invisible to every loss-based score".
  - "a reserved-trigger release is recovered verbatim from one prompt while the
    audits practitioners deploy certify it clean".

## 2611.03955 - Forget What Comes Next: LLM Unlearning via Statistical Independence
- Authors: Andrii Shkabrii, Claudia Plant, Martin Pawelczyk (University of Vienna).
- Date: arXiv:2611.03955, submitted 2026-11.
- URL: https://arxiv.org/abs/2611.03955
- Exact claims: uses HSIC to reduce dependence between tokens to forget and the
  representations predicting them; "scalability to 70B parameter models"; "the only
  method to make Gaussian poisons undetectable while maintaining near-original
  model utility"; "poisoned training examples can remain statistically detectable
  after unlearning".

## 2610.21165 - Memory-Centric Compression Survey
- Date: arXiv:2610.21165, submitted 2026-10. URL: https://arxiv.org/abs/2610.21165
- Quoted: "users need to know what is remembered, why, and when it is used, and to
  correct or delete it ... governance must extend from source text to all derived
  representations" (§7.1).
