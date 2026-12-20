# Sources

## 2605.12476 - Routers Learn the Geometry of Their Experts: Geometric Coupling in Sparse Mixture-of-Experts
- Authors: Sagi Ahrac, Noya Hochwald, Mor Geva (Tel Aviv University).
- Date: arXiv:2605.12476, submitted 2026-05.
- URL: https://arxiv.org/abs/2605.12476
- Exact claims:
  - "the router weights for the selected expert and the expert weights processing it
    receive gradients along the same input direction, differing only in scalar
    coefficients".
  - Auxiliary losses make "distinct router directions nearly three times more
    similar to each other".
  - The online K-Means router "achieves the lowest load imbalance with only a modest
    perplexity increase" (11B SMoE, ~50B tokens).

## 2610.05484 - Universal Test-Time Training
- Date: arXiv:2610.05484, submitted 2026-10. URL: https://arxiv.org/abs/2610.05484
- Quoted: "without [load balancing] the busiest expert receives 5.9x its even share
  of the token heads at 124M and 9.6x at 760M"; removing it "costs uTTT-MoE 4.6
  RULER points" at 124M.
