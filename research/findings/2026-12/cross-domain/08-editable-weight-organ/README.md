# A small edit organ: closed-form writes with a hard capacity budget

Status: synthesis of 2 papers.
Themes: model editing/updates, continual learning.

## Cross-paper findings

1. **Closed-form MLP edits work well for a handful of facts and badly for many.**
   `2612.06650` writes associations into a band of MLP output projections by one
   least-squares solve per layer, producing an ordinary low-rank adapter. On
   Qwen3-0.6B all 6 invented facts held after the edit in every run (held-out
   paraphrases 71%); on Qwen3-4B 100% hold. Ten synthetic associations edited
   together hold 90%; a hundred hold 5% when the relation's other subjects are held
   in place, and 100% when they are not - at the cost of the neighbourhood probes
   (0% kept). Holding the relation's other subjects lowers mean movement of nine
   neighbouring capitals from 1.06 to 0.18 (0.11-0.22) nats when Japan's capital is
   replaced, and 3.16 to 0.23 (0.18-0.29) when erased.
2. **Sequential edits need null-space preservation or the model collapses.**
   `2609.33534` (ManiEdit) frames editing as a local displacement of a sub-manifold.
   Pivot localization anchors the edit at high-leverage tokens; preservation uses
   an energy-weighted penalty plus recursive null-space alignment so new edits stay
   orthogonal to previous ones. After 500 sequential edits it retains general
   capability within 1-2% on most downstream tasks, while "all baselines collapse
   within 100-200 edits". It beats the strongest baseline by up to +27.81
   BERTScore and +8.50 ROUGE-L on unstructured editing.
3. **The transferable lesson is the budget, not the algorithm.** Both papers show a
   sharp capacity cliff: dozens of facts are fine, hundreds require preserving
   structure at the cost of collateral, and unconstrained sequential updates
   destroy general ability. An edit organ must know its capacity and evict.

## Candidate mechanism for Rebar

**Edit adapter bank with capacity accounting.**

- A small set of rank-1/rank-2 adapters keyed by subject hash, written in closed
  form, served beside the base (not folded) so they can be listed, disabled and
  audited.
- Each write is projected into the null space of the existing edit directions
  (recursive orthogonalization) and scored for collateral damage on a held-out
  probe set; writes above a damage threshold are rejected.
- Capacity budget (e.g. 32-128 facts at 3M parameters) with LRU-by-value eviction,
  not LRU-by-time.
- All edits are provenance-tagged and reversible; an edit that conflicts with a
  memory fact (see `06-write-time-memory-revision`) is adjudicated, not blindly
  applied.

Expected effect: **LME small-to-moderate positive** on specific fact updates if
the benchmark's facts are few and stable; **risk of general-capability loss** if
the budget is exceeded. At 3.08M parameters the absolute capacity is much smaller
than the 0.6B/4B models in these papers, so treat the numbers as upper bounds.

## Experiments

See experiments.md: a capacity sweep on a toy MLP (numpy, CPU) and a probe-damage
protocol for Rebar.
