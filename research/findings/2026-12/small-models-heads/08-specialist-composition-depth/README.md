# 08 - Compose specialists at intermediate depth, and only when the partition is aligned

**Confidence:** medium (one strong multi-teacher study + one negative routing study + one factorial SLM study + one scaling-law study)
**Promise for Rebar:** high for modular organs, with a strong caution.

## Claim

When several specialist policies (or organ behaviors) must be merged into one small model, supervising
only the final output wastes most of the signal: specialists differ most at intermediate layers, and
fusing their intermediate predictions recovers far more of their capability. But modular routing only
pays when the partition it routes over is aligned with real categories - on fuzzy language partitions,
routing collapses to a matched no-routing baseline within seed noise.

## Cross-paper evidence

- **Depth-MOPD (2612.28238)** - multi-teacher on-policy distillation across depth. Interior KL
  between specialist and student reaches 2.3x (1.5B/7B) and 6.3-9.1x (3B) the output-layer KL;
  output-only MOPD leaves it unsupervised. Dynamic layer selection by recent loss closes ~90% of the
  base-to-specialist gap, beats domain-routed MOPD by 8.2-14.5 pp, beats full-depth supervision by
  4.60 pp with 39.7% less compute, and the unified student beats the coding specialist at every scale.
  Fusion weights are broad early and domain-specific deep.
- **SpecDrop (2608.04084)** - parameter-free category-conditioned routing. With clean single-label
  categories it beats parameter-matched label-free baselines (+4.75 CIFAR-100, +6.53 ImageNet-1K over
  the No-Routing+SE control), but on fuzzy partitions it ties: SlimPajama 30M LM 45.38 +/- 0.02 PPL vs
  matched-SE +0.10; SuperNI Llama-3.2-1B LoRA 0.5106 +/- 0.003 ROUGE-L within seed noise. Branches
  still specialize (94.4% branch-category alignment on SlimPajama) without an aggregate gain. The
  bottleneck "tracks partition granularity, not router design".
- **Do Frontier Model Ingredients Add Up (2611.24540)** - replicated fractional-factorial study at
  ~51.5M active params, 300M tokens: MoE experts, Muon and a Gated DeltaNet hybrid give the largest
  loss reductions, extra normalization helps, an attention gate with matched budget adds little on
  average; gains mostly combine but small interactions repeat across seeds.
- **Scaling Laws for Memory Sparsity (2611.37471)** - 421 endpoints, 44 configs, up to 21.9B capacity,
  128B tokens: Product-Key Memory wins when capacity is abundant relative to compute, MoE in an
  intermediate regime, dense when compute is abundant relative to capacity. Within PKM, more capacity
  at fixed compute favors sparsity; more compute at fixed capacity favors active parameters. A roofline
  analysis estimates a 7.6x PKM token-throughput advantage over MoE in a mobile inference setting.

## Synthesis

Specialists are useful only if the student can address them. Depth gives the student addressable
interfaces (intermediate predictions) where specialists differ, so distillation there is more
informative. Routing over semantic categories is only learnable if the categories are actually
separable in the data; otherwise an equal-weight mixture is as good and much simpler. The scaling
regime map says sparse memory (tables, not experts) is favored when memory is cheap relative to
compute - exactly a small-model, CPU-ish setting.

## Applicability to Rebar

- If Rebar's organs are "specialists" (rules, tools, verifier, reader), compose them by distilling
  their behavior into the backbone at *mid-depth* readouts (auxiliary losses on intermediate layers),
  not only at the final logits. This is a training objective change, cheap to try.
- Do not build a learned router over fuzzy categories. If organs are selected, select them with an
  explicit deterministic predicate (does the tool exist? is the source available?) rather than a
  learned softmax.
- Prefer sparse *memory tables* over MoE at Rebar's scale: the scaling-law regime map says when
  capacity >> compute, PKM-style sparse memory is the best use of parameters, and a byte-level model
  with deterministic hashing can implement it without learned routing.

## Expected gain / risk

- Gain: mid-depth distillation maybe +2-5 points over output-only at equal compute; sparse memory
  could add effective capacity with few active FLOPs.
- Risk: at 3.08M, depth may be too small for meaningful "intermediate" specialization; SpecDrop warns
  the routing gain can be exactly zero.
- Risk: MoE at tiny scale adds load-balancing complexity for little gain (the factorial study saw a
  gain at 51.5M active params, 16x Rebar).

## Open questions
- Which Rebar organ categories are actually separable? (Measure branch-category alignment first.)
- Is a per-layer n-gram table a better parameter investment than experts at 3.08M? (See finding 11.)
