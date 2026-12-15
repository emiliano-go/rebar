# Agent 4 — Does the byte decoder's hidden state carry routing signal?

**Verdict: yes.** The final-position pre-norm hidden state of the 3M byte decoder
linearly separates tool and tool+action on held-out paraphrase families and
held-out argument values: **tool top-1 0.780, tool+action top-1 0.786, recall@3
0.959 / 0.946, abstention precision 0.947 / 0.929** with a single linear head.
Mean-pooling over the prompt bytes is much worse (0.580 tool top-1). A small MLP
does not beat the linear head (tool+action 0.789 vs 0.786; tool 0.739 vs 0.780),
so the head that works is linear. Compared with the untrained hashed n-gram
`dense_route` baseline the gain is large (**0.183 → 0.780** tool top-1), and on
the same n-gram features the trained head itself explains most of it
(0.183 → 0.819); the n-gram base is competitive only for the coarse tool label
and is much worse on tool+action (0.610) and abstention (precision 0.467).

## Setup

- **Checkpoint**: `models/rebar-intent-v3d.pt` via `model/loader.py:load_arm`
  (Rebar6, 3,079,826 params, 12.32 MB f32), CPU, `taskset -c 2`,
  `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`.
- **Split**: shared split `research/jepa/data/{train,val}.jsonl` (built by
  agent 3, seed 20261215, split by paraphrase template family and by argument
  value pools). **train = 3,064 rows, val = 700 rows** (6 tools + `none`;
  val: shopping 250, expenses 100, meetings 100, meds 70, books 40, facts 10,
  none 100). No rows or families cross the split.
- **Prompt**: `[EOT=256] + utf-8(text) + b"\ntool> "` (the served decoder prompt,
  from `training/intent_build.py`).
- **Representation**: a forward hook on `model.norm` captures the pre-norm
  last-layer residual stream `h` of shape `(T, 128)`. Two pools:
  `last_hidden = h[-1]` and `mean_hidden = h.mean(0)`. The hook does not change
  the forward pass (the model returns its usual logits).
- **Heads**: standardized features, single linear softmax layer (`d→C`) or MLP
  (`128→64→C`, ReLU), trained on train only with Adam (800 full-batch steps,
  lr 0.05, weight-decay 1e-3, one seed). Labels: `tool` (7 classes) and
  `tool:action` (21 classes incl. `none:none`). Training accuracy ~0.996–1.000.

## Probe results (val, n = 700)

| representation | head | target | top-1 | recall@3 | abst. rate | abst. precision | abst. recall |
|---|---|---|---|---|---|---|---|
| last_hidden | linear | tool | **0.780** | 0.959 | 0.107 | **0.947** | 0.710 |
| last_hidden | linear | tool+action | **0.786** | 0.946 | 0.120 | **0.929** | 0.780 |
| last_hidden | MLP-64 | tool | 0.739 | 0.947 | 0.123 | 0.872 | 0.750 |
| last_hidden | MLP-64 | tool+action | 0.789 | 0.961 | 0.126 | 0.864 | 0.760 |
| mean_hidden | linear | tool | 0.580 | 0.901 | 0.227 | 0.283 | 0.450 |
| mean_hidden | linear | tool+action | 0.444 | 0.806 | 0.237 | 0.289 | 0.480 |
| mean_hidden | MLP-64 | tool | 0.593 | 0.929 | 0.216 | 0.311 | 0.470 |
| mean_hidden | MLP-64 | tool+action | 0.503 | 0.799 | 0.234 | 0.317 | 0.520 |

`abstention rate` = fraction predicted `none`; `abstention precision` = share of
those that are truly `none`; `recall@3` over all 7 (or 21) classes.

## Baseline: hashed n-gram dense router (organ/dense_route.py)

Recomputed on the same 700 val rows with the six label tools indexed from
`tool_system/rebartools/tools_registry.json` (name + description + field
anchors), using `dr.embed_text` / `dr.cosine` / `dr.route` defaults
(`tau1=0.22`, `tau2=0.045`):

| baseline | top-1 | recall@3 | abst. rate | abst. precision |
|---|---|---|---|---|
| dense_route arange (argmax tool, no threshold) | 0.179 | 0.575 (positives) | — | — |
| dense_route route() with thresholds | 0.183 | 0.575 | 0.799 | 0.136 |

The untrained dense router is far below the hidden state probe. Because
dense_route's threshold policy abstains on 80% of this val set and only 13.6% of
those abstentions are true negatives. It should not be compared to the probe
without noting that its policy was tuned for the full 28-tool production
registry, not for these six tools.

To separate base representation from head, the same n-gram features
(`dr.embed_text`, 4096-dim hashed, L2-normalised) were given the same trained
linear/MLP heads:

| base | head | target | top-1 | recall@3 | abst. precision |
|---|---|---|---|---|---|
| n-gram | linear | tool | 0.819 | 0.964 | 0.467 |
| n-gram | linear | tool+action | 0.610 | 0.780 | 0.394 |
| n-gram | MLP-64 | tool | 0.596 | 0.884 | 0.350 |
| n-gram | MLP-64 | tool+action | 0.619 | 0.814 | 0.416 |

So: the trained head is what lifts the n-gram baseline from 0.18 to 0.82
(+0.64), and the hidden state is a better base for the joint tool+action task
(0.786 vs 0.610) and for abstention (precision 0.929–0.947 vs 0.39–0.47), while
n-gram is slightly better on coarse tool top-1 (0.819 vs 0.780). The hidden
state is the better base when the routing head must also *refuse*.

## Latency and memory (CPU, host loaded, one thread, pinned)

| quantity | value |
|---|---|
| embedding + linear head, per query (median of 30 val texts) | **23.4 ms** (p10–p90 20.6–26.4) |
| head only (128→7 online float matvec) | 0.0035 ms |
| dense_route route() per query (6-tool index, median of 20) | 0.121 ms |
| model params / f32 bytes | 3,079,826 / 12.32 MB |
| process RSS after model load | 278.8 MB (was 239.3 MB before load; ~39.5 MB delta, torch runtime) |
| linear head size (128→7 incl. bias) | 3,612 B |
| MLP-64 head size | ~41.5 KB |
| end-to-end probe run | 385 s (embedding 3,764 texts was 118.6 + 28.0 s) |

The head is free; the 23 ms is the decoder forward pass itself. Dense router is
~190x cheaper per query but also ~4.3x worse top-1 and much worse abstention.

## Qualitative notes

- **Final position > mean pool.** The decoder is causal: earlier positions have
  not seen the full request, and the last position is the one the model's
  logits are conditioned on. Pooling over bytes dilutes that; a routing head
  should read the final hidden state (or learn attention pooling, not tested).
- **Linear is enough.** MLP-64 gave no gain on tool+action and slightly hurt
  tool top-1; with 3,064 training rows the linear head seems to be at the
  representation's ceiling.
- **Training accuracy ~1.0, val 0.78–0.79**: the split is by template family
  and argument pool, so the gap is genuine family/argument generalization, not
  overfitting the same templates.
- Raw per-configuration numbers: `probe_results.json`; pooled features cached
  in `features.npz`; code in `probe.py`. No repo source was modified.

## Answer to the brief

The byte decoder's hidden state already carries a strong routing signal: a
single linear head gets **78% tool / 79% tool+action top-1** and **93–95%
abstention precision** on the shared val split, vs **18% top-1 / 13.6%
abstention precision** for the untrained hashed n-gram dense router. The hidden
state is a better base than the n-gram embedding for joint routing and refusal;
the trained head adds ~0.64 top-1 over the untrained dense router on the same
n-gram features.
