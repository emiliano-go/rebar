# JEPA for Rebar: literature evaluation, fit assessment, and Rust organ prototype

Date: 2026-12-21. Worktree: `/data/agent-work/wt-jepa-research` (branch `research/jepa-rust`,
base `545a45a1`). Pre-registration: [`PREREGISTRATION.md`](PREREGISTRATION.md) (written before any run).

## 0. Verdict

| question | verdict | one-line reason |
|---|---|---|
| Replace or reshape the byte LM with JEPA? | **NO** | JEPA predicts latents, not bytes; no language/code evidence that it beats next-token prediction, and the strongest text-JEPA paper measures representation alignment, not task quality. |
| JEPA as an **image** organ? | **CONDITIONAL: NO-GO on the CPU hot path** | Measured DINOv3 ViT-S/16 retrieval top-1 0.904 vs 0.254 for raw pixels on CIFAR-10, but 249 ms/image on CPU (over the 150 ms pre-registered bar) and there is no image-to-text bridge yet; see [IMAGE_ORGAN.md](IMAGE_ORGAN.md). |
| JEPA as a **memory/embedding** organ? | **NO-GO at this scale, do not adopt** | Pre-registered Rust test: `ar_jepa` was 3.33 pp *worse* than matched AR on heldout tool+action top-1, and the pure JEPA arm partially collapsed (participation ratio 6.9/8.8/9.8 of 48). A 4x-steps sensitivity run flipped the sign (+3.33 pp) but still collapsed and had no control arm; it is confounded by AR overfitting. |
| JEPA as a **planning/action** organ? | **DEFER** | The available corpus is single-turn, one gold action per row; there is no candidate set or multi-step trace to plan over. |

**Next action if the direction is reopened:** at 10-100M scale, use encoder-side anti-collapse
(SADL-style), a matched random-target control, and 5+ seeds; otherwise the measured effect is
indistinguishable from extra parameters and seed noise. Nothing should ship from this prototype.

## 1. Scope

Two questions are kept apart:

- **Q-LM**: does a JEPA-style objective or encoder help Rebar's byte-level tool-intent prediction
  and output interface?
- **Q-ORGAN**: should a JEPA-style latent encoder become an organ (image embedding, memory/retrieval,
  planning) next to the LM?

This report covers the online research, the fit assessment for both questions, and one pre-registered
Rust prototype for the best organ candidate. It is a go/no-go study, not a scale claim.

## 2. Online research (2025-2026)

### 2.1 What a JEPA is

A Joint-Embedding Predictive Architecture has three parts: a **context encoder** `f(x)`, a
**target encoder** `f̄(x')` (an EMA copy in I-JEPA / V-JEPA / DINO-style JEPAs, or a stop-gradient
copy), and a **predictor** `g(·)` that maps the context latent to the target latent at the missing
location. The loss is in latent space, typically `‖g(f(x), pos) − sg(f̄(x'))‖²`, plus an
anti-collapse term. Nothing is reconstructed in input space: no pixels, no bytes.

This is why "JEPA solves language" is a category error on its own: a JEPA does not write text.
It learns a representation, and any usable output needs a probe, head, decoder, or planner on top.

### 2.2 The December 2026 "solved" claim: proven vs rumor

Sources: the supplied video transcript
`/home/eclipse/.dsh/attachments/v1/files/ae/aeb13d19086ec9096be03d2500854da1f559c473c4696f4d015752be5ea2dbf4/pasted-20261221-132724.txt`
(verbatim, 26,743 bytes), and the publication record below.

| claim | status | evidence |
|---|---|---|
| Dec 13 post claimed JEPA "completely solved" | **existed as a post** | transcript; no paper/code/weights located in the searches below |
| "18M parameters, no language, tested on three robots" | **rumor** | secondhand screenshots per the transcript; not in the author's or lab's accounts |
| "LLMs are the wrong path" | **unproven opinion** | no published experiment tests it; the closest is the 109M text-JEPA alignment paper (2.4), which measures representation similarity |
| LeCun replied "4 years, 4,400 papers" | **secondhand statement** | transcript; a count of papers is not evidence of a solution |
| SADL fixes collapse (5/10 → 0/10 seeds) | **author-reported, real paper** | [arXiv:2611.21596](https://arxiv.org/abs/2611.21596) |
| INTACT has strong simulated control numbers | **author-reported** | [arXiv:2607.26056](https://arxiv.org/abs/2607.26056) |
| INTACT had an evaluation bug, fixed 14 Sep | **reported by the video** | not independently checked here |
| LeWorldModel reproduction: goal rule swings 84% → 8% | **reported by the video** | not independently checked here; the lesson (protocol > method) is consistent with SADL's own measurement caveats |

What is *proven* in this area is narrow: a collapse fix for small vision/control encoders,
demonstrated by one team, plus open code. What is *not* proven is any claim that JEPA replaces
language modelling.

### 2.3 The 2025-2026 JEPA landscape

Recent (≤6 months, since 2026-06-21):

| paper | objective | architecture / target | anti-collapse | compute / data | language evidence |
|---|---|---|---|---|---|
| **SADL** [2611.21596](https://arxiv.org/abs/2611.21596) (16 Nov 2026, v2 17 Dec) | keep the original JEPA objective, constrain the encoder when the projector demands more variation than the encoder supplies | encoder + BN projector (LeWM / INTACT) | demand-supply loss on the **encoder**, no new params | small vision encoders, 10 seeds; collapse 50% → 0%, eff. rank 3.4-6.4x | none (robotics/vision) |
| **INTACT** [2607.26056](https://arxiv.org/abs/2607.26056) (28 Jul 2026, v2 3 Dec) | intent-to-action latent operator from reward-free action-labeled trajectories | shared intent→action operator, direct (search-free) mode | JEPA-style latent prediction | 4 simulated control tasks; 95.61% macro success after 1 epoch; 60% on unseen real-robot scenes | none |
| **360°-JEPA** [2612.22573](https://arxiv.org/abs/2612.22573) (14 Dec 2026) | predict momentum-teacher representations along physical rays of panoramas | frozen pretrained visual encoder + momentum teacher | momentum teacher | 85k panoramas, 1.5 GPU-hours; DINOv3-L; 15/16 backbones improved | none |
| **LeVJEPA scaling** [2612.06223](https://arxiv.org/abs/2612.06223) (3 Dec 2026) | video JEPA scaling law | LeJEPA-style | SIGReg | 5.5M-1.01B encoders, ~170k hours video; compute-optimal allocates more to model than data | none |
| **Why JEPA/LeJEPA can fail** [2612.26987](https://arxiv.org/abs/2612.26987) (16 Dec 2026) | impossibility result | stationary process, fixed task | analyzes LeJEPA/SIGReg and SADL | finite counterexamples verified in Lean 4 | **directly about predictive representation learning**: 99% achievable accuracy but every global optimum gives 1% |
| **JEPA Paradox in Language** [2607.23531](https://arxiv.org/abs/2607.23531) (26 Jul 2026) | diagnose why latent prediction is not standard for text encoders | matched I-JEPA vs T-JEPA | predicts non-collapse and low conditional variance; failure → centroid degeneracy | 5 data seeds | **negative**: MI saturation and target variance precede collapse, rank degeneration, poor transfer |
| **Text JEPA alignment** [2610.39302](https://arxiv.org/abs/2610.39302) (29 Oct 2026) | good-view JEPA for text encoders | BERT encoders 11M-335M, DINOv2 alignment | SIGReg (LeJEPA) | 21.6M samples vs 900M NTP; 42x sample claim is alignment-only | **alignment**, not generation/chat/code; its own report documents the caveats |

Older but foundational:

| paper | contribution | language relevance |
|---|---|---|
| **LeJEPA** [2511.08544](https://arxiv.org/abs/2511.08544) (Nov 2025) | SIGReg: sketch random 1-D projections and match their ECF to N(0,1); drops EMA, stop-grad, schedulers; 50 lines | method used by the text-JEPA alignment paper; no language task evidence |
| **LLM-JEPA** [2509.14252](https://arxiv.org/abs/2509.14252) (Sep 2025) | JEPA-style objective for LLM pretraining/finetuning, added to standard generative training | **positive but auxiliary**: beats standard objectives on NL-RX, GSM8K, Spider, RottenTomatoes across Llama3/OpenELM/Gemma2/Olmo |
| **V-JEPA 2** [2506.09985](https://arxiv.org/abs/2506.09985) (Jun 2025) | action-free video JEPA, 1M+ hours; 77.3 SSv2; robot planning with <62 h | vision/robotics only |
| **VL-JEPA** [2512.10942](https://doi.org/10.48550/arxiv.2512.10942) (Dec 2025) | vision-language JEPA | multimodal embedding, not a text generator |
| **ByteJEPA** [parameter-golf record](https://github.com/openai/parameter-golf/tree/6c2c36409da820938992db8ab595cb60bd6d94ec/records/track_non_record_16mb/2026-03-30_ByteJEPA) (Mar 2026) | true byte-level JEPA, 70% JEPA pretrain + 30% SFT head, SIGReg, 16MB model, 10 min on RTX 5090 | val BPB **1.3429** (pre-quant), **non-record** creative entry; no matched AR baseline in its README |

### 2.4 What the evidence actually supports

- **Vision/robotics**: strong and growing. V-JEPA 2, 360°-JEPA, LeVJEPA scaling, INTACT all show
  useful latent representations or control. They are also data-hungry: 1M+ video hours,
  170k hours, or a pretrained encoder plus 85k panoramas.
- **Language**: mixed and much weaker. LLM-JEPA shows an *auxiliary* JEPA term can improve
  finetuning. The JEPA Paradox paper shows text JEPA has a conditional-variance/collapse problem.
  The text-JEPA alignment paper shows alignment gains, not language quality. ByteJEPA shows a
  byte-level JEPA can train, but it is a non-record entry with no matched AR comparison.
- **Theory**: LeJEPA gives an isotropic-Gaussian argument; the December impossibility paper gives
  finite counterexamples where every global optimum is useless. Both can be true: the objective
  does not guarantee the representation you want.
- **"Solved"**: not supported. The viral claim has no artifact; SADL is a real but narrow fix,
  and evaluation protocol has been shown to swing results by tens of points.

## 3. Fit for Rebar

### 3.1 The system and the known bottleneck

Rebar's shipped intent arm is a byte-level transformer: 3,079,826 parameters, 260 ids
(256 bytes + EOT), width 128, 8 layers, 4 heads, 128-byte window
(`docs/architecture/model.md`). The parent brief states real-arm probes reach **93.4% tool family**;
tool *family* is therefore nearly saturated. The bottleneck is the output interface and the
representation behind arguments: which action, which argument values, and how they are serialized
back through the deterministic floor/gate/replay.

Earlier in-repo measurements (not rerun here):

- frozen hidden-state linear probe on the JEPA val split: tool top-1 0.780, tool+action 0.786,
  recall@3 0.946 (`research/jepa/probe/REPORT.md`);
- a JEPA auxiliary head on the 3M arm was "suggestive but NOT sufficient to adopt": routing was flat
  (+2.0 pt NN, −1.0 pt ridge) and both arms were worse than the starting checkpoint after a
  destructive 120-step finetune (`research/jepa/aux/REPORT.md`);
- a full JEPA arm on frozen features reached probe 0.532 (unsup + SIGReg) vs 0.613 (sup + SIGReg),
  against a hashed n-gram baseline of 0.708/0.738 (`research/jepa/jepa/REPORT.md`).

### 3.2 Q-LM: where would a JEPA predictor sit?

Concretely, for the byte LM there are three placements:

1. **Auxiliary latent head on the existing trunk** (cheapest): predictor maps the pooled hidden at
   position `t` to the EMA target latent of the future span. Data: the same byte corpus / tool
   traces. Metric: heldout BPB plus tool+action/args EM. Cost: one extra target-encoder forward and
   one EMA weight copy at training (~2-3x step cost, no serving cost if the head is dropped at
   inference). This is the placement the Rust prototype approximates.
2. **Replace the byte output head** with latent prediction plus a decoder/probe: this is the option
   the evidence does *not* support. JEPA does not generate bytes, and the AR head is exactly what
   gives Rebar its grammar-safe output.
3. **Use the JEPA encoder as an organ** for routing/retrieval while the LM keeps its CE head: this is
   Q-ORGAN below.

**Q-LM verdict**: no. The falsifiable claim would be "adding a JEPA latent term improves heldout
tool+action/args EM at matched BPB and matched parameters". The literature gives no language
evidence for it, and the earlier in-repo aux test was inconclusive with flat routing. It is worth at
most an auxiliary-head experiment at 10-100M, never a replacement of the byte head.

### 3.3 Q-ORGAN: the three candidates

| organ | what JEPA gives | local data/weights | matched baseline | integration | verdict |
|---|---|---|---|---|---|
| image | latent visual encoder for search/similarity/layout | none locally; obtained DINOv3 ViT-S/16 (83 MB) + CIFAR-10 in `/data/agent-work/tmp` for the follow-up | raw pixels / color histogram (CLIP not installed) | new product surface, image→text bridge to the decoder | **conditional**: retrieval quality passes, CPU latency fails, bridge missing ([IMAGE_ORGAN.md](IMAGE_ORGAN.md)) |
| memory/embedding | non-collapsed semantic vector for docs/records/tool traces; retrieval and span linking | real intent corpus 3,064/700 rows with tool+action+args | hashed n-gram router, AR-trained encoder | one pooled vector, no new surface | **prototype** |
| planning/action | latent intent→action operator ranking tool calls/arg plans | same corpus, but one gold action per row, no candidate set or multi-step trace | AR classifier | planner loop + serialized tool-call eval | **defer** |

The memory/embedding organ is the only one that is both testable here and decision-relevant: it
targets the extraction/binding wall, needs no new product surface, and has a local non-JEPA baseline.

### 3.4 Hypothesis and kill criteria (pre-registered)

**H1**: adding a JEPA-style latent-prediction objective (predictor in latent space, EMA target,
SIGReg anti-collapse) to a small byte encoder improves the linear separability of tool+action from
its pooled representation on held-out paraphrase families, versus a matched next-byte AR encoder.

**H0**: it does not; any difference is seed noise or extra parameters/compute.

Full thresholds are in [`PREREGISTRATION.md`](PREREGISTRATION.md) §6: collapse kill (PR < 8 of 48 or
min std < 0.02), primary go (+3.0 pp mean tool+action over AR, ≥2/3 seeds positive, random-target
control < +1.0 pp), BPB guard (≤ +0.05), and representation-only viability (JEPA within 3.0 pp of AR).

## 4. Rust prototype

### 4.1 What was built

A dependency-free Rust crate at `research/jepa-rust/` (Cargo, edition 2021, no external crates):
byte embedding + 2 causal-conv/MLP blocks + RMSNorm encoder; a 2-layer latent predictor; an EMA
target encoder; a byte AR head; Epps-Pulley SIGReg; Adam; closed-form ridge probe; retrieval and
collapse metrics. Hand-written backprop for every layer. It is a mechanism test at ~5×10^4
parameters, not a Rebar-scale model.

### 4.2 Arms (same encoder, same data, same steps)

| arm | objective |
|---|---|
| `ar` | next-byte cross-entropy |
| `jepa` | latent MSE to EMA target of the canonical target text + 1.0 × SIGReg |
| `ar_jepa` | CE + 0.5 × JEPA |
| `jepa_nosig` | JEPA without SIGReg (collapse diagnostic) |
| `ar_ctrl` | CE + 0.5 × MSE to a **shuffled** target latent (parameter/compute control) |

### 4.3 Data and training

- `research/jepa/data/train.jsonl`: 3,064 rows, 14 tool.action classes; `val.jsonl`: 700 rows.
  Split by paraphrase family and argument pool, seed 20261215. No regeneration.
- Text view truncated to 96 bytes; target view to 64. Byte ids 0..255.
- d=48, f=96, 2 blocks, batch 24, 384 steps, Adam lr 1e-3, grad clip 1.0, EMA 0.99,
  SIGReg 64 directions × 17 quadrature points. Seeds 1234, 1235, 1236.

### 4.4 Numerical checks (all pass; `cargo test`, exit 0, 11 tests)

Component finite-difference gradient checks for RMSNorm (x and gain), causal conv (input, kernel,
bias) and linear (input, weight, bias); full-encoder gradient check; predictor and AR-head gradient
checks; SIGReg prefers a Gaussian sample over a collapsed one and returns finite gradients; EMA
matches the closed form; ridge probe reaches 100% on separable synthetic data; causal conv does not
leak the future; same seed gives identical results (apart from wall time); the JSONL reader returns
700 val rows.

Note on f32 limits: the full-encoder check uses central differences at eps=1e-3 with a 5e-2
relative tolerance. At eps=1e-2 a ReLU kink produces one 0.27 outlier; at 1e-3 the worst is below
5e-2. This is finite-difference noise in f32, not a gradient error (the component checks pass
tightly).

### 4.5 Pre-registered results (3 seeds per arm)

From `results/`, aggregated by `jepa_experiment --aggregate results`:

| arm | P1 tool+action | tool | R@3 | pair R@1 | BPB | PR (of 48) | min std | SIGReg | params |
|---|---|---|---|---|---|---|---|---|---|
| `ar` | **0.1986** | 0.3176 | 0.4467 | 0.0111 | 3.6829 | 12.13 | 0.636 | 0.35 | 48,784 |
| `ar_jepa` | 0.1652 | 0.3519 | 0.4833 | 0.0117 | **3.5967** | 10.98 | 0.574 | 0.27 | 58,144 |
| `jepa` | **0.2090** | 0.3486 | 0.4995 | 0.0072 | n/a | 8.49 | 0.295 | 0.14 | 45,600 |
| `jepa_nosig` | 0.2071 | 0.3238 | 0.4376 | 0.0111 | n/a | 10.06 | 0.480 | 0.39 | 45,600 |
| `ar_ctrl` | 0.1733 | 0.2690 | 0.4310 | 0.0117 | 3.6448 | 10.87 | 0.509 | 0.36 | 58,144 |

Per-seed P1 (`ar`): 0.2214, 0.1929, 0.1814. (`ar_jepa`): 0.1529, 0.1529, 0.1900.
(`jepa`): 0.2243, 0.1700, 0.2329. (`jepa_nosig`): 0.2886, 0.1400, 0.1929.
(`ar_ctrl`): 0.1429, 0.1771, 0.2000.

Per-seed participation ratio (`jepa`): 6.91, 8.80, 9.78 → one seed below the collapse threshold 8.

### 4.6 Decision against the pre-registered rule

```
ar p1_ta=0.1986  ar_jepa=0.1652  jepa=0.2090  ar_ctrl=0.1733
delta(ar_jepa-ar)=-3.33pp  delta(ar_ctrl-ar)=-2.52pp  delta(jepa-ar)=+1.05pp  positive_seeds=1/3
bpb ar=3.6829 ar_jepa=3.5967 delta=-0.0862
K1 collapse_kill=true K2 primary_go=false K3 bpb_guard=true K4 jepa_viable=true
VERDICT: NO-GO / KILL at this scale
```

- **K1 triggered**: the pure JEPA arm partially collapsed (PR 6.91 in seed 1234; mean 8.49 of 48).
- **K2 failed**: `ar_jepa` lost 3.33 pp on the primary metric, with only 1/3 seeds positive; the
  random-target control also lost 2.52 pp, i.e. the JEPA-specific pairing bought nothing over extra
  parameters/compute.
- **K3 passed**: the LM did not get worse (BPB −0.086).
- **K4 passed but is not a win**: the JEPA-only probe (+1.05 pp) is noisy and its representation is
  the least spread-out of the arms.

### 4.7 Post-hoc sensitivity (not part of the decision rule)

Same architecture, 4x steps (1,536) and batch 32, arms `ar`, `ar_jepa`, `jepa` only, 3 seeds
(`results-sens/`):

| arm | P1 tool+action | tool | pair R@1 | BPB | PR | min std |
|---|---|---|---|---|---|---|
| `ar` | 0.1705 | 0.3114 | 0.0117 | 4.3469 | 13.15 | 0.668 |
| `ar_jepa` | 0.2038 | 0.3538 | 0.0106 | 4.2089 | 13.13 | 0.731 |
| `jepa` | 0.2452 | 0.3510 | 0.0083 | n/a | 7.23 | 0.242 |

`ar_jepa − ar = +3.33 pp` (2/3 seeds positive); `jepa − ar = +7.48 pp`; K1 still triggered for
`jepa` (PR 7.23). The AR baseline *degraded* with 4x steps (0.1986 → 0.1705; BPB 3.68 → 4.35),
consistent with overfitting 12 epochs on 3k rows, so the sign flip is confounded and is **not**
evidence that JEPA works. It is a reason to keep the question open only at a larger, properly
regularized scale.

### 4.8 Measured / modeled / open

**Measured** (this worktree, CPU, RTX 3070 present but unused deliberately):
- 384-step run: 39-57 s wall per run when 15 runs share 16 cores; 5-arm × 3-seed matrix in 57 s;
  4x sensitivity matrix in ~3.5 min.
- Parameter counts: 48,784 (`ar`), 58,144 (`ar_jepa`/`ar_ctrl`), 45,600 (`jepa`/`jepa_nosig`).
- All metrics in §4.5-4.7.

**Modeled** (not measured):
- At 10M parameters, a JEPA auxiliary step is ~2-3x an AR step (two encoder forwards + EMA copy) and
  serving adds ~0 if the head is dropped; at 100M on the 8 GB RTX 3070, batch size would need care
  and the EMA copy doubles weight memory. These are estimates, not benchmarks.
- The 3M Rebar arm would need a hidden-state export from Rust (the earlier serving report estimates
  ~50-70 lines for a pooled-hidden ABI) before any real-arm JEPA organ can be trained.

**Open**:
- Argument-value accuracy / exact-match (the corpus has args, the prototype does not score them).
- Whether SADL-style encoder-side anti-collapse changes the outcome at 10-100M.
- Whether a JEPA organ beats the existing closed-form dense router on its actual job (coverage on
  abstentions), rather than a linear probe.
- Image and planning organs: blocked on local data/weights and on multi-step traces respectively.

## 5. What JEPA is not good for here

- **Direct byte generation**: it outputs latents; Rebar's grammar-safe byte output needs the AR head.
- **OCR / document recognition**: it is not a recognizer; the image organ would need a bridge to text.
- **Unproven language/code quality claims**: no JEPA paper measures chat, code or next-token quality
  against an LLM at matched compute; the 109M-vs-72B headline is representation alignment.
- **Guaranteed non-collapse**: SIGReg constrains 1-D marginals, not rank; SADL and the December
  impossibility paper both show the failure modes. My own `jepa` arm partially collapsed despite
  SIGReg, consistent with SADL's demand-supply critique.

## 6. Recommendation

1. **Do not adopt JEPA** as an LM replacement or as a memory organ now.
2. **Keep the organ question open only at 10-100M**, with SADL-style encoder-side anti-collapse,
   a matched random-target control, 5+ seeds, and a real retrieval/EM metric.
3. **The image encoder is usable for retrieval but not yet an organ**: the follow-up measured 0.904
   top-1 on CIFAR-10 (vs 0.254 pixels) at 249 ms/image CPU, with no image→text bridge. Do not build
   the surface until the bridge is trained and evaluated end-to-end; **do not spend on the planning
   organ** until multi-step tool traces exist.
4. **Best immediate use of this work**: the Rust harness (`research/jepa-rust/`) is a cheap,
   dependency-free way to test any latent-prediction objective against matched AR/control arms on
   real byte/tool rows, with gradient checks and a pre-registered decision rule.

## Appendix A: commands and exits

All commands run from `/data/agent-work/wt-jepa-research/research/jepa-rust` with
`TMPDIR=/data/agent-work/tmp` and `CARGO_TARGET_DIR=/data/agent-work/tmp/jepa-rust-target`.

| command | exit | output |
|---|---|---|
| `cargo build --release` | 0 | binary at `$CARGO_TARGET_DIR/release/jepa_experiment` |
| `cargo test` | 0 | 11 tests: 3 lib + 8 integration, all passed |
| 15 × `jepa_experiment --arm <arm> --seed <seed> --out results` | 0 | `results/<arm>-<seed>.tsv` |
| `jepa_experiment --aggregate results` | 0 | §4.5-4.6 tables and verdict |
| 9 × `... --steps 1536 --batch 32 --out results-sens` | 0 | `results-sens/<arm>-<seed>.tsv` |
| `jepa_experiment --aggregate results-sens` | 0 | §4.7 table |

## Appendix B: sources

Recent (≤6 months from 2026-12-21):

1. SADL, arXiv:2611.21596, https://arxiv.org/abs/2611.21596 (16 Nov 2026, v2 17 Dec 2026).
2. INTACT, arXiv:2607.26056, https://arxiv.org/abs/2607.26056 (28 Jul 2026, v2 3 Dec 2026).
3. 360°-JEPA, arXiv:2612.22573, https://arxiv.org/abs/2612.22573 (14 Dec 2026).
4. LeVJEPA scaling, arXiv:2612.06223, https://arxiv.org/abs/2612.06223 (3 Dec 2026).
5. Why JEPA and LeJEPA can fail, arXiv:2612.26987, https://arxiv.org/abs/2612.26987 (16 Dec 2026).
6. The JEPA Paradox in Language, arXiv:2607.23531, https://arxiv.org/abs/2607.23531 (26 Jul 2026).
7. Text JEPA alignment, arXiv:2610.39302, https://arxiv.org/abs/2610.39302 (29 Oct 2026);
   locally verified in `research/jepa/paper/REPORT.md`.

Older/foundational:

8. LeJEPA, arXiv:2511.08544, https://arxiv.org/abs/2511.08544 (Nov 2025).
9. LLM-JEPA, arXiv:2509.14252, https://arxiv.org/abs/2509.14252 (Sep 2025).
10. V-JEPA 2, arXiv:2506.09985, https://arxiv.org/abs/2506.09985 (Jun 2025).
11. VL-JEPA, arXiv:2512.10942, https://doi.org/10.48550/arxiv.2512.10942 (Dec 2025).
12. ByteJEPA, parameter-golf record entry (Mar 2026):
    https://github.com/openai/parameter-golf/tree/6c2c36409da820938992db8ab595cb60bd6d94ec/records/track_non_record_16mb/2026-03-30_ByteJEPA
13. Supplied video transcript (verbatim), attachment
    `pasted-20261221-132724.txt`; it is a secondary narration, not a primary source.

In-repo prior work: `research/jepa/paper/REPORT.md`, `probe/REPORT.md`, `aux/REPORT.md`,
`jepa/REPORT.md`, `contrastive/REPORT.md`, `serving/REPORT.md`, `baseline/REPORT.md`,
`redteam/REPORT.md`.
