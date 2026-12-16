# Verification: "Proving and Improving the Platonic Representation Hypothesis with JEPAs"

Verified against the paper's own text (arXiv:2610.39302v1, 29 Oct 2026, Balestriero & LeCun).
Local copy: `research/jepa/paper/paper.html` (downloaded 15/12/2026) and stripped text
`research/jepa/paper/paper.txt`. Line numbers below are `paper.txt` line numbers unless a section number is given.
Proposal checked: `pasted-20261215-004540.txt` (168 lines); line numbers prefixed `P:`.

## Sources

1. Paper HTML: https://arxiv.org/html/2610.39302v1 (downloaded, 1,087,275 bytes).
2. Abs page: https://arxiv.org/abs/2610.39302v1 (not separately fetched; HTML carries the abstract).
3. Code link in paper: https://github.com/galilai-group/prh-proof (not fetched/executed).
4. Proposal: `/home/eclipse/.dsh/attachments/v1/files/2f/2fa0475de49b264bfecb0b272b7b5824a79e167e42dd44c4c73b4e062709e069/pasted-20261215-004540.txt`.
5. Repo claims spot-checked in this workspace: `docs/architecture/model.md`, `organ/dense_route.py`,
   `docs/architecture/index.md`, `docs/changelog.md`.

## 1. Platonic Representation Theorem, assumptions, and the misalignment bound

### Theorem 1 (Section 2.1, paper.txt L119-L123)

> "Theorem 1: Platonic Representation Theorem Let M>=2 modalities share one positive-pair distribution,
> pi_1=...=pi_M=pi, and let the minimizers of L_pi be unique up to rotation. Then there is one embedding
> of the world h*: Z -> R^k such that every minimizer f_m* of L_m ... satisfies f_m* o g_m = Q_m h* for some
> Q_m in O(k). ... so any two modalities agree up to the single rotation Q_m Q_m'^T."

Assumptions explicitly stated (L121, Section 2.1):
- finite world Z with p(z)>0; M>=2 modalities; injective rendering x=g_m(z) per modality;
- shared positive-pair distribution with equal marginals (pi_1 = ... = pi_M) over *world states*;
- population optima (not finite-sample);
- minimizers unique up to rotation. This is proved only for a spectral JEPA with second-order
  anti-collapse (whitening, Proposition 1) **under a spectral gap** mu_k > mu_{k+1};
- the predictor is the identity (no learned predictor; JEPAs used as world models are explicitly outside
  the analysis); losses and anti-collapse term rotation-invariant;
- L124 (crucial caveat): "LeJEPA's SIGReg target is rotation invariant and has the same second moments;
  Section 2.1 does not cover uniqueness under its full-distribution constraint, which we leave as an
  assumption."
- L478 (Known limitations): "Our theorems are population statements over a finite world with injective
  renderings and matched marginals; real modalities are lossy ... Uniqueness up to rotation is proved for
  second-order anti-collapse, not for LeJEPA's full-distribution constraint ... Section 2.2 is proved for
  spectral solutions only, and no experiment meets the hypotheses of Section 2.1 exactly, since our runs
  use LeJEPA and the image side mostly uses crops as positives."

### "Good views" (Section 2.3, L140-L142)

> "Call a JEPA good-view when its positives are two observations of world states that the world itself
> relates, e.g., two photographs or two descriptions of one scene, and bad-view when they are corruptions
> of a single observation, e.g., two crops of one photograph or two maskings of one sentence."

The theorem section also notes injective rendering cannot express this distinction (a state has many
observations each carrying an independent "nuisance" of its modality); good views share only the scene,
bad views share the nuisance. The image side of the paper is mostly bad-view (crops); DINOv2 is called
a bad-view JEPA (L142).

### Misalignment bound when positives differ (Theorem 2, Section 2.2, L127-L132)

> "Theorem 2: Kernel Mismatch Bounds Misalignment Let pi_1, pi_2 share the marginal p, let Phi_1, Phi_2 be
> their spectral embeddings ... and let delta = mu_k - mu_{k+1} > 0 be the eigengap of K_pi2. Then
>   min_{Q in O(k)} ( E_p ||Phi_1(z) - Q Phi_2(z)||^2 )^{1/2}
>     <= (2 sqrt(2) / delta) * min( sqrt(k) ||K_pi1 - K_pi2||_2 , ||K_pi1 - K_pi2||_F )."

So the bound is a *kernel mismatch / spectral gap* bound for spectral embeddings: no gap, no bound.
Empirical check (L132): 300 random finite worlds, error below bound in all, at most 18% of it.
L131: "directions separated from the rest of the spectrum by large gaps are protected, while directions
near the end of the spectrum need not align at all." Theorem 3 (L146) adds the nuisance cost: any
direction spent on a modality's nuisance is lost for alignment.

### Next-token prediction as a bad-view JEPA (Section 2.4, L180-L187)

> "In words, next-token prediction is a JEPA whose positives are a prefix and its continuation, and whose
> anti-collapse term is the log-partition."
> "Crucially, (i) tells us what next-token prediction's positives are: a prefix and its continuation
> inside one document. Its kernel therefore relates texts through shared wording, like masked-span JEPAs,
> and not through shared world states. Heuristically, Section 2.3 then applies to it: a prefix and its
> continuation share their document's nuisance (its author's wording and style), so next-token prediction
> should spend directions on that nuisance and align with vision worse than a good-view JEPA."
> "Section 2.3 assumes one encoder and a kernel on one space, so this is a prediction to test rather
> than a corollary"

The paper's formal part (iii) shows minimizers of NTP are identified only up to an invertible linear map,
not a rotation; the mapping to bad views is explicitly heuristic, not a theorem.

## 2. The 42x sample-efficiency claim (Section 4.2, L342-L343; Figure 1, L100)

Exact setup as written:

> "With the same 109M encoder and texts from the same corpus, the good-view JEPA reaches .109 on WIT after
> 21.6M training samples (the texts of 2.16M images), the alignment that next-token prediction reaches
> after 900M samples (.111, the texts of 940M images; we scored no earlier next-token checkpoint), and a
> higher Flickr R@1 (.388 against .335); each run uses the recipe of its scale (learning rate and batch
> 256 against and 2,048). That is 42 times fewer samples, 14 times fewer text tokens since a good-view
> sample reads three texts, and 435 times fewer unique images (Figure 1, right)."

What the experiment is:
- Both models: BERT-B, 109M parameters, trained from scratch on the *same corpus* (Recap-DataComp web
  image texts: alt-text + two LLaVA recaptions per image).
- Good-view model: 21.6M training samples (~2.16M images x 3 texts/view pairs); NTP model: 900M samples
  (940M images).
- Metric: WIT-1024 mutual 10-NN alignment of the text encoder with frozen DINOv2 ViT-B (PRH protocol:
  layer features, 0.95-quantile clipping, normalization, mutual 10-NN, max over layer pairs; Appendix B
  L990). Secondary: Flickr R@1 through one Procrustes rotation fitted on 30k pairs.
- Figure 1 caption: means of three seeds, one for the 109M bad-view JEPA; 42x = 900M/21.6M; "14 times
  fewer text tokens" because one good-view sample reads three texts.

What it does NOT show:
- It is not a task-accuracy comparison. "Alignment" means mutual nearest-neighbour overlap with DINOv2
  embeddings, not routing, classification, captioning, or command accuracy.
- It is not a sample-matched scaling curve: the text says "we scored no earlier next-token checkpoint",
  and the two runs use different recipes (lr, batch 256 vs 2,048). At matched 21.6M samples the paper
  reports .108 (good-view, 33M) vs .071 (NTP, 33M) (L343); the 42x ratio compares one good point to one
  NTP point.
- It is not 42x fewer tokens (14x) nor 42x less compute or wall-clock.
- The web-text views come from an image captioner: "Two of each Recap-DataComp image's three texts are
  written by an image captioner, so its good views carry information distilled from image-text training"
  (L478, L1094). Without any captioner (alt-text + text-only paraphrase), WIT is .060 vs .107 with
  recaptions (L1094), and paper says comparisons with LMs/CLIP at scale "rely on these texts".
- It does not establish a law beyond this recipe/data: L409 "it is an empirical summary of one recipe,
  not a consequence of Section 2.3"; exponents poorly identified; fails at 320M samples for good views.
- The theory assumes matched marginals and population optima; the 42x number is finite-sample empirical.

## 3. Encoders, training recipe, gradient clipping, collapse

Text encoders (Section 3 L191; Appendix B L983):
- 12-layer BERT, width 384, 6 heads, MLP 1536, BERT-base-uncased tokenizer, max length 64, trained from
  scratch, CLS token used for JEPAs.
- Sizes: "BERT-S below, with BERT-T, -B and -L of 11M, 109M and 335M parameters for scaling" (L191).
  So 33M is the default Flickr encoder (BERT-S); the smallest is 11M; the headline 109M text JEPA is
  BERT-B, and 335M BERT-L appears only for Flickr/COCO (and collapses on web text, L1163).
- The 42x comparison and the "beats 72B LMs" claim use BERT-B (109M), not the 33M BERT-S. The 33M encoder
  is the one used for the web-text scaling sweep L341 (reaches .125 at 50M images) and the 33M matched
  point at L343.

Views (Section 3 L191; Appendix B L983):
- Good-view text JEPA: 8 views per caption, each drawn from a *different caption of the same image*,
  trimmed to a contiguous span of 50-100% (global) or 15-50% (local), with 15% of kept tokens replaced
  by [MASK].
- Bad-view JEPA: 8 views of *one* caption, each trimmed to a random contiguous span, 15% masked.
- NTP baseline: the same BERT made causal, tied softmax head, one caption per image per epoch; control
  with pairs of captions of the same image.
- Image encoder: ViT-S/16, 2 global + 6 local crops per image (Flickr); CLS embedding.

Objective (Section 3 L191; Appendix B L980; Section 2.1 L116):
- LeJEPA objective: invariance loss to the mean of two global views + SIGReg (with lambda; SIGReg with
  1024 slices, projector with batch normalization; "Everything is built on stable-pretraining: its LeJEPA
  class"). SIGReg "pushes the embeddings toward an isotropic Gaussian, in expectation over its
  directions". The paper does **not** derive a closed-form proof of uniqueness for SIGReg; it leaves it as
  an assumption (L124).
- No supervised contrastive objective is run anywhere in the paper. The comparisons are good-view JEPA vs
  bad-view JEPA vs NTP (causal LM) on identical data/encoder.

Optimizer and schedule (Section 3 L195; Appendix B L986):
- AdamW, 10 epochs linear warmup + cosine decay, weight decay 0.05, batch 256, bf16, 200 epochs, seeds
  0,1,2 for Flickr. Longer/larger text runs (BERT-B on Flickr, Flickr+COCO, all Recap runs) use a lower
  learning rate with gradient clipping at 1.0 and one seed unless stated. 1 GPU per run (8 for
  ImageNet/ViT-B image JEPAs and 940M-image BERT-B; 16 for its first seed).

Gradient clipping and collapse (Section 3 L232; Appendix B L1163-L1164; Table 8):
> "Without gradient clipping, 3 of the 36 runs with the default SIGReg weight collapse abruptly between
> epochs 20 and 60 of 200 (two of three seeds with 2 + 2 views, one with mask 30%), and so does every
> other SIGReg weight we tried. With clipping, 2 + 2 views trains for all three seeds (.262) and so do
> [lambda variants], while a larger learning rate and [one lambda] still collapse; none of our longer
> runs, all trained with clipping and a lower learning rate, collapses."
- Outside the sweep: four more runs collapsed (default recipe at 1,000 epochs, first web-text runs at
  high lr, BERT-L on web text twice even with clipping, by epochs 3-7) (L1163).
- One clipped BERT-L run "does not collapse but is partly degenerate (effective rank 33 of 384)" (L1163).
- Recommendation (L232): "views drawn from different observations of the same world state, each trimmed
  (cropped, for images) and lightly masked, trained with gradient clipping".

Other stability/results: trimming matters most (whole captions lose a quarter of alignment, .185 vs .246);
masking, number of views, batch size, width, schedule move mean by at most .016 (L232). SIGReg effective
weight scales with embeddings seen, so batch and view count change effective lambda (Table 8 caption).

## 4. Proposal vs paper, line by line

(P = pasted proposal file; paragraph/line numbers; paper refs in parentheses.)

| P line | Claim | Verdict |
|---|---|---|
| 1 | "the current repository already identifies a learned embedding model as a missing piece" | Not supported by repo docs checked. `docs/architecture/index.md:65` says the dense router experiment is a negative result and "routing stays rules-first with a trained repair path instead of an embedding guess"; `organ/dense_route.py:2-4` says "closed form, no training". I did not find a doc recommending a trained embedder with self-verified pairs. |
| 13 | 3.08M-parameter byte-level Transformer, 260-symbol vocab, 8 layers, width 128, 128-byte window, next-byte CE | Correct per `docs/architecture/model.md` (3,079,826 params; 260 ids; width 128; window 128). |
| 31 | dense router uses hashed byte n-grams, not a trained semantic encoder | Correct (`organ/dense_route.py:3-4`). |
| 34 | "documentation explicitly identifies a trained embedder, using self-verified pairs, as the justified next direction" | Not found in docs; contradicted by index.md:65 above. Overstated/unsupported as written. |
| 76 | Paper shows different captions of same image beat masked/corrupted one caption; "42x sample-efficiency advantage for representation alignment"; "not demonstrated improvement on Rebar's command-repair task" | Correct and properly qualified. Paper: L343, L232; 42x is alignment (mutual 10-NN with DINOv2 on WIT) not task accuracy. |
| 125 | "invariance loss between independently selected views, plus SIGReg ... invariance-to-mean-of-views term and SIGReg ... gradient clipping is important: some runs collapsed without it" | Correct. Nuance omitted: clipping is necessary but not sufficient (larger lr and BERT-L still collapsed, L232/L1163); SIGReg uniqueness is an assumption in the paper (L124). |
| 165 | "headline experiments use substantially larger text encoders (its small text model is a 33M-parameter, 12-layer BERT), so gains cannot be assumed to transfer to Rebar's 3M byte model" | Directionally right, but the size statement is off: the paper's encoders are BERT-T 11M, BERT-S 33M (384 wide, 12 layers), BERT-B 109M, BERT-L 335M (L191). The 42x and 109M-vs-72B headlines use BERT-B 109M; 33M is the default Flickr/sweep encoder. So "small text model is 33M" both overstates the smallest and understates the headline model. |
| 131-150 | Three-arm experiment (CE / CE+JEPA aux / CE+supervised contrastive); routing top-1, recall@k, false-route, abstention, SNIPS/BFCL, value preservation, latency/memory; split by paraphrase family | Sensible, but the paper never tests supervised contrastive, never does routing or supervised classification, and never splits by paraphrase family; this is a proposal design, not a paper finding. |

Additional things the proposal does not mention that limit transfer:
- The theory is for JEPA encoders with *shared cross-modal positive pairs*; the paper's own theorem
  requires a shared positive-pair distribution over world states. Rebar's routing is single-modality and
  supervised (tool labels), so the theorem does not directly apply.
- The paper's "good views" are trimmed spans of captions from different observations; using independently
  worded paraphrase templates of one operation is analogous but not tested by the paper.
- All experiments use English text at >=64-token captions, BERT encoders 11M-335M, alignment with a
  frozen DINOv2 vision encoder; no byte-level model, no 3M parameters, no command routing.
- No earlier NTP checkpoint was scored (L343), so the 42x ratio rests on one point; recipes differ.

## 5. Does the evidence transfer to a 3M-parameter byte-level model doing short command routing?

Short answer: the *idea* (train a representation with good-view positives so paraphrases of one
operation cluster) is plausible and cheap to test, but the paper's evidence does not establish it for
Rebar. The theorem is about identifiability/alignment of separately trained cross-modal encoders at
population optima; the 42x is an alignment metric against DINOv2 with a 109M BERT on caption data with
captioner-distilled texts. Nothing in the paper measures routing, supervised classification, byte-level
models, 3M-parameter capacity, or short commands. The paper's own limitations say no experiment meets the
theorem's hypotheses and the scaling law is an empirical summary of one recipe (L478, L409).

What is the minimum experiment that tests it:
1. Same 3M byte encoder, same training data, same data split, three arms: (a) current next-byte CE;
   (b) CE + JEPA auxiliary head (pooled hidden -> projection head, two independently sampled paraphrase
   views of the same operation, invariance loss to the mean of views + SIGReg, gradient clipping, report
   effective rank / collapse); (c) CE + supervised contrastive on the operation label. Keep decoder and
   copy gates frozen.
2. Split validation by paraphrase family (as the proposal says), and for sample-efficiency run a
   data-fraction curve (e.g. 10/25/50/100%) to see if the aux objective shifts the curve like the paper's
   alignment curves; otherwise "42x" cannot be claimed.
3. Metrics: routing top-1 and recall@k on held-out paraphrase families; false-route and abstention
   precision/recall; tool-action accuracy on BFCL/SNIPS; exact value preservation/regression on the frozen
   precision batteries; CPU latency and RSS of the pooled-embedding + projection-head path in Rust (the
   proposal correctly notes the Rust decoder path must expose the pooled representation, otherwise the
   training signal is never used at serving).
4. Collapse/stability report: effective rank and eval metrics over epochs, with and without clipping, to
   check the paper's failure mode at small width (width 128 vs BERT's 384/768).
5. Success criterion before adoption: arm (b) beats both (a) and (c) on held-out paraphrase-family
   routing top-1/recall without regressing exact-value or existing batteries, and the gain survives
   seed variance and the data-fraction curve.

## Decision-relevant summary (10 lines)

1. Theorem 1 is real but narrow: population optima, injective renderings, shared positive-pair
   distribution across modalities, uniqueness up to rotation; SIGReg uniqueness is left as an assumption.
2. Misalignment when positives differ is bounded by kernel mismatch / spectral gap (Theorem 2); no gap,
   no bound; the NTP-as-bad-view argument is explicitly heuristic, not a theorem.
3. "Good views" = two observations of the same world state (two captions of one image, two frames of a
   clip); bad views = two corruptions of one observation (two maskings of one caption, two crops of one
   photo). NTP's positives are a prefix and continuation within one document.
4. The 42x number: same 109M BERT-B, same Recap-DataComp texts; good-view reaches WIT mutual-10-NN
   alignment with DINOv2 ViT-B of .109 after 21.6M samples vs NTP .111 after 900M; 14x fewer tokens,
   435x fewer unique images; different lr/batch; no earlier NTP checkpoint scored.
5. It measures representation alignment to a frozen vision encoder, not task accuracy, not routing, not
   classification; and the web-text views contain image-captioner-distilled information (caveat L478).
6. Encoders: BERT-T 11M, BERT-S 33M (384 wide, 12 layers), BERT-B 109M, BERT-L 335M. The headline 42x and
   109M-vs-72B claims use BERT-B 109M; 33M is the default Flickr/sweep model.
7. Recipe: LeJEPA objective (mean-of-views invariance + SIGReg with 1024 slices, BN projector), AdamW,
   warmup+cosine, wd 0.05, bf16, batch 256, 200 epochs, seeds 0-2; longer/larger runs lower lr + clipping
   1.0, one seed.
8. Collapse: 3 of 36 default runs collapse without clipping; clipping prevents most but not all (larger
   lr and BERT-L still collapsed; one clipped BERT-L run degenerated to effective rank 33/384). Trimming
   views matters most.
9. Proposal is mostly accurate on the paper and appropriately cautious on transfer, but (i) "docs identify
   a trained embedder as the justified next direction" is not supported (docs say dense router negative
   result, rules-first instead of an embedding guess), and (ii) "small text model is 33M" should be
   "11M smallest, 33M default, 109M headline". Its three-arm design is not in the paper.
10. Transfer to 3M byte model routing is untested by the paper; minimum test: 3 arms (CE, CE+JEPA,
   CE+contrastive) on the same 3M encoder, paraphrase-family split, data-fraction curve, routing
   top-1/recall@k/false-route/abstention, value preservation, BFCL/SNIPS, RSS/latency, collapse check.
