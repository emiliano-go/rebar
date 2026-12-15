# Red team: JEPA-style learned semantic router for Rebar (agent 9, skeptic)

Date: 15/12/2026. Scope: read-only review; no repo source modified.
Note: the proposal text itself was not in my context, only the brief's summary
of it. Claims below are checked against that summary; line-number citations in
the proposal could not be checked without the pasted text.

## Verdict: PILOT only, and only if the criteria below are met. Not adopt now.

The repo's own design explicitly rejects this direction, a closed-form dense
router already covers the "semantic" slot, and the only measurable routing
misses today are typos, not semantic paraphrase gaps.

## Repo position (quotes)

- docs/architecture/limits.md:22 -- "**Routing is vocabulary, not understanding.**
  A tool with no word for your request abstains. It does not infer a tool from
  context, and it does not search a semantic space."
- docs/architecture/limits.md:20 -- "**It is small.** 3.08M parameters, 128 wide,
  8 layers, byte level. It repairs phrasing; it does not reason about the world."
- docs/architecture/router.md:3 -- "The router (`core_py/routing.py`, with
  compiled kernels in `core-rs`) is the deterministic doorman. It decides which
  tool, if any, a request names, from grammar and vocabulary in the registry.
  It never guesses past an exact tie, and it never lets tolerance mechanisms
  invent a tool that nothing named."
- organ/dense_route.py:1-15 -- "Dense tool routing - closed form, no training
  (Wall 3: coverage)... Policy (v1, augment - never replace): the doorman's
  keyword routing stays the source of truth. The dense router fires ONLY when
  keyword routing abstains with no hits at all; a top-1 above tau1 with a
  top1-top2 margin above tau2 routes the request... Everything else abstains
  exactly as before."
- docs/architecture/layers.md:8 -- Layer 2 retrieval, not routing, is where
  "optional learned-selector channels" live.

So there is no doctrine "asking for" a trained embedder. Adopting one is a
policy change (vocabulary -> learned semantic space), and the burden of proof
is a measured gain over the existing closed-form dense router.

## Claim-by-claim check against the repo

| Proposal claim | Verdict | Evidence |
|---|---|---|
| Rebar model is ~3M params vs 109M/33M in the paper | TRUE | limits.md: 3.08M params. Paper (research/jepa/paper/paper.txt:108,191): BERT-S 33M, BERT-B 109M, trained on 21.6M-900M samples on 8-16 GPUs. |
| CPU-only training and serving | MOSTLY TRUE | Serving is CPU (docs/architecture/tiers.md). training doc has a GPU path, but the shipped intent model and tier claim are CPU; paper's recipe is GPU-scale. |
| Tiny template-generated dataset | TRUE | training/intent_data.py header: corpus built from the frozen paraphrase battery's transform families (tool_system/paraphrase_battery.py) + per-canonical bases; battery texts held out by seed, eval in-distribution by family. |
| Paraphrase leakage | PARTIAL | Exact battery texts are excluded (header rule 3), but train and eval share the same transform families; only a family-split eval can prove generalization. |
| No SNIPS/BFCL data locally | FALSE | /data/nlu-benchmark/2017-06-custom-intent-engines (5.9 MB; train_/validate_ per intent) and /data/bfcl_v3 (BFCL_v3_simple.json, BFCL_v3_irrelevance.json, gold_simple.json, 496 KB) exist; runners tool_system/snips_run.py and tool_system/bfcl_run.py exist. |
| Deterministic safety gates already handle value extraction | TRUE | limits.md: "Every field is a stated value... Hard fields are never inferred." Decoder proposals replay through handle(); the decoder is only a paraphrase->canonical translator (training/intent_data.py header). |
| Routing already works with an untrained n-gram router | TRUE (but it is the fallback, not the primary) | Primary router is keyword/vocabulary + gated slips + fuzzy tiers + BM25 tie-break (router.md). organ/dense_route.py is the closed-form hashed byte-ngram router, thresholds tau1=0.22, tau2=0.045, called only when keyword routing abstains at zero hits (core_py/fallback.py:189). |
| Repo "explicitly identifies a trained embedder (self-verified pairs) as the justified next direction" in docs/ARCHITECTURE.md | TRUE FOR THE CITED OLD COMMIT, STALE NOW | cbae0496:docs/ARCHITECTURE.md L195-199 says the dense router is "closed-form hashed n-gram retrieval, calibrated but NOT integrated, 2% wrong on SNIPS's 7 intents but 38-43% wrong on BFCL's 369 near-duplicate tools at every threshold... the trained contrastive embedder (self-verified pairs as training data) is the justified path." That page is gone from the current tree. Current docs/architecture/index.md:65 records the dense router as a negative result and says "routing stays rules-first with a trained repair path instead of an embedding guess"; limits.md:22 says routing "does not search a semantic space." The proposal quotes a removed doc; the current doctrine is rules-first, and the old doc's own words are "contrastive embedder", not JEPA. |
| Dense router "is not integrated into the production path" | PARTLY FALSE | It is not used as a router, but core_py/fallback.py:187 `_v2_candidates` calls organ.dense_route to rank dense siblings for the v2 decoder prompt (used at fallback.py:328,332 when REBAR_DECODER_V2 is set). |
| BFCL 369 near-duplicate failure (38-43% wrong) | TRUE AS MEASURED (old doc), NO CURRENT RESULT FILE | The number is quoted in cbae0496:docs/ARCHITECTURE.md L195-199; no current tool_system/bfcl results JSON carries it, and the local /data/bfcl_v3 is only the simple + irrelevance split (496 KB), not the 369-tool near-duplicate set, so the claim cannot be re-verified from the repo today. |
| Intent_data citation L587-L651 for the positive-pair check | LINE NUMBERS DRIFTED | current training/intent_data.py: verify_combo is at line 321; the generator loop that selects paraphrases and verifies canonicals is lines 587-651 (matches the cited range's content, function moved). |

## Strongest reasons the proposal can fail here

1. Scale gap: 3.08M params here vs 33M/109M paper encoders trained on 21.6M-900M
   samples with 8-16 GPUs. The paper's evidence is alignment with vision
   encoders, not tool routing; no routing result transfers as a given.
2. Data gap: ~thousands of synthetic sentences with one transform grammar. A
   good-view JEPA needs diverse views of the same scene; paraphrases from one
   template family are a weak view set, and held-out-by-family eval is needed
   to show it is not memorizing the template.
3. CPU-only budget: the paper's smallest encoder (33M, 12-layer BERT) is ~10x
   the whole Rebar model; training even a small encoder on CPU conflicts with
   the 3M/CPU/small-machine tier claim (docs/architecture/tiers.md).
4. The measured gap is not semantic: all 14 remaining paraphrase misses
   (R018, R087, R088, R092, R102, R105, R129, R133, R138, R141, R146, R163,
   R165, R166) are typos/one-edit slips (bred, sepnt, luncch, sepnd, spned,
   txai, withh, scheule, schedulle, schedle, Mrco, lnuch, lunh, sppent), and
   recall is already 156/170 with precision 18/18 (tool_system/paraphrase_results.json).
   A learned semantic layer targets paraphrase, not typos; it may add zero on
   the only current misses, and can only lose precision by inventing tools.
5. Policy risk: dense_route is explicitly augment-never-replace and fires only
   with zero keyword hits. A learned router that ranks over registered tools
   would either duplicate this slot or be allowed to overrule exact keyword
   evidence, breaking "never lets tolerance invent a tool".
6. Cost: dense_route.route is already 675 us for 32 specs (embed 92 us) on
   taskset -c 13 (research/jepa/serving/measure.py). A learned encoder +
   pooling + head (torch prefill 52.8 ms for a 64-byte prompt in the same
   measurement) blows the per-turn budget unless it replaces something or is
   tiny and quantized.
7. Maintenance: tool enrollment is currently free (build_index at registration,
   no training). A trained encoder must be retrained or adapted when tools
   change; nothing in the repo's design pays that cost.

## Go / no-go criteria (all must pass)

Routing quality (frozen eval sets, CPU, taskset -c 13, seeds fixed):
- G1. Top-1 route accuracy on the 170-row paraphrase battery, evaluated on a
  split by transform family unseen in training, improves by >= 3 absolute
  points over the current router (baseline 156/170 = 91.8%) with McNemar
  p < 0.05, and no family regresses by > 1 point.
- G2. False-route rate on negatives is not worse: 0 new wrong routes on the 18
  negative battery rows, and BFCL_v3_irrelevance false-route rate <= baseline.
- G3. External: SNIPS validate route accuracy and BFCL_v3_simple route accuracy
  each not worse than baseline by more than 1 point, reported per intent/family.
- G4. Abstain preservation: on every turn the deterministic doorman refuses,
  the learned layer routes a tool no more often than the current dense router
  does (compare abstain->route count; must be <= baseline).
- G5. Leakage: 0 eval rows with >= 0.8 character n-gram Jaccard overlap with
  training text, and G1 still holds on the family-held-out split; otherwise the
  gain is leakage and is rejected.

Cost budget:
- G6. Added parameters <= 100k (<= 3% of 3.08M), or a separate artifact
  <= 2 MB f32 / <= 1 MB f16, resident RSS +<= 2 MB.
- G7. Latency: added per-turn routing p50 <= 200 us and p99 <= 500 us on
  taskset -c 13; total route must not exceed 1.5x the current dense_route
  675 us envelope.
- G8. Training: full retrain CPU-only, <= 30 min on 8 threads, <= 1 GB RAM,
  deterministic across two seeds (identical eval table within +/-0.5 point).

Governance:
- G9. The learned score is one evidence source among the existing ones; exact
  keyword/noun evidence still outranks it; safety gates, handle() replay, and
  field extraction unchanged; no new tool can be routed that is not in the
  registry.
- G10. Tool add/remove without retraining does not degrade routing (re-measure
  G1-G4 after adding one synthetic tool to the registry).

## Minimum experiment that could satisfy them

1. Freeze eval: 170 paraphrase battery (split by family), 18 negatives,
   SNIPS validate (700), BFCL_v3_simple + irrelevance (local /data copies).
2. Baselines: current router, dense_route only, current+dense_route (fixed
   tau1=0.22, tau2=0.045).
3. Train on the existing intent_data corpus a small good-view encoder
   (<=100k params, CPU, pairs = two paraphrases of one canonical; held-out
   families excluded from training) and fit a linear route head over tool
   specs embedded by the same encoder.
4. Evaluate G1-G10 and publish the per-family table plus the overlap audit.
   No integration in core_py/fallback.py or organ/dense_route.py until G1-G10
   pass.

## What could flip the verdict

- A family-held-out gain >= 3 points with no precision loss and no new false
  routes on negatives (G1-G5) would justify a pilot behind the existing
  augment-never-replace policy slot.
- Evidence that the missing 14 are semantic (not typo) failures, or a typo
  transform that semantic embeddings demonstrably handle better than the slip
  gate, would justify it on a different axis.
- Conversely, if the only gains appear on in-family paraphrases, if dense_route
  already matches it, or if the encoder exceeds the size/latency budget, reject.

## Check point

At report time (15/12/2026 ~00:56) research/jepa contained paper/REPORT.md and
serving/REPORT.md plus data/, pairs/, probe/ dirs; no REPORT.md from the data,
contrastive, pairs or probe agents existed yet. Folding in what exists:
- paper/REPORT.md confirms the theorem's assumptions (finite world, injective
  renderings, matched marginals, population optima, spectral gap, identity
  predictor) and that LeJEPA's SIGReg uniqueness is NOT proved; "no experiment
  meets the hypotheses of Section 2.1 exactly" (paper L478). So the theorem is
  not a guarantee for a 3M byte model on synthetic paraphrases.
- serving/REPORT.md measures the real cost: Rust f16 prefill 26.1 ms for a
  64-byte request, torch 31.2 ms; pooling+head ~8-15 us; hidden is 128 f32 =
  512 B. The decoder exposes logits only today; a hidden-state path is ~50-70
  lines additive (new rb_step_hidden symbol), low risk. Routing latency budget
  must therefore be judged against dense_route.route = 675 us, not against 0.
