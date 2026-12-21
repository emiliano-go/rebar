# Cycle 6: fresh ingestion, lookahead reranking, frozen-trunk head, Lean proofs

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits, no restarts. Lean 4.37.1 checked headless via CLI (no GUI window).

## 1. Fresh arXiv ingestion

6 new topic queries (reranking, contrastive small LMs, span extraction/pointer networks, cross-encoders,
candidate selection, answer selection) -> **232 new records, corpus 983 -> 1204** (`papers-read.md`
regenerated). Three deep-read this cycle:

- **2612.17062 IsoLM** - vocabulary-free output head on a frozen, ZCA-whitened contrastive manifold;
  a 4.77M model beats a 4.6x larger scratch baseline on TinyStories PPL (5.53 vs 5.60) and cuts rare-word
  PPL 1495x. The relevant lesson for Rebar is that the output manifold's *geometry* matters more than its
  parameter count - and Rebar's byte vocabulary is only 260, so the "vocabulary tax" it removes is 33k
  params, not 50-94%.
- **2612.30771 Contrastive distillation** - the contrastive gain over plain fine-tuning emerges only with
  enough data and duration, and does not transfer uniformly across student architectures; the decoder-only
  student responds passively. This is the same failure my ContrastiveSelector hit.
- **2611.38368 MGCR** - margin-gated reranking depth is never detectably better than a fixed shallow
  top-k at matched call budget; margins are a weak signal for choosing depth (shuffled-depth control).
  Directly applies to ExactSpan: no margin gating, fixed top-3.

## 2. Hypotheses, pre-registered, and run

### H1 (new mechanism): grammar-lookahead reranking rescues span selection

For each numeric BFCL slot, take the top-3 spans by CE and rescore each by `CE(span) + CE(next forced
literal | prompt+span)`, where the next literal is the next argument name or the closing brace taken from
the call structure (never the value). Pre-registered: **pass >= .55, kill < .45**.

**Result: KILL.** top-1 .392 -> **.410** (`probe_exactspan_p3.py`, exit 0). The top-3 oracle is .934, so
the information is there but this lookahead does not extract it. Combined with MGCR and the absence AUC
.6375, margin/lookahead signals are too weak at 3M.

### H2: a frozen-trunk trained scorer beats the raw CE selector

Freeze the arm, train a 16.6k-param MLP over `[span-mean h, h before span, CE]` with InfoNCE on the same
25-candidate hard sets. Pre-registered: success if held-out r@1 > raw CE and absence AUC > .64.

**Result: NEGATIVE.** head r@1 **.75** vs raw CE **.90**, r@5 1.0, mean rank 1.5, absence AUC **.05**
(inverted). `probe_selector_head.py`, exit 0. The learned head adds nothing over the model's own CE; the
raw CE selector remains the best ranking signal measured.

### H3: the throughput and gain bounds are theorems, not estimates

`research/proofs/super-transformers/02_block_and_rate.lean`, checked with
`~/.elan/bin/lean 02_block_and_rate.lean` -> **exit 0** (Lean 4.37.1, no Mathlib):

- `rate_cross`: k/(F+kH) never decreases with k (cross-multiplied).
- `rate_cross_gap`: the exact gap between consecutive cross products is F.
- `mbp_speedup_lower`: speedup(k) >= k/2 when the head costs at most 1/(k-1) of a forward.
- `block_gain_int_iff` + `block_gain_sufficient`: in Nat division `1 < B/(R+1) ↔ 2(R+1) <= B`, and that
  implies `R+1 < B`. The exact-arithmetic condition `B > R+1` is *not* decidable by Nat division alone
  (B=3, R+1=2 is the counterexample), which is a useful correction to the BlockDiffuse hand wave.

## 3. Measured / modelled / open

**Measured:** fresh corpus 1204; lookahead rerank .410 (kill); frozen-trunk head .75 r@1 / .05 AUC;
Lean 4 theorems exit 0; earlier this session: ExactSpan P1 .709, P2 .392/.934, ContrastiveSelector collapse
(.90 -> .10), CopySpec 1.12-1.23x.

**Modelled:** IsoLM's manifold geometry as a byte-head direction (Rebar's V=260 makes it a 33k-param
question, not a 50-94% one); contrastive objectives need a data/duration budget Rebar does not have.

**Open:** ExactSpan has no working selector above .41 at 3M; the top-3 oracle .934 means a better
*scoring* function, not a better candidate set, is the remaining lever. BlockDiffuse follow-up (grammar
repair cost). 16 is with the other agents.

## 4. Why this is a closed dead end, not a standby

H1 and H2 both had pre-registered kills and both were run; each closed a mechanism with a number. The
remaining selector lever is the scoring function itself, and the two cheap families (raw CE, lookahead,
trained head) are now all measured.
