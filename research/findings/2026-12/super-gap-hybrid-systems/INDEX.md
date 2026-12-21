# Super-gap hybrid systems: cross-benchmark synthesis and five bold candidates

Date 2026-12-20. Worktree `/data/agent-work/wt-super-gap-hybrid`, branch
`research/super-gap-hybrid`. CPU only; no model server, GPU, benchmark training
or scorer edit. This directory is the whole deliverable; prototypes are in
`research/prototypes/super-gap-hybrid-systems/`.

## What this pass did

It read the three super scans (decode, memory, transformers), the 34 executed
test reports they produced, and the benchmark reports behind them, then asked a
different question than any single scan: **which combinations of a
deterministic organ, a learned small model, a certificate, retrieval/planning,
a decoding constraint and state/memory have never been tried together, and
which of them could move LME or BFCL by a step rather than a tick?**

The paper base is the union of the earlier scans plus a fresh targeted harvest:

| Source | Unique arXiv ids | Deep / full-text reads |
|---|---|---|
| super-decode scan | 1,917 recorded (shared corpus) | 36 |
| super-memory scan | 591 | 38 |
| super-transformers scan | 983 | 39 |
| earlier repo notes (20 `papers-read.md` files) | 4,715 unique overall | - |
| **this pass** (`harvest_hybrid_papers.py`, 18 queries) | **453 new records, 62 already in the notes** | 18 abstracts; the full table is [papers-read.md](papers-read.md) |

So the cross-reference is over ~5,100 unique records, of which 113 were read in
full text by the super scans and 18 more at abstract level here. This pass did
not re-read the inherited full texts; it cross-read their *findings*, which is
what a synthesis needs.

## The measured landscape in one table

Only levers with an executed test are listed. "Real" means the test found a
positive, reproducible effect; "null/weak" means it did not.

| Area | Real levers (measured) | Null / weak / negative (measured) |
|---|---|---|
| LME answer formation | multi-view enabled end-to-end: EM .2660 / F1 .3538 / judge .3638 vs .2617 / .3497 / .3574; pool recall .383 vs fused .178; AAP utility +.052 [+.012,+.092] | CAG gate (.2574 vs .2617); VSR (EM +0.0000); TCEA (identical on 120 paired); CEA (5% coverage); OCM (NDCG +.0031); AAP EM (.200 vs .268); IIMT (recall -5 to -25 on LME); PCR certificate (retrieval works, certificate not yet a gain); naive answer realisation (EM .2830 -> .2681, this pass) |
| LME certificates | JAME triple separates intrinsic/extrinsic memory (gap1 +.1855 [+.0584,+.3118]); multi-view selection: chosen EM .286 < base .312, max-authority selector .167, max-support .204 | support-multiplicity tiers do not order by judge accuracy (T1 .59, T2 .74, T0 .40; this pass) |
| BFCL tool use | tolerant provenance FSM +8 args over the post-hoc gate; contract-typed binder 54/400 = 13.5% vs 6.0% baseline (this pass) | provenance-only FSM equals baseline (24/400); post-hoc gate loses 8 calls; strict FSM forces 6 asks |
| Decode | global f16 weights 3.0x/3.5x; row-packed sweeps 1.5-4.7x; CopySpec 1.12-1.23x; grammar branch tree projected 1.29x | per-band budgets 0%; prefetch -10-13%; speculation after packing 0.58x; KV compression .41-.73x; layer skip fast but destroys quality |
| Prefix / memory serving | three-clock scoped restore: 0 stale restores, 50% vs 36.1% hit rate at 6 MiB, p50 TTFT 1.44 vs 9.53 ms; outcome-credited eviction .979 vs LRU .473 value-preserved at 2000 pages (AUC .877 on the independent judge) | hit-max (LFU) value .408; shortest-first still .817; at 6000 pages every policy ties |
| Model capacity | RoPE budget 128->64 pairs: -0.54% PPL free; 6 pairs/layer -3.70% short-row; ConvByte stem -1.64% PPL | LoopReBar (within +-0.08% PPL); SGAT pool (cosine .665 vs control .842); FFN middle-heavy premise (front-loaded: L0 +2.71 vs L4 +.06); MBP speed (1.03x) |

## Five candidates

Each is a *system*, not a component: at least four of {deterministic organ,
learned model, certificate, retrieval/planning, decoding constraint,
state/memory} are load-bearing, and each is aimed at a step change.

| # | Candidate | Bench | One-line mechanism | Prototype status |
|---|---|---|---|---|
| 1 | [Witness-adjudicated multi-view answering](01-witness-adjudicated-multiview.md) | LME | Views are witnesses with premises; agreement is collapsed by shared premises, disagreement triggers discriminating evidence acquisition, the answer is rendered from a closed certificate | partial: pool/selection analysis, certificate audit, realisation measured |
| 2 | [Contract-carrying tool calls](02-contract-carrying-tool-calls.md) | BFCL | Schema compiles to a typed contract; every argument is a certified derivation (span, unit, enum, range, default) under a contract grammar; a synthetic-trained binder ranks slots | **measured: 6.0% -> 13.5% EM-equivalent args, 38.8% arg recall, oracle 38%** |
| 3 | [Two-clock counterfactual memory fabric](03-two-clock-counterfactual-memory.md) | LME + serving | One admission/eviction policy for memory records and KV pages: event/ingest/consumer clocks, taint intervals, restore-counterfactual value, deadline scheduling | not run end-to-end; both halves measured separately |
| 4 | [Elastic proof-carrying decode](04-elastic-proof-carrying-decode.md) | both | f16 weights and 16-row blocks free 3-10x bytes; the freed budget funds exact copy/grammar verification only in the uncertain band, with parity certificates | components measured, combination not |
| 5 | [Calibrated commitment with qualified answers](05-calibrated-commitment.md) | LME | Answer/qualify/ask/abstain is a risk-controlled decision over certificate levels; a qualified answer carries the alternative and the discriminating question | partial: AAP and JAME re-read, certificate audit measured |

## The three cross-cutting conclusions

(Full contradiction-to-mechanism mapping: [synthesis.md](synthesis.md).)

1. **Individual gates are the wrong unit.** Nine memory organs each moved LME by
   at most a few tenths of a point, and four of them moved it down. The one that
   moved it up (multi-view) *manufactures* candidates; it does not filter them.
   The hybrid lesson is to combine organs as a generator + adjudicator +
   commitment policy, not as a stack of filters.
2. **Support is not authority, and agreement is not independence.** The
   certificate audit inverts the expected tier order under the independent
   judge, and the provenance FSM confirms the tool-side version: a wrong
   argument is usually a perfectly grounded span. Any certificate that counts
   support without typing the derivation will be fooled.
3. **Precision, rows, speculation and eviction are substitutes inside one
   budget.** f16 and row packing both amortise weight traffic; speculation flips
   sign once packing makes the step compute-bound; outcome credit beats hit-max
   because the objective is answer preservation, not reuse. A hybrid that spends
   the same budget twice is a null no matter how many organs it names.

## Commands and exits

See [measurements.md](measurements.md) for every command, exit code, hash and
table produced in this pass, including the two negative results.

## Do this first

Run the contract binder's synthetic-trained slot ranker (candidate 2, half a
day): it is the only candidate with a measured 2.25x and a clear 38% oracle
ceiling; the hand binder is already at 38.8% argument recall, so the headroom
is in entity slots, not in the grammar. In parallel, the multi-view trace says
the selection loss (.312 base -> .286 selected, max-authority .167) is bigger
than the supply gain is worth: a premise-collapse adjudicator (candidate 1) is
the second run.
