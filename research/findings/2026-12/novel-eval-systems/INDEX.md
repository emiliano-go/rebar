# Novel evaluation/judge systems - INDEX

- **Date:** 2026-12-20
- **Thread:** evaluation, judges, calibration, answer equivalence, uncertainty and
  cascades, leakage/contamination, variance and confidence intervals, benchmark
  harnesses, scoring/canonicalization, verified measurement.
- **Inputs:** prior 2026-12 findings in `research/findings/2026-12/` (eval-continual,
  breakthrough-lme, breakthrough-bfcl, qa-retrieval-composition); Rebar readings
  EM .2511 / F1 .3445 / local judge .3532 / independent judge 51.3% / BFCL ~26.97%;
  judge variance 17 vs 26/30 on the same answers.
- **No product code was edited, pushed, or restarted. No model server was used.**

## Methods

| # | Method | One-line novel object | Status | Key measured result |
|---|---|---|---|---|
| 01 | [Conformalized Escalation Gain](01-conformalized-escalation-gain/README.md) | distribution-free lower bound on the *signed gain* of escalation, routed by its sign with a regret bound | Rust prototype + Lean | coverage near nominal (.902 mean at alpha=.1); at small alpha it escalates nothing, so its value is the certificate, not mean gain |
| 02 | [Equivalence-Class Certification](02-equivalence-class-certification/README.md) | tiered equivalence ladder with per-item certificates, abstention and false-accept risk control | Rust prototype + Lean | at alpha=.10 T0-T2 certify with 0 false accepts and 67.4% fewer judge calls than judge-only; T3 rejected at 92/92 false accepts (partial answers) |
| 03 | [Judge-Error-Aware Significance Regions](03-judge-error-aware-significance-regions/README.md) | three-way significance verdict over both the unknown paired overlap and the unknown judge error, with bottleneck attribution | Rust prototype | at judge error e=.207 every one of 200 synthetic comparisons is Undetermined; six net wins is necessary, not sufficient |
| 04 | [Reachability-Stratified Partial Identification](04-reachability-stratified-partial-identification/README.md) | sharp interval for the clean-population score under contamination, plus a certification rule for comparisons | Lean + analysis (no Rust prototype) | 15% contamination gives width .176 and certifies no 3-4 point improvement; stratification narrows to .053 under an extra assumption |

## Papers

- [papers-read.md](papers-read.md) - **505 unique papers scanned** (89 via the arXiv API,
  416 via OpenAlex), **51 read deeply** with notes; the rest screened at title/abstract.
- [synthesis.md](synthesis.md) - seven cross-paper sections (judge as instrument, panels,
  cascades, statistics, equivalence, contamination/protocol, what to build).
- Raw records: `paper_scan.jsonl`, `paper_scan_openalex.jsonl`; scripts in `scripts/`.

## Rust prototypes

- Project: `research/prototypes/eval/` (standalone cargo package `judge-eval-lab`,
  standard library only, deterministic seeds, CPU-only).
- `cargo test`: **22 tests passed, 0 failed**.
- `cargo run --release --bin bench`: all four modules; saved output in
  [benchmarks.txt](benchmarks.txt).

## Lean 4 proofs

- Project: `research/proofs/eval/` (Lean 4.37.1, core only, no Mathlib).
- `lake build`: **exit 0**.
- **15 theorems, no `sorry`, no `axiom`**: CEG regret bound (uniform 0/1 gains,
  constant 2A), geometric judge-call bound, equivalence-certificate soundness and
  monotonicity, contamination interval containment/sharpness/widening, Condorcet
  three-judge error weight at p=1/4, exact McNemar endpoints at five and six net wins.

## Honest residual

- No real LME/BFCL rows were scored: the prototypes use synthetic rows with known
  ground truth. Using saved Rebar rows would require reading them from the main
  checkout and fixing the instrument first; that was out of scope for this worktree.
- RSPI has a Lean development and a method note but no Rust binary; its numbers in
  the table come from the arithmetic reproduced in the bench-style analysis, not
  from a compiled prototype.
- The JEASR flip model is worst-case and conservative; it will under-claim
  significance, which is the safe direction for a certificate but not a tight one.
- CEG loses mean gain to a good point-gain router at small alpha. The certificate
  is real, the efficiency claim is not established.
- Judge error bounds come from Clopper-Pearson limits on a calibration sample; a
  judge calibrated on easy items makes every downstream verdict optimistic.
