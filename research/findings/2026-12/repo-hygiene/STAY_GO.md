# Repo hygiene and stay/go audit

Date 21/12/2026. Worktree `/data/agent-work/wt-repo-hygiene`, branch
`repo-hygiene/2026-12-21`, based on `master` `0e3838c2`.
The main checkout `/home/eclipse/Documents/GitHub/rebar` was inspected
read-only; nothing in it was deleted or moved by this audit. The cleanup is an
exact script in this directory, `cleanup.sh`, dry-run by default.
The repository is shared and active: `master` advanced from `0e3838c2` to
`ffd1a1a3` (two research commits) while this audit ran, so branch, worktree and
file counts are a snapshot.

## Method and coverage

- **Flags.** All 402 `REBAR_*` variables in `docs/reference/env.md` were
  triaged by reading their documented default and their read site. 35 have no
  reader in this checkout; each was checked against the sibling `rebar-mcp`
  package (the other half of the documented surface), leaving exactly one
  documented-but-unread variable (`REBAR_EVENT_PROFILE`). The 31
  product-relevant default-off or opt-in rows are below.
- **Docs cross-check.** `docs/architecture/{decoder,organ-retrieval,reasoning,
  memory,training,rust-boundary,fusion-defaults,tiers}.md` were read against
  the code defaults. Three mismatches are recorded (Rust organ wiring, the
  decoder page's "opt-in" summary, and one documented-but-unread switch).
- **Research.** 1,066 finding files under `research/findings/2026-12` were
  sampled through their `INDEX.md` status text; every item named in the brief
  (pointer-copy memory, serving composition, grammar/frontier, real-arm
  probes) was opened and traced to code. This is a status audit, not a
  re-measurement.
- **Hygiene.** `git status`, `git branch`, `git worktree list`, sizes and
  references were checked; every root scratch file was checked for a fixed-
  string reference in tracked source and for a live PID before a decision.
- Claims below are marked **[measured]**, **[modeled]** or **[open]**.

## Verdict summary

| Bucket | Stay | Remove / kill | Promote |
|---|---|---|---|
| Product flags and modes | 27 | 2 (`REBAR_EVENT_PROFILE`, abstain tools gate) | 2 (`REBAR_SERVE_BATCH`, Rust-organ wiring) |
| Research artifacts | 8 | 5 | 1 |
| Hygiene | keep 148 MB of research results | 7 root scratch files, 37 MB build dir, 294 merged branches, 340 merged+clean worktrees | - |

## 1. Feature flags and modes

Legend: **stay-on** = default-on, **stay-opt-in** = keep off by default,
**promote** = measured win, change the default, **remove** = delete the switch.

| Item | Default | Wired at | Evidence | Decision | Risk | Effort |
|---|---|---|---|---|---|---|
| `REBAR_SERVE_BATCH` multi-row serving | `0` | `organ/decoder_decode.py:454,466` | **[measured]** Super-decode 18: 384 -> 2,680 rows/s at cap 64 (7.0x), p99 13.96 s -> 1.91 s, 0 argmax flips in 2,048, API `decode_many` 20.5 -> 39.9 req/s. The implementation branch (`impl/serving-unified-rows`, `53a4337c`) is merged. | **promote**: opt-in today, flip to default-on in server mode after one API-level A/B | Hook covers only `decode_many` and the base-checkpoint path; a refusal falls back to serial; 2,680 rows/s is just under the 3,000 bar | 2-3 days |
| `REBAR_ORGAN_RS` Rust organ in the consumer | unset | `organ/consumer/rust_organ.py:231-233`, `attach_to_ctx:1022` | **[measured]** `organ-rs` is the only retrieval path and abstains without an attached organ. `docs/architecture/organ-retrieval.md` describes it as the serving path, but nothing in this checkout sets the variable or the archive outside tests. | **promote** (or document): enable by default when the organ binary exists | A fresh process without it returns no retrieval; the docs currently hide that | 1 day |
| `REBAR_MULTIVIEW` multi-view answers | `0` | `organ/consumer/consumer_extract.py:380`, `organ/consumer/multiview.py:88` | **[modeled]** Motivation is measured: fused-pool recall 17.8% on the saved LME run. No paired end-to-end EM/F1 number is recorded in the module. "Default off while the measurement is fresh." | **stay-opt-in** | Several views per turn cost decodes; selection can replace a correct answer | 1-2 weeks to a paired LME run |
| `REBAR_MULTIHOP` retrieval repair | unset | `organ/consumer/multihop.py:83`, `consumer_text.py` (`ranked_spans`) | **[modeled]** Bounded, non-destructive append (<= 6 KiB), never evicts the production package; any failure falls back to the exact production call. No end-to-end number recorded. | **stay-opt-in** | Extra queries per turn; aspect rules are heuristic | 3-5 days to measure |
| `REBAR_ANSWER_ARB` answer arbitration | `off` | `organ/consumer/answer_select.py:73`, `consumer_extract.py:519-527` | **[open]** `shadow` exists precisely to collect the ledger without changing answers; no recorded end-to-end win. `on` may replace a weak answer with a later typed state. | **stay-opt-in** (shadow only) | `on` can override a correct first-plausible answer | 2-3 days |
| `REBAR_VERIFIER`, `REBAR_STEP_CONTROLLER` | `0`, unset | `organ/consumer/verifier.py:26`, `organ/consumer/step_controller.py:76` | **[measured]** The symbolic verifier is a checker, not a generator; the answer-retry leg is recorded as measured null in `env.md` (`REBAR_STEP_CONTROLLER_RETRY_ANSWER`). | **stay-opt-in** | Extra checks per turn; repair can loop without the bound | 2-3 days |
| `REBAR_LATENT_CONTEXT` latent mounts | unset | `organ/latent_context.py:60` | **[measured]** Direct latent ops default to `choice_order`; `latest`/`earliest`/`span_days` measured worse and stay out unless named. | **stay-opt-in** | Mount can short-circuit the ordinary answer path below the 0.9 confidence floor | 1 week to expand ops with evidence |
| `REBAR_PREFIX_CACHE_DIR` prefix snapshots | off | `organ/decoder.py`, `organ/decoder_decode.py:49` | **[modeled]** Super-decode prefix-admission sim: 527/1,013/1,151 tok/s vs 275 no-cache, tenant cap -11%, over-reserving KV collapses to no-cache. Parity is gated by `tool_system/prefix_cache_test.py`. | **stay-opt-in** (server deployments) | Tenant-namespaced pages; a corrupt page is a counted miss, but disk cap and hit rate are unmeasured in the real loop | 3-5 days |
| `REBAR_ABSTAIN_ORGAN` answer veto | unset | `organ/abstain_organ.py` | **[measured]** Frozen deterministic policy, can only withhold, never rewrite; no state across calls. | **stay-opt-in** | A veto can hide a correct answer; debug dump is the only trace | 1-2 days |
| `REBAR_ABSTAIN_ORGAN_TOOLS` tool-call gate | unset | `organ/abstain_organ.py` | **[measured]** `env.md` says measured harmful for simple BFCL. | **remove** the tools gate (keep the answer veto) | Leaving it invites a regression | 0.5 day |
| `REBAR_EVENT_PROFILE` Rust stance claims | unset | `tool_system/docs_env.py:329` only | **[measured]** Off because the extra items measured worse on LongMemEval preference questions. No code in `rebar` or `rebar-mcp` reads it. | **remove** the documented switch; keep the finding | Dead documentation that implies a feature exists | 0.5 day |
| `REBAR_FUSED_CORE` fused-core modes | unset (`DEFAULT_MODES = ()`) | `organ/fused_core_bundle.py:11-19`; the bundle runs in `core_py/fallback.py:407,523` | **[measured]** The learned adapter was rejected (LME fused tool .172 accuracy, every arm equal or worse); the deterministic prior remains. Every mode is opt-in, so the shipped path is unchanged. | **stay-opt-in** | No mode is on by default; the eval harness is the only thing that turns them all on | 0.5 day |
| `REBAR_ORGAN_MODEL_FUSION` | `spans` | `organ/fusion.py` | **[measured]** Held-out 96: off 46/85 recall, 10/11 precision, Brier .388; `spans` 50/85, 11/11, .341; `budget`/`veto`/`route` .388; `score` .415 at 2-3x cost; `consistency` .531. | **stay-on** for `spans`; **remove** `score` and `consistency` from the selectable set | The losers cost extra decodes and select worse | 1 day |
| `REBAR_CONSTRAIN_TAIL` tail grammar | `0` | `organ/decoder_meta.py:468`, `organ/decoder_ckpt.py:342` | **[open]** Trace-arm tail only; no product measurement recorded. | **stay-opt-in** | Grammar/DFA construction cost per decode | 1 week |
| `REBAR_CONSTRAIN_SAMPLE` sampling grammar | `0` | `organ/decoder_decode.py:174` | **[open]** Vote path stays unconstrained by default. | **stay-opt-in** | Masked sampling changes the vote distribution | 1 week |
| `REBAR_SPAN_INDEX` source-span index | unset | `organ/decoder_meta.py:466`, `organ/decoder_ckpt.py:371` | **[open]** Only active with supplied source spans. | **stay-opt-in** | None measured | 3 days |
| `REBAR_NARRATE` decoder trace | `0` | `organ/decoder_rust.py:87` | **[measured]** Diagnostic only, no answer effect. | **stay-opt-in** | None | - |
| `REBAR_COVERAGE_FIRST` evidence modes | unset | `organ/consumer/coverage_first.py:39` | **[open]** `off` reproduces the old line exactly; `order`/`evidence`/`merge`/`all` are not paired in this audit. | **stay-opt-in** | Context budget reshuffling can drop a relevant turn | 3-5 days |
| `REBAR_ENGRAM_ENABLE` engram sidecar | unset | `organ/consumer/engram_sidecar.py` | **[open]** Document-ranking sidecar beside BM25; no measured win recorded. | **stay-opt-in**; remove the code if no measurement lands next cycle | Cache state under `.cache/engram`; ranking can regress | 1 week |
| `REBAR_SEMANTIC_FALLBACK` learned route | unset | `core_py/handle_exec_parts/route.py` | **[measured]** Never overrides a deterministic route; gate tests are in `semantic_fallback_test.py`. | **stay-opt-in** | A wrong fallback route on an abstention | 2 days |
| `REBAR_SEMANTIC_AUTOROUTE` background retrain | unset | `organ/semantic_runtime.py`, `core_py/registry_api.py` | **[measured]** Gated retrain; a failed gate keeps the artifact byte-identical (`docs/start-here/learns-at-runtime.md`). | **stay-opt-in** | Background work and a new artifact; gate is the guard | 2 days |
| `REBAR_REASON`, `REBAR_REASON_SAMPLES` | unset, `0` | `tools/learn_cmd_reason.py` (rebar-mcp) | **[open]** Requires a trace arm and `REBAR_CONSTRAIN=0`; self-consistency is sampling-only. | **stay-opt-in** (research arm) | Needs a checkpoint the default install does not have | 1 week |
| `REBAR_BFCL_PLAN_STATE` | `0` | `tool_system/bfcl_official.py` | **[open]** Benchmark-only clause decomposition. | **stay-opt-in** | None in product | - |
| `REBAR_LME_DECODER` | unset | `tool_system/longmemeval_run.py`, `qa_bench.py` | **[measured]** Benchmark-only; the LME harness otherwise pins `REBAR_DECODER=0`. | **stay-opt-in** | Confounds LME with the decode path if flipped silently | - |
| `REBAR_PAIRS`, `REBAR_SLOT` | unset | `tool_system/pair_scorer.py`, `tool_system/slot_extractor.py` | **[measured]** Inert without the external checkpoints under `/data/ornith-byte`. | **stay**; document the checkpoint dependency | A missing path is silently inert | 0.5 day |
| `REBAR_WORKFLOW` workflow layer | unset | `rebar_mcp_server/server_tools.py` (rebar-mcp, not this checkout) | **[open]** Cannot be audited from this checkout; the sibling package reads it. | **stay** (external package) | Cross-repo drift | - |
| `REBAR_MCP_TOOLS` harness tools | unset | `tool_system/api_mcp_turn.py` | **[measured]** Deliberately off: "a 3M router over a foreign catalogue is a different product" (`docs/setup/harness-integration.md`). | **stay-opt-in** | None | - |
| `REBAR_LOCAL_AUTH` passwordless login | unset | `tool_system/api_post.py` | **[measured]** Loopback-only, opt-in. | **stay-opt-in** | Auth surface if exposed off-loopback | - |
| `REBAR_RS_F16` f16 weights | unset | `organ/decoder_ckpt.py` | **[measured]** 2.45x at one thread, but 0.76x at 64 rows (Super-decode 18). | **stay-opt-in**; never default at high rows | Quality/latency trade flips with row count | 2 days |
| Speculative verification (`step_all` + rollback) | not a flag | `decoder-rs`, `docs/architecture/decoder.md:50` | **[measured]** Parity-identical, but prompt-lookup acceptance was too low on repair shapes. | **stay** as substrate; remove only if the substrate stops being used | Dead code in the decoder | 1 day |
| Fusion `compose` arm | optional | `organ/fused_answer.py`, `docs/architecture/fusion-defaults.md` | **[measured]** +.0015 F1, +.0021 judge, no EM change; held-out identical. | **stay-opt-in** | Small extra decode cost | - |

### Docs/code mismatches found

1. `docs/architecture/organ-retrieval.md` says Rust retrieval is *the* serving
   path, while `REBAR_ORGAN_RS`/`REBAR_ORGAN_RS_ARCHIVE` is the switch that
   attaches it and no deployment file sets it. Either default it on or say it
   is required in setup.
2. `docs/architecture/decoder.md` lists prefix snapshots and forced-run
   batching as "both off by default"; forced runs are honoured automatically
   for greedy constrained decode (no switch), so the sentence overstates the
   opt-in. Fix the prose, not the code.
3. `REBAR_EVENT_PROFILE` is documented in `env.md` but read by nothing.

## 2. Research artifacts

| Artifact | Status | Measured result | Decision | Risk / effort |
|---|---|---|---|---|
| Pointer-copy n-gram memory (`research/realarm-transfer/REPORT.md`) | **[measured]** real 3M arm, replicated | TEST EM 59.2% -> 71.8% (n=500), REST 55.8% -> 69.2% (n=878), 73.4% at k=2; BPB unchanged; OOV EM stays 0% and wrong-valid 41.3% -> 45.0% | **stay research; go to an opt-in intent-decoder pilot** | Does not fix OOV and slightly raises wrong-valid; needs a product hook and a paired end-to-end run. 1-2 weeks |
| Count-prior injection (`research/realarm-transfer/REPORT.md`) | **[measured]** negative | Dev EM 34% vs 59% baseline; BPB .294 vs .135 | **kill** (archive the result) | None; do not retry without a new mechanism |
| Rebar-Memory-100M POC (`research/prototypes/memory-100m/`) | **[measured]** negative at CPU scale | 307k tokens: val bpb 4.68 (channel gate), 4.47 (scalar gate) vs 3.09 dense | **archive**; no product integration | The 100M configuration is modeled, not trained |
| Set-pointer cardinality (`research/findings/2026-12/super-memory/20-set-pointer-cardinality.md`) | **VOID** by its own control | Permuted entity words: set F1 .8753 vs .8601, count exact .76 vs .72, so the head is not binding identity | **kill** | Do not use the .8978 result as evidence |
| Pointer-program decoder (`super-memory/17-pointer-program-decoder.md`) | **[modeled]** proposal | Pointer head 93.97% top-1 / 99.8% top-5 for copied spans on frozen states (cited from Super-transformers pass2/09); no end-to-end run | **stay research**; no product wiring | Needs a decoder experiment, not a flag. High effort |
| Multi-row serving (`super-decode/18-unified-row-stream-serving.md`) | **[measured]** and merged | 7.0x rows/s, p99 7.3x better | **go** (see `REBAR_SERVE_BATCH` above) | Already productized behind the flag |
| Branch-tree grammar verify (`super-decode/04-branch-tree-grammar-verify.md`) | **[modeled]** proposal | Conditional 1.3-2.0x; frontier statistics not measured on the real checkpoint | **stay research**; do not integrate yet | KV rollback and mask cost; high effort |
| Integer-dot L2 decode (`research/testing/decode/RESULTS.md`) | **[measured]** closed by kill criterion | L2 bar passes; 0.76x the shipped GEMM path at one thread | **archive**; direction closed | None |
| Ternary-QAT sweep outputs at the repo root (`mtp-*.json`, `lr-*.json`, ...) | **[measured]** raw results | Written by `research/prototypes/super-decode/ternary-qat/*.py` and referenced by the Super-decode `INDEX.md` | **stay**; move under `research/prototypes/super-decode/ternary-qat/results/` | They are evidence, not scratch. 1 hour |
| `research/jepa-rust/target/` | generated build directory | 37 MB, no references | **remove** and add to `.gitignore` | None |
| Rejected organs (`research/REJECTED_ORGANS.md`: PPR, rounds, salience, consolidation) | already removed from production | Off by default before removal; 85-case held-out EM unchanged for rounds | **stay** as research record only | Do not resurrect without a new measurement |
| Rejected fusion mechanisms (`research/FUSION_REJECTED.md`: residual rows, per-hop, learned adapter, CrossFusion, injection) | already removed | Each measured equal or worse | **stay** as research record only | None |
| Super-memory top candidates (ASC, CAG, TCEA, PCR, AAP, VSR, OCM) | **[modeled]** predictions | No Rebar model was run; simulations only | **stay research**; no product wiring until measured | Each needs a pre-registered LME test. High effort |
| Multirow serving projections (`super-decode/17-multirow-serving-unlock.md`) | **[modeled]** queue sim | Projected 5.5-7.6x; the real loop measured 7.0x throughput but a different p99 | **keep as a modeling record**; act on 18, not 17 | None |

## 3. Repo hygiene

### 3.1 Main-checkout untracked files (42 entries)

Every root file was checked for a fixed-string reference in tracked source and
for a live PID. `UNREFERENCED` means no tracked source names it.

| Group | Files | Size | Decision |
|---|---|---|---|
| Ad-hoc API responses | `add.out`, `cf.out`, `list.out`, `rm.out` | 12.5 KB | **remove** (unreferenced) |
| Stale PID files | `harvest.pid` (3577345), `server_qwen.pid` (806483) | 15 B | **remove**; both processes are gone |
| Lean error log | `lean_out3.txt` | 70 B | **remove** (one-line failed run) |
| Ternary-QAT sweep results | `aux-copy.json`, `batch-order.json`, `campaign-results.json`, `combine.json`, `cv-consistency.json`, `denoise.json`, `entropy-reg.json`, `init-axis.json`, `label-smooth.json`, `lr-long.json`, `lr-schedule.json`, `lr-shape-long.json`, `lr-shape.json`, `mtp-3byte-confirm.json`, `mtp-3byte.json`, `mtp-4byte.json`, `mtp-confirm.json`, `mtp-delta.json`, `mtp-dose.json`, `mtp-hier-cat.json`, `mtp-hier-g.json`, `mtp-hier.json`, `mtp-lrhead.json`, `mtp-posw.json`, `warmup-axis.json`, `wd-axis.json` | 34 KB | **keep**; referenced by `research/findings/2026-12/super-decode/INDEX.md` and the prototype scripts. Move into the prototype's results directory |
| Block-refine output | `n.out` | 4.6 KB | **keep**; referenced by `research/testing/super-transformers/block-refine/README.md` |
| Build directory | `research/jepa-rust/target/` | 37 MB | **remove**; generated, no references |
| Memory-100M results | `research/prototypes/memory-100m/results/*.json` (3 untracked) and `*.pt` (ignored) | 148 MB | **keep** as research evidence; `*.pt` is already ignored |
| Decode experiment | `research/testing/decode/` (`RESULTS.md`, `kernel_variants.rs`, `raw/`, `run_intdot_l2.sh`) | 128 KB | **keep** as research evidence for the closed direction |

Other ignored generated state (not in `git status`): `.cache/` 1.3 GB,
`site/` 5.3 MB, `models/` 24 MB. `.cache` may be purged at will (it
regenerates); `models` and `site` should stay unless rebuilt.

### 3.2 Branches and worktrees

| Item | Count | Decision |
|---|---|---|
| Local branches | 607 | - |
| Branches merged into `master` | 487 | **prune**, but only after their worktrees are gone and never if checked out |
| Unmerged branches | 120 | **keep** |
| Worktrees | 766 entries: the main checkout plus 765 linked worktrees | - |
| Worktrees sharing a HEAD with another (76 groups) | 346 | **prune the merged, clean ones**; keep any with untracked artifacts |
| Worktree locations | 479 `/data/agent-work`, 192 `/var/tmp`, 77 `/home/eclipse/tmp`, 8 `/tmp`, 9 `rebar-*` siblings, 1 `wt-pipeline` | - |
| Prunable worktrees (missing directories) | 0 | nothing to prune administratively |

`du -sh /data/agent-work` did not finish in 120 s, so the exact worktree disk
total is not reported. The main checkout is 7.0 GB including ignored caches
and build output (`.git` 375 MB).

Pre-existing red gate: `tests/test_suites_registered.py::test_no_new_oversize_files`
fails on `master` (verified in both checkouts): 30 files are over 1000 lines and
not in `tests/known_overflow.txt`. Fix the ratchet by splitting the files or
grandfathering each with a reason; a red gate hides the next real regression.

### 3.3 What the cleanup script does

`cleanup.sh` is dry-run by default and only acts with `--apply`:

1. Removes the seven unreferenced root scratch files.
2. Removes `research/jepa-rust/target/`.
3. Deletes local branches that are merged into `master`, not checked out in
   any worktree, and not the current branch (`git branch -d`, never `-D`).
4. Removes worktrees whose HEAD is an ancestor of `master` **and** whose
   `git status --porcelain` is empty (no modified, staged or untracked files),
   using `git worktree remove` without `--force`. Any dirty worktree is
   reported and kept.
5. `--cache` additionally removes the ignored `.cache/` directory.

It never touches `/data/agent-work` worktrees with research artifacts, never
touches this audit worktree, and never force-removes anything.

## 4. Cleaned / kept, exactly

Cleaned in this branch (not in the main checkout):

- Nothing was deleted from the main checkout (read-only by instruction).
- Added `research/findings/2026-12/repo-hygiene/STAY_GO.md` (this file).
- Added `research/findings/2026-12/repo-hygiene/cleanup.sh`.
- Added three ignore rules to `.gitignore` (`/*.out`, `/*.pid`,
  `/research/jepa-rust/target/`).

Kept as evidence: the 27 root research outputs, `research/testing/decode/`,
`research/prototypes/memory-100m/results/`, every worktree with uncommitted
or untracked research, all 120 unmerged branches, and the rejected-direction
notes (`REJECTED_ORGANS.md`, `FUSION_REJECTED.md`).

## 5. Gates run on this branch

`VPY=/home/eclipse/Documents/GitHub/rebar/.venv/bin/python` (the repo venv lives
only in the main checkout). All commands run from the audit worktree.

| Command | Exit | Result |
|---|---|---|
| `$VPY tool_system/gen_docs.py --check` | 0 | 8 pages, `drift: []`, `undocumented: []`, `wrote: 0` |
| `$VPY tool_system/gen_docs_test.py` | 0 | 54 docs checked, 0 failures (D1-D6) |
| `$VPY tool_system/metrics_docs_test.py` | 0 | `METRICS-DOCS-OK` |
| `bash -n research/findings/2026-12/repo-hygiene/cleanup.sh` | 0 | syntax clean |
| `cleanup.sh` dry-run against the main checkout | 0 | 8 files/dirs, 340 merged+clean worktrees, 294 merged branches; 424 worktrees kept (276 dirty/untracked, 148 unmerged) |
| `python3 -m pytest tests/test_suites_registered.py -q` | 1 | 4 passed, 1 failed: `test_no_new_oversize_files` is pre-existing and fails identically in the main checkout (verified with `-p no:cacheprovider`) |

`pytest` is not installed in the repo `.venv`; the `tests/` suites were run
with the system `python3` (pytest 9.2.0). The one failure is not caused by this
change.

## Blockers and limits

- No deletion was executed in the main checkout because the brief makes it
  read-only; the script is the exact cleanup artifact.
- The worktree disk total is unmeasured (`du` timed out).
- Research artifacts were audited by status and cited measurement, not
  re-run; a "stay research" decision means the evidence is recorded, not that
  it was reproduced today.
