<!-- description: Consolidated, reproducible training reference for every trainable neural network in Rebar. -->

# Reproducible Training Reference

This document is the single training reference for every trainable neural network in Rebar. It lists exact script paths, dataset locations and schemas, architecture sizes, hyperparameters, hardware/time/cost estimates, and verification gates.

All trainers operate under `training/guard.py` and the composition rules in `docs/training/composition.md`. Benchmark episodes (BFCL, GAIA, LongMemEval) are excluded from training via `training/bfcl_eval_firewall.json`.

## Summary Table

| Component | Script / Module | Parameters | Target Hardware | Typical Time / Cost | Verification Gate |
|---|---|---|---|---|---|
| 350M Graph-Bound Writer + Graph-JEPA Encoder C | `deploy/h100_train_350m.py` | ~345M writer + ~1.4M encoder | 1x H100 80 GB (bfloat16) | 20,000 steps; ~1.5-2.5 hr (~$3.15-$5.25 at $2.10/hr) | `tests/test_h100_trainer_overfit.py`, `scripts/eval_350m_post_h100.py` |
| DPO / SimPO Post-Training | `training/writer/train_dpo_writer.py` | ~345M writer (Adafactor, bf16) | 1x 8 GB GPU (RTX 3070) or H100 | 10-500 steps; minutes on GPU | Loss decrease on held-out chosen/rejected pairs |
| GRPO (RLVR) Post-Training | `training/writer/train_grpo_writer.py` | ~345M writer (Adafactor, bf16) | 1x 8 GB GPU (RTX 3070) or H100 | 5-200 steps; minutes on GPU | Deterministic sandbox / `safe_bash` + `TurnGraph` `live_mask` reward |
| Shared Graph-JEPA Organs | `training/writer/train_jepa_organs.py` | <1M shared backbone + <0.1M across 5 heads | CPU or 8 GB GPU | 40 epochs; <10 s on GPU, <30 s on CPU | Per-head accuracy + CPU latency (<2 ms/turn) |
| Tiny CPU Support Heads | `organ/graph/code_head.py`, `organ/graph/support_heads.py` | <200K (`CodeHead`) + <500K combined (`PRMHead`, `SemanticRerankHead`, `RecoveryHead`) | CPU | Seconds on CPU | <1 ms (`CodeHead`), <2 ms combined (`support_heads.py`), `live_mask` = `-1e4` |
| Per-User Online Adaptation & Handwriting Loop | `organ/graph/user_profile.py`, `organ/graph/handwriting_loop.py` | <5K (`move_scorer` linear head, <30 KB delta); per-user handwriting model | CPU | <5 ms per online step (8 steps) | `proofs/RebarPersonalModelPromotion.lean` exact held-out promotion gate |
| Specialist Organ Heads | `organ/head_train.py` | Linear softmax head `(n_classes, d)` | CPU (Rust `core-rs` / NumPy) or GPU (Torch) | Milliseconds to seconds | Deterministic weight parity across `train_rust` / `train_numpy` |

---

## 1. 350M Graph-Bound Writer + Graph-JEPA Encoder C

### Architecture
- **Graph-Bound Writer (`GraphBoundWriter350M`)**: 24 GQA transformer layers (`GQABlock`), `d_model=1024`, 16 query heads, 4 KV heads, SwiGLU `d_ff=3584`, `RMSNorm`, tied `tok_emb` of size `V_FIXED=16384`, and `ptr_proj` (`Linear(1024, 1024, bias=False)`) for graph pointer logits. Reverted or non-live `TurnGraph` nodes are masked to `-1e4`.
- **Graph-JEPA Encoder C (`GraphJEPAEncoder`)**: `d_hidden=128`, `d_out=1024`, `n_rounds=2` message-passing rounds over `TurnGraph` node and edge projections.

### Step 1a: Build Fixed Vocabulary
- **Script**: `training/writer/build_fixed_vocab.py`
- **Inputs**:
  - `data/languages/{en,es,pt,fr,de,it,nl}.json` (`function_words`, `stopwords`)
  - `data/open_plan/answer_gen_train.jsonl`
  - `data/open_real_80k/train.jsonl`
- **Output**: `models/writer/fixed_vocab.json` (16,384 tokens: special tokens, Python keywords/builtins, SQL keywords, punctuation, markdown/citation tokens, 7-language glue words, corpus glue words, and deterministic `<reserved_i>` padding).
- **Command**:
  ```bash
  python3 training/writer/build_fixed_vocab.py
  ```

### Step 1b: Pack Training Corpus
- **Script**: `deploy/pack_h100_corpus.py`
- **Inputs**:
  - Local Python files (CPython stdlib, `rebar`, `rebar-math`): 70% chunked `CODE` (2,000-char chunks) and 30% `FIM` (`<FIM_PRE>...<FIM_SUF>...`).
  - Local JSONL under `data/`: `open_real_80k`, `discriminative_core_40k`, `open_hotpotqa`, `open_musique`, `open_plan` (`ANSWER` + `<ABSTAIN>`).
  - 25,000 synthetic rows (`COMPUTE` SQL/SymPy, `BASH`, and swapped-role `twins_role`).
- **Output**: Sharded JSONL files (50,000 rows/shard, RNG seed 42, delexicalized user paths and long hex strings) written to `/data/writer_full/` (or `/tmp/writer_full/`).
- **Row Schema**: `{"mode": "CODE"|"ANSWER"|"COMPUTE", "subtype": str, "request": str, "source": str, "target": str}` (optional `"graph": {"nodes": [...], "edges": [...]}`).
- **Command**:
  ```bash
  python3 deploy/pack_h100_corpus.py
  ```

### Step 1c: Pre-Train on H100 80 GB
- **Script**: `deploy/h100_train_350m.py`
- **Defaults & Hyperparameters**:
  - `--data-dir`: `/home/eclipse/Documents/GitHub/rebar/data/writer` (pass `/data/writer_full` for packed shards)
  - `--vocab`: `models/writer/fixed_vocab.json`
  - `--out-dir`: `models/writer_350m`
  - `--steps`: `20000`
  - `--batch-size`: `32`, `--grad-accum`: `2` (effective batch size 64)
  - `--lr`: `3e-4`, cosine decay to `0.1 * lr` with `--warmup-steps 500`
  - Optimizer: fused `AdamW` (`betas=(0.9, 0.95)`, `weight_decay=0.01`, gradient clipping `1.0`)
  - Precision: `bfloat16` autocast + TF32 matmul on CUDA; `float32` on CPU
  - Guards & Checkpointing: 5-step pre-flight check (`--preflight-steps 5`) verifying finite loss/grads without stepping; NaN/Inf loss and gradient skip guard; atomic checkpointing (`tmp -> os.replace`) saving `enc`, `writer`, `optimizer`, `scheduler`, RNG states, `step`, `tok_count`, and `nan_skips` every `--save-every 500` steps; rolling last-3 checkpoints (`ckpt_step_*.pt`) plus `latest.pt` for exact auto-resume; live ETA and cost tracker (`--hourly-rate 2.10`).
  - Optional flags: `--compile`, `--grad-ckpt`, `--init-weights <path>`, `--tiny --cpu --steps 3` (CPU smoke test).
- **Command (H100)**:
  ```bash
  python3 deploy/h100_train_350m.py \
    --data-dir /data/writer_full \
    --vocab models/writer/fixed_vocab.json \
    --out-dir models/writer_350m \
    --steps 20000 --batch-size 32 --grad-accum 2 --lr 3e-4 --compile
  ```

### Step 1d: Quantize & Export (RBCQ)
- **Script**: `training/writer/export_rbcq.py`
- **Format**: `rbcq-v1` binary (header `RBCQ`, version `1`, `bits` in `{3, 4}`) + JSON manifest.
  - 2D `writer` linear/embedding weights with `cols >= 64`: CQ3 or CQ4 (`group_size=128`, normalized Walsh-Hadamard transform, `f16` group L2 norms, Lloyd-Max Gaussian codebook indices matching `decoder-rs/src/cq.rs`).
  - 1D `writer` norms/biases and all `enc` weights: IEEE-754 `f16`.
- **Command**:
  ```bash
  python3 training/writer/export_rbcq.py \
    --ckpt models/writer_350m/latest.pt \
    --out-bin models/writer_350m/writer_350m_cq3.rbcq \
    --bits 3
  ```

### Verification Gates
1. **Tokenizer, Pre-Flight Guard, and 2-Row Overfit**:
   ```bash
   pytest -q tests/test_h100_trainer_overfit.py
   ```
   Verifies `<ans>` is never emitted as a target token, `<unk>` rate is `< 1%` on real shards, `preflight_check` rejects invalid inputs, and a tiny 2-layer writer overfits 1 real `ANSWER` row + 1 real `CODE` row to exact greedy decode on CPU.
2. **Post-H100 Evaluation Launchpad**:
   ```bash
   python3 scripts/eval_350m_post_h100.py --ckpt models/writer_350m/writer_350m_cq3.rbcq
   ```
   Loads `.pt` or `.rbcq` + manifest, measures CPU decode throughput (`tok/s`) and peak RSS (`MiB`), runs grounded QA, revert-masking, abstention checks, and a FastAPI `CodeEngram` coding test.

---

## 2. DPO / SimPO & GRPO Post-Training

Both post-training scripts target the 350M Graph-Bound Writer on 8 GB VRAM GPUs (`bfloat16` + `Adafactor` + gradient checkpointing) and support `--tiny --cpu` for fast smoke runs.

### 2a. Execution-Preference DPO / SimPO
- **Script**: `training/writer/train_dpo_writer.py`
- **Dataset**: `--data data/writer/self_correction.jsonl`
  - Row schema: `{"prompt": str, "chosen": str, "rejected": str}` (also accepts `fixed_attempt` / `failed_attempt`).
- **Hyperparameters**:
  - `--loss`: `simpo` (default, reference-free length-normalized margin `beta * (lp_c - lp_r - gamma)`) or `dpo` (frozen reference model)
  - `--steps`: `10` (default smoke; increase for full runs)
  - `--lr`: `1e-4` (`Adafactor`)
  - `--beta`: `2.0`, `--gamma`: `0.5`, `--seed`: `42`
  - `--out_dir`: writes `dpo_writer.pt`
- **Command**:
  ```bash
  python3 training/writer/train_dpo_writer.py \
    --data data/writer/self_correction.jsonl \
    --vocab models/writer/fixed_vocab.json \
    --loss simpo --steps 200 --lr 1e-4 --out_dir models/writer_350m_dpo
  ```

### 2b. RLVR with GRPO
- **Script**: `training/writer/train_grpo_writer.py`
- **Dataset**: `--prompts data/writer/self_correction.jsonl`
  - Row schema: `{"mode": "CODE"|"BASH", "prompt": str}`.
- **Deterministic Verifiable Reward**:
  - `CODE`: `+1.0` if `run_python_sandbox` returns `status == "done"`.
  - `BASH`: `+1.0` if `project_safe_bash` returns `status == "done"`.
  - Provenance: `+0.5` if `TurnGraph` has at least one live node (`live_mask.any()`).
  - Advantage: group-relative z-score `(r - mean(r)) / (std(r) + 1e-8)` over `--group_size` sampled candidates.
- **Hyperparameters**:
  - `--steps`: `5` (default smoke), `--group_size`: `4`, `--max_new_tokens`: `16`
  - `--lr`: `1e-4` (`Adafactor`), `--seed`: `42`
  - `--out_dir`: writes `grpo_writer.pt`
- **Command**:
  ```bash
  python3 training/writer/train_grpo_writer.py \
    --prompts data/writer/self_correction.jsonl \
    --vocab models/writer/fixed_vocab.json \
    --steps 100 --group_size 4 --max_new_tokens 32 --out_dir models/writer_350m_grpo
  ```

---

## 3. Shared Graph-JEPA Organs

- **Module**: `organ/graph/jepa_organs.py` (`SharedJEPAOrgans`)
- **Trainer**: `training/writer/train_jepa_organs.py`
- **Architecture**:
  - Shared `GraphJEPAEncoder(d_hidden=128, d_out=384, n_rounds=3)` (<1M params) with EMA target encoder (decay `0.99`).
  - Five heads (<0.1M params total) sharing a single forward pass:
    1. `move_scorer`: `Linear(384, 7)` over `LOOP_MOVES` (`docs`, `web`, `memory`, `code`, `bash`, `write`, `abstain`) + `readiness` + `lookahead_predictor` (`Linear(768, 384) -> SiLU -> Linear(384, 384)`).
    2. `web_hop_head`: `Linear(384, 3)` over `WEB_ACTIONS` (`stop_and_answer`, `search_more`, `abstain`).
    3. `memory_rel_head`: `Linear(384, 4)` over `MEMORY_RELS` (`new`, `updates`, `contradicts`, `duplicate`).
    4. `role_pair_head`: `Linear(1152, 2)` over `[zp, zv, zp * zv]` for swapped-role argument binding.
    5. `scope_head`: `Linear(384, 2)` per node for allowed/relevant scope.
- **Data**: Real Python AST `TurnGraph`s (up to 80 functions with 1-6 args) + multi-organ supervised batch (loop moves, web hop-stop, memory relations, swapped-role twin pairs).
- **Hyperparameters**: `AdamW(lr=2e-3)`, 40 epochs, `0.5 * vicreg_jepa_loss` on masked AST nodes + sum of cross-entropy losses across all 5 heads, RNG seed `42`.
- **Command**:
  ```bash
  python3 training/writer/train_jepa_organs.py
  ```
- **Verification Gate**: Script reports per-head accuracy (`loop_move`, `web_hop`, `memory_rel`, `role_pair`) and 100-run average CPU latency (`ms/turn`).

---

## 4. Tiny CPU Support Heads

All support heads operate on `d_in=384` embeddings from `SharedJEPAOrgans` / `GraphJEPAEncoder` on CPU.

### 4a. `CodeHead` (`organ/graph/code_head.py`)
- **Size & Latency**: <200K params, <1 ms CPU.
- **Architecture**:
  - `action_head`: `Linear(384, 256) -> SiLU -> Linear(256, 5)` over `CODE_ACTIONS` (`patch_fn`, `create_file`, `run_test`, `install_dep`, `ask_clarify`).
  - `symbol_head`: `Linear(384, 128) -> SiLU -> Linear(128, 1)` per node; non-live nodes are masked to `NON_LIVE_MASK_VALUE = -1e4`.
- **Training Objective**: Cross-entropy on `action_logits` + cross-entropy over live nodes on `symbol_logits`.

### 4b. `PRMHead`, `SemanticRerankHead`, `RecoveryHead` (`organ/graph/support_heads.py`)
- **Size & Latency**: <500K params combined, <2 ms CPU.
- **`PRMHead`**: `Linear(384, 128) -> SiLU -> Linear(128, 1) -> Sigmoid`. Predicts `P(branch leads to verifier pass)` in `[0.0, 1.0]` for `mcts_search.py`. Trained with binary cross-entropy on verifier pass/fail branch embeddings.
- **`SemanticRerankHead`**: `Linear(1152, 128) -> SiLU -> Linear(128, 1)` over `[q, c, q * c]`. Scores `(query_emb, candidate_emb)` pairs for `CodeEngram` and `Documents`. Trained with pairwise ranking or binary cross-entropy loss.
- **`RecoveryHead`**: `Linear(384, 128) -> SiLU -> Linear(128, 5)` over `RECOVERY_MOVES` (`patch_fn`, `install_dep`, `reread_docs`, `ask_user`, `rollback_and_branch`), taking `(pooled_emb + miss_emb) * 0.5`. Trained with cross-entropy on recovery trajectories.

---

## 5. Per-User Online Adaptation & Handwriting Self-Training

Both loops enforce strict no-regression promotion proven in `proofs/RebarPersonalModelPromotion.lean` (Lean 4, `Init` only, no `sorry`, no `axiom`).

### 5a. Per-User Online Head Adaptation (`organ/graph/user_profile.py`)
- **Store**: Append-only JSONL (`UserProfileStore`) storing preferences, aliases, styles, constraints, and tool affinities injected into `TurnGraph`.
- **Adaptation**: `gated_online_adapt_move_head(organs, graph, correct_move, held_out, lr=0.08, steps=8)`.
  - Freezes `GraphJEPAEncoder` (zero catastrophic forgetting) and updates only `organs.move_scorer` (<5K params, <30 KB delta, <5 ms on CPU).
  - Snapshots `move_scorer` before adaptation and evaluates exact `(errors, total)` on `held_out`.
  - **Verification Gate**: Rolls back if `after_errors * before_total > before_errors * after_total` (exact cross-multiplied integer comparison).

### 5b. Handwriting Self-Training Loop (`organ/graph/handwriting_loop.py`)
- **Store**: Append-only JSONL at `~/.rebar/handwriting_pairs/pairs.jsonl` recording `(crop_path, predicted_text, corrected_text, language, ts)`.
- **Readiness Threshold**: `ready_to_train(min_pairs=20)`.
- **Holdout Invariant (`proofs/RebarPersonalModelPromotion.lean`)**:
  - Every fifth marked line (`place % 5 == 4`) is permanently held back for evaluation (`never_learned` theorem).
  - Promotion requires strictly fewer errors per character on held-back lines (`newHeldErr * oldHeldTotal < oldHeldErr * newHeldTotal`) AND no more errors per character on printed control text (`newPrintErr * oldPrintTotal <= oldPrintErr * newPrintTotal`).
- **Verification Gate**: `HandwritingSelfTrainer.gated_promote` evaluates exact Unicode Levenshtein CER (`char_error_rate`) on held-out pairs, promotes only when `after_cer < before_cer`, and commits either `evidence` (`promoted=True`) or `miss` (`rolled_back=True`) into `TurnGraph`. Differential Lean/Python parity is tested by `tests/test_handwriting_promotion_lean.py`.

---

## 6. Specialist Organ Heads

- **Module**: `organ/head_train.py` (used by `organ/semantic_autotrain.py`)
- **Model**: Linear softmax classifier `(W, b)` of shape `(n_classes, d)` and `(n_classes,)` with input standardization `(mu, sd)` and Adam optimizer.
- **Backends**:
  1. `train_rust`: calls `core-rs/target/release/librebar_core.so` (`rb_train_head` via `ctypes`), using all available CPU cores (`threads_default()`). Supports frozen class rows so adding a new tool only trains the newly added rows.
  2. `train_numpy`: vectorized NumPy port of the same algorithm when `librebar_core.so` is not built and PyTorch is unavailable.
  3. Torch path: remains in `organ/semantic_autotrain.py` (`_train_head_frozen`) for GPU/historical parity.
- **Initialization & Contract**: Kaiming uniform `[-1/sqrt(d), 1/sqrt(d)]` seeded by `seed`; all backends return `{"W", "b", "mu", "sd", "classes"}` as `float32` arrays.
- **Build Command (Rust kernel)**:
  ```bash
  cargo build --release --manifest-path core-rs/Cargo.toml
  ```
