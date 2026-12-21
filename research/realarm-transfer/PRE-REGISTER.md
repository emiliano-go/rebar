# Pre-registration: inference-time n-gram memory on the real 3M intent arm

Date: 2026-12-21. Worktree: /data/agent-work/wt-realarm-transfer (own worktree only).
Arm: models/rebar-intent-v3d.pt, 3,079,954 parameters (d128/8L/4h, byte-level).
Task: held-out REAL Rebar intent sets, /data/ornith-byte/intent.
Primary: val.jsonl. Secondary: val_oov.jsonl (values unseen in training).

## Question

Can a Dynamic-Engram style inference-time memory (exact n-gram recall + count
memory injected as an additive token prior + pointer copy; NO weight changes)
beat the shipped arm on held-out intent rows?
Reference: "Dynamic Engram: Answering from an Exact n-gram Memory Injected at
Inference Time", Zenodo 23803703 (fetched 2026-12-21).

## Fixed protocol (same harness for every arm)

- One model load, greedy byte decode `[EOT] text "\ntool> "` until EOT/newline,
  max_new 200, same stepper path for every arm.
- Exact match (EM) after `text_norm.normalise`; teacher-forced CE on TARGET
  bytes + terminators only (not the prompt), BPB = CE/ln2.
- `wrong-valid`: decoded string differs from the target and is exactly a
  canonical target that occurs in the train+val corpus (a well-formed command,
  wrong one). Reported separately from gibberish.
- Rows: val.jsonl rows [0,100) are DEV for tuning (alpha, beta, k, orders);
  rows [100,600) are TEST. val_oov.jsonl is all TEST (no tuning on it).
  No seed variation: decoding is deterministic (ties broken by argmax order).

## Gates (pre-registered)

Baseline B = shipped arm, no memory, on TEST.

Success on TEST if ANY of:
1. EM >= B_EM + 10 points, or
2. BPB <= B_BPB - 0.10, or
3. equal EM with >= 2x fewer prompt bytes (not applicable: the prompt is fixed
   by the task, so this gate is recorded as N/A).

Practical stop: if the best tuned arm is < +5 EM points and < 10% relative BPB
improvement, report the exact negative and stop this lever.

## Mechanism (no weights change)

- Store: every train.jsonl item as text+prefix+target bytes (unbounded, exact).
- Recall: inverted index on prompt n-grams (orders 3..5), top-k items by shared
  n-gram count (exact integer matching, no model, no embedding).
- Count memory: next-byte counts for orders 2..5 over the recalled items'
  target bytes; injected as `logits += alpha * log p_mem` (longest matching
  order wins).
- Pointer copy: longest suffix (>= 6 bytes) of the generated prefix found in a
  recalled target; add `beta` to the following byte.

Ablations: count only (beta=0), pointer only (alpha=0), both.

## Declared limits

The arm was never trained to read injected memory (no Engram gates), so a
negative is about transfer to this arm, not about the paper's claim.
