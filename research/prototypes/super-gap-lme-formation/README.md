# Prototypes: super-gap-lme-formation

CPU-only, stdlib-only Python. No model server, no GPU, no product code.

```bash
export TMPDIR=/data/agent-work/tmp
cd /data/agent-work/wt-super-gap-lme-formation

# Formation Reachability Bench, final generator (window view), 500 cases
python3 research/prototypes/super-gap-lme-formation/frb.py \
  --out research/prototypes/super-gap-lme-formation/frb_v3.json       # exit 0

# Earlier generator without the window view, 500 cases
python3 research/prototypes/super-gap-lme-formation/frb.py \
  --arm oracle --out research/prototypes/super-gap-lme-formation/frb_oracle_v2.json  # exit 0

# Operand-binding ablation over 32 money-answer cases
python3 research/prototypes/super-gap-lme-formation/bind.py            # exit 0

# Counterfactual stability probe (negative result)
python3 research/prototypes/super-gap-lme-formation/dar.py             # exit 0
```

## What each does

- `frb.py` - typed multi-view candidate generator over LME evidence sessions
  (span, window, render, numeric, set, version, temporal, count). Scores a strict
  answer-level match against the gold after the pool is frozen. Reports pool
  recall, r@k, first containing view/operator, per-type, and misses.
  `--arm full` is accepted but the oracle JSON contains only evidence sessions,
  so it is identical to `--arm oracle` by construction.
- `bind.py` - fixes the operator set and varies only the operand-selection rule
  on money-answer cases; measures pool recall and prior-selected accuracy with
  a dev/test split.
- `dar.py` - ablates one operand at a time and re-executes; tests whether
  stability separates correct from wrong answers. It does not (AUC .44).

## Results (recorded)

| File | Content |
|---|---|
| `frb_oracle_v2.json` | 500 cases, no window view: pool .464, r@25 .118 |
| `frb_v3.json` | 500 cases, window view: pool .514, r@25 .098 |
| `frb_full_v2.json` | same evidence as the oracle arm by construction (the oracle file has only evidence sessions); differs from `frb_oracle_v2.json` only in one rank tie-break |

`bind.py` and `dar.py` print their tables; the numbers are quoted in the
findings under `research/findings/2026-12/super-gap-lme-formation/`.

## Limits

The gold is used only for scoring. The ranker is a hand-written prior, not a
trained model. Matching is strict; containment is not counted. The dataset is
LongMemEval-S oracle evidence (`/data/longmemeval/data/longmemeval_oracle.json`),
500 cases, 1.90 sessions per case.
