# memory-100m prototype

Rebar-Memory PoC: byte transformer + host n-gram memory (per-layer gated n-gram
embeddings, pointer-copy retrieval) + optional MoE, with a hybrid Mamba-2/attention
backbone switch. See `SPEC.md`, `PRE_REG*.md` and `REPORT.md`.

Run (GPU venv at `/data/agent-work/wt-memory-100m/.venv-gpu`, CPU venv otherwise):

```
python train.py --arm both --d 384 --layers 6 --heads 8 --ctx 128 --batch 32 \
    --steps 600 --order 1048576 --copy-gate-sup 0.5
python eval_recall.py --ckpt results/ckpt_both_s0.pt --inject 1 --n 20
```

## Limitations / known bugs

- **Inert PLE table (found 21/12/26):** the per-order hashed `self.ple` tables are
  allocated and counted but never read by `memory()`; randomizing them leaves the logits
  bit-identical (max diff 0.0). The arm is a table-inert gated embedding-memory, not
  N-gram PLE. The allocation is kept only so old checkpoints load; scaling is closed.

- **Hash-order bug (fixed):** `ngram_keys` originally hashed the preceding bytes in
  reverse order while `NgramTable.key` hashed them forward, so the pointer-copy path
  read hash collisions instead of the stored continuations. Every result before the fix
  (in the first report draft) is invalid; the bug is fixed in `memlib.py` and the
  corrected runs are the ones in `REPORT.md`.
- Recall results depend on a distance curriculum + gate supervision; the plain text
  runs do not use the curriculum.
- Hybrid-backbone numbers are pilot scale and not parameter-matched (the Mamba-2 block
  has far fewer parameters per layer than a transformer block at equal width).
- MoE arm is descriptive only: active parameters are not matched to the dense arms.
- Latency numbers are on a shared, heavily loaded CPU host; GPU numbers are on one
  RTX 3070.
