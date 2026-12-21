# Rebar-Memory: architecture spec (v0, 21/12/26)

A byte-level decoder-only LM whose capacity grows with **host/SSD n-gram memory**
instead of only accelerator-resident learned parameters. Active parameters stay
small; the tables live in host RAM (or on SSD) and are read per position.

## Components

1. **Trunk** - pre-norm RoPE transformer, `L` layers, width `d`, `H` heads, GELU
   MLP (or fine-grained MoE, below). This is the only fully active compute.
2. **Per-layer n-gram embedding sites (PLE/Engram axis)** - hashed n-gram keys
   (`n = 2, 3`) index learned tables `E_n in R^{T x d_e}` held in host memory.
   Each layer reads `m_t = sum_n P_n E_n[key_n(t)]` and mixes it through a
   **channel-wise gate** from the hidden state: `h <- h + sigmoid(W_l h) * m_t`.
   N-gram PLE's ablations say many sites + channel gating + n-gram keys are the
   three choices that matter.
3. **Pointer-copy retrieval memory (COUNT / Dynamic Engram axis)** - an exact
   continuation store `C_n: key -> top-j (byte, prob)` built by counting, not
   gradient descent. At each position the longest matching n-gram gives a
   pointed byte `b*` and a confidence `p*`. A scalar gate
   `g_t = sigmoid(w . [h_t; m_t])` opens a copy bonus `z[b*] += g_t * beta`.
   The store can be rebuilt from a prompt at inference time, so the model copies
   spans it has just read with no weight change. A count distribution is *not*
   added to the logits: only the pointed byte gets a bonus.
4. **Inference-time memory injection** - prompt n-grams override store rows (and
   optionally extend the PLE key space). This is what turns a static table into
   an associative memory for long-context recall.
5. **Optional fine-grained MoE** - MLP = shared expert + `E` routed experts,
   top-1 routing. Active = shared + 1 expert; total = all experts. MobileMoE's
   sub-billion sweet spot is moderate sparsity with fine-grained + shared
   experts. Modeled here, not measured in the PoC.

## Accounting

| quantity | how it is counted |
|---|---|
| active params | trunk + gates + copy gate (never the tables) |
| learned table params | PLE tables, reported separately |
| table bytes | count store + PLE tables (fp16) |
| training FLOPs/token | `6 * active` (trunk) + `2 * L * (2 d^2)` (gates) + gather |
| memory traffic/token | `L * (d_e * 2 + j * 4)` bytes of table reads |
| latency | measured CPU wall time, batch 1 and batch B |

## Scale plan

- PoC: `d = 384, L = 6, H = 8` -> ~10.6M active, `T = 2^16`, `j = 8`,
  `d_e = 16` -> 14MB of tables. Measured on CPU.
- 100M (aligned with the math design report, 21/12/26): `L = 12, d = 768,
  H = 12`, GQA with 2 KV heads, 2 attention/NoPE + 10 Mamba-2, SwiGLU ffn 2048,
  per-layer n-gram reads at every layer (4 orders, width 8, scalar/diagonal
  hidden gate) -> 96.4M active; host memory 8GiB of embedding rows + 4GiB of
  pointer-copy rows; KV 2KiB/token + 3.93MB Mamba state per sequence;
  0.193 GFLOPs/token at 2k context. MoE at 100M is modeled as no win over
  memory (report), so it is not in the recommended config.
  Modeled from the PoC and the report's measured sweep (8-layer scalar gate
  BPB .4701 vs dense .7110; many layers follow ~L^0.37); not measured here.
