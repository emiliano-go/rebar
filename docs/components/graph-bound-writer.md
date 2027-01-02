# Graph-Bound Writer & `decoder-rs`

**Python Binding:** `organ/graph/jepa_writer.py`, `organ/web_cpu_runtime.py`  
**Native Rust Engine:** `decoder-rs/` (`CqWriterDecoder`, `load_rbcq_v1`)  
**Weights:** `models/writer_350m/writer_350m_cq3.rbcq` (**135.33 MiB**, CQ3 3-bit quantized)

## How It Works
Unlike standard autoregressive LLMs that hallucinate facts from weights, REBAR's 350M Graph-Bound Writer emits:
1. **Glue & grammar tokens** constrained by a mode-specific Rust grammar mask (`ANSWER`, `COMPUTE`, `CODE`, `BASH`).
2. **Live `TurnGraph` node IDs** constrained by a Lean 4 verified scope bitmask (`proofs/RebarWriter.lean`) so reverted or non-existent nodes can never be cited.

## Pure-Rust CPU Performance (Zero PyTorch / Zero GPU)
- **Lock-free spin-wait `ThreadPool`** + **fused QKV & SwiGLU** + **deferred `hsum256_ps`** + **`_mm_prefetch`** + **hardware `F16C`** + **`decode_step_shortlist`**.
- **Single-token decode:** **161 - 181.5 tok/s** (`5.51 - 6.21 ms/token`) on modern x86_64 CPU (~150-170 MB RAM).
- **K=4 Speculative Batched Verification (`matvec_prerotated_batch4`):** **2.14x matvec speedup** -> **~368 - 388 tok/s** effective throughput.
- **Older hardware:** **24 - 29 tok/s** on a 2014 dual-core laptop (`i5-4210U @ 1.7GHz`).
