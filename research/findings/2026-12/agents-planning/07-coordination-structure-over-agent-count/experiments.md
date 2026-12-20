# Experiments - 07 coordination structure over agent count

## E1 (CPU-only, run now): message reads per step for three coordination structures

Goal: check the bounded-read claim before choosing a coordination design.

All-to-all debate: every agent reads every other agent's message, `N(N-1)` reads per step. Single coordinator: each worker sends one result up and receives one instruction, `N` reads. Shared substrate with top-k search: each agent reads at most `k` messages regardless of `N`.

```
python3 - <<'PY'
for N in (4,8,16,32,128):
    print(N, 'debate', N*(N-1), 'coordinator', N, 'substrate(k=8)', min(8,N))
PY
```

Observed output:

```
4 debate 12 coordinator 4 substrate(k=8) 4
8 debate 56 coordinator 8 substrate(k=8) 8
16 debate 240 coordinator 16 substrate(k=8) 8
32 debate 992 coordinator 32 substrate(k=8) 8
128 debate 16256 coordinator 128 substrate(k=8) 8
```

Reading: at 128 agents, debate implies 16,256 reads per step vs 8 for the substrate. The coordinator stays linear but centralises failure (ScaleMAS's dropout result). The substrate is the only structure whose per-agent cost is constant in group size; that is why it scales, not because more agents are smarter.

## E2 (harness, needs Rebar model): coordination ablation

Data: BFCL multi-turn + a multi-hop LME subset + one task that needs two independent retrievals.

Arms:
- A0: single Rebar coordinator, sequential organs.
- A1: A0 + typed specialist returns (no free-text).
- A2: A1 + shared fact substrate for parallel read-only retrievals (bounded top-k).
- A3: A2 + isolated critic context for verification.

Metrics: official BFCL, LME EM/F1, tokens/case, wall time, merge conflicts (concurrent writes to the same artifact), and failure attribution.

Predictions: A1 is the main gain for BFCL; A2 helps only the parallel-retrieval task and costs tokens; A3 reduces repeated wrong corrections. If A2 does not beat A1 at matched compute, do not add concurrency.

## E3 (analysis, CPU-only): audit the implemented graph

For Rebar's own orchestration, produce a graph of which component can read/write which state, and check: (a) how many writers each artifact has, (b) whether the critic shares context with the actor, (c) whether specialist returns are typed, (d) whether the coordinator's context grows with the number of subtasks. This mirrors the LangGraph study at a smaller scale and catches "multi-agent in name only".

## E4 (harness): dropout/fault injection

Randomly fail one organ or one subtask mid-run (rate-limit, timeout, wrong result). Measure success with and without a shared fact ledger and with/without a coordinator restart. Prediction from ScaleMAS: the ledger preserves progress when an organ fails; a coordinator-only design loses the whole subtask. This is cheap to run in Rebar's deterministic harness and does not need a model.
