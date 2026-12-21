# 16 - Rejected: the dormant pool as a zero-training memory bank

**Idea.** The super-transformers scan measured that the 4-expert pool is 790.5k
parameters (25.7% of the arm), that routing at L7 is nearly collapsed
(e1 3%, e3 5%), and that disabling any single expert changes the output by only
0.001-0.017 nats. The slow path is dormant on ordinary text and has exact
low-rank zeros. If memory-style inputs route differently from ordinary text,
that capacity could hold memory read/write slots without any training.

**Probe.** `dormant_probe.py` loads the shipped arm (`rebar-intent-v3d.pt`),
hooks `model.pool.routers`, and compares top-2 routing entropy on five ordinary
prompts versus five memory-style prompts (facts plus a query, count/sum/
supersession questions). Entropy is in nats; the maximum for four experts is
ln 4 = 1.386.

| Layer | Ordinary | Memory | Delta |
|---|---|---|---|
| L0 | 1.214 | 1.203 | -.011 |
| L1 | 1.019 | 1.030 | +.011 |
| L2 | 1.073 | 1.100 | +.027 |
| L3 | 1.097 | 1.072 | -.025 |
| L4 | 1.206 | 1.186 | -.020 |
| L5 | 1.199 | 1.158 | -.041 |
| L6 | 1.107 | 1.072 | -.035 |
| L7 | .785 | .880 | +.095 |

**Verdict: rejected as a zero-training capacity source.** Memory-style inputs
do not produce a distinct routing regime. The largest change is +.095 nats at L7,
where the pool is still far from uniform; every other layer moves by less than
.05. There is no evidence that the dormant experts are a memory organ waiting to
be addressed. They could still be repurposed *with training*, but that is a
different project with a different risk profile.

**Why report it.** It closes the "free capacity" branch of the loop and stops a
test agent from re-running it. It also weakens the accuracy case for finding 15:
band-fused memory scoring can use the pool's *bandwidth*, but not its *weights*
without training.

**What would change the verdict.** A probe that shows a memory-specific routing
pattern (e.g., L7 entropy > 1.2 on memory prompts, or expert-off KL > 0.1), or a
trained router that separates memory operations from ordinary text. Neither was
observed.
