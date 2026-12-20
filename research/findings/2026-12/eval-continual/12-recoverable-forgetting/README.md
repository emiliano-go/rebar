# 12 - Forgetting is affordable when information is recoverable; monitor what loss hides

- **Date:** 2026-12-19
- **Confidence:** medium-high (architecture result plus two mechanism studies)
- **Promise for Rebar:** high (directly about the memory organ's design)

## Claim

A bounded memory does not have to retain everything in state if it retains a
verbatim external record and knows when to consult it. The design principle is:
keep a small learned state for fast answers, keep the full record cheaply, learn
the signal that says "this has faded or overflowed, go read the record", and
re-read without recomputing the prefix. This makes forgetting a policy rather than
a loss. Two warnings accompany it. First, loss is not a health signal for a
learning memory: writes can diverge or collapse while the prediction loss stays
flat, and the rank of the state detects collapse. Second, a memory lifecycle needs
explicit write/revise/retire decisions with a judge; a pool that only grows is
larger and no better.
 
## Cross-paper evidence

1. **Recoverable forgetting at long horizon (2612.24831).** A four-tier memory
   (recent tokens, fixed recurrent summary, learned verbatim passages, host-text
   transcript) keeps GPU memory and per-step reads constant in context length.
   Frozen-prefill RL over internal cache-status cues teaches the model to tell
   what it remembers from what has faded, answering directly when possible and
   otherwise searching the transcript and re-reading excerpts with zero prefix
   recomputation. Results on 9B and 35B-A3B models: general skill preserved;
   4M-token paired recall 8/9 boundary-exact (5/9 strict) versus 1/9 for a
   position-interpolation baseline, in flat GPU memory; 1M-token lookups shifting
   from 0% to 100% across facts; and LongMemEval 20.5 -> 45.3 for the 35B model
   over a matched sliding-window agent.

2. **Silent collapse of fast-weight memories (2612.29065).** A TTT memory is a
   network rewritten by the data it must retain. Divergence: inner-loss curvature
   grows with the memory's weights, so each write enlarges the next (fix: bound
   write size and keep a positive forgetting rate; orthogonalization alone is not
   enough). Collapse: writes align, the state uses few dimensions, the prediction
   loss barely moves, and a collapsed memory stores fewer key-value pairs. Rank of
   the memory state detects collapse at the cost of one SVD. The community
   implementation still diverged in 8 of 12 memories at doubled learning rate.

3. **Lifecycle management beats append-only (2612.08291).** A pool of tools,
   skills and memories managed by write/revise/retire decisions (with a judge
   assessing each asset's contribution) produced significant paired gains on five
   benchmarks (AppWorld Test 86.1% -> 90.7%; ScienceWorld 83.9% -> 95.3%). The
   managed pool stayed about one fifth the size of a grow-only pool while reaching
   higher task and scenario completion; gains diminished with further evolution,
   and the best compression depended on the retrieval method.

4. **Versioned content plus schema maintenance (2612.12580).** Coarse CRUD
   overwrites collapse correction, supersession and unresolved conflict into one
   destructive operation and erase provenance. Keeping a three-tier
   directory-attribute-entry hierarchy, self-organized schemas, versioned entries,
   and periodic consolidation, trained with process-level rewards for intermediate
   memory validity, improves multi-session results especially on evolving facts
   and contradiction resolution.

## Recurring mechanism

Retention and recoverability are different quantities: state holds a compressed
summary, the record holds the evidence, and a learned read policy bridges them.
The failure modes are all in the bridge - a memory that cannot tell it has
forgotten, a state that has silently lost rank, a pool that never retires anything.
Evaluation must therefore measure recoverable recall (ask, search, re-read) in
addition to in-state recall, and monitor state health (rank, write norm) in
addition to loss.

## Contradictions and limits

- 2612.24831 is an architecture result on 9B-35B models with RL-trained read
  policies; Rebar cannot train that policy at 3M parameters in the same way, but
  the tier separation and the recoverability metric transfer.
- Collapse (2612.29065) is shown on small testbeds; the rank threshold is
  implementation-dependent.
- 2612.08291's gains come with an LLM judge/manager in the loop; its cost is not
  charged against the baseline in the reported completion numbers.

## Implication for Rebar

For the memory organ: keep an immutable verbatim substrate, a compact derived
state, and an explicit "faded/overflow" signal that triggers re-read. Evaluate
with two numbers: in-state recall and recoverable recall after one re-read.
Monitor effective rank and write norm of any fast-weight state. Retire stale
entries with a recorded reason; a grow-only store is a baseline to beat, not a
default.
