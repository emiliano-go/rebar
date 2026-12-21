# Cycle 34: real-arm downstream probes - family 93.4%, has_digit 99.4%, length 81.8% (3 seeds)

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 probing/representation queries under the six-month window: corpus **4242 -> 4385**. Semantic Scholar
follow on 2612.08990: 8 arXiv references, 4 new: corpus **4385 -> 4389**. `papers-read.md` regenerated
(4389 rows, 41 full-text).

## 2. Hypothesis: the shipped 3M arm's representation linearly encodes downstream attributes

**Mechanism.** The shipped intent arm is frozen; the last-prompt hidden state (128-d) feeds linear probes
for three attributes of 400 held-out rows: the 14-way canonical tool family, whether the target contains a
digit, and whether the target is longer than the median. Each probe is trained on 70% and evaluated on 30%
at three split/init seeds.

**Pre-registered:** family >= .80 passes, < .40 kills; has_digit >= .90 passes, < .60 kills; length is
descriptive.

**Result: PASS on both pre-registered probes** (`probe_realarm.py`, exit 0, 3 seeds):

| Probe | Mean +- sd | Per seed | Majority baseline |
|---|---|---|---|
| family (14-way) | **.934 +- .016** | .925 / .953 / .925 | .139 |
| has_digit | **.994 +- .005** | .991 / 1.000 / .991 | .601 |
| long | .818 +- .024 | .792 / .821 / .840 | .575 |

The shipped 3M arm's last-position state carries the tool family almost perfectly (93% vs 14% majority),
the digit presence at 99%, and length at 82%. Generation from the same arm is weak (free-running CE ~9
nats on this data), so the representation is far ahead of the decoder's output interface - the
SelectorFirst premise, measured on the real arm rather than a from-scratch tiny model.

## 3. Lean validation

`research/proofs/super-transformers/29_collision.lean`: `~/.elan/bin/lean 29_collision.lean` ->
**exit 0** (core Lean, no Mathlib).

- `collision`: a deterministic probe cannot be right on two rows with the same feature and different
  labels.
- `countP_beq_le_one`: for distinct labels, a probe over a shared feature gets at most one right - the
  probe accuracy is a lower bound on what the feature separates, not a property of the probe.

## 4. Measured / modelled / open

**Measured:** corpus 4389; family .934, has_digit .994, long .818 (3 seeds); Lean 29 exit 0.

**Modelled:** with family nearly perfectly decodable, the remaining bottleneck for tool selection is the
output interface (grammar + byte generation), not the representation - which is why span/selector
mechanisms kept the right information but failed on localization.

**Open:** using the probe as a training signal (auxiliary family loss) on the real arm; a downstream task
that consumes the probe instead of the decoder; SelectorFirst LME-side (blocked).
