# Cycle 4: SelectorFirst LME-side and the Selector-as-Critic probe

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no training on benchmark data.

## 1. SelectorFirst on LME rows - blocked, with the constraint named

I could not locate a saved LME row set with real candidate pools inside this worktree or its accessible
scratch space (`/data/agent-work/tmp` has only older LME run directories from 2026-12-18 with per-case
folders, no candidate pool). Running the official benchmark to manufacture rows is out of scope here, and
reading LME test labels to build a ranking probe is the "answer lookup" the owner's constraint forbids. So
the predicted `r@25 >= .25` (kill below .15) is **not measured** by me; it needs the test agent that owns
the saved-rows artifact.

What is measured on the proxy (frozen arm, 80 intent rows, 25 candidates, CE scoring):

| Candidate pool | r@1 | r@5 | mean rank | random mean rank |
|---|---|---|---|---|
| Random distractors | .9125 | .95 | 2.16 | 13.0 |
| Hard distractors (nearest string) | **.8625** | .95 | 2.19 | 13.0 |

The hard-negative `r@1 >= .6` confirmation holds at .8625. Absence detection stays weak (AUC .6375), so
abstention should remain with the verifier organ, as agreed.

## 2. Selector-as-Critic (18): the bootstrap precondition is absent

Probe `probe_star.py`: 60 intent train rows, 4 sampled candidates each (temperature 0.8, max 20 bytes),
exact match against the gold target, then selector ranking of the samples when a winner exists.

| Quantity | Value |
|---|---|
| Rows with >=1 correct sample out of 4 | **11.7%** |
| Correct samples in total | 27 |
| Selector ranks a correct sample first when one exists | **100%** |
| Greedy exact match | 11.7% |

Reading:

- The selector is a *perfect* critic on the sets that contain a winner (top-1 = 100%), which is further
  support for SelectorFirst and for verifier-style use.
- But sampling 4 candidates finds winners at exactly the greedy rate (11.7%): there is almost no row where
  extra sampling discovers a winner the policy would not already produce. STaR reinforces what is sampled
  successfully; with ~7 winning rows out of 60 and no *new* winners, one round cannot move the policy by
  the predicted +5pp. The prediction is **not supported**, and I do not recommend spending a fine-tune on
  it as configured.
- To rescue the mechanism, the sampling distribution would have to be widened (higher temperature, top-p)
  or the winner supply would have to come from a verifier or a larger model's rollouts - the "no teacher"
  version at 3M has no fuel.

## 3. Status

| Item | State |
|---|---|
| SelectorFirst proxy | measured: hard-negative r@1 .8625, r@5 .95 |
| SelectorFirst LME-side | blocked (no saved rows / pool in this worktree) |
| Selector-as-Critic | precondition measured and absent at N=4, T=0.8 |
| 15 SchemaSpanDecode, 16 BlockRefine, 17 PrefixLedger | dispatched elsewhere, not duplicated here |

## 4. What is still worth doing

- Re-run the winner probe at a wider sampling temperature and N=8 to see whether the winner supply grows
  beyond greedy; if it stays at the greedy rate, self-training at 3M is closed.
- The selector's 100% top-1 among winner sets suggests a *verifier* role is the right use of the same
  computation: rank a manufactured candidate set and abstain by margin, which is exactly SelectorFirst.
