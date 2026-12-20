# Experiments - data synthesis

## E1 (PROPOSED) Verified multi-turn development set

From the official multi-turn items, record per turn: user message, function
catalogue, gold call, executed observation, state diff (before/after attributes).
Deliverable: a JSONL that any rules policy can be scored against with the
official checker. Cost: CPU minutes; no model.

## E2 (PROPOSED) Oracle-preserving stress variants

Following COVERT: add distractor functions from other BFCL items, paraphrase the
user turn without changing the gold call, inject a noisy tool return. Verify
that the gold call still passes the official checker after each variant. Report
how many variants remain oracle-preserving. Cost: CPU.

## E3 (PROPOSED) Provenance-labelled subset

Label every gold argument as utterance/observation/default/computed. Sample 100
items per category and check inter-annotator agreement between the rules
classifier and the simulator-derived labels. This is the measurement behind
finding 05's coverage target.

## E4 (NOT RUNNABLE HERE) DPO / SFT on synthesized data

Requires GPU training and a base model with existing tool competence; out of
scope for this environment.
