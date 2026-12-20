# AAP on real Rebar LongMemEval rows

Answer-act policy (answer / update / qualify / abstain) over the
multi-view support graph, measured against forced answering on
the same rows.  Local judge is the deterministic proxy; no GPU,
model server or API judge was used.

## Overall

| policy | EM | F1 | judge | utility | judge (answerable) | judge (abstention) |
|---|---|---|---|---|---|---|
| forced | 0.268 | 0.3544 | 0.266 | -0.4 | 0.2787 | 0.0667 |
| organ (multi-view select) | 0.294 | 0.3667 | 0.34 | -0.124 | - | - |
| AAP | 0.2 | 0.3011 | 0.276 | -0.348 | 0.2872 | 0.1 |

n = 500 (470 answerable, 30 abstention); AAP actions: {"answer": 345, "qualify": 66, "update": 53, "abstain": 36}

Paired utility delta AAP - forced: {"mean": 0.052, "ci95": [0.012, 0.092], "n": 500, "wins": 51, "losses": 11, "ties": 438}

## Heldout (thresholds frozen from dev)

| policy | EM | F1 | judge | utility |
|---|---|---|---|---|
| forced | 0.2588 | 0.3582 | 0.2471 | -0.4706 |
| organ | 0.3176 | 0.4082 | 0.3765 | -0.0706 |
| aap | 0.2353 | 0.3319 | 0.2588 | -0.3765 |

Paired utility delta AAP - forced (heldout): {"mean": 0.0941, "ci95": [0.0412, 0.1588], "n": 85, "wins": 11, "losses": 0, "ties": 74}

## Action focus

| action | n | forced judge | AAP judge | forced EM | AAP EM | alt contains gold | abstention cases |
|---|---|---|---|---|---|---|---|
| qualify | 66 | 24 | 32 | 20 | 0 | 27 | 2 |
| update | 53 | 17 | 12 | 15 | 1 | 0 | 1 |
| abstain | 36 | 2 | 3 | 0 | 0 | 0 | 3 |

## Controls

- leakage (gold-derived fields mutated): {"rows_checked": 493, "decisions_changed": 0}
- candidate-order shuffle: {"rows_checked": 493, "decisions_changed": 0}
- pool oracle (gold picks the best candidate): {"n": 493, "em": 0.2921, "f1": 0.4038, "judge": 0.3185}

## Ablations

| variant | split | EM | F1 | judge | utility |
|---|---|---|---|---|---|
| answer only | dev | 0.2699 | 0.3544 | 0.2747 | -0.3831 |
| answer only | heldout | 0.2588 | 0.3582 | 0.2471 | -0.4471 |
| + qualify | dev | 0.2241 | 0.3188 | 0.294 | -0.3133 |
| + qualify | heldout | 0.2471 | 0.3382 | 0.2471 | -0.4 |
| + abstain | dev | 0.2699 | 0.3545 | 0.2747 | -0.3831 |
| + abstain | heldout | 0.2588 | 0.3591 | 0.2471 | -0.4471 |
| + update (all superseding) | dev | 0.2386 | 0.3302 | 0.2602 | -0.412 |
| + update (all superseding) | heldout | 0.2471 | 0.3509 | 0.2588 | -0.4235 |
| + update (aggregate/synthesis/consensus) | dev | 0.2651 | 0.3496 | 0.2699 | -0.3928 |
| + update (aggregate/synthesis/consensus) | heldout | 0.2588 | 0.3582 | 0.2471 | -0.4471 |
| + update (state only) | dev | 0.241 | 0.3326 | 0.2627 | -0.4072 |
| + update (state only) | heldout | 0.2471 | 0.3509 | 0.2588 | -0.4235 |
| + qualify + abstain | dev | 0.2241 | 0.3189 | 0.294 | -0.3133 |
| + qualify + abstain | heldout | 0.2471 | 0.3391 | 0.2471 | -0.4 |
| full four actions (tuned thresholds) | dev | 0.1928 | 0.2948 | 0.2795 | -0.3422 |
| full four actions (tuned thresholds) | heldout | 0.2353 | 0.3319 | 0.2588 | -0.3765 |

## Independent judge cross-check

{
 "n": 120,
 "independent_yes": 59,
 "local_judge_yes": 37,
 "independently_correct_changed_by_aap": 22,
 "changed_actions": {
  "qualify": 16,
  "update": 6
 },
 "changed_qids": [
  "3a704032",
  "945e3d21",
  "45dc21b6",
  "dfde3500",
  "26bdc477",
  "8a2466db",
  "06878be2",
  "195a1a1b",
  "caf03d32",
  "6b7dfb22",
  "57f827a0",
  "505af2f5",
  "b6025781",
  "e9327a54",
  "4c36ccef",
  "7e00a6cb",
  "fea54f57",
  "488d3006",
  "1b9b7252",
  "d596882b"
 ],
 "aap_local_yes_on_independent_no": 6,
 "aap_local_no_on_independent_yes": 24
}

## Residual

- Local judge is the deterministic proxy, not the official
  gpt-4o judge and not the independent 120-case judge; changed
  answer strings cannot be re-judged by either without an LLM.
- Masked/shuffled session variants were not re-run: only baseline
  rows exist in the collected pools.
- The policy is a rule system with thresholds tuned on dev; the
  heldout table is the honest estimate.
