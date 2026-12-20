# AAP action ablations

Dev and heldout means; forced is the same baseline in every
row. Utility is the pre-registered cost matrix.

| variant | split | EM | F1 | judge | utility | actions |
|---|---|---|---|---|---|---|
| answer only | dev | 0.2699 | 0.3544 | 0.2747 | -0.3831 | {"answer": 411, "abstain": 4} |
| answer only | heldout | 0.2588 | 0.3582 | 0.2471 | -0.4471 | {"answer": 82, "abstain": 3} |
| + qualify | dev | 0.2241 | 0.3188 | 0.294 | -0.3133 | {"answer": 355, "qualify": 56, "abstain": 4} |
| + qualify | heldout | 0.2471 | 0.3382 | 0.2471 | -0.4 | {"answer": 72, "qualify": 10, "abstain": 3} |
| + abstain | dev | 0.2699 | 0.3545 | 0.2747 | -0.3831 | {"answer": 385, "abstain": 30} |
| + abstain | heldout | 0.2588 | 0.3591 | 0.2471 | -0.4471 | {"answer": 79, "abstain": 6} |
| + update (all superseding) | dev | 0.2386 | 0.3302 | 0.2602 | -0.412 | {"answer": 363, "update": 48, "abstain": 4} |
| + update (all superseding) | heldout | 0.2471 | 0.3509 | 0.2588 | -0.4235 | {"answer": 77, "abstain": 3, "update": 5} |
| + update (aggregate/synthesis/consensus) | dev | 0.2651 | 0.3496 | 0.2699 | -0.3928 | {"answer": 408, "update": 3, "abstain": 4} |
| + update (aggregate/synthesis/consensus) | heldout | 0.2588 | 0.3582 | 0.2471 | -0.4471 | {"answer": 82, "abstain": 3} |
| + update (state only) | dev | 0.241 | 0.3326 | 0.2627 | -0.4072 | {"answer": 365, "update": 46, "abstain": 4} |
| + update (state only) | heldout | 0.2471 | 0.3509 | 0.2588 | -0.4235 | {"answer": 77, "abstain": 3, "update": 5} |
| + qualify + abstain | dev | 0.2241 | 0.3189 | 0.294 | -0.3133 | {"answer": 329, "qualify": 56, "abstain": 30} |
| + qualify + abstain | heldout | 0.2471 | 0.3391 | 0.2471 | -0.4 | {"answer": 69, "qualify": 10, "abstain": 6} |
| full four actions (tuned thresholds) | dev | 0.1928 | 0.2948 | 0.2795 | -0.3422 | {"answer": 281, "qualify": 56, "update": 48, "abstain": 30} |
| full four actions (tuned thresholds) | heldout | 0.2353 | 0.3319 | 0.2588 | -0.3765 | {"answer": 64, "qualify": 10, "abstain": 6, "update": 5} |
