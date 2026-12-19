"""Fine-tune rebar8_v6_clean.pt as the intent decoder (build-order item 2).

Task: messy user text -> canonical doorman command, byte-level SFT. The skill
must live in WEIGHTS (the shipped-skill doctrine), so the persistent index is
OFF both here and at inference: canonical commands repeat heavily across
training streams and a live index would become load-bearing, which a fresh
session would not reproduce.

Stream format (matches intent_decode.py exactly):
  [EOT] <text> \n tool> <target> \n [EOT] <text> \n tool> <target> \n ...

Eval during training: val CE + greedy-decode exact accuracy on held-out
examples (the metric that matters; CE is only a proxy).
"""
from intent_core import *  # noqa: F401,F403
from intent_core import (_os, _sys, _HERE, _REPO, _ecl, _summary_rates_arg, _make_stepper, _decode_repfill)  # noqa: F401
from intent_loss import *  # noqa: F401,F403
from intent_loss import (_stacked_long)  # noqa: F401
from intent_cli import *  # noqa: F401,F403
from intent_cli import (_parse_args)  # noqa: F401
from intent_prep import *  # noqa: F401,F403
from intent_prep import (_STOP_REQUESTED, _prepare, _train_loop)  # noqa: F401



if __name__ == "__main__":
    main()
