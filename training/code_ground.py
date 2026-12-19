"""Compatibility shim: the copy gate moved to ``core_py/code_ground.py``.

The gate is production routing now (the gates and the fallback read it), so
its one implementation lives in the system layer. This module keeps the
training eval and ``code_ground_test`` importing the same names they always
did, without a second copy that could drift.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core_py.code_ground import (  # noqa: E402,F401
    FILLER, KINDS, PATHLIKE, VERBS, ground_proposal, model_path,
    normalise_command, proposal_kind, rename_tail, repair, source_kind,
    source_slots, unglue, vocab_from_files, words)
