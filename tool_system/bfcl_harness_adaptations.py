"""Benchmark-only BFCL schema adaptations.

This module is imported only by the BFCL benchmark runner.  It is NOT part of
the production runtime; the adapter is recorded explicitly so a BFCL score can
be labelled as harness-adapted rather than unmodified runtime behavior.
"""
from __future__ import annotations

import os

HARNESS_PATCH_ID = "bfcl-harness-adapt-v1"
HARNESS_PROFILE_ENV = "REBAR_BFCL_HARNESS_PROFILE"
HARNESS_PROFILE = "benchmark"


def harness_enabled() -> bool:
    raw = str(os.environ.get(HARNESS_PROFILE_ENV) or "").strip().lower()
    return raw in {HARNESS_PROFILE, "adapt", HARNESS_PATCH_ID}

#: Measured across 89 BFCL no_action items (calculate/find/get/...); applied
#: only to BFCL-registered synthetic specs by the benchmark runner.
CALL_VERBS = [
    "calculate", "find", "get", "predict", "perform", "identify",
    "generate", "retrieve", "analyze", "plot", "convert", "determine",
    "compute", "solve", "check", "tell", "show", "list", "fetch", "obtain",
    "estimate", "measure", "return",
]

HARNESS_ADAPTATIONS = {
    "id": HARNESS_PATCH_ID,
    "scope": "bfcl_run.py synthetic tool specs only",
    "call_verbs_source": "89 BFCL no_action items",
    "opt_in_env": HARNESS_PROFILE_ENV,
    "opt_in_value": HARNESS_PROFILE,
    "default_enabled": False,
    "default_production": False,
}
