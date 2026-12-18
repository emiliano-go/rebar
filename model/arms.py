"""The named model arms and the checkpoints they load from.

The shipped intent arm is read by the loader (model/) and by the organ's
default checkpoint (organ/, through organ/vocab); the legacy loop arm is
the training scripts' fallback. Naming each file once is what keeps the
served default and the documented one from drifting apart.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(os.path.dirname(HERE), "models")

#: The arm shipped in models/ for the served intent decoder.
SHIPPED_INTENT_ARM = "rebar-intent-v3d.pt"
SHIPPED_INTENT_CKPT = os.path.join(MODELS_DIR, SHIPPED_INTENT_ARM)

#: Pre-checkout default for the long-context loop scripts; REBAR_CKPT wins.
LEGACY_LOOP_CKPT = "/data/ornith-byte/rebar8_v7.pt"
