"""How far the model may look back, as one setting.

The window is a construction-time property of the model: it decides how many
keys each tile carries and how far the attention mask lets a byte see. Changing
it therefore cannot be done after the fact, so this module exists to answer one
question for every caller that builds a model: *what window should I build?*

This is the compatibility face of :mod:`core_py.window_profiles`, which owns
the two concepts this file used to blur: the trained attention window and the
document context budget. Everything here keeps its old name and return type;
new code should import from ``core_py.window_profiles`` and get the profile
record (trained or extrapolated, checkpoint and dump) rather than a bare
number.

Resolution order, first hit wins:

    REBAR_WINDOW                     environment (tests, one-off runs)
    settings.json  "window"          the user's choice, next to their records
    built-in default                 what the arm was trained with

The value is clamped for the legacy callers: a typo must not build a model
carrying 10 million keys. A window larger than the one the weights were trained
with is allowed by ``configured`` (the old contract), but it is extrapolation
and ``describe`` says so; the profile API refuses it unless asked explicitly.
"""
import json
import os

from core_py import window_profiles as _profiles

DEFAULT = _profiles.ATTENTION_DEFAULT
BASELINE = _profiles.ATTENTION_BASELINE
TRAINED = tuple(sorted(_profiles.ATTENTION_TRAINED))
DOCUMENT_CHOICES = tuple(sorted(_profiles.DOCUMENT_CHOICES))
DOCUMENT_DEFAULT = _profiles.DOCUMENT_DEFAULT
MIN = 64
MAX = 32768        # 4x the largest reach anyone has measured a use for
SETTING = _profiles.LEGACY_SETTING

# Re-exported so the callers that resolved a settings path through this module
# (and the tests that isolate themselves with REBAR_SETTINGS_FILE) keep one
# implementation.
_default_data_root = _profiles._default_data_root
settings_path = _profiles.settings_path
save_settings = _profiles.save_settings


def clamp(value):
    """A window that is usable, or the default if the value is not a number."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return DEFAULT
    return max(MIN, min(MAX, number))


def configured(data_root=None, default=DEFAULT):
    """The attention window to build with, given the environment and the user's file.

    Legacy contract: an explicit choice is honoured even when it is not a
    trained profile (that is how a measurement widens the window), and only the
    numeric range is clamped. Callers that must not run an extrapolation use
    ``window_profiles.attention_profile``, which refuses it by default.
    """
    requested, _ = _profiles._requested_attention(data_root)
    if requested is None:
        return clamp(default)
    try:
        return _profiles.attention_profile(
            data_root, trained=None, allow_extrapolated=True)["window"]
    except _profiles.WindowProfileError:
        return clamp(default)


def profile(data_root=None, trained=None, requirement=None, hardware=None):
    """The attention profile record (window, trained flag, checkpoint, dump).

    `trained` is the loaded arm's own window, passed only by a caller that has
    read a checkpoint. A status view leaves it None: it describes what is
    selected, not what some assumed arm was trained at.
    """
    return _profiles.attention_profile(data_root, trained=trained,
                                       requirement=requirement,
                                       hardware=hardware)


def document(data_root=None, requirement=None, hardware=None):
    """The document context profile. Not an attention window."""
    return _profiles.document_profile(data_root, requirement=requirement,
                                      hardware=hardware)


def describe(data_root=None, trained=None):
    """One line for a log or a status command."""
    return _profiles.describe(data_root, trained=trained)
