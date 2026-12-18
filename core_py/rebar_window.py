"""How far the model may look back, as one setting.

The window is a construction-time property of the model: it decides how many
keys each tile carries and how far the attention mask lets a byte see. Changing
it therefore cannot be done after the fact, so this module exists to answer one
question for every caller that builds a model: *what window should I build?*

Resolution order, first hit wins:

    REBAR_WINDOW                     environment (tests, one-off runs)
    settings.json  "window"          the user's choice, next to their records
    built-in default                 what the arm was trained with

The value is clamped: a typo must not build a model carrying 10 million keys.
A window larger than the one the weights were trained with is allowed, because
the user asked for that knob to exist, but it is extrapolation and the caller
that measures quality will see it.
"""
import json
import os

DEFAULT = 128      # what every shipped arm was trained with
MIN = 64
MAX = 32768        # 4x the largest reach anyone has measured a use for
SETTING = "window"

def _default_data_root():
    """The data root this process serves, never a hardcoded other user's.

    A process started for a workspace has REBAR_DATA_ROOT (and usually
    REBAR_CHAT_USER) in its environment. Falling back to the literal
    `~/.rebar/data/users/default` meant a user with no argument read the
    default workspace's setting - another person's choice on a multi-user
    install.
    """
    root = os.environ.get("REBAR_DATA_ROOT")
    user = (os.environ.get("REBAR_CHAT_USER") or "").strip()
    if root and user:
        return os.path.join(root, "users", user)
    if root:
        return root
    return os.path.join(os.path.expanduser("~"), ".rebar", "data",
                        "users", "default")


def settings_path(data_root=None):
    """The settings file this process should read.

    REBAR_SETTINGS_FILE wins outright so an isolated test never inherits the
    live model's choices; otherwise the file sits in the data root.
    """
    override = os.environ.get("REBAR_SETTINGS_FILE")
    if override:
        return override
    root = data_root or _default_data_root()
    return os.path.join(root, "settings.json")


def clamp(value):
    """A window that is usable, or the default if the value is not a number."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return DEFAULT
    return max(MIN, min(MAX, number))


def configured(data_root=None, default=DEFAULT):
    """The window to build with, given the environment and the user's file."""
    raw = os.environ.get("REBAR_WINDOW")
    if raw not in (None, ""):
        return clamp(raw)
    try:
        with open(settings_path(data_root)) as handle:
            data = json.load(handle)
    except Exception:
        return clamp(default)
    if isinstance(data, dict) and SETTING in data:
        return clamp(data[SETTING])
    return clamp(default)


def describe(data_root=None, trained=DEFAULT):
    """One line for a log or a status command."""
    want = configured(data_root, default=trained)
    if want > int(trained):
        return ("window %d (trained %d: extrapolated, quality measured per arm)"
                % (want, int(trained)))
    return "window %d (trained %d)" % (want, int(trained))
