"""Load a Rebar arm without knowing its shape.

An arm records the architecture it was trained with in its `arm_kw` entry, so
this reads that instead of hardcoding it. Checkpoints written before that
entry existed fall back to the shipped defaults, which are the ones every
published arm uses.

    from loader import load_arm
    model, ck = load_arm(SHIPPED_INTENT_CKPT)

The model comes back in eval mode on CPU with gradients off. It is a byte
model: you feed `torch.tensor([[b for b in text.encode()]])` and read the
next-byte logits. Constrained decoding, grammar and the copy gate live in
tool_system/, and that is the layer you want for turning text into a command;
this module only puts the weights in memory.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from arms import SHIPPED_INTENT_ARM, SHIPPED_INTENT_CKPT  # noqa: E402

# The architecture every published arm uses: 3,079,826 parameters.
DEFAULTS = {
    "d": 128,
    "layers": 8,
    "levels": 4,
    "gdn2": True,
    "use_index": False,
    "exact_every": 4,
    "moe": True,
    "zp": True,
    "window": 128,
}

# Keys Rebar6's constructor takes directly. Anything else in `arm_kw` is
# either geometry set on the built model or metadata this module does not own.
CTOR_KEYS = frozenset({
    "vocab", "d", "layers", "heads", "window", "sinks", "levels", "branch",
    "gdn2", "use_index", "exact_every", "moe", "zp", "tile", "copy_ngram",
    "pointer_head", "alpha_open",
})

# Geometry Rebar6 reads as attributes rather than constructor arguments
# (training/train_intent.set_geometry sets these after the build). They are
# applied before the weights load, because a checkpoint's carry, join width,
# key order and summary slots decide what those weights mean.
GEOMETRY_KEYS = frozenset({
    "carry", "win_kv", "key_order", "detach_carry", "sink_tiles",
    "summary_tiles", "summary_rate", "summary_rates", "recon_weight",
})


def _summary_conv(model, state, recorded):
    """The compressor a checkpoint's summary_conv.* weights need.

    strict=False would otherwise drop those weights without a word: the model
    would truncate its carry while the record still said it summarised. Returns
    None when the checkpoint carries no compressor.
    """
    if not any(k.startswith("summary_conv.") for k in state):
        return None
    slots = int(recorded.get("summary_tiles", 0) or 0)
    if slots <= 0:
        raise ValueError(
            "checkpoint carries summary_conv weights but arm_kw records no "
            "summary_tiles: loading it with strict=False would silently drop "
            "the compressor. Record summary_tiles/summary_rate in arm_kw, or "
            "strip the weights.")
    heads = max(1, int(getattr(model.blocks[0], "h", 1) or 1))
    hd = int(getattr(model, "d", 0)) // heads
    if hd <= 0:
        raise ValueError(
            "cannot size summary_conv: model width %r over %d heads"
            % (getattr(model, "d", None), heads))
    from carry import SummaryConv
    rate = int(recorded.get("summary_rate", 2) or 2)
    rates = recorded.get("summary_rates") or None
    return SummaryConv(hd, rate, rates=rates)


def load_arm(path, device="cpu"):
    """Return (model, checkpoint dict). Raises FileNotFoundError with the
    expected download hint when the arm is missing."""
    import torch

    if not os.path.exists(path):
        raise FileNotFoundError(
            "%s is not there. Download it with scripts/bootstrap.sh, or fetch "
            "it by hand from https://github.com/emiliano-go/rebar/releases "
            "(asset %s)." % (path, SHIPPED_INTENT_ARM))

    from v6 import Rebar6

    ck = torch.load(path, map_location="cpu", weights_only=True)
    kw = dict(DEFAULTS)
    geometry = {}
    ignored = {}
    recorded = ck.get("arm_kw") or {}
    if isinstance(recorded, dict):
        for key, value in recorded.items():
            if key in CTOR_KEYS:
                kw[key] = value
            elif key in GEOMETRY_KEYS:
                geometry[key] = value
            else:
                # Preserved and reported rather than dropped: a key this
                # loader does not know is a fact about the arm, and the
                # caller can see it instead of trusting a silent default.
                ignored[key] = value

    d = kw.pop("d")
    layers = kw.pop("layers")
    model = Rebar6(d=d, layers=layers, **kw)
    for key, value in geometry.items():
        setattr(model, key, list(value or []) if key == "summary_rates"
                else value)
    conv = _summary_conv(model, ck.get("model") or {}, recorded)
    if conv is not None:
        model.summary_conv = conv
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)

    gates = ck.get("gates") or {}
    if gates and hasattr(model, "gates"):
        for name, value in gates.items():
            if name in model.gates.names:
                model.gates.open_(name, value=value)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if device != "cpu":
        model.to(device)

    # A short checkpoint note beats a silent strict=False: an arm that lost
    # its index organs on purpose is expected to report exactly those.
    ck["_load_report"] = {"missing": list(missing),
                          "unexpected": list(unexpected),
                          "ignored_arm_kw": sorted(ignored)}
    return model, ck


def describe(path):
    """Metadata a person wants before trusting a file: parameter count, size
    on disk, and the architecture it was trained with."""
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=True)
    state = ck.get("model") or {}
    params = sum(v.numel() for v in state.values() if hasattr(v, "numel"))
    return {
        "path": path,
        "bytes": os.path.getsize(path),
        "parameters": params,
        "arch": ck.get("arm_kw") or dict(DEFAULTS),
        "steps": ck.get("steps"),
        "base": ck.get("base"),
        "keys": sorted(k for k in ck if not k.startswith("_")),
    }


if __name__ == "__main__":
    import json

    target = sys.argv[1] if len(sys.argv) > 1 else SHIPPED_INTENT_CKPT
    print(json.dumps(describe(target), indent=2))
