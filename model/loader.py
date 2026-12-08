"""Load a Rebar arm without knowing its shape.

An arm records the architecture it was trained with in its `arm_kw` entry, so
this reads that instead of hardcoding it. Checkpoints written before that
entry existed fall back to the shipped defaults, which are the ones every
published arm uses.

    from loader import load_arm
    model, ck = load_arm("models/rebar-intent-v3d.pt")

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


def load_arm(path, device="cpu"):
    """Return (model, checkpoint dict). Raises FileNotFoundError with the
    expected download hint when the arm is missing."""
    import torch

    if not os.path.exists(path):
        raise FileNotFoundError(
            "%s is not there. Download it with scripts/bootstrap.sh, or fetch "
            "it by hand from https://github.com/emiliano-go/rebar/releases "
            "(rebar-intent-v3d.pt, 11.8 MB)." % path)

    from v6 import Rebar6

    ck = torch.load(path, map_location="cpu", weights_only=False)
    kw = dict(DEFAULTS)
    recorded = ck.get("arm_kw") or {}
    if isinstance(recorded, dict):
        kw.update({k: v for k, v in recorded.items() if k in DEFAULTS})

    d = kw.pop("d")
    layers = kw.pop("layers")
    model = Rebar6(d=d, layers=layers, **kw)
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
    ck["_load_report"] = {"missing": list(missing), "unexpected": list(unexpected)}
    return model, ck


def describe(path):
    """Metadata a person wants before trusting a file: parameter count, size
    on disk, and the architecture it was trained with."""
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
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

    target = sys.argv[1] if len(sys.argv) > 1 else "models/rebar-intent-v3d.pt"
    print(json.dumps(describe(target), indent=2))
