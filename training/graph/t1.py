"""T1 comparison matrix: looped trunk vs parameter-matched non-looped control, 10M and 30M.

Writes one config per run under configs/graph/t1/ and nothing else. The pass/fail margin
is in every config (`gate`), so it is fixed before any run. Values here were chosen before
T1 ran; change them only by writing a new matrix version, never after seeing results.

Arms
- looped: prelude 1, shared core 2 run with mixed depth k in 1..4 (one-loop share 0.25),
  evaluated at k = 1..4.
- control: prelude 1, unshared core 4 at loops = 1, width shrunk so the parameter count
  matches the looped model within 1 percent. Trained and evaluated at loops = 1 only.
Binding: grammar, pointer, hybrid. Only grammar has a training loss in this version; the
pointer and hybrid configs are written, and train.py refuses them with binding_not_implemented.

Usage: python -m training.graph.t1 [--root /data/agent-work/graph-t1] [--steps N]
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from model.looped.trunk import LoopedTrunk, TrunkConfig, parameter_count
from training.graph.train import DEFAULT_CONFIG, _merge, config_hash

SIZES: dict[str, dict[str, Any]] = {
    # looped width/heads; lr is fixed per size before any run.
    "10m": {"dim": 424, "heads": 4, "lr": 3e-3},
    "30m": {"dim": 784, "heads": 8, "lr": 1.5e-3},
}
BINDINGS = ("grammar", "pointer", "hybrid")
SEEDS = (0, 1, 2)
TRAIN_BATCH = 8  # batch 16 ran out of memory on the shared 8 GB card (bench, 10M looped)
MAX_PARAM_GAP = 0.01

GATE: dict[str, Any] = {
    "metric": "call_set_exact",
    "split": "heldout_schema",
    "k": [1, 2, 3, 4],
    "margin": 0.05,             # looped mean (over k and seeds) minus control mean must be >= this
    "max_family_drop": 0.02,    # on heldout_family, looped must not trail control by more
    "seeds": 3,
}


def _params(dim: int, heads: int, core: int, looped: bool) -> int:
    return parameter_count(LoopedTrunk(TrunkConfig(vocab=259, dim=dim, heads=heads, prelude=1,
                                                   core=core, coda=1, looped=looped,
                                                   conditioned=looped)))


def matched_control_dim(looped_dim: int, looped_heads: int, target: int) -> tuple[int, int]:
    """Width (a multiple of heads) for a 4-block control closest to the looped parameter count."""
    best = None
    step = looped_heads
    for dim in range(step, looped_dim + 1, step):
        n = _params(dim, looped_heads, core=4, looped=False)
        gap = abs(n - target) / target
        if best is None or gap < best[2]:
            best = (dim, n, gap)
    assert best is not None and best[2] <= MAX_PARAM_GAP, best
    return best[0], best[1]


def arms(steps: int, root: Path) -> list[dict[str, Any]]:
    out = []
    for size, spec in SIZES.items():
        looped_cfg = dict(dim=spec["dim"], heads=spec["heads"], core=2)
        target = _params(spec["dim"], spec["heads"], core=2, looped=True)
        c_dim, c_params = matched_control_dim(spec["dim"], spec["heads"], target)
        for arm in ("looped", "control"):
            for binding in BINDINGS:
                for seed in SEEDS:
                    if arm == "looped":
                        model = {"dim": spec["dim"], "heads": spec["heads"], "prelude": 1,
                                 "core": 2, "coda": 1, "looped": True, "conditioned": True}
                        one_loop = 0.1
                        eval_loops = [1, 2, 3, 4]
                    else:
                        model = {"dim": c_dim, "heads": spec["heads"], "prelude": 1,
                                 "core": 4, "coda": 1, "looped": False, "conditioned": False}
                        one_loop = 1.0
                        eval_loops = [1]
                    name = f"{size}_{arm}_{binding}_s{seed}"
                    cfg = _merge(DEFAULT_CONFIG, {})
                    cfg.update({
                        "name": name, "seed": seed, "threads": 4, "binding": binding,
                        "model": {**cfg["model"], **model},
                        "train": {**cfg["train"], "steps": steps, "batch": TRAIN_BATCH,
                                  "lr": spec["lr"], "one_loop_share": one_loop,
                                  "mixed_after": 0.5, "grad_checkpoint": arm == "looped",
                                  "max_seq": 2048, "log_every": 100,
                                  "amp": True,
                                  "checkpoint_every": 500},
                        "data": {"split": "train", "traces": 0, "data_seed": 1,
                                 "dir": str(root / "data")},
                        "out_dir": str(root / "runs" / name),
                        "gate": copy.deepcopy(GATE),
                        "eval": {"loops": eval_loops, "splits": ["heldout_schema", "heldout_family"]},
                        "matrix": {"size": size, "arm": arm, "looped_dim": spec["dim"],
                                   "control_dim": c_dim, "looped_params": target,
                                   "control_params": c_params},
                    })
                    cfg["matrix"]["config_hash"] = config_hash(cfg)
                    out.append(cfg)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="/data/agent-work/graph-t1")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--configs", default=str(Path(__file__).resolve().parents[2] / "configs/graph/t1"))
    args = parser.parse_args(argv)
    out = Path(args.configs)
    out.mkdir(parents=True, exist_ok=True)
    for cfg in arms(args.steps, Path(args.root)):
        (out / f"{cfg['name']}.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(list(out.glob('*.json')))} configs to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
