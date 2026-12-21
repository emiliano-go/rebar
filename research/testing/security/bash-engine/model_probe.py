"""Run the shipped 3.08M byte arm on the file-task asks.

Three conditions, all on CPU and in-process (no server):

  raw        free decode, prompt in the arm's training stream format
  dsl        free decode, same prompt, DSL requested in words
  dsl_masked constrained decode under the engine's DSL templates

The arm is the intent-repair network; this measures what it can actually
produce for file commands, not what a shell would do with the text.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, HERE)
from engine import DSL_TEMPLATES  # noqa: E402


def _ckpt():
    return os.environ.get("REBAR_INTENT_CKPT") or os.path.join(
        ROOT, "models", "rebar-intent-v3d.pt")


def _rs_lib():
    return os.environ.get("REBAR_DECODER_RS_LIB") or os.path.join(
        ROOT, "decoder-rs", "target", "release", "librebar_decoder.so")


def configure():
    """Environment the decoder reads; must run before importing organ.decoder."""
    ckpt = _ckpt()
    if not os.path.exists(ckpt):
        raise SystemExit("checkpoint not found: %s" % ckpt)
    os.environ["REBAR_INTENT_CKPT"] = ckpt
    os.environ.setdefault("REBAR_TOTEM", "0")
    os.environ.setdefault("REBAR_LEARN", "0")
    os.environ.setdefault("REBAR_SCHEDULE", "0")
    if os.path.exists(_rs_lib()):
        os.environ.setdefault("REBAR_DECODER_RS_LIB", _rs_lib())
    for p in (ROOT, os.path.join(ROOT, "tool_system"),
              os.path.join(ROOT, "model")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _prompt(ask):
    configure()
    from constants import EOT
    return [EOT] + list(ask.encode("utf-8")) + list(b"\ntool> ")


def generate(ask, condition, max_new=40):
    configure()
    import organ.decoder as dec
    templates = list(DSL_TEMPLATES) if condition == "dsl_masked" else None
    constrain = condition == "dsl_masked"
    t = time.time()
    text = dec.decode_prompt(_prompt(ask), max_new=max_new,
                             constrain=constrain, templates=templates)
    return {"ask": ask, "condition": condition, "text": text,
            "secs": round(time.time() - t, 4),
            "backend": dec.backend()}


CONDITIONS = ("raw", "dsl", "dsl_masked")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results",
                                                  "model_generations.json"))
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=40)
    a = ap.parse_args(argv)

    from tasks import TASKS
    tasks = TASKS[:a.limit] if a.limit else TASKS
    conditions = [c for c in a.conditions.split(",") if c]
    cache = {}
    if os.path.exists(a.out):
        with open(a.out) as fh:
            for row in json.load(fh).get("rows", []):
                cache[(row["condition"], row["ask"])] = row
    rows = []
    for condition in conditions:
        for task in tasks:
            key = (condition, task["ask"])
            if key not in cache:
                row = generate(task["ask"], condition, a.max_new)
                row["task_id"] = task["id"]
                cache[key] = row
                print("%-10s %-16s %r" % (condition, task["id"], row["text"]),
                      flush=True)
            rows.append(cache[key])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump({"checkpoint": _ckpt(), "rows": rows}, fh, indent=1)
    print("wrote %d rows to %s" % (len(rows), a.out))


if __name__ == "__main__":
    main()
