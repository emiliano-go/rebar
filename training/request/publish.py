"""Choose the privacy cut of a trained request head and write its model folder.

  python -m training.request.publish RUN/request.safetensors OUT --scope S.jsonl...

`own` decides what may leave the house. The cut is the highest at which no more than LEAK of the
private questions kept out of training are called public. The real and hand-written questions play
no part in the choice; they are only scored at the cut, beside the word lists.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from organ.graph.assistant_turn import FOLDER as LIKE
from training import rust_fit
from training.request import labels
from training.request.train import ROOT, load, scope_rows

LEAK = 0.02


def chances(state, tokens, rows) -> np.ndarray:
    z = rust_fit.predict(state, [tokens.row(r["text"]) for r in rows], "own").astype(np.float64)
    z = np.exp(z - z.max(-1, keepdims=True))
    return z[:, 1] / z.sum(-1)


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("weights", type=Path)
    args.add_argument("out", type=Path)
    args.add_argument("--scope", type=Path, nargs="+", required=True)
    a = args.parse_args()
    state, tokens = load_file(a.weights), rust_fit.Tokens(64)
    held = [r for r in scope_rows(a.scope) if r["held"] and "own" in r]
    said = chances(state, tokens, held)
    private = np.sort(said[[r["own"] for r in held]])
    if len(private) < 30:
        raise SystemExit("only %d private questions kept out of training: too few to choose a cut by" % len(private))
    cut = float(min(0.5, private[int(LEAK * len(private))]))
    print("== cut %.4f from %d private and %d public questions" % (cut, len(private), len(held) - len(private)), flush=True)
    for name in ("real.jsonl", "hand_exam.jsonl"):
        rows = [r for r in load([ROOT / "eval/scope" / name]) if "own" in r]
        head, table = chances(state, tokens, rows) >= cut, np.array([labels.own(r["text"]) for r in rows])
        gold = np.array([r["own"] for r in rows])
        for who, got in (("head", head), ("words", table)):
            print("== %-16s %-5s private kept in %d/%d  public let out %d/%d" % (
                name, who, (got & gold).sum(), gold.sum(), (~got & ~gold).sum(), (~gold).sum()), flush=True)
    rust_fit.publish(state, LIKE, a.out)        # beside a served folder: its config, tokenizer and graph
    for kind in ("models", "onnx"):
        (a.out / kind / LIKE.name).rename(a.out / kind / "request")
    (a.out / "models" / "request" / "cut.json").write_text(json.dumps({"own": cut, "private": len(private)}))
    print("== WROTE", a.out / "models" / "request", flush=True)


if __name__ == "__main__":
    main()
