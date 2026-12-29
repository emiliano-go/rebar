#!/usr/bin/env python3
"""Check Python/Rust trainer heads vs serving ONNX+Rust encoder outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training import rust_fit  # noqa: E402


def _fit_state(folder: Path, head_map: dict[str, str],
               add_pooler: bool) -> tuple[dict, Tokenizer]:
    state = {}
    for key, value in load_file(folder / "model.safetensors").items():
        key = key.removeprefix("bert.").removeprefix("roberta.")
        state["encoder." + key] = value
    head = load_file(folder / "head.safetensors")
    for k, v in head.items():
        state[head_map.get(k, k)] = v
    if add_pooler:
        state["encoder.pooler.dense.weight"] = state.pop("pooler.weight")
        state["encoder.pooler.dense.bias"] = state.pop("pooler.bias")
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(128, strategy="only_second")
    return state, tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", type=Path,
                    default=Path("/data/agent-work/grounded_training/candidate_a"))
    ap.add_argument("--out", type=Path,
                    default=Path("/data/agent-work/grounded_training/candidate_a_parity.json"))
    args = ap.parse_args()
    base = args.candidate
    # serving models must be loaded with candidate model folders; keep the ONNX
    # export path on production (same frozen backbones).
    from model import rust_encoder
    from organ.grounded import engine
    import organ.grounded.choose as choose
    rust_encoder.MODELS = base / "models" / "rust"
    if (base / "onnx").exists():
        rust_encoder.ONNX_ROOT = base / "onnx"
    choose.VERIFIER = base / "models_rust_new" / "verifier"
    engine._models.cache_clear()
    reader, ranker, verifier = engine._models()

    pairs = [("What did Mira carry?", "Mira carried three letters."),
             ("Where is the workshop?", "The workshop is at the north office.")]
    report = {}

    # Ranker parity
    folder = base / "models" / "rust" / "ranker"
    state, tok = _fit_state(folder, {}, True)
    rows = []
    for q, text in pairs:
        enc = tok.encode(q, text)
        rows.append({"i": enc.ids, "t": enc.type_ids})
    trainer = rust_fit.predict(state, rows, "classifier", first=True).reshape(-1)
    serving = np.asarray([float(ranker(q, [text])[0]) for q, text in pairs])
    report["ranker_max_abs_diff"] = float(np.max(np.abs(trainer - serving)))

    # Verifier parity
    folder = base / "models_rust_new" / "verifier"
    state, tok = _fit_state(folder, {}, True)
    rows = []
    for q, text in pairs:
        enc = tok.encode(q, text)
        rows.append({"i": enc.ids, "t": enc.type_ids})
    trainer = rust_fit.predict(state, rows, "classifier", first=True).reshape(-1)
    serving = np.asarray([float(verifier(q, [text])[0]) for q, text in pairs])
    report["verifier_max_abs_diff"] = float(np.max(np.abs(trainer - serving)))

    # Reader parity: compare full token logits from trainer and serving layer.
    folder = base / "models" / "rust" / "reader"
    state, tok = _fit_state(folder, {"qa_outputs.weight": "span.weight",
                                     "qa_outputs.bias": "span.bias"}, False)
    q, text = pairs[0]
    enc = tok.encode(q, text)
    rows = [{"i": enc.ids, "t": enc.type_ids}]
    trainer = rust_fit.predict(state, rows, "span", tokens=True)
    # serving Encoder.states returns hidden states; apply qa_outputs layer
    cenc = reader.tokenizer.encode(q, text)
    hidden = reader.states([cenc])[0]
    serving_logits = reader.layer("qa_outputs", hidden)
    n = min(trainer.shape[1], serving_logits.shape[1])
    report["reader_max_abs_diff"] = float(np.max(np.abs(
        trainer.reshape(-1, 2)[:n] - serving_logits[:n])))

    report["pass"] = all(
        report[k] <= 0.05 for k in
        ("ranker_max_abs_diff", "verifier_max_abs_diff", "reader_max_abs_diff"))
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
