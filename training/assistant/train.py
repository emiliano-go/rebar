"""Train the assistant-intent classifier (encoder and head together).

  python -m training.assistant.train
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from model.rust_encoder import MODELS
from organ.graph.assistant_turn import FOLDER as MODEL, INTENTS
from training import rust_fit
from training.decision import toolace

ROOT = Path(__file__).resolve().parents[2]
ENCODER = rust_fit.ENCODER
PHRASES = Path(__file__).with_name("phrases.json")
_SLANG = (("what", "wat"), ("you are", "ur"), ("your", "ur"), ("you", "u"), ("what's", "whats"),
          ("today's", "todays"), ("please", "pls"), ("are", "r"), ("how do", "how do"),
          ("about", "abt"), ("thanks", "thx"), ("'", ""))


def noisy(text: str, rng: random.Random) -> str:
    for old, new in _SLANG:
        if rng.random() < 0.3:
            text = text.replace(old, new)
    if rng.random() < 0.3:
        text = text.rstrip("?.!")
    if rng.random() < 0.15 and len(text) > 6:  # a dropped letter
        at = rng.randrange(1, len(text) - 1)
        text = text[:at] + text[at + 1:]
    return rng.choice(["", "", "", "hey ", "ok ", "um ", "so "]) + text


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=Path, help="scratch model folder (default: the served one, and its export)")
    out = args.parse_args().out
    rng = random.Random(1)
    seed = np.random.default_rng(1)
    phrases = json.loads(PHRASES.read_text())
    real = [t for tools, turns in toolace.conversations(False)[:4000]
            for t in [turns[0]["value"].lower()] if len(t.split()) <= 16]
    data = {k: list(dict.fromkeys(v)) for k, v in phrases.items()}
    data["other"] += rng.sample(real, min(len(real), 1500))
    held = {k: set(rng.sample(v, max(5, len(v) // 10))) for k, v in data.items()}
    train = [(x, INTENTS.index(k)) for k, v in data.items() for x in v if x not in held[k]]
    counts = np.array([sum(y == i for _, y in train) for i in range(len(INTENTS))], dtype=np.float32)
    weight = np.sqrt(counts.sum() / (len(INTENTS) * counts)).tolist()
    tokens = rust_fit.Tokens(48)
    state = {**rust_fit.base_weights(ENCODER), **rust_fit.new_head("intent", 384, len(INTENTS), seed)}
    steps = 6 * len(train) // 48

    def batches():
        for _ in range(steps):
            chunk = rng.sample(train, 48)
            yield [{"kind": "class", "rows": [tokens.row(noisy(x, rng)) for x, _ in chunk],
                    "head": "intent", "gold": [y for _, y in chunk], "classes": weight}]

    started = time.time()
    state = rust_fit.fit(state, batches(), encoder_lr=4e-5, head_lr=1e-3, steps=steps)
    for k, items in held.items():
        logits = rust_fit.predict(state, [tokens.row(x) for x in sorted(items)], "intent")
        chances = np.exp(logits - logits.max(-1, keepdims=True))
        chances /= chances.sum(-1, keepdims=True)
        right = int(((chances.argmax(-1) == INTENTS.index(k)) & (chances.max(-1) >= 0.8)).sum())
        print(f"== {k} {right}/{len(items)}", flush=True)
    served = out is None
    rust_fit.save_serving(state, MODEL if served else out,
                          onnx=ROOT / "models_onnx" / "assistant_intent" if served else None,
                          like=MODELS / "embedder")
    print(f"== DONE {len(train)} examples {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
