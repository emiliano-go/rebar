"""Train the assistant-intent classifier (encoder and head together).

  python -m training.assistant.train
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from organ.graph.assistant_turn import ENCODER, INTENTS, MODEL
from training.decision import toolace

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
    rng = random.Random(1)
    torch.manual_seed(1)
    phrases = json.loads(PHRASES.read_text())
    real = [t for tools, turns in toolace.conversations(False)[:4000]
            for t in [turns[0]["value"].lower()] if len(t.split()) <= 16]
    data = {k: list(dict.fromkeys(v)) for k, v in phrases.items()}
    data["other"] += rng.sample(real, min(len(real), 1500))
    held = {k: set(rng.sample(v, max(5, len(v) // 10))) for k, v in data.items()}
    train = [(x, INTENTS.index(k)) for k, v in data.items() for x in v if x not in held[k]]
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
    encoder = AutoModel.from_pretrained(ENCODER, local_files_only=True).to("cuda").train()
    head = torch.nn.Linear(encoder.config.hidden_size, len(INTENTS)).to("cuda")
    counts = torch.tensor([sum(y == i for _, y in train) for i in range(len(INTENTS))]).float()
    weight = (counts.sum() / (len(INTENTS) * counts)).sqrt().to("cuda")
    optim = torch.optim.AdamW([{"params": encoder.parameters(), "lr": 4e-5},
                               {"params": head.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = 6 * len(train) // 48
    schedule = torch.optim.lr_scheduler.OneCycleLR(optim, [4e-5, 1e-3], total_steps=steps,
                                                   pct_start=0.1, anneal_strategy="linear")

    def forward(texts: list[str]) -> torch.Tensor:
        batch = tokenizer(texts, truncation=True, max_length=48, padding=True,
                          return_tensors="pt").to("cuda")
        hidden = encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        return head((hidden * mask).sum(1) / mask.sum(1))

    started = time.time()
    for step in range(steps):
        chunk = rng.sample(train, 48)
        loss = torch.nn.functional.cross_entropy(
            forward([noisy(x, rng) for x, _ in chunk]),
            torch.tensor([y for _, y in chunk], device="cuda"), weight=weight)
        optim.zero_grad()
        loss.backward()
        optim.step()
        schedule.step()
    encoder.eval()
    with torch.inference_mode():
        for k, items in held.items():
            texts = sorted(items)
            out = forward(texts).softmax(-1)
            sure, best = out.max(-1)
            right = sum(int(b) == INTENTS.index(k) and float(s) >= 0.8 for s, b in zip(sure, best))
            print(f"== {k} {right}/{len(texts)}", flush=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": {k: v.cpu() for k, v in encoder.state_dict().items()},
                "head": {k: v.cpu() for k, v in head.state_dict().items()}}, MODEL)
    print(f"== DONE {len(train)} examples {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
