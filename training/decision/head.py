"""Train the decision head and compare it with the rules on states it never saw.

  python -m training.decision.head [--steps N]     train on GPU, evaluate, save
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from organ.graph.big_loop import RuleHead
from organ.graph.decision_text import view_text
from organ.graph.heads import ACTIONS
from organ.internal.next_step import ENCODER, MAX_LEN
from training.decision.states import states

OUT = Path(__file__).resolve().parents[2] / "models" / "decision_head"


class Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(ENCODER, local_files_only=True)
        self.out = nn.Linear(self.encoder.config.hidden_size, len(ACTIONS))

    def forward(self, views: list) -> torch.Tensor:
        pairs = [view_text(v) for v in views]
        batch = self.tokenizer([p[0] for p in pairs], [p[1] for p in pairs], truncation="longest_first",
                               max_length=MAX_LEN, padding=True, return_tensors="pt").to(self.out.weight.device)
        hidden = self.encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        return self.out((hidden * mask).sum(1) / mask.sum(1))


@torch.no_grad()
def predict(model: Head, rows: list) -> list[str]:
    model.eval()
    out: list[str] = []
    for i in range(0, len(rows), 64):
        out += [ACTIONS[j] for j in model([v for v, _ in rows[i:i + 64]]).argmax(-1).tolist()]
    return out


def scores(rows: list, said: list[str]) -> dict:
    """False finish gives half an answer; a missed finish wastes moves. Both count."""
    right = [a == b for (_, a), b in zip(rows, said)]
    not_done = [b for (_, a), b in zip(rows, said) if a != "finish"]
    done = [b for (_, a), b in zip(rows, said) if a == "finish"]
    per = {a: round(sum(r for (_, t), r in zip(rows, right) if t == a) / max(1, sum(t == a for _, t in rows)), 3)
           for a in ACTIONS if any(t == a for _, t in rows)}
    return {"right": round(sum(right) / len(rows), 3),
            "said_done_too_early": round(not_done.count("finish") / max(1, len(not_done)), 3),
            "missed_done": round(1 - done.count("finish") / max(1, len(done)), 3), "per_action": per}


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--steps", type=int, default=4000)
    args.add_argument("--batch", type=int, default=32)
    a = args.parse_args()
    torch.manual_seed(1)
    data = states(a.steps * a.batch, seed=1)
    seen_test, held_test = states(3000, seed=777), states(3000, seed=778, held=True)
    model = Head().to("cuda")
    model.train()
    optim = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": 5e-5},
                               {"params": model.out.parameters(), "lr": 1e-3}], weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optim, [5e-5, 1e-3], total_steps=a.steps, pct_start=0.1,
                                                   anneal_strategy="linear")
    started = time.time()
    for step in range(a.steps):
        chunk = data[step * a.batch:(step + 1) * a.batch]
        truth = torch.tensor([ACTIONS.index(x) for _, x in chunk], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = nn.functional.cross_entropy(model([v for v, _ in chunk]).float(), truth)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        schedule.step()
        if (step + 1) % 500 == 0:
            print("== step %d loss %.4f %.0fs" % (step + 1, float(loss), time.time() - started), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, OUT / "head.pt")
    report = {}
    for name, rows in (("seen", seen_test), ("unseen", held_test)):
        rules = RuleHead()
        report[name] = {"head": scores(rows, predict(model, rows)),
                        "rules": scores(rows, [rules.decide(v).action for v, _ in rows])}
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
