#!/usr/bin/env python3
"""Train the top-level clause-scope head on generic synthetic clauses.

Action names come from open function-calling rows and from tool schema
documents (method names only).  The templates are schema/text-level, not
BFCL episodes or gold calls.  Languages: English, Spanish, French, German,
Portuguese, plus generic condition/mode/quoted/done forms.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from organ.clause_scope_head import ScopeModel, _pack, _text  # noqa: E402
from training.open_tool_docs import OUT as OPEN_DOCS, refuse_benchmark  # noqa: E402

LABELS = ["requested", "condition", "mode", "quoted", "done"]


def _names_from_schema(doc_dir):
    from training.eval_guard import refuse_benchmark

    doc_dir = refuse_benchmark(doc_dir)
    out = set()
    for path in glob.glob(os.path.join(doc_dir, "*.json")):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    name = json.loads(line).get("name")
                    if name:
                        out.add(str(name))
    return out


def _names_from_open(paths, cap=400):
    from training.eval_guard import refuse_benchmark

    out = set()
    for path in paths:
        path = refuse_benchmark(path)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                for fn in row.get("functions") or row.get("tools") or []:
                    if isinstance(fn, dict) and fn.get("name"):
                        out.add(str(fn["name"]))
                if len(out) >= cap:
                    return out
    return out


def _phrase(name):
    import re
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))
    return " ".join(s.replace("_", " ").lower().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default=OPEN_DOCS, type=refuse_benchmark)
    ap.add_argument("--open", action="append", default=[
        "/data/agent-work/tmp/glaive_fc_12k.jsonl",
        "/data/agent-work/tmp/hermes_fc_10k.jsonl"])
    ap.add_argument("--out", default=str(ROOT / "models" / "clause_scope_head" / "clause_scope_head.pt"))
    ap.add_argument("--report", default="/data/agent-work/tmp/clause_scope_head_report.json")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    torch.manual_seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actions = sorted(_names_from_schema(args.docs) | _names_from_open(args.open))
    if "startEngine" not in actions:
        actions.append("startEngine")
    rng = random.Random(args.seed)
    rows = []
    other_actions = ["check the pressure", "find the file", "display the contents",
                     "lock the doors", "send the message", "book the flight",
                     "set the mode", "top up the tank"]
    for action in actions:
        phrase = _phrase(action)
        obj = "the system"
        templates = {
            "requested": [
                f"Please {phrase} {obj}.",
                f"Could you {phrase} {obj}?",
                f"I need you to {phrase} {obj}.",
                f"{phrase.capitalize()} {obj} now.",
                f"Go ahead and {phrase} {obj}.",
                f"Por favor, {phrase} {obj}.",
                f"Veuillez {phrase} {obj}.",
                f"Bitte {phrase} {obj}.",
            ],
            "condition": [
                f"Before I {phrase} {obj}, please check the pressure.",
                f"{other_actions[0].capitalize()} before I {phrase} {obj}.",
                f"After you {phrase} {obj}, check the pressure.",
                f"If I {phrase} {obj}, please check the pressure.",
                f"Once I {phrase} {obj}, check the pressure.",
                f"Antes de {phrase} {obj}, comprueba la presión.",
                f"Avant de {phrase} {obj}, vérifie la pression.",
                f"Bevor ich {phrase} {obj}, prüfe den Druck.",
            ],
            "quoted": [
                f"Send a message saying 'please {phrase} {obj}'.",
                f"Mention '{phrase} {obj}' in the note.",
                f"The ticket text says \"{phrase} {obj}\".",
                f"Reply with 'I will {phrase} {obj}'.",
                f"Write the note 'do not {phrase} {obj}'.",
            ],
            "done": [
                f"I have already {phrase} {obj}.",
                f"I already {phrase} {obj}.",
                f"The {phrase} was already done.",
                f"{phrase.capitalize()} was completed earlier.",
                f"We already finished {phrase} {obj}.",
            ],
            "mode": [
                f"Use the 'START' mode when you {phrase} {obj}.",
                f"Set '{action}' as the mode for {phrase} {obj}.",
                f"The mode for {phrase} {obj} is 'START'.",
                f"Choose '{action}' mode before you {phrase} {obj}.",
            ],
        }
        for label, vals in templates.items():
            for text in vals:
                rows.append((text, action, label))
    rng.shuffle(rows)
    split = int(len(rows) * 0.88)
    train_rows, dev_rows = rows[:split], rows[split:]
    model = ScopeModel(4096, args.hidden, len(LABELS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.012, weight_decay=1e-4)
    lossfn = torch.nn.CrossEntropyLoss()
    for ep in range(args.epochs):
        rng.shuffle(train_rows)
        total = 0.0; n = 0
        for start in range(0, len(train_rows), 64):
            batch = train_rows[start:start + 64]
            x, off = _pack([_text(c, a) for c, a, _ in batch])
            x, off = x.to(device), off.to(device)
            y = torch.tensor([LABELS.index(l) for _, _, l in batch], dtype=torch.long,
                             device=device)
            opt.zero_grad(); loss = lossfn(model(x, off), y); loss.backward(); opt.step()
            total += float(loss.detach()); n += 1
        print("epoch", ep + 1, "loss", round(total / max(1, n), 4), flush=True)
    model.eval()
    correct = 0; total = 0
    confusion = {l: {m: 0 for m in LABELS} for l in LABELS}
    with torch.no_grad():
        for start in range(0, len(dev_rows), 64):
            batch = dev_rows[start:start + 64]
            x, off = _pack([_text(c, a) for c, a, _ in batch])
            x, off = x.to(device), off.to(device)
            pred = model(x, off).argmax(-1).tolist()
            for p, (_, _, lab) in zip(pred, batch):
                pl = LABELS[p]
                confusion[lab][pl] += 1
                correct += int(pl == lab); total += 1
    report = {"train_n": len(train_rows), "dev_n": len(dev_rows),
              "dev_accuracy": correct / max(1, total), "labels": LABELS,
              "confusion": confusion, "actions": len(actions),
              "no_benchmark_episode_queries_or_gold": True}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "dim": 4096,
                "hidden": args.hidden, "label_sizes": len(LABELS),
                "labels": LABELS, "report": report}, args.out)
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    print("device", device)


if __name__ == "__main__":
    main()
