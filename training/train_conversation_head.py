#!/usr/bin/env python3
import argparse, json, os, random, sys, time
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from organ.conversation_head import feature_indices, _norm
from organ.conversation_head import _build_model_cls

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_jsonl(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def pack(texts):
    flat, offsets = [], []
    for text in texts:
        idx = feature_indices(text)
        offsets.append(len(flat))
        flat.extend(idx)
    return (torch.tensor(flat, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long))


def evaluate(model, rows, labels, coarse, threshold=0.6):
    model.eval()
    result = {}
    with torch.no_grad():
        for task in [t for t in labels if t != "coarse"] + ["coarse"]:
            task_rows = ([r for r in rows if r.get("coarse_train", True)]
                         if task == "coarse" else [r for r in rows if r["task"] == task])
            if not task_rows:
                continue
            correct = total = coarse_ok = 0
            for batch in [task_rows[i:i + 128] for i in range(0, len(task_rows), 128)]:
                idx, off = pack([r["text"] for r in batch])
                idx, off = idx.to(DEVICE), off.to(DEVICE)
                pred = model(idx, off, task).argmax(dim=-1).tolist()
                for p, r in zip(pred, batch):
                    lab = labels[task][p]
                    target = r["coarse"] if task == "coarse" else r["label"]
                    correct += int(lab == target); total += 1
                    coarse_ok += int(lab == r["coarse"])
            result[task] = {"accuracy": correct / max(1, total), "n": total,
                            "coarse_accuracy": coarse_ok / max(1, total)}
    model.train()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="/data/agent-work/tmp/conversation_head_train.jsonl")
    ap.add_argument("--eval", default="/data/agent-work/tmp/conversation_head_eval.jsonl")
    ap.add_argument("--meta", default="/data/agent-work/tmp/conversation_head_meta.json")
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "conversation_head", "conversation_head.pt"))
    ap.add_argument("--report", default="/data/agent-work/tmp/conversation_head_report.json")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dim", type=int, default=4096)
    args = ap.parse_args()
    torch.manual_seed(7); random.seed(7)
    train = read_jsonl(args.train); held = read_jsonl(args.eval)
    with open(args.meta) as fh:
        meta = json.load(fh)
    tasks = sorted({r["task"] for r in train + held})
    labels = {t: sorted({r["label"] for r in train + held if r["task"] == t}) for t in tasks}
    labels["coarse"] = sorted({r["coarse"] for r in train + held
                               if r.get("coarse_train", True)})
    task_sizes = {k: len(v) for k, v in labels.items()}
    model = _build_model_cls()(args.dim, args.hidden, task_sizes).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=1e-4)
    losses = {}
    for task in task_sizes:
        counts = {lab: sum(1 for r in train
                           if (r["coarse"] if task == "coarse" else
                               (r["label"] if r["task"] == task else None)) == lab)
                  for lab in labels[task]}
        weights = [1.0 / max(1, counts[lab]) for lab in labels[task]]
        mean = sum(weights) / len(weights)
        losses[task] = torch.nn.CrossEntropyLoss(
            weight=torch.tensor([w / mean for w in weights], dtype=torch.float32,
                                device=DEVICE))
    rng = random.Random(7)
    t0 = time.time()
    for ep in range(args.epochs):
        rng.shuffle(train)
        total = 0.0; batches = 0
        for start in range(0, len(train), 128):
            batch = train[start:start + 128]
            opt.zero_grad()
            loss = 0.0
            for task in list(tasks) + ["coarse"]:
                if task == "coarse":
                    task_rows = [r for r in batch if r.get("coarse_train", True)]
                else:
                    task_rows = [r for r in batch if r["task"] == task]
                if not task_rows:
                    continue
                idx, off = pack([r["text"] for r in task_rows])
                idx, off = idx.to(DEVICE), off.to(DEVICE)
                targets = ([r["coarse"] for r in task_rows] if task == "coarse"
                           else [r["label"] for r in task_rows])
                y = torch.tensor([labels[task].index(x) for x in targets],
                                 dtype=torch.long, device=DEVICE)
                loss = loss + losses[task](model(idx, off, task), y)
            if isinstance(loss, int):
                continue
            loss.backward(); opt.step()
            total += float(loss.detach()); batches += 1
        print("epoch", ep + 1, "loss", round(total / max(1, batches), 4), flush=True)
    coarse = {"intent": meta["coarse_intent"], "act": meta["coarse_act"]}
    report = {"train": evaluate(model, train, labels, coarse),
              "eval": evaluate(model, held, labels, coarse),
              "label_sizes": task_sizes, "counts": {
                  "intent": sum(1 for r in train if r["task"] == "intent"),
                  "act": sum(1 for r in train if r["task"] == "act")},
              "epochs": args.epochs, "elapsed_s": time.time() - t0,
              "sources": meta["sources"], "no_benchmark_data": True}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "dim": args.dim,
                "hidden": args.hidden, "label_sizes": task_sizes,
                "labels": labels, "coarse_intent": coarse["intent"],
                "coarse_act": coarse["act"], "report": report}, args.out)
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("device", DEVICE)

if __name__ == "__main__":
    main()
