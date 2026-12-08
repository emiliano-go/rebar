"""Train the copy gate ON CODE and re-measure the ingest-copy eval.

Zero-shot (natural-text gate) hurts: code 8-grams hit 74-80% but latest-wins
stores are often wrong (one 8-gram, many legal continuations). The gate must
learn which hits to trust. 12.5K params, frozen base, 300 steps per repo.

Run: ~/Documents/GitHub/accroresolv/.venv/bin/python codegate_train.py
"""
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from copyfix import CopyGate, stream_hits, mixed_log_probs  # noqa: E402
from codecopy_eval import (REPOS, CKPT, GATE, stream_of, files_of,  # noqa: E402
                           populate, snapshot, restore, run_repo)
from runcopyfix import load_model  # noqa: E402
from v6 import PersistentIndex  # noqa: E402

dev = "cuda"
STEPS = 300
BATCH = 8
WIN = 1024


def train_gate(model, gate, emb, root):
    files = files_of(root)
    cut = int(len(files) * 0.8)
    ids = stream_of(files[:cut])
    bidx = model.__dict__.get("_bidx")
    from copyfix import ByteIndex
    bidx = ByteIndex(table_bits=22, device=dev)
    populate(model, bidx, ids)
    snap = snapshot(bidx)
    opt = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=0.01)
    n = len(ids)
    for step in range(STEPS):
        x = torch.stack([ids[i:i + WIN] for i in
                         torch.randint(0, n - WIN - 1, (BATCH,))]).to(dev)
        restore(bidx, snap)
        with torch.no_grad():
            zi = PersistentIndex(table_bits=18, d=128, device=dev)
            logits, _ = model(x, ids_cpu=x.cpu(), persistent_index=zi)
            hits, nbs = stream_hits(model, x, bidx)
            lg = logits.reshape(-1, 260).float()
            tgt = x[:, 1:].reshape(-1)
            h = hits.reshape(-1, 1)
            nb = nbs.reshape(-1)
            base_lp = F.log_softmax(lg, dim=-1)
        g = gate(base_lp, emb[nb.clamp(0, 259)], h)
        lp = mixed_log_probs(lg, nb, h, g)
        loss = -lp.gather(1, tgt[:, None]).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            gh = float(g[h.squeeze(-1) > 0].mean()) if (h > 0).any() else 0.0
            print("  step %d loss %.4f g@hits %.3f" % (step, float(loss), gh),
                  flush=True)
    return float(loss)


def main():
    model, _ = load_model(CKPT)
    emb = model.emb.weight.detach()
    for name, root in REPOS.items():
        print(name, flush=True)
        gate = CopyGate().to(dev)
        t0 = time.time()
        train_gate(model, gate, emb, root)
        torch.save({"gate": gate.state_dict(), "steps": STEPS},
                   "/tmp/codegate_%s.pt" % name)
        gate.eval()
        r = run_repo(name, root, model, gate, emb)
        r["train_sec"] = round(time.time() - t0, 1)
        print({k: v for k, v in r.items() if k != "repo"}, flush=True)
    print("CODEGATE-TRAIN-DONE")


if __name__ == "__main__":
    main()
