"""Train the span-reader head on a frozen 2k trunk, then calibrate abstention.

Three stages, each saved so a rerun can skip the expensive one:

1. **collect** - one trunk forward per synthetic row, candidate generation and
   featurisation. The trunk is frozen and the output is cached, so the head's
   training cost is independent of how many epochs it takes.
2. **train** - a listwise softmax over each row's candidates, positives being
   every span whose text equals the gold value. Batches are groups of rows, not
   rows, because the loss is per row.
3. **calibrate** - a logistic verifier on (top score, margin, span likelihood,
   length) and thresholds chosen for target precisions on a held-out slice of
   the training distribution.

The scalars-only ablation trains the same head with the hidden-state block
zeroed. It exists to answer a serving question honestly: if the scalar block
alone is nearly as good, a Rust reader does not need a hidden-state tap.

    python3 training/train_span_reader.py --ckpt /data/ornith-byte/reason_arm8w2048.pt
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(ROOT, "model"), os.path.join(ROOT, "organ")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import span_data  # noqa: E402
import span_features  # noqa: E402
import span_reader as SR  # noqa: E402

TARGET_PRECISIONS = (0.8, 0.9)


norm = SR.normalize


def load_owner_pairs(path):
    """Verified (query, evidence, answer) rows from the owner's archive.

    A pair is only usable when the verified answer is literally a slice of the
    evidence: the reader can only ever return spans, so a pair whose answer was
    paraphrased would teach the head to chase text no candidate contains. The
    LME guard is deliberate and not configurable - LME is measurement only,
    and a path that names it is refused before a byte is read.
    """
    low = path.lower()
    if "longmemeval" in low or re.search(r"(^|[/_-])lme([/_.-]|$)", low):
        raise ValueError("LME is measurement only and is never training data: %r"
                         % path)
    rows = []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            query = r.get("query") or r.get("question")
            evidence = r.get("evidence") or r.get("document")
            answer = r.get("answer") or r.get("value")
            if not (query and evidence and answer):
                raise ValueError("owner pair line %d needs query, evidence and "
                                 "answer" % i)
            at = evidence.find(answer)
            if at < 0:
                raise ValueError("owner pair line %d: verified answer is not a "
                                 "slice of its evidence" % i)
            rows.append({
                "split": "owner", "query": query, "evidence": evidence,
                "gold_start": at, "gold_end": at + len(answer),
                "gold_text": answer, "attribute": "owner",
                "template": "owner", "template_group": "owner",
                "entity": "owner", "entity_group": "owner",
                "value_group": "owner",
            })
    return rows


def held_out(group):
    """Deterministic 20% calibration slice, by row id, not by position."""
    return int(hashlib.sha1(str(group).encode()).hexdigest(), 16) % 5 == 0


# ---------------------------------------------------------------------------
# Stage 1: cache trunk features
# ---------------------------------------------------------------------------

def collect(model, split, n, seed, device, max_candidates=120, rows=None):
    """Feature rows for `n` rows of one split, with candidate recall counted."""
    Xs, groups, labels, metas = [], [], [], []
    t0 = time.time()
    truncated = 0
    for row in (rows if rows is not None else span_data.corpus(split, n, seed)):
        enc = span_features.encode(model, row["query"], row["evidence"])
        truncated += int(enc["truncated"] > 0)
        spans = SR.candidates(row["query"], enc["evidence"], max_candidates=max_candidates)
        X = SR.featurize(row["query"], enc["evidence"], spans,
                         enc["hidden"], enc["byte_lp"], enc["q_slice"],
                         enc["ev_start"])
        gold = norm(row["gold_text"])
        hits = [j for j, sp in enumerate(spans) if norm(sp.text) == gold]
        if len(X) == 0 or not hits:
            metas.append({**{k: row[k] for k in ("split", "template", "entity",
                                                "attribute", "value_group")},
                          "gold_in_candidates": False, "n_candidates": len(spans)})
            continue
        Xs.append(X)
        groups.append(np.full(len(X), len(groups), dtype=np.int32))
        lab = np.zeros(len(X), dtype=np.float32)
        lab[hits] = 1.0
        labels.append(lab)
        metas.append({**{k: row[k] for k in ("split", "template", "entity",
                                            "attribute", "value_group")},
                      "gold_in_candidates": True, "n_candidates": len(spans),
                      "gold_rank": int(np.where(lab > 0)[0][0])})
    dt = time.time() - t0
    out = {
        "X": np.concatenate(Xs) if Xs else np.zeros((0, 0), np.float32),
        "group": np.concatenate(groups) if groups else np.zeros(0, np.int32),
        "label": np.concatenate(labels) if labels else np.zeros(0, np.float32),
        "n_examples": n,
        "n_kept": len(Xs),
        "recall": len(Xs) / max(1, n),
        "truncated": truncated,
        "seconds": dt,
        "meta": metas[:20],
    }
    return out


# ---------------------------------------------------------------------------
# Stage 2: the head, in torch, with a NumPy-identical export.
# ---------------------------------------------------------------------------

def build_head(d, n_scalars, hidden, seed=0):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.d = d
            self.n_scalars = n_scalars
            self.ln_w = nn.Parameter(torch.ones(d))
            self.ln_b = nn.Parameter(torch.zeros(d))
            self.fc1 = nn.Linear(SR.N_HIDDEN_PARTS * d + n_scalars, hidden)
            self.fc2 = nn.Linear(hidden, 1)

        def forward(self, X):
            n = X.shape[0]
            H = X[:, :SR.N_HIDDEN_PARTS * self.d].reshape(
                n, SR.N_HIDDEN_PARTS, self.d)
            H = F.layer_norm(H, (self.d,), self.ln_w, self.ln_b,
                             SR.LAYER_NORM_EPS)
            Z = torch.cat([H.reshape(n, SR.N_HIDDEN_PARTS * self.d),
                           X[:, SR.N_HIDDEN_PARTS * self.d:]], dim=1)
            return self.fc2(torch.relu(self.fc1(Z))).squeeze(-1)

    torch.manual_seed(seed)
    return Head()


def export_head(head):
    """The head dict head_forward reads, from the torch module."""
    return {
        "d": int(head.d), "n_scalars": int(head.n_scalars),
        "hidden": int(head.fc1.out_features),
        "ln_w": head.ln_w.detach().cpu().numpy().astype(np.float32),
        "ln_b": head.ln_b.detach().cpu().numpy().astype(np.float32),
        "W1": head.fc1.weight.detach().cpu().numpy().astype(np.float32),
        "b1": head.fc1.bias.detach().cpu().numpy().astype(np.float32),
        "W2": head.fc2.weight.detach().cpu().numpy().astype(np.float32),
        "b2": head.fc2.bias.detach().cpu().numpy().astype(np.float32),
    }


def train_head(cache, d, hidden=128, epochs=40, batch=32, lr=1e-3, wd=1e-4,
               seed=0, device="cuda", dropout=0.1):
    """Fit the head on 80% of rows and keep the epoch that is best on 20%."""
    import torch
    import torch.nn.functional as F

    X = torch.tensor(cache["X"], dtype=torch.float32)
    group = torch.tensor(cache["group"], dtype=torch.long)
    label = torch.tensor(cache["label"], dtype=torch.float32)
    ids = torch.unique(group)
    fit_ids = [int(g) for g in ids if not held_out(int(g))]
    cal_ids = [int(g) for g in ids if held_out(int(g))]
    if not fit_ids or not cal_ids:            # tiny caches in tests
        cut = max(1, int(len(ids) * 0.8))
        fit_ids, cal_ids = [int(g) for g in ids[:cut]], [int(g) for g in ids[cut:]]
    by_group = {}
    for g in ids.tolist():
        sel = (group == g).nonzero().flatten()
        by_group[g] = (X[sel], label[sel])

    def pad(gids):
        rows = [by_group[g] for g in gids]
        n = max(len(r[0]) for r in rows)
        out = torch.zeros(len(rows), n, X.shape[1])
        lab = torch.zeros(len(rows), n)
        mask = torch.zeros(len(rows), n, dtype=torch.bool)
        for i, (x, y) in enumerate(rows):
            out[i, :len(x)] = x
            lab[i, :len(y)] = y
            mask[i, :len(y)] = True
        return out, lab, mask

    head = build_head(d, SR.N_SCALARS, hidden, seed).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    drop = torch.nn.Dropout(dropout)
    rng = np.random.RandomState(seed)

    def evaluate(gids):
        head.eval()
        exact = 0
        with torch.no_grad():
            for _ in range(0, len(gids), batch):
                chunk = gids[_:_ + batch]
                xb, yb, mb = pad(chunk)
                xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
                s = head(xb.reshape(-1, xb.shape[-1])).reshape(
                    xb.shape[0], xb.shape[1]).masked_fill(~mb, -1e9)
                # A row may have several positive spans (the same value occurs
                # twice); the top span is right when it is any of them, which
                # argmax-vs-argmax would miscount as wrong.
                top = s.argmax(1, keepdim=True)
                exact += int((yb.gather(1, top).squeeze(1) > 0).sum())
        head.train()
        return exact / max(1, len(gids))

    best = (-1.0, None, -1)
    for ep in range(epochs):
        order = rng.permutation(len(fit_ids))
        for k in range(0, len(order), batch):
            chunk = [fit_ids[i] for i in order[k:k + batch]]
            xb, yb, mb = pad(chunk)
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            s = head(drop(xb.reshape(-1, xb.shape[-1]))).reshape(
                xb.shape[0], xb.shape[1]).masked_fill(~mb, -1e9)
            logp = torch.log_softmax(s, dim=1)
            target = yb / yb.sum(1, keepdim=True).clamp(min=1e-9)
            loss = -(target * logp).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = evaluate(cal_ids)
        if acc > best[0]:
            best = (acc, {k: v.detach().clone() for k, v in head.state_dict().items()},
                    ep)
    if best[1] is not None:
        head.load_state_dict(best[1])
    head.eval()
    return head, {"fit_rows": len(fit_ids), "cal_rows": len(cal_ids),
                  "best_cal_top1": best[0], "best_epoch": best[2]}


# ---------------------------------------------------------------------------
# Stage 3: calibrate
# ---------------------------------------------------------------------------

def calibrate(cache, head, params):
    """Verifier rows and targets from the calibration slice of the cache."""
    X = cache["X"]
    group = cache["group"]
    label = cache["label"]
    rows, ys = [], []
    for g in np.unique(group):
        # The head trained on the complement of this slice; calibrating on it
        # would report the head's training accuracy as if it were confidence.
        if not held_out(int(g)):
            continue
        sel = group == g
        if not sel.any() or label[sel].sum() == 0:
            continue
        Xg = X[sel]
        s = SR.head_forward(params, Xg)
        rows.append(SR.calibration_rows(Xg, s)[0])
        top = int(np.argmax(s))
        ys.append(int(label[sel][top] > 0))
    if not rows:
        return None
    rows = np.stack(rows)
    ys = np.asarray(ys, dtype=np.float32)
    cal = SR.Calibrator.fit(rows, ys)
    out = {"n": int(len(ys)), "top1_exact": float(ys.mean())}
    for tp in TARGET_PRECISIONS:
        th = cal.choose_threshold(rows, ys, target_precision=tp)
        answered = cal.prob(rows) >= th
        out["target_%s" % tp] = {
            "threshold": th,
            "coverage": float(answered.mean()),
            "precision": float(ys[answered].mean()) if answered.any() else None,
        }
    return cal, out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="/data/ornith-byte/reason_arm8w2048.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default="/data/agent-work/span_reader_artifacts")
    ap.add_argument("--cache-dir", default=os.environ.get(
        "TMPDIR", "/data/agent-work/tmp"))
    ap.add_argument("--train-n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--max-candidates", type=int, default=120)
    ap.add_argument("--reuse-cache", action="store_true")
    ap.add_argument("--owner-pairs", default="",
                    help="JSONL of verified query/evidence/answer rows; the "
                         "answer must be a slice of the evidence. Optional, "
                         "and never LME.")
    ap.add_argument("--value-aug", type=float, default=0.0,
                    help="fraction of training rows whose gold value is swapped "
                         "for an augmentation value, so value familiarity "
                         "cannot be the signal (0.35 was measured to raise "
                         "held-out-value top-1 and cut every other split)")
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    cache_path = os.path.join(
        args.cache_dir,
        "span_reader_cache_%s_%s_%s_%s.npz" % (
            args.train_n, args.seed, args.max_candidates, args.value_aug))

    if args.reuse_cache and os.path.exists(cache_path):
        with np.load(cache_path) as z:
            cache = {k: z[k] for k in ("X", "group", "label")}
            for k in ("recall", "n_kept", "n_examples", "seconds"):
                cache[k] = float(z[k])
        trunk_seconds = float(cache["seconds"])
    else:
        rows = span_data.corpus("train", args.train_n, args.seed)
        if args.value_aug > 0:
            rng = random.Random("value-aug:%s" % args.seed)
            rows = [span_data.augment_value(r, rng) if rng.random() < args.value_aug
                    else r for r in rows]
        if args.owner_pairs:
            owner = load_owner_pairs(args.owner_pairs)
            print("owner pairs: %d from %s" % (len(owner), args.owner_pairs))
            rows = rows + owner
        model = span_features.load_trunk(args.ckpt, args.device)
        cache = collect(model, "train", len(rows), args.seed, args.device,
                        args.max_candidates, rows=rows)
        trunk_seconds = cache.pop("seconds")
        cache.pop("meta", None)
        np.savez_compressed(cache_path,
                            X=cache["X"], group=cache["group"],
                            label=cache["label"],
                            recall=np.array(cache["recall"]),
                            n_kept=np.array(cache["n_kept"]),
                            n_examples=np.array(cache["n_examples"]),
                            seconds=np.array(trunk_seconds))
        del model

    d = int(round((cache["X"].shape[1] - SR.N_SCALARS) / SR.N_HIDDEN_PARTS))
    print("cache: %d rows, %d groups, d=%d, candidate recall %.3f"
          % (len(cache["X"]), len(np.unique(cache["group"])), d, cache["recall"]))

    report = {"trunk_seconds": trunk_seconds, "candidate_recall": cache["recall"],
              "n_train": int(cache["n_examples"]), "d": d}
    variants = {}
    for name, zero_hidden in (("head", False), ("head_scalars", True)):
        use = dict(cache)
        if zero_hidden:
            use["X"] = cache["X"].copy()
            use["X"][:, :SR.N_HIDDEN_PARTS * d] = 0.0
        head, hist = train_head(use, d, hidden=args.hidden, epochs=args.epochs,
                               seed=args.seed, device=args.device)
        params = export_head(head)
        cal = calibrate(use, head, params)
        calib, calib_report = cal if cal else (None, {})
        SR.head_save(params, os.path.join(args.out_dir, name + ".npz"))
        if calib is not None:
            calib.save(os.path.join(args.out_dir, name + "_calib.npz"))
        variants[name] = {
            "params": SR.head_params_count(params),
            "train": hist, "calibration": calib_report,
        }
        print("%-14s params %6d  cal-top1 %.3f  %s"
              % (name, variants[name]["params"], hist["best_cal_top1"],
                 {k: v for k, v in calib_report.items()
                  if k.startswith("target_")}))
    report["variants"] = variants
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
