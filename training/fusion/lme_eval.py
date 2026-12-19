"""LongMemEval (oracle slice) as a held-out measurement, not a training set.

Every case is turned into an organ-style payload: the session turns whose
lexical overlap with the question is highest, packed into a byte budget, with
ids and dates kept. Nothing here is trained on - the 500 oracle cases are
held out from every run in this experiment - and nothing is tuned on them:
the same budget and the same selector are used for every variant.

    python training/fusion/lme_eval.py --mode cross --init adapter.pt --n 60

The arm under test is the 2k reason arm (window 2,048), so the budget is
1,800 bytes of context; that is the reach limit, and it is the honest one:
this measures whether injected values help a reader inside its window, not
whether a 3M byte model can read a 26 KB haystack.
"""
import argparse
import json
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, HERE)

import data as D  # noqa: E402
from adapter import FusionAdapter  # noqa: E402
from loader import load_arm  # noqa: E402
from train import decode_batch  # noqa: E402

DATA = os.environ.get(
    "REBAR_LME_DATA", "/data/longmemeval/data/longmemeval_oracle.json")


def norm(s):
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def em_f1(pred, gold):
    p, g = norm(pred), norm(gold)
    em = float(p == g)
    pt, gt = p.split(), g.split()
    common = {}
    for t in pt:
        common[t] = common.get(t, 0) + 1
    hit = 0
    for t in gt:
        if common.get(t, 0) > 0:
            hit += 1
            common[t] -= 1
    if not hit:
        return em, 0.0
    prec, rec = hit / len(pt), hit / len(gt)
    return em, 2 * prec * rec / (prec + rec)


def select_context(q, budget):
    """Lexical top turns under a byte budget, in original order."""
    qt = set(norm(q["question"]).split())
    turns = []
    for si, sess in enumerate(q["haystack_sessions"]):
        date = q["haystack_dates"][si] if si < len(q["haystack_dates"]) else ""
        for m in sess:
            text = "%s: %s" % (m.get("role", "user"), m.get("content", ""))
            toks = set(norm(text).split())
            score = len(qt & toks) / (len(qt) + 1)
            turns.append((score, si, date, text))
    turns.sort(key=lambda t: -t[0])
    picked, used = [], 0
    for score, si, date, text in turns:
        b = len(text.encode())
        if used + b > budget:
            continue
        picked.append((si, date, text))
        used += b
        if used >= budget - 32:
            break
    picked.sort(key=lambda t: (t[0], t[1]))
    return [{"id": "t%d" % i, "text": "%s %s" % (d, t) if d else t}
            for i, (si, d, t) in enumerate(picked)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="/data/ornith-byte/reason_arm8w2048.pt")
    ap.add_argument("--mode", default="prompt")
    ap.add_argument("--init", default="")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--budget", type=int, default=1800)
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--enc-layers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--types", default="")
    ap.add_argument("--variant", default="",
                    help="a training/fusion/study.py variant; its checkpoint "
                         "(--init) is loaded into the matching adapter")
    ap.add_argument("--chunk", type=int, default=8,
                    help="rows per decode batch (shared 8 GB GPU)")
    a = ap.parse_args()

    base, _ = load_arm(a.arm)
    dev = torch.device(a.device)
    base = base.to(dev)
    for p in base.parameters():
        p.requires_grad_(False)
    if a.variant:
        from study import VARIANTS
        cfg = dict(VARIANTS[a.variant])
        warm = cfg.pop("warm_gate", 0.0)
        adapter = FusionAdapter(base, **cfg).to(dev)
        a.mode = cfg["mode"]
        if warm:
            with torch.no_grad():
                for c in adapter.cross:
                    c.gate.fill_(warm)
                if adapter.copy is not None:
                    adapter.copy.gate.fill_(warm)
    else:
        adapter = FusionAdapter(base, mode=a.mode, m=a.m,
                                enc_layers=a.enc_layers,
                                lora_r=a.lora_r).to(dev)
    if a.init:
        adapter.load_state_dict(torch.load(a.init, map_location=dev), strict=False)
    adapter.eval()

    cases = json.load(open(DATA))
    if a.types:
        want = set(a.types.split(","))
        cases = [q for q in cases if q["question_type"] in want]
    cases = cases[:a.n]

    rows = []
    for q in cases:
        spans = select_context(q, a.budget)
        ctx = {"spans": spans}
        c = D.render_context(ctx)
        question = q["question"]
        pre = (D.encode(c + "\nq: " + question + "\na: ") if a.mode == "prompt"
               else D.encode("q: " + question + "\na: "))
        rows.append((pre, str(q["answer"]), c))

    groups = {}
    for r in rows:
        groups.setdefault(len(r[0]), []).append(r)
    preds = []
    for L, g in groups.items():
        for lo in range(0, len(g), a.chunk):
            sub = g[lo:lo + a.chunk]
            ids = torch.tensor([x[0] for x in sub], dtype=torch.long,
                               device=dev)
            if a.mode == "prompt":
                cids = cmask = None
            else:
                cids = torch.zeros(
                    (len(sub), max(len(D.encode(x[2])) for x in sub)),
                    dtype=torch.long, device=dev)
                cmask = torch.zeros_like(cids, dtype=torch.bool)
                for i, x in enumerate(sub):
                    b = D.encode(x[2])
                    cids[i, :len(b)] = torch.tensor(b, device=dev)
                    cmask[i, :len(b)] = True
            out = decode_batch(adapter, ids, cids, cmask, max_new=24)
            preds += list(zip([x[1] for x in sub], out))
            del ids, cids, cmask, out
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    ems, f1s = [], []
    for gold, p in preds:
        e, f = em_f1(p, gold)
        ems.append(e)
        f1s.append(f)
    res = {"mode": a.mode, "n": len(preds), "em": sum(ems) / max(len(ems), 1),
           "f1": sum(f1s) / max(len(f1s), 1),
           "examples": [{"gold": g, "pred": p} for g, p in preds[:5]]}
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
