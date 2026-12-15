"""Short JEPA-aux fine-tune experiment for the 3M Rebar intent decoder.

Trains from models/rebar-intent-v3d.pt on paraphrase pairs (same target, two
different texts) generated in /data/ornith-byte/intent/train.jsonl, seed 1234,
split by template family. Baseline = CE on both views. Aux = CE + w*(invariance
+ SIGReg-style isotropic regularisation) on pooled prompt hidden states.
"""
import argparse, json, math, os, random, re, sys, time
import torch
import torch.nn.functional as F

REPO = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, os.path.join(REPO, "training"))
sys.path.insert(0, os.path.join(REPO, "model"))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_intent as trainer
from intent_build import enc
import intent_data
from constants import EOT

L = 128
VAL = "/data/ornith-byte/intent/val.jsonl"
TRAIN = "/data/ornith-byte/intent/train.jsonl"


def family(target):
    for canon, _ in intent_data.CANONICALS:
        pat = "^" + re.sub(r"\{[a-z]+\}", ".+", canon) + "$"
        if re.match(pat, target):
            return canon
    return "none_or_other"


def load_rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def pad(seq):
    return seq + [EOT] * (L - len(seq))


def row_ids(row):
    seq = [EOT] + enc(row)
    assert len(seq) <= L, len(seq)
    return pad(seq)


def build_pairs(seed=1234, n_pairs=512, holdout_frac=0.2):
    rows = load_rows(TRAIN)
    fams = sorted({family(r["target"]) for r in rows})
    rng = random.Random(seed)
    # template-family split: hold out 20% of families (deterministic)
    hold = set(rng.sample(fams, max(1, int(round(len(fams) * holdout_frac)))))
    train_fams = [f for f in fams if f not in hold]
    by = {}
    for r in rows:
        if family(r["target"]) in train_fams and len([EOT]) + len(enc(r)) <= L:
            by.setdefault(r["target"], {}).setdefault(r["text"], r)
    pairs = []
    for target, texts in by.items():
        if len(texts) >= 2:
            ts = sorted(texts.values(), key=lambda r: r["text"])
            rng.shuffle(ts)
            pairs.append((ts[0], ts[1]))
    rng.shuffle(pairs)
    pairs = pairs[:n_pairs]
    return pairs, hold, train_fams


class Tap(torch.nn.Module):
    def __init__(self, mod):
        super().__init__()
        self.mod = mod
        self.h = None
    def forward(self, x):
        self.h = x
        return self.mod(x)


def make_model(ckpt):
    m, ck, kw, pidx = trainer.load_model(ckpt, "cpu")
    m.train()
    return m


def pooled(h, lens):
    """mean of h over prompt text positions (1..1+len(text)) per row"""
    out = []
    for i, n in enumerate(lens):
        out.append(h[i, 1:1 + n, :].mean(dim=0))
    return torch.stack(out)


def sigreg(z, gen, weight_var=1.0, weight_cov=1.0, weight_cf=1.0):
    """Isotropic-Gaussian regularisation of pooled reps.

    Variance/covariance form (VICReg) plus an Epps-Pulley-style characteristic
    function match on random projections. All terms prefer N(0, I).
    """
    z = z - z.mean(dim=0, keepdim=True)
    n, d = z.shape
    std = (z.pow(2).mean(dim=0) + 1e-4).sqrt()
    var = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / max(1, n - 1)
    off = cov - torch.diag(torch.diagonal(cov))
    covl = off.pow(2).mean()
    # characteristic function of N(0,1): phi(t)=exp(-t^2/2)
    dirs = torch.randn(d, 8, generator=gen)
    proj = (z @ dirs)
    proj = proj / (proj.std(dim=0, keepdim=True) + 1e-5)
    cf = 0.0
    for t in (0.5, 1.0, 1.5):
        emp_c = torch.cos(t * proj).mean(dim=0)
        emp_s = torch.sin(t * proj).mean(dim=0)
        want = math.exp(-0.5 * t * t)
        cf = cf + ((emp_c - want).pow(2) + emp_s.pow(2)).mean()
    return weight_var * var + weight_cov * covl + weight_cf * cf / 3.0


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    pairs, hold, train_fams = build_pairs(args.seed, args.n_pairs)
    print("families: train %d holdout %d %s; pairs %d" %
          (len(train_fams), len(hold), sorted(hold), len(pairs)), flush=True)
    m = make_model(args.ckpt)
    tap = Tap(m.norm)
    m.norm = tap
    opt = torch.optim.Adam(m.parameters(), lr=args.lr)
    order = list(range(len(pairs)))
    rng = random.Random(args.seed + 1)
    step = 0
    t0 = time.time()
    ce_hist, aux_hist = [], []
    P = args.batch // 2
    while step < args.steps:
        if not order:
            order = list(range(len(pairs)))
            rng.shuffle(order)
        idx = [order.pop() for _ in range(P)]
        batch = []
        lens = []
        for i in idx:
            a, b = pairs[i]
            for r in (a, b):
                ids = row_ids(r)
                batch.append(ids)
                lens.append(len(r["text"]))
        ids = torch.tensor(batch, dtype=torch.long)
        mask = torch.ones(ids.shape[0], L - 1)
        opt.zero_grad()
        logits, _ = m(ids, ids_cpu=ids)
        ce = trainer.masked_loss(logits, ids, mask)
        loss = ce
        aux_val = torch.zeros(())
        if args.aux > 0:
            h = tap.h
            z = pooled(h, lens)
            zA, zB = z[0::2], z[1::2]
            inv = F.mse_loss(zA, zB)
            sg = sigreg(z, gen)
            aux_val = inv + sg
            loss = ce + args.aux * aux_val
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
        ce_hist.append(float(ce.detach())); aux_hist.append(float(aux_val.detach()))
        if step % 20 == 0 or step == 1:
            print("step %d ce %.4f aux %.4f loss %.4f (%.1fs)" %
                  (step, ce_hist[-1], aux_hist[-1], float(loss.detach()),
                   time.time() - t0), flush=True)
    # write checkpoint
    m.norm = tap.mod
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    ck["model"] = m.state_dict()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(ck, args.out)
    json.dump({
        "mode": "aux" if args.aux > 0 else "ce",
        "args": vars(args),
        "pairs": len(pairs), "holdout_families": sorted(hold),
        "train_families": sorted(train_fams),
        "ce_first": ce_hist[:10], "ce_last": ce_hist[-10:],
        "ce_mean_first20": sum(ce_hist[:20]) / 20,
        "ce_mean_last20": sum(ce_hist[-20:]) / 20,
        "aux_mean_first20": sum(aux_hist[:20]) / 20,
        "aux_mean_last20": sum(aux_hist[-20:]) / 20,
        "seconds": time.time() - t0,
    }, open(args.out + ".json", "w"), indent=1)
    print("saved", args.out, "seconds", round(time.time() - t0, 1))
    return m, pairs


def metrics(m, pairs):
    """pooled reps + CE on held-out val rows; nearest-neighbour routing top-1."""
    m.eval()
    torch.set_num_threads(1)
    rows = load_rows(VAL)
    # student/held-out: val rows; family split by target family
    tap = Tap(m.norm)
    m.norm = tap
    use = [r for r in rows if len([EOT]) + len(enc(r)) <= L][:200]
    reps, labels = [], []
    with torch.no_grad():
        for i in range(0, len(use), 16):
            chunk = use[i:i + 16]
            ids = torch.tensor([row_ids(r) for r in chunk], dtype=torch.long)
            logits, _ = m(ids, ids_cpu=ids)
            h = tap.h
            reps.append(pooled(h, [len(r["text"]) for r in chunk]))
            labels += [family(r["target"]) for r in chunk]
    z = torch.cat(reps)
    z = z / (z.norm(dim=1, keepdim=True) + 1e-6)
    sim = z @ z.T
    sim.fill_diagonal_(-1e9)
    nn = sim.argmax(dim=1).tolist()
    acc = sum(1 for i, j in enumerate(nn) if labels[i] == labels[j]) / len(labels)
    # linear probe: closed-form ridge on same rows (leave-one-out is too slow; use held-out half)
    n = len(labels)
    tr = torch.arange(0, n, 2); te = torch.arange(1, n, 2)
    fams = sorted(set(labels))
    y = torch.tensor([[1.0 if labels[i] == f else 0.0 for f in fams] for i in range(n)])
    X = torch.cat([torch.ones(n, 1), z], 1)
    W = torch.linalg.solve(X[tr].T @ X[tr] + 1e-2 * torch.eye(X.shape[1]),
                           X[tr].T @ y[tr])
    pred = (X[te] @ W).argmax(1)
    lin = (pred == y[te].argmax(1)).float().mean().item()
    m.norm = tap.mod
    return {"val_rows": n, "nn_top1": round(acc, 3),
            "ridge_top1": round(float(lin), 3), "families": len(fams)}


def eval_exact(args):
    """Greedy exact-match via eval_intent.decode on a small held-out slice."""
    torch.set_num_threads(1)
    sys.path.insert(0, os.path.join(REPO, "training"))
    import eval_intent
    from text_norm import normalise
    m = make_model(args.ckpt)
    m.eval()
    rows = load_rows(VAL)[:args.limit]
    hits = 0
    t0 = time.time()
    for r in rows:
        got = normalise(eval_intent.decode(m, r.get("text", ""), "cpu", args.max_new))
        want = normalise(r.get("target"))
        hits += int(bool(want) and want == got)
    print("exact %d/%d = %.1f%% (%.1fs)" % (hits, len(rows), 100.0 * hits / len(rows), time.time() - t0))

    # through_target (one forward per row) on a larger slice, fast proxy
    rows2 = load_rows(VAL)[:args.limit2]
    ok = 0
    with torch.no_grad():
        for r in rows2:
            _, _, whole = eval_intent.through_target(m, r.get("text", ""), r.get("target", ""), "cpu")
            ok += int(bool(whole))
    print("through_target whole %d/%d = %.1f%%" % (ok, len(rows2), 100.0 * ok / len(rows2)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "metrics"])
    ap.add_argument("--ckpt", default="/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--aux", type=float, default=0.0)
    ap.add_argument("--n-pairs", type=int, default=512)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--limit2", type=int, default=200)
    ap.add_argument("--max-new", type=int, default=120)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    elif a.cmd == "metrics":
        m = make_model(a.ckpt); m.eval()
        print(json.dumps(metrics(m, None), indent=1))
    else:
        eval_exact(a)
