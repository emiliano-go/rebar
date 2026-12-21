#!/usr/bin/env python3
"""Finding 15 on the real Rebar 3.08M arm: is the expert pool elidable, and does
a fused kernel actually make it faster?

The finding (research/findings/2026-12/super-decode/15-pool-elision-distillation.md)
claims: the pool is 25.7% of parameters but 56.1% of decode CPU; the best cheap
approximation of the routed mix is KL 0.013 (equal mean of the 2 routed experts)
and 0.019 (a 199k-parameter distilled SwiGLU student), an order of magnitude
above the 6e-6 all-f16 KL and above a 0.001 gate; the router is doing real work;
and the pool should be attacked as a kernel problem (fuse the two routed SwiGLU
experts into one small GEMM, keep the router), not as an architecture problem.

This harness measures that on the shipped checkpoint, not a simulator:

  quality   final-logit KL / top-1 against the unmodified arm on held-out test
            texts for: pool off, single routed expert, equal mean of all 4,
            equal mean of the 2 routed, per-layer least-squares linear map,
            per-layer distilled SwiGLU student (hidden 64), and the exact
            row-packed ("fused") pool.  Every fitted variant is fitted on a
            disjoint TRAIN text set; the TEST texts are never used to fit.
  speed     pool-call CPU time per variant on real hidden states, and an
            end-to-end stateful 64-byte-tile decode loop with each variant
            installed.  Interleaved paired rounds, medians, 1 thread.
  exactness max |pool variant - pool full| on the same input, and whether the
            final logits are bit-identical.

CPU only, no GPU, no model server.  Run from the repo root:

  TMPDIR=/data/agent-work/tmp .venv/bin/python \
    research/testing/super-decode/pool-elision/pool_elision_bench.py

Writes results/results.json and prints the tables the report quotes.
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "/home/eclipse/Documents/GitHub/rebar"
if os.path.join(REPO, "model") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "model"))

from loader import load_arm  # noqa: E402

CKPT = os.environ.get(
    "REBAR_INTENT_CKPT",
    os.path.join(REPO, "models", "rebar-intent-v3d.pt"))
RESULTS = os.path.join(HERE, "results")

# TEST texts: the same 11 texts the measured-structure probe used (the finding's
# 5 probe texts plus 6 longer/varied ones), so the KL numbers are comparable
# with finding 15's table.  They are only ever evaluated, never fitted on.
TEXTS_TEST = [
    "add milk to my shopping list",
    "remind me to call the dentist on friday at 3pm",
    "list the files in the current directory and show their sizes",
    "the quick brown fox jumps over the lazy dog while the sun sets slowly",
    "please translate this sentence into spanish and send it to maria",
    "summarize the attached document and list every action item with its owner",
    "def f(x):\n    return x * 2 + 1\n",
    "SELECT name, size FROM files WHERE size > 1024 ORDER BY size DESC;",
    "Hola, necesito cancelar mi suscripción y pedir un reembolso completo.",
    "the market opened lower after the central bank held rates steady for a "
    "third meeting, and analysts said the decision was widely expected but the "
    "guidance that followed was not, because it removed the reference to "
    "further tightening that had been in every statement since march",
    "create a calendar event for next tuesday at 9:30 called sync with the "
    "platform team, invite the whole team, and add the meeting notes link",
]
# Extended held-out texts for the cycle-18 larger quality test. Never fitted on.
_EXTRA = ["README.md", "docs/architecture/decoder.md", "docs/architecture/model.md",
          "organ/fused_core.py", "core-rs/src/reason.rs", "tool_system/bfcl_official.py",
          "organ/consumer/claims.py", "model/carry.py"]
for _p in _EXTRA:
    try:
        TEXTS_TEST.append(open(os.path.join(REPO, _p), errors="ignore").read()[:500])
    except OSError:
        pass
# TRAIN texts: disjoint from TEST, used only to fit the linear map and the
# student.  Different domains from the test set where possible.
TEXTS_TRAIN = [
    "set an alarm for 6:45 tomorrow and label it standup",
    "find every invoice from march and total the amounts by customer",
    "translate good morning into japanese and german",
    "import numpy as np\nx = np.linspace(0, 1, 100)\nprint(x.mean())\n",
    "UPDATE users SET active = 0 WHERE last_seen < '2025-01-01';",
    "Bonjour, je voudrais réserver une table pour quatre personnes samedi soir.",
    "the committee reviewed the proposal for two hours before voting, and the "
    "chair noted that the budget office had already flagged the recurring cost "
    "as the part most likely to be challenged in the next session",
    "schedule a 30 minute call with the design team on monday at noon and "
    "attach the latest mockups",
    "list all python files changed in the last week sorted by size",
    "remind me to water the plants every sunday morning",
]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def ids_of(text):
    return torch.tensor([[b for b in text.encode()]])


def forward_logits(model, text):
    with torch.no_grad():
        out = model(ids_of(text))
    lg = out[0] if isinstance(out, tuple) else out
    return lg[0].float()


def kl(p, q):
    lp = torch.log_softmax(p, -1)
    lq = torch.log_softmax(q, -1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())


def top1(p, q):
    return float((p.argmax(-1) == q.argmax(-1)).float().mean())


def eval_texts(model, texts):
    return {t: forward_logits(model, t) for t in texts}


def score(base, got):
    kls = {t: kl(base[t], got[t]) for t in base}
    t1 = [top1(base[t], got[t]) for t in base]
    return {"kl": sum(kls.values()) / len(kls), "top1": sum(t1) / len(t1),
            "kl_max": max(kls.values()),
            "top1_min": min(t1),
            "kl_per_text": kls}


def time_fn(fn, reps=7, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.process_time()
        fn()
        ts.append(time.process_time() - t0)
    return statistics.median(ts)


# --------------------------------------------------------------------------
# pool variants
# --------------------------------------------------------------------------
class PoolVariants:
    """Pool forward replacements, all keeping the shipped router.

    The shipped pool computes all four experts over every row and masks the
    top-k weights (dense compute, sparse routing semantics).  Every variant
    below keeps the router arithmetic identical to the shipped code
    (softmax, topk, renormalise) and changes only what happens after it.
    """

    def __init__(self, pool):
        self.pool = pool
        self.full = pool.forward
        self.linear_maps = {}   # layer -> (d, d) applied as x @ W.T
        self.residual_maps = {} # layer -> (d, d) correction on top of the top-1 expert
        self.pair_residual_maps = {} # layer -> {(e1,e2): (d,d)} router-conditioned correction
        self.student_nets = {}    # layer -> (A, B, C) SwiGLU
        self.linear_kl_maps = {}   # the same shapes, fitted by final-logit KL
        self.student_kl_nets = {}

    # -- shared router ---------------------------------------------------
    def route(self, x, layer):
        p = self.pool
        xf = x.float()
        probs = torch.softmax(p.routers[layer](xf), dim=-1)
        topv, topi = probs.topk(p.k, dim=-1)
        topv = (topv / topv.sum(-1, keepdim=True)).to(x.dtype)
        return topv, topi

    def _expert(self, xg, e):
        p = self.pool
        hh = xg @ p.w1[e]
        half = hh.shape[-1] // 2
        act = F.silu(hh[..., :half]) * hh[..., half:]
        return act @ p.w2[e]

    # -- exact variants --------------------------------------------------
    def grouped_exact(self, x, layer):
        """Row-packed exact pool: each routed row visits only its 2 experts.

        The shipped dense loop does 4 experts x every row; this does 2 experts
        x every row, the same arithmetic per row, with the rows packed per
        expert.  It is the "fuse the two routed SwiGLU experts" kernel in
        Python form: same router, same experts, half the expert GEMM rows.
        """
        p = self.pool
        topv, topi = self.route(x, layer)
        out = torch.zeros_like(x)
        for e in range(p.e):
            hit = (topi == e)
            mask = hit.any(-1)
            if not bool(mask.any()):
                continue
            xg = x[mask]
            w = (topv * hit.to(topv.dtype)).sum(-1, keepdim=True)[mask]
            out[mask] = out[mask] + w * self._expert(xg, e)
        return out

    def single_top1(self, x, layer):
        p = self.pool
        _, topi = self.route(x, layer)
        out = torch.zeros_like(x)
        for e in range(p.e):
            mask = (topi[..., 0] == e)
            if not bool(mask.any()):
                continue
            out[mask] = self._expert(x[mask], e)
        return out

    def mean_all4(self, x, layer):
        p = self.pool
        out = torch.zeros_like(x)
        for e in range(p.e):
            out = out + self._expert(x, e)
        return out / p.e

    def mean_routed2(self, x, layer):
        p = self.pool
        _, topi = self.route(x, layer)
        out = torch.zeros_like(x)
        for e in range(p.e):
            mask = (topi == e).any(-1)
            if not bool(mask.any()):
                continue
            out[mask] = out[mask] + 0.5 * self._expert(x[mask], e)
        return out

    def grouped_mean_routed2(self, x, layer):
        """Row-packed execution of the equal-mean-of-routed-2 map.

        Same expert GEMM rows as grouped_exact (2 experts per row, rows packed
        per expert), but uniform .5 weights instead of the router weights. This
        is the same-configuration test: band/pool row packing plus cheap
        elision in one kernel.
        """
        p = self.pool
        _, topi = self.route(x, layer)
        out = torch.zeros_like(x)
        for e in range(p.e):
            hit = (topi == e)
            mask = hit.any(-1)
            if not bool(mask.any()):
                continue
            xg = x[mask]
            out[mask] = out[mask] + 0.5 * self._expert(xg, e)
        return out

    def _top1_rows(self, X, layer):
        p = self.pool
        probs = torch.softmax(p.routers[layer](X.float()), dim=-1)
        topi = probs.topk(p.k, dim=-1).indices[..., 0]
        out = torch.zeros_like(X)
        for e in range(p.e):
            mask = (topi == e)
            if bool(mask.any()):
                out[mask] = self._expert(X[mask], e)
        return out

    def top1_residual(self, x, layer):
        """One routed expert plus a linear correction fitted to the full pool."""
        return self._top1_rows(x, layer) + x @ self.residual_maps[layer].T

    def top1_residual_router(self, x, layer):
        """Top-1 expert plus a residual linear map conditioned on the routed pair."""
        p = self.pool
        _, topi = self.route(x, layer)
        out = self._top1_rows(x, layer)
        pair = torch.sort(topi, dim=-1).values[..., :2]
        maps = self.pair_residual_maps.get(layer, {})
        for pr, W in maps.items():
            mask = (pair[..., 0] == pr[0]) & (pair[..., 1] == pr[1])
            if bool(mask.any()):
                out[mask] = out[mask] + x[mask] @ W.T
        return out

    def fixed_expert(self, x, layer, e):
        """One fixed expert for every token: the router removed entirely."""
        return self._expert(x, e)

    # -- fitted variants -------------------------------------------------
    def linear(self, x, layer):
        w = self.linear_maps[layer]
        return x @ w.T

    def student(self, x, layer):
        a, b, c = self.student_nets[layer]
        h = x @ a
        g = x @ b
        return (F.silu(h) * g) @ c

    def linear_kl(self, x, layer):
        return x @ self.linear_kl_maps[layer].T

    def student_kl(self, x, layer):
        a, b, c = self.student_kl_nets[layer]
        h = x @ a
        g = x @ b
        return (F.silu(h) * g) @ c

    def pool_off(self, x, layer):
        return torch.zeros_like(x)

    # -- fitting ---------------------------------------------------------
    def fit_linear(self, caps, ridge=1e-4):
        for layer, (X, Y) in caps.items():
            X = X.float()
            Y = Y.float()
            n, d = X.shape
            XtX = X.T @ X
            lam = ridge * (torch.trace(XtX) / d).clamp_min(1e-8)
            W = torch.linalg.solve(XtX + lam * torch.eye(d), X.T @ Y)
            self.linear_maps[layer] = W.T  # out = x @ W.T

    def fit_residual(self, caps, ridge=1e-4):
        for layer, (X, Y) in caps.items():
            X = X.float(); Y = Y.float()
            base = self._top1_rows(X, layer)
            R = Y - base
            n, d = X.shape
            XtX = X.T @ X
            lam = ridge * (torch.trace(XtX) / d).clamp_min(1e-8)
            W = torch.linalg.solve(XtX + lam * torch.eye(d), X.T @ R)
            self.residual_maps[layer] = W.T

    def fit_pair_residual(self, caps, ridge=1e-3, min_rows=48):
        for layer, (X, Y) in caps.items():
            X = X.float(); Y = Y.float()
            base = self._top1_rows(X, layer)
            R = Y - base
            probs = torch.softmax(self.pool.routers[layer](X), dim=-1)
            topi = probs.topk(self.pool.k, dim=-1).indices
            pair = torch.sort(topi, dim=-1).values[:, :2]
            d = X.shape[1]
            maps = {}
            for e1 in range(self.pool.e):
                for e2 in range(e1, self.pool.e):
                    mask = (pair[:, 0] == e1) & (pair[:, 1] == e2)
                    if int(mask.sum()) < min_rows:
                        continue
                    Xg, Rg = X[mask], R[mask]
                    XtX = Xg.T @ Xg
                    lam = ridge * (torch.trace(XtX) / d).clamp_min(1e-8)
                    W = torch.linalg.solve(XtX + lam * torch.eye(d), Xg.T @ Rg)
                    maps[(e1, e2)] = W.T
            self.pair_residual_maps[layer] = maps

    def fit_student(self, caps, hidden=64, steps=1200, lr=3e-3):
        torch.manual_seed(0)
        opt_params = []
        for layer, (X, Y) in caps.items():
            d = X.shape[1]
            A = torch.nn.Parameter(torch.randn(d, hidden) * (1.0 / d ** 0.5))
            B = torch.nn.Parameter(torch.randn(d, hidden) * (1.0 / d ** 0.5))
            C = torch.nn.Parameter(torch.randn(hidden, d) * (1.0 / hidden ** 0.5))
            self.student_nets[layer] = (A, B, C)
            opt_params += [A, B, C]
        opt = torch.optim.Adam(opt_params, lr=lr)
        Xs = {l: caps[l][0].float() for l in caps}
        Ys = {l: caps[l][1].float() for l in caps}
        for step in range(steps):
            opt.zero_grad()
            loss = 0.0
            for layer in caps:
                a, b, c = self.student_nets[layer]
                h = Xs[layer] @ a
                g = Xs[layer] @ b
                out = (F.silu(h) * g) @ c
                loss = loss + F.mse_loss(out, Ys[layer])
            loss.backward()
            opt.step()
        return float(loss)

    def fit_kl(self, model, texts, which, steps=100, lr=1e-4):
        """Fine-tune a fitted variant through the arm by final-logit KL.

        The target is the arm's own logits, so this is distillation of the
        whole model, not of the pool output: an error the arm amplifies is
        penalised where an MSE on the pool output would not see it.  Fitted on
        TRAIN texts only; the arm's weights are frozen.
        """
        model.eval()
        saved = {n: p.requires_grad for n, p in model.named_parameters()}
        for p in model.parameters():
            p.requires_grad_(False)
        model.pool.forward = self.full
        with torch.no_grad():
            teacher = [forward_logits(model, t) for t in texts]
        if which == "linear":
            # a fresh copy: the MSE-fitted map must survive the comparison
            self.linear_kl_maps = {l: w.detach().clone()
                                   for l, w in self.linear_maps.items()}
            params = list(self.linear_kl_maps.values())
        else:
            self.student_kl_nets = {
                l: tuple(q.detach().clone() for q in trip)
                for l, trip in self.student_nets.items()}
            params = [q for trip in self.student_kl_nets.values() for q in trip]
        for q in params:
            q.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=lr)
        model.pool.forward = getattr(self, which + "_kl")
        ids = [ids_of(t) for t in texts]
        loss = None
        for _ in range(steps):
            opt.zero_grad()
            loss = None
            for i in range(len(texts)):
                out = model(ids[i])
                lg = (out[0] if isinstance(out, tuple) else out)[0].float()
                lp = torch.log_softmax(lg, -1)
                lq = torch.log_softmax(teacher[i], -1)
                term = (lp.exp() * (lp - lq)).sum(-1).mean()
                loss = term if loss is None else loss + term
            loss.backward()
            opt.step()
        for n, p in model.named_parameters():
            p.requires_grad_(saved[n])
        model.pool.forward = self.full
        return float(loss.detach())

    def param_counts(self):
        return {
            "linear_per_layer": 128 * 128,
            "linear_total": 128 * 128 * 8,
            "student_per_layer": 128 * 64 * 2 + 64 * 128,
            "student_total": (128 * 64 * 2 + 64 * 128) * 8,
        }


# --------------------------------------------------------------------------
# capture
# --------------------------------------------------------------------------
def capture(model, texts):
    """Return per-layer (X, Y): pool input rows and pool output rows."""
    caps = {}
    orig = model.pool.forward

    def rec(x, layer):
        out = orig(x, layer)
        X = x.detach().reshape(-1, x.shape[-1]).clone()
        Y = out.detach().reshape(-1, out.shape[-1]).clone()
        if layer in caps:
            caps[layer] = (torch.cat([caps[layer][0], X]),
                           torch.cat([caps[layer][1], Y]))
        else:
            caps[layer] = (X, Y)
        return out

    model.pool.forward = rec
    with torch.no_grad():
        for t in texts:
            model(ids_of(t))
    model.pool.forward = orig
    return caps


# --------------------------------------------------------------------------
# quality
# --------------------------------------------------------------------------
def quality_section(model, variants):
    base = eval_texts(model, TEXTS_TEST)
    out = {}
    for name in ("pool_off", "single_top1", "mean_all4", "mean_routed2",
                 "linear", "student", "grouped_exact", "grouped_mean_routed2",
                 "top1_residual", "top1_residual_router",
                 "linear_kl", "student_kl"):
        model.pool.forward = getattr(variants, name)
        got = eval_texts(model, TEXTS_TEST)
        out[name] = score(base, got)
        print("  %-14s KL %.6f  top1 %.4f  KL_max %.6f" %
              (name, out[name]["kl"], out[name]["top1"], out[name]["kl_max"]))
    for e in range(model.pool.e):
        model.pool.forward = lambda x, layer, e=e: variants.fixed_expert(
            x, layer, e)
        got = eval_texts(model, TEXTS_TEST)
        name = "fixed_e%d" % e
        out[name] = score(base, got)
        print("  %-14s KL %.6f  top1 %.4f  KL_max %.6f" %
              (name, out[name]["kl"], out[name]["top1"], out[name]["kl_max"]))
    model.pool.forward = variants.full

    # exactness of the row-packed form against the shipped pool on one input
    x = torch.randn(1, 64, 128)
    with torch.no_grad():
        a = variants.full(x, 0)
        b = variants.grouped_exact(x, 0)
    diff = (a - b).abs()
    out["grouped_exact_parity"] = {
        "max_abs_diff": float(diff.max()),
        "frac_elements_differing": float((diff > 0).float().mean()),
        "identical": bool(torch.equal(a, b)),
    }
    print("  grouped-exact parity: max|d| %.3e, identical %s" %
          (out["grouped_exact_parity"]["max_abs_diff"],
           out["grouped_exact_parity"]["identical"]))

    # fitted-variant train / test MSE on pool output, to separate "the student
    # is bad" from "the arm amplifies the pool error"
    caps_test = capture(model, TEXTS_TEST)
    for name in ("linear", "student"):
        mses = []
        with torch.no_grad():
            for layer, (X, Y) in caps_test.items():
                P = getattr(variants, name)(X.unsqueeze(0), layer).squeeze(0)
                mses.append(float(F.mse_loss(P, Y)))
        out[name + "_pool_mse_test"] = sum(mses) / len(mses)
    return out


# --------------------------------------------------------------------------
# speed
# --------------------------------------------------------------------------
def decode_tiles(model, n_tiles, start=2):
    data = (b"the quick brown fox jumps over the lazy dog while the sun sets "
            b"slowly and the decoder keeps a rolling window of the last bytes ")
    data = (data * 64)[: (start + n_tiles) * 64]
    ids = torch.tensor([list(data)])
    st = {}
    rows = []
    with torch.no_grad():
        for ti in range(start + n_tiles):
            c0 = time.process_time()
            model(ids[:, ti * 64:(ti + 1) * 64], state=st, state_out=st)
            c = time.process_time() - c0
            if ti >= start:
                rows.append(c)
    return rows


def speed_section(model, variants, caps):
    # real hidden states from every layer of a few train texts
    xs = []
    for layer in range(8):
        X = caps[layer][0][:256]
        for i in range(0, X.shape[0], 64):
            xs.append((X[i:i + 64].unsqueeze(0), layer))

    def pool_run(name):
        fn = getattr(variants, name)
        for x, layer in xs:
            fn(x, layer)

    pool_ms = {}
    names = ["full", "grouped_exact", "grouped_mean_routed2", "single_top1",
             "top1_residual", "top1_residual_router", "mean_all4", "mean_routed2", "linear", "student", "pool_off"]
    # interleaved rounds: the box is shared, so a variant's absolute time in
    # one round is meaningless; the ratio inside a round is not.
    rounds = {n: [] for n in names}
    for _ in range(5):
        for n in names:
            if n == "full":
                t = time_fn(lambda: [variants.full(x, l) for x, l in xs],
                            reps=1, warm=0)
            else:
                t = time_fn(lambda: pool_run(n), reps=1, warm=0)
            rounds[n].append(t)
    for n in names:
        pool_ms[n] = 1000 * statistics.median(rounds[n])
    base = pool_ms["full"]
    for n in names:
        pool_ms[n + "_speedup"] = base / pool_ms[n] if pool_ms[n] else None

    # end to end: the tile loop with the variant installed
    e2e = {}
    for n in ("full", "grouped_exact", "grouped_mean_routed2", "single_top1", "mean_routed2", "student", "pool_off"):
        model.pool.forward = getattr(variants, n)
        rows = decode_tiles(model, n_tiles=8)
        e2e[n] = {"ms_per_tile_cpu": 1000 * statistics.median(rows),
                  "tok_s_cpu": 64 / statistics.median(rows)}
    model.pool.forward = variants.full
    b = e2e["full"]["ms_per_tile_cpu"]
    for n in e2e:
        e2e[n]["speedup"] = b / e2e[n]["ms_per_tile_cpu"]
    print("  pool ms:", {k: round(v, 3) for k, v in pool_ms.items()
                          if isinstance(v, float)})
    print("  e2e ms/tile:", {k: round(v["ms_per_tile_cpu"], 2)
                              for k, v in e2e.items()})
    return {"pool_ms": pool_ms, "pool_calls": len(xs),
            "pool_rows_per_call": 64,
            "e2e_decode": e2e,
            "threads": torch.get_num_threads()}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="quality,speed")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=RESULTS)
    args = ap.parse_args()
    want = set(args.sections.split(","))
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    model, _ = load_arm(CKPT)
    model.eval()
    variants = PoolVariants(model.pool)
    res = {"ckpt": CKPT, "threads": torch.get_num_threads(),
           "torch": torch.__version__,
           "test_texts": len(TEXTS_TEST), "train_texts": len(TEXTS_TRAIN),
           "loadavg": open("/proc/loadavg").read().strip().split()[:3],
           "param_counts": variants.param_counts()}
    print("arm", CKPT, "params", sum(p.numel() for p in model.parameters()),
          "threads", torch.get_num_threads())

    # fit on TRAIN only, once; both sections use the same fitted variants
    print("[fit] capturing train activations")
    caps_train = capture(model, TEXTS_TRAIN)
    variants.fit_linear(caps_train)
    variants.fit_residual(caps_train)
    variants.fit_pair_residual(caps_train)
    final_mse = variants.fit_student(caps_train)
    res["student_final_train_mse"] = final_mse
    print("  student final train MSE %.6f" % final_mse)
    # KL distillation through the arm, on TRAIN texts only
    t0 = time.process_time()
    variants.fit_kl(model, TEXTS_TRAIN, "linear", steps=100, lr=1e-4)
    variants.fit_kl(model, TEXTS_TRAIN, "student", steps=100, lr=1e-4)
    res["kl_fit_cpu_s"] = time.process_time() - t0
    print("  KL distillation %.1f s" % res["kl_fit_cpu_s"])

    if "quality" in want:
        print("[quality]")
        res["quality"] = quality_section(model, variants)
    if "speed" in want:
        print("[speed]")
        res["speed"] = speed_section(model, variants, caps_train)

    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", os.path.join(args.out, "results.json"))


if __name__ == "__main__":
    main()
