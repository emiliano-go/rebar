#!/usr/bin/env python3
"""RoPE-Budget (super-transformers candidate 05) on the shipped Rebar 3.08M arm.

CPU only. Measures, on the real arm/decoder checkpoint:

  E1 baseline CE/PPL on held-out byte corpora (repo docs + intent val rows)
  E2 per-layer phase-off sensitivity (all 16 rotary pairs replaced by identity)
  E3 per-layer per-pair sensitivity (one pair off at a time, 8 x 16 = 128 runs)
  E4 fixed-budget rotary/NoPE allocation variants at B = 128/96/64/32 pairs
  E5 length extrapolation of selected allocations (last-32-byte CE at 64..512)
  E6 forward speed of selected allocations (1 thread, median of interleaved reps)
  E7 coverage-upgrade benefit (uniform 8 -> 16 pairs on one layer) vs E2 ranking

The method note methods/05-rope-budget.md is not present in the checkout, so the
design follows the INDEX.md entry: phase-off profiling, nested frequency-pair
subsets from one master bank, allocation under a fixed total pair budget, and
NoPE layers as the zero-coverage endpoint.

head_dim is 32, so a layer has at most 16 rotary pairs and the full budget is
8 layers x 16 = 128 pairs. Pair index 0 is the highest frequency.

Usage:
  TMPDIR=/data/agent-work/tmp python rope_budget_probe.py \
      --out results/rope_budget.json
"""
import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))
from loader import load_arm  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
INTENT_VAL = "/data/ornith-byte/intent/val.jsonl"
DOCS = [
    "docs/architecture/model.md",
    "docs/architecture/decoder.md",
    "docs/architecture/layers.md",
    "docs/architecture/consumer.md",
    "docs/architecture/carry.md",
    "README.md",
]


# --------------------------------------------------------------------------
# corpus
# --------------------------------------------------------------------------
def load_corpora(doc_bytes=256, n_intent=60):
    docs = []
    for rel in DOCS:
        path = os.path.join(ROOT, rel)
        if os.path.exists(path):
            with open(path, "rb") as fh:
                blob = fh.read()[:doc_bytes]
            if blob:
                docs.append((rel, blob))
    intent = []
    if os.path.exists(INTENT_VAL):
        with open(INTENT_VAL) as fh:
            for i, line in enumerate(fh):
                if i >= n_intent:
                    break
                row = json.loads(line)
                blob = (row.get("text", "") + "\n" + row.get("target", "") + "\n").encode()
                if blob:
                    intent.append(("val:%d" % i, blob))
    return docs, intent


def chunks_of(blobs, size=512):
    """Concatenate short rows into fixed-size chunks, for long-position probes."""
    stream = b"".join(blobs)
    return [("chunk:%d" % i, stream[i:i + size])
            for i in range(0, max(1, len(stream) - size + 1), size)]


def ids_of(blob):
    return torch.tensor([list(blob)], dtype=torch.long)


def nll_tokens(logits, ids):
    """(sum NLL, token count) for next-byte prediction."""
    lp = torch.log_softmax(logits[0, :-1].float(), -1)
    tgt = ids[0, 1:]
    return float(-lp.gather(-1, tgt[:, None]).sum()), int(tgt.numel())


# --------------------------------------------------------------------------
# pair-masked RoPE
# --------------------------------------------------------------------------
class PairMaskRoPE(torch.nn.Module):
    """OnFlyRoPE with a per-pair on/off mask.

    A disabled pair gets frequency 0, which is exactly cos=1, sin=0, i.e. the
    identity rotation on that pair. All pairs on delegates to the original
    module so the baseline is bit-identical; all pairs off returns x.
    """

    def __init__(self, base, keep):
        super().__init__()
        self.base = base
        self.register_buffer("keep", torch.as_tensor(keep, dtype=torch.bool))

    def forward(self, x, pos):
        keep = self.keep
        if bool(keep.all()):
            return self.base(x, pos)
        if not bool(keep.any()):
            return x
        inv = self.base.inv.to(x.device) * keep.to(x.device)
        if pos.dim() == 2:
            freqs = pos.float()[..., None] * inv
            cos = freqs.cos().to(x.dtype)[:, None]
            sin = freqs.sin().to(x.dtype)[:, None]
        else:
            freqs = torch.outer(pos.float(), inv)
            cos = freqs.cos().to(x.dtype)[None, None]
            sin = freqs.sin().to(x.dtype)[None, None]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RopePatcher:
    """Swap every block's RoPE for a pair-masked version, then restore."""

    def __init__(self, model):
        self.model = model
        self.orig = [blk.rope for blk in model.blocks]
        self.npairs = self.orig[0].inv.numel()
        self.nlayers = len(self.orig)

    def apply(self, cfg):
        for li, blk in enumerate(self.model.blocks):
            want = set(cfg[li])
            keep = [p in want for p in range(self.npairs)]
            if all(keep):
                blk.rope = self.orig[li]
            else:
                blk.rope = PairMaskRoPE(self.orig[li], keep)

    def reset(self):
        for li, blk in enumerate(self.model.blocks):
            blk.rope = self.orig[li]


def full_cfg(nlayers, npairs):
    return [list(range(npairs)) for _ in range(nlayers)]


def save(report, path):
    """Incremental save: a later stage crashing must not lose earlier stages."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)


def run_cfg(model, patcher, cfg, rows):
    patcher.apply(cfg)
    try:
        nll = ntok = 0
        for _, blob in rows:
            ids = ids_of(blob)
            with torch.inference_mode():
                out = model(ids)
            logits = out[0] if isinstance(out, tuple) else out
            a, b = nll_tokens(logits, ids)
            nll += a
            ntok += b
        return nll / ntok
    finally:
        patcher.reset()


def logits_of(model, ids):
    with torch.inference_mode():
        out = model(ids)
    return (out[0] if isinstance(out, tuple) else out)[0].float()


# --------------------------------------------------------------------------
# allocation rules
# --------------------------------------------------------------------------
def alloc_uniform(budget, nlayers, cap, which="nested"):
    c = budget // nlayers
    rem = budget - c * nlayers
    out = []
    for i in range(nlayers):
        n = c + (1 if i < rem else 0)
        n = min(n, cap)
        if which == "nested":
            out.append(list(range(n)))
        elif which == "lowfreq":
            out.append(list(range(cap - n, cap)))
        elif which == "interleaved":
            step = cap / n if n else 1
            out.append(sorted({min(cap - 1, int(round(j * step))) for j in range(n)}))
        else:
            raise ValueError(which)
    return out


def alloc_greedy(scores, budget, cap):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    out = [[] for _ in scores]
    left = budget
    for i in order:
        take = min(cap, left)
        out[i] = list(range(take))
        left -= take
        if not left:
            break
    return out


def alloc_waterfill(scores, budget, cap):
    s = [max(float(v), 0.0) for v in scores]
    tot = sum(s)
    if tot <= 0:
        return alloc_uniform(budget, len(scores), cap)
    raw = [budget * v / tot for v in s]
    out = [list(range(min(cap, int(math.floor(r))))) for r in raw]
    left = budget - sum(len(c) for c in out)
    frac = sorted(range(len(s)), key=lambda i: -(raw[i] - math.floor(raw[i])))
    j = 0
    while left > 0:
        i = frac[j % len(frac)]
        if len(out[i]) < cap:
            out[i] = list(range(len(out[i]) + 1))
            left -= 1
        j += 1
    while left < 0:  # cap overflow: remove from the smallest fractional share
        i = min(range(len(s)), key=lambda k: raw[k] - len(out[k]))
        out[i] = out[i][:-1]
        left += 1
    return out


# --------------------------------------------------------------------------
# length extrapolation and speed
# --------------------------------------------------------------------------
def last_bytes_ce(model, blob, upto, tail=32):
    ids = ids_of(blob[:upto])
    logits = logits_of(model, ids)
    lp = torch.log_softmax(logits[-tail - 1:-1], -1)
    tgt = ids[0, -tail:]
    return float(-lp.gather(-1, tgt[:, None]).mean())


def time_variants(model, patcher, variants, ids, reps=5, warmup=2):
    for _ in range(warmup):
        for cfg in variants.values():
            patcher.apply(cfg)
            with torch.inference_mode():
                model(ids)
            patcher.reset()
    times = {name: [] for name in variants}
    for _ in range(reps):
        for name, cfg in variants.items():
            patcher.apply(cfg)
            try:
                with torch.inference_mode():
                    t0 = time.perf_counter()
                    model(ids)
                    dt = time.perf_counter() - t0
            finally:
                patcher.reset()
            times[name].append(dt)
    out = {}
    for name, ts in times.items():
        ts = sorted(ts)
        med = ts[len(ts) // 2]
        out[name] = {
            "median_s": med,
            "min_s": ts[0],
            "max_s": ts[-1],
            "bytes": int(ids.numel()),
            "bytes_per_s_median": ids.numel() / med,
            "reps_s": ts,
        }
    return out


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "rope_budget.json"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--doc-bytes", type=int, default=256)
    ap.add_argument("--intent-rows", type=int, default=60)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    t_start = time.time()
    model, ck = load_arm(CKPT)
    model.eval()
    patcher = RopePatcher(model)
    L, P = patcher.nlayers, patcher.npairs
    docs, intent = load_corpora(args.doc_bytes, args.intent_rows)
    # Long-position corpus: held-out intent rows concatenated into 512-byte
    # chunks. The repo docs are kept only as an out-of-distribution reference:
    # this intent-trained arm scores worse than a uniform byte distribution
    # there (CE > ln 256), so they cannot rank positional demand.
    intent_long = chunks_of([b for _, b in intent])[:3]

    report = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "ckpt": CKPT,
            "ckpt_bytes": os.path.getsize(CKPT),
            "params": sum(p.numel() for p in model.parameters()),
            "layers": L,
            "pairs_per_layer": P,
            "head_dim": 2 * P,
            "full_budget_pairs": L * P,
            "threads": args.threads,
            "torch": torch.__version__,
            "device": "cpu",
            "docs": [[n, len(b)] for n, b in docs],
            "intent_rows": len(intent),
            "intent_long": [[n, len(b)] for n, b in intent_long],
            "method_doc": "research/findings/2026-12/super-transformers/methods/"
                           "05-rope-budget.md (absent from checkout; INDEX.md used)",
        },
        "baseline": {},
        "layer_off": {},
        "pair_off": {},
        "alloc": {},
        "length": {},
        "speed": {},
        "upgrade": {},
    }

    # E1 baseline ---------------------------------------------------------
    base_docs = run_cfg(model, patcher, full_cfg(L, P), docs)
    base_int = run_cfg(model, patcher, full_cfg(L, P), intent)
    base_long = run_cfg(model, patcher, full_cfg(L, P), intent_long)
    report["baseline"] = {
        "ce_docs_ood": base_docs,
        "ppl_docs_ood": math.exp(base_docs),
        "ce_intent": base_int,
        "ppl_intent": math.exp(base_int),
        "ce_intent_long": base_long,
        "ppl_intent_long": math.exp(base_long),
    }
    print("[E1] baseline ce_docs_ood=%.6f ce_intent=%.6f ce_intent_long=%.6f"
          % (base_docs, base_int, base_long), flush=True)

    # E2 per-layer phase-off ---------------------------------------------
    for li in range(L):
        cfg = full_cfg(L, P)
        cfg[li] = []
        ce_i = run_cfg(model, patcher, cfg, intent)
        ce_l = run_cfg(model, patcher, cfg, intent_long)
        report["layer_off"]["L%d" % li] = {
            "ce_intent": ce_i,
            "d_ce_intent": ce_i - base_int,
            "ce_intent_long": ce_l,
            "d_ce_intent_long": ce_l - base_long,
        }
        print("[E2] L%d off: d_ce_intent=%+.6f d_ce_intent_long=%+.6f"
              % (li, ce_i - base_int, ce_l - base_long), flush=True)
    save(report, args.out)

    # E3 per-layer per-pair ----------------------------------------------
    for li in range(L):
        row = []
        for p in range(P):
            cfg = full_cfg(L, P)
            cfg[li] = [q for q in range(P) if q != p]
            ce_i = run_cfg(model, patcher, cfg, intent)
            row.append(ce_i - base_int)
        report["pair_off"]["L%d" % li] = row
        print("[E3] L%d pair dCE: %s" % (li, " ".join("%+.5f" % v for v in row)), flush=True)
    save(report, args.out)

    pair_delta = report["pair_off"]
    demand = [sum(pair_delta["L%d" % li]) for li in range(L)]
    phase_delta = [report["layer_off"]["L%d" % li]["d_ce_intent"] for li in range(L)]
    report["demand"] = {
        "pair_sum": demand,
        "phase_off": phase_delta,
        "rank_pair_sum": sorted(range(L), key=lambda i: -demand[i]),
        "rank_phase_off": sorted(range(L), key=lambda i: -phase_delta[i]),
    }

    # E4 allocation variants ---------------------------------------------
    budgets = [128, 96, 64, 32]
    for B in budgets:
        if B >= L * P:
            continue
        variants = {
            "uniform_nested": alloc_uniform(B, L, P, "nested"),
            "uniform_lowfreq": alloc_uniform(B, L, P, "lowfreq"),
            "uniform_interleaved": alloc_uniform(B, L, P, "interleaved"),
            "profile_greedy": alloc_greedy(demand, B, P),
            "profile_waterfill": alloc_waterfill(demand, B, P),
            "anti_profile": alloc_greedy([-v for v in demand], B, P),
        }
        if B == 64:
            # 4 full layers + 4 NoPE layers = the same 64-pair budget, as a
            # structured alternative to profile_greedy's top-4 choice.
            variants["nope_alternating"] = [[p for p in range(P)] if i % 2 == 0 else []
                                            for i in range(L)]
            variants["nope_all"] = [[] for _ in range(L)]
        report["alloc"]["B%d" % B] = {}
        for name, cfg in variants.items():
            ce_i = run_cfg(model, patcher, cfg, intent)
            ce_l = run_cfg(model, patcher, cfg, intent_long)
            report["alloc"]["B%d" % B][name] = {
                "coverage": [len(c) for c in cfg],
                "ce_intent": ce_i,
                "d_ce_intent": ce_i - base_int,
                "ppl_intent": math.exp(ce_i),
                "ce_intent_long": ce_l,
                "d_ce_intent_long": ce_l - base_long,
                "ppl_intent_long": math.exp(ce_l),
            }
            print("[E4] B=%d %-20s cov=%s dCE_int=%+.6f dCE_long=%+.6f"
                  % (B, name, [len(c) for c in cfg], ce_i - base_int,
                     ce_l - base_long), flush=True)

    save(report, args.out)

    # E5 length extrapolation --------------------------------------------
    long_blob = intent_long[0][1][:512]
    len_variants = {
        "baseline_full": full_cfg(L, P),
        "uniform_B64": alloc_uniform(64, L, P, "nested"),
        "profile_greedy_B64": alloc_greedy(demand, 64, P),
        "anti_profile_B64": alloc_greedy([-v for v in demand], 64, P),
        "nope_all": [[] for _ in range(L)],
    }
    lengths = [64, 128, 192, 256, 384, 512]
    for name, cfg in len_variants.items():
        patcher.apply(cfg)
        try:
            vals = {}
            for upto in lengths:
                if upto > len(long_blob):
                    continue
                vals[str(upto)] = last_bytes_ce(model, long_blob, upto)
            report["length"][name] = vals
        finally:
            patcher.reset()
        print("[E5] %-20s %s" % (name, json.dumps(report["length"][name])), flush=True)

    save(report, args.out)

    # E6 speed ------------------------------------------------------------
    speed_variants = {
        "baseline_full": full_cfg(L, P),
        "uniform_B64": alloc_uniform(64, L, P, "nested"),
        "profile_greedy_B64": alloc_greedy(demand, 64, P),
        "nope_all": [[] for _ in range(L)],
    }
    report["speed"]["T512"] = time_variants(model, patcher, speed_variants,
                                           ids_of(long_blob), reps=args.reps)
    report["speed"]["T128"] = time_variants(model, patcher, speed_variants,
                                           ids_of(long_blob[:128]), reps=args.reps)
    for T in ("T128", "T512"):
        for name, v in report["speed"][T].items():
            print("[E6] %s %-20s median=%.4fs bytes/s=%.1f"
                  % (T, name, v["median_s"], v["bytes_per_s_median"]), flush=True)

    save(report, args.out)

    # E7 coverage-upgrade benefit at B=64 --------------------------------
    base_cov = [list(range(8)) for _ in range(L)]
    ce_cov = run_cfg(model, patcher, base_cov, intent)
    for li in range(L):
        cfg = [list(c) for c in base_cov]
        cfg[li] = list(range(P))
        ce_i = run_cfg(model, patcher, cfg, intent)
        report["upgrade"]["L%d" % li] = {
            "ce_intent": ce_i,
            "benefit": ce_cov - ce_i,
        }
        print("[E7] L%d upgrade 8->16: benefit=%+.6f" % (li, ce_cov - ce_i), flush=True)
    report["upgrade"]["base_ce_intent_uniform8"] = ce_cov
    report["upgrade"]["base_d_ce_intent_uniform8"] = ce_cov - base_int
    report["upgrade"]["benefit_by_layer"] = [
        report["upgrade"]["L%d" % li]["benefit"] for li in range(L)]

    report["meta"]["wall_s"] = time.time() - t_start
    save(report, args.out)
    print("[done] %s  wall=%.1fs" % (args.out, report["meta"]["wall_s"]), flush=True)


if __name__ == "__main__":
    main()
