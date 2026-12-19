"""Train and evaluate the Ark reference against matched baselines.

Every variant is parameter-matched (by searching the gated-MLP width) and sees
the same data, in the same order, for the same number of steps and seeds.

Tasks
  lm       byte-level next-byte LM on the ornith-byte corpus (perplexity)
  repair   denoising LM: corrupted input, clean next byte (Rebar's repair job)
  mqar     multi-query associative recall
  binding  many key->value pairs, one query
  copy     copy the first half of a sequence into the second half
  needle   one needle token in a haystack, queried at the end
  probe    linear probe on hidden states (fact recall + induction), no scorer

Usage
  python run_experiments.py --all --out results.json
  python run_experiments.py --one --task mqar --variant ark --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from ark_proto import ArkLM, Cfg, count_params, memory_scalars  # noqa: E402

CORPUS = "/data/ornith-byte/corpus"
VARIANTS = ["softmax", "linear", "hybrid", "ark", "ark_random", "ark_periodic"]
TASKS = ["lm", "repair", "mqar", "binding", "copy", "needle"]


# ---------------------------------------------------------------------------
# Data


class ByteCorpus:
    def __init__(self, split: str, seq: int):
        path = os.path.join(CORPUS, f"{split}.txt")
        with open(path, "rb") as f:
            raw = f.read()
        self.data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long()
        self.seq = seq

    def batch(self, batch: int, gen: torch.Generator):
        T = self.seq
        hi = self.data.numel() - T - 2
        starts = torch.randint(0, hi, (batch,), generator=gen)
        idx = starts[:, None] + torch.arange(T + 1)[None, :]
        chunk = self.data[idx]                       # (B,T+1)
        return chunk[:, :-1], chunk[:, 1:]

    def repair_batch(self, batch: int, gen: torch.Generator, corrupt: float = 0.15):
        x, y = self.batch(batch, gen)
        mask = torch.rand(x.shape, generator=gen) < corrupt
        # Replace corrupted bytes by random other bytes; the target stays clean.
        noise = torch.randint(0, 256, x.shape, generator=gen)
        x = torch.where(mask, noise, x)
        return x, y


def make_batch(task: str, batch: int, seq: int, gen: torch.Generator,
               vocab: int, n_pairs: int = 16, corpus: ByteCorpus | None = None):
    """Return (ids, targets) with -100 at unscored positions."""
    if task in ("lm", "repair"):
        assert corpus is not None
        x, y = (corpus.batch(batch, gen) if task == "lm"
                else corpus.repair_batch(batch, gen))
        return x, y
    if task == "mqar":
        lo, hi = 2 * n_pairs, vocab
        fill = seq - 4 * n_pairs
        assert fill >= 0, (seq, n_pairs)
        ids = torch.empty(batch, seq, dtype=torch.long)
        tgt = torch.full((batch, seq), -100, dtype=torch.long)
        for b in range(batch):
            keys = torch.randperm(n_pairs, generator=gen)
            vals = keys + n_pairs
            perm = torch.randperm(n_pairs, generator=gen)
            pairs = torch.stack([keys[perm], vals[perm]], 1).reshape(-1)
            qperm = torch.randperm(n_pairs, generator=gen)
            queries = torch.stack([keys[qperm], vals[qperm]], 1).reshape(-1)
            filler = torch.randint(lo, hi, (fill,), generator=gen)
            row = torch.cat([filler, pairs, queries])
            ids[b] = row
            q0 = fill + 2 * n_pairs
            for j in range(n_pairs):
                tgt[b, q0 + 2 * j] = row[q0 + 2 * j + 1]
        return ids, tgt
    if task == "binding":
        ids = torch.empty(batch, seq, dtype=torch.long)
        tgt = torch.full((batch, seq), -100, dtype=torch.long)
        n = n_pairs
        fill = seq - (2 * n + 2)
        assert fill >= 0
        for b in range(batch):
            keys = torch.randperm(n, generator=gen)
            vals = keys + n
            perm = torch.randperm(n, generator=gen)
            pairs = torch.stack([keys[perm], vals[perm]], 1).reshape(-1)
            q = int(torch.randint(0, n, (1,), generator=gen))
            filler = torch.randint(2 * n, vocab, (fill,), generator=gen)
            row = torch.cat([filler, pairs, torch.tensor([keys[q], vocab - 1])])
            ids[b] = row
            tgt[b, -1] = vals[q]
        return ids, tgt
    if task == "copy":
        half = seq // 2
        x = torch.randint(0, vocab, (batch, half), generator=gen)
        ids = torch.cat([x, x], 1)
        tgt = torch.full((batch, seq), -100, dtype=torch.long)
        tgt[:, half:] = x
        return ids, tgt
    if task == "needle":
        n_needles = 8
        ids = torch.randint(0, vocab - n_needles - 1, (batch, seq - 1), generator=gen)
        needles = torch.randint(vocab - n_needles - 1, vocab - 1, (batch,), generator=gen)
        pos = torch.randint(0, seq - 2, (batch,), generator=gen)
        ids[torch.arange(batch), pos] = needles
        ids = torch.cat([ids, torch.full((batch, 1), vocab - 1)], 1)
        tgt = torch.full((batch, seq), -100, dtype=torch.long)
        tgt[:, -1] = needles
        return ids, tgt
    raise ValueError(task)


def task_vocab(task: str) -> int:
    if task in ("lm", "repair"):
        return 256
    if task == "mqar":
        return 72
    if task == "binding":
        return 48
    if task == "copy":
        return 32
    if task == "needle":
        return 40
    raise ValueError(task)


# ---------------------------------------------------------------------------
# Matching and measurement


def build_matched(cfg: Cfg, target_params: int) -> ArkLM:
    lo, hi = 16, 1024
    best, best_err = None, None
    while lo <= hi:
        mid = (lo + hi) // 2
        cfg.mlp_hidden = mid
        n = count_params(ArkLM(cfg))
        err = abs(n - target_params)
        if best_err is None or err < best_err:
            best, best_err = mid, err
        if n < target_params:
            lo = mid + 1
        else:
            hi = mid - 1
    cfg.mlp_hidden = best
    return ArkLM(cfg)


def routing_stats(model: ArkLM) -> dict:
    rets = model.retention_per_layer()
    n = len(rets)
    mean = sum(rets) / n
    var = sum((r - mean) ** 2 for r in rets) / n
    # Normalised entropy of the layer allocation (1 = even, 0 = one layer).
    tot = sum(rets) or 1.0
    share = [r / tot for r in rets if r > 0]
    import math
    ent = -sum(s * math.log(s) for s in share) / math.log(n) if len(share) > 1 else 0.0
    return {"retention_per_layer": rets, "retention_mean": mean,
            "retention_std": var ** 0.5, "retention_entropy": ent}


# ---------------------------------------------------------------------------
# One run


def run_one(task: str, variant: str, seed: int, steps: int, batch: int, seq: int,
            d: int, layers: int, heads: int, kv_heads: int, head_dim: int,
            target_linear: float, threads: int, n_pairs: int, device: str,
            lr: float, aux_weight: float, target_override: int = 0) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    gen = torch.Generator().manual_seed(seed + 1000)
    ev_gen = torch.Generator().manual_seed(seed + 9000)
    vocab = task_vocab(task)
    corpus = ByteCorpus("train", seq) if task in ("lm", "repair") else None
    ev_corpus = ByteCorpus("val", seq) if task in ("lm", "repair") else None

    common = dict(vocab=vocab, seq=seq, d=d, layers=layers, heads=heads,
                  kv_heads=kv_heads, head_dim=head_dim, target_linear=target_linear,
                  alignment_weight=aux_weight, num_aux_queries=1, lora_rank=4)
    ref = ArkLM(Cfg(**common, mode="ark"))
    target_params = target_override or count_params(ref)
    cfg = Cfg(**common, mode=variant)
    model = build_matched(cfg, target_params).to(device)
    n_params = count_params(model)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(100, max(1, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup)
        * (0.05 + 0.95 * 0.5 * (1 + torch.cos(torch.tensor(3.14159 * min(1.0, s / steps))))))

    t0 = time.time()
    model.train()
    losses = []
    for step in range(steps):
        ids, tgt = make_batch(task, batch, seq, gen, vocab, n_pairs, corpus)
        ids, tgt = ids.to(device), tgt.to(device)
        logits = model(ids)
        lm = F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1), ignore_index=-100)
        if variant == "ark":
            aux, keep, kl = model.aux_loss(ids)
            # The router loss is scaled by the number of layers (sum in model).
            loss = lm + aux_weight * aux
        else:
            loss = lm
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(lm.detach()))
    train_s = time.time() - t0

    # Held-out evaluation.
    model.eval()
    n_eval = 16
    correct = total = 0
    loss_sum = 0.0
    ev_gen = torch.Generator().manual_seed(seed + 9000)
    with torch.no_grad():
        for _ in range(n_eval):
            ids, tgt = make_batch(task, batch, seq, ev_gen, vocab, n_pairs, ev_corpus)
            ids, tgt = ids.to(device), tgt.to(device)
            logits = model(ids)
            mask = tgt != -100
            correct += int((logits.argmax(-1)[mask] == tgt[mask]).sum())
            total += int(mask.sum())
            loss_sum += float(F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1),
                                              ignore_index=-100))
    acc = correct / max(1, total)
    eval_loss = loss_sum / n_eval

    # Determinism: the same held-out batch twice must be bit-identical.
    ids, _ = make_batch(task, 2, seq, torch.Generator().manual_seed(7), vocab, n_pairs, ev_corpus)
    ids = ids.to(device)
    with torch.no_grad():
        det = torch.equal(model(ids), model(ids))

    # f16/bf16 vs f32 logits on the same batch (GPU only: CPU half matmul is
        # slow and emulated).  NaN is a result, not a crash: it is what the
        # naive linear branch does when it overflows in f16.
    f16 = None
    if device == "cuda":
        with torch.no_grad():
            ref_logits = model(ids).float()
            f16 = {}
            for name, cast in (("fp16", model.half), ("bf16", model.bfloat16)):
                cast()
                out = model(ids).float()
                model.float()
                diff = (ref_logits - out).abs()
                f16[name] = {
                    "max_abs_diff": float(diff.nan_to_num(nan=float("inf")).max()),
                    "nan_frac": float(torch.isnan(out).float().mean()),
                    "top1_agree": float((ref_logits.argmax(-1) == out.argmax(-1)).float().mean()),
                    "mean_abs_logit": float(ref_logits.abs().mean()),
                }

    # Single-request prefill latency (batch 1) and RSS.
    lat_ids, _ = make_batch(task, 1, seq, torch.Generator().manual_seed(7), vocab, n_pairs, ev_corpus)
    lat_ids = lat_ids.to(device)
    times = []
    with torch.no_grad():
        for _ in range(3):
            model(lat_ids)
        if device == "cuda":
            torch.cuda.synchronize()
        for _ in range(20):
            t = time.perf_counter()
            model(lat_ids)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000)

    retention = (sum(model.retention_per_layer()) / len(model.blocks)
                 if variant.startswith("ark") else 0.0)
    mem = memory_scalars(cfg, retention if variant.startswith("ark") else 0.0)
    row = {
        "task": task, "variant": variant, "seed": seed,
        "steps": steps, "batch": batch, "seq": seq, "d": d, "layers": layers,
        "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim,
        "target_linear": target_linear, "n_pairs": n_pairs,
        "params": n_params, "target_params": target_params,
        "mlp_hidden": cfg.mlp_hidden, "device": device,
        "final_train_lm": statistics.mean(losses[-50:]),
        "eval_loss": eval_loss, "perplexity": float(torch.exp(torch.tensor(eval_loss))),
        "accuracy": acc, "retention": retention,
        "kv_scalars": mem["kv"], "state_scalars": mem["state"],
        "metadata_scalars": mem["metadata"],
        "total_scalars": mem["kv"] + mem["state"],
        "latency_ms_median": statistics.median(times),
        "train_seconds": train_s,
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "deterministic_eval": bool(det),
        "f16": f16,
    }
    if variant.startswith("ark"):
        row.update(routing_stats(model))
    return row


# ---------------------------------------------------------------------------
# Driver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--one", action="store_true")
    ap.add_argument("--task", default="mqar")
    ap.add_argument("--variant", default="ark")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=16)
    ap.add_argument("--target-linear", type=float, default=0.9)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--aux-weight", type=float, default=1.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--target-params", type=int, default=0,
                    help="match this parameter count instead of the Ark reference's")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    shared = dict(steps=args.steps, batch=args.batch, seq=args.seq, d=args.d,
                  layers=args.layers, heads=args.heads, kv_heads=args.kv_heads,
                  head_dim=args.head_dim, target_linear=args.target_linear,
                  threads=args.threads, n_pairs=args.pairs, device=args.device,
                  lr=args.lr, aux_weight=args.aux_weight,
                  target_override=args.target_params)

    if args.one:
        r = run_one(args.task, args.variant, args.seed, **shared)
        print("RESULT " + json.dumps(r))
        return

    tasks = [t for t in args.tasks.split(",") if t]
    variants = [v for v in args.variants.split(",") if v]
    out_path = os.path.join(HERE, args.out)
    jobs = [(task, variant, seed) for task in tasks for variant in variants
            for seed in range(args.seeds)]
    env = dict(os.environ, TMPDIR=os.environ.get("TMPDIR", "/data/agent-work/tmp"))
    import concurrent.futures as cf
    out = []

    def launch(job):
        task, variant, seed = job
        cmd = [sys.executable, os.path.join(HERE, "run_experiments.py"), "--one",
               "--task", task, "--variant", variant, "--seed", str(seed),
               "--steps", str(args.steps), "--batch", str(args.batch),
               "--seq", str(args.seq), "--d", str(args.d), "--layers", str(args.layers),
               "--heads", str(args.heads), "--kv-heads", str(args.kv_heads),
               "--head-dim", str(args.head_dim),
               "--target-linear", str(args.target_linear),
               "--threads", str(args.threads), "--pairs", str(args.pairs),
               "--lr", str(args.lr), "--aux-weight", str(args.aux_weight),
               "--target-params", str(args.target_params), "--device", args.device]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            return {"task": task, "variant": variant, "seed": seed,
                    "error": (proc.stderr or proc.stdout)[-2000:]}
        return json.loads(line[-1][len("RESULT "):])

    with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for r in ex.map(launch, jobs):
            out.append(r)
            with open(out_path, "w") as f:
                json.dump(out, f, indent=1)
            if "error" in r:
                print(f"FAILED {r['task']} {r['variant']} s={r['seed']}: {r['error'][-300:]}",
                      file=sys.stderr)
            else:
                print(f"{r['task']:8s} {r['variant']:11s} s={r['seed']} acc={r['accuracy']:.3f} "
                      f"ppl={r['perplexity']:.2f} params={r['params']} "
                      f"keep={r['retention']:.2f} lat={r['latency_ms_median']:.2f}ms",
                      flush=True)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
