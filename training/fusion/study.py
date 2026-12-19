"""Matched-budget comparison of context-injection architectures.

Every variant sees the same episodes, the same optimizer budget and the same
frozen base arm; only the pathway from organ bytes into the decoder changes:

    prompt      the organ payload as ordinary text in the sequence
    prefix      m continuous memory tokens prepended as embeddings
    film        per-layer feature-wise scale/shift from the pooled memory
    steer       per-layer residual steering vector from the pooled memory
    lowrank     per-layer memory-generated low-rank delta on out / mlp.w2
    cross_copy  CrossFusion on the last blocks plus a pointer copy head

The runner records task EM/CE, parameter budget, step time, decode latency,
RSS, memory-representation collapse and the serving-safety probes (determinism,
batch isolation, memory sensitivity, context-shuffle/drop controls, base
weights unchanged).

    python training/fusion/study.py --variant film --steps 1200
"""
import argparse
import copy
import json
import os
import random
import resource
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, HERE)

import data as D  # noqa: E402
import train as T  # noqa: E402
from adapter import FusionAdapter, count_params, trainable_params  # noqa: E402
from loader import load_arm  # noqa: E402

DEFAULT_ARM = "/data/ornith-byte/reason_arm8w2048.pt"

#: The five families, each configured to a comparable trainable budget.
#: cross_copy is the existing harness: CrossFusion is 4*d*d per layer, so it
#: runs on the last two blocks to stay in the same range as the others.
VARIANTS = {
    "prompt": dict(mode="prompt", m=16, enc_layers=2, lora_r=4),
    # parameter-budget-matched prompt control: the prompt path needs no
    # encoder, so at the same LoRA rank it carries a tenth of the parameters
    # of a memory arm. r=32 puts it in the same 0.5M band as the injectors.
    "prompt_big": dict(mode="prompt", m=16, enc_layers=2, lora_r=32),
    "prefix": dict(mode="prefix", m=16, enc_layers=2, lora_r=4),
    "film": dict(mode="film", m=16, enc_layers=2, lora_r=4),
    "steer": dict(mode="steer", m=16, enc_layers=2, lora_r=4),
    "lowrank": dict(mode="lowrank", m=16, enc_layers=2, lora_r=4,
                    delta_rank=8, delta_targets=("out", "w2")),
    "cross_copy": dict(mode="cross_copy", m=16, enc_layers=2, lora_r=4,
                       cross_layers=[6, 7]),
    # the weight-space family: the context writes the model's own weights or
    # biases for one request instead of adding activations
    "wi_bias": dict(mode="wi_bias", m=16, enc_layers=2, lora_r=4,
                    wi_rank=4, wi_gen_rank=8),
    "wi_film": dict(mode="wi_film", m=16, enc_layers=2, lora_r=4,
                    wi_rank=4, wi_gen_rank=8),
    "wi_svmod": dict(mode="wi_svmod", m=16, enc_layers=2, lora_r=4,
                     wi_rank=4, wi_gen_rank=8),
    "wi_dynlora": dict(mode="wi_dynlora", m=16, enc_layers=2, lora_r=4,
                       wi_rank=4, wi_gen_rank=8,
                       wi_targets=("out", "w2")),
    "wi_fastw": dict(mode="wi_fastw", m=16, enc_layers=2, lora_r=4,
                     wi_rank=4, wi_gen_rank=8),
    # diagnostic, not a candidate: the shipped CrossFusion has BOTH the gate
    # and the output projection zero-initialised, so neither can move. This
    # arm opens the gate by hand to separate "init is dead" from "mechanism
    # cannot learn".
    "cross_warm": dict(mode="cross_copy", m=16, enc_layers=2, lora_r=4,
                       cross_layers=[6, 7], warm_gate=0.1),
    # The three literature-backed repairs, one per diagnosed failure:
    # compression loss in the 16-token summary, binding capacity of the
    # memory, and injection depth.
    #
    # prefix_recon: the summary is trained to reconstruct the payload it
    # compressed (Gist 2304.08467, AutoCompressor 2305.14788, ICAE
    # 2307.06945), so the bottleneck is asked to keep the bytes the task
    # needs instead of whatever the task loss happened to surface.
    "prefix_recon": dict(mode="prefix", m=16, enc_layers=2, lora_r=4,
                         recon_weight=1.0),
    # wi_fastkv: associative key/value memory written with the delta rule
    # (2102.11174, 2406.06484) instead of pooling the context into 16 vectors.
    "wi_fastkv": dict(mode="wi_fastkv", m=16, enc_layers=2, lora_r=4,
                      wi_rank=16, wi_targets=("qkv", "out", "w1", "w2")),
    # cross_deep_qk: per-block cross-attention at the same parameter budget
    # (rank 32 over 8 blocks instead of full width over 2), cosine scores
    # (2010.04245) and a gate warm start (Flamingo 2204.14198).
    "cross_deep_qk": dict(mode="cross_copy", m=16, enc_layers=2, lora_r=4,
                          cross_layers=None, cross_rank=32, qk_norm=True,
                          warm_gate=0.1),
    # cross_deep_qk distilled from the prompt form of the same episode: the
    # teacher is the current default (context as bytes), the student is the
    # injection path, and the KL is on answer positions only. Starts after
    # the student has a working decoder, so the teacher shapes a live
    # distribution instead of a uniform one.
    "cross_distill": dict(mode="cross_copy", m=16, enc_layers=2, lora_r=4,
                          cross_layers=None, cross_rank=32, qk_norm=True,
                          warm_gate=0.1, distill_weight=0.5,
                          distill_start=300, distill_temp=2.0),
}

TRAIN_TASKS = ("fact_recall", "structured", "span", "mqar", "command_value",
               "copy")
EVAL_TASKS = ("fact_recall", "structured", "span", "mqar", "command_value",
              "copy", "multihop", "update")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=DEFAULT_ARM)
    ap.add_argument("--variant", default="film", choices=sorted(VARIANTS))
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tasks", default=",".join(TRAIN_TASKS))
    ap.add_argument("--eval-tasks", default=",".join(EVAL_TASKS))
    ap.add_argument("--eval-split", default="heldout")
    ap.add_argument("--eval-n", type=int, default=16)
    ap.add_argument("--eval-seed", type=int, default=1234,
                    help="fixed eval episode stream shared by every variant")
    ap.add_argument("--eval-chunk", type=int, default=8,
                    help="rows per eval forward (shared 8 GB GPU)")
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--curriculum", action="store_true")
    ap.add_argument("--fact-range", default="1,4")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--diag-every", type=int, default=100)
    return ap.parse_args()


# ---- diagnostics ------------------------------------------------------

def _mem_stats(mem):
    """Collapse of the memory representation: pairwise cosine and rank."""
    if mem is None or mem.ndim != 3 or mem.shape[0] < 2:
        return {}
    flat = mem.detach().reshape(mem.shape[0], -1).float()
    flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-6)
    cos = flat @ flat.T
    off = cos[~torch.eye(len(cos), dtype=torch.bool, device=cos.device)]
    sv = torch.linalg.svdvals(mem.detach().reshape(-1, mem.shape[-1]).float())
    p = sv ** 2
    p = p / p.sum().clamp_min(1e-12)
    eff_rank = float(torch.exp(-(p * (p + 1e-12).log()).sum()))
    return {"pair_cos": round(float(off.mean()), 4),
            "mem_std": round(float(mem.detach().std()), 4),
            "eff_rank": round(eff_rank, 2)}


def _gate_stats(adapter):
    out = {}
    with torch.no_grad():
        if getattr(adapter, "film", None) is not None:
            out["film_gate"] = [round(float(torch.tanh(g)), 4)
                                for g in adapter.film.gate]
        if getattr(adapter, "steer", None) is not None:
            out["steer_gate"] = [round(float(torch.tanh(g)), 4)
                                 for g in adapter.steer.gate]
        if getattr(adapter, "deltas", None):
            out["delta_scale"] = round(
                float(adapter.deltas[0].scale.weight.norm()), 4)
        if adapter.cross:
            out["cross_gate"] = [round(float(torch.tanh(c.gate).mean()), 4)
                                 for c in adapter.cross]
        if adapter.copy is not None:
            out["copy_gate"] = round(float(torch.tanh(adapter.copy.gate)), 4)
        if getattr(adapter, "winject", None) is not None:
            w = adapter.winject
            out["wi_scale"] = round(float(w.scale), 4)
            if w.gen is not None:
                out["wi_gate"] = {n: round(float(g), 4)
                                  for n, g in w.gen.gates.items()}
            out["wi_delta_norm"] = {
                n: round(float(_wi_delta(lin).norm()), 5)
                for n, lin in w.lins.items()}
    return out


def _wi_delta(lin):
    """The weight-space delta currently written into one wrapped linear."""
    with torch.no_grad():
        if lin.kind == "bias" and lin.b is not None:
            return lin.b[0]
        if lin.kind == "film" and lin.g is not None:
            return lin.g[0]
        if lin.kind == "svmod" and lin.s is not None:
            return (lin.V * lin.s[0]) @ lin.U.T
        if lin.kind == "dynlora" and lin.A is not None:
            return lin.B[0] @ lin.A[0]
        if lin.kind == "fastw" and lin.Wf is not None:
            return lin.Wf[0]
        if lin.kind == "fastkv" and lin.Wf is not None:
            return lin.Wf[0]
        return torch.zeros(1)


def _grad_groups(adapter):
    groups = {"lora": [], "encoder": [], "injector": [], "wi_gen": []}
    for name, p in adapter.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        if name.startswith("winject.gen"):
            groups["wi_gen"].append(p)
        elif "lora" in name or name.endswith(".A") or name.endswith(".B"):
            groups["lora"].append(p)
        elif name.startswith("enc."):
            groups["encoder"].append(p)
        else:
            groups["injector"].append(p)
    return {k: round(float(torch.sqrt(sum((p.grad ** 2).sum()
                                         for p in v))), 6)
            for k, v in groups.items() if v}


# ---- safety probes ----------------------------------------------------

@torch.no_grad()
def safety_probes(adapter, a, rng):
    """Serving invariants for a per-session context pathway."""
    dev = next(adapter.parameters()).device
    ids, cids, cmask, _ = T.make_batch(rng, ["fact_recall"], 4, a.mode)
    ids, cids, cmask = ids.to(dev), cids.to(dev), cmask.to(dev)
    kw = {} if a.mode == "prompt" else {"ctx_ids": cids, "ctx_mask": cmask}
    # clone: the arm reuses internal buffers across calls, so a later forward
    # can overwrite an earlier logits tensor in place and make two different
    # calls compare equal (the probe read exactly 0.0 for cross variants that
    # the shuffle control proves are context-sensitive).
    l1 = adapter(ids, **kw).clone()
    l2 = adapter(ids, **kw).clone()
    out = {"determinism_maxdiff": float((l1 - l2).abs().max())}
    # batch isolation: row 0 alone must equal row 0 inside the batch
    kw1 = {} if a.mode == "prompt" else {
        "ctx_ids": cids[:1], "ctx_mask": cmask[:1]}
    lA = adapter(ids[:1], **kw1).clone()
    out["batch_isolation_maxdiff"] = float((lA[0] - l1[0]).abs().max())
    if a.mode == "prompt":
        out["memory_sensitivity_maxdiff"] = None  # context is in ids
        out["memory_sensitivity_argmax"] = None
    else:
        perm = torch.randperm(cids.shape[0])
        lp = adapter(ids, ctx_ids=cids[perm], ctx_mask=cmask[perm]).clone()
        out["memory_sensitivity_maxdiff"] = float((lp - l1).abs().max())
        out["memory_sensitivity_argmax"] = float(
            (lp[:, -1].argmax(-1) != l1[:, -1].argmax(-1)).float().mean())
    return out


def _state_fingerprint(model):
    """(parameter object, value) pairs: wrapping must not change the base."""
    return [(p, p.detach().cpu().clone()) for p in model.parameters()]


def _state_diff(before):
    changed = [i for i, (p, v) in enumerate(before)
               if not torch.equal(v, p.detach().cpu())]
    return {"n_changed": len(changed), "changed_idx": changed[:8],
            "n_params": len(before)}


# ---- main -------------------------------------------------------------

def main():
    a = parse()
    cfg = dict(VARIANTS[a.variant])
    warm_gate = cfg.pop("warm_gate", 0.0)
    a.mode = cfg["mode"]
    a.fat = 0
    a.control = "none"
    if a.fact_range:
        lo, hi = (int(v) for v in a.fact_range.split(","))
        D.FACT_RANGE = (lo, hi)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    base, _ = load_arm(a.arm)
    dev = torch.device(a.device)
    base = base.to(dev)
    base_snapshot = _state_fingerprint(base)
    base.grad_ckpt = bool(a.grad_ckpt)
    for p in base.parameters():
        p.requires_grad_(False)
    adapter = FusionAdapter(base, **cfg).to(dev)
    if warm_gate:
        with torch.no_grad():
            for c in adapter.cross:
                c.gate.fill_(warm_gate)
            if adapter.copy is not None:
                adapter.copy.gate.fill_(warm_gate)
    params = trainable_params(adapter)
    n_params = count_params(adapter)
    out = a.out or os.path.join("/data/agent-work/tmp",
                               "inject_%s.json" % a.variant)
    metrics = {"variant": a.variant, "config": cfg, "params": n_params,
               "steps": a.steps, "batch": a.batch, "lr": a.lr,
               "tasks": a.tasks, "curve": [], "diag": []}
    print("variant %s mode %s trainable %d" % (a.variant, cfg["mode"], n_params),
          flush=True)
    tasks = a.tasks.split(",")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    t0 = time.time()
    cap = D.FACT_RANGE[1]
    for step in range(1, a.steps + 1):
        adapter.set_warm(step)
        if a.curriculum:
            hi = min(cap, 2 + int((cap - 2) * step / max(1, a.steps)))
            D.FACT_RANGE = (1, max(1, hi))
        ids, cids, cmask, labels = T.make_batch(rng, tasks, a.batch, a.mode)
        ids, cids, cmask, labels = (ids.to(dev), cids.to(dev), cmask.to(dev),
                                   labels.to(dev))
        logits = adapter(ids, ctx_ids=cids if a.mode != "prompt" else None,
                         ctx_mask=cmask)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, 260),
                              labels.reshape(-1), ignore_index=-100)
        recon_w = float(cfg.get("recon_weight", 0.0) or 0.0)
        if adapter.aux_loss is not None and recon_w:
            loss = loss + recon_w * adapter.aux_loss
        distill_w = float(cfg.get("distill_weight", 0.0) or 0.0)
        if (distill_w and a.mode != "prompt"
                and step >= int(cfg.get("distill_start", 0) or 0)):
            # The prompt path is the teacher: same arm, same LoRA capacity,
            # context as bytes instead of through the memory pathway. KL on
            # the answer positions transfers what the prompt form already
            # does well into the student without ever running the teacher at
            # serving time.
            with torch.no_grad():
                tlog = adapter.teacher_logits(ids, cids, cmask)
            temp = float(cfg.get("distill_temp", 2.0) or 2.0)
            kl = F.kl_div(
                torch.log_softmax(logits[:, :-1] / temp, -1),
                torch.softmax(tlog[:, :-1] / temp, -1),
                reduction="none").sum(-1)
            keep = labels != -100
            loss = loss + distill_w * (kl[keep].mean() * temp * temp)
        opt.zero_grad()
        loss.backward()
        grads = _grad_groups(adapter) if step % a.diag_every == 0 else {}
        if not torch.isfinite(loss):
            metrics.setdefault("nonfinite", []).append(step)
            opt.zero_grad()
            continue
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        metrics.setdefault("grad_norm", []).append(
            [step, round(float(gn), 4)]) if step % a.diag_every == 0 else None
        opt.step()
        if step % 50 == 0:
            print(step, "loss %.4f" % loss.item(),
                  "%.0fs" % (time.time() - t0), flush=True)
        if step % a.diag_every == 0:
            row = {"step": step, "loss": round(loss.item(), 4),
                   "aux": (round(float(adapter.aux_loss), 4)
                           if adapter.aux_loss is not None else None),
                   "mem": _mem_stats(adapter.mem), "gates": _gate_stats(adapter),
                   "grad": grads}
            metrics["diag"].append(row)
        if step % a.eval_every == 0:
            ev = T.evaluate_fast(adapter, a, rng)
            metrics["curve"].append({"step": step, "loss": loss.item(), **ev})
            print(step, json.dumps(ev), flush=True)
    train_seconds = round(time.time() - t0, 1)
    ev = T.evaluate_fast(adapter, a, rng)
    metrics["final"] = ev
    metrics["seconds"] = train_seconds
    metrics["sec_per_step"] = round(train_seconds / max(a.steps, 1), 4)
    metrics["peak_rss_mb"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    if torch.cuda.is_available():
        metrics["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)

    # decode latency: prompt prefill + 8 greedy bytes, batch 1 and 4
    adapter.eval()
    lat = {}
    for bs in (1, 4):
        ids, cids, cmask, _ = T.make_batch(rng, ["fact_recall"], bs, a.mode)
        ids, cids, cmask = ids.to(dev), cids.to(dev), cmask.to(dev)
        if a.mode == "prompt":
            cids = cmask = None
        torch.cuda.synchronize() if dev.type == "cuda" else None
        t1 = time.time()
        T.decode_batch(adapter, ids, cids, cmask, max_new=8)
        torch.cuda.synchronize() if dev.type == "cuda" else None
        lat["batch%d_ms_per_token" % bs] = round(
            (time.time() - t1) * 1000 / 8, 3)
    metrics["latency"] = lat

    # controls: the same eval with the payload shuffled or dropped. A variant
    # that scores the same is reading a prior or its own training values, not
    # the session's context.
    for control in ("shuffle", "drop"):
        a.control = control
        metrics["control_" + control] = T.evaluate_fast(adapter, a, rng)
    a.control = "none"

    metrics["safety"] = safety_probes(adapter, a, rng)
    metrics["base_weights"] = _state_diff(base_snapshot)
    # Keep the adapter itself: a number in a table is not a candidate, and an
    # LME or serving check needs the weights, not the summary.
    torch.save(adapter.state_dict(), out.replace(".json", ".pt"))
    with open(out, "w") as fh:
        json.dump(metrics, fh, indent=1)
    print("RESULT", json.dumps({"variant": a.variant, "params": n_params,
                                "final": {k: v["em"] for k, v in ev.items()},
                                "sec_per_step": metrics["sec_per_step"],
                                "latency": lat,
                                "safety": metrics["safety"],
                                "base_n_changed":
                                    metrics["base_weights"]["n_changed"]}),
          flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
