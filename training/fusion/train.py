"""Train and evaluate one organ-value injector against the prompt baseline.

    python training/fusion/train.py --mode cross --steps 2000

Every mode sees the same episodes and the same LoRA capacity; only the
context pathway changes. Metrics are written as JSON; the adapter state is
saved beside them so an eval run can reload it.
"""
import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, HERE)

import data as D  # noqa: E402
from adapter import FusionAdapter, count_params, trainable_params  # noqa: E402
from loader import load_arm  # noqa: E402

DEFAULT_ARM = "/data/ornith-byte/reason_arm8w2048.pt"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=DEFAULT_ARM)
    ap.add_argument("--mode", default="cross",
                    choices=["prompt", "prompt_copy", "prefix", "gated",
                             "cross", "cross_copy", "film", "steer",
                             "lowrank", "wi_bias", "wi_film", "wi_svmod",
                             "wi_dynlora", "wi_fastw", "wi_fastkv"])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--m", type=int, default=16, help="memory tokens")
    ap.add_argument("--enc-layers", type=int, default=2)
    ap.add_argument("--tasks", default=",".join(D.TRAIN_TASKS))
    ap.add_argument("--eval-tasks", default=",".join(D.TRAIN_TASKS + D.TRANSFER_TASKS))
    ap.add_argument("--eval-split", default="heldout")
    ap.add_argument("--eval-n", type=int, default=64)
    ap.add_argument("--eval-seed", type=int, default=1234,
                    help="fixed eval episode stream: every variant and every "
                         "checkpoint is scored on the same episodes")
    ap.add_argument("--eval-chunk", type=int, default=8,
                    help="rows per eval forward: the shared 8 GB GPU cannot "
                         "hold a full task batch plus activations")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="checkpoint block activations: the GPU is shared and 8 GB")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--init", default="", help="adapter state to load")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--fat", type=int, default=0, help="facts per episode (0=random)")
    ap.add_argument("--hard-values", action="store_true",
                    help="random 5-byte values instead of the compound vocabulary")
    ap.add_argument("--fact-range", default="",
                    help="lo,hi facts for fact_recall (curriculum)")
    ap.add_argument("--curriculum", action="store_true",
                    help="grow the fact range from 1..2 to the --fact-range cap")
    ap.add_argument("--unfreeze", default="none",
                    choices=["none", "last", "emb", "last+emb"],
                    help="also train the last block and/or the byte embedding")
    ap.add_argument("--control", default="none", choices=["none", "shuffle", "drop"],
                    help="eval-only control: shuffle the organ contexts across rows")
    ap.add_argument("--recon-weight", type=float, default=0.0,
                    help="auxiliary payload-reconstruction loss on the memory "
                         "tokens (0 = off; the compression-family objective)")
    ap.add_argument("--cross-rank", type=int, default=0,
                    help="low-rank CrossFusion projections (0 = full width)")
    ap.add_argument("--qk-norm", action="store_true",
                    help="cosine attention inside CrossFusion")
    ap.add_argument("--distill-weight", type=float, default=0.0,
                    help="KL from the prompt form of the same episode into "
                         "the injection path (0 = off)")
    ap.add_argument("--distill-start", type=int, default=0,
                    help="step the distillation term switches on")
    ap.add_argument("--distill-temp", type=float, default=2.0)
    return ap.parse_args()


# ---- batching ---------------------------------------------------------

def _pad(rows, value):
    L = max(len(r) for r in rows)
    out = torch.full((len(rows), L), value, dtype=torch.long)
    for i, r in enumerate(rows):
        out[i, :len(r)] = torch.tensor(r)
    return out


def gen_episodes(rng, tasks, n, fat=0):
    """n rendered (context, question, answer) triples."""
    ctxs, qs, ans = [], [], []
    for _ in range(n):
        task = rng.choice(tasks)
        ctx, q, a = D.gen_episode(rng, task, "train")
        if fat and "facts" in ctx:
            # widen the fact list with distractors: the value is unchanged
            pool = D.NOUNS_TRAIN
            extra = []
            have = {f["key"] for f in ctx["facts"]}
            while len(extra) < fat - len(ctx["facts"]):
                k = D._word(rng, pool)
                if k not in have:
                    extra.append({"key": k, "value": D._value(rng)})
                    have.add(k)
            ctx["facts"] = ctx["facts"] + extra
            rng.shuffle(ctx["facts"])
        ctxs.append(D.render_context(ctx))
        qs.append(q)
        ans.append(a)
    return ctxs, qs, ans


def tensorize(ctxs, qs, ans, mode):
    """Pad one batch of episodes for a given mode (prompt or injected)."""
    if mode == "prompt":
        seq = [D.encode(c + "\nq: " + q + "\na: " + a) + [D.EOT]
               for c, q, a in zip(ctxs, qs, ans)]
        plens = [len(D.encode(c + "\nq: " + q + "\na: ")) for c, q in zip(ctxs, qs)]
    else:
        seq = [D.encode("q: " + q + "\na: " + a) + [D.EOT] for q, a in zip(qs, ans)]
        plens = [len(D.encode("q: " + q + "\na: ")) for q in qs]
    ids = _pad(seq, D.EOT)
    labels = torch.full((len(seq), ids.shape[1] - 1), -100, dtype=torch.long)
    for i, (p, a) in enumerate(zip(plens, ans)):
        alen = len(D.encode(a)) + 1
        labels[i, p - 1:p - 1 + alen] = ids[i, p:p + alen]
    cids = _pad([D.encode(c) for c in ctxs], 0)
    cmask = torch.zeros_like(cids, dtype=torch.bool)
    for i, c in enumerate(ctxs):
        cmask[i, :len(D.encode(c))] = True
    return ids, cids, cmask, labels


def make_batch(rng, tasks, n, mode, fat=0):
    ctxs, qs, ans = gen_episodes(rng, tasks, n, fat)
    return tensorize(ctxs, qs, ans, mode)


# ---- evaluation -------------------------------------------------------

def _free(dev):
    if dev.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def decode_batch(adapter, ids, cids, cmask, max_new=12):
    """Greedy decode for a batch whose decoder prompts share one length."""
    cur = ids
    B = ids.shape[0]
    done = torch.zeros(B, dtype=torch.bool, device=ids.device)
    out = [[] for _ in range(B)]
    for _ in range(max_new):
        logits = adapter(cur, ctx_ids=cids, ctx_mask=cmask)
        nxt = logits[:, -1].argmax(-1)
        for i in range(B):
            if not done[i]:
                b = int(nxt[i])
                if b == D.EOT:
                    done[i] = True
                else:
                    out[i].append(b)
        if done.all():
            break
        cur = torch.cat([cur, torch.where(
            done[:, None], torch.full_like(nxt[:, None], D.EOT), nxt[:, None])], 1)
    return [bytes(o).decode("latin-1") for o in out]


def eval_rng(seed, task, split):
    """A per-(seed, task, split) generator for the eval episodes.

    Using the training rng made every eval a fresh draw, so two runs of the
    same arm differed by several points of EM and a paired comparison was
    not paired.  crc32 is used instead of hash() because hash() of a str is
    salted per process.
    """
    import zlib
    return random.Random((int(seed) * 1000003
                          + zlib.crc32(("%s/%s" % (task, split)).encode()))
                         & 0xFFFFFFFF)


def evaluate_fast(adapter, a, rng):
    """Held-out exact match and answer CE per task, batched greedy decode."""
    adapter.eval()
    dev = adapter.base.emb.weight.device
    # The training rng is stateful and interleaved with optimizer steps, so
    # comparing two variants on it compares two different eval sets. eval_rng
    # derives a fixed per-(seed, task, split) stream instead: same variant or
    # not, every call sees the same episodes.
    res = {}
    for task in a.eval_tasks.split(","):
        rng = eval_rng(a.eval_seed, task, a.eval_split)
        rows = []
        for _ in range(a.eval_n):
            ctx, q, ans = D.gen_episode(rng, task, a.eval_split)
            if a.fat and "facts" in ctx:
                pool = D.NOUNS_HELD
                extra, have = [], {f["key"] for f in ctx["facts"]}
                while len(extra) < a.fat - len(ctx["facts"]):
                    k = D._word(rng, pool)
                    if k not in have:
                        extra.append({"key": k, "value": D._value(rng)})
                        have.add(k)
                ctx["facts"] = ctx["facts"] + extra
                rng.shuffle(ctx["facts"])
            rows.append([q, ans, D.render_context(ctx)])
        if a.control == "drop":
            # the payload carries no answer at all: any EM above chance is a
            # prior or a leak, not memory.
            for r in rows:
                r[2] = "facts: z=z"
        if a.control == "shuffle":
            # swap each row's organ context for another row's: both the
            # memory input and the prompt get the wrong payload, so a
            # variant that ignores its context scores the same.
            cs = [r[2] for r in rows]
            rng.shuffle(cs)
            for r, c in zip(rows, cs):
                r[2] = c
        for r in rows:
            r.insert(0, (D.encode(r[2] + "\nq: " + r[0] + "\na: ")
                         if a.mode == "prompt" else
                         D.encode("q: " + r[0] + "\na: ")))
        groups = {}
        for r in rows:
            groups.setdefault(len(r[0]), []).append(r)
        preds_all = []
        for L, g in groups.items():
            for lo in range(0, len(g), a.eval_chunk):
                sub = g[lo:lo + a.eval_chunk]
                ids = torch.tensor([x[0] for x in sub], dtype=torch.long,
                                   device=dev)
                cids = _pad([D.encode(x[3]) for x in sub], 0).to(dev)
                cmask = torch.zeros_like(cids, dtype=torch.bool)
                for i, x in enumerate(sub):
                    cmask[i, :len(D.encode(x[3]))] = True
                if a.mode == "prompt":
                    cids = None
                preds = decode_batch(adapter, ids, cids, cmask)
                preds_all += list(zip([x[2] for x in sub], preds))
                del ids, cids, cmask, preds
                _free(dev)
        em = sum(p == t for t, p in preds_all) / max(len(preds_all), 1)
        ce_sum, tok_hit, tok_n, first_hit, first_n = 0.0, 0, 0, 0, 0
        for lo in range(0, len(rows), a.eval_chunk):
            sub = rows[lo:lo + a.eval_chunk]
            seqs, labs = [], []
            for pre, q, gold, c in sub:
                seqs.append(pre + D.encode(gold) + [D.EOT])
                labs.append([-100] * (len(pre) - 1) + D.encode(gold) + [D.EOT])
            ids = _pad(seqs, D.EOT).to(dev)
            labels = _pad(labs, -100).to(dev)
            cids = _pad([D.encode(r[3]) for r in sub], 0).to(dev)
            cmask = torch.zeros_like(cids, dtype=torch.bool)
            for i, r in enumerate(sub):
                cmask[i, :len(D.encode(r[3]))] = True
            if a.mode == "prompt":
                cids = None
            logits = adapter(ids, ctx_ids=cids, ctx_mask=cmask)
            flat = logits[:, :-1].reshape(-1, 260)
            tgt = labels.reshape(-1)
            keep = tgt != -100
            ce_sum += float(F.cross_entropy(flat, tgt, ignore_index=-100,
                                           reduction="sum"))
            tok_hit += int((flat[keep].argmax(-1) == tgt[keep]).sum())
            tok_n += int(keep.sum())
            # the first answer byte is the binding decision: the rest of the
            # value can still be copied once the key has been matched.
            for i in range(len(sub)):
                k = (labels[i] != -100).nonzero()
                if len(k):
                    j = int(k[0])
                    first_hit += int(flat[i * labels.shape[1] + j].argmax()
                                     == labels[i, j])
                    first_n += 1
            del ids, labels, cids, cmask, logits, flat, tgt, keep
            _free(dev)
        ce = ce_sum / max(tok_n, 1)
        tok = tok_hit / max(tok_n, 1)
        first = first_hit / max(first_n, 1)
        res[task] = {"em": round(em, 4), "ce": round(ce, 4),
                     "tok": round(tok, 4), "first": round(first, 4),
                     "n": len(preds_all), "examples": preds_all[:4]}
    adapter.train()
    return res




def main():
    a = parse()
    D.HARD_VALUES = bool(a.hard_values)
    if a.fact_range:
        lo, hi = (int(v) for v in a.fact_range.split(","))
        D.FACT_RANGE = (lo, hi)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    base, _ = load_arm(a.arm)
    dev = torch.device(a.device)
    base = base.to(dev)
    if a.grad_ckpt:
        base.grad_ckpt = True
    for p in base.parameters():
        p.requires_grad_(False)
    if "last" in a.unfreeze:
        for p in base.blocks[-1].parameters():
            p.requires_grad_(True)
    if "emb" in a.unfreeze:
        base.emb.weight.requires_grad_(True)
    adapter = FusionAdapter(base, mode=a.mode, m=a.m, enc_layers=a.enc_layers,
                            lora_r=a.lora_r, recon_weight=a.recon_weight,
                            cross_rank=a.cross_rank, qk_norm=a.qk_norm,
                            distill_weight=a.distill_weight,
                            distill_start=a.distill_start,
                            distill_temp=a.distill_temp).to(dev)
    if a.init:
        adapter.load_state_dict(torch.load(a.init, map_location=dev), strict=False)
    params = trainable_params(adapter)
    n_params = count_params(adapter)
    print("mode %s trainable %d" % (a.mode, n_params), flush=True)
    out = a.out or os.path.join("/data/agent-work/tmp", "fusion_%s.json" % a.mode)
    metrics = {"mode": a.mode, "params": n_params, "curve": []}
    tasks = a.tasks.split(",")
    t0 = time.time()
    if not a.eval_only:
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        cap = D.FACT_RANGE[1] if D.FACT_RANGE else 6
        for step in range(1, a.steps + 1):
            if a.curriculum:
                # Easy episodes first: one or two facts, then widen to the
                # cap. The value vocabulary and the question shapes do not
                # change, only the number of distractors.
                hi = min(cap, 2 + int((cap - 2) * step / max(1, a.steps)))
                D.FACT_RANGE = (1, max(1, hi))
            ids, cids, cmask, labels = make_batch(rng, tasks, a.batch, a.mode, a.fat)
            ids, cids, cmask, labels = (ids.to(dev), cids.to(dev), cmask.to(dev),
                                       labels.to(dev))
            logits = adapter(ids, ctx_ids=cids if a.mode != "prompt" else None,
                             ctx_mask=cmask)
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, 260),
                                  labels.reshape(-1), ignore_index=-100)
            if adapter.aux_loss is not None and a.recon_weight:
                loss = loss + a.recon_weight * adapter.aux_loss
            if (a.distill_weight and a.mode != "prompt"
                    and step >= a.distill_start):
                with torch.no_grad():
                    tlog = adapter.teacher_logits(ids, cids, cmask)
                kl = F.kl_div(
                    torch.log_softmax(logits[:, :-1] / a.distill_temp, -1),
                    torch.softmax(tlog[:, :-1] / a.distill_temp, -1),
                    reduction="none").sum(-1)
                keep = labels != -100
                loss = loss + a.distill_weight * (
                    kl[keep].mean() * a.distill_temp * a.distill_temp)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step % 50 == 0:
                print(step, "loss %.4f" % loss.item(),
                      "aux %.4f" % float(adapter.aux_loss)
                      if adapter.aux_loss is not None else "",
                      "%.0fs" % (time.time() - t0), flush=True)
            if step % a.eval_every == 0:
                ev = evaluate_fast(adapter, a, rng)
                metrics["curve"].append({"step": step, "loss": loss.item(), **ev})
                print(step, json.dumps(ev), flush=True)
        torch.save(adapter.state_dict(), out.replace(".json", ".pt"))
    ev = evaluate_fast(adapter, a, rng)
    metrics["final"] = ev
    metrics["seconds"] = round(time.time() - t0, 1)
    with open(out, "w") as fh:
        json.dump(metrics, fh, indent=1)
    print("RESULT", json.dumps(ev), flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
