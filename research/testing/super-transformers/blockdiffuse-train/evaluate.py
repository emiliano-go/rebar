"""Evaluate a trained BlockDiffuse checkpoint against the shipped arm.

    TMPDIR=/data/agent-work/tmp .venv/bin/python evaluate.py \
        --ckpt /data/agent-work/tmp/blockdiffuse-train/run_step400.pt \
        --sections ar tf refine grammar speed

Heldout text is /data/ornith-byte/corpus/val.bin (never trained on).  AR is
the same arm running its native next-byte objective; the diffusion side reads
each target at its own predicting row (prefix-1+j) with that target's input
slot masked, so a prediction cannot see its own answer.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import common as C

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CONT = 16          # continuation bytes per heldout window
NWIN = 4


def probs_at(logits, prefix, block):
    """(block, vocab) for the rows that predict each block target."""
    return logits[0, prefix - 1:prefix - 1 + block]


def ce_acc(logits_row, target):
    lp = F.log_softmax(logits_row.float(), dim=-1)
    return float(-lp[target]), int(logits_row.argmax()) == int(target)


# --------------------------------------------------------------------- AR ---
def ar_quality(model, data, prefix, cont, rng, n=NWIN):
    """Teacher-forced CE/acc and free-running greedy acc, native next-byte.

    Uses the shipped incremental decode path (SlowStepper), which is the AR
    baseline a block schedule has to beat, and scores the same positions the
    block scheme scores: after the first continuation byte is given, the next
    cont-1 bytes.
    """
    from kvcache import SlowStepper
    out = {"tf": [], "greedy": []}
    for _ in range(n):
        w = C.sample_windows(data, 1, prefix, cont, rng)
        ids = w[0]
        prompt = ids[:prefix]
        ces, accs = [], []
        s = SlowStepper(model)
        s.chunk(prompt[:-1][None, :])
        prev = prompt[-1].reshape(1, 1)
        for i in range(cont):
            lg = s.byte(prev)[0, 0]
            ce, hit = ce_acc(lg, int(ids[prefix + i]))
            ces.append(ce)
            accs.append(hit)
            prev = ids[prefix + i].reshape(1, 1)
        out["tf"].append({"ce": float(np.mean(ces)),
                          "acc": float(np.mean(accs))})
        s = SlowStepper(model)
        s.chunk(prompt[:-1][None, :])
        ces, accs = [], []
        b = prompt[-1].reshape(1, 1)
        for i in range(cont):
            lg = s.byte(b)[0, 0]
            pred = int(lg.argmax())
            ce, hit = ce_acc(lg, int(ids[prefix + i]))
            ces.append(ce)
            accs.append(hit)
            b = torch.tensor([[pred]])
        out["greedy"].append({"ce": float(np.mean(ces)),
                              "acc": float(np.mean(accs))})
    return {k: {m: float(np.mean([r[m] for r in v])) for m in ("ce", "acc")}
            for k, v in out.items()}


# ---------------------------------------------------------------- diffusion --
def block_pass(model, prefix_bytes, block_slots, committed, grammar=None,
               true_prefix_grammar=None):
    """One bidirectional pass.

    block_slots: list of length B, the current byte for each target slot
    (ignored when committed[j] is False, where MASK is fed).
    Returns (logits (B,V), probs (B,V), allowed sets or None).
    """
    ids = torch.tensor([list(prefix_bytes) + [
        int(block_slots[j]) if committed[j] else C.MASK_ID
        for j in range(len(block_slots))]], dtype=torch.long)
    logits = C.forward(model, ids, bidi=True)
    rows = probs_at(logits, len(prefix_bytes), len(block_slots))
    probs = F.softmax(rows.float(), dim=-1)
    sets = None
    if grammar is not None:
        sets = []
        g = copy.copy(grammar)
        g.state = set(grammar.state)
        for j in range(len(block_slots)):
            allowed, _term = g.allowed()
            sets.append(allowed)
            b = int(block_slots[j]) if committed[j] else int(probs[j].argmax())
            if not g.step(b):
                for _ in range(j + 1, len(block_slots)):
                    sets.append(set())
                break
    return rows, probs, sets


def refine_block(model, prefix_bytes, B, R, grammar=None, per_pass=None,
                 init_id=0, truth=None):
    """Commit B bytes by masked refinement; returns per-byte records."""
    committed = [False] * B
    values = [init_id] * B
    commit_pass = [-1] * B
    logits_at_commit = [None] * B
    probs_at_commit = [None] * B
    inversions = 0
    pass_acc_all = {}
    passes = 0
    per_pass = per_pass or max(1, -(-B // R))
    while passes < R and not all(committed):
        rows, probs, sets = block_pass(model, prefix_bytes, values, committed,
                                       grammar=grammar)
        passes += 1
        if truth is not None:
            pass_acc_all.setdefault(passes, []).extend(
                int(probs[j].argmax()) == truth[j]
                for j in range(B) if not committed[j])
        cand = torch.full((B,), -1.0)
        pick = probs.argmax(-1)
        for j in range(B):
            if committed[j]:
                continue
            if sets is not None:
                allowed = sets[j]
                if not allowed:
                    continue
                a = torch.tensor(sorted(allowed), dtype=torch.long)
                cand[j] = probs[j, a].max()
                pick[j] = a[probs[j, a].argmax()]
            else:
                cand[j] = probs[j].max()
        n = min(per_pass, int((~torch.tensor(committed)).sum()))
        order = cand.argsort(descending=True)[:n]
        for j in order.tolist():
            if cand[j] < 0:
                continue
            values[j] = int(pick[j])
            committed[j] = True
            commit_pass[j] = passes - 1
            logits_at_commit[j] = rows[j].clone()
            probs_at_commit[j] = probs[j].clone()
    if not all(committed):
        rows, probs, sets = block_pass(model, prefix_bytes, values, committed,
                                       grammar=grammar)
        for j in range(B):
            if not committed[j]:
                if sets is not None and sets[j]:
                    a = torch.tensor(sorted(sets[j]), dtype=torch.long)
                    values[j] = int(a[probs[j, a].argmax()])
                else:
                    values[j] = int(probs[j].argmax())
                committed[j] = True
                commit_pass[j] = passes
                logits_at_commit[j] = rows[j].clone()
                probs_at_commit[j] = probs[j].clone()
    # circularity: the target slot was MASK at every prediction, so no commit
    # could read its own answer.  What can still happen is out-of-order
    # commitment, counted here as the fraction of inverted pairs.
    pairs = [(i, j) for i in range(B) for j in range(i + 1, B)]
    inversions = sum(1 for i, j in pairs if commit_pass[i] > commit_pass[j])
    inv_frac = inversions / max(1, len(pairs))
    # diagnostic only: re-predict every target with every slot visible (the
    # circular condition the untrained prototype actually committed under)
    rows_c, _, _ = block_pass(model, prefix_bytes, values, [True] * B)
    self_agree = [int(rows_c[j].argmax()) == values[j] for j in range(B)]
    return {"values": values, "commit_pass": commit_pass,
            "logits": logits_at_commit, "target_masked": B,
            "order_inv_frac": inv_frac,
            "self_agree_frac": float(np.mean(self_agree)),
            "pass_acc_all": pass_acc_all, "passes": passes}


def refine_quality(model, data, prefix, B, R, rng, n=NWIN, grammar=None):
    """Free-running blocks over heldout windows, true prefix for block 0."""
    accs, ces, passes, per_pass_acc = [], [], [], {}
    inv, self_agree = [], []
    pass_acc_all = {}
    for _ in range(n):
        w = C.sample_windows(data, 1, prefix, 2 * B, rng)[0]
        context = w[:prefix].tolist()
        for b0 in range(0, 2 * B, B):
            truth = w[prefix + b0:prefix + b0 + B].tolist()
            res = refine_block(model, context, B, R, grammar=grammar,
                               truth=truth)
            for j, v in enumerate(res["values"]):
                accs.append(int(v == truth[j]))
                cp = res["commit_pass"][j]
                per_pass_acc.setdefault(cp, []).append(int(v == truth[j]))
                lg = res["logits"][j]
                if lg is not None:
                    ces.append(ce_acc(lg, truth[j])[0])
            passes.append(res["passes"])
            inv.append(res["order_inv_frac"])
            self_agree.append(res["self_agree_frac"])
            for k, v in res["pass_acc_all"].items():
                pass_acc_all.setdefault(k, []).extend(v)
            context = context + res["values"]
    return {"acc": float(np.mean(accs)), "ce": float(np.mean(ces)),
            "passes_mean": float(np.mean(passes)),
            "target_masked": True,
            "order_inv_frac": float(np.mean(inv)),
            "self_agree_frac": float(np.mean(self_agree)),
            "acc_by_pass": {str(k): float(np.mean(v))
                            for k, v in sorted(per_pass_acc.items())},
            "pass_acc_all": {str(k): float(np.mean(v))
                             for k, v in sorted(pass_acc_all.items())},
            "n": len(accs)}


def teacher_forced(model, data, prefix, B, rng, n=2):
    """Exact leave-one-out: mask only the scored slot, every other true."""
    ces, accs = [], []
    for _ in range(n):
        w = C.sample_windows(data, 1, prefix, B, rng)[0]
        for j in range(B):
            slots = w[prefix:prefix + B].tolist()
            committed = [True] * B
            committed[j] = False
            rows, probs, _ = block_pass(model, w[:prefix].tolist(), slots,
                                        committed)
            ce, hit = ce_acc(rows[j], int(w[prefix + j]))
            ces.append(ce)
            accs.append(hit)
    return {"acc": float(np.mean(accs)), "ce": float(np.mean(ces)),
            "n": len(accs)}


# ----------------------------------------------------------------- grammar ---
def grammar_block(model, prompt, B, R, repair=False, frontier=False):
    from organ.grammar import Grammar, battery_templates
    templates = battery_templates()
    g = Grammar(templates)
    for b in prompt:
        if not g.step(int(b)):
            return None
    if frontier:
        # exact FSM: one position per pass, always the leftmost uncommitted
        committed = [False] * B
        values = [0] * B
        passes = 0
        while not all(committed):
            j = committed.index(False)
            # exact state: every earlier position is committed, so the outer
            # FSM is the true prefix state and no speculative walk is needed
            rows, probs, _ = block_pass(model, prompt, values, committed,
                                        grammar=None)
            passes += 1
            allowed, term = g.allowed()
            if not allowed and term:
                for k in range(j, B):
                    committed[k] = True
                    values[k] = 0
                break
            if not allowed:
                allowed = set(range(256))
            a = torch.tensor(sorted(allowed), dtype=torch.long)
            values[j] = int(a[probs[j, a].argmax()])
            committed[j] = True
            g.step(values[j])
            allowed_now, term_now = g.allowed()
            if not allowed_now and term_now:
                for k in range(j + 1, B):
                    committed[k] = True
                    values[k] = 0
                break
        return {"outputs": values, "repairs": 0, "passes": passes}
    res = refine_block(model, prompt, B, R, grammar=g)
    values = res["values"]
    repairs = 0
    if repair:
        gg = Grammar(templates)
        for b in prompt:
            gg.step(int(b))
        last, _, _ = block_pass(model, prompt, values, [True] * B)
        for j in range(B):
            allowed, _ = gg.allowed()
            if allowed and values[j] not in allowed:
                a = torch.tensor(sorted(allowed), dtype=torch.long)
                values[j] = int(a[last[j, a].argmax()])
                repairs += 1
            if not gg.step(values[j]):
                break
    return {"outputs": values, "repairs": repairs, "passes": res["passes"]}


def grammar_eval(model, B=8, R=4, n=None):
    from organ.grammar import Grammar, battery_templates
    templates = battery_templates()
    rows = []
    for tmpl in templates:
        lit = tmpl.split("{")[0]
        if len(lit) < 4:
            continue
        prompt = list(lit[:4].encode())
        g = Grammar(templates)
        ok = True
        for b in prompt:
            if not g.step(int(b)):
                ok = False
                break
        if not ok:
            continue
        row = {"template": tmpl}
        for name, kw in (("raw", {}), ("repair", {"repair": True}),
                         ("frontier", {"frontier": True})):
            res = grammar_block(model, prompt, B, R, **kw)
            if res is None:
                row[name] = None
                continue
            gg = Grammar(templates)
            for b in prompt:
                gg.step(int(b))
            valid, pos = True, 0
            for b in res["outputs"]:
                allowed, term = gg.allowed()
                if not allowed and term:
                    break          # template complete: a valid short block
                if b not in allowed or not gg.step(b):
                    valid = False
                    break
                pos += 1
            row[name] = {"valid": valid, "ok_pos": pos,
                         "repairs": res["repairs"],
                         "passes": res["passes"]}
        rows.append(row)
        if n and len(rows) >= n:
            break
    summary = {}
    for name in ("raw", "repair", "frontier"):
        xs = [r[name] for r in rows if r[name] is not None]
        summary[name] = {
            "valid_rate": float(np.mean([x["valid"] for x in xs])),
            "ok_pos_mean": float(np.mean([x["ok_pos"] for x in xs])),
            "repairs_mean": float(np.mean([x["repairs"] for x in xs])),
            "passes_mean": float(np.mean([x["passes"] for x in xs])),
            "n": len(xs)}
    summary["per_prompt"] = rows
    return summary


# ------------------------------------------------------------------- speed ---
def speed(model, data, prefix, B, R, rng, reps=3):
    w = C.sample_windows(data, 1, prefix, 4 * B, rng)[0]
    ids = w[:prefix][None, :]
    # AR: one forward per byte over a growing prefix
    t0 = time.perf_counter()
    prompt = ids.clone()
    for _ in range(4 * B):
        lg = C.forward(model, prompt, bidi=False)[0, -1]
        prompt = torch.cat([prompt, lg.argmax().reshape(1, 1)], dim=1)
    ar = (time.perf_counter() - t0) / (4 * B)
    # block: R refinement passes + one advance per B bytes, measured as the
    # actual refinement loop with the true prefix (quality-independent cost)
    t0 = time.perf_counter()
    context = w[:prefix].tolist()
    for b0 in range(0, 4 * B, B):
        res = refine_block(model, context, B, R)
        context = context + res["values"]
    blk = (time.perf_counter() - t0) / (4 * B)
    return {"ar_ms_per_byte": ar * 1e3, "block_ms_per_byte": blk * 1e3,
            "speedup": ar / blk, "B": B, "R": R}


# -------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sections", nargs="+",
                    default=["ar", "tf", "refine", "grammar", "speed"])
    ap.add_argument("--prefix", type=int, default=16)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--passes", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--grammar-n", type=int, default=10)
    ap.add_argument("--out", default="evaluation.json")
    args = ap.parse_args()

    C.set_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    trained, ck = C.load_trained(args.ckpt)
    base, _ = C.load_arm()
    val = C.load_bytes("val")
    out = {"ckpt": args.ckpt, "prefix": args.prefix, "block": args.block}

    if "ar" in args.sections:
        out["ar"] = {"shipped_arm": ar_quality(base, val, args.prefix, CONT,
                                             rng),
                     "trained_arm": ar_quality(trained, val, args.prefix,
                                               CONT, rng)}
    if "tf" in args.sections:
        out["teacher_forced"] = {
            "trained": teacher_forced(trained, val, args.prefix, args.block,
                                      rng)}
    if "refine" in args.sections:
        rows = []
        for R in args.passes:
            r = refine_quality(trained, val, args.prefix, args.block, R, rng)
            r["R"] = R
            rows.append(r)
        out["refine"] = rows
    if "grammar" in args.sections:
        out["grammar"] = grammar_eval(trained, B=args.block,
                                     R=max(args.passes), n=args.grammar_n)
    if "speed" in args.sections:
        out["speed"] = [speed(trained, val, args.prefix, args.block, R, rng)
                        for R in args.passes]
    path = os.path.join(RESULTS, args.out)
    C.save_json(path, out)
    print(json.dumps({k: v for k, v in out.items() if k != "grammar"},
                     indent=1)[:4000])
    if "grammar" in out:
        print(json.dumps({k: v for k, v in out["grammar"].items()
                          if k != "per_prompt"}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
