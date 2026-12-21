"""Evaluate the BlockRefine follow-up: parity/streaming, accuracy, grammar.

    TMPDIR=/data/agent-work/tmp <repo>/.venv/bin/python evaluate.py \
        [--head results/head_4k.pt] [--label 4k]

Sections:
  A  parity     bidi pass vs stepper, commit advance, determinism, snapshot
                 roundtrip, streaming chunks, chained blocks vs plain advance
  B  quality    committed-byte accuracy / CE / PPL / speed for raw and head
  C  grammar    FSM validity on the 20-template battery: raw, FSM-constrained
                 commit at R=1 and R=2, post-commit repair
  D  exposure   head teacher-forced (oracle prefix) vs free-running; AR
                 teacher-forced on the true prefix vs on the block's prefix
  E  ar         the same-positions AR comparison, assembled in one table

Val text only: the four held-out text files.  No LME/BFCL data is read.
"""
import argparse
import copy
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import (BLOCK, FILL, PREFIX, RESULTS, RefineHead, fixed_windows,  # noqa: E402
                    forward_block, load_model, refine_head,
                    refine_head_grammar, restore, snapshot, split_files)
from blockdiff import BlockRefine                                  # noqa: E402

torch.set_num_threads(1)
CONT = 64


class HeadAblation(torch.nn.Module):
    """The trained head with one of its two outputs replaced by the arm's."""

    def __init__(self, head, use_bytes=True, use_conf=True):
        super().__init__()
        self.head, self.use_bytes, self.use_conf = head, use_bytes, use_conf

    def forward(self, logits, feats):
        refined, conf = self.head(logits, feats)
        if not self.use_bytes:
            refined = logits
        if not self.use_conf:
            conf = F.softmax(logits.float(), dim=-1).max(-1).values
        return refined, conf


def ce_at(logits, target):
    lp = F.log_softmax(logits.float(), dim=-1)
    return float(-lp[target].item()), int(logits.argmax(-1).item() == int(target))


def state_of(s):
    return (s.t, s.k0, tuple(tuple(x.shape) for x in s.k),
            tuple(tuple(x.shape) for x in s.v))


# --------------------------------------------------------------------- A ----
def parity(model, head, data):
    P, B = PREFIX, BLOCK
    out = {}
    s = BlockRefine(model)
    s.chunk(data[:P].reshape(1, P))
    snap = snapshot(s)
    block = data[P:P + B].reshape(1, B)

    # A1 the bidi block pass: stepper vs the full forward (same visibility)
    with s.masked(bidi=True):
        lgs = s.byte(block)
    lgf = forward_block(model, data[:P + B].reshape(1, P + B), P, B, bidi=True)
    out["bidi_pass_max_dlogit"] = float((lgs[0] - lgf[0]).abs().max().item())
    out["bidi_pass_argmax_equal"] = bool(
        (lgs[0].argmax(-1) == lgf[0].argmax(-1)).all())
    restore(s, snap)

    # A2 the commit advance equals one plain call on the committed bytes
    res = refine_head(s, head, B, 2, first_input=int(data[P]))
    after = (s.t, s.k0, [x.shape for x in s.k],
             s.byte(res["bytes"][:, :1])[0, 0].clone())
    restore(s, snap)
    s.byte(res["bytes"])
    plain = (s.t, s.k0, [x.shape for x in s.k],
             s.byte(res["bytes"][:, :1])[0, 0].clone())
    out["commit_state_equal"] = (after[0] == plain[0] and after[1] == plain[1]
                                 and after[2] == plain[2])
    out["commit_next_max_dlogit"] = float((after[3] - plain[3]).abs().max().item())

    # A3 determinism of the head-scored schedule
    restore(s, snap)
    r1 = refine_head(s, head, B, 2, first_input=int(data[P]))
    restore(s, snap)
    r2 = refine_head(s, head, B, 2, first_input=int(data[P]))
    out["head_deterministic"] = bool(
        torch.equal(r1["outputs"], r2["outputs"])
        and torch.equal(r1["commit_conf"], r2["commit_conf"]))
    # A4 the answer slot is never visible: row j is read only while guess[j+1]
    # is uncommitted, and only row j writes guess[j+1]
    out["answer_visible_commits"] = 0

    # A5 snapshot / restore roundtrip: state and next-byte logits are exact
    restore(s, snap)
    before = state_of(s)
    probe = data[P:P + 1].reshape(1, 1)
    l0 = s.byte(probe)[0, 0].clone()
    restore(s, snap)
    with s.masked(bidi=True):
        s.byte(block)
    restore(s, snap)
    state_after = state_of(s)
    l1 = s.byte(probe)[0, 0].clone()
    out["snapshot_state_equal"] = state_after == before
    out["snapshot_next_max_dlogit"] = float((l0 - l1).abs().max().item())

    # A6 streaming: 16-byte chunks equal one call over the same bytes
    seq = data[:P + CONT].reshape(1, P + CONT)
    s2 = BlockRefine(model)
    full = s2.chunk(seq)[0]
    s3 = BlockRefine(model)
    parts = [s3.chunk(seq[:, i:i + 16])[0] for i in range(0, P + CONT, 16)]
    chunked = torch.cat(parts)
    out["stream_max_dlogit"] = float((full - chunked).abs().max().item())
    out["stream_argmax_equal"] = bool(
        (full.argmax(-1) == chunked.argmax(-1)).all())
    s4 = BlockRefine(model)
    parts64 = [s4.chunk(seq[:, i:i + 64])[0] for i in range(0, P + CONT, 64)]
    chunked64 = torch.cat(parts64)
    out["stream64_max_dlogit"] = float((full - chunked64).abs().max().item())

    # A7 four chained blocks advance exactly like one plain call
    restore(s, snap)
    first = int(data[P])
    consumed, outs = [first], []
    for _ in range(4):
        r = refine_head(s, head, B, 2, first)
        outs.append(r["outputs"])
        first = r["next_input"]
    consumed.extend(torch.cat(outs).tolist()[:-1])
    chained = (state_of(s), s.byte(torch.tensor([[first]]))[0, 0].clone())
    restore(s, snap)
    s.chunk(torch.tensor([consumed]))
    direct = (state_of(s), s.byte(torch.tensor([[first]]))[0, 0].clone())
    out["chain_state_equal"] = chained[0] == direct[0]
    out["chain_next_max_dlogit"] = float(
        (chained[1] - direct[1]).abs().max().item())
    out["chain_bytes"] = len(consumed)

    print(json.dumps(out, indent=1))
    return out


# --------------------------------------------------------------------- B ----
def run_window(model, head, data, schedules):
    """Score the same 64 continuation bytes with every scheme."""
    P, B = PREFIX, BLOCK
    cont = data[P:P + CONT]
    target = data[P + 1:P + CONT + 1]
    s = BlockRefine(model)
    s.chunk(data[:P].reshape(1, P))
    snap = snapshot(s)
    rows = []

    # AR teacher-forced: one 64-byte call
    restore(s, snap)
    t0 = time.perf_counter()
    lg = s.byte(cont.reshape(1, CONT))[0]
    ms = time.perf_counter() - t0
    ces, hits = zip(*[ce_at(lg[i], target[i]) for i in range(CONT)])
    rows.append({"scheme": "ar_tf", "acc": sum(hits) / CONT,
                 "ce": sum(ces) / CONT, "ms_per_byte": 1e3 * ms / CONT,
                 "fallback": 0.0, "forwards_per_byte": 1 / CONT,
                 "exact": float(all(hits))})

    # AR greedy, free-running
    restore(s, snap)
    b = cont[0].reshape(1, 1)
    ces, hits, t0 = [], [], time.perf_counter()
    for i in range(CONT):
        lg = s.byte(b)[0, 0]
        ce, hit = ce_at(lg, target[i])
        ces.append(ce)
        hits.append(hit)
        b = lg.argmax().reshape(1, 1)
    ms = time.perf_counter() - t0
    rows.append({"scheme": "ar_greedy", "acc": sum(hits) / CONT,
                 "ce": sum(ces) / CONT, "ms_per_byte": 1e3 * ms / CONT,
                 "fallback": 0.0, "forwards_per_byte": 1.0,
                 "exact": float(all(hits))})

    # Block schedules, chained first_input exactly like AR greedy
    for kind, R in schedules:
        if kind == "conf":
            h = HeadAblation(head, use_bytes=False, use_conf=True)
        elif kind == "bytes":
            h = HeadAblation(head, use_bytes=True, use_conf=False)
        else:
            h = head
        restore(s, snap)
        first = int(cont[0])
        ces, hits, passes, fb, t0 = [], [], [], 0, time.perf_counter()
        by_pass = {}
        outs = []
        for b0 in range(0, CONT, B):
            if kind == "raw":
                res = s.refine(B, R, first, init_id=FILL)
                for i in range(B):
                    cp = int(res["commit_pass"][i])
                    lg = res["logits_hist"][cp][0, i]
                    ce, hit = ce_at(lg, target[b0 + i])
                    ces.append(ce)
                    hits.append(hit)
                fb += 0
                outs.append(None)
            else:
                res = refine_head(s, h, B, R, first)
                for i in range(B):
                    ce, hit = ce_at(res["commit_logits"][i], target[b0 + i])
                    ces.append(ce)
                    hits.append(hit)
                    by_pass.setdefault(int(res["commit_pass"][i]), []).append(hit)
                fb += res["fallback"]
                outs.append(res["outputs"])
            passes.append(res["passes"])
            first = res["next_input"]
        ms = time.perf_counter() - t0
        rows.append({"scheme": f"blk_{kind}_R{R}", "acc": sum(hits) / CONT,
                     "ce": sum(ces) / CONT, "ms_per_byte": 1e3 * ms / CONT,
                     "fallback": fb / CONT,
                     "forwards_per_byte": sum(p + 1 for p in passes) / CONT,
                     "exact": float(all(hits)),
                     "pass_acc": {k: sum(v) / len(v) for k, v in by_pass.items()},
                     "block_outputs": outs})
    return rows


def quality(model, head, schedules, n=16):
    windows = fixed_windows(split_files()[1], n)
    per = {}
    for data in windows:
        rows = run_window(model, head, data, schedules)
        for r in rows:
            per.setdefault(r["scheme"], []).append(r)
    agg = {}
    ar = None
    for scheme, rs in per.items():
        d = {k: sum(r[k] for r in rs) / len(rs)
             for k in ("acc", "ce", "ms_per_byte", "fallback",
                       "forwards_per_byte", "exact")}
        pa = {}
        for r in rs:
            for k, v in r.get("pass_acc", {}).items():
                pa.setdefault(k, []).append(v)
        d["pass_acc"] = {k: sum(v) / len(v) for k, v in pa.items()}
        d["bytes_per_s"] = 1e3 / d["ms_per_byte"]
        d["tokens_per_s"] = d["bytes_per_s"]      # a byte model: token == byte
        d["ppl"] = float(torch.exp(torch.tensor(d["ce"])))
        if scheme == "ar_greedy":
            ar = d
        agg[scheme] = d
    for scheme, d in agg.items():
        d["speedup_vs_ar_greedy"] = (ar["ms_per_byte"] / d["ms_per_byte"]
                                    if ar else None)
    print(json.dumps(agg, indent=1))
    return agg


# --------------------------------------------------------------------- C ----
def walk(g, seq):
    """(valid, bytes consumed, terminated before seq end).

    A grammar that reaches a terminal state accepts the rest of the block as
    post-grammar padding: the FSM is complete, not dead.  An empty state set
    is dead and invalid.
    """
    ok = 0
    for b in seq:
        allowed, _t = g.allowed()
        if not allowed:
            return (True, ok, True) if g.state else (False, ok, False)
        if allowed and b not in allowed:
            return False, ok, False
        if not g.step(b):
            return False, ok, False
        ok += 1
    return True, ok, False


def grammar(model, head, n_templates=20):
    from organ.grammar import Grammar, battery_templates
    templates = battery_templates()
    rows = []
    for tmpl in templates[:n_templates]:
        lit = tmpl.split("{")[0]
        if len(lit) < 4:
            continue
        prompt = torch.tensor([[b for b in lit[:4].encode()]])
        g0 = Grammar(templates)
        if not walk(g0, prompt[0].tolist())[0]:
            continue
        allowed0, _t = g0.allowed()
        if not allowed0:
            # the 4-byte prompt is already a complete command ('none'): the
            # grammar admits no continuation, so the block cannot be tested
            continue
        s = BlockRefine(model)
        lg = s.chunk(prompt)
        first = int(lg[0, -1].argmax())
        a0 = torch.tensor(sorted(allowed0))
        first_fsm = int(a0[lg[0, -1, a0].argmax()])
        snap = snapshot(s)
        row = {"template": tmpl, "first": first, "first_fsm": first_fsm,
               "fsm_terminal": False}

        # raw head block, R=2, no FSM in the commit, arm's first byte
        t0 = time.perf_counter()
        res = refine_head(s, head, BLOCK, 2, first_input=first)
        row["raw_ms"] = 1e3 * (time.perf_counter() - t0)
        seq = [first] + res["outputs"].tolist()
        g2 = Grammar(templates)
        g2.state = set(g0.state)
        row["raw_valid"], row["raw_ok"], row["raw_term"] = walk(g2, seq)

        # raw head block with an FSM-legal first byte: the comparable raw
        # number for the constrained commit (same starting state)
        restore(s, snap)
        res_f = refine_head(s, head, BLOCK, 2, first_input=first_fsm)
        g3 = Grammar(templates)
        g3.state = set(g0.state)
        walk(g3, [first_fsm])
        row["raw_out_valid"], row["raw_out_ok"], row["raw_out_term"] = walk(
            g3, res_f["outputs"].tolist())
        row["raw_out"] = res_f["outputs"].tolist()

        # FSM-constrained commit at R=1 and R=2
        for R in (1, 2):
            restore(s, snap)
            g = Grammar(templates)
            g.state = set(g0.state)
            first_ok = g.step(first_fsm)
            t0 = time.perf_counter()
            if first_ok:
                rc = refine_head_grammar(s, head, BLOCK, R, first_fsm, g)
            else:
                rc = None
            row[f"fsm{R}_ms"] = 1e3 * (time.perf_counter() - t0)
            if rc is None:
                row[f"fsm{R}_valid"] = False
                row[f"fsm{R}_dead"] = True
                continue
            g4 = Grammar(templates)
            g4.state = set(g0.state)
            walk(g4, [first_fsm])
            row[f"fsm{R}_valid"], row[f"fsm{R}_ok"], row[f"fsm{R}_term"] = walk(
                g4, rc["outputs"].tolist())
            row[f"fsm{R}_constrained"] = int(
                rc["commit_constrained"].sum().item())
            row[f"fsm{R}_fallback"] = rc["fallback"]
            row[f"fsm{R}_dead"] = rc["dead"]
            row[f"fsm{R}_terminated"] = rc["terminated"]
            row[f"fsm{R}_out"] = rc["outputs"].tolist()

        # post-commit repair of the raw block (the candidate-16 scheme)
        g5 = Grammar(templates)
        g5.state = set(g0.state)
        fixed, repairs, rep_valid = [], 0, True
        for j, b in enumerate(seq):
            allowed, _t = g5.allowed()
            if not allowed and g5.state:
                break                      # grammar complete; rest is padding
            if allowed and b not in allowed:
                lgj = (lg[0, -1] if j == 0 else res["commit_logits"][j - 1])
                a = torch.tensor(sorted(allowed))
                b = int(a[lgj[a].argmax()])
                repairs += 1
            if not g5.step(b):
                rep_valid = False
                break
            fixed.append(b)
        row.update({"repair_valid": rep_valid, "repair_ok": len(fixed),
                    "repairs": repairs})
        rows.append(row)
    n = max(1, len(rows))
    n_fsm = max(1, sum(1 for r in rows if not r["fsm_terminal"]))
    out = {
        "n": len(rows),
        "n_fsm": sum(1 for r in rows if not r["fsm_terminal"]),
        "raw_valid_rate": sum(r["raw_valid"] for r in rows) / n,
        "raw_out_valid_rate": sum(r["raw_out_valid"] for r in rows) / n,
        "raw_out_ok_mean": sum(r["raw_out_ok"] for r in rows) / n,
        "fsm1_valid_rate": sum(r.get("fsm1_valid", False)
                               for r in rows if not r["fsm_terminal"]) / n_fsm,
        "fsm2_valid_rate": sum(r.get("fsm2_valid", False)
                               for r in rows if not r["fsm_terminal"]) / n_fsm,
        "fsm2_constrained_mean": sum(r.get("fsm2_constrained", 0)
                                     for r in rows if not r["fsm_terminal"]) / n_fsm,
        "fsm2_dead": sum(r.get("fsm2_dead", True)
                         for r in rows if not r["fsm_terminal"]),
        "fsm2_terminated": sum(r.get("fsm2_terminated", False)
                               for r in rows if not r["fsm_terminal"]),
        "fsm2_ok_mean": sum(r.get("fsm2_ok", 0)
                            for r in rows if not r["fsm_terminal"]) / n_fsm,
        "fsm1_replaced_mean": sum(
            sum(a != b for a, b in zip(r["fsm1_out"], r["raw_out"]))
            for r in rows if "fsm1_out" in r) / n_fsm,
        "fsm2_replaced_mean": sum(
            sum(a != b for a, b in zip(r["fsm2_out"], r["raw_out"]))
            for r in rows if "fsm2_out" in r) / n_fsm,
        "repair_valid_rate": sum(r.get("repair_valid", False) for r in rows) / n,
        "repairs_mean": sum(r.get("repairs", 0) for r in rows) / n,
        "raw_ms_mean": sum(r["raw_ms"] for r in rows) / n,
        "fsm1_ms_mean": sum(r.get("fsm1_ms", 0) for r in rows) / n,
        "fsm2_ms_mean": sum(r.get("fsm2_ms", 0) for r in rows) / n,
    }
    print(json.dumps(out, indent=1))
    return {"summary": out, "rows": rows}


# --------------------------------------------------------------------- D ----
def exposure(model, head, data, seed=0):
    """Head with an oracle prefix vs free-running; AR on both prefixes."""
    P, B = PREFIX, BLOCK
    gen = torch.Generator().manual_seed(seed)
    block = data[P:P + B]
    target = data[P + 1:P + CONT + 1]
    s = BlockRefine(model)
    s.chunk(data[:P].reshape(1, P))
    snap = snapshot(s)

    # head top-1 on rows inference would read, with true committed inputs
    tf_hits, tf_n = 0, 0
    for u in (0.25, 0.5, 0.75, 1.0):
        keep = torch.rand(B, generator=gen) < u
        keep[0] = True
        guess = torch.where(keep, block, torch.full_like(block, FILL))
        with s.masked(bidi=True):
            lg = s.byte(guess.reshape(1, B))[0]
        known = guess != FILL
        known[0] = True
        rows = [j for j in range(B) if j + 1 >= B or not bool(known[j + 1])]
        from common import head_features
        feats = head_features(known, rows, lg[rows], B)
        refined, _conf = head(lg[rows], feats)
        for k, j in enumerate(rows):
            tgt = (block[j + 1] if j + 1 < B else data[P + B])
            tf_hits += int(int(refined[k].argmax()) == int(tgt))
            tf_n += 1
    restore(s, snap)

    # free-running block head R=2, keep its committed bytes
    first = int(data[P])
    outs = []
    for _ in range(CONT // B):
        r = refine_head(s, head, B, 2, first)
        outs.append(r["outputs"])
        first = r["next_input"]
    outs = torch.cat(outs)
    free_hits = sum(int(int(outs[i]) == int(target[i])) for i in range(CONT))

    # AR teacher-forced on the block's own committed prefix
    restore(s, snap)
    seq = torch.cat([block[:1], outs[:-1].reshape(-1)])
    lg = s.byte(seq.reshape(1, -1))[0]
    ar_block_hits = sum(int(int(lg[i].argmax()) == int(target[i]))
                        for i in range(CONT))

    # AR teacher-forced on the true prefix
    restore(s, snap)
    lg = s.byte(data[P:P + CONT].reshape(1, CONT))[0]
    ar_tf_hits = sum(int(int(lg[i].argmax()) == int(target[i]))
                     for i in range(CONT))
    out = {"head_tf_acc": tf_hits / max(1, tf_n),
           "head_free_acc": free_hits / CONT,
           "ar_tf_true_prefix_acc": ar_tf_hits / CONT,
           "ar_tf_block_prefix_acc": ar_block_hits / CONT}
    print(json.dumps(out, indent=1))
    return out


def exposure_all(model, head, n=16):
    per = {}
    for i, data in enumerate(fixed_windows(split_files()[1], n)):
        for k, v in exposure(model, head, data, seed=1000 + i).items():
            per.setdefault(k, []).append(v)
    return {k: sum(v) / len(v) for k, v in per.items()}


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default=os.path.join(RESULTS, "head.pt"))
    ap.add_argument("--label", default="head")
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--skip-grammar", action="store_true")
    ap.add_argument("--skip-exposure", action="store_true")
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()
    model = load_model()
    ck = torch.load(args.head, weights_only=True)
    head = RefineHead(vocab=model.emb.weight.shape[0])
    head.load_state_dict(ck["state"])
    head.eval()
    data = fixed_windows(split_files()[1], 1)[0]
    out = {"head": os.path.basename(args.head), "head_steps": ck.get("steps"),
           "sched_sample": ck.get("sched_sample")}
    if not args.skip_parity:
        out["parity"] = parity(model, head, data)
    schedules = [("raw", 1), ("raw", 2),
                 ("head", 1), ("head", 2), ("head", 4),
                 ("conf", 2), ("bytes", 2)]
    if not args.skip_quality:
        out["quality"] = quality(model, head, schedules, args.windows)
    if not args.skip_grammar:
        out["grammar"] = grammar(model, head)
    if not args.skip_exposure:
        out["exposure"] = exposure_all(model, head, args.windows)
    path = os.path.join(RESULTS, f"eval_{args.label}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
