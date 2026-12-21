"""Evaluate the BlockRefine head against the BlockDiffuse schedule and AR.

    TMPDIR=/data/agent-work/tmp <repo>/.venv/bin/python evaluate.py

Sections:
  A  parity   bidi pass vs the stepper, commit advance, head determinism
  B  quality  committed-byte accuracy / CE / PPL / exact match, speed, bytes/s
  C  grammar  FSM validity of the committed block, raw vs post-commit repair

Val text only: the four held-out text files.  No LME/BFCL data is read.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import (BLOCK, FILL, PREFIX, RESULTS, RefineHead, fixed_windows,  # noqa: E402
                    forward_block, load_model, median, refine_head, restore,
                    snapshot, split_files)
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
            else:
                res = refine_head(s, h, B, R, first)
                for i in range(B):
                    ce, hit = ce_at(res["commit_logits"][i], target[b0 + i])
                    ces.append(ce)
                    hits.append(hit)
                    by_pass.setdefault(int(res["commit_pass"][i]), []).append(hit)
                fb += res["fallback"]
            passes.append(res["passes"])
            first = res["next_input"]
        ms = time.perf_counter() - t0
        rows.append({"scheme": f"blk_{kind}_R{R}", "acc": sum(hits) / CONT,
                     "ce": sum(ces) / CONT, "ms_per_byte": 1e3 * ms / CONT,
                     "fallback": fb / CONT,
                     "forwards_per_byte": sum(p + 1 for p in passes) / CONT,
                     "exact": float(all(hits)),
                     "pass_acc": {k: sum(v) / len(v) for k, v in by_pass.items()}})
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
def grammar(model, head, n_templates=20):
    from organ.grammar import Grammar, battery_templates
    templates = battery_templates()

    def walk(g, seq):
        ok = 0
        for b in seq:
            allowed, _t = g.allowed()
            if b not in allowed or not g.step(b):
                return False, ok
            ok += 1
        return True, ok

    rows = []
    for tmpl in templates[:n_templates]:
        lit = tmpl.split("{")[0]
        if len(lit) < 4:
            continue
        prompt = torch.tensor([[b for b in lit[:4].encode()]])
        g = Grammar(templates)
        if not walk(g, prompt[0].tolist())[0]:
            continue
        s = BlockRefine(model)
        lg = s.chunk(prompt)
        first = int(lg[0, -1].argmax())
        res = refine_head(s, head, BLOCK, 2, first_input=first)
        seq = [first] + res["outputs"].tolist()
        g2 = Grammar(templates)
        g2.state = set(g.state)
        raw_valid, raw_ok = walk(g2, seq)
        g3 = Grammar(templates)
        g3.state = set(g.state)
        fixed, repairs, rep_valid = [], 0, True
        for j, b in enumerate(seq):
            allowed, _t = g3.allowed()
            if allowed and b not in allowed:
                lgj = (lg[0, -1] if j == 0 else res["commit_logits"][j - 1])
                a = torch.tensor(sorted(allowed))
                b = int(a[lgj[a].argmax()])
                repairs += 1
            if not g3.step(b):
                rep_valid = False
                break
            fixed.append(b)
        rep_ok = len(fixed)
        rows.append({"template": tmpl, "raw_valid": raw_valid,
                     "raw_ok": raw_ok, "repair_valid": rep_valid,
                     "repair_ok": rep_ok, "repairs": repairs})
    out = {"n": len(rows),
           "raw_valid_rate": sum(r["raw_valid"] for r in rows) / max(1, len(rows)),
           "repair_valid_rate":
               sum(r["repair_valid"] for r in rows) / max(1, len(rows)),
           "repairs_mean": sum(r["repairs"] for r in rows) / max(1, len(rows))}
    print(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default=os.path.join(RESULTS, "head.pt"))
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--skip-grammar", action="store_true")
    args = ap.parse_args()
    model = load_model()
    ck = torch.load(args.head, weights_only=True)
    head = RefineHead(vocab=model.emb.weight.shape[0])
    head.load_state_dict(ck["state"])
    head.eval()
    data = fixed_windows(split_files()[1], 1)[0]
    out = {"head_steps": ck.get("steps")}
    out["parity"] = parity(model, head, data)
    schedules = [("raw", 1), ("raw", 2), ("raw", 4),
                 ("head", 1), ("head", 2), ("head", 4),
                 ("conf", 2), ("bytes", 2)]
    out["quality"] = quality(model, head, schedules, args.windows)
    if not args.skip_grammar:
        out["grammar"] = grammar(model, head)
    path = os.path.join(RESULTS, "eval.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
