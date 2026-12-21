"""BlockDiffuse experiment: parity, pass cost, quality and bytes/s.

    TMPDIR=/data/agent-work/tmp <repo>/.venv/bin/python run_experiment.py

CPU only, one torch thread, no training.  Sections:

  A  parity    mask plumbing, state restore, commit state
  B  cost      bidirectional pass vs causal pass at the same block size
  C  quality   committed bytes against the true continuation, block vs AR
  D  bidi gain leave-one-out CE with future context vs causal
  E  grammar   FSM masking inside a block, validity of the committed block
"""
import glob
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(HERE))))
ROOT = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(WORKTREE, "model"))
sys.path.insert(0, os.path.join(WORKTREE, "organ"))

from loader import load_arm  # noqa: E402
from blockdiff import BlockRefine, snapshot, restore, byte_ids, median  # noqa: E402

CKPT = os.path.join(ROOT, "models", "rebar-intent-v3d.pt")
RESULTS = os.path.join(HERE, "results")
TEXT_DIR = os.path.join(WORKTREE, "research", "prototypes",
                        "super-transformers", "data", "text")
PREFIX = 128
CONT = 64
BLOCK_SIZES = (8, 16)
PASSES = (2, 4, 8)
INITS = (0, 256)


def text_files():
    return sorted(glob.glob(os.path.join(TEXT_DIR, "*.txt")))


def first_bytes(n):
    raw = open(text_files()[0], "rb").read()
    return byte_ids(raw[:n])


def max_d(a, b):
    return (a - b).abs().max().item()


# --------------------------------------------------------------------- A ----
def parity(model):
    out = {}
    s = BlockRefine(model)
    s.chunk(first_bytes(PREFIX))
    snap = snapshot(s)
    block = first_bytes(PREFIX + 16)[:, PREFIX:]
    nxt = first_bytes(PREFIX + 17)[:, PREFIX:PREFIX + 1]

    # A1 mask plumbing: forced causal mask must equal the default path
    ref = s.byte(block).clone()
    restore(s, snap)
    with s.masked(bidi=False):
        got = s.byte(block)
    out["mask_causal_max_dlogit"] = max_d(ref, got)

    # A2 restore: after a bidirectional pass, the state must be the old one
    ref_stepper = BlockRefine(model)
    ref_stepper.chunk(first_bytes(PREFIX))
    ref_next = ref_stepper.byte(nxt).clone()
    with s.masked(bidi=True):
        s.byte(block)
    restore(s, snap)
    got_next = s.byte(nxt)
    out["restore_max_dlogit"] = max_d(ref_next, got_next)
    out["restore_state_equal"] = (
        s.t == ref_stepper.t and s.k0 == ref_stepper.k0
        and [x.shape for x in s.k] == [x.shape for x in ref_stepper.k])

    # A3 commit state: refine's final advance == one plain call on the bytes
    restore(s, snap)
    res = s.refine(16, 4, first_input=int(block[0, 0]))
    after = (s.t, s.k0, [x.shape for x in s.k], s.byte(nxt).clone())
    restore(s, snap)
    s.byte(res["bytes"])
    plain = (s.t, s.k0, [x.shape for x in s.k], s.byte(nxt).clone())
    out["commit_state_equal"] = (after[0] == plain[0] and after[1] == plain[1]
                                 and after[2] == plain[2])
    out["commit_next_max_dlogit"] = max_d(after[3], plain[3])
    print(json.dumps(out, indent=1))
    return out


# --------------------------------------------------------------------- B ----
def pass_cost(model, reps=7):
    s = BlockRefine(model)
    s.chunk(first_bytes(PREFIX))
    snap = snapshot(s)
    rows = []
    for B in BLOCK_SIZES:
        block = first_bytes(PREFIX + B)[:, PREFIX:]
        times = {"causal": [], "bidi": []}
        for _ in range(reps):
            for bidi in (False, True):
                restore(s, snap)
                t0 = time.perf_counter()
                with s.masked(bidi=bidi):
                    s.byte(block)
                times["bidi" if bidi else "causal"].append(
                    time.perf_counter() - t0)
        rows.append({"B": B,
                     "causal_ms": median(times["causal"]) * 1e3,
                     "bidi_ms": median(times["bidi"]) * 1e3})
    print(json.dumps(rows, indent=1))
    return rows


# --------------------------------------------------------------------- C ----
def corpus_prompts(n=6, prefix=PREFIX, cont=CONT):
    files = text_files()
    out = []
    for i in range(n):
        f = files[i % len(files)]
        raw = open(f, "rb").read()
        off = (i // len(files)) * 997
        if off + prefix + cont > len(raw):
            off = 0
        out.append(byte_ids(raw[off:off + prefix + cont]))
    return out


def ce_at(logits, target):
    lp = F.log_softmax(logits.float(), dim=-1)
    return float(-lp[target].item()), int(logits.argmax(-1).item() == int(target))


def quality(model):
    """Both schemes predict the same positions: after the prompt, the block
    scheme's row j commits byte t+j+1 and the AR loop's call j predicts the
    same byte.  AR is teacher-forced (the standard CE); the block scheme runs
    on its own committed bytes, so its numbers include its own errors."""
    prompts = corpus_prompts()
    ar_rows, blk_rows = [], []
    for pi, data in enumerate(prompts):
        prompt, target = data[:, :PREFIX], data[0, PREFIX:PREFIX + CONT]

        s = BlockRefine(model)
        s.chunk(prompt)
        snap = snapshot(s)
        ces, accs, t0 = [], [], time.perf_counter()
        for i in range(CONT - 1):
            lg = s.byte(target[i:i + 1].reshape(1, 1))[0, 0]
            ce, hit = ce_at(lg, target[i + 1])
            ces.append(ce)
            accs.append(hit)
        ar_ms = time.perf_counter() - t0
        restore(s, snap)
        # free-running AR greedy: the block scheme also feeds its own bytes
        ces_g, accs_g, t0 = [], [], time.perf_counter()
        b = target[0:1].reshape(1, 1)
        for i in range(CONT - 1):
            lg = s.byte(b)[0, 0]
            ce, hit = ce_at(lg, target[i + 1])
            ces_g.append(ce)
            accs_g.append(hit)
            b = lg.argmax().reshape(1, 1)
        ar_greedy_ms = time.perf_counter() - t0
        restore(s, snap)

        for B in BLOCK_SIZES:
            for R in PASSES:
                for init in INITS:
                    restore(s, snap)
                    ces_b, accs_b, passes_b, leaks = [], [], [], 0
                    first_input = int(target[0])
                    t0 = time.perf_counter()
                    for b0 in range(0, CONT - 1, B):
                        res = s.refine(B, R, first_input, init_id=init)
                        first_input = res["next_input"]
                        passes_b.append(res["passes"])
                        leaks += res["leak_commits"]
                        for i in range(B):
                            pos = b0 + i + 1
                            if pos >= CONT:
                                break
                            cp = int(res["commit_pass"][i])
                            lg = res["logits_hist"][cp][0, i]
                            ce, hit = ce_at(lg, target[pos])
                            ces_b.append(ce)
                            accs_b.append(hit)
                    ms_b = time.perf_counter() - t0
                    blk_rows.append({
                        "prompt": pi, "B": B, "R": R, "init": init,
                        "acc": sum(accs_b) / len(accs_b),
                        "ce": sum(ces_b) / len(ces_b),
                        "passes_mean": sum(passes_b) / len(passes_b),
                        "leak_frac": leaks / len(accs_b),
                        "ms_per_byte": 1e3 * ms_b / len(accs_b),
                        "forwards_per_byte":
                            sum(p + 1 for p in passes_b) / len(accs_b),
                    })
        ar_rows.append({"prompt": pi, "acc": sum(accs) / len(accs),
                        "ce": sum(ces) / len(ces),
                        "ms_per_byte": 1e3 * ar_ms / (CONT - 1),
                        "greedy_acc": sum(accs_g) / len(accs_g),
                        "greedy_ce": sum(ces_g) / len(ces_g),
                        "greedy_ms_per_byte": 1e3 * ar_greedy_ms / (CONT - 1)})
    ar_keys = ("acc", "ce", "ms_per_byte", "greedy_acc", "greedy_ce",
               "greedy_ms_per_byte")
    agg_ar = {k: sum(r[k] for r in ar_rows) / len(ar_rows) for k in ar_keys}
    agg_ar["bytes_per_s"] = 1e3 / agg_ar["ms_per_byte"]
    agg_ar["greedy_bytes_per_s"] = 1e3 / agg_ar["greedy_ms_per_byte"]
    groups = {}
    for r in blk_rows:
        groups.setdefault((r["B"], r["R"], r["init"]), []).append(r)
    agg_blk = []
    for (B, R, init), rs in sorted(groups.items()):
        d = {k: sum(r[k] for r in rs) / len(rs)
             for k in ("acc", "ce", "passes_mean", "leak_frac",
                       "ms_per_byte", "forwards_per_byte")}
        d.update({"B": B, "R": R, "init": init,
                  "bytes_per_s": 1e3 / d["ms_per_byte"],
                  "speedup_vs_ar": agg_ar["ms_per_byte"] / d["ms_per_byte"]})
        agg_blk.append(d)
    out = {"ar": agg_ar, "block": agg_blk}
    print(json.dumps(out, indent=1))
    return out


# --------------------------------------------------------------------- D ----
def bidi_gain(model, nblocks=4):
    """Leave-one-out: predict one true byte with the rest of the block known.

    Row i predicts byte i+1, so to predict byte j the probe hides input j (the
    answer's own slot) and reads row j-1.  Without hiding it the answer would be
    visible at row j and the probe would be meaningless.  The causal reference
    is the sequential true-prefix prediction for the same byte.
    """
    prompts = corpus_prompts(n=2)
    rows = []
    for data in prompts:
        s = BlockRefine(model)
        s.chunk(data[:, :PREFIX])
        snap = snapshot(s)
        for b0 in range(0, nblocks * 8, 8):
            block = data[0, PREFIX + b0:PREFIX + b0 + 8]
            for j in range(1, 8):
                lg = None
                for i in range(j):
                    lg = s.byte(block[i].reshape(1, 1))[0, 0]
                restore(s, snap)
                ce, _ = ce_at(lg, block[j])
                rows.append({"kind": "causal", "ce": ce})
            for j in range(1, 8):
                guess = block.clone().reshape(1, 8)
                guess[0, j] = 0
                with s.masked(bidi=True):
                    lg = s.byte(guess)[0, j - 1]
                restore(s, snap)
                ce, _ = ce_at(lg, block[j])
                rows.append({"kind": "bidi", "ce": ce})
    out = {}
    for kind in ("causal", "bidi"):
        xs = [r["ce"] for r in rows if r["kind"] == kind]
        out[kind] = {"ce": sum(xs) / len(xs), "n": len(xs)}
    out["nats_gain"] = out["causal"]["ce"] - out["bidi"]["ce"]
    print(json.dumps(out, indent=1))
    return out


# --------------------------------------------------------------------- E ----
def grammar_test(model, n_templates=20):
    if WORKTREE not in sys.path:
        sys.path.insert(0, WORKTREE)
    from organ.grammar import Grammar, battery_templates
    templates = battery_templates()

    def live_state(g, ids):
        for p in range(ids.shape[1]):
            if not g.step(int(ids[0, p])):
                return False
        return True

    out = {"per_prompt": []}
    for ti, tmpl in enumerate(templates[:n_templates]):
        lit = tmpl.split("{")[0]
        if len(lit) < 4:
            continue
        prompt = byte_ids(lit[:4].encode())
        g = Grammar(templates)
        if not live_state(g, prompt):
            continue
        s = BlockRefine(model)
        first_input = int(s.chunk(prompt)[0, -1].argmax())
        frontier = sorted(g.allowed()[0])
        row = {"template": tmpl, "prompt": lit[:4], "frontier_allowed": len(frontier)}
        for repair in (False, True):
            s2 = BlockRefine(model)
            first_input = int(s2.chunk(prompt)[0, -1].argmax())
            res = s2.refine(8, 4, first_input, grammar=g, repair=repair)
            gg = Grammar(templates)
            gg.state = set(g.state)
            valid, n_ok = True, 0
            for b in res["outputs"].tolist():
                allowed, _t = gg.allowed()
                if b not in allowed or not gg.step(b):
                    valid = False
                    break
                n_ok += 1
            row["valid_repair" if repair else "valid_raw"] = valid
            row["ok_positions_repair" if repair else "ok_positions_raw"] = n_ok
            if repair:
                row["repairs"] = res["repairs"]
                row["committed"] = bytes(res["outputs"].tolist()).decode(
                    "latin-1")
        out["per_prompt"].append(row)
    for key in ("valid_raw", "valid_repair"):
        xs = [r[key] for r in out["per_prompt"] if key in r]
        out[key + "_rate"] = sum(xs) / len(xs) if xs else None
    out["repairs_mean"] = (
        sum(r.get("repairs", 0) for r in out["per_prompt"])
        / max(1, len(out["per_prompt"])))
    out["n_prompts"] = len(out["per_prompt"])
    print(json.dumps({k: v for k, v in out.items() if k != "per_prompt"},
                     indent=1))
    return out


def main():
    torch.set_num_threads(1)
    os.makedirs(RESULTS, exist_ok=True)
    model, _ck = load_arm(CKPT)
    sections = sys.argv[1:] or ["A", "B", "C", "D", "E"]
    out = {}
    if "A" in sections:
        out["parity"] = parity(model)
    if "B" in sections:
        out["pass_cost"] = pass_cost(model)
    if "C" in sections:
        out["quality"] = quality(model)
    if "D" in sections:
        out["bidi_gain"] = bidi_gain(model)
    if "E" in sections:
        out["grammar"] = grammar_test(model)
    path = os.path.join(RESULTS, "experiment.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(out)
    json.dump(old, open(path, "w"), indent=1)
    print("\nwrote", path)


if __name__ == "__main__":
    main()
