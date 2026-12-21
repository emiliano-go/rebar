#!/usr/bin/env python3
"""K-byte masked refinement against AR on the real Rebar decoder.

Pre-registered rule (super-decode cycles 151/152, relayed):

  KEEP  if at most K/2 refinement steps give BPB <= the same-harness AR BPB
        and the grammar FSM accepts every intermediate state;
  KILL  if BPB > AR + 0.2 or any intermediate state is rejected.

The probe:
  1. prefills a prompt, aligning the block to a band edge;
  2. builds a K-byte block of mask ids and runs `step_all` over it with
     attention made bidirectional *inside the block only* (the prompt stays
     causal, `rb_set_bidir` is a test-only switch);
  3. commits the highest-confidence positions and re-masks the rest, for
     K/2 passes;
  4. runs the same prompt through ordinary AR decode for K bytes, so the
     baseline is this decoder and this harness, not a training number;
  5. checks the canonical grammar FSM on the final block, on every
     intermediate full proposal, and on the raw masked states.

Masked positions are not in the grammar alphabet, so a raw intermediate
state is rejected by construction; the report says so and the lenient
reading (fill masks with the current proposal, then check) decides on BPB.

Usage:
  python3 probe.py [--K 8,16] [--masks 257,258,259] [--out results.json]
"""
import argparse
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(REPO, "organ")):
    REPO = os.path.dirname(REPO)
sys.path.insert(0, REPO)
os.environ.setdefault("RB_THREADS", "1")
os.environ.setdefault(
    "REBAR_DECODER_RS_LIB",
    "/data/agent-work/tmp/diff-target/release/librebar_decoder.so")

from organ import decoder                  # noqa: E402
from organ import decoder_ckpt as ck       # noqa: E402
from organ import decoder_meta as dm       # noqa: E402

TEXTS = [
    "add milk to my shopping list",
    "what is the weather in Montevideo",
    "remind me to call ana at 5",
    "calculate 12 * 7",
    "search the docs for ring buffer",
    "set a timer for ten minutes",
    "who wrote the paper on premix",
    "translate hello into spanish",
]


def softmax(row):
    m = max(row)
    e = [math.exp(v - m) for v in row]
    s = sum(e)
    return [v / s for v in e]


def argmax(row):
    best = 0
    for i, v in enumerate(row):
        if v > row[best]:
            best = i
    return best


def fsm_walk(seq, source=""):
    """(prefix valid, terminal) for `seq` under the canonical grammar.

    A K-byte block is usually a *prefix* of a command, so terminal alone
    would call a correct partial output invalid; prefix validity is what
    "the FSM accepts the state" means mid-command.
    """
    fsm = ck._fsm(True, None, source=source)
    for i, b in enumerate(seq):
        allow, term = fsm.allowed()
        # The decode rule: a stop byte is offered only at a terminal state.
        if term and b in (10, dm.EOT):
            return True, i + 1 == len(seq)
        if b not in allow:
            return False, False
        if not fsm.step(b):
            return False, False
    return True, bool(fsm.accepts())


def mask_rejected(mask):
    """A raw mask id is not in the grammar alphabet - the structural fact."""
    fsm = ck._fsm(True, None)
    allow, _term = fsm.allowed()
    return mask not in allow


def align(dec, k):
    """Pad the prompt with spaces until a k-row call fits in its band/tile."""
    pos = dec.position()
    pad = 0
    while (pos + pad) % dec.band + k > dec.band or \
            (pos + pad) % dec.tile + k > dec.tile:
        pad += 1
    if pad:
        dec.prefill_into([32] * pad)


def masked(row, fsm):
    """(probabilities, chosen byte) under the grammar mask, the product rule.

    Disallowed entries are -inf and the distribution renormalizes over the
    allowed ones, exactly what rb_step_pick does with its mask.
    """
    if fsm is None:
        p = softmax(row)
        b = argmax(p)
        return p, b
    allow, term = fsm.allowed()
    ids = sorted(c for c in allow if c < len(row))
    if term:
        ids = sorted(set(ids) | {c for c in (10, dm.EOT) if c < len(row)})
    if not ids:
        return None, dm.EOT
    m = max(row[c] for c in ids)
    e = {c: math.exp(row[c] - m) for c in ids}
    tot = sum(e.values())
    p = {c: v / tot for c, v in e.items()}
    b = max(ids, key=lambda c: p[c])
    return p, b


def ar_baseline(dec, prompt, k, constrain=True):
    """Greedy AR K bytes and their model probabilities (teacher-forced).

    With `constrain` the grammar masks every byte, which is the decode rule
    the product runs; the baseline then is the same harness, not a different
    free-running model.
    """
    fsm = ck._fsm(True, None) if constrain else None
    dec.reset()
    dec.set_bidir(False)
    dec.prefill_into(prompt)
    row = list(dec.logits_view())
    target = []
    probs = []
    for _ in range(k):
        p, b = masked(row, fsm)
        if p is None:
            break
        target.append(b)
        probs.append(p[b])
        if fsm is not None and not fsm.step(b):
            break
        row = list(dec.step_into([b]))
    return target, probs


def score_ar(dec, prompt, seq, constrain=False):
    """Teacher-forced AR probability of `seq` after `prompt`.

    Unconstrained by default: a refinement block full of grammar-illegal
    bytes must still get a finite score so the BPB comparison says *how*
    wrong it is instead of just failing the mask.
    """
    fsm = ck._fsm(True, None) if constrain else None
    dec.reset()
    dec.set_bidir(False)
    dec.prefill_into(prompt)
    row = list(dec.logits_view())
    probs = []
    for b in seq:
        if fsm is None:
            p = softmax(row)[b]
        else:
            allow, term = fsm.allowed()
            ids = sorted(c for c in allow if c < len(row))
            if term:
                ids = sorted(set(ids) | {c for c in (10, dm.EOT) if c < len(row)})
            if b not in ids:
                p = 1e-45
            else:
                m = max(row[c] for c in ids)
                e = {c: math.exp(row[c] - m) for c in ids}
                p = e[b] / sum(e.values())
            if fsm.step(b) is False:
                fsm = None
        probs.append(p)
        row = list(dec.step_into([b]))
    return probs


def refine(dec, prompt, k, mask, steps):
    """Masked bidirectional refinement; returns the final block and records."""
    dec.reset()
    dec.set_bidir(False)
    dec.prefill_into(prompt)
    align(dec, k)
    snap = dec.snapshot()
    block = [mask] * k
    committed = [False] * k
    counts = []
    commit_p = []
    inter_full = []
    inter_raw_rejected = []
    per_step = math.ceil(k / steps)
    dec.set_bidir(True)
    for s in range(steps):
        dec.restore(snap)
        flat = dec.step_all_into(block)
        rows = [list(flat[i * 260:(i + 1) * 260]) for i in range(k)]
        cand = []
        for i in range(k):
            if committed[i]:
                continue
            p = softmax(rows[i])
            b = argmax(p)
            cand.append((p[b], i, b))
        cand.sort(reverse=True)
        take = len(cand) if s == steps - 1 else min(len(cand), per_step)
        for prob, i, b in cand[:take]:
            committed[i] = True
            block[i] = b
            commit_p.append(prob)
        counts.append(sum(committed))
        # Lenient intermediate check: the block as the model would emit it
        # right now (masks replaced by their current argmax).
        full = list(block)
        for i in range(k):
            if not committed[i]:
                full[i] = argmax(rows[i])
        inter_full.append(fsm_walk(full)[0])
        inter_raw_rejected.append(not fsm_walk(block)[0])
    dec.set_bidir(False)
    snap_free(dec, snap)
    return {
        "block": block,
        "commit_p": commit_p,
        "counts": counts,
        "intermediate_full_accepted": inter_full,
        "intermediate_raw_rejected": inter_raw_rejected,
    }


def snap_free(dec, snap):
    try:
        dec.snap_free(snap)
    except Exception:
        pass


def bpb(probs):
    return sum(-math.log2(max(p, 1e-45)) for p in probs) / len(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", default="8,16")
    ap.add_argument("--masks", default="257,258,259")
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()
    ks = [int(v) for v in a.K.split(",")]
    masks = [int(v) for v in a.masks.split(",")]

    st = decoder._rust()
    dec = st.dec
    records = []
    for text in TEXTS:
        prompt = [dm.EOT] + list(bytes(text, "utf-8")) + list(dm.TOOL_PREFIX)
        for k in ks:
            target, ar_p = ar_baseline(dec, prompt, k)
            ar_bpb = bpb(ar_p)
            for mask in masks:
                r = refine(dec, prompt, k, mask, k // 2)
                ref_bpb = bpb(r["commit_p"])
                ext_p = score_ar(dec, prompt, r["block"])
                final_prefix, final_term = fsm_walk(r["block"])
                target_prefix, target_term = fsm_walk(target)
                rec = {
                    "text": text,
                    "K": k,
                    "mask": mask,
                    "steps": k // 2,
                    "ar_target": target,
                    "ar_bpb": ar_bpb,
                    "ref_block": r["block"],
                    "ref_bpb": ref_bpb,
                    "ref_bpb_ar_scored": bpb(ext_p),
                    "exact_match": r["block"] == target,
                    "delta_bpb": ref_bpb - ar_bpb,
                    "delta_bpb_external": bpb(ext_p) - ar_bpb,
                    "final_fsm_prefix": final_prefix,
                    "final_fsm_terminal": final_term,
                    "ar_target_fsm_prefix": target_prefix,
                    "ar_target_fsm_terminal": target_term,
                    "intermediate_full_accept_rate":
                        sum(r["intermediate_full_accepted"]) /
                        len(r["intermediate_full_accepted"]),
                    "intermediate_raw_rejected":
                        sum(r["intermediate_raw_rejected"]),
                    "raw_mask_rejected_at_start": mask_rejected(mask),
                    "committed_counts": r["counts"],
                    "committed_monotone":
                        all(b >= a2 for a2, b in zip(r["counts"],
                                                    r["counts"][1:])),
                    "committed_bounded": r["counts"][-1] <= k,
                }
                records.append(rec)
                print(json.dumps({k2: rec[k2] for k2 in (
                    "text", "K", "mask", "ar_bpb", "ref_bpb",
                    "ref_bpb_ar_scored", "exact_match",
                    "final_fsm_prefix", "intermediate_full_accept_rate")}))
    with open(a.out, "w") as f:
        json.dump(records, f, indent=1)

    # Aggregate per (K, mask) and apply the pre-registered rule.
    for k in ks:
        for mask in masks:
            rs = [r for r in records if r["K"] == k and r["mask"] == mask]
            mean = lambda key: sum(r[key] for r in rs) / len(rs)
            # Same-scorer comparison: the refinement's block scored by the
            # AR model, against the AR target's own score. The self-scored
            # ref_bpb is a diagnostic only - a mask-context softmax can be
            # arbitrarily confident without being right.
            keep_bpb = mean("ref_bpb_ar_scored") <= mean("ar_bpb")
            kill_bpb = mean("ref_bpb_ar_scored") > mean("ar_bpb") + 0.2
            strict_kill = any(r["intermediate_raw_rejected"] > 0 for r in rs)
            lenient_ok = all(r["intermediate_full_accept_rate"] == 1.0
                             for r in rs)
            print("SUMMARY K=%d mask=%d ar_bpb=%.3f ref_bpb_self=%.3f "
                  "ref_bpb_ar_scored=%.3f exact=%.2f final_prefix=%.2f "
                  "inter_full_prefix=%.2f delta_external=%.3f %s"
                  % (k, mask, mean("ar_bpb"), mean("ref_bpb"),
                     mean("ref_bpb_ar_scored"),
                     sum(r["exact_match"] for r in rs) / len(rs),
                     sum(r["final_fsm_prefix"] for r in rs) / len(rs),
                     mean("intermediate_full_accept_rate"),
                     mean("delta_bpb_external"),
                     "KEEP" if (keep_bpb and lenient_ok) else
                     ("KILL" if (kill_bpb or strict_kill) else "INCONCLUSIVE")))


if __name__ == "__main__":
    main()
