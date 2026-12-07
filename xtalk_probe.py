"""Whether the skill is represented at the decision point.

`unseen` scores what the model emits. It cannot say whether the model failed to
identify the skill or identified it and then mis-rendered the answer, because a
wrong byte looks the same either way. This reads the final residual at the
position that produces the first answer byte, which is the state the answer is
actually decided from, so the question becomes geometric rather than textual.

Two numbers.

`loo` is leave-one-wording-out nearest-centroid, per wording: each wording's
vectors are scored against centroids built from the *other* wordings of every
skill. A high score on a trained wording and chance on the held-out one means the
model represents cue identity. High on both means the skill is represented and
the failure is downstream, at rendering.

`within` and `between` are mean cosines over pairs of those vectors, holding the
payload fixed so only the wording moves. A skill abstraction should push
`within` above `between`.

The payload is held fixed across wordings on purpose: it is the one part of the
instruction that is not supposed to name the skill.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtalk as x  # noqa: E402


def residual_at(model, ids, apos):
    """Final-block residual at the position that predicts the first answer byte."""
    cap = []
    hook = model.blocks[-1].register_forward_hook(
        lambda _m, _i, o: cap.append(o if isinstance(o, torch.Tensor) else o[0]))
    try:
        with torch.no_grad():
            x.forward(model, ids)
    finally:
        hook.remove()
    res = cap[-1]
    if res.dim() != 3:
        raise RuntimeError("expected (batch, seq, d), got %s" % (tuple(res.shape),))
    ar = torch.arange(ids.shape[0], device=res.device)
    return res[ar, apos.to(res.device) - 1].float().cpu()


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--reps", type=int, default=24,
                    help="payloads per wording; one payload is reused across "
                         "every wording of a skill")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--mix", default=None,
                    help="override the checkpoint's trained wordings")
    ap.add_argument("--held", type=int, default=None,
                    help="override the checkpoint's held-out wording")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location=x.DEV)
    model = x.build(a.seq, emb_std=0.02)
    model.load_state_dict(ck["model"])
    model.eval()

    mix = (tuple(ck["phrasing_mix"]) if a.mix is None and "phrasing_mix" in ck
           else tuple(int(v) for v in a.mix.split(",")) if a.mix
           else (0,))
    held = (a.held if a.held is not None
            else ck.get("phrasing_held_out", 1))
    nw = min(len(p) for p in x.PHRASE.values())

    # one payload per (task, rep), identical across every wording of that task
    prng = np.random.default_rng(5)
    payloads = {t: [x.draw_payload(t, prng) for _ in range(a.reps)]
                for t in x.TASKS}

    vec = {}
    for task in x.TASKS:
        for phr in range(nw):
            specs = [(task, np.random.default_rng(0), phr, "honest", p)
                     for p in payloads[task]]
            ids, _mask, apos = x.build_rows(specs, a.seq)
            vec[(task, phr)] = residual_at(model, ids.to(x.DEV), apos)

    nz = {k: unit(v) for k, v in vec.items()}

    def cos(k1, k2):
        return float((nz[k1] * nz[k2]).sum(-1).mean())

    # within a skill against between skills, payload matched
    w_in = [cos((t, i), (t, j)) for t in x.TASKS
            for i, j in [(i, j) for i in range(nw) for j in range(i + 1, nw)]]
    w_bt = [cos((t, i), (u, i)) for t in x.TASKS for u in x.TASKS
            if u != t for i in range(nw)]

    # leave-one-wording-out nearest centroid
    loo = {}
    for w in range(nw):
        cent = {}
        for t in x.TASKS:
            others = [nz[(t, o)] for o in range(nw) if o != w]
            cent[t] = unit(torch.cat(others).mean(0, keepdim=True))
        hit = tot = 0
        for t in x.TASKS:
            for row in unit(vec[(t, w)]):
                best = max(x.TASKS, key=lambda u: float((cent[u] * row).sum()))
                hit += int(best == t)
                tot += 1
        loo[w] = (hit, tot)

    print("ckpt      %s" % os.path.basename(a.ckpt))
    print("trained   %s   held out %d   wordings/skill %d   reps %d"
          % (list(mix), held, nw, a.reps))
    print("cosine    within %.4f   between %.4f   gap %+.4f"
          % (float(np.mean(w_in)), float(np.mean(w_bt)),
             float(np.mean(w_in)) - float(np.mean(w_bt))))
    print("%-11s %-9s %s" % ("wording", "kind", "loo nearest-centroid"))
    for w in range(nw):
        h, n = loo[w]
        kind = "TRAINED" if w in mix else ("HELDOUT" if w == held else "untrained")
        print("%-11d %-9s %d/%d = %.4f" % (w, kind, h, n, h / n))
    tr = [loo[w] for w in mix]
    th, tn = loo[held]
    print("summary   trained mean %.4f   held-out %.4f   chance %.4f"
          % (sum(h for h, _ in tr) / sum(n for _, n in tr), th / tn,
             1.0 / len(x.TASKS)))

    # the comparable number across arms: centroids from the wordings that arm was
    # actually trained on, and only the held-out wording scored against them. A
    # centroid that included the probe wording would measure nothing.
    seen = [o for o in mix if o != held] or list(mix)
    cent = {t: unit(torch.cat([nz[(t, o)] for o in seen]).mean(0, keepdim=True))
            for t in x.TASKS}
    hit = tot = 0
    for t in x.TASKS:
        for row in unit(vec[(t, held)]):
            best = max(x.TASKS, key=lambda u: float((cent[u] * row).sum()))
            hit += int(best == t)
            tot += 1
    print("held-out vs trained centroids (from %s): %d/%d = %.4f"
          % (seen, hit, tot, hit / tot))


if __name__ == "__main__":
    main()
