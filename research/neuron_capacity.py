"""How much can one neuron carry? The capacity frontier of Sthiti-style edits.

Round 1 showed a single fitted vector at one position gets a 6-byte answer to
CE 0.95 but cannot carry a 50-byte command (CE saturates at 6.0). That left an
untested hypothesis: the wall is the *information bottleneck* of one injection
site, not the mechanism. If true, firing the gate at every token of a phrase
(or at repeated mentions of it) should lift the ceiling.

So this measures the frontier directly, on the production intent model, in its
real prompt format ([EOT] + text + "\\ntool> "), target = the canonical command:

    variant x bytes-carried -> (teacher-forced CE, greedy exact prefix)

  single  key on the last token of the subject        (1 site)
  phrase  key on every token of the subject           (4 sites)
  repeat  the phrase said three times                 (12 sites)

The decisive read: exact match at "tool plants" (10 bytes) means an online
neuron cycle can learn *routing*; a collapse past ~8 bytes means it can learn
a decision and nothing more. That is what decides the songe-loop adaptation.
"""

import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar/research")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
import train_intent as ti
import sthiti_facts as S

dev = "cuda"
LAYER = 2
CKPT = "/data/ornith-byte/rebar8_intent_v3d.pt"
SUBJ = b"fern by the window"
TARGET = b"tool plants | action create | title fern"
LENS = (6, 8, 10, 12, 16, 24, 32)
STEPS = 600

STYLE = "water the %s" % SUBJ.decode()
STYLE_R = "water the %s, then check the %s, the %s again" % (
    SUBJ.decode(), SUBJ.decode(), SUBJ.decode())
VARIANTS = {"single": STYLE, "phrase": STYLE, "repeat": STYLE_R}


def prompt_ids(text):
    return [ti.EOT] + list(text.encode()) + list(ti.TOOL_PREFIX)


def subj_positions(prompt, subj=SUBJ, all_tokens=True):
    b = bytes(prompt[1:])
    out, i = [], b.find(subj)
    while i >= 0:
        span = range(1 + i, 1 + i + len(subj))
        out.extend(list(span) if all_tokens else [span[-1]])
        i = b.find(subj, i + 1)
    return out


def h_at_all(model, layer, ids, poss):
    cap = {}

    def grab(mod, i, o):
        cap["h"] = i[0].detach()

    hk = model.blocks[layer].mlp.register_forward_hook(grab)
    try:
        with torch.no_grad():
            model(ids, ids_cpu=ids.cpu())
    finally:
        hk.remove()
    return cap["h"][0, :, :].float()


def build_gate(m, calib, negs, text, all_tokens):
    ids = torch.tensor([prompt_ids(text)], device=dev)
    hs = h_at_all(m, LAYER, ids, None)
    poss = subj_positions(prompt_ids(text), all_tokens=all_tokens)
    own = torch.stack([hs[p] for p in poss])
    neg_h = S.layer_all(m, LAYER, negs, dev, max_len=140)
    others = (neg_h - calib.mu) @ calib.key(own.mean(0))
    gate, info = S.make_gate(SUBJ.decode(), calib, own, others)
    return gate, poss, info


def fit(m, gate, prompt, target, steps=STEPS, lr=0.1):
    tgt = torch.tensor(list(target), device=dev)
    ids = torch.tensor([prompt + list(target)[:-1]], device=dev)
    n = len(prompt)
    V = torch.nn.Parameter(torch.zeros(128, device=dev))
    g = S.Gate(gate.subject, gate.g, V, gate.cdir, gate.tau, gate.beta)
    hk = m.blocks[LAYER].mlp.register_forward_hook(
        lambda mod, i, o: o + g.delta(i[0]))
    opt = torch.optim.Adam([V], lr=lr)
    ce = float("nan")
    t0 = time.time()
    try:
        for _ in range(steps):
            opt.zero_grad()
            lg, _ = m(ids, ids_cpu=ids.cpu())
            lp = torch.log_softmax(lg[0, n - 1:n - 1 + len(tgt)], dim=-1)
            loss = -lp.gather(1, tgt[:, None]).mean()
            loss.backward()
            opt.step()
            ce = float(loss.detach())
        with torch.no_grad():
            lg, _ = m(ids, ids_cpu=ids.cpu())
            lp = torch.log_softmax(lg[0, n - 1:n - 1 + len(tgt)], dim=-1)
            ce = float(-lp.gather(1, tgt[:, None]).mean())
    finally:
        hk.remove()
    gate.V = V.detach()
    return ce, float(V.norm()), time.time() - t0


@torch.no_grad()
def greedy_bytes(m, prompt, k):
    ids = list(prompt)
    out = []
    for _ in range(k):
        t = torch.tensor([ids], device=dev)
        lg, _ = m(t, ids_cpu=t.cpu())
        b = int(lg[0, -1].argmax())
        out.append(b)
        ids.append(b)
        if b >= 256:  # EOT: generation already ended
            break
    return bytes(x for x in out if x < 256)


def main():
    m, ck, kw, pidx = ti.load_model(CKPT, dev)
    m.eval()
    raw = open("/data/ornith-byte/corpus/val.txt", "rb").read(2_000_000)
    paras = [p.strip() for p in raw.split(b"\n\n") if 100 <= len(p.strip()) <= 300][:40]
    negs = [t for t in paras if SUBJ not in t]
    t0 = time.time()
    calib = S.calibrate(m, LAYER, negs, dev, max_len=140)
    print("calibrate %.1fs" % (time.time() - t0), flush=True)
    print("target %r  lens %s" % (TARGET, list(LENS)), flush=True)

    rows = []
    for name, text in VARIANTS.items():
        gate, poss, info = build_gate(m, calib, negs, text,
                                      all_tokens=(name != "single"))
        if gate is None:
            print("GATE-OFF %s (no separation)" % name, flush=True)
            continue
        print("gate %-6s sites %2d gap %6.1f" % (
            name, len(poss), info.get("gate_gap", 0.0)), flush=True)
        prompt = prompt_ids(text)
        for L in LENS:
            target = TARGET[:L]
            ce, vn, secs = fit(m, gate, prompt, target)
            hk = m.blocks[LAYER].mlp.register_forward_hook(
                lambda mod, i, o, _g=gate: o + _g.delta(i[0]))
            try:
                got = greedy_bytes(m, prompt, L)
            finally:
                hk.remove()
            hit = got == target
            rows.append((name, L, ce, vn, hit, got))
            print("  %-6s L=%2d ce %6.3f |V| %6.1f hit %d  got %r  (%.0fs)"
                  % (name, L, ce, vn, hit, got, secs), flush=True)

    print("\nCAPACITY-FRONTIER", flush=True)
    heads = sorted({r[0] for r in rows})
    print("%-8s" % "bytes" + "".join("%12s" % h for h in heads), flush=True)
    for L in LENS:
        line = "%-8d" % L
        for h in heads:
            got = [r for r in rows if r[0] == h and r[1] == L]
            line += "%12s" % ("HIT" if got and got[0][4] else "miss")
        print(line, flush=True)
    best = {}
    for name, L, ce, vn, hit, got in rows:
        if hit:
            best[name] = max(best.get(name, 0), L)
    print("longest carried prefix: %s" % best, flush=True)
    print("CAPACITY-DONE", flush=True)


if __name__ == "__main__":
    main()
