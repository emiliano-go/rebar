"""Can a frozen decoder gain a NEW tool from two neurons, keyed on the phrase?

Baseline-iteration of the earlier attempt: the subject's hidden states are now
captured inside the real prompt context ([EOT] + text + "\ntool> "), which is
where the gate actually fires, and the gate is left natural (no position mask).

  1. baseline outputs for an existing capability (meetings)
  2. teach a tool the model has never seen ("plants") to a frozen model
  3. measure the new tool on unseen phrasings, and the old capability unchanged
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
KEYWORD = b"fern"

TEACH = ["water the fern", "give the fern some water", "fern needs watering", "water my fern please"]
TEST = ["the fern is thirsty", "please water fern", "my fern wants water", "give fern water"]
OLD = [
    "schedule a meeting with Nina on Friday at 10:15am",
    "put a meeting with Leo on the calendar for Monday at 9am",
    "set up a meeting with Ana tomorrow at 3pm",
    "book a meeting with Sam on Thursday at noon",
]
TARGET = "tool plants | action create | title fern >> water the fern"


def prompt_ids(text: str):
    return [ti.EOT] + list(text.encode()) + list(ti.TOOL_PREFIX)


def phrase_pos(prompt, kw=KEYWORD):
    b = bytes(prompt[1:])
    i = b.find(kw)
    return 1 + i + len(kw) - 1


def h_at(model, layer, ids, pos):
    cap = {}

    def grab(mod, i, o):
        cap["h"] = i[0].detach()
        return None

    hk = model.blocks[layer].mlp.register_forward_hook(grab)
    try:
        with torch.no_grad():
            model(ids, ids_cpu=ids.cpu())
    finally:
        hk.remove()
    return cap["h"][0, min(pos, cap["h"].shape[1] - 1)].float()


def main():
    m, ck, kw, pidx = ti.load_model(CKPT, dev)
    m.eval()

    before_old = [ti.decode_once(m, t, dev, max_new=90) for t in OLD]
    before_new = [ti.decode_once(m, t, dev, max_new=90) for t in TEST]
    print("old capability (baseline):", [o[:34] for o in before_old], flush=True)
    print("new tool before teaching:", [o[:40] for o in before_new], flush=True)

    raw = open("/data/ornith-byte/corpus/val.txt", "rb").read(2_000_000)
    paras = [p.strip() for p in raw.split(b"\n\n") if 100 <= len(p.strip()) <= 300][:40]
    negs = paras + [t.encode() for t in OLD]
    negs = [t for t in negs if KEYWORD not in t]

    t0 = time.time()
    calib = S.calibrate(m, LAYER, negs, dev, max_len=140)
    print(f"calibrate {time.time()-t0:.1f}s", flush=True)

    owned = []
    for w in TEACH:
        ids = torch.tensor([prompt_ids(w)], device=dev)
        owned.append(h_at(m, LAYER, ids, phrase_pos(prompt_ids(w))))
    own = torch.stack(owned)
    neg_h = S.layer_all(m, LAYER, negs, dev, max_len=140)
    others = (neg_h - calib.mu) @ calib.key(own.mean(0))
    gate, info = S.make_gate("fern", calib, own, others)
    print("gate:", {k: round(v, 2) if isinstance(v, float) else v for k, v in info.items()}, flush=True)
    if gate is None:
        print("GATE-OFF", flush=True)
        return

    text = TEACH[0]
    prompt = prompt_ids(text)
    tgt = list(TARGET.encode()) + [ti.EOT]
    ids = torch.tensor([prompt + tgt[:-1]], device=dev)
    n = len(prompt)
    V = torch.nn.Parameter(torch.zeros(128, device=dev))
    g = S.Gate(gate.subject, gate.g, V, gate.cdir, gate.tau, gate.beta)
    hk = m.blocks[LAYER].mlp.register_forward_hook(lambda mod, i, o: o + g.delta(i[0]))
    opt = torch.optim.Adam([V], lr=0.1)
    tgt_t = torch.tensor(tgt[:-1], device=dev)
    ce = float("nan")
    t0 = time.time()
    try:
        for st in range(1, 901):
            opt.zero_grad()
            lg, _ = m(ids, ids_cpu=ids.cpu())
            lp = torch.log_softmax(lg[0, n - 1 : n - 1 + len(tgt_t)], dim=-1)
            loss = -lp.gather(1, tgt_t[:, None]).mean()
            loss.backward()
            opt.step()
            ce = float(loss.detach())
            if st % 150 == 0:
                print(f"  fit {st} ce {ce:.3f} vnorm {float(V.norm()):.2f} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        hk.remove()
    gate.V = V.detach()

    hk2 = m.blocks[LAYER].mlp.register_forward_hook(lambda mod, i, o: o + gate.delta(i[0]))
    try:
        after_new = [ti.decode_once(m, t, dev, max_new=90) for t in TEST]
        after_old = [ti.decode_once(m, t, dev, max_new=90) for t in OLD]
    finally:
        hk2.remove()

    hit = sum(o.startswith("tool plants") for o in after_new)
    same = sum(a == b for a, b in zip(before_old, after_old))
    print(f"RESULT new-tool {hit}/{len(TEST)} | old-unchanaged {same}/{len(OLD)} | final ce {ce:.3f}", flush=True)
    for t, o in zip(TEST, after_new):
        print(f"   {t[:28]:30s} -> {o[:56]!r}", flush=True)
    print("ROUTE-DONE", flush=True)


if __name__ == "__main__":
    main()
