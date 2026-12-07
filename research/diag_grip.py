"""Does an injected neuron-pair value move the logits at all?

Gate at one layer on a phrase inside a sentence, then add alpha * unit vector at
that one position and measure the shift in the next-token logits. If a vector 100
units long changes nothing, the mechanism has no grip at 3.1M parameters and this
whole family of weight edits is dead here.
"""
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar/research")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
import train_intent as ti

dev = "cuda"
m, ck, kw, pidx = ti.load_model("/data/ornith-byte/rebar8_intent_v3d.pt", dev)
m.eval()

text = b"water the fern"
prompt = [ti.EOT] + list(text)
ids = torch.tensor([prompt], device=dev)
pos = prompt.index(ord("f")) + 3


def forward_with(layer, vec=None, at=None):
    def hook(mod, i, o):
        if vec is None:
            return None
        d = torch.zeros_like(o)
        p = at if at < o.shape[1] else o.shape[1] - 1
        d[:, p, :] = vec
        return o + d

    hk = m.blocks[layer].mlp.register_forward_hook(hook)
    try:
        with torch.no_grad():
            out, _ = m(ids, ids_cpu=ids.cpu())
    finally:
        hk.remove()
    return out[0, -1]


for layer in (1, 2, 3, 5):
    base = forward_with(layer)
    g = torch.Generator().manual_seed(7)
    for alpha in (0.0, 1.0, 10.0, 100.0):
        v = torch.randn(128, generator=g).to(dev)
        v = v / v.norm() * alpha
        out = forward_with(layer, v, pos)
        dl = float((out - base).abs().max())
        print(
            f"L{layer} alpha {alpha:6.1f}: max logit shift {dl:9.4f} "
            f"argmax {int(out.argmax())} (base {int(base.argmax())})",
            flush=True,
        )
print("DIAG-DONE", flush=True)
