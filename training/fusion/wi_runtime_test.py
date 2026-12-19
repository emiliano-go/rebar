"""Runtime and serving invariants of the weight-injection family.

The mechanism claims to be a *per-request* weight change, so the properties
that matter are the ones a server would rely on, not just that it trains:

1. checkpoint roundtrip: save the adapter, load it into a fresh identical
   adapter, get the same logits (the delta is in the state dict);
2. no duplicate state: every tensor appears under exactly one key, so a
   session's checkpoint is not silently shared with another path;
3. determinism: the same request twice is bit-identical;
4. row isolation: one row's context cannot change another row's logits;
5. context sensitivity: after one step the delta actually depends on the
   context (a zero delta would make every probe pass vacuously);
6. the frozen base weights are unchanged by the forward/backward/step.

Run: python training/fusion/wi_runtime_test.py
"""
import os
import sys
import tempfile

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import adapter_test as AT  # noqa: E402  (the tiny stand-in stack)
from adapter import FusionAdapter, trainable_params  # noqa: E402

MODES = ("wi_bias", "wi_film", "wi_svmod", "wi_dynlora", "wi_fastw",
         "wi_fastkv")
FAILS = []


def gate(name, ok, note=""):
    print("  %-56s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        print("       " + str(note)[:200])


def build(mode):
    torch.manual_seed(0)
    base = AT.fresh()
    ad = FusionAdapter(base, mode=mode, m=8, enc_layers=1, lora_r=4,
                       wi_rank=2, wi_gen_rank=4, wi_targets=("out", "w2"))
    return ad, base


def batch(seed=0, n=2):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, AT.V, (n, 10), generator=g)
    cids = torch.randint(0, AT.V, (n, 14), generator=g)
    cmask = torch.ones_like(cids, dtype=torch.bool)
    return ids, cids, cmask


def snapshot(model):
    # only the frozen arm: LoRA and the injector's own bases are trainable by
    # design and live in the same module tree.
    return [(p, p.detach().clone()) for p in model.parameters()
            if not p.requires_grad]


def changed(before):
    return sum(1 for p, v in before if not torch.equal(v, p.detach()))


def main():
    for mode in MODES:
        ad, base = build(mode)
        ids, cids, cmask = batch()
        before = snapshot(base)
        ad.train()
        logits = ad(ids, ctx_ids=cids, ctx_mask=cmask)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, AT.V),
                              ids[:, 1:].reshape(-1))
        opt = torch.optim.AdamW(trainable_params(ad), lr=1e-3)
        loss.backward()
        opt.step()
        gate("%s: base weights unchanged by step" % mode,
             changed(before) == 0, changed(before))

        # 3. determinism
        with torch.no_grad():
            a = ad(ids, ctx_ids=cids, ctx_mask=cmask)
            b = ad(ids, ctx_ids=cids, ctx_mask=cmask)
        gate("%s: deterministic" % mode, torch.equal(a, b),
             float((a - b).abs().max()))

        # 5. context sensitivity after the step
        with torch.no_grad():
            other = ad(ids, ctx_ids=cids.flip(0), ctx_mask=cmask.flip(0))
        gate("%s: context changes logits" % mode,
             float((a - other).abs().max()) > 1e-6,
             float((a - other).abs().max()))

        # 4. row isolation: row 0 alone equals row 0 inside the batch
        with torch.no_grad():
            one = ad(ids[:1], ctx_ids=cids[:1], ctx_mask=cmask[:1])
        diff = float((one[0] - a[0]).abs().max())
        gate("%s: row 0 isolated" % mode, diff < 1e-3, diff)

        # 1./2. checkpoint roundtrip and unique state
        sd = ad.state_dict()
        groups = {}
        for k, v in sd.items():
            groups.setdefault(v.data_ptr(), []).append(k)
        # the memory encoder deliberately reuses the decoder's byte embedding
        # (one alphabet), so that one tied pair is expected; anything else
        # under two keys would be a session checkpoint sharing state.
        tied = {"base.emb.weight", "enc.emb.weight"}
        dups = [ks for ks in groups.values()
                if len(ks) > 1 and not set(ks) <= tied]
        gate("%s: no unexpected shared tensor" % mode, not dups, dups)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ad.pt")
            torch.save(sd, path)
            ad2, _ = build(mode)
            ad2.load_state_dict(torch.load(path, map_location="cpu"))
        with torch.no_grad():
            c = ad2(ids, ctx_ids=cids, ctx_mask=cmask)
        gate("%s: checkpoint roundtrip" % mode,
             torch.equal(a, c), float((a - c).abs().max()))

    if FAILS:
        print("WI-RUNTIME-FAIL %d" % len(FAILS))
        return 1
    print("WI-RUNTIME-DONE 0 fail")
    return 0


if __name__ == "__main__":
    sys.exit(main())
