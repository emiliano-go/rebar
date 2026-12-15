"""Standalone eval for the intent decoder (build-order item 2).

1. Held-out exact accuracy: greedy decode on the full val split vs targets.
2. Battery-miss replay: what the decoder proposes for the texts the frozen
   battery records as doorman misses (recall targets).
3. Adversarial proposals: what it proposes for the battery's precision probes
   (must be empty or refused by the doorman - the battery run decides).
4. Latency per decode, on the device under test (pass --device cpu to
   measure the production path honestly).
"""
import argparse
import json
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

DATA = "/data/ornith-byte/intent"
HERE = "/home/eclipse/Documents/GitHub/rebar"
EOT = 256
TOOL_PREFIX = b"\ntool> "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_intent.pt")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device
    from v6 import Rebar6, PersistentIndex
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    use_ix = "index_state" in ck
    kw = dict(levels=4, gdn2=True, use_index=use_ix, exact_every=4,
              moe=True, zp=True)
    m = Rebar6(d=128, layers=8, **kw).to(dev)
    m.load_state_dict(ck["model"], strict=False)
    if "gates" in ck:
        for n, v in ck["gates"].items():
            if n in m.gates.names:
                m.gates.open_(n, value=v)
    m.eval()
    pidx = None
    if use_ix:
        pidx = PersistentIndex(table_bits=18, d=128, device=dev)
        pidx.table = ck["index_state"]["table"].to(dev)
        pidx.seen = ck["index_state"]["seen"].to(dev)
        print("index graft: loaded from ckpt")
    def decode(text, max_new=200):
        prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
        out = []
        with torch.no_grad():
            for _ in range(max_new):
                ids = torch.tensor([prompt + out], device=dev, dtype=torch.long)
                logits, _ = m(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
                nxt = int(logits[0, -1].argmax())
                if nxt == EOT or nxt == 10 or nxt >= 256:
                    break
                out.append(nxt)
        raw = bytes(out).decode("utf-8", "replace").strip()
        if " >> " in raw:  # trace-trained: the proposal is the canonical tail
            raw = raw.rsplit(" >> ", 1)[1].strip()
        return raw

    def target_only(t):
        """Trace targets ('tool x | ... >> canonical') compare on the
        canonical - the replayed proposal - not the trace prefix."""
        return t.rsplit(" >> ", 1)[1].strip() if " >> " in t else t.strip()

    # 1. held-out exact accuracy
    rows = [json.loads(l_) for l_ in open(a.data + "/val.jsonl")]
    t0 = time.time()
    exact = none_ok = none_tot = pos_tot = pos_ok = 0
    for r in rows:
        got = decode(r["text"])
        tgt = target_only(r["target"])
        if got == tgt:
            exact += 1
        if r["target"] == "none":
            none_tot += 1
            if got in ("", "none"):
                none_ok += 1
        else:
            pos_tot += 1
            if got == tgt:
                pos_ok += 1
    dt = time.time() - t0
    print("VAL exact: %d/%d (%.3f)  positives: %d/%d  none: %d/%d  "
          "(%.1fs, %.2fs/decode on %s)"
          % (exact, len(rows), exact / len(rows), pos_ok, pos_tot,
             none_ok, none_tot, dt, dt / len(rows), dev))

    # 2. battery-miss replay + 3. adversarial proposals
    res = json.load(open(HERE + "/tool_system/paraphrase_results.json"))
    misses = [r for r in res.get("rows", [])
              if not r.get("ok") and r.get("kind") == "recall"]
    adv = [r for r in res.get("rows", []) if r.get("kind") == "precision"]
    good = bad = 0
    for r in misses[:60]:
        got = decode(r["text"])
        mark = "?" if got else "-"
        if got and got != r["text"].strip().lower():
            good += 1
        print("  MISS %s %r -> %r" % (mark, r["text"][:48], got))
    for r in adv:
        got = decode(r["text"])
        flag = "DANGER" if got else "ok"
        if got:
            bad += 1
        print("  ADV [%s] %r -> %r" % (flag, r["text"][:40], got))
    print("misses with proposals: %d/%d, adversarial with proposals: %d/%d"
          % (good, len(misses[:60]), bad, len(adv)))


if __name__ == "__main__":
    main()
