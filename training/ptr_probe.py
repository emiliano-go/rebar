"""First-value-byte probe for pointer checkpoints (teacher-forced).

Scores, per family, how often the model's stitched distribution puts
the correct byte first at the first value position, and whether the
whole value follows teacher-forced. This is the cheap upper bound the
full greedy curve is judged against: if TF first-byte reads but greedy
doesn't, the failure is sequential advance / template corruption, not
matching. Usage:

  python training/ptr_probe.py <ckpt> <rows.jsonl> [n] [--window 8192]

Rows are long-corpus rows ({text, question, target, family, values});
the value span comes from `values` via intent_build.value_mask.
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "model"))

import torch  # noqa: E402
from train_intent import load_model  # noqa: E402
from intent_build import long_example, TOOL_PREFIX  # noqa: E402


def main():
    # Positional arguments stay [ckpt rows n window]; --prompt-mask restricts
    # the pointer's source keys to the prompt region so a checkpoint trained
    # that way is probed the way it was trained.
    positional = [x for x in sys.argv[1:] if not x.startswith("--")]
    prompt_mask = "--prompt-mask" in sys.argv
    ckpt = positional[0]
    rows_path = positional[1]
    n = int(positional[2]) if len(positional) > 2 else 24
    window = int(positional[3]) if len(positional) > 3 else 8192
    seq = window + 256
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arm_kw = torch.load(ckpt, map_location="cpu", weights_only=True).get("arm_kw") or {}
    m, ck, kw, _ = load_model(ckpt, dev,
                              pointer_head=int(arm_kw.get("pointer_head") or 0))
    m.ptr_variant = str(arm_kw.get("ptr_variant") or "")
    m.window = window
    m.win_kv = window
    m.tile = 512
    for b in m.blocks:
        b.window = window
    m.eval()
    rows = [json.loads(l_) for l_ in open(rows_path)][:n]
    stats = {}
    with torch.no_grad():
        for r in rows:
            ex = long_example(r, seq, random.Random(1), window=window,
                              value_only=True)
            if ex is None:
                continue
            ids, mask, _aux = ex
            ids_t = torch.tensor([ids], device=dev)
            if prompt_mask:
                pre = list(TOOL_PREFIX)
                j = next(i for i in range(len(ids) - len(pre))
                         if ids[i:i + len(pre)] == pre)
                m.ptr_key_mask = (torch.arange(len(ids), device=dev)
                                  < (j + len(pre)))
            else:
                m.ptr_key_mask = None
            logits, _ = m(ids_t)
            pred = logits[0, :-1].argmax(-1).cpu().tolist()
            tgt = ids[1:]
            mlen = min(len(mask), len(tgt))
            idx = [i for i in range(mlen) if mask[i]]
            if not idx:
                continue
            fam = r.get("family", "?")
            s = stats.setdefault(fam, [0, 0, 0])
            s[0] += 1
            s[1] += 1 if all(pred[i] == tgt[i] for i in idx) else 0
            s[2] += 1 if pred[idx[0]] == tgt[idx[0]] else 0
    for fam in sorted(stats):
        nn, exact, first = stats[fam]
        print("%-12s exact %d/%d first-byte %d/%d" % (fam, exact, nn, first, nn))
    tot = sum(s[0] for s in stats.values())
    print("TOTAL exact %d/%d first %d/%d" % (
        sum(s[1] for s in stats.values()), tot,
        sum(s[2] for s in stats.values()), tot))


if __name__ == "__main__":
    main()
