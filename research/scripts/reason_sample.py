"""Rejection sampling (DeepSeek-R1 stage-3 analog) for the reasoning arm.

Sample k traces per composed/dependent/negation prompt from the SFT arm
at temperature, keep only samples whose canonical tail EXECUTES to the
same outcome as the gold canonical on a fresh seeded workspace (the
doorman is the verifiable reward), and emit them as fine-tuning rows
with the SAMPLED trace as target (self-distillation on verified
self-generated reasoning, STaR/RFT style).

Usage: python reason_sample.py [out.jsonl] [--k 4] [--temp 0.9]
Env: REASON_CKPT (default /tmp/reason_arm.pt)
"""
import json
import os
import random
import re
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "training"))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, os.path.join(ROOT, "organ"))
import torch  # noqa: F401  before model/ path inserts bite (compression)
from loader import load_arm
from constants import EOT

TOOL_PREFIX = b"\ntool> "
CKPT = os.environ.get("REASON_CKPT", "/tmp/reason_arm.pt")
SRC = "/tmp/reason_intent/train.jsonl"


def seeded_ctl(root):
    import intent_data as ID
    shutil.rmtree(root, ignore_errors=True)
    user = os.path.join(root, "users", "default")
    os.makedirs(user, exist_ok=True)
    for fn, recs in ID.SEED.items():
        json.dump(recs, open(os.path.join(user, fn), "w"))
    from rebartools.tool_ctl import ToolCtl
    return ToolCtl(user="default", data=root)


def signature(result):
    def recsig(r):
        rec = r.get("record") or {}
        keep = ("tool", "action", "item", "who", "title", "value",
                "amount", "bought", "date", "time")
        d = {k: r.get(k) or rec.get(k) for k in keep}
        return tuple(sorted((k, str(v)) for k, v in d.items() if v))
    sigs = [recsig(result)]
    for p in result.get("parts") or []:
        if isinstance(p, dict):
            sigs.append(recsig(p))
    return (result.get("status"), tuple(sorted(sigs)))


def outcome(ctl, text):
    try:
        r = ctl.handle(text)
        if r.get("status") == "pending_confirm":
            r = ctl.handle("confirm")
        return signature(r)
    except Exception:
        return None


def sample_traces(model, stepper_cls, text, k, temp, max_new=320):
    prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
    outs = []
    for _ in range(k):
        st = stepper_cls(model, window=int(getattr(model, "window", 128)))
        with torch.no_grad():
            logits = st.chunk(torch.tensor([prompt], dtype=torch.long))
            nxt_logits = logits[0, -1].float()
            out = []
            for _step in range(max_new):
                probs = torch.softmax(nxt_logits / temp, dim=-1)
                # never sample control bytes above the byte range
                probs[256:] = 0
                probs = probs / probs.sum()
                nxt = int(torch.multinomial(probs, 1))
                if nxt in (EOT, 10):
                    break
                out.append(nxt)
                lg = st.byte(torch.tensor([[nxt]], dtype=torch.long))
                nxt_logits = lg[0, -1].float()
        outs.append(bytes(out).decode("utf-8", "replace"))
    return outs


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/reason_rft.jsonl"
    k = int(os.environ.get("SAMPLE_K", "4"))
    temp = float(os.environ.get("SAMPLE_TEMP", "0.9"))
    model, _ck = load_arm(CKPT)
    from kvcache import SlowStepper

    rows = []
    for line in open(SRC):
        r = json.loads(line)
        if " >> " in r["target"] and ("step 1" in r["target"]
                                     or "exclude" in r["target"]):
            rows.append(r)
    rng = random.Random(99)
    rng.shuffle(rows)
    rows = rows[:int(os.environ.get("SAMPLE_N", "4100"))]
    print("prompts: %d (k=%d temp=%.2f)" % (len(rows), k, temp), flush=True)

    kept, no_yield = [], []
    t0 = time.time()
    for idx, row in enumerate(rows):
        gold_tail = row["target"].rsplit(" >> ", 1)[1].strip()
        gold_sig = outcome(seeded_ctl("/tmp/rebar_rft_verify"), gold_tail)
        if gold_sig is None:
            continue
        got = sample_traces(model, SlowStepper, row["text"], k, temp)
        hit = None
        for raw in got:
            if " >> " not in raw:
                continue
            tail = raw.rsplit(" >> ", 1)[1].strip()
            if outcome(seeded_ctl("/tmp/rebar_rft_verify"), tail) == gold_sig:
                hit = raw.strip()
                break
        if hit:
            kept.append({"text": row["text"], "target": hit})
        else:
            no_yield.append(row)
        if (idx + 1) % 200 == 0:
            print("  %d/%d kept %d no_yield %d (%.0fs)"
                  % (idx + 1, len(rows), len(kept), len(no_yield),
                     time.time() - t0), flush=True)
    with open(out_path, "w") as fh:
        for r in kept:
            fh.write(json.dumps(r) + "\n")
    with open("/tmp/reason_rft_noyield.jsonl", "w") as fh:
        for r in no_yield:
            fh.write(json.dumps(r) + "\n")
    print("kept %d / %d -> %s (%.0fs)"
          % (len(kept), len(rows), out_path, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
