"""Measure the verify-cost ratio V(k)/V(1) of the decode stepper on the arm.

The speedup ceiling of any speculative decoder is E[emitted per round] divided
by V(verify width)/V(1). This prints that ratio in CPU time (process time, so a
loaded machine does not turn into a fake result), for the torch SlowStepper
the CopySpec run uses.

    TMPDIR=/data/agent-work/tmp .venv/bin/python \
        research/testing/super-transformers/copyspec/cost_probe.py
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REBAR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
for p in (REBAR, os.path.join(REBAR, "training"), os.path.join(REBAR, "tool_system")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

import intent_core  # noqa: E402
from model.kvcache import SlowStepper  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
PROMPT = [256] + list(b"add milk to my shopping list and then some more text") * 2


def measure(model, k, repeats=3):
    ids = torch.tensor([[65] * k])
    one = torch.tensor([[65]])
    calls = total = 0
    for _ in range(repeats):
        st = SlowStepper(model, window=128, band=64)
        st.chunk(torch.tensor([PROMPT]))
        while st.t % st.tile:
            st.byte(one)
        n = st.tile // k
        t = time.process_time()
        for _ in range(n):
            st.byte(ids)
        total += time.process_time() - t
        calls += n
    return total / calls * 1e3


def main():
    torch.set_num_threads(int(os.environ.get("REBAR_EVAL_THREADS", "1") or 1))
    model, _ck, _kw, _pidx = intent_core.load_model(
        CKPT, "cpu", pointer_head=None, copy_ngram=None)
    model.eval()
    with torch.no_grad():
        v = {k: measure(model, k) for k in (1, 2, 4)}
    for k, ms in v.items():
        print("V%d %.2f ms  ratio %.3f" % (k, ms, ms / v[1]))


if __name__ == "__main__":
    main()
