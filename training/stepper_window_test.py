"""Does the carried-key stepper still reproduce the forward at a wider window?

The stepper is what makes a stage's gate affordable. Re-prefilling the whole
prompt for every byte costs a forward over the window per byte, which measured
1,018-1,171 ms a row at a 128-byte window and 4,804-5,181 ms at 512; carried, a
byte costs one block pass. That is the difference between an hour and minutes at
2 KB, and between four hours and minutes at the 8 KB the ladder is aiming at.

The cost of a fast path is that it is a second implementation of the mask, so the
only thing worth asserting is that it is not a second answer. Two properties are
gated here, and both have already been wrong once:

  * the carry is wide enough for the window it is asked to serve. `keep_for` was
    written for exactly this, after a constant sized for 128 silently truncated
    any larger window - dropping keys the mask still expects and answering from a
    short past rather than failing. SlowStepper used to default to that constant
    and now defaults to `keep_for`, so the width is derived rather than inherited.
  * the bytes it proposes are the bytes the forward proposes, at 128 and at 512,
    compared per position and then as a greedy decode.

The 128-byte window is included because it is the served one: if the derived
width changed its arithmetic, the decoder would change answers at the window
production actually uses, which no stage result could justify.

Run under the deployment's interpreter, which is the one with torch. It needs the
base checkpoint, not a stage checkpoint, so that a stale run artifact cannot make
this suite pass or fail.
"""

import os
import sys
import time

try:
    import torch
except Exception:
    print("STEPPER-SKIP: no torch in this interpreter")
    raise SystemExit(0)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "model"))

from kvcache import KEEP, SlowStepper, keep_for  # noqa: E402
import train_intent as T  # noqa: E402

CKPT = os.environ.get("REBAR_BASE_CKPT",
                      "/data/ornith-byte/rebar8_v6_clean.pt")
FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def prompt_for(model, window):
    """A document tail and a question, the way an evaluation presents one."""
    text = ("invoice 41 total 18.20 served by dana\n" * 40)
    question = "what is on my shopping list"
    budget = max(1, window - len(question) - 1)
    ctx = (text[-budget:] if len(text) > budget else text) + "\n" + question
    return [T.EOT] + list(ctx.encode("utf-8")) + list(T.TOOL_PREFIX)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ck, _kw, _pidx = T.load_model(CKPT, dev)
    model.eval()

    # The served window must not move: keep_for is derived, and at 128 it has to
    # land on the constant that shipped, or the decoder changes answers in
    # production for the sake of a ladder that has not got there yet.
    gate("the derived carry at the served window is the shipped 200",
         keep_for(128, 64) == KEEP == 200, (keep_for(128, 64), KEEP))
    gate("a wider window derives a wider carry instead of inheriting 200",
         keep_for(512, 64) == 512 + 64 + 8, keep_for(512, 64))
    gate("and the stepper takes the derived width, not a default",
         SlowStepper(model, window=512).keep == keep_for(512, 64),
         SlowStepper(model, window=512).keep)

    # The join keeps a sink prefix, and keeps nothing else differently. The
    # cheap half of summarised carry: half of the reach problem is that the
    # oldest keys are deleted outright, and four initial tokens are enough to
    # restore the stability that deletion costs.
    import v6 as M
    k = torch.arange(1.0, 41.0).reshape(1, 1, 40, 1).expand(1, 2, 40, 3)
    g = torch.zeros(1, 2, 40, 3)
    old_k, old_v = M.keep_keys(k, g, 8, 0)
    gate("sink 0 reproduces the old truncation exactly",
         torch.equal(old_k, k[:, :, -8:]) and old_k.shape[2] == 8)
    sink_k, _ = M.keep_keys(k, g, 8, 3)
    gate("a sink keeps the first keys and the count stays at the window",
         sink_k.shape[2] == 8 and torch.equal(sink_k[:, :, :3], k[:, :, :3]),
         sink_k.shape)
    gate("and the rest are still the most recent, in order",
         torch.equal(sink_k[:, :, 3:], k[:, :, -5:]))
    tight_k, _ = M.keep_keys(k, g, 4, 99)
    gate("a sink wider than the window leaves one recent key",
         tight_k.shape[2] == 4 and torch.equal(tight_k[:, :, -1], k[:, :, -1]))
    short_k, _ = M.keep_keys(k[:, :, :5], g[:, :, :5], 8, 2)
    gate("a buffer already inside the window is untouched",
         short_k.shape[2] == 5)

    for window in (128, 512):
        model.window = window
        model.carry = window
        model.win_kv = window
        for blk in model.blocks:
            blk.window = window
        ids = torch.tensor([prompt_for(model, window)], device=dev)
        with torch.no_grad():
            want, _ = model(ids, ids_cpu=ids.cpu())
        st = SlowStepper(model, window=window)
        with torch.no_grad():
            got = st.chunk(ids)
        same = torch.equal(want[0].argmax(-1), got[0].argmax(-1))
        first = (-1 if same
                 else int((want[0].argmax(-1) != got[0].argmax(-1))
                          .nonzero().reshape(-1)[0]))
        gate("every position agrees with the forward at %d" % window,
             same, "first disagreement at %d" % first)
        gate("and the logits differ only by float noise at %d" % window,
             float((want[0] - got[0]).abs().max()) < 1e-3,
             float((want[0] - got[0]).abs().max()))

    # The two decoders are compared as bytes rather than as logits, because a
    # byte is what a stage is scored on.
    window = 512
    model.window = window
    model.carry = window
    model.win_kv = window
    for blk in model.blocks:
        blk.window = window
    ids = torch.tensor([prompt_for(model, window)], device=dev)
    steps = 12

    def repfill():
        out, cur = [], ids
        with torch.no_grad():
            lg, _ = model(cur, ids_cpu=cur.cpu())
            nxt = int(lg[0, -1].argmax())
            for _ in range(steps):
                if nxt in (T.EOT, 10) or nxt >= 256:
                    break
                out.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], device=dev)], 1)
                lg, _ = model(cur, ids_cpu=cur.cpu())
                nxt = int(lg[0, -1].argmax())
        return bytes(out)

    def carried():
        st = SlowStepper(model, window=window)
        out = []
        with torch.no_grad():
            lg = st.chunk(ids)
            nxt = int(lg[0, -1].argmax())
            for _ in range(steps):
                if nxt in (T.EOT, 10) or nxt >= 256:
                    break
                out.append(nxt)
                lg = st.byte(torch.tensor([[nxt]], device=dev))
                nxt = int(lg[0, -1].argmax())
        return bytes(out)

    t0 = time.time()
    slow = repfill()
    t_slow = time.time() - t0
    t0 = time.time()
    fast = carried()
    t_fast = time.time() - t0
    gate("the stepper decodes the same bytes", slow == fast,
         (slow[:30], fast[:30]))
    # A modest factor rather than the measured one: this runs beside training on
    # a shared GPU often enough that a tight bound would fail for contention.
    gate("and does it faster than re-prefilling", t_slow > 2 * max(t_fast, 1e-6),
         "%.2fs against %.2fs" % (t_slow, t_fast))
    print("  re-prefill %.2fs, carried %.2fs, %.1fx"
          % (t_slow, t_fast, t_slow / max(t_fast, 1e-9)))

    print("STEPPER-OK" if not FAILS else "STEPPER-FAILED %d" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
