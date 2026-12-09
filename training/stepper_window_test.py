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


    # Summarised carry. Compatibility first, because a default that moved the
    # arithmetic would move every number already published.
    gate("mem 0 is keep_keys bit for bit",
         all(torch.equal(x, y) for x, y in zip(
             M.compress_carry(k, g, 8, 2, 0, 2), M.keep_keys(k, g, 8, 2))))
    mem_k, _ = M.compress_carry(k, g, 8, 0, 4, 2)
    gate("summaries ride beside the window rather than replacing it",
         mem_k.shape[2] == 12 and torch.equal(mem_k[:, :, -8:], k[:, :, -8:]),
         mem_k.shape)
    gate("and they are the means of the bytes that left it",
         [round(float(x), 3) for x in mem_k[0, 0, :-8, 0]]
         == [25.5, 27.5, 29.5, 31.5],
         [float(x) for x in mem_k[0, 0, :-8, 0]])
    odd = torch.arange(1.0, 10.0).reshape(1, 1, 9, 1)
    odd_k, _ = M.compress_carry(odd, odd, 4, 0, 2, 4)
    gate("a short tail group averages what is there, not zeros",
         [round(float(x), 3) for x in odd_k[0, 0, :-4, 0]] == [2.5, 5.0],
         [float(x) for x in odd_k[0, 0, :-4, 0]])
    gate("rate 1 keeps the most recent evicted keys verbatim",
         torch.equal(M.compress_carry(odd, odd, 4, 0, 2, 1)[0][:, :, :-4],
                     odd[:, :, 3:5]))
    wide_k, _ = M.compress_carry(k, g, 4, 2, 3, 3)
    gate("the bank is sink, summaries, window, in that order",
         wide_k.shape[2] == 7
         and torch.equal(wide_k[:, :, :2], k[:, :, :2])
         and torch.equal(wide_k[:, :, -2:], k[:, :, -2:]),
         wide_k.shape)
    # What the join threw away, handed back instead of re-derived at the loss.
    box = []
    with_box, _ = M.compress_carry(k, g, 8, 2, 4, 2, None, evicted=box)
    plain, _ = M.compress_carry(k, g, 8, 2, 4, 2)
    gate("asking for the evicted region does not change the carry",
         torch.equal(with_box, plain))
    gate("and it is exactly the bytes the join dropped",
         len(box) == 1 and box[0][0].shape[2] == k.shape[2] - 8
         and torch.equal(box[0][0][:, :, 0], k[:, :, 2]),
         box[0][0].shape if box else "empty")

    # The term a step adds. None rather than zero is what keeps a run that never
    # asked for one identical to every run before it.
    gate("no weight means no term at all, not a term of zero",
         M.recon_term(0.0, [torch.ones(())]) is None
         and M.recon_term(1.0, []) is None)
    gate("the term is the mean of the parts, times the weight",
         abs(float(M.recon_term(2.0, [torch.ones(()), torch.full((), 3.0)]))
             - 4.0) < 1e-6)

    gate("a buffer inside the window is not compressed at all",
         torch.equal(
             M.compress_carry(odd[:, :, :3], odd[:, :, :3], 4, 0, 2, 4)[0],
             odd[:, :, :3]))

    try:
        model.summary_tiles = 4
        SlowStepper(model, window=128)
        refused = ""
    except NotImplementedError as why:
        refused = str(why)
    finally:
        model.summary_tiles = 0
    gate("the stepper refuses a model whose join it does not reproduce",
         "summary_tiles" in refused and "repfill" in refused, refused[:60])

    # The learned compressor, and the loss that can only exist because it has
    # parameters. Mean pooling is the control: a loss over pooled summaries moves
    # nothing, which would read as the idea failing rather than the default doing.
    scg = M.SummaryConv(3, 2)
    gate("a conv summarises a group of rate positions into one slot",
         scg(torch.zeros(1, 2, 8, 3)).shape[2] == 4
         and scg(torch.zeros(1, 2, 7, 3)).shape[2] == 3,
         scg(torch.zeros(1, 2, 7, 3)).shape)
    pool_k, _ = M.compress_carry(k, g, 8, 0, 16, 2)
    conv_k, _ = M.compress_carry(k, g, 8, 0, 16, 2, M.SummaryConv(3, 2))
    gate("and the join takes it in the same place as the mean",
         conv_k.shape[2] == pool_k.shape[2] == 24
         and not torch.equal(conv_k[:, :, :-8], pool_k[:, :, :-8]),
         (conv_k.shape, pool_k.shape))
    odd_c, _ = M.compress_carry(odd, odd, 4, 0, 2, 4, M.SummaryConv(1, 4))
    gate("a conv drops a short tail rather than inventing a group",
         odd_c.shape[2] == 5, odd_c.shape)

    ev = torch.randn(1, 2, 16, 3, requires_grad=True)
    scs = M.SummaryConv(3, 2)
    M.recon_loss(ev, ev, scs(ev.detach()), scs(ev.detach())).backward()
    gate("a stopped copy keeps the compression loss out of the trunk",
         ev.grad is None)
    gate("and the compressor itself is trained by it",
         any(q.grad is not None and float(q.grad.abs().sum()) > 0
             for q in scs.parameters()))
    ev2 = torch.randn(1, 2, 16, 3, requires_grad=True)
    sc2 = M.SummaryConv(3, 2)
    M.recon_loss(ev2, ev2, sc2(ev2), sc2(ev2)).backward()
    gate("an unstopped copy leaks, which is why the wiring detaches",
         ev2.grad is not None)
    perfect = torch.randn(1, 2, 12, 3)
    gate("reading the evicted keys themselves costs nothing",
         float(M.recon_loss(perfect, perfect, perfect, perfect)) < 1e-6)
    gate("no summaries is a zero, not a crash",
         float(M.recon_loss(perfect, perfect, perfect[:, :, :0],
                            perfect[:, :, :0])) == 0.0)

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
