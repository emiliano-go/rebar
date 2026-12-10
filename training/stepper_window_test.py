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


def _part1(S):
    S["dev"] = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S["model"], S["_ck"], S["_kw"], S["_pidx"] = T.load_model(CKPT, S["dev"])
    S["model"].eval()

    # The served window must not move: keep_for is derived, and at 128 it has to
    # land on the constant that shipped, or the decoder changes answers in
    # production for the sake of a ladder that has not got there yet.
    gate("the derived carry at the served window is the shipped 200",
         keep_for(128, 64) == KEEP == 200, (keep_for(128, 64), KEEP))
    gate("a wider window derives a wider carry instead of inheriting 200",
         keep_for(512, 64) == 512 + 64 + 8, keep_for(512, 64))
    gate("and the stepper takes the derived width, not a default",
         SlowStepper(S["model"], window=512).keep == keep_for(512, 64),
         SlowStepper(S["model"], window=512).keep)

    # The join keeps a sink prefix, and keeps nothing else differently. The
    # cheap half of summarised carry: half of the reach problem is that the
    # oldest keys are deleted outright, and four initial tokens are enough to
    # restore the stability that deletion costs.
    import v6 as M
    S["k"] = torch.arange(1.0, 41.0).reshape(1, 1, 40, 1).expand(1, 2, 40, 3)
    S["g"] = torch.zeros(1, 2, 40, 3)
    S["old_k"], S["old_v"] = M.keep_keys(S["k"], S["g"], 8, 0)
    gate("sink 0 reproduces the old truncation exactly",
         torch.equal(S["old_k"], S["k"][:, :, -8:]) and S["old_k"].shape[2] == 8)
    S["sink_k"], _ = M.keep_keys(S["k"], S["g"], 8, 3)
    gate("a sink keeps the first keys and the count stays at the window",
         S["sink_k"].shape[2] == 8 and torch.equal(S["sink_k"][:, :, :3], S["k"][:, :, :3]),
         S["sink_k"].shape)
    gate("and the rest are still the most recent, in order",
         torch.equal(S["sink_k"][:, :, 3:], S["k"][:, :, -5:]))
    S["tight_k"], _ = M.keep_keys(S["k"], S["g"], 4, 99)
    gate("a sink wider than the window leaves one recent key",
         S["tight_k"].shape[2] == 4 and torch.equal(S["tight_k"][:, :, -1], S["k"][:, :, -1]))
    S["short_k"], _ = M.keep_keys(S["k"][:, :, :5], S["g"][:, :, :5], 8, 2)
    gate("a buffer already inside the window is untouched",
         S["short_k"].shape[2] == 5)


    # Summarised carry. Compatibility first, because a default that moved the
    # arithmetic would move every number already published.
    gate("mem 0 is keep_keys bit for bit",
         all(torch.equal(S["x"], S["y"]) for S["x"], S["y"] in zip(
             M.compress_carry(S["k"], S["g"], 8, 2, 0, 2), M.keep_keys(S["k"], S["g"], 8, 2))))
    S["mem_k"], _ = M.compress_carry(S["k"], S["g"], 8, 0, 4, 2)
    gate("summaries ride beside the window rather than replacing it",
         S["mem_k"].shape[2] == 12 and torch.equal(S["mem_k"][:, :, -8:], S["k"][:, :, -8:]),
         S["mem_k"].shape)
    gate("and they are the means of the bytes that left it",
         [round(float(S["x"]), 3) for S["x"] in S["mem_k"][0, 0, :-8, 0]]
         == [25.5, 27.5, 29.5, 31.5],
         [float(S["x"]) for S["x"] in S["mem_k"][0, 0, :-8, 0]])
    S["odd"] = torch.arange(1.0, 10.0).reshape(1, 1, 9, 1)
    S["odd_k"], _ = M.compress_carry(S["odd"], S["odd"], 4, 0, 2, 4)
    gate("a short tail group averages what is there, not zeros",
         [round(float(S["x"]), 3) for S["x"] in S["odd_k"][0, 0, :-4, 0]] == [2.5, 5.0],
         [float(S["x"]) for S["x"] in S["odd_k"][0, 0, :-4, 0]])
    gate("rate 1 keeps the most recent evicted keys verbatim",
         torch.equal(M.compress_carry(S["odd"], S["odd"], 4, 0, 2, 1)[0][:, :, :-4],
                     S["odd"][:, :, 3:5]))
    S["wide_k"], _ = M.compress_carry(S["k"], S["g"], 4, 2, 3, 3)
    gate("the bank is sink, summaries, window, in that order",
         S["wide_k"].shape[2] == 7
         and torch.equal(S["wide_k"][:, :, :2], S["k"][:, :, :2])
         and torch.equal(S["wide_k"][:, :, -2:], S["k"][:, :, -2:]),
         S["wide_k"].shape)
    # What the join threw away, handed back instead of re-derived at the loss.
    S["box"] = []
    S["with_box"], _ = M.compress_carry(S["k"], S["g"], 8, 2, 4, 2, None, evicted=S["box"])
    S["plain"], _ = M.compress_carry(S["k"], S["g"], 8, 2, 4, 2)
    gate("asking for the evicted region does not change the carry",
         torch.equal(S["with_box"], S["plain"]))
    gate("and it is exactly the bytes the join dropped",
         len(S["box"]) == 1 and S["box"][0][0].shape[2] == S["k"].shape[2] - 8
         and torch.equal(S["box"][0][0][:, :, 0], S["k"][:, :, 2]),
         S["box"][0][0].shape if S["box"] else "empty")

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
             M.compress_carry(S["odd"][:, :, :3], S["odd"][:, :, :3], 4, 0, 2, 4)[0],
             S["odd"][:, :, :3]))

    try:
        S["model"].summary_tiles = 4
        SlowStepper(S["model"], window=128)
        S["refused"] = ""
    except NotImplementedError as why:
        S["refused"] = str(why)
    finally:
        S["model"].summary_tiles = 0
    gate("the stepper refuses a model whose join it does not reproduce",
         "summary_tiles" in S["refused"] and "repfill" in S["refused"], S["refused"][:60])

    # The learned compressor, and the loss that can only exist because it has
    # parameters. Mean pooling is the control: a loss over pooled summaries moves
    # nothing, which would read as the idea failing rather than the default doing.
    S["scg"] = M.SummaryConv(3, 2)
    gate("a conv summarises a group of rate positions into one slot",
         S["scg"](torch.zeros(1, 2, 8, 3)).shape[2] == 4
         and S["scg"](torch.zeros(1, 2, 7, 3)).shape[2] == 3,
         S["scg"](torch.zeros(1, 2, 7, 3)).shape)
    S["pool_k"], _ = M.compress_carry(S["k"], S["g"], 8, 0, 16, 2)
    S["conv_k"], _ = M.compress_carry(S["k"], S["g"], 8, 0, 16, 2, M.SummaryConv(3, 2))
    gate("and the join takes it in the same place as the mean",
         S["conv_k"].shape[2] == S["pool_k"].shape[2] == 24
         and not torch.equal(S["conv_k"][:, :, :-8], S["pool_k"][:, :, :-8]),
         (S["conv_k"].shape, S["pool_k"].shape))
    S["odd_c"], _ = M.compress_carry(S["odd"], S["odd"], 4, 0, 2, 4, M.SummaryConv(1, 4))
    gate("a conv drops a short tail rather than inventing a group",
         S["odd_c"].shape[2] == 5, S["odd_c"].shape)

    S["ev"] = torch.randn(1, 2, 16, 3, requires_grad=True)
    S["scs"] = M.SummaryConv(3, 2)
    M.recon_loss(S["ev"], S["ev"], S["scs"](S["ev"].detach()), S["scs"](S["ev"].detach())).backward()
    gate("a stopped copy keeps the compression loss out of the trunk",
         S["ev"].grad is None)
    gate("and the compressor itself is trained by it",
         any(S["q"].grad is not None and float(S["q"].grad.abs().sum()) > 0
             for S["q"] in S["scs"].parameters()))
    S["ev2"] = torch.randn(1, 2, 16, 3, requires_grad=True)
    S["sc2"] = M.SummaryConv(3, 2)
    M.recon_loss(S["ev2"], S["ev2"], S["sc2"](S["ev2"]), S["sc2"](S["ev2"])).backward()
    gate("an unstopped copy leaks, which is why the wiring detaches",
         S["ev2"].grad is not None)
    S["perfect"] = torch.randn(1, 2, 12, 3)
    gate("reading the evicted keys themselves costs nothing",
         float(M.recon_loss(S["perfect"], S["perfect"], S["perfect"], S["perfect"])) < 1e-6)
    gate("no summaries is a zero, not a crash",
         float(M.recon_loss(S["perfect"], S["perfect"], S["perfect"][:, :, :0],
                            S["perfect"][:, :, :0])) == 0.0)
    return None


def _part2(S):
    for S["window"] in (128, 512):
        S["model"].window = S["window"]
        S["model"].carry = S["window"]
        S["model"].win_kv = S["window"]
        for S["blk"] in S["model"].blocks:
            S["blk"].window = S["window"]
        S["ids"] = torch.tensor([prompt_for(S["model"], S["window"])], device=S["dev"])
        with torch.no_grad():
            S["want"], _ = S["model"](S["ids"], ids_cpu=S["ids"].cpu())
        st = SlowStepper(S["model"], window=S["window"])
        with torch.no_grad():
            S["got"] = st.chunk(S["ids"])
        S["same"] = torch.equal(S["want"][0].argmax(-1), S["got"][0].argmax(-1))
        S["first"] = (-1 if S["same"]
                 else int((S["want"][0].argmax(-1) != S["got"][0].argmax(-1))
                          .nonzero().reshape(-1)[0]))
        gate("every position agrees with the forward at %d" % S["window"],
             S["same"], "first disagreement at %d" % S["first"])
        gate("and the logits differ only by float noise at %d" % S["window"],
             float((S["want"][0] - S["got"][0]).abs().max()) < 1e-3,
             float((S["want"][0] - S["got"][0]).abs().max()))

    # The two decoders are compared as bytes rather than as logits, because a
    # byte is what a stage is scored on.
    S["window"] = 512
    S["model"].window = S["window"]
    S["model"].carry = S["window"]
    S["model"].win_kv = S["window"]
    for S["blk"] in S["model"].blocks:
        S["blk"].window = S["window"]
    S["ids"] = torch.tensor([prompt_for(S["model"], S["window"])], device=S["dev"])
    S["steps"] = 12

    def repfill():
        out, cur = [], S["ids"]
        with torch.no_grad():
            lg, _ = S["model"](cur, ids_cpu=cur.cpu())
            nxt = int(lg[0, -1].argmax())
            for _ in range(S["steps"]):
                if nxt in (T.EOT, 10) or nxt >= 256:
                    break
                out.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], device=S["dev"])], 1)
                lg, _ = S["model"](cur, ids_cpu=cur.cpu())
                nxt = int(lg[0, -1].argmax())
        return bytes(out)

    def carried():
        st = SlowStepper(S["model"], window=S["window"])
        out = []
        with torch.no_grad():
            lg = st.chunk(S["ids"])
            nxt = int(lg[0, -1].argmax())
            for _ in range(S["steps"]):
                if nxt in (T.EOT, 10) or nxt >= 256:
                    break
                out.append(nxt)
                lg = st.byte(torch.tensor([[nxt]], device=S["dev"]))
                nxt = int(lg[0, -1].argmax())
        return bytes(out)

    S["t0"] = time.time()
    S["slow"] = repfill()
    S["t_slow"] = time.time() - S["t0"]
    S["t0"] = time.time()
    S["fast"] = carried()
    S["t_fast"] = time.time() - S["t0"]
    gate("the stepper decodes the same bytes", S["slow"] == S["fast"],
         (S["slow"][:30], S["fast"][:30]))
    # A modest factor rather than the measured one: this runs beside training on
    # a shared GPU often enough that a tight bound would fail for contention.
    gate("and does it faster than re-prefilling", S["t_slow"] > 2 * max(S["t_fast"], 1e-6),
         "%.2fs against %.2fs" % (S["t_slow"], S["t_fast"]))
    print("  re-prefill %.2fs, carried %.2fs, %.1fx"
          % (S["t_slow"], S["t_fast"], S["t_slow"] / max(S["t_fast"], 1e-9)))

    print("STEPPER-OK" if not FAILS else "STEPPER-FAILED %d" % len(FAILS))
    return 1 if FAILS else 0
    return None



def main():
    S = {}
    r = _part1(S)
    if r is not None:
        return r
    r = _part2(S)
    if r is not None:
        return r
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
