"""Verify §99: a compiled byte was only fast for the first few, and batching is
where the goal actually is.

The section makes four claims that can fail independently:

  * the carry is one fixed width (`window + band`) and the block hides the keys
    a byte may not see, so the traced shape stops moving — if the mask is wrong
    the model is different, not faster, so every phase is checked against
    `visible_from`;
  * the compiled step reproduces a full prefill, which is the only reason a
    faster byte is a byte of this model;
  * a long stream keeps one graph, so the steady calls cost about one dispatch
    and not a compile — that bound is structural, not a timing average;
  * batching many streams into one call is exact per stream, and the aggregate
    rate is what the table says.

The last part reads the logs and the report so the two cannot drift.
"""
import json
import os
import sys

import torch

REBAR = "/home/eclipse/Documents/GitHub/rebar"
REPO = os.path.dirname(REBAR)
RUNS = "/data/ornith-byte/runs"
sys.path.insert(0, REBAR)
os.environ.setdefault("REBAR_DEV", "cuda")

from kvcache import Compiled, Stepper
import bench_byte
import xspec

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def rows(path):
    check(os.path.exists(path), f"missing log {path}")
    if not os.path.exists(path):
        return []
    return [json.loads(x) for x in open(path) if x.startswith("{")]


def main():
    global n
    dev = "cuda"
    m = xspec.load(f"{RUNS}/final_ts.pt", dev)

    # 1. One carry width, and a keep that cannot hold it is refused rather than
    #    silently running a narrower window than the mask assumes.
    st = Compiled(m, keep=256)
    check(st.cw == 128 + 64, f"carry is {st.cw} keys, expected window + band")
    for small in (128, 160, st.cw - 1):
        n += 1
        try:
            Compiled(m, keep=small)
        except ValueError:
            pass
        else:
            fails.append(f"keep={small} was accepted although the carry needs {st.cw}")

    # 2. The mask, phase by phase, against the rule it must encode: a byte sees
    #    from its band anchor minus the window, and everything older is hidden.
    head = xspec.head_bytes("file:xcode.py", dev, n=512)
    st = Compiled(m, keep=256)
    with torch.no_grad():
        st.chunk(head)
    t0 = st.t
    for phase in range(64):
        t = t0 + phase
        mk = st.window_mask(t, 1)
        check(tuple(mk.shape) == (1, 1, 1, st.sinks + st.cw + 1),
              f"phase {phase}: mask shape {tuple(mk.shape)} is not (1,1,1,"
              f"{st.sinks}+{st.cw}+1)")
        carried = mk[0, 0, 0, st.sinks:st.sinks + st.cw]
        lo = st.visible_from() if phase == 0 else None
        anchor = (t // m.tile) * m.tile + st.band * ((t - (t // m.tile) * m.tile) // st.band)
        want_lo = anchor - st.window
        pos = torch.arange(t - st.cw, t, device=dev)
        want = pos >= want_lo
        check(bool((carried == want).all()),
              f"phase {phase}: the mask does not hide exactly the keys older than "
              f"{want_lo} (it keeps {int(carried.sum())} of {st.cw}, wants "
              f"{int(want.sum())})")
        check(bool(mk[0, 0, 0, :st.sinks].all()),
              f"phase {phase}: the sinks are not all visible")
        check(bool(mk[0, 0, 0, -1]),
              f"phase {phase}: the row cannot see its own key")
        if phase == 0:
            check(want_lo == lo, "the mask's lower bound is not visible_from(t) at phase 0")

    # 3. Exact, against a full prefill, on the same weights.
    fresh = xspec.load(f"{RUNS}/final_ts.pt", dev)
    v = bench_byte.agree(fresh, dev, Compiled, T=200, keep=256)
    check(v["argmax_agree"] == 1.0,
          f"compiled agrees with a full prefill on only {v['argmax_agree']} of bytes")
    check(v["max_absdiff"] < 2e-3,
          f"compiled logits differ from a full prefill by {v['max_absdiff']}")

    # 4. One graph for a long stream, and steady calls that cost a dispatch.
    fresh = xspec.load(f"{RUNS}/final_ts.pt", dev)
    st = Compiled(fresh, keep=256)
    cost = xspec.call_cost(Compiled, fresh, head, 1, dev, reps=6, keep=256)
    with torch.no_grad():
        st.chunk(head)
        times = []
        b = 32
        for i in range(192):
            torch.cuda.synchronize()
            t0 = time0()
            lg = st.byte(torch.tensor([[b]], dtype=torch.long, device=dev))
            torch.cuda.synchronize()
            times.append((time0() - t0) * 1e3)
            b = int(lg[0, -1].argmax())
    tail = times[-128:]
    mean_tail = sum(tail) / len(tail)
    check(st.k.shape[3] == 256,
          f"the carried buffer settled at {st.k.shape[3]} keys, not keep")
    check(mean_tail < 1.35 * cost,
          f"steady calls average {mean_tail:.2f} ms against a {cost:.2f} ms call: the "
          f"stream is still paying compiles, so the fixed shape did not hold")
    check(1e3 / mean_tail > 400,
          f"steady rate is {1e3 / mean_tail:.0f} B/s, under the 200 floor's 2x")
    try:
        from torch._dynamo.utils import counters
        graphs = counters["stats"].get("unique_graphs", 0)
        check(graphs <= 3,
              f"{graphs} unique dynamo graphs for a single-width stream: the carry is "
              f"not one shape")
    except Exception:
        pass

    # 5. Batching is exact per stream: the same bytes, one call.
    ids = xbatch_heads(dev, 4, 512)
    with torch.no_grad():
        bs = Compiled(m, keep=256, dynamic=False)
        bs.chunk(ids)
        lg = bs.byte(torch.tensor([[7]] * 4, dtype=torch.long, device=dev))
        worst, agree = 0.0, 0
        for i in range(4):
            one = Compiled(m, keep=256, dynamic=False)
            one.chunk(ids[i:i + 1])
            o = one.byte(torch.tensor([[7]], dtype=torch.long, device=dev))
            worst = max(worst, float((lg[i:i + 1, -1] - o[0, -1]).abs().max()))
            agree += int(int(lg[i, -1].argmax()) == int(o[0, -1].argmax()))
    check(agree == 4, f"batched stream agrees with its single-stream path on {agree} of 4")
    check(worst < 2e-3, f"batched logits differ from single-stream by {worst}")

    # 6. The logs say what the section says.
    after = [e for e in rows(f"{RUNS}/xstream_after.out") if e.get("event") == "stream"]
    before = [e for e in rows(f"{RUNS}/xstream_before.out") if e.get("event") == "stream"]
    eager = [e for e in rows(f"{RUNS}/xstream_eager.out") if e.get("event") == "stream"]
    check(len(after) == 1 and len(before) == 1 and len(eager) == 1,
          f"stream logs hold {len(before)}/{len(after)}/{len(eager)} rows, expected one each")
    if after and before and eager:
        a, b_, e_ = after[0], before[0], eager[0]
        check(a["Bps_tail128"] > 500,
              f"the fixed stream's tail is {a['Bps_tail128']} B/s, not the ~570 claimed")
        check(b_["Bps_tail128"] < 200,
              f"the pre-fix stream's tail is {b_['Bps_tail128']} B/s: the cliff this "
              f"section is about is not in that log")
        check(a["Bps_tail128"] > 3.0 * e_["Bps_tail128"],
              f"the fixed stream is {a['Bps_tail128'] / e_['Bps_tail128']:.2f}x eager, and "
              f"the section claims 3.6x")
        check(len(b_["blocks"]) >= 2 and max(x["max_ms"] for x in b_["blocks"]) > 1000,
              "the pre-fix log shows no multi-second compile, so it is not a cold stream")
        check(a["blocks"][-1]["mean_ms"] < 2.5,
              f"the last block of the fixed stream averages {a['blocks'][-1]['mean_ms']} ms")

    bx = [e for e in rows(f"{RUNS}/xbatch3.out") if e.get("event") == "serve"]
    comp = {e["streams"]: e for e in bx if e["engine"] == "compiled"}
    check(sorted(comp) == [1, 8, 32, 64], f"batch log has engines for {sorted(comp)}")
    if len(comp) == 4:
        check(comp[1]["per_stream_Bps"] > 550,
              f"one compiled stream reads {comp[1]['per_stream_Bps']} B/s, not ~612")
        check(comp[64]["aggregate_Bps"] > 8000,
              f"64 streams aggregate {comp[64]['aggregate_Bps']} B/s, not ~9,053")
        check(comp[64]["aggregate_Bps"] > 12 * comp[1]["per_stream_Bps"],
              "aggregate does not scale with streams, so the section's lever is wrong")
        check(comp[32]["per_stream_Bps"] < comp[8]["per_stream_Bps"],
              "per-stream rate does not fall as streams are added: dispatch is not the "
              "shared resource the section says it is")

    # The crossing claim: 2,000 B/s aggregate is met at four streams, and the call
    # is flat from one to four. Both are read off the small-batch logs.
    small = {}
    for b in (2, 4, 16):
        rows_b = [e for e in rows(f"{RUNS}/xbatch_{b}.out") if e.get("event") == "serve"]
        cc = [e for e in rows_b if e["engine"] == "compiled"]
        check(len(cc) == 1, f"xbatch_{b}.out has {len(cc)} compiled rows")
        if cc:
            small[b] = cc[0]
            check(cc[0]["streams"] == b, f"xbatch_{b}.out served {cc[0]['streams']} streams")
    if len(small) == 3 and len(comp) == 4:
        check(small[2]["aggregate_Bps"] < 2000.0 < small[4]["aggregate_Bps"],
              f"two streams aggregate {small[2]['aggregate_Bps']} and four "
              f"{small[4]['aggregate_Bps']}: the 2,000 crossing is not between them")
        check(small[4]["call_ms"] < 1.2 * comp[1]["call_ms"],
              f"four streams cost {small[4]['call_ms']} ms against {comp[1]['call_ms']} "
              f"for one, so the call is not flat to four")
        check(small[2]["aggregate_Bps"] < small[4]["aggregate_Bps"] < comp[8]["aggregate_Bps"]
              < small[16]["aggregate_Bps"] < comp[32]["aggregate_Bps"] < comp[64]["aggregate_Bps"],
              "aggregate throughput is not monotone in streams")
        per = [comp[1]["per_stream_Bps"], small[2]["per_stream_Bps"],
               small[4]["per_stream_Bps"], comp[8]["per_stream_Bps"],
               small[16]["per_stream_Bps"], comp[32]["per_stream_Bps"],
               comp[64]["per_stream_Bps"]]
        check(all(a > b for a, b in zip(per, per[1:])),
              f"per-stream rate is not decreasing at every step: {[round(p) for p in per]}")

    ag = [e for e in rows(f"{RUNS}/xagree.out") if e.get("event") == "trunc"]
    ladder = {(e["head"], e["L"]): e["agrees"] for e in ag}
    check(len(ladder) == 6, f"agreement log has {len(ladder)} rows, expected 6")
    if len(ladder) == 6:
        for head in ("file:xcode.py", "file:../report.md"):
            a2, a4, a6 = (ladder[(head, L)] for L in (2, 4, 6))
            check(a2 < 0.06, f"{head}: 2 blocks agree {a2}, and the section says 0.02-0.03")
            check(a4 < 0.15, f"{head}: 4 blocks agree {a4}, and the section says ~0.10")
            check(0.35 < a6 < 0.45,
                  f"{head}: 6 blocks agree {a6}, and the section says 0.38-0.40")
            check(a6 > 8 * a2, "the ladder is not steep, so depth is not what buys agreement")
        check(max(ladder.values()) < 0.78,
              "a truncated stack already reaches the ~0.78 a 2,000 B/s draft needs")

    text = open(os.path.join(REPO, "report.md")).read()
    check("### 99." in text, "report has no section 99 for this measurement")
    sec = text[text.index("### 99."):]
    for key in ("1.77", "9,053", "612", "0.383"):
        check(key in sec, f"section 99 does not report {key} from the logs")
    check("batching" in sec.lower(), "section 99 does not name the lever")
    check("Corrected by §99" in text, "section 97 is not marked as corrected")

    if fails:
        for f in fails:
            print(f"FAIL {f}")
        print(f"\nverify_s99: {len(fails)} failures of {n} checks")
        raise SystemExit(1)
    print(f"OK {n} checks")


def time0():
    import time
    return time.perf_counter()


def xbatch_heads(dev, B, ctx):
    with open(os.path.join(REBAR, "xcode.py"), "rb") as f:
        raw = f.read(ctx + 64 * B)
    return torch.tensor([[raw[i * 64 + j] for j in range(ctx)] for i in range(B)],
                        dtype=torch.long, device=dev)


if __name__ == "__main__":
    main()
