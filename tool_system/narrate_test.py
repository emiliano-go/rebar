"""Narration renderer gates: grouping, snippets, flags, JSON, live smoke.

The renderer is the audit surface for decode decisions, so its contract
is checked on synthetic events (no model): continuous copy runs group,
broken continuity splits, unsure flags fire, JSON round-trips. A tiny
random-init model then proves trace_decode records real events whose
rendering parses -- the path a user-facing trace display would take.
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


from organ import narrate  # noqa: E402

SRC = [256] + list(b"xx the magic word is zephyrzx and then some padding yy")


def ev(ch, copy_w, src, mass, conf):
    return (ch, copy_w, src, mass, conf)


# 'zep' copied continuously from the 'zephyrzx' span (src advances +1)
events = [
    ev("l", 0.0, 0, 0.0, 0.99), ev("o", 0.0, 0, 0.0, 0.99),
    ev("z", 0.9, 21, 0.8, 0.9), ev("e", 0.8, 22, 0.7, 0.4),
    ev("p", 0.9, 23, 0.9, 0.95),
    ev("!", 0.9, 40, 0.5, 0.3),          # continuity break, unsure
    ev(" ", 0.0, 0, 0.0, 1.0),
]
d = narrate.to_dict(events, SRC, gold="lozep! ")
gate("continuous copy run groups into one segment",
     d["segments"][1]["kind"] == "copied" and d["segments"][1]["text"] == "zep",
     d["segments"])
gate("broken continuity splits the copy run",
     d["segments"][2]["text"] == "!" and d["segments"][2]["kind"] == "copied",
     d["segments"])
gate("unsure flags fire on low-confidence segments",
     d["segments"][1]["unsure"] and d["segments"][2]["unsure"]
     and not d["segments"][0]["unsure"], d["segments"])
gate("exact judgement against gold", d["exact"] is True, d["generated"])
gate("copied fraction reported", d["copied_bytes"] == 4, d)
gate("snippet contains the source span",
     "zephyrzx" in (d["segments"][1]["snippet"] or ""), d["segments"][1])
txt = narrate.render(events, SRC, gold="lozep! ")
gate("rendering shows copied/generated/UNSURE lines",
     "copied" in txt and "generated" in txt and "UNSURE" in txt, txt[:200])
js = json.loads(narrate.to_json(events, SRC, gold="lozep! "))
gate("JSON round-trips with segments", js["segments"][1]["text"] == "zep", js)
gate("empty events render without dividing by zero",
     narrate.to_dict([], SRC)["copied_frac"] == 0.0)

try:
    import torch  # noqa: F401
    sys.path.insert(0, os.path.join(ROOT, "training"))
    sys.path.insert(0, os.path.join(ROOT, "model"))
    sys.path.insert(0, os.path.join(ROOT, "organ"))
    import train_intent as T  # noqa: E402
    from v6 import Rebar6  # noqa: E402
    torch.manual_seed(3)
    m = Rebar6(d=32, layers=2, levels=4, gdn2=True, use_index=False,
               pointer_head=1)
    T.set_geometry(m, 4096, carry=4096, tile=512, summary=0, pointer=1)
    m.eval()
    prompt = [256] + list(b"the magic word is zephyrzx and ")
    evs, seen = narrate.trace_decode(m, prompt, max_new=12, window=4096)
    gate("trace_decode records events from a tiny model",
         len(evs) > 0 and all(len(e) == 5 for e in evs), evs[:2])
    gate("live events render + parse as JSON",
         bool(json.loads(narrate.to_json(evs, seen))["segments"]))
except ImportError:
    print("  (tiny-model smoke skipped: no torch)")

# JSON transport: the narration rides a handle() result dict to API/MCP
# structuredContent, so every value must be native JSON (no tensors, no
# bytes) and survive a dumps/loads round trip unchanged.
_result = {"status": "done", "trace": narrate.to_dict(events, SRC, gold="lozep! ")}
_round = json.loads(json.dumps(_result))
gate("trace survives JSON round trip inside a result dict",
     _round["trace"]["segments"][1]["text"] == "zep"
     and _round["trace"]["exact"] is True, _round.get("trace", {}).get("segments", [])[:1])

# Live decoder: REBAR_NARRATE=1 must produce an available, JSON-safe trace
# from the real decode path (torch backend forced; pointer checkpoint).
_CKPT = "/data/ornith-byte/xctx/s2r8k5/s2r8k5-w8192-step3500.pt"
if os.path.exists(_CKPT) and importlib.util.find_spec("torch") is not None:
    try:
        os.environ["REBAR_NARRATE"] = "1"
        os.environ["REBAR_DECODER_BACKEND"] = "torch"
        os.environ["REBAR_INTENT_CKPT"] = _CKPT
        import importlib
        import organ.decoder as dec  # noqa: E402
        importlib.reload(dec)
        raw = dec.decode("add milk to my shopping list")
        tr = dec.last_trace()
        gate("live traced decode yields available trace",
             bool(tr) and tr.get("available") is True, tr)
        if tr and tr.get("available"):
            gate("live trace generated text matches proposal bytes",
                 tr["generated"] == raw or tr["generated"] in raw or raw in tr["generated"],
                 (tr["generated"][:40], raw[:40]))
            gate("live trace is JSON-safe",
                 bool(json.loads(json.dumps({"trace": tr}))), None)
        dec._TRACE_CACHE.clear()
    except Exception as e:
        gate("live traced decode runs", False, repr(e)[:200])
    finally:
        for _k in ("REBAR_NARRATE", "REBAR_DECODER_BACKEND", "REBAR_INTENT_CKPT"):
            os.environ.pop(_k, None)
else:
    print("  (live decoder gates skipped: no pointer checkpoint on this host)")

# temperature sampling: greedy at temp 0, allowed-set membership at temp>0
try:
    import torch as _t  # noqa: E402
    import organ.decoder as _dec  # noqa: E402
    _lg = _t.full((260,), -5.0)
    _lg[97] = 5.0
    _lg[98] = 4.0
    os.environ.pop("REBAR_DECODE_TEMP", None)
    gate("temp 0 picks argmax", _dec._pick_raw(_t, _lg, None) == 97)
    os.environ["REBAR_DECODE_TEMP"] = "1.0"
    _t.manual_seed(0)
    _seen = {_dec._pick_raw(_t, _lg, None) for _ in range(30)}
    gate("temp>0 samples near-top bytes only", _seen <= {97, 98}, _seen)
    os.environ.pop("REBAR_DECODE_TEMP", None)
except ImportError:
    print("  (sampling gates skipped: no torch)")

print("FAILURES: %d" % len(FAILS) if FAILS else "NARRATE-OK")
sys.exit(1 if FAILS else 0)
