"""Rust-derived narration gates: same record, same values, no torch hooks.

The Python narration path records four per-byte signals from forward hooks on
the pointer modules and rebuilds the key stack with torch.cat every step. The
Rust decoder computes the same state natively (rb_step_pick_trace), so this
suite proves the two paths agree on one prompt, that the record keeps its keys
and types, that the torch fallback still runs when Rust is switched off, and
that the Rust path makes no torch.cat call at all.
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "training"))
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "organ"))
sys.path.insert(0, HERE)

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


try:
    import torch
except ImportError:
    print("skipped: torch is not installed")
    sys.exit(0)

from organ import narrate  # noqa: E402
from organ import decoder_rs  # noqa: E402

LIB = os.environ.get("REBAR_DECODER_RS_LIB", "").strip()
if not LIB or not os.path.exists(LIB):
    print("skipped: no Rust decoder library (set REBAR_DECODER_RS_LIB)")
    sys.exit(0)

from v6 import Rebar6  # noqa: E402
import train_intent as T  # noqa: E402
import dump_decoder_weights as D  # noqa: E402

PROMPT = [256] + list(b"the magic word is zephyrzx and then some padding")
N = 40
# Observed agreement is ~2e-7 on mass/confidence and exact on the source
# position; the bound is the tolerance this suite promises, not the margin
# it happens to see.
TOL = 1e-4

work = tempfile.mkdtemp(prefix="narr-rust-",
                       dir=os.environ.get("TMPDIR") or "/var/tmp")
try:
    torch.manual_seed(3)
    m = Rebar6(d=32, layers=2, levels=4, gdn2=True, use_index=False,
               pointer_head=1)
    T.set_geometry(m, 4096, carry=4096, tile=512, summary=0, pointer=1)
    m.eval()
    ckpt = os.path.join(work, "tiny.pt")
    torch.save({"model": m.state_dict(),
                "arm_kw": {"window": 4096, "tile": 512, "band": 64,
                           "win_kv": 4096, "carry": 4096,
                           "pointer_head": 1}}, ckpt)
    D.main(["dump", ckpt, ckpt + ".rs.bin"])
    dec = decoder_rs.RustDecoder(LIB, ckpt + ".rs.bin",
                                 {"window": 4096, "tile": 512, "band": 64})
    stepper = decoder_rs.Stepper(dec)
    has_trace = bool(getattr(dec, "can_pick_trace", False))
    gate("the library exports rb_step_pick_trace", has_trace)

    rust_fn = getattr(narrate, "trace_decode_rust", None)
    gate("narrate exposes the Rust path", callable(rust_fn))
    if not callable(rust_fn) or not has_trace:
        print("FAILED: the Rust narration path is not available")
        sys.exit(1)

    py_ev, py_seen = narrate.trace_decode(m, PROMPT, max_new=N, window=4096)
    rs_ev, rs_seen = rust_fn(stepper, PROMPT, max_new=N)
    gate("both paths generated the same number of bytes",
         len(py_ev) == len(rs_ev) == N, (len(py_ev), len(rs_ev)))
    gate("both paths generated the same text and source history",
         "".join(e[0] for e in py_ev) == "".join(e[0] for e in rs_ev)
         and py_seen == rs_seen,
         ("".join(e[0] for e in py_ev), "".join(e[0] for e in rs_ev)))

    py_d = narrate.to_dict(py_ev, py_seen)
    rs_d = narrate.to_dict(rs_ev, rs_seen)

    def shape(v):
        if isinstance(v, dict):
            return {k: shape(x) for k, x in v.items()}
        if isinstance(v, list):
            return [shape(v[0])] if v else []
        return type(v).__name__

    gate("the narration record has identical keys and types",
         shape(py_d) == shape(rs_d), (shape(py_d), shape(rs_d)))

    print("       byte   torch (copy, src, mass, conf)        rust (copy, src, mass, conf)")
    for a, b in list(zip(py_ev, rs_ev))[:3]:
        print("       %-5r  %.6f %3d %.6f %.6f    %.6f %3d %.6f %.6f"
              % (a[0], a[1], int(a[2]), a[3], a[4],
                 b[1], int(b[2]), b[3], b[4]))
    worst = {"copy": 0.0, "src": 0, "mass": 0.0, "conf": 0.0}
    for a, b in zip(py_ev, rs_ev):
        worst["copy"] = max(worst["copy"], abs(a[1] - b[1]))
        worst["src"] = max(worst["src"], abs(int(a[2]) - int(b[2])))
        worst["mass"] = max(worst["mass"], abs(a[3] - b[3]))
        worst["conf"] = max(worst["conf"], abs(a[4] - b[4]))
    print("       worst abs diff vs torch: copy %.3g  src %d  mass %.3g  conf %.3g"
          % (worst["copy"], worst["src"], worst["mass"], worst["conf"]))
    gate("copy weight agrees within %g" % TOL, worst["copy"] <= TOL)
    gate("source position agrees exactly", worst["src"] == 0)
    gate("source mass agrees within %g" % TOL, worst["mass"] <= TOL)
    gate("confidence agrees within %g" % TOL, worst["conf"] <= TOL)

    # The Rust path must not touch the O(N^2) key stack at all: any torch.cat
    # call is a failure, not a slowdown.
    orig_cat = torch.cat
    calls = []

    def no_cat(*a, **k):
        calls.append(1)
        raise AssertionError("torch.cat called on the Rust narration path")

    torch.cat = no_cat
    try:
        ev, seen = rust_fn(stepper, PROMPT, max_new=N)
        ok = len(ev) == N
    except AssertionError as e:
        ok = False
        ev = e
    finally:
        torch.cat = orig_cat
    gate("no torch.cat on the Rust path", ok and not calls, ev)

    # Rust unavailable (env switch): the torch path must still narrate.
    os.environ["REBAR_NARRATE_RUST"] = "0"
    try:
        gate("the env switch reports Rust unavailable",
             not getattr(narrate, "rust_available", lambda _s: True)(stepper))
        fallback, fallen = narrate.trace_decode(m, PROMPT, max_new=N,
                                               window=4096)
        gate("the torch fallback still narrates", len(fallback) == N,
             len(fallback))
    finally:
        os.environ.pop("REBAR_NARRATE_RUST", None)
finally:
    shutil.rmtree(work, ignore_errors=True)

if FAILS:
    print("FAILED: %d gate(s): %s" % (len(FAILS), ", ".join(FAILS)))
    sys.exit(1)
print("all narration Rust gates passed")
