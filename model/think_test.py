"""Think modes: off is bit-identical, K=1 is the identity, anchors land home.

Inference-time thinking (model/v6.py `_tile_blocks`, organ/decoder.py
REBAR_THINK) spends K serial sub-steps per tile. The gates here hold the
arithmetic, on a tiny fresh assembly (random weights suffice — what is
gated is the sub-stepping, not trained values):

- off / K=1 / naive n_passes=1 are bit-identical to the plain stack, so
  every existing checkpoint keeps its exact behaviour;
- anchor beta=1 reproduces the plain endpoint at any K (Alg.3 eq.16);
- damped modes are finite and actually move the logits;
- malformed configs raise instead of silently decoding un-thought;
- the SlowStepper refuses think_steps > 1 (it cannot carry them);
- the decoder's REBAR_THINK parser accepts its forms and refuses junk.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
# model/ as sys.path[0] (script dir) can shadow stdlib modules
# during torch's import on py3.14; torch is loaded in main() before the
# script dir goes back on sys.path.
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FAILS = []


def gate(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print("%-58s %s %s" % (name, "ok" if ok else "FAIL",
                          detail if not ok else ""))


def main():
    try:
        import torch
    except Exception as e:  # a suite run without torch still reports
        print("think: skipped, %s: %s" % (type(e).__name__, e))
        return 0
    sys.path.insert(0, _HERE)  # after torch: avoid model/ module shadowing
    from v6 import Rebar6

    torch.manual_seed(7)
    m = Rebar6(d=32, layers=4, levels=4, gdn2=True, use_index=False,
               exact_every=4, moe=True, zp=True)
    m.eval()
    m.eval()
    ids = torch.randint(0, 256, (2, 90))

    def fwd():
        with torch.no_grad():
            out, _ = m(ids, ids_cpu=ids)
        return out

    def reset():
        m.think_mode = "off"
        m.think_steps = 1
        m.think_anchor = 0.0
        m.n_passes = 1
        for a in ("think_lo", "think_hi"):
            if hasattr(m, a):
                delattr(m, a)

    base = fwd()
    reset()
    m.think_mode, m.think_steps = "damped", 1
    gate("damped K=1 bit-identical", torch.equal(base, fwd()) or
         float((base - fwd()).abs().max()) == 0.0)
    m.think_mode, m.think_steps = "damped_layer", 1
    gate("damped_layer K=1 bit-identical",
         float((base - fwd()).abs().max()) == 0.0)
    m.think_mode, m.n_passes = "naive", 1
    gate("naive n_passes=1 bit-identical",
         float((base - fwd()).abs().max()) == 0.0)

    reset()
    m.think_mode, m.think_steps, m.think_anchor = "damped_layer", 4, 1.0
    gate("damped_layer beta=1 K=4 reproduces plain endpoint",
         float((base - fwd()).abs().max()) == 0.0)
    m.think_anchor = 0.5
    out = fwd()
    gate("damped_layer K=4 finite and moves logits",
         bool(torch.isfinite(out).all()) and float((base - out).abs().max()) > 0)
    reset()
    m.think_mode, m.think_steps = "damped", 3
    out = fwd()
    gate("damped (whole stack) K=3 finite and moves logits",
         bool(torch.isfinite(out).all()) and float((base - out).abs().max()) > 0)

    # Clean loop recurrence: zero-init residual and input-injection gates.
    ml = Rebar6(d=32, layers=4, levels=4, gdn2=True, use_index=False,
                exact_every=4, moe=True, zp=True, loop=True)
    ml.eval()

    def lfwd():
        with torch.no_grad():
            out, _ = ml(ids, ids_cpu=ids)
        return out

    gate("loop model exposes loop_gate/loop_inject/loop_proj and default does not",
         hasattr(ml, "loop_gate") and hasattr(ml, "loop_inject")
         and hasattr(ml, "loop_proj")
         and not hasattr(m, "loop_gate"))
    base_loop = lfwd()
    ml.think_mode, ml.think_steps = "loop", 1
    gate("loop K=1 bit-identical to off",
         float((base_loop - lfwd()).abs().max()) == 0.0)
    for k in (2, 4):
        ml.think_mode, ml.think_steps = "loop", k
        gate("loop K=%d with zero gates bit-identical to off" % k,
             float((base_loop - lfwd()).abs().max()) == 0.0)
    ml.think_steps = 4
    ml.loop_inject[0].data.fill_(0.05)
    out = lfwd()
    gate("loop K=4 with a moved injection gate is finite and moves logits",
         bool(torch.isfinite(out).all())
         and float((base_loop - out).abs().max()) > 0)
    ml.think_steps = 1
    gate("loop K=1 ignores trained loop parameters",
         float((base_loop - lfwd()).abs().max()) == 0.0)
    ml.think_steps = 10
    try:
        lfwd()
        gate("loop K above gate budget raises", False, "no exception")
    except ValueError as why:
        gate("loop K above gate budget raises", "loop gates" in str(why),
             str(why))
    reset()
    m.think_mode, m.think_steps = "loop", 2
    try:
        fwd()
        gate("loop K>1 without loop parameters raises", False, "no exception")
    except ValueError as why:
        gate("loop K>1 without loop parameters raises",
             "loop=True" in str(why), str(why))
    reset()

    for name, kw in (("bogus mode", {"think_mode": "ponder"}),
                     ("steps 0", {"think_mode": "damped_layer",
                                  "think_steps": 0}),
                     ("anchor 1.5", {"think_mode": "damped_layer",
                                     "think_steps": 2, "think_anchor": 1.5}),
                     ("window out of range", {"think_mode": "damped_layer",
                                              "think_steps": 2,
                                              "think_lo": 3, "think_hi": 9})):
        reset()
        for k, v in kw.items():
            setattr(m, k, v)
        try:
            fwd()
            gate("bad config raises: %s" % name, False, "no exception")
        except ValueError:
            gate("bad config raises: %s" % name, True)

    reset()
    m.think_mode, m.think_steps = "damped_layer", 2
    try:
        sys.path.insert(0, os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "organ"))
        from kvcache import SlowStepper
        SlowStepper(m)
        gate("SlowStepper refuses think_steps > 1", False, "no exception")
    except NotImplementedError:
        gate("SlowStepper refuses think_steps > 1", True)
    except Exception as e:
        gate("SlowStepper refuses think_steps > 1", False,
             "%s: %s" % (type(e).__name__, e))
    reset()

    import organ.decoder as dec
    for raw, want in (("", None), ("off", None), ("naive:2", "naive"),
                      ("damped:3", "damped"),
                      ("damped_layer:3:0.5:1:3", "damped_layer")):
        os.environ["REBAR_THINK"] = raw
        cfg = dec._think_cfg()
        gate("REBAR_THINK=%r parses" % (raw or "''"),
             (cfg[0] if cfg else None) == want, repr(cfg))
    for raw in ("damped", "damped:x", "damped:2:2.0", "ponder:3", "naive:0"):
        os.environ["REBAR_THINK"] = raw
        try:
            dec._think_cfg()
            gate("REBAR_THINK=%r refused" % raw, False, "no exception")
        except (ValueError, TypeError):
            gate("REBAR_THINK=%r refused" % raw, True)
    os.environ.pop("REBAR_THINK", None)

    print("think_test: %s" % ("FAIL " + ", ".join(FAILS) if FAILS
                              else "all gates ok"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
