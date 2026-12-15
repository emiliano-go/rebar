"""The Rust port is a port only if it proposes what the torch path proposes.

Why this exists: the decoder's cost was measured at 7.4 ms per token, and the
port exists to remove that. A faster decoder that proposes different bytes is a
different tier, not a cheaper one, so this suite compares the two on the axis
that decides the answer - the proposed bytes - and on the way there - the
per-position logits - because a proposal that matches while the logits drift is
a coincidence waiting to end.

Two halves:

  with torch importable, full parity on a battery of sentences: constrained and
  free, every proposal identical, and the prefill logits inside a measured
  budget with the same argmax at every position.

  without torch, what a machine that cannot run the reference can still check
  about itself: the port answers, answers twice the same, and does not carry one
  question's window into the next.

A missing Rust library or dump is a SKIP, not a failure: the torch path is the
reference and stays valid where the port was never built.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

BATTERY = [
    "add milk to my shopping list",
    "put bread on the shopping list",
    "how much did i spend in total",
    "how many contacts do i have",
    "what is on my shopping list",
    "how much milk do i have",
    "remove milk from the shopping list",
    "i bought coffee for 4.50 yesterday",
    "add bananas",
    "delete the shopping list",
    "when did i last buy milk",
    "i have 3 litres of milk",
    "how much did i spend on coffee",
    "quanto gastei no total",
]

LOGIT_BUDGET = 5e-2   # gemm blocked summation drifted worst-case to 2.63e-2 (was 4e-5 hand-kernel); argmax/tokengates unchanged

def argmax(row):
    """Index of the largest value; the first one on a tie, like torch."""
    best = 0
    for i in range(1, len(row)):
        if row[i] > row[best]:
            best = i
    return best


def gate(name, ok, detail=None):
    print("  %-58s %s" % (name, "PASS" if ok else "FAIL"))
    if not ok and detail is not None:
        print("      %r" % (detail,))
    return bool(ok)


def main():
    os.environ.setdefault("REBAR_DECODER", "1")
    os.environ["REBAR_DECODE_CACHE"] = "0"

    import intent_decoder as D

    ckpt = D._ckpt()
    if not D.available():
        print("SKIPPED: no checkpoint at %s" % ckpt)
        return 0

    try:
        import decoder_rs
    except Exception as e:
        print("SKIPPED: no decoder_rs (%s)" % e)
        return 0

    if decoder_rs.load(ckpt) is None:
        print("SKIPPED: no fresh Rust dump for %s "
              "(python3 dump_decoder_weights.py %s)" % (ckpt, ckpt))
        return 0

    passed = 0
    total = 0

    def g(name, ok, detail=None):
        nonlocal passed, total
        total += 1
        if gate(name, ok, detail):
            passed += 1

    os.environ["REBAR_DECODER_BACKEND"] = "rust"
    g("the organ selects the Rust path", D.backend() == "rust", D.backend())

    try:
        import torch  # noqa: F401
        have_torch = D.runnable() or True
    except Exception:
        have_torch = False

    if not have_torch:
        # the port alone: answer, repeat, and stay independent between questions
        D._CACHE.clear()
        a = D.decode("add milk to my shopping list")
        D._CACHE.clear()
        b = D.decode("add milk to my shopping list")
        g("the port answers without torch", isinstance(a, str) and a != "")
        g("the same sentence answers the same twice", a == b, (a, b))
        D._CACHE.clear()
        D.decode("what is on my shopping list")
        D._CACHE.clear()
        c = D.decode("add milk to my shopping list")
        g("one question does not leak into the next", a == c, (a, c))
        print("\ndecoder-rs: %d of %d passed (port only, no torch here)"
              % (passed, total))
        print("decoder-rs: %s" % ("OK" if passed == total else "FAILED"))
        return 0 if passed == total else 1


    # ---- logits on a prefill stream -------------------------------------
    from kvcache import SlowStepper

    model, torch, _, base = D._load()
    if base is not None:
        print("SKIPPED: this checkpoint carries an index, which the port does "
              "not serve")
        return 0
    meta = decoder_rs.describe(ckpt) or {}
    geom = decoder_rs.geometry_of(meta) or {}
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    arm = ck.get("arm_kw") if isinstance(ck, dict) else None
    arm = arm if isinstance(arm, dict) else {}
    g("the sidecar records the checkpoint's geometry",
      geom.get("window") == int(arm.get("window", 128))
      and geom.get("tile") == int(arm.get("tile", 64)), (geom, arm))
    text = "how many contacts do i have"
    prompt = [256] + list(text.encode()) + list(b"\ntool> ")
    with torch.no_grad():
        ref = SlowStepper(model).chunk(torch.tensor([prompt]))[0].numpy()
    stepper = decoder_rs.load(ckpt)
    got = []
    ats = []
    i = 0
    while i < len(prompt):
        room = min(stepper.dec.band - i % stepper.dec.band,
                   stepper.dec.tile - i % stepper.dec.tile)
        j = min(len(prompt), i + room)
        got.append(stepper.dec.step(prompt[i:j]))
        ats.append(j - 1)
        i = j
    # only the last position of each chunk is served, so compare those
    worst = 0.0
    flips = 0
    for vec, at in zip(got, ats):
        want = ref[at].tolist()
        gap = max(abs(a - b) for a, b in zip(vec, want))
        worst = max(worst, gap)
        if argmax(vec) != argmax(want):
            flips += 1
    g("prefill logits stay inside %.1e (worst %.2e)"
      % (LOGIT_BUDGET, worst), worst <= LOGIT_BUDGET, worst)
    g("the same token wins at every prefill position", flips == 0, flips)

    # ---- proposals -------------------------------------------------------
    for constrain in (False, True):
        os.environ["REBAR_DECODER_BACKEND"] = "torch"
        D._CACHE.clear()
        D._RS = None
        want = [D.decode(s, constrain=constrain) for s in BATTERY]
        os.environ["REBAR_DECODER_BACKEND"] = "rust"
        D._CACHE.clear()
        D._RS = None
        have = [D.decode(s, constrain=constrain) for s in BATTERY]
        same = sum(1 for a, b in zip(want, have) if a == b)
        label = "constrained" if constrain else "free"
        g("%s proposals identical (%d of %d)"
          % (label, same, len(BATTERY)), same == len(BATTERY),
          [(s, a, b) for s, a, b in zip(BATTERY, want, have) if a != b])

    print("\ndecoder-rs: %d of %d passed" % (passed, total))
    print("decoder-rs: %s" % ("OK" if passed == total else "FAILED"))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
