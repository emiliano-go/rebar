"""End-to-end general injection through the real decoder-rs library.

Loads the shipped arm, installs synthetic deltas from Python, and checks the
serving invariants a deployment relies on: the identity is the exact baseline,
an injector moves the logits, switching the feature bit off restores them,
two handles cannot see each other's deltas, the RBIJ checkpoint round-trips
between the Rust ABI and training/fusion/inject_export.py, and materialization
is the base plus the delta.

Skips cleanly when the Rust library, the checkpoint or ctypes cannot load.

Run: REBAR_DECODER_RS_LIB=<librebar_decoder.so> \\
     python tool_system/injection_rust_test.py
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "training", "fusion"))

import decoder_rs  # noqa: E402

FAILS = []


def gate(name, ok, note=""):
    print("  %-58s %s" % (name, "PASS" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        print("      %r" % (note,))
    return bool(ok)


def find_lib():
    env = os.environ.get("REBAR_DECODER_RS_LIB", "").strip()
    if env:
        return env
    rel = os.path.join(REPO, "decoder-rs", "target", "release",
                       "librebar_decoder.so")
    if os.path.exists(rel):
        return rel
    hits = sorted(glob.glob(os.path.join(
        REPO, "decoder-rs", "target", "debug", "build", "rebar_decoder",
        "*", "out", "librebar_decoder.so")))
    return hits[-1] if hits else ""


def main():
    lib = find_lib()
    ckpt = os.path.join(REPO, "models", "rebar-intent-v3d.pt")
    if not lib or not os.path.exists(lib):
        print("SKIPPED: no Rust library (set REBAR_DECODER_RS_LIB)")
        return 0
    if not os.path.exists(ckpt):
        print("SKIPPED: no checkpoint at %s" % ckpt)
        return 0
    stepper = decoder_rs.load(ckpt, lib=lib)
    if stepper is None:
        print("SKIPPED: decoder_rs.load could not serve this arm")
        return 0
    dec = stepper.dec
    gate("the library reports FEATURE_INJECTION",
         bool(dec.features & decoder_rs.FEATURE_INJECTION), dec.features)
    gate("the injection entry points are bound", dec.can_inject)
    if not dec.can_inject:
        return 1

    toks = [256, ord("h"), ord("i")]
    baseline = list(dec.step(toks))
    gate("the baseline digest is zero", dec.injection_digest == 0,
         dec.injection_digest)

    dim = dec.dim
    payload = [((i % 9) - 4) * 0.01 for i in range(dim)]
    gate("the layer count is exposed", dec.injection_layers > 0,
         dec.injection_layers)
    gate("injection is off by default", not dec.injection_enabled,
         dec.active_features)
    gate("the feature bit can be switched on", dec.enable_injection(True))
    gate("installing a bias returns its payload length",
         dec.set_injection(0, 1, 1, payload) == dim)
    digest = dec.injection_digest
    gate("a nonzero delta has a nonzero digest", digest != 0, digest)
    moved = list(dec.step(toks))
    gate("the injector moves the logits", moved != baseline)

    gate("switching the bit off restores the baseline",
         dec.enable_injection(False) and list(dec.step(toks)) == baseline)
    gate("switching it on again restores the delta",
         dec.enable_injection(True) and list(dec.step(toks)) == moved)

    # Concurrency: a second handle is a second session.
    other = decoder_rs.load(ckpt, lib=lib)
    gate("a second handle loads", other is not None)
    if other is not None:
        other.dec.enable_injection(True)
        gate("the second handle does not see the first's delta",
             list(other.dec.step(toks)) == baseline
             and other.dec.injection_digest == 0)

    # RBIJ roundtrip: ABI writer -> Python reader -> Python writer -> ABI.
    import inject_export as IE
    blob = dec.encode_injection()
    gate("the ABI wrote an RBIJ payload", len(blob) > 20, len(blob))
    layers, entries = IE.decode(blob, layers=dec.injection_layers)
    gate("the Python reader accepts it", len(entries) == 1, len(entries))
    again = IE.encode({"layers": layers, "entries": IE.spec_of(entries)})
    gate("the Python writer reproduces it byte for byte", again == blob)
    gate("clearing drops the digest", (dec.clear_injection() or
                                       dec.injection_digest) == 0)
    gate("the ABI reader accepts the Python payload",
         dec.decode_injection(again) and dec.injection_digest == digest)
    gate("a corrupted payload is refused",
         not dec.decode_injection(again[:-1] + bytes([again[-1] ^ 0x40])))
    dec.reset()
    gate("rollback restores the empty baseline",
         dec.rollback_injection(1) == 1 and dec.injection_digest == 0
         and list(dec.step(toks)) == baseline)

    # Materialization: base weight + delta, and the base handle is untouched.
    dec.set_injection(0, 1, 1, payload)
    mat = dec.materialize_injection(0, 1)
    base_mat = other.dec.materialize_injection(0, 1) if other else None
    gate("materialization returns a square weight and a bias",
         mat is not None and len(mat[0]) == dim
         and all(len(r) == dim for r in mat[0]) and len(mat[1]) == dim)
    if mat is not None and base_mat is not None:
        gate("materialization keeps the base weight",
             mat[0] == base_mat[0])
        gate("materialization carries the bias",
             all(abs(a - b) < 1e-6 for a, b in zip(mat[1], payload)))
    dec.clear_injection()

    print("%d failed" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
