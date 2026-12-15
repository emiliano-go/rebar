"""Geometry is a property of the checkpoint, not of the port.

Why this exists: the Rust decoder hardcoded tile 64 and band 64 and took the
window from RB_WINDOW, so an arm trained at window 32, tile 32 ran as 128/64 and
a call stepping across its 32-byte tile edge was accepted. These gates check the
three places geometry now has to agree - the dump, the sidecar and the Rust
stepper - and that the Python split refuses what the Rust stepper refuses.

The first half needs no torch and no Rust build: it reads a hand-written dump,
checks the sidecar validation, and runs the chunk split against a fake decoder
that enforces the same tile/band rules rb_step does. The second half is the
end-to-end proof on a real arm and skips cleanly when torch, the Rust library or
the checkpoint is absent.
"""
import json
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import decoder_rs


def gate(name, ok, detail=None):
    print("  %-58s %s" % (name, "PASS" if ok else "FAIL"))
    if not ok and detail is not None:
        print("      %r" % (detail,))
    return bool(ok)


def write_dump(path, geometry):
    """A minimal RBW1 file carrying only `__geometry.*` entries."""
    items = [("__geometry." + name, struct.pack("<f", float(value)))
             for name, value in sorted(geometry.items())]
    with open(path, "wb") as fh:
        fh.write(b"RBW1")
        fh.write(struct.pack("<I", len(items)))
        for name, payload in items:
            raw = name.encode()
            fh.write(struct.pack("<I", len(raw)))
            fh.write(raw)
            fh.write(struct.pack("<I", 1))   # one dimension
            fh.write(struct.pack("<I", 1))   # of length one
            fh.write(struct.pack("<I", len(payload) // 4))
            fh.write(payload)


def fake_arm(directory, geometry, sidecar_geometry="same"):
    """A ckpt whose sidecar and dump carry the given geometry."""
    os.makedirs(directory, exist_ok=True)
    ckpt = os.path.join(directory, "arm.pt")
    with open(ckpt, "wb") as fh:
        fh.write(b"not really a checkpoint")
    st = os.stat(ckpt)
    write_dump(ckpt + ".rs.bin", geometry)
    meta = {"ckpt": ckpt, "size": st.st_size, "mtime_ns": st.st_mtime_ns,
            "index": False}
    if sidecar_geometry == "same":
        meta["geometry"] = dict(geometry)
    elif sidecar_geometry is not None:
        meta["geometry"] = dict(sidecar_geometry)
    with open(ckpt + ".rs.json", "w") as fh:
        json.dump(meta, fh)
    return ckpt


class FakeDecoder:
    """The Rust stepper's contract without the library.

    It asserts the same band and tile bounds rb_step does, so a chunk split
    that would cross an edge fails here instead of being papered over.
    """

    def __init__(self, tile, band):
        self.tile, self.band = tile, band
        self.t = 0
        self.calls = []

    def reset(self):
        self.t = 0
        self.calls = []

    def position(self):
        return self.t

    def step(self, tokens):
        n = len(tokens)
        if n < 1 or n > self.band:
            raise ValueError("a call of %d is outside the band" % n)
        if (self.t % self.tile) + n > self.tile:
            raise ValueError("a call crossed a tile edge at %d" % self.t)
        self.calls.append((self.t, n))
        self.t += n
        return [0.0] * 260


def pure_gates(g):
    geom32 = {"window": 32, "tile": 32, "band": 64, "win_kv": 32, "carry": 32}
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = fake_arm(os.path.join(tmp, "good"), geom32)
        meta = decoder_rs.describe(ckpt)
        got = decoder_rs.geometry_of(meta)
        g("a 32/32 arm's sidecar reads back as 32/32",
          got is not None and got["window"] == 32 and got["tile"] == 32, got)
        g("the dump itself records the same geometry",
          decoder_rs.dumped_geometry(ckpt + ".rs.bin") == geom32,
          decoder_rs.dumped_geometry(ckpt + ".rs.bin"))
        g("a matching dump is fresh", decoder_rs.fresh(ckpt))

        ckpt = fake_arm(os.path.join(tmp, "legacy"), geom32, sidecar_geometry=None)
        g("a sidecar without geometry is refused", not decoder_rs.fresh(ckpt))

        ckpt = fake_arm(os.path.join(tmp, "edited"), geom32,
                        sidecar_geometry=dict(geom32, window=128))
        g("a sidecar that disagrees with the dump is refused",
          not decoder_rs.fresh(ckpt))

    # chunk splits at the nearer edge, and never crosses it
    dec = FakeDecoder(tile=32, band=64)
    st = decoder_rs.Stepper(dec)
    st.chunk(list(range(100)))
    g("a 100-byte chunk is cut at the 32-byte tile edge",
      dec.calls == [(0, 32), (32, 32), (64, 32), (96, 4)], dec.calls)
    dec = FakeDecoder(tile=128, band=64)
    st = decoder_rs.Stepper(dec)
    st.chunk(list(range(200)))
    g("a 200-byte chunk is cut at the 64-byte band edge when tile is wider",
      dec.calls == [(0, 64), (64, 64), (128, 64), (192, 8)], dec.calls)

    # the RustDecoder guard mirrors the Rust assertion
    class FakeLib:
        def rb_step(self, handle, arr, n, out):
            return 0

    class Guarded:
        tile, band = 32, 64
        lib = FakeLib()
        h = None
        _out = [0.0] * 260

        def __init__(self):
            self.t = 0

        def position(self):
            return self.t

    guard = Guarded()
    decoder_rs.RustDecoder.step(guard, list(range(20)))
    guard.t = 20
    try:
        decoder_rs.RustDecoder.step(guard, list(range(20)))
        crossed = False
    except ValueError:
        crossed = True
    g("a call across the tile edge is refused before rb_step", crossed)


def integration_gates(g):
    lib = os.path.join(REPO, "decoder-rs", "target", "release",
                       "librebar_decoder.so")
    if not os.path.exists(lib):
        print("SKIPPED: no Rust library at %s" % lib)
        return
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - any import failure is a skip
        print("SKIPPED: no torch here (%s); run with .venv/bin/python" % exc)
        return
    sys.path.insert(0, os.path.join(REPO, "model"))
    import intent_decoder as D
    ckpt = D._ckpt()
    if not os.path.exists(ckpt):
        print("SKIPPED: no checkpoint at %s" % ckpt)
        return
    # An explicit reach is an experiment override; this gate is about the
    # checkpoint's geometry, so do not let one leak in from the caller.
    os.environ.pop("RB_WINDOW", None)

    import dump_decoder_weights as DUMP
    blob = torch.load(ckpt, map_location="cpu", weights_only=True)
    arm = dict(blob.get("arm_kw") or {})
    arm.update({"window": 32, "tile": 32, "win_kv": 32, "carry": 32})
    blob = dict(blob)
    blob["arm_kw"] = arm

    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "arm32.pt")
        torch.save(blob, src)
        DUMP.main(["dump", src, src + ".rs.bin"])
        meta = decoder_rs.describe(src)
        got = decoder_rs.geometry_of(meta) or {}
        g("a 32/32 arm dumps geometry 32/32",
          got.get("window") == 32 and got.get("tile") == 32, meta)
        stepper = decoder_rs.load(src, lib=lib)
        g("the Rust path loads it", stepper is not None)
        if stepper is None:
            return
        g("the Rust stepper runs at 32/32",
          stepper.dec.tile == 32 and stepper.dec.window == 32,
          (stepper.dec.tile, stepper.dec.window))
        stepper.chunk(list(range(100)))
        g("chunking 100 bytes across tile edges is handled", True)
        stepper.dec.reset()
        stepper.dec.step(list(range(20)))
        try:
            stepper.dec.step(list(range(20)))
            refused = False
        except ValueError:
            refused = True
        g("stepping across the checkpoint's tile edge is refused", refused)

        # The same geometry in torch is the reference for the arithmetic.
        import loader
        from kvcache import SlowStepper
        model, _ = loader.load_arm(ckpt)
        model.tile = 32
        model.window = 32
        model.win_kv = 32
        model.carry = 32
        for block in model.blocks:
            block.window = 32
        prompt = [256] + list(b"how many contacts do i have in my address book")
        with torch.no_grad():
            ref = SlowStepper(model, window=32, band=64).chunk(
                torch.tensor([prompt]))[0].numpy()
        stepper.dec.reset()
        worst = 0.0
        i = 0
        while i < len(prompt):
            pos = stepper.dec.position()
            room = min(stepper.dec.band - pos % stepper.dec.band,
                       stepper.dec.tile - pos % stepper.dec.tile)
            j = min(len(prompt), i + room)
            vec = stepper.dec.step(prompt[i:j])
            want = ref[j - 1].tolist()
            worst = max(worst, max(abs(a - b) for a, b in zip(vec, want)))
            i = j
        g("32/32 logits match the torch stepper (worst %.2e)" % worst,
          worst <= 5e-2, worst)


def main():
    passed = total = 0

    def g(name, ok, detail=None):
        nonlocal passed, total
        total += 1
        if gate(name, ok, detail):
            passed += 1

    pure_gates(g)
    integration_gates(g)
    print("\ndecoder-geometry: %d of %d passed" % (passed, total))
    print("decoder-geometry: %s" % ("OK" if passed == total else "FAILED"))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
