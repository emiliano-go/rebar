"""The RBIJ writer and reader agree, and the checked-in fixture is current.

The fixture is the cross-language contract: `inject_export.encode` wrote it
and `decoder-rs`'s `matches_the_python_export_fixture` test reads it, so a
layout change on either side fails one of the two suites. Regenerate with::

    python training/fusion/inject_export.py --spec <spec> --out \\
        decoder-rs/src/testdata/injection_v1.bin

Run: python training/fusion/inject_export_test.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import inject_export as IE  # noqa: E402

FIXTURE = os.path.join(REPO, "decoder-rs", "src", "testdata",
                      "injection_v1.bin")
FAILS = []


def gate(name, ok, note=""):
    print("  %-58s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        print("       " + str(note)[:200])


SPEC = {
    "layers": 3,
    "entries": [
        {"layer": 0, "target": "qkv", "kind": "bias", "gate": 0.5,
         "in_dim": 4, "out_dim": 6,
         "data": [0.125, -0.25, 0.5, 0.75, -0.125, 0.0]},
        {"layer": 1, "target": "out", "kind": "film", "gate": 1.5,
         "in_dim": 4, "out_dim": 4,
         "data": [0.5, -0.5, 0.25, 0.125, 1.0, -1.0, 0.5, 0.25]},
        {"layer": 2, "target": "w1", "kind": "lowrank", "gate": 2.0,
         "in_dim": 4, "out_dim": 8, "rank": 2,
         "data": [0.1, -0.2, 0.3, -0.4, 0.5, 0.6, -0.7, 0.8,
                  0.9, -1.0, 1.1, -1.2, 1.3, 1.4, -1.5, 1.6,
                  0.2, 0.4, -0.6, 0.8, -1.0, 1.2, -1.4, 1.6]},
    ],
}


def main():
    blob = IE.encode(SPEC)
    layers, entries = IE.decode(blob)
    gate("roundtrip keeps the layer count", layers == 3, layers)
    gate("roundtrip keeps every entry", len(entries) == 3, len(entries))
    gate("roundtrip re-encodes to identical bytes",
         IE.encode({"layers": layers,
                    "entries": IE.spec_of(entries)}) == blob)
    gate("the digest is deterministic",
         IE.digest_of(entries, layers) == IE.digest_of(entries, layers))
    moved = [dict(e) for e in entries]
    moved[0]["gate"] += 0.25
    gate("a changed gate changes the digest",
         IE.digest_of(moved, layers) != IE.digest_of(entries, layers))
    gate("a different layer count changes the digest",
         IE.digest_of(entries, 4) != IE.digest_of(entries, 3))

    bad = bytearray(blob)
    bad[-1] ^= 0x40
    try:
        IE.decode(bytes(bad))
        gate("a corrupted body is refused", False, "decoded anyway")
    except ValueError:
        gate("a corrupted body is refused", True)
    bad = bytearray(blob)
    bad[12] ^= 1  # the header digest itself
    try:
        IE.decode(bytes(bad))
        gate("a mismatched header digest is refused", False, "decoded anyway")
    except ValueError as exc:
        gate("a mismatched header digest is refused", "digest" in str(exc),
             exc)
    try:
        IE.decode(blob[:-1])
        gate("a truncated payload is refused", False, "decoded anyway")
    except ValueError:
        gate("a truncated payload is refused", True)
    bad_spec = {"layers": 3, "entries": [dict(SPEC["entries"][0],
                                             layer=9)]}
    try:
        IE.encode(bad_spec)
        gate("a layer outside the stack is refused", False, "encoded anyway")
    except ValueError:
        gate("a layer outside the stack is refused", True)

    if os.path.exists(FIXTURE):
        fixture = open(FIXTURE, "rb").read()
        gate("the checked-in fixture is what this writer produces",
             fixture == blob, "regenerate decoder-rs/src/testdata/"
             "injection_v1.bin")
        layers, entries = IE.decode(fixture)
        gate("the fixture parses", (layers, len(entries)) == (3, 3))
    else:
        gate("the checked-in fixture exists", False, FIXTURE)

    print("%d failed" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
