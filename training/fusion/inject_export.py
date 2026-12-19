"""RBIJ v1: the injection checkpoint format shared by training and serving.

A checkpoint is a small set of per-layer module deltas (bias, FiLM, low-rank,
steering). The serving side reads it through `rb_inject_decode` and writes it
back with `rb_inject_encode`; this module is the training-side writer/reader,
so a delta trained in Python needs no hand-written Rust layout knowledge.

Layout (all little-endian)::

    "RBIJ"  u32 version=1  u32 entries  u64 digest
    per entry, ordered by (layer, target):
        u32 layer u32 target u32 kind f32 gate
        u32 in_dim u32 out_dim u32 rank u32 len
        f32 payload[len]

`target` is 0 qkv / 1 out / 2 w1 / 3 w2 and `kind` 1 bias / 2 film /
3 low-rank / 4 steer. The payload is canonical: bias (bias/steer), scale then
shift (film), A then B (low-rank). `digest` is FNV-1a over a canonical
encoding of the same fields, and it also covers the handle's block count, so
a checkpoint written for one layer count is refused by a handle with another
(the header cannot promise what the body would mean there).

Usage::

    python training/fusion/inject_export.py --spec inject.json --out a.bin
    python training/fusion/inject_export.py --inspect a.bin
"""
import argparse
import json
import struct
import sys

MAGIC = b"RBIJ"
VERSION = 1
MAX_RANK = 64

TARGETS = {"qkv": 0, "out": 1, "w1": 2, "w2": 3}
TARGET_NAMES = {v: k for k, v in TARGETS.items()}
KINDS = {"bias": 1, "film": 2, "lowrank": 3, "steer": 4}
KIND_NAMES = {v: k for k, v in KINDS.items()}


def _fnv_bytes(h, data):
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _fnv_u64(h, v):
    return _fnv_bytes(h, struct.pack("<Q", v & 0xFFFFFFFFFFFFFFFF))


def _fnv_f32(h, v):
    return _fnv_bytes(h, struct.pack("<f", float(v)))


def _chunks(kind, data, rows, rank, cols, in_dim, out_dim):
    """Validate one payload against its target and split it canonically."""
    data = [float(v) for v in data]
    if any(v != v or v in (float("inf"), float("-inf")) for v in data):
        raise ValueError("payload has a non-finite value")
    if kind in (KINDS["bias"], KINDS["steer"]):
        if (rows, rank, cols, len(data)) != (1, 1, out_dim, out_dim):
            raise ValueError("bias/steer needs rows=1 rank=1 cols=out_dim and "
                             "out_dim values")
        return data, [], [], [], []
    if kind == KINDS["film"]:
        if (rows, rank, cols, len(data)) != (2, 1, out_dim, 2 * out_dim):
            raise ValueError("film needs rows=2 rank=1 cols=out_dim and "
                             "2*out_dim values")
        return [], data[:out_dim], data[out_dim:], [], []
    if kind == KINDS["lowrank"]:
        if (rank < 1 or rank > MAX_RANK or rows != out_dim or cols != in_dim
                or len(data) != rank * in_dim + out_dim * rank):
            raise ValueError("low-rank needs 1<=rank<=%d rows=out_dim "
                             "cols=in_dim and rank*in_dim+out_dim*rank values"
                             % MAX_RANK)
        return [], [], [], data[:rank * in_dim], data[rank * in_dim:]
    raise ValueError("unknown kind %r" % (kind,))


def digest_of(entries, layers):
    """The digest `rb_inject_digest` reports for the same set."""
    h = _fnv_bytes(0xCBF29CE484222325, b"rebar-injection-v1\0")
    h = _fnv_u64(h, layers)
    ordered = sorted(entries, key=lambda e: (e["layer"], e["target"]))
    for e in ordered:
        h = _fnv_u64(h, e["layer"])
        h = _fnv_u64(h, e["target"])
        h = _fnv_u64(h, e["kind"])
        h = _fnv_f32(h, e["gate"])
        h = _fnv_u64(h, e["in_dim"])
        h = _fnv_u64(h, e["out_dim"])
        h = _fnv_u64(h, e["rank"])
        for chunk in (e["bias"], e["scale"], e["shift"], e["a"], e["b"]):
            for v in chunk:
                h = _fnv_f32(h, v)
    return h


def _normalize(spec):
    layers = int(spec.get("layers", 0))
    if layers <= 0:
        raise ValueError("a spec needs the handle's block count in `layers`")
    out = []
    seen = set()
    for raw in spec.get("entries", []):
        target = raw["target"]
        target = TARGETS[target] if isinstance(target, str) else int(target)
        kind = raw["kind"]
        kind = KINDS[kind] if isinstance(kind, str) else int(kind)
        if target not in TARGET_NAMES or kind not in KIND_NAMES:
            raise ValueError("unknown target/kind in %r" % (raw,))
        layer = int(raw["layer"])
        if not 0 <= layer < layers:
            raise ValueError("layer %d outside %d" % (layer, layers))
        if (layer, target) in seen:
            raise ValueError("duplicate entry for layer %d target %d"
                             % (layer, target))
        seen.add((layer, target))
        in_dim = int(raw["in_dim"])
        out_dim = int(raw["out_dim"])
        rows = int(raw.get("rows", 2 if kind == KINDS["film"] else
                          (out_dim if kind == KINDS["lowrank"] else 1)))
        rank = int(raw.get("rank", 1))
        cols = int(raw.get("cols", in_dim if kind == KINDS["lowrank"]
                          else out_dim))
        bias, scale, shift, a, b = _chunks(
            kind, raw["data"], rows, rank, cols, in_dim, out_dim)
        out.append({"layer": layer, "target": target, "kind": kind,
                    "gate": float(raw.get("gate", 1.0)),
                    "in_dim": in_dim, "out_dim": out_dim, "rank": rank,
                    "rows": rows, "cols": cols,
                    "bias": bias, "scale": scale, "shift": shift, "a": a,
                    "b": b})
    return layers, out


def encode(spec):
    """A spec dict (`layers`, `entries`) as RBIJ v1 bytes."""
    layers, entries = _normalize(spec)
    ordered = sorted(entries, key=lambda e: (e["layer"], e["target"]))
    body = bytearray()
    for e in ordered:
        payload = (e["bias"] + e["scale"] + e["shift"] + e["a"] + e["b"])
        body += struct.pack("<III f IIII", e["layer"], e["target"], e["kind"],
                            e["gate"], e["in_dim"], e["out_dim"], e["rank"],
                            len(payload))
        body += struct.pack("<%df" % len(payload), *payload)
    head = MAGIC + struct.pack("<II Q", VERSION, len(ordered),
                               digest_of(ordered, layers))
    return bytes(head + body)


def decode(blob, layers=None):
    """Parse RBIJ v1 bytes; verify the digest. Returns (layers, entries)."""
    blob = bytes(blob)
    if len(blob) < 20 or blob[:4] != MAGIC:
        raise ValueError("not an RBIJ payload")
    version, count, digest = struct.unpack_from("<IIQ", blob, 4)
    if version != VERSION:
        raise ValueError("RBIJ version %d, expected %d" % (version, VERSION))
    at = 20
    entries = []
    for _ in range(count):
        if len(blob) < at + 32:
            raise ValueError("truncated RBIJ entry")
        layer, target, kind, gate, in_dim, out_dim, rank, n = \
            struct.unpack_from("<III f IIII", blob, at)
        at += 32
        if len(blob) < at + 4 * n:
            raise ValueError("truncated RBIJ payload")
        data = list(struct.unpack_from("<%df" % n, blob, at))
        at += 4 * n
        bias, scale, shift, a, b = _chunks(
            kind, data, out_dim if kind == KINDS["lowrank"] else
            (2 if kind == KINDS["film"] else 1),
            rank, in_dim if kind == KINDS["lowrank"] else out_dim,
            in_dim, out_dim)
        entries.append({"layer": layer, "target": target, "kind": kind,
                        "gate": gate, "in_dim": in_dim, "out_dim": out_dim,
                        "rank": rank, "bias": bias, "scale": scale,
                        "shift": shift, "a": a, "b": b})
    if at != len(blob):
        raise ValueError("%d trailing RBIJ bytes" % (len(blob) - at))
    want_layers = layers if layers is not None else \
        (max((e["layer"] for e in entries), default=-1) + 1)
    if digest_of(entries, want_layers) != digest:
        raise ValueError("RBIJ digest does not match its body")
    return want_layers, entries


def spec_of(entries):
    """A JSON-able spec from decoded entries (for roundtrip tests)."""
    out = []
    for e in entries:
        data = e["bias"] + e["scale"] + e["shift"] + e["a"] + e["b"]
        out.append({"layer": e["layer"], "target": e["target"],
                    "kind": e["kind"], "gate": e["gate"],
                    "in_dim": e["in_dim"], "out_dim": e["out_dim"],
                    "rank": e["rank"], "data": data})
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", help="JSON spec {layers, entries}")
    ap.add_argument("--out", help="write RBIJ bytes here")
    ap.add_argument("--inspect", help="read and summarize an RBIJ file")
    args = ap.parse_args(argv)
    if args.spec:
        spec = json.load(open(args.spec, "r", encoding="utf-8"))
        blob = encode(spec)
        if args.out:
            with open(args.out, "wb") as fh:
                fh.write(blob)
        print("wrote %d bytes, %d entries" % (len(blob), len(spec["entries"])))
        return 0
    if args.inspect:
        layers, entries = decode(open(args.inspect, "rb").read())
        print(json.dumps({"layers": layers,
                          "entries": spec_of(entries)}, indent=1))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
