"""Put newly trained weights into an existing ONNX export, in place. No torch, no onnx package.

    python -m scripts.onnx_weights OLD.safetensors NEW.safetensors ONNX_DIR

OLD holds the weights the export was made from. Each tensor in the graph is found by its old
bytes (as it is, or transposed: exported MatMul weights are), and overwritten with the new
ones. Shapes cannot change. A trained weight that is nowhere in the graph is an error.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def _varint(buf, at):
    value = shift = 0
    while True:
        byte = buf[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, at
        shift += 7


def _fields(buf, start, end):
    """(field number, wire type, value or (start, end) of its bytes) of one protobuf message."""
    at = start
    while at < end:
        key, at = _varint(buf, at)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, at = _varint(buf, at)
        elif wire == 2:
            size, at = _varint(buf, at)
            value, at = (at, at + size), at + size
        else:
            size = 8 if wire == 1 else 4
            value, at = (at, at + size), at + size
        yield field, wire, value


def initializers(model: Path):
    """(name, file, offset, length) of every float initializer's bytes."""
    buf = model.read_bytes()
    graph = next(v for f, w, v in _fields(buf, 0, len(buf)) if f == 7 and w == 2)
    for field, _, span in _fields(buf, *graph):
        if field != 5:
            continue
        name, kind, raw, external = "", 0, None, {}
        for f, _, v in _fields(buf, *span):
            if f == 2:
                kind = v
            elif f == 8:
                name = buf[v[0]:v[1]].decode()
            elif f == 9:
                raw = v
            elif f == 13:
                pair = {k: buf[x[0]:x[1]].decode() for k, _, x in _fields(buf, *v)}
                external[pair[1]] = pair.get(2, "")
        if kind != 1:          # float32 only
            continue
        if raw is not None:
            yield name, model, raw[0], raw[1] - raw[0]
        elif external:
            path = model.parent / external["location"]
            offset = int(external.get("offset", 0))
            yield name, path, offset, int(external.get("length", path.stat().st_size - offset))


def fused(state: dict) -> dict:
    """The optimizer's attention op holds query, key and value side by side: one weight and one
    bias per layer. They are listed here under the same names for old and new weights."""
    out = dict(state)
    for name in state:
        if not name.endswith(".attention.self.query.weight"):
            continue
        base = name[:-len("query.weight")]
        for part, join in (("weight", lambda a: np.concatenate([x.T for x in a], axis=1)),
                           ("bias", np.concatenate)):
            keys = [base + kind + "." + part for kind in ("query", "key", "value")]
            out[base + "qkv." + part] = np.ascontiguousarray(join([state[k] for k in keys]))
    return out


def pieces(key: str, value: np.ndarray):
    """A tensor as the graph may hold it: whole and, for the looped head's per-pass weights,
    one slice per pass."""
    yield None, value
    if key in ("loop.step", "loop.down", "loop.up"):
        for k in range(len(value)):
            yield k, np.ascontiguousarray(value[k])


def patch(old: dict, new: dict, folder: Path) -> int:
    """Replace `old` weights by `new` in `folder/model.onnx`; returns how many tensors changed."""
    old, new = fused(old), fused(new)
    changed = {k: v for k, v in old.items() if k in new and not np.array_equal(v, new[k])}
    wanted: dict = {}
    for key, value in changed.items():
        if value.shape != new[key].shape:
            raise ValueError("%s changed shape %s -> %s" % (key, value.shape, new[key].shape))
        value = value.astype(np.float32)
        for at, part in pieces(key, value):
            wanted[part.tobytes()] = (key, at, False)
            if part.ndim == 2:
                wanted.setdefault(np.ascontiguousarray(part.T).tobytes(), (key, at, True))
    writes, found = [], set()
    for _, path, offset, length in initializers(folder / "model.onnx"):
        with open(path, "rb") as handle:
            handle.seek(offset)
            hit = wanted.get(handle.read(length))
        if hit is None:
            continue
        key, at, transposed = hit
        value = new[key].astype(np.float32)
        if at is not None:
            value = value[at]
        writes.append((path, offset, np.ascontiguousarray(value.T if transposed else value).tobytes()))
        found.add((key, at))
    # a tensor counts as found whole, or slice by slice
    found = {key for key in changed if (key, None) in found
             or len(list(pieces(key, changed[key]))) > 1
             and all((key, k) in found for k, _ in pieces(key, changed[key]) if k is not None)}
    # query, key and value are in the graph either one by one or fused
    for key in [k for k in changed if ".attention.self.qkv." in k]:
        parts = [key.replace("qkv", kind) for kind in ("query", "key", "value")]
        if key in found:
            found.update(parts)
        elif all(p in found for p in parts):
            found.add(key)
    # the pooler is not part of the encoder graph: it travels with the head weights
    missing = sorted(k for k in set(changed) - found if not k.startswith("pooler."))
    if missing:
        raise ValueError("not found in the ONNX graph: %s" % ", ".join(missing[:5]))
    for path, offset, data in writes:
        with open(path, "r+b") as handle:
            handle.seek(offset)
            handle.write(data)
    return len(writes)


if __name__ == "__main__":
    old_path, new_path, folder = map(Path, sys.argv[1:])
    print("tensors written:", patch(load_file(old_path), load_file(new_path), folder))
