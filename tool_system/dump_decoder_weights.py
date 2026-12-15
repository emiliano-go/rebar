"""Dump an intent checkpoint to the flat binary the Rust decoder reads.

The binary is deliberately dumb: a magic, a tensor count, then for each tensor
its name, its shape and its little-endian f32 payload. No pickle, no library,
so the reader is a hundred lines of Rust with no dependencies. Names are kept
because a port that silently loads the wrong tensor is the failure mode this
whole exercise is about.

    python3 dump_decoder_weights.py /data/ornith-byte/rebar8_intent.pt out.bin
"""
import json
import math
import os
import struct
import sys

MAGIC = b"RBW1"
# The sidecar format this writes. A reader that needs a newer field checks
# this instead of guessing from a missing key.
SIDECAR_VERSION = 3
# The geometry every published arm used. A checkpoint records its own in
# `arm_kw`; these are the fallback for one written before it did.
DEFAULT_WINDOW = 128
DEFAULT_TILE = 64
DEFAULT_BAND = 64
# The index's value mode as the Rust decoder numbers it. The arm records the
# name (arm_kw is human-written training config); the dump records the number
# because RBW1 carries f32 only and the sidecar has to stay plain JSON.
INDEX_MODES = {"tile": 0, "byte": 1, "logit": 2, "next": 3}


def geometry_of(blob):
    """The geometry a checkpoint was trained with.

    The port used to hardcode 64/64 and take the window from the environment,
    so an arm trained at 32/32 ran as 128/64. The values ride in the dump as
    `__geometry.*` tensors (the Rust decoder reads them) and in the sidecar
    (the Python loader checks them against the dump before trusting it).
    """
    arm = blob.get("arm_kw") if isinstance(blob, dict) else None
    arm = arm if isinstance(arm, dict) else {}

    def pick(name, default):
        value = arm.get(name, default)
        try:
            value = int(value)
        except (TypeError, ValueError):
            raise SystemExit("checkpoint %s is not an integer: %r" % (name, value))
        if value < 1:
            raise SystemExit("checkpoint %s must be positive, not %d" % (name, value))
        return value

    window = pick("window", DEFAULT_WINDOW)
    tile = pick("tile", DEFAULT_TILE)
    band = pick("band", DEFAULT_BAND)
    # The tile join's carry and the pointer head's reach are geometry too:
    # without them a pointer arm attends over a stub of the document.
    win_kv = pick("win_kv", window)
    carry = pick("carry", win_kv)
    geom = {"window": window, "tile": tile, "band": band,
            "win_kv": win_kv, "carry": carry}

    # Geometry the summarised carry and the copy path read. A zero would be
    # read by the Rust side as a missing value (geometry_value refuses it),
    # so an absent or zero count is simply not recorded.
    def optional(name, minimum=1):
        if name not in arm or arm.get(name) is None:
            return None
        try:
            value = int(arm[name])
        except (TypeError, ValueError):
            raise SystemExit("checkpoint %s is not an integer: %r"
                             % (name, arm[name]))
        if value < minimum:
            raise SystemExit("checkpoint %s must be >= %d, not %d"
                             % (name, minimum, value))
        return value

    summary_tiles = optional("summary_tiles", 0)
    if summary_tiles:
        geom["summary_tiles"] = summary_tiles
        geom["summary_rate"] = optional("summary_rate", 0) or 2
    sink_tiles = optional("sink_tiles", 0)
    if sink_tiles:
        geom["sink_tiles"] = sink_tiles
    # The index/copy key width, 8 unless the arm was trained wider.
    geom["key_order"] = pick("key_order", 8) if "key_order" in arm else 8

    # How the persistent index is read: the value mode, the weight its read is
    # added with, and the way count of its table. Each is written only when the
    # arm records it, so a dump from an arm that predates them is unchanged;
    # the Rust decoder's defaults (tile, 4.0, 1-way) are the old behaviour.
    def present(name):
        return name in arm and arm.get(name) is not None

    if present("index_val"):
        value = arm["index_val"]
        if isinstance(value, str):
            mode = INDEX_MODES.get(value.strip().lower())
            if mode is None:
                raise SystemExit(
                    "checkpoint index_val is not one of %s: %r"
                    % ("/".join(INDEX_MODES), value))
        else:
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise SystemExit("checkpoint index_val is not a mode: %r"
                                 % (value,))
            if not math.isfinite(number) or number != int(number):
                raise SystemExit("checkpoint index_val is not a mode: %r"
                                 % (value,))
            mode = int(number)
            if mode not in INDEX_MODES.values():
                raise SystemExit("checkpoint index_val is not a mode: %r"
                                 % (value,))
        geom["index_val"] = mode
    if present("index_w"):
        try:
            index_w = float(arm["index_w"])
        except (TypeError, ValueError):
            raise SystemExit("checkpoint index_w is not a number: %r"
                             % (arm["index_w"],))
        if not math.isfinite(index_w):
            raise SystemExit("checkpoint index_w is not finite: %r"
                             % (arm["index_w"],))
        geom["index_w"] = index_w
    if present("index_ways"):
        try:
            ways = float(arm["index_ways"])
        except (TypeError, ValueError):
            raise SystemExit("checkpoint index_ways is not a number: %r"
                             % (arm["index_ways"],))
        if not math.isfinite(ways) or ways != int(ways) \
                or int(ways) not in (1, 2):
            raise SystemExit("checkpoint index_ways must be 1 or 2, not %r"
                             % (arm["index_ways"],))
        geom["index_ways"] = int(ways)
    # The residual engram's orders cannot be recovered from its weights: the
    # same three tables could have been trained at (2, 3, 4) or (2, 4, 6).
    # The Rust reader falls back to (2, 3, ...) when the dump has no entry, so
    # an arm with custom orders would be served the wrong hashes. Record them
    # as a vector tensor when the arm records them; the additive logit engram
    # has no residual hook, so its orders are not geometry.
    orders = _engram_orders(blob, arm)
    if orders:
        geom["engram_orders"] = orders
    return geom


def _engram_orders(blob, arm):
    """arm_kw["engram_orders"] as a list of positive ints, or None.

    Only the residual engram (`engram.proj.weight`) reads this geometry. The
    additive logit engram (`engram.proj.<i>.weight`) is projected straight
    into the vocabulary by the Rust prior and has no residual hook, so writing
    the orders for it would put a dead tensor in every dump.
    """
    raw = arm.get("engram_orders") if isinstance(arm, dict) else None
    if raw is None:
        return None
    state = blob.get("model") if isinstance(blob, dict) else None
    if isinstance(state, dict):
        for key in state:
            parts = str(key).split(".")
            if (len(parts) > 2 and parts[0] == "engram" and parts[1] == "proj"
                    and parts[2].isdigit()):
                return None
    if isinstance(raw, str):
        raw = [part for part in raw.split(",") if part.strip()]
    try:
        nums = [float(o) for o in raw]
    except (TypeError, ValueError):
        raise SystemExit(
            "checkpoint engram_orders is not a list of integers: %r"
            % (arm.get("engram_orders"),))
    if any(not math.isfinite(o) or o != int(o) for o in nums):
        raise SystemExit(
            "checkpoint engram_orders is not a list of integers: %r"
            % (arm.get("engram_orders"),))
    orders = [int(o) for o in nums]
    if not orders or any(o < 1 for o in orders):
        raise SystemExit(
            "checkpoint engram_orders must be positive integers: %r"
            % (orders,))
    return orders


def json_safe(value):
    """A JSON-serializable copy of a checkpoint metadata value.

    arm_kw is written by training code and can hold tensors or other objects;
    the sidecar must stay plain JSON so a Rust-only process can read it with
    no library at all.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return repr(value)


def features_of(blob, state_dict):
    """The arm features a serving process needs, decided without torch.

    `backend()` asks whether the arm has a pointer head, a trace format, a
    copy gate, an index state or a think recipe. Each answer lives either in
    arm_kw or in the tensor names, and recording them here is what lets a
    Rust-only process decide its backend from the sidecar instead of loading
    the checkpoint with torch.
    """
    arm = blob.get("arm_kw") if isinstance(blob, dict) else None
    arm = arm if isinstance(arm, dict) else {}

    def flag(name):
        try:
            return bool(int(arm.get(name, 0) or 0))
        except (TypeError, ValueError):
            return False

    try:
        summary_tiles = int(arm.get("summary_tiles", 0) or 0)
    except (TypeError, ValueError):
        summary_tiles = 0
    return {
        "pointer_head": flag("pointer_head"),
        "trace_format": flag("trace_format"),
        "copy_gate": any(str(k).startswith("copy_gate.") for k in state_dict),
        "index": index_state_of(blob) is not None,
        "think": json_safe(arm.get("think")),
        "summary_tiles": summary_tiles,
        "engram": any(str(k).startswith("engram.") for k in state_dict),
    }


INDEX_TENSORS = ("table", "seen", "fp", "age", "pos")
# An int64 is written as four 16-bit chunks beside its rounded f32 copy: an
# f32 keeps 24 mantissa bits, a 16-bit chunk is exact in it, and four chunks
# carry every int64 bit.
LIMB_BITS = 16
LIMBS = 64 // LIMB_BITS


def index_state_of(blob):
    """The persistent index carried by a checkpoint, or None.

    "index_state" is what the trainer writes; "index" is the key an older
    writer used. One reader for both, so a dump does not depend on which
    generation produced the checkpoint.
    """
    if not isinstance(blob, dict):
        return None
    state = blob.get("index_state")
    if state is None:
        state = blob.get("index")
    return state if isinstance(state, dict) else None


def i64_limbs(value, torch):
    """The exact int64 value as four 16-bit limbs, low first.

    RBW1 carries f32 only, and an f32 keeps 24 mantissa bits: an 8-gram key
    near 2**60 is rounded by the cast, so a loaded fingerprint never equals
    the key again and the index silently degrades to index-less. The shift is
    arithmetic and the mask keeps the low bits, so a negative value comes out
    as its two's-complement chunks and round-trips.
    """
    v = value.detach().to("cpu", torch.int64)
    mask = torch.tensor(0xFFFF, dtype=torch.int64)
    return [(v >> (LIMB_BITS * i)) & mask for i in range(LIMBS)]


def index_tensors_of(state, torch):
    """[(name, shape, payload)] for the persistent index's saved fields.

    The dump is f32-only, so each int64 field keeps its rounded f32 tensor (a
    reader that predates the limbs still finds the old shape) AND gets four
    exact 16-bit limb tensors `__i64.index_state.<name>.0..3`. The eviction
    clock is a scalar and keeps riding in the geometry block as
    __geometry.index_tick, with the same four limbs beside it. Table width and
    depth are inferred by the reader from the table's shape.
    """
    out = []
    if not isinstance(state, dict):
        return out
    for name in INDEX_TENSORS:
        value = state.get(name)
        if not torch.is_tensor(value):
            continue
        t = value.detach().to(torch.float32).contiguous()
        out.append(("index_state." + name, tuple(t.shape),
                    t.numpy().tobytes()))
        for i, limb in enumerate(i64_limbs(value, torch)):
            limb = limb.to(torch.float32).contiguous()
            out.append(("__i64.index_state.%s.%d" % (name, i),
                        tuple(limb.shape), limb.numpy().tobytes()))
    tick = state.get("tick")
    if tick is not None:
        tick_t = torch.as_tensor(tick).detach().to("cpu", torch.int64).reshape(1)
        try:
            tick_f = float(tick)
        except (TypeError, ValueError):
            tick_f = float(tick_t.item())
        out.append(("__geometry.index_tick", (1,), struct.pack("<f", tick_f)))
        for i, limb in enumerate(i64_limbs(tick_t, torch)):
            limb = limb.to(torch.float32).contiguous()
            out.append(("__i64.index_state.tick.%d" % i, (1,),
                        limb.numpy().tobytes()))
    return out


def main(argv):
    import torch  # lazy: the geometry helpers above stay importable without it

    src = argv[1] if len(argv) > 1 else "/data/ornith-byte/rebar8_intent.pt"
    dst = argv[2] if len(argv) > 2 else src + ".rs.bin"
    blob = torch.load(src, map_location="cpu", weights_only=True)
    sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob

    tensors = []
    for name, value in sd.items():
        if not torch.is_tensor(value):
            continue
        t = value.detach().to(torch.float32).contiguous()
        tensors.append((name, tuple(t.shape), t.numpy().tobytes()))
    index_state = index_state_of(blob)
    tensors.extend(index_tensors_of(index_state, torch))
    geom = geometry_of(blob)
    for name in sorted(geom):
        value = geom[name]
        if isinstance(value, (list, tuple)):
            # A vector entry (the engram's orders): one f32 per element and a
            # [n] shape, so the reader can tell [2, 4] from the scalar 2.
            shape = (len(value),)
            payload = struct.pack("<%df" % len(value),
                                  *[float(v) for v in value])
        else:
            # f32 is exact for every plausible geometry (integers below
            # 2**24), and the dump's format is f32-only by design.
            shape = (1,)
            payload = struct.pack("<f", float(value))
        tensors.append(("__geometry." + name, shape, payload))
    tensors.sort()

    with open(dst, "wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<I", len(tensors)))
        for name, shape, payload in tensors:
            raw = name.encode()
            fh.write(struct.pack("<I", len(raw)))
            fh.write(raw)
            fh.write(struct.pack("<I", len(shape)))
            for dim in shape:
                fh.write(struct.pack("<I", dim))
            fh.write(struct.pack("<I", len(payload) // 4))
            fh.write(payload)
    total = sum(len(p) for _, _, p in tensors) // 4
    meta = {
        "sidecar_version": SIDECAR_VERSION,
        "ckpt": os.path.abspath(src),
        "size": os.path.getsize(src),
        "mtime_ns": os.stat(src).st_mtime_ns,
        "index": index_state is not None,
        "tensors": len(tensors),
        "floats": total,
        "torch": torch.__version__,
        "geometry": geom,
        # The arm record and the features a serving process decides from:
        # a Rust-only process reads this file, never torch.
        "arm": json_safe(blob.get("arm_kw") if isinstance(blob, dict) else {}),
        "features": features_of(blob, sd),
    }
    sidecar = dst[:-4] + ".json" if dst.endswith(".bin") else dst + ".json"
    with open(sidecar, "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
    print("wrote %s: %d tensors, %d floats" % (dst, len(tensors), total))
    print("geometry: window %d, tile %d, band %d (win_kv %d, carry %d)"
          % (geom["window"], geom["tile"], geom["band"],
             geom["win_kv"], geom["carry"]))
    print("wrote %s: %s" % (sidecar,
                            "index checkpoint (served only by a Rust library "
                            "that reports the index feature)"
                            if meta["index"] else "weights-only doctrine"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
