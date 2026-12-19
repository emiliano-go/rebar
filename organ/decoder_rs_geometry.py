"""decoder_rs submodule: decoder_rs_geometry (split of decoder_rs.py)."""
import ctypes
import json
import math
import os
import struct

VOCAB = 260

EOT = 256

ABI_VERSION = 7

FEATURE_POINTER = 256

FEATURE_THINK = 512

FEATURE_COPY_GATE = 1024

FEATURE_INDEX = 2048

FEATURE_ENGRAM = 4096

FEATURE_SUMMARIES = 8192

# CrossFusion injector: capability when decoder-rs is built with the
# `cross-fusion` cargo feature, activation through rb_set_features.
FEATURE_CROSS_FUSION = 16384

# General per-session injection (decoder-rs/src/injection.rs): capability is
# always reported; activation is this bit in the active mask, so a handle
# that never opts in is the exact baseline.
FEATURE_INJECTION = 32768

THINK_MODES = {"off": 0, "naive": 1, "damped": 2, "damped_layer": 3}

DEFAULT_WINDOW = 128

DEFAULT_TILE = 64

DEFAULT_BAND = 64

GEOMETRY_KEYS = ("window", "tile", "band")

GEOMETRY_VECTORS = ("engram_orders",)

_UNSET = object()

def _bind(lib, name, argtypes=None, restype=_UNSET):
    """The library's symbol `name` with its ABI, or None when it is absent.

    Feature detection by getattr: a library built before a symbol existed
    simply lacks it, and the caller falls back instead of failing to load.
    `argtypes`/`restype` are declared here rather than at each call site so one
    table describes the ABI this module assumes.

    `restype` defaults to "leave ctypes' own default", so a caller can pass an
    explicit None for a void function (rb_snap_free) without that meaning
    "unspecified".
    """
    fn = getattr(lib, name, None)
    if fn is None:
        return None
    if argtypes is not None:
        fn.argtypes = argtypes
    if restype is not _UNSET:
        fn.restype = restype
    return fn

def _pick_masked(lg, keep):
    """(best token, its log-softmax) over the allowed entries of a row.

    The same rule `_pick_np_raw` in organ/decoder.py applies, including the
    first-wins tie break and a normalizer over the allowed entries only, so a
    native `rb_step_pick` and this fallback are interchangeable. `keep` is
    None (everything allowed) or a byte mask.
    """
    n = len(lg)
    best, bestv = 0, None
    for i in range(n):
        if keep is None or keep[i]:
            v = lg[i]
            if bestv is None or v > bestv:
                best, bestv = i, v
    if bestv is None:
        # Nothing allowed: the grammar path treats this as termination, and
        # EOT is the byte it terminates with.
        return (EOT if EOT < n else 0), 0.0
    vals = lg if keep is None else [lg[i] for i in range(n) if keep[i]]
    top = max(vals)
    lse = top + math.log(sum(math.exp(v - top) for v in vals))
    return best, float(lg[best] - lse)

def _think_args(cfg):
    """(mode, steps, anchor, lo, hi) as rb_set_think takes them.

    `cfg` is None (off), a tuple shaped like organ.decoder._think_cfg -
    (mode, steps, anchor, lo, hi) with a mode name or number and None for
    the layer bounds outside layer mode - or a dict with those keys. The
    library validates the values; this only normalises the representation.
    """
    if not cfg:
        return 0, 1, 0.0, -1, -1
    if isinstance(cfg, dict):
        mode = cfg.get("mode", "off")
        steps = cfg.get("steps", 1)
        anchor = cfg.get("anchor", 0.0)
        lo, hi = cfg.get("lo"), cfg.get("hi")
    else:
        parts = list(cfg) + [None] * (5 - len(cfg))
        mode, steps, anchor, lo, hi = parts[:5]
    if not isinstance(mode, int):
        mode = THINK_MODES.get(str(mode), 0)
    if mode <= 0:
        return 0, 1, 0.0, -1, -1
    try:
        steps = max(1, int(steps or 1))
    except (TypeError, ValueError):
        steps = 1
    try:
        anchor = float(anchor or 0.0)
    except (TypeError, ValueError):
        anchor = 0.0
    try:
        lo = -1 if lo is None else int(lo)
        hi = -1 if hi is None else int(hi)
    except (TypeError, ValueError):
        lo, hi = -1, -1
    return int(mode), steps, anchor, lo, hi

def weights_for(ckpt, dump=None):
    """The dump selected for this checkpoint.

    `dump` is the profile's explicit choice; without it the side-by-side
    convention applies. Naming the file here rather than at each call site is
    what keeps the freshness check, the sidecar and the Rust open looking at
    the same artifact when a profile keeps its dump outside the model
    directory.
    """
    return dump or (ckpt + ".rs.bin")

def sidecar_for(ckpt, dump=None):
    """The sidecar of the selected dump: ``foo.rs.bin`` -> ``foo.rs.json``."""
    return os.path.splitext(weights_for(ckpt, dump))[0] + ".json"

def describe(ckpt, dump=None):
    """The sidecar as a dict, or None when it is missing or unreadable."""
    try:
        with open(sidecar_for(ckpt, dump)) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None

def geometry_of(meta):
    """The geometry a sidecar records, or None when it is missing or unusable.

    A sidecar written before geometry was recorded has no entry, and the Rust
    path refuses it rather than serving the old 128/64/64 constants for a
    checkpoint trained at another reach.
    """
    if not isinstance(meta, dict):
        return None
    raw = meta.get("geometry")
    if not isinstance(raw, dict):
        return None
    out = {}
    for key in GEOMETRY_KEYS:
        try:
            value = int(raw[key])
        except (KeyError, TypeError, ValueError):
            return None
        if value < 1:
            return None
        out[key] = value
    # Optional geometry (summarised carry, copy key width, ...) is validated
    # when both records carry it: a stale sidecar must not describe a
    # different reach than the dump it sits beside.
    for key in ("win_kv", "carry", "summary_tiles", "summary_rate",
                "sink_tiles", "key_order"):
        if key in raw:
            try:
                out[key] = int(raw[key])
            except (TypeError, ValueError):
                return None
    # The index read's geometry: value mode (0 tile, 1 byte, 2 logit, 3 next),
    # the weight its read is added with, and the table's way count. A mode this
    # loader does not know, or a way count outside 1/2, is a sidecar it cannot
    # describe - refuse it rather than hand Rust a number it would misread.
    for key in ("index_val", "index_ways"):
        if key in raw:
            try:
                out[key] = int(raw[key])
            except (TypeError, ValueError):
                return None
    if "index_val" in out and out["index_val"] not in (0, 1, 2, 3):
        return None
    if "index_ways" in out and out["index_ways"] not in (1, 2):
        return None
    if "index_w" in raw:
        try:
            index_w = float(raw["index_w"])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(index_w):
            return None
        # The dump carries f32; round the sidecar's double the same way so
        # fresh() compares the value the reader will actually get back.
        out["index_w"] = struct.unpack("<f", struct.pack("<f", index_w))[0]
    # Vector geometry: a non-empty list of positive integers. A scalar, a
    # string or a fractional element is a sidecar this loader cannot describe,
    # so it is refused rather than compared as a truncation.
    for key in GEOMETRY_VECTORS:
        if key not in raw:
            continue
        value = raw[key]
        if (isinstance(value, (str, bytes))
                or not isinstance(value, (list, tuple))):
            return None
        try:
            nums = [float(v) for v in value]
        except (TypeError, ValueError):
            return None
        if not nums or any(v < 1 or v != int(v) for v in nums):
            return None
        out[key] = tuple(int(v) for v in nums)
    return out

def dumped_geometry(path):
    """The `__geometry.*` entries in an RBW1 dump, or None when it has none.

    Walks the tensor headers only - an ordinary tensor's payload is skipped
    with a seek, never read - so geometry is found wherever it sorts in the
    12 MB file.
    """
    found = {}
    try:
        with open(path, "rb") as fh:
            if fh.read(4) != b"RBW1":
                return None
            raw = fh.read(4)
            if len(raw) != 4:
                return None
            count = struct.unpack("<I", raw)[0]
            for _ in range(count):
                raw = fh.read(4)
                if len(raw) != 4:
                    return None
                name = fh.read(struct.unpack("<I", raw)[0]).decode("utf-8", "replace")
                raw = fh.read(4)
                if len(raw) != 4:
                    return None
                for _ in range(struct.unpack("<I", raw)[0]):
                    fh.read(4)
                raw = fh.read(4)
                if len(raw) != 4:
                    return None
                n = struct.unpack("<I", raw)[0]
                if not name.startswith("__geometry."):
                    # Headers are cheap to walk (the payload is not read):
                    # keep looking instead of assuming geometry sorts first.
                    fh.seek(n * 4, os.SEEK_CUR)
                    continue
                payload = fh.read(n * 4)
                if n < 1 or len(payload) != n * 4:
                    return None
                values = struct.unpack("<%df" % n, payload)
                # Whole numbers stay ints (every geometry field but index_w is
                # one); a fractional index_w keeps the f32 value the dump
                # actually carries so fresh() can compare it exactly. A
                # vector entry keeps every element: [2, 4] must not read as 2.
                def norm(v):
                    return int(v) if v.is_integer() else v
                found[name[len("__geometry."):]] = (
                    norm(values[0]) if n == 1
                    else tuple(norm(v) for v in values))
    except (OSError, struct.error):
        return None
    return found or None

def fresh(ckpt, allow_index=False, dump=None):
    """Whether a dump exists that belongs to exactly this checkpoint.

    Identity is (size, mtime_ns) rather than a hash: the same pair the decode
    cache already keys on, and it costs one stat instead of reading 12 MB.
    Geometry is checked separately because a sidecar can be stale without the
    checkpoint having changed: the dump records the arm's geometry and the
    sidecar must agree with it, or the Rust path would run one arm's tile clock
    over another arm's weights.

    An index checkpoint is refused by default: a library from before the
    persistent-index stage would open the dump and decode without the index.
    `allow_index` lets the caller opt in after checking the library's
    rb_features for FEATURE_INDEX - decoder.py's backend routing does exactly
    that, and keeps the torch path when the bit is absent.
    """
    meta = describe(ckpt, dump)
    geom = geometry_of(meta)
    if not geom:
        return False
    try:
        st = os.stat(ckpt)
    except OSError:
        return False
    if not (meta.get("size") == st.st_size
            and meta.get("mtime_ns") == st.st_mtime_ns
            and (allow_index or not meta.get("index"))
            and os.path.exists(weights_for(ckpt, dump))):
        return False
    dumped = dumped_geometry(weights_for(ckpt, dump))
    if not dumped:
        return False
    if not all(dumped.get(key) == geom[key] for key in GEOMETRY_KEYS):
        return False
    # Every geometry key the sidecar records must also be in the dump. A
    # sidecar can be newer than the dump beside it (the checkpoint identity is
    # unchanged), and treating a missing dump entry as "agrees" would let a
    # stale sidecar describe a longer pointer reach than the Rust decoder
    # actually runs. A dump that cannot answer falls back to torch instead.
    return all(key in dumped and dumped[key] == value
               for key, value in geom.items())

class SampleOpts(ctypes.Structure):
    """The C layout of decoder-rs's RbSampleOpts."""
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("seed", ctypes.c_uint64),
        ("max_new", ctypes.c_size_t),
    ]

class PrefixStats(ctypes.Structure):
    """The C layout of decoder-rs's RbPrefixStats."""
    _fields_ = [
        ("puts", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("disk_hits", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("corruption", ctypes.c_uint64),
        ("refused", ctypes.c_uint64),
        ("entries", ctypes.c_uint64),
        ("pages", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
        ("dedup_saved", ctypes.c_uint64),
        ("disk_bytes", ctypes.c_uint64),
    ]

class MaskDfa(ctypes.Structure):
    """The C layout of decoder-rs's RbMaskDfa: an immutable byte DFA.

    `term` is n_states bytes, `allowed` n_states*32 bits (bit i of state s
    allows byte i) and `trans` n_states*256 u32 next-state ids (0xFFFFFFFF is
    a dead transition).
    """
    _fields_ = [
        ("n_states", ctypes.c_size_t),
        ("start", ctypes.c_size_t),
        ("term", ctypes.POINTER(ctypes.c_uint8)),
        ("allowed", ctypes.POINTER(ctypes.c_uint8)),
        ("trans", ctypes.POINTER(ctypes.c_uint32)),
    ]

class MaskDfaTable:
    """Owns the buffers a MaskDfa points at; keep it alive during the call."""

    def __init__(self, n_states, start, term, allowed, trans):
        self.n_states = int(n_states)
        self._term = (ctypes.c_uint8 * self.n_states)(*term)
        self._allowed = (ctypes.c_uint8 * (self.n_states * 32))(*allowed)
        self._trans = (ctypes.c_uint32 * (self.n_states * 256))(*trans)
        self.struct = MaskDfa(self.n_states, int(start), self._term,
                              self._allowed, self._trans)

    @classmethod
    def from_dfa(cls, dfa):
        """Flatten a ByteDFA-like object (mask(sid), step(sid, b)).

        The layout is the one `_masks`/`_trans` already have: per state the
        allowed byte ids and the termination flag, plus 256 transitions.
        """
        n = len(dfa)
        term = bytearray(n)
        allowed = bytearray(n * 32)
        trans = [0xFFFFFFFF] * (n * 256)
        for sid in range(n):
            ids, allow_term = dfa.mask(sid)
            term[sid] = 1 if allow_term else 0
            for b in ids:
                if 0 <= b < 256:
                    allowed[sid * 32 + b // 8] |= 1 << (b % 8)
                    nxt = dfa.step(sid, b)
                    if nxt is not None:
                        trans[sid * 256 + b] = nxt
        return cls(n, dfa.start, term, allowed, trans)

def check_abi(abi_version):
    """Raise unless `abi_version` is the ABI this module speaks.

    The Rust library and this binding ship together; a mismatch means one of
    them is from another build, and guessing which entry points survived is
    how an ABI collision turns into a silently wrong decode.
    """
    if int(abi_version) != ABI_VERSION:
        raise RuntimeError(
            "decoder-rs ABI %d, this binding speaks ABI %d; rebuild both"
            % (int(abi_version), ABI_VERSION))

