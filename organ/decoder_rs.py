"""The Rust decoder, reached through ctypes.

The library owns one model's KV window, tile bank and delta-rule memories. This
module gives it the shape the torch stepper already has - `chunk(tokens)` for a
prefill, `byte(token)` for one generated token - so `intent_decoder` can pick a
backend without touching its loop, grammar or cache.

No numpy either: a row is 260 floats and walking it is a loop, so a machine
with nothing installed but python can run the model - which is the whole point.

A dump is only used when its sidecar matches the checkpoint's own mtime and
size, and when the geometry in the sidecar matches the geometry recorded in the
dump itself. A retrained checkpoint, or one whose sidecar was edited or left
behind by an older dump, therefore selects the torch path instead of answering
from the previous model's arithmetic.
"""
import ctypes
import json
import math
import os
import struct

VOCAB = 260
# model/constants.py's EOT. Restated here so this module keeps its promise of
# needing nothing but the standard library on a machine with no torch.
EOT = 256
# The C ABI this module was written against (decoder-rs/src/lib.rs's
# ABI_VERSION). A library built for a different ABI may lay a struct out
# differently or drop an entry point this module calls, so it is refused at
# load time instead of being probed symbol by symbol: feature detection hides a
# *missing* entry point, never a *changed* one.
ABI_VERSION = 6
# Optional-feature capability bits reported by rb_features (ABI v3). The low
# bits describe the arithmetic the build can use; these are the ones serving
# routes on. A library built before a bit existed simply does not report it,
# and the caller falls back to torch for that feature.
FEATURE_POINTER = 256
FEATURE_THINK = 512
FEATURE_COPY_GATE = 1024
FEATURE_INDEX = 2048
FEATURE_ENGRAM = 4096
FEATURE_SUMMARIES = 8192
THINK_MODES = {"off": 0, "naive": 1, "damped": 2, "damped_layer": 3}
# The geometry every published arm used. The checkpoint's own values are in the
# dump and sidecar; these are the fallback for an old dump and for the Rust
# library's defaults.
DEFAULT_WINDOW = 128
DEFAULT_TILE = 64
DEFAULT_BAND = 64
GEOMETRY_KEYS = ("window", "tile", "band")
# Geometry entries whose payload is a vector rather than one scalar. The
# residual engram's orders ride as [n] f32: a reader that took only the first
# element would compare a prefix and accept a different order list.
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


class RustDecoder:
    """One model, one session of state.

    `step` advances the decoder by 1..band tokens and returns the logits for
    the last one. Calls must not cross a tile edge, which `chunk` below
    respects and `step` refuses. Both bounds come from the checkpoint's
    geometry, not from this module's constants.

    The row the library writes lives in one reusable buffer for the life of
    the decoder: `step_into` hands back a memoryview over it instead of a
    fresh list of 260 floats per byte, and `step` keeps the old list contract
    for callers that keep the row around. The optional symbols the Rust side
    grows later (`rb_step_all`, `rb_step_pick`, `rb_snapshot`/`rb_restore`/
    `rb_snap_free`) are detected with getattr, so an older library still
    loads and serves the subset it has.
    """

    def __init__(self, lib_path, weights_path, geometry=None):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.rb_vocab.restype = ctypes.c_uint32
        self.lib.rb_open.argtypes = [ctypes.c_char_p]
        self.lib.rb_open.restype = ctypes.c_void_p
        self.lib.rb_step.argtypes = [ctypes.c_void_p,
                                     ctypes.POINTER(ctypes.c_uint16),
                                     ctypes.c_size_t,
                                     ctypes.POINTER(ctypes.c_float)]
        self.lib.rb_step.restype = ctypes.c_int
        self.lib.rb_reset.argtypes = [ctypes.c_void_p]
        self.lib.rb_free.argtypes = [ctypes.c_void_p]
        self.lib.rb_position.argtypes = [ctypes.c_void_p]
        self.lib.rb_position.restype = ctypes.c_uint64
        self._abi = _bind(self.lib, "rb_abi_version", [], ctypes.c_uint32)
        self.abi_version = int(self._abi()) if self._abi is not None else 0
        if self.abi_version:
            check_abi(self.abi_version)
        self._step_all = _bind(
            self.lib, "rb_step_all",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
             ctypes.c_size_t, ctypes.POINTER(ctypes.c_float)],
            ctypes.c_int)
        # The whole-prompt entry points: the split at band and tile edges
        # happens in Rust, so a prefill is one crossing instead of one per
        # segment and no caller has to reimplement the split to stay batched.
        self._prefill = _bind(
            self.lib, "rb_prefill",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
             ctypes.c_size_t, ctypes.POINTER(ctypes.c_float)],
            ctypes.c_int)
        self._prefill_pick = _bind(
            self.lib, "rb_prefill_pick",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
             ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint8),
             ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float)],
            ctypes.c_int)
        # The mask is one byte per vocabulary entry (0 = masked out), the
        # picked token is a u16 (rb_step_pick's out_tok) and the logprob f32.
        self._step_pick = _bind(
            self.lib, "rb_step_pick",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
             ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint8),
             ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float)],
            ctypes.c_int)
        # Same pick plus narration telemetry: four f32 per position
        # (copy weight, source position, source mass, confidence).
        self._step_pick_trace = _bind(
            self.lib, "rb_step_pick_trace",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
             ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint8),
             ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float),
             ctypes.POINTER(ctypes.c_float)],
            ctypes.c_int)
        # The engine's own temperature/top-p draw, for a caller that asks for a
        # sample rather than a greedy byte; rb_sample is one call either way.
        self._sample = _bind(
            self.lib, "rb_sample",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
             ctypes.c_size_t, ctypes.POINTER(SampleOpts),
             ctypes.POINTER(ctypes.c_uint16),
             ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int)
        self._sample_masked = _bind(
            self.lib, "rb_sample_masked",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
             ctypes.c_size_t, ctypes.POINTER(SampleOpts),
             ctypes.POINTER(MaskDfa),
             ctypes.POINTER(ctypes.c_uint16),
             ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int)
        # The flagged variant: bit 0 batches grammar-forced runs. Absent on a
        # library from before the flag, where sample_masked ignores it.
        self._sample_masked_ex = _bind(
            self.lib, "rb_sample_masked_ex",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
             ctypes.c_size_t, ctypes.POINTER(SampleOpts),
             ctypes.POINTER(MaskDfa), ctypes.c_uint32,
             ctypes.POINTER(ctypes.c_uint16),
             ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int)
        self._snapshot = _bind(
            self.lib, "rb_snapshot",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int)
        self._restore = _bind(
            self.lib, "rb_restore", [ctypes.c_void_p, ctypes.c_void_p],
            ctypes.c_int)
        self._snap_free = _bind(
            self.lib, "rb_snap_free", [ctypes.c_void_p], None)
        self._features = _bind(
            self.lib, "rb_features", [ctypes.c_void_p], ctypes.c_uint32)
        self._set_think = _bind(
            self.lib, "rb_set_think",
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_float,
             ctypes.c_int, ctypes.c_int], ctypes.c_int)
        self._set_features = _bind(
            self.lib, "rb_set_features",
            [ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int)
        self._snaps = set()   # live snapshot pointers this decoder owns
        try:
            self.lib.rb_window.argtypes = [ctypes.c_void_p]
            self.lib.rb_window.restype = ctypes.c_uint64
        except AttributeError:
            # A library from before geometry was reported cannot be trusted to
            # run at the checkpoint's tile clock, so the torch path serves.
            raise RuntimeError(
                "this Rust library does not report its geometry; rebuild decoder-rs")
        if int(self.lib.rb_vocab()) != VOCAB:
            raise RuntimeError("the library serves %d tokens, not %d"
                               % (int(self.lib.rb_vocab()), VOCAB))
        self.geometry = dict(geometry or {"window": DEFAULT_WINDOW,
                                          "tile": DEFAULT_TILE,
                                          "band": DEFAULT_BAND})
        self.tile = int(self.geometry["tile"])
        self.band = int(self.geometry["band"])
        self.h = self.lib.rb_open(weights_path.encode())
        if not self.h:
            raise RuntimeError("rb_open refused %s" % weights_path)
        self.features = int(self._features(self.h)) if self._features else 0
        # What the caller has switched on. rb_features reports capability,
        # which set_features does not change; this mirrors the active mask so
        # set_copygate can flip one bit without knowing the others.
        self.active_features = self.features
        self.window = int(self.lib.rb_window(self.h))
        # RB_WINDOW is an explicit experiment override, so a difference there
        # is intended. Without it, the dump's window and the sidecar's must
        # agree or this is not the arm the sidecar describes.
        if (not os.environ.get("RB_WINDOW", "").strip()
                and self.window != int(self.geometry["window"])):
            raise RuntimeError("the dump carries window %d, not %d"
                               % (self.window, self.geometry["window"]))
        # One buffer, two faces: ctypes for the FFI call and a memoryview for
        # Python. A ctypes c_float array has no memoryview of its own on this
        # interpreter, so the storage is a bytearray and both faces are views
        # over it - no copy on either side.
        self._out_buf = bytearray(VOCAB * 4)
        self._out = (ctypes.c_float * VOCAB).from_buffer(self._out_buf)
        self._out_view = memoryview(self._out_buf).cast("f")
        self._tok_buf = bytearray(self.band * 2)
        self._toks = (ctypes.c_uint16 * self.band).from_buffer(self._tok_buf)
        self._mask_buf = bytearray(VOCAB)
        self._mask = (ctypes.c_uint8 * VOCAB).from_buffer(self._mask_buf)
        self._mask_allowed = VOCAB
        self._all_buf = bytearray(VOCAB * self.band * 4)
        self._out_all = (ctypes.c_float * (VOCAB * self.band)).from_buffer(
            self._all_buf)
        self._all_view = memoryview(self._all_buf).cast("f")
        # rb_step_pick's out_tok is *mut u16 (decoder-rs/src/lib.rs).
        self._tok = ctypes.c_uint16()
        self._logprob = ctypes.c_float()
        # rb_step_pick_trace writes one record per position; generation asks
        # for one byte at a time, and the buffer covers a whole band call.
        self._trace_buf = bytearray(self.band * 4 * 4)
        self._trace = (ctypes.c_float * (self.band * 4)).from_buffer(
            self._trace_buf)
        self._sample_len = ctypes.c_size_t()
        self._sample_ids = None
        self._sample_cap = 0

    def reset(self):
        self.lib.rb_reset(self.h)

    def position(self):
        return int(self.lib.rb_position(self.h))

    @property
    def can_pick(self):
        return self._step_pick is not None

    @property
    def can_pick_trace(self):
        return self._step_pick_trace is not None

    @property
    def can_step_all(self):
        return self._step_all is not None

    @property
    def can_prefill(self):
        return self._prefill is not None

    @property
    def can_prefill_pick(self):
        return self._prefill_pick is not None

    @property
    def can_sample(self):
        return self._sample is not None

    @property
    def can_sample_masked(self):
        return self._sample_masked is not None

    @property
    def can_snapshot(self):
        return (self._snapshot is not None and self._restore is not None
                and self._snap_free is not None)

    @property
    def can_think(self):
        return self._set_think is not None

    @property
    def can_set_features(self):
        return self._set_features is not None

    def set_think(self, cfg=None):
        """Configure inference-time thinking; True when the library took it.

        `cfg` has the shape organ.decoder._think_cfg returns (or a dict with
        mode/steps/anchor/lo/hi). The configuration persists across reset()
        and is not part of a snapshot, per the ABI. An older library without
        rb_set_think returns False and the caller keeps the torch path.
        """
        if self._set_think is None:
            return False
        mode, steps, anchor, lo, hi = _think_args(cfg)
        rc = self._set_think(self.h, mode, steps, anchor, lo, hi)
        if rc == 0:
            self.think = (mode, steps, anchor, lo, hi)
        return rc == 0

    def set_features(self, mask):
        """Replace the active optional-feature mask; True when accepted.

        Only bits >= 256 are meaningful (the ABI masks the rest). An older
        library without rb_set_features returns False.
        """
        if self._set_features is None:
            return False
        mask = int(mask) & 0xFFFFFFFF
        rc = self._set_features(self.h, mask)
        if rc == 0:
            self.active_features = mask & 0xFFFFFF00
        return rc == 0

    def set_copygate(self, enabled):
        """Switch the copy-gate feature on or off, leaving other bits alone."""
        if self._set_features is None:
            return False
        active = int(getattr(self, "active_features", self.features))
        if enabled:
            mask = active | FEATURE_COPY_GATE
        else:
            mask = active & ~FEATURE_COPY_GATE
        return self.set_features(mask)

    def configure(self, think=_UNSET, feature_mask=_UNSET):
        """Apply think and/or feature configuration in one call.

        Returns False if any requested setting was refused (an older library,
        or an invalid think configuration). Unset arguments are left as they
        are, so `configure(think=...)` after a load is the reset-safe path.
        """
        ok = True
        if think is not _UNSET:
            ok = self.set_think(think) and ok
        if feature_mask is not _UNSET:
            ok = self.set_features(feature_mask) and ok
        return ok

    def logits_view(self):
        """A memoryview over the row the last call wrote (read-only contract).

        It aliases the decoder's buffer: the next step overwrites it, so a
        caller that needs the row after another call must copy it.
        """
        view = getattr(self, "_out_view", None)
        if view is not None:
            return view
        try:
            return memoryview(self._out)
        except TypeError:
            # A test double whose _out is a plain list.
            return self._out

    def _prepare(self, tokens):
        """Validate a call against the geometry and fill the token buffer."""
        n = len(tokens)
        if n < 1 or n > self.band:
            raise ValueError("a call carries 1..%d tokens, not %d" % (self.band, n))
        t = self.position()
        if (t % self.tile) + n > self.tile:
            raise ValueError(
                "a call from %d carrying %d tokens crosses the %d-token tile edge"
                % (t, n, self.tile))
        toks = getattr(self, "_toks", None)
        if toks is None or len(toks) < n:
            toks = (ctypes.c_uint16 * n)()
            self._toks = toks
        for i, token in enumerate(tokens):
            toks[i] = int(token)
        return n

    def step_into(self, tokens):
        """Advance and return the logits row as a view over the reused buffer."""
        # Unbound calls (a test double with only the fields rb_step needs)
        # must keep working, so this reaches the helpers through the class.
        n = RustDecoder._prepare(self, tokens)
        rc = self.lib.rb_step(self.h, self._toks, n, self._out)
        if rc != 0:
            raise RuntimeError("rb_step returned %d at position %d"
                               % (rc, self.position()))
        view = getattr(self, "logits_view", None)
        return view() if view is not None else self._out

    def step(self, tokens):
        """Advance and return the logits row as a list (the old contract)."""
        return list(RustDecoder.step_into(self, tokens))

    def step_all_into(self, tokens):
        """Advance and return every position's row, flat, as a view.

        The verification forward for speculative decoding; only available on
        a library that exports rb_step_all.
        """
        n = self._prepare(tokens)
        if self._step_all is None:
            raise RuntimeError(
                "this Rust library has no rb_step_all; rebuild decoder-rs")
        rc = self._step_all(self.h, self._toks, n, self._out_all)
        if rc != 0:
            raise RuntimeError("rb_step_all returned %d at position %d"
                               % (rc, self.position()))
        return self._all_view[: n * VOCAB]

    def _prefill_tokens(self, tokens):
        """Fill a buffer of any length with `tokens`; (buffer, n)."""
        n = len(tokens)
        if n < 1:
            raise ValueError("a prefill needs at least one token")
        buf = getattr(self, "_pf_toks", None)
        if buf is None or len(buf) < n:
            buf = (ctypes.c_uint16 * n)()
            self._pf_toks = buf
        for i, token in enumerate(tokens):
            buf[i] = int(token)
        return buf, n

    def prefill_into(self, tokens):
        """Advance a whole prompt and return the last row as a view.

        One Rust call splits the prompt at band and tile edges internally,
        which is the same sequence of forwards the stepper loop makes. A
        library without rb_prefill falls back to that loop here, so callers
        see one interface either way.
        """
        tokens = [int(t) for t in tokens]
        if self._prefill is None:
            row = None
            i = 0
            while i < len(tokens):
                pos = self.position()
                room = min(self.band - pos % self.band,
                           self.tile - pos % self.tile)
                j = min(len(tokens), i + room)
                row = self.step_into(tokens[i:j])
                i = j
            return row
        buf, n = self._prefill_tokens(tokens)
        rc = self._prefill(self.h, buf, n, self._out)
        if rc != 0:
            raise RuntimeError("rb_prefill returned %d at position %d"
                               % (rc, self.position()))
        return self._out_view

    def prefill_pick(self, tokens, mask=None):
        """Prefill a whole prompt and pick the next token under `mask`.

        Same pick rule and mask handling as step_pick, but the prompt is one
        batched call; without rb_prefill_pick the caller's own split loop is
        the fallback.
        """
        if self._prefill_pick is None:
            raise RuntimeError(
                "this Rust library has no rb_prefill_pick; rebuild decoder-rs")
        if mask is None:
            keep = None
        else:
            keep = self._mask_buffer(mask)
            if not self._mask_allowed:
                raise ValueError("the mask allows no token")
        buf, n = self._prefill_tokens([int(t) for t in tokens])
        rc = self._prefill_pick(self.h, buf, n, keep,
                                ctypes.byref(self._tok),
                                ctypes.byref(self._logprob))
        if rc != 0:
            raise RuntimeError("rb_prefill_pick returned %d at position %d"
                               % (rc, self.position()))
        return int(self._tok.value), float(self._logprob.value)

    def _mask_buffer(self, mask):
        """Fill the reusable 260-byte ABI mask and record how many allow.

        `_mask_allowed` is the count the native call would derive itself: a
        mask allowing nothing is refused by rb_step_pick with return code 1,
        so the Python fallback refuses it too instead of silently answering
        EOT.
        """
        buf = getattr(self, "_mask", None)
        if buf is None:
            buf = (ctypes.c_uint8 * VOCAB)()
            self._mask = buf
        allowed = 0
        if mask is None:
            ctypes.memset(buf, 1, VOCAB)
            allowed = VOCAB
        elif isinstance(mask, (bytes, bytearray, memoryview)):
            raw = bytes(mask)
            n = min(len(raw), VOCAB)
            if n < VOCAB:
                ctypes.memset(ctypes.byref(buf, n), 0, VOCAB - n)
            if n:
                ctypes.memmove(buf, raw, n)
            for i in range(VOCAB):
                allowed += 1 if buf[i] else 0
        elif isinstance(mask, (set, frozenset)):
            ctypes.memset(buf, 0, VOCAB)
            for c in mask:
                if 0 <= int(c) < VOCAB:
                    buf[int(c)] = 1
            allowed = sum(1 for i in range(VOCAB) if buf[i])
        else:
            seq = list(mask)
            binary = len(seq) == VOCAB and all(v in (0, 1, True, False)
                                              for v in seq)
            ctypes.memset(buf, 0, VOCAB)
            if binary:
                for i, v in enumerate(seq):
                    buf[i] = 1 if v else 0
            else:
                for c in seq:
                    if 0 <= int(c) < VOCAB:
                        buf[int(c)] = 1
            allowed = sum(1 for i in range(VOCAB) if buf[i])
        self._mask_allowed = allowed
        return buf

    def step_pick(self, tokens, mask=None):
        """Advance and return (best allowed token, its log-softmax).

        Uses rb_step_pick when the library exports it; otherwise falls back to
        the same rule in Python over `step_into`'s row, so the caller can use
        one interface on both libraries. `mask` is None (all allowed), a
        byte-like mask, a set of allowed ids, or a 0/1 sequence.
        """
        if mask is None:
            # The ABI's mask is optional: null means every token is allowed,
            # which also skips the native all-zero scan on a free decode.
            keep = None
        else:
            keep = self._mask_buffer(mask)
            if not self._mask_allowed:
                raise ValueError("the mask allows no token")
        if self._step_pick is None:
            return _pick_masked(self.step_into(tokens), keep)
        n = self._prepare(tokens)
        rc = self._step_pick(self.h, self._toks, n, keep,
                             ctypes.byref(self._tok),
                             ctypes.byref(self._logprob))
        if rc != 0:
            raise RuntimeError("rb_step_pick returned %d at position %d"
                               % (rc, self.position()))
        return int(self._tok.value), float(self._logprob.value)

    def step_pick_trace(self, tokens, mask=None):
        """Advance and return (best allowed token, log-softmax, records).

        `records` holds one (copy weight, source position, source mass,
        confidence) tuple per token in `tokens`, in order: the pointer's
        attention argmax and its probability, the gate's copy weight, and the
        probability of the picked byte. The pointer head must be active; a
        library without rb_step_pick_trace or a model without the head raises
        instead of inventing a record.
        """
        if self._step_pick_trace is None:
            raise RuntimeError(
                "this Rust library has no rb_step_pick_trace; rebuild decoder-rs")
        if mask is None:
            keep = None
        else:
            keep = self._mask_buffer(mask)
            if not self._mask_allowed:
                raise ValueError("the mask allows no token")
        n = self._prepare(tokens)
        rc = self._step_pick_trace(self.h, self._toks, n, keep,
                                   ctypes.byref(self._tok),
                                   ctypes.byref(self._logprob),
                                   self._trace)
        if rc != 0:
            raise RuntimeError("rb_step_pick_trace returned %d at position %d"
                               % (rc, self.position()))
        records = []
        for i in range(n):
            copy_w, src, mass, conf = self._trace[i * 4:(i + 1) * 4]
            records.append((float(copy_w), int(src), float(mass),
                            float(conf)))
        return int(self._tok.value), float(self._logprob.value), records

    def _sample_into(self, call, tokens, max_new, temperature, top_p, seed,
                     table):
        tokens = [int(t) for t in tokens]
        n = len(tokens)
        if n < 1:
            raise ValueError("rb_sample needs a non-empty prompt")
        max_new = max(0, int(max_new))
        if max_new == 0:
            return []
        toks = getattr(self, "_toks", None)
        if toks is None or len(toks) < n:
            toks = (ctypes.c_uint16 * n)()
            if n <= getattr(self, "band", 0):
                self._toks = toks
        for i, token in enumerate(tokens):
            toks[i] = token
        if self._sample_ids is None or self._sample_cap < max_new:
            self._sample_ids = (ctypes.c_uint16 * max_new)()
            self._sample_cap = max_new
        opts = SampleOpts(float(temperature), float(top_p),
                          int(seed) & 0xFFFFFFFFFFFFFFFF, max_new)
        self._sample_len.value = 0
        rc = call(self.h, toks, n, ctypes.byref(opts),
                  self._sample_ids, ctypes.byref(self._sample_len))
        if rc != 0:
            raise RuntimeError("rb_sample returned %d at position %d"
                               % (rc, self.position()))
        return [int(self._sample_ids[i]) for i in range(self._sample_len.value)]

    def sample(self, tokens, max_new, temperature=0.0, top_p=1.0, seed=0):
        """Run a whole sampled generation in Rust and return the generated ids.

        `tokens` is the prompt consumed from the current state; call reset()
        first for an independent sample. Generation stops before EOT or after
        `max_new` ids. temperature 0 is greedy, top_p 1 keeps the full
        distribution, and the same seed replays the same ids. Only available
        on a library that exports rb_sample.
        """
        if self._sample is None:
            raise RuntimeError(
                "this Rust library has no rb_sample; rebuild decoder-rs")
        return self._sample_into(self._sample, tokens, max_new, temperature,
                                 top_p, seed, None)

    def sample_masked(self, tokens, max_new, table,
                      temperature=0.0, top_p=1.0, seed=0,
                      batch_forced=False):
        """`sample` under a MaskDfaTable, with Rust owning the grammar cursor.

        One call runs the whole generation: the mask crosses the FFI once as an
        immutable table, never once per byte. Stops on EOT, newline (the
        constrained path's terminator) or after `max_new` ids.

        `batch_forced` folds maximal grammar-forced byte runs into one forward
        pass (flag 1 of rb_sample_masked_ex). It is honoured only for greedy
        sampling, where a forced byte consumes no randomness; the emitted
        sequence is the contract, not the logits (a batched forward
        reassociates its sums).
        """
        if self._sample_masked is None:
            raise RuntimeError(
                "this Rust library has no rb_sample_masked; rebuild decoder-rs")
        if table is None:
            raise ValueError("sample_masked needs a MaskDfaTable")

        ex = self._sample_masked_ex if batch_forced else None
        if batch_forced and ex is None:
            raise RuntimeError(
                "this Rust library has no rb_sample_masked_ex; rebuild "
                "decoder-rs or drop batch_forced")

        def call(h, toks, n, opts, out, out_len):
            if ex is not None:
                return ex(h, toks, n, opts, ctypes.byref(table.struct), 1,
                          out, out_len)
            return self._sample_masked(h, toks, n, opts,
                                       ctypes.byref(table.struct), out, out_len)

        return self._sample_into(call, tokens, max_new, temperature, top_p,
                                 seed, table)

    def snapshot(self):
        """An opaque copy of the state a following chunk may overwrite.

        The pointer is owned by the caller until `snap_free`; None when the
        library has no snapshot support.
        """
        if not self.can_snapshot:
            return None
        ptr = ctypes.c_void_p()
        rc = self._snapshot(self.h, ctypes.byref(ptr))
        if rc:
            raise RuntimeError("rb_snapshot returned %d" % rc)
        if not ptr.value:
            raise RuntimeError("rb_snapshot returned no state")
        self._snaps.add(ptr.value)
        return ptr

    def restore(self, snap):
        """Roll the decoder back to a snapshot from `snapshot`."""
        if self._restore is None:
            raise RuntimeError(
                "this Rust library has no rb_restore; rebuild decoder-rs")
        if not snap:
            raise ValueError("restore needs a snapshot")
        rc = self._restore(self.h, snap)
        if rc:
            raise RuntimeError(
                "rb_restore returned %d (1: bad argument or geometry "
                "mismatch, 2: the restore panicked)" % rc)

    def snap_free(self, snap):
        """Release a snapshot; safe on None."""
        if snap and self._snap_free is not None:
            value = getattr(snap, "value", None)
            self._snap_free(snap)
            if value is not None:
                self._snaps.discard(value)

    def close(self):
        # A caller that took a snapshot and forgot it must not leak Rust
        # memory past this decoder: the decoder owns what it handed out.
        snaps = getattr(self, "_snaps", None)
        free = getattr(self, "_snap_free", None)
        if snaps and free is not None:
            for value in list(self._snaps):
                free(ctypes.c_void_p(value))
            self._snaps.clear()
        if getattr(self, "h", None):
            self.lib.rb_free(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class Stepper:
    """Chunk/byte over a RustDecoder, the same split the torch stepper makes."""

    def __init__(self, decoder):
        self.dec = decoder
        self.tile = int(decoder.tile)
        self.band = int(decoder.band)
        # Tokens fed through prefill()/prefill_pick(), for the shared-prefix
        # accounting: a compose that reuses a prefix must show it once.
        self.prefill_calls = 0
        self.prefill_tokens = 0
        self.dec.reset()

    def _advance(self, tokens):
        """Advance through the decoder, preferring the zero-copy entry point.

        A test double or an older decoder object may only implement `step`;
        the stepper works with either rather than requiring the new name.
        """
        into = getattr(self.dec, "step_into", None)
        return into(tokens) if into is not None else self.dec.step(tokens)

    def chunk(self, tokens):
        """Prefill from a clean state, then return the last position's logits.

        The reset belongs here rather than in `__init__` because the caller
        keeps one stepper for the process and starts a new decode with a chunk;
        the torch path gets the same effect by building a SlowStepper per
        decode. Without it, one question continues the previous one's window.

        The split is at the nearer of the band edge and the tile edge: a call
        that crossed a tile edge would be refused by the Rust stepper, and the
        tile clock is the checkpoint's, not a constant here.
        """
        self.dec.reset()
        return self.prefill(tokens)

    def prefill(self, tokens):
        """Advance from the current state, returning the last logits row.

        `chunk` without the reset: the caller owns the state that is already
        there, which is what lets one shared prompt prefix be prefilled once
        and reused by every section that follows it.
        """
        tokens = list(tokens)
        self.prefill_calls += 1
        self.prefill_tokens += len(tokens)
        if getattr(self.dec, "can_prefill", False):
            return self.dec.prefill_into(tokens)
        logits = None
        i = 0
        while i < len(tokens):
            pos = self.dec.position()
            room = min(self.band - pos % self.band, self.tile - pos % self.tile)
            j = min(len(tokens), i + room)
            logits = self._advance(tokens[i:j])
            i = j
        return logits

    def byte(self, token):
        return self._advance([token])

    @property
    def can_pick(self):
        return bool(getattr(self.dec, "can_pick", False))

    @property
    def features(self):
        """Capability bits of the library underneath (rb_features)."""
        return int(getattr(self.dec, "features", 0) or 0)

    def set_think(self, cfg=None):
        return self.dec.set_think(cfg)

    def set_features(self, mask):
        return self.dec.set_features(mask)

    def set_copygate(self, enabled):
        return self.dec.set_copygate(enabled)

    def configure(self, **kw):
        return self.dec.configure(**kw)

    def pick(self, token, mask=None):
        """Advance one byte and return (token, logprob) under `mask`."""
        return self.dec.step_pick([token], mask)

    def pick_trace(self, token, mask=None):
        """Advance one byte and return (token, logprob, records)."""
        return self.dec.step_pick_trace([token], mask)

    def chunk_pick(self, tokens, mask=None):
        """Prefill and pick the next token in one pass.

        Same split as `chunk`; the final segment is handed to step_pick so the
        row never round-trips through Python, and the earlier segments only
        advance the state. Without rb_step_pick the last row is picked by the
        Python fallback instead.
        """
        self.dec.reset()
        return self.prefill_pick(tokens, mask)

    def prefill_pick(self, tokens, mask=None):
        """`chunk_pick` without the reset: pick after a restored prefix."""
        tokens = list(tokens)
        self.prefill_calls += 1
        self.prefill_tokens += len(tokens)
        if getattr(self.dec, "can_prefill_pick", False):
            return self.dec.prefill_pick(tokens, mask)
        logits = None
        i = 0
        while i < len(tokens):
            pos = self.dec.position()
            room = min(self.band - pos % self.band, self.tile - pos % self.tile)
            j = min(len(tokens), i + room)
            if j == len(tokens) and self.can_pick:
                return self.dec.step_pick(tokens[i:j], mask)
            logits = self._advance(tokens[i:j])
            i = j
        if logits is None:
            return None
        to_mask = getattr(self.dec, "_mask_buffer", None)
        keep = to_mask(mask) if to_mask is not None else mask
        return _pick_masked(logits, keep)

    @property
    def can_sample(self):
        return bool(getattr(self.dec, "can_sample", False))

    @property
    def can_sample_masked(self):
        return bool(getattr(self.dec, "can_sample_masked", False))

    def sample(self, tokens, max_new, temperature=0.0, top_p=1.0, seed=0):
        """Whole-generation sampling in Rust (see RustDecoder.sample)."""
        return self.dec.sample(tokens, max_new, temperature, top_p, seed)

    def sample_masked(self, tokens, max_new, table,
                      temperature=0.0, top_p=1.0, seed=0):
        """Whole-generation sampling under a MaskDfaTable."""
        return self.dec.sample_masked(tokens, max_new, table, temperature,
                                      top_p, seed)

    @property
    def can_snapshot(self):
        return bool(getattr(self.dec, "can_snapshot", False))

    def snapshot(self):
        return self.dec.snapshot()

    def restore(self, snap):
        return self.dec.restore(snap)

    def snap_free(self, snap):
        return self.dec.snap_free(snap)

    @property
    def position(self):
        return self.dec.position()


def load(ckpt, lib=None, allow_index=False, dump=None):
    """A fresh stepper for this checkpoint, or None when it cannot be served.

    `allow_index` opts an index checkpoint in; the handle's capability bits
    are then checked for FEATURE_INDEX, and a library from before that stage
    refuses the load instead of decoding without the index. The default keeps
    the old behaviour for every existing caller.
    """
    lib = lib or os.environ.get("REBAR_DECODER_RS_LIB", "").strip()
    if not lib:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        lib = os.path.join(here, "decoder-rs", "target", "release",
                           "librebar_decoder.so")
    meta = describe(ckpt, dump)
    geom = geometry_of(meta)
    if not os.path.exists(lib) or not geom \
            or not fresh(ckpt, allow_index=allow_index, dump=dump):
        return None
    try:
        stepper = Stepper(RustDecoder(lib, weights_for(ckpt, dump), geom))
    except (OSError, RuntimeError, ValueError):
        return None
    if isinstance(meta, dict) and meta.get("index") \
            and not (stepper.dec.features & FEATURE_INDEX):
        # The dump carries an index this library cannot serve: closing here
        # keeps the torch path authoritative instead of answering without it.
        stepper.dec.close()
        return None
    return stepper


class PrefixCache:
    """A tenant-scoped, content-addressed cache of decoder prefix snapshots.

    Rust owns the storage, the page dedup and the disk format; this class is
    the ctypes surface plus the token buffers. A snapshot is taken of the
    handle's current state, so the caller must be exactly at the end of
    ``tokens`` when it calls :meth:`put`, and a restore only happens when the
    same tenant asks for the same prefix at a fresh or matching position.

    Tenant identity is ``(org, owner, scope)``. It is hashed in Rust, and two
    tenants never share a page even when their snapshots are byte-identical.

    ``directory`` None keeps everything in memory. A directory persists
    snapshots across processes, keyed by ``fingerprint`` (name the checkpoint,
    not just the model shape: two weight sets with one geometry must not read
    each other's pages).
    """

    def __init__(self, decoder, directory=None, fingerprint="",
                 max_bytes=64 << 20, max_disk_bytes=1 << 30, page_size=0):
        lib = decoder.lib
        self._dec = decoder
        self._open = _bind(
            lib, "rb_prefix_cache_open",
            [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t,
             ctypes.c_uint64, ctypes.c_size_t], ctypes.c_void_p)
        if self._open is None:
            raise RuntimeError(
                "this Rust library has no prefix cache; rebuild decoder-rs")
        self._free = _bind(lib, "rb_prefix_cache_free", [ctypes.c_void_p],
                           None)
        self._put = _bind(
            lib, "rb_prefix_cache_put",
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p,
             ctypes.c_char_p, ctypes.c_char_p,
             ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t],
            ctypes.c_int)
        self._get = _bind(
            lib, "rb_prefix_cache_get",
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p,
             ctypes.c_char_p, ctypes.c_char_p,
             ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t],
            ctypes.c_int)
        self._stats = _bind(
            lib, "rb_prefix_cache_stats",
            [ctypes.c_void_p, ctypes.POINTER(PrefixStats)], ctypes.c_int)
        self._purge = _bind(
            lib, "rb_prefix_cache_purge",
            [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
             ctypes.c_char_p], ctypes.c_uint64)
        d = directory.encode() if directory else None
        h = self._open(d, fingerprint.encode(), int(max_bytes),
                       int(max_disk_bytes), int(page_size))
        if not h:
            raise RuntimeError(
                "rb_prefix_cache_open refused %r" % (directory,))
        self.h = h

    @staticmethod
    def _tokens(tokens):
        tokens = list(tokens)
        return (ctypes.c_uint16 * len(tokens))(*tokens), len(tokens)

    @staticmethod
    def _ids(org, owner, scope):
        return (str(org).encode(), str(owner).encode(), str(scope).encode())

    def put(self, tokens, org="", owner="", scope="", decoder=None):
        """Snapshot the handle's state under this tenant and prefix.

        Returns True on success. False means the handle is not at the end of
        ``tokens`` (or the snapshot could not be stored), so nothing was
        cached.
        """
        dec = decoder or self._dec
        buf, n = self._tokens(tokens)
        o, w, s = self._ids(org, owner, scope)
        rc = self._put(self.h, dec.h, o, w, s, buf, n)
        return rc == 0

    def get(self, tokens, org="", owner="", scope="", decoder=None):
        """Restore the cached state for this tenant and prefix, or False.

        False is a miss (absent, evicted or corrupt) or a refusal (the entry
        does not match the prefix length, position or geometry). The handle
        is untouched unless the result is True.
        """
        dec = decoder or self._dec
        buf, n = self._tokens(tokens)
        o, w, s = self._ids(org, owner, scope)
        return self._get(self.h, dec.h, o, w, s, buf, n) == 0

    def stats(self):
        """The cache counters as a dict (see RbPrefixStats)."""
        s = PrefixStats()
        if self._stats(self.h, ctypes.byref(s)) != 0:
            raise RuntimeError("rb_prefix_cache_stats failed")
        return {name: int(getattr(s, name))
                for name, _ in PrefixStats._fields_}

    def purge(self, org="", owner="", scope=""):
        """Drop one tenant's entries in memory and on disk; others stay."""
        o, w, s = self._ids(org, owner, scope)
        return int(self._purge(self.h, o, w, s))

    def close(self):
        if getattr(self, "h", None):
            self._free(self.h)
            self.h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
