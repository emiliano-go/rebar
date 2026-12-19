"""decoder_rs submodule: decoder_rs_runtime (split of decoder_rs.py)."""
import ctypes
import json
import math
import os
import struct
try:
    from .decoder_rs_geometry import DEFAULT_BAND, DEFAULT_TILE, DEFAULT_WINDOW, FEATURE_COPY_GATE, FEATURE_CROSS_FUSION, FEATURE_INDEX, FEATURE_INJECTION, MaskDfa, PrefixStats, SampleOpts, VOCAB, _UNSET, _bind, _pick_masked, _think_args, check_abi, describe, fresh, geometry_of, weights_for  # noqa: F401
except ImportError:  # loaded flat (script/test path)
    from decoder_rs_geometry import DEFAULT_BAND, DEFAULT_TILE, DEFAULT_WINDOW, FEATURE_COPY_GATE, FEATURE_CROSS_FUSION, FEATURE_INDEX, FEATURE_INJECTION, MaskDfa, PrefixStats, SampleOpts, VOCAB, _UNSET, _bind, _pick_masked, _think_args, check_abi, describe, fresh, geometry_of, weights_for  # noqa: F401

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
        self._active_features = _bind(
            self.lib, "rb_active_features", [ctypes.c_void_p],
            ctypes.c_uint32)
        # Deep fusion (decoder-rs/src/fusion.rs): organ-computed memory rows
        # injected into the input residual at absolute positions. Optional,
        # like every entry point the library grew later.
        self._dim = _bind(
            self.lib, "rb_dim", [ctypes.c_void_p], ctypes.c_uint32)
        self._embed = _bind(
            self.lib, "rb_embed",
            [ctypes.c_void_p, ctypes.c_uint16,
             ctypes.POINTER(ctypes.c_float)], ctypes.c_int)
        self._fusion_set = _bind(
            self.lib, "rb_fusion_set",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
             ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
             ctypes.c_size_t, ctypes.c_float], ctypes.c_int)
        self._fusion_clear = _bind(
            self.lib, "rb_fusion_clear", [ctypes.c_void_p], None)
        self._fusion_rows = _bind(
            self.lib, "rb_fusion_rows", [ctypes.c_void_p], ctypes.c_size_t)
        # CrossFusion (decoder-rs/src/cross_fusion.rs): cross-attention from
        # block hidden states to organ memory tokens, behind the cargo feature
        # and negotiated through FEATURE_CROSS_FUSION. Optional symbols.
        self._cross_set = _bind(
            self.lib, "rb_cross_fusion_set",
            [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
             ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
             ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t], ctypes.c_int)
        self._cross_clear = _bind(
            self.lib, "rb_cross_fusion_clear", [ctypes.c_void_p], None)
        self._cross_rows = _bind(
            self.lib, "rb_cross_fusion_rows", [ctypes.c_void_p],
            ctypes.c_size_t)
        self._cross_digest = _bind(
            self.lib, "rb_cross_fusion_digest", [ctypes.c_void_p],
            ctypes.c_uint64)
        # General injection (decoder-rs/src/injection.rs): per-session deltas
        # on block modules behind FEATURE_INJECTION. Optional symbols, so an
        # older library loads and simply reports can_inject False.
        self._inject_set = _bind(
            self.lib, "rb_inject_set",
            [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32,
             ctypes.c_uint32, ctypes.c_float, ctypes.POINTER(ctypes.c_float),
             ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
             ctypes.c_size_t], ctypes.c_int)
        for name, argtypes, restype in (
            ("_inject_clear", [ctypes.c_void_p], None),
            ("_inject_digest", [ctypes.c_void_p], ctypes.c_uint64),
            ("_inject_entries", [ctypes.c_void_p], ctypes.c_size_t),
            ("_inject_bytes", [ctypes.c_void_p], ctypes.c_size_t),
            ("_inject_journal", [ctypes.c_void_p], ctypes.c_size_t),
            ("_inject_rollback", [ctypes.c_void_p, ctypes.c_size_t],
             ctypes.c_size_t),
            ("_inject_encode", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte),
                                ctypes.c_size_t], ctypes.c_size_t),
            ("_inject_decode", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte),
                                ctypes.c_size_t], ctypes.c_int),
            ("_inject_materialize", [ctypes.c_void_p, ctypes.c_size_t,
                                     ctypes.c_uint32,
                                     ctypes.POINTER(ctypes.c_float),
                                     ctypes.c_size_t], ctypes.c_size_t),
            ("_inject_dims", [ctypes.c_void_p, ctypes.c_uint32,
                              ctypes.POINTER(ctypes.c_uint32),
                              ctypes.POINTER(ctypes.c_uint32)], ctypes.c_int),
            ("_inject_layers", [ctypes.c_void_p], ctypes.c_uint32),
        ):
            setattr(self, name, _bind(self.lib, "rb" + name, argtypes, restype))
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
        self.active_features = (int(self._active_features(self.h))
                                if self._active_features is not None
                                else self.features)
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

    @property
    def can_fuse(self):
        """Whether this library carries the deep-fusion entry points."""
        return (self._dim is not None and self._fusion_set is not None
                and self._fusion_clear is not None)

    @property
    def dim(self):
        """Residual width adapter rows must have, or 0 when unknown."""
        if self._dim is None or not getattr(self, "h", None):
            return 0
        return int(self._dim(self.h))

    @property
    def fusion_rows(self):
        """How many memory rows are currently injected."""
        if self._fusion_rows is None or not getattr(self, "h", None):
            return 0
        return int(self._fusion_rows(self.h))

    def embed(self, token):
        """One token's input embedding row, or None when unavailable."""
        if self._embed is None or not getattr(self, "h", None):
            return None
        dim = self.dim
        if dim <= 0:
            return None
        row = (ctypes.c_float * dim)()
        if self._embed(self.h, int(token), row) != 0:
            return None
        return list(row)

    def set_fusion(self, positions, rows, gain=1.0):
        """Inject adapter rows at absolute token positions; rows set.

        `positions[i]` belongs to `rows[i]`, each row `dim` floats wide. A row
        applies only when a later call visits its position, so the caller sets
        the memory before the prefill that covers it. Returns the row count,
        or 0 when the library has no fusion hook or the shapes are empty -
        the caller then keeps the baseline decode rather than failing.
        """
        if not self.can_fuse:
            return 0
        positions = [int(p) for p in (positions or ())]
        rows = [float(v) for row in (rows or ()) for v in row]
        n = len(positions)
        dim = self.dim
        if n == 0 or dim == 0 or len(rows) != n * dim:
            self.clear_fusion()
            return 0
        pos_arr = (ctypes.c_uint32 * n)(*positions)
        row_arr = (ctypes.c_float * len(rows))(*rows)
        rc = self._fusion_set(self.h, pos_arr, row_arr, n, dim,
                              ctypes.c_float(float(gain)))
        if rc != 0:
            raise RuntimeError(
                "rb_fusion_set refused %d rows of width %d" % (n, dim))
        return n

    def clear_fusion(self):
        """Drop the injected memory: the next call is the baseline again."""
        if self._fusion_clear is not None and getattr(self, "h", None):
            self._fusion_clear(self.h)

    @property
    def can_cross_fuse(self):
        """Whether this library carries the CrossFusion entry points."""
        return (self._cross_set is not None and self._cross_clear is not None
                and bool(self.features & FEATURE_CROSS_FUSION))

    @property
    def cross_fusion_rows(self):
        if self._cross_rows is None or not getattr(self, "h", None):
            return 0
        return int(self._cross_rows(self.h))

    @property
    def cross_fusion_digest(self):
        if self._cross_digest is None or not getattr(self, "h", None):
            return 0
        return int(self._cross_digest(self.h))

    def set_cross_fusion(self, layer, heads, weights, memory, mask=None):
        """Install a CrossFusion injector; rows read, or 0 when unsupported.

        `weights` is [Wq; Wk; Wv; Wo; gate] flattened, each projection d*d
        and the gate d wide; `memory` is one d-wide row per memory token and
        `mask` optionally one byte per row. The injector only changes the
        decode while FEATURE_CROSS_FUSION is in the active mask, so the
        caller sets features after configuring it.
        """
        if not self.can_cross_fuse or not getattr(self, "h", None):
            return 0
        m = len(memory or ())
        dim = self.dim
        flat_w = [float(v) for v in (weights or ())]
        flat_m = [float(v) for row in (memory or ()) for v in row]
        if m == 0 or dim == 0 or len(flat_w) != 4 * dim * dim + dim \
                or len(flat_m) != m * dim:
            self.clear_cross_fusion()
            return 0
        w_arr = (ctypes.c_float * len(flat_w))(*flat_w)
        m_arr = (ctypes.c_float * len(flat_m))(*flat_m)
        mask_arr = None
        if mask is not None:
            mask_arr = (ctypes.c_uint8 * m)(*[int(bool(b)) for b in mask])
        rc = self._cross_set(
            self.h, int(layer), int(heads), w_arr, m_arr,
            mask_arr if mask_arr is not None else None, m)
        if rc != 0:
            raise RuntimeError("rb_cross_fusion_set refused the injector")
        return m

    def clear_cross_fusion(self):
        if self._cross_clear is not None and getattr(self, "h", None):
            self._cross_clear(self.h)

    # -----------------------------------------------------------------
    # General per-session injection (rb_inject_*)
    # -----------------------------------------------------------------

    @property
    def can_inject(self):
        """Whether this library carries the general-injection entry points."""
        return (self._inject_set is not None
                and self._inject_digest is not None
                and bool(self.features & FEATURE_INJECTION))

    @property
    def injection_enabled(self):
        """Whether FEATURE_INJECTION is in the active mask right now."""
        return bool(int(getattr(self, "active_features", 0))
                    & FEATURE_INJECTION)

    def enable_injection(self, enabled=True):
        """Switch FEATURE_INJECTION on or off, leaving other bits alone."""
        if self._set_features is None:
            return False
        active = int(getattr(self, "active_features", self.features))
        mask = (active | FEATURE_INJECTION) if enabled \
            else (active & ~FEATURE_INJECTION)
        return self.set_features(mask)

    @property
    def injection_digest(self):
        """Stable identity of the active injector, or 0 for the baseline."""
        if self._inject_digest is None or not getattr(self, "h", None):
            return 0
        return int(self._inject_digest(self.h))

    @property
    def injection_layers(self):
        """Block count the injector's checkpoint digest is keyed to."""
        if self._inject_layers is None or not getattr(self, "h", None):
            return 0
        return int(self._inject_layers(self.h))

    @property
    def injection_entries(self):
        if self._inject_entries is None or not getattr(self, "h", None):
            return 0
        return int(self._inject_entries(self.h))

    @property
    def injection_bytes(self):
        if self._inject_bytes is None or not getattr(self, "h", None):
            return 0
        return int(self._inject_bytes(self.h))

    @property
    def injection_journal(self):
        if self._inject_journal is None or not getattr(self, "h", None):
            return 0
        return int(self._inject_journal(self.h))

    def injection_dims(self, target):
        """(input width, output width) of a target module, or None."""
        if self._inject_dims is None or not getattr(self, "h", None):
            return None
        i = ctypes.c_uint32()
        o = ctypes.c_uint32()
        if not self._inject_dims(self.h, int(target), ctypes.byref(i),
                                 ctypes.byref(o)):
            return None
        return int(i.value), int(o.value)

    def set_injection(self, layer, target, kind, data, gate=1.0,
                      rows=None, rank=None, cols=None):
        """Install one module delta; the payload length in floats, or 0.

        `target` is 0 qkv / 1 out / 2 w1 / 3 w2 and `kind` 1 bias / 2 film /
        3 low-rank / 4 steer, matching decoder-rs/src/injection.rs. `data`
        is the flat payload and `(rows, rank, cols)` its declared shape;
        omitted values take the shape the target implies (bias/steer:
        1/1/out, film: 2/1/out, low-rank: out/rank/in). The delta only
        changes decode while FEATURE_INJECTION is active
        (`enable_injection`), and the loaded weights are never modified.
        """
        if not self.can_inject or not getattr(self, "h", None):
            return 0
        flat = [float(v) for v in (data or ())]
        if not flat:
            return 0
        kind = int(kind)
        dims = self.injection_dims(target)
        if dims is not None:
            in_dim, out_dim = dims
            if kind in (1, 4):
                rows = 1 if rows is None else rows
                rank = 1 if rank is None else rank
                cols = out_dim if cols is None else cols
            elif kind == 2:
                rows = 2 if rows is None else rows
                rank = 1 if rank is None else rank
                cols = out_dim if cols is None else cols
            else:
                rows = out_dim if rows is None else rows
                rank = 1 if rank is None else rank
                cols = in_dim if cols is None else cols
        else:
            rows = 1 if rows is None else rows
            rank = 1 if rank is None else rank
            if cols is None:
                cols = len(flat) if rows == 1 else 0
        arr = (ctypes.c_float * len(flat))(*flat)
        rc = self._inject_set(
            self.h, int(layer), int(target), kind, float(gate), arr,
            len(flat), int(rows), int(rank), int(cols))
        if rc != 0:
            raise RuntimeError(
                "rb_inject_set refused the delta (code %d)" % rc)
        return len(flat)

    def clear_injection(self):
        """Drop every delta; the journal still holds the previous state."""
        if self._inject_clear is not None and getattr(self, "h", None):
            self._inject_clear(self.h)

    def rollback_injection(self, steps=1):
        """Undo `steps` mutations; returns how many were restored."""
        if self._inject_rollback is None or not getattr(self, "h", None):
            return 0
        return int(self._inject_rollback(self.h, int(steps)))

    def encode_injection(self):
        """The current set as an RBIJ v1 payload (bytes), or b""."""
        if self._inject_encode is None or not getattr(self, "h", None):
            return b""
        need = int(self._inject_encode(self.h, None, 0))
        if need <= 0:
            return b""
        buf = (ctypes.c_ubyte * need)()
        got = int(self._inject_encode(self.h, buf, need))
        return bytes(buf[:got]) if got == need else b""

    def decode_injection(self, payload):
        """Replace the set from an RBIJ v1 payload; True on success."""
        if self._inject_decode is None or not getattr(self, "h", None):
            return False
        raw = bytes(payload or b"")
        if not raw:
            return False
        buf = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
        return int(self._inject_decode(self.h, buf, len(raw))) == 0

    def materialize_injection(self, layer, target):
        """(weight rows, bias) with the delta folded in, or None.

        The weight is `out_dim` rows of `in_dim` floats and the bias is
        `out_dim` wide. None when the library has no materialization, the
        target is unknown, or f16 mode dropped the f32 masters.
        """
        if (self._inject_materialize is None
                or not getattr(self, "h", None)):
            return None
        dims = self.injection_dims(target)
        if dims is None:
            return None
        width, rows = dims
        need = width * rows + rows
        buf = (ctypes.c_float * need)()
        if int(self._inject_materialize(self.h, int(layer), int(target),
                                       buf, need)) != need:
            return None
        w = [float(buf[i]) for i in range(width * rows)]
        return ([w[r * width:(r + 1) * width] for r in range(rows)],
                [float(buf[width * rows + i]) for i in range(rows)])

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

    @property
    def can_fuse(self):
        """Whether the library can inject organ memory rows."""
        return bool(getattr(self.dec, "can_fuse", False))

    @property
    def dim(self):
        """Residual width of the decoder, for adapter rows."""
        return int(getattr(self.dec, "dim", 0) or 0)

    def set_fusion(self, positions, rows, gain=1.0):
        """Inject memory rows at absolute positions (see RustDecoder)."""
        return self.dec.set_fusion(positions, rows, gain=gain)

    def clear_fusion(self):
        self.dec.clear_fusion()

    @property
    def can_cross_fuse(self):
        """Whether the library can run the CrossFusion injector."""
        return bool(getattr(self.dec, "can_cross_fuse", False))

    def set_cross_fusion(self, layer, heads, weights, memory, mask=None):
        """Install a CrossFusion injector (see RustDecoder)."""
        return self.dec.set_cross_fusion(layer, heads, weights, memory,
                                        mask=mask)

    def clear_cross_fusion(self):
        self.dec.clear_cross_fusion()

    @property
    def can_inject(self):
        """Whether the library can run general per-session injection."""
        return bool(getattr(self.dec, "can_inject", False))

    def enable_injection(self, enabled=True):
        return self.dec.enable_injection(enabled)

    def set_injection(self, layer, target, kind, data, gate=1.0,
                      rows=None, rank=None, cols=None):
        """Install a module delta (see RustDecoder.set_injection)."""
        return self.dec.set_injection(layer, target, kind, data, gate=gate,
                                     rows=rows, rank=rank, cols=cols)

    def clear_injection(self):
        self.dec.clear_injection()

    def rollback_injection(self, steps=1):
        return self.dec.rollback_injection(steps)

    def encode_injection(self):
        return self.dec.encode_injection()

    def decode_injection(self, payload):
        return self.dec.decode_injection(payload)

    def materialize_injection(self, layer, target):
        return self.dec.materialize_injection(layer, target)

    @property
    def injection_digest(self):
        return int(getattr(self.dec, "injection_digest", 0) or 0)

    @property
    def injection_enabled(self):
        return bool(getattr(self.dec, "injection_enabled", False))

    @property
    def injection_layers(self):
        return int(getattr(self.dec, "injection_layers", 0) or 0)

    @property
    def cross_fusion_digest(self):
        return int(getattr(self.dec, "cross_fusion_digest", 0) or 0)

    def embed(self, token):
        """One token's input embedding row (see RustDecoder.embed)."""
        return self.dec.embed(token)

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

