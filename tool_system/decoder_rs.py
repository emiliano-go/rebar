"""The Rust decoder, reached through ctypes.

The library owns one model's KV window, tile bank and delta-rule memories. This
module gives it the shape the torch stepper already has - `chunk(tokens)` for a
prefill, `byte(token)` for one generated token - so `intent_decoder` can pick a
backend without touching its loop, grammar or cache.

No numpy either: a row is 260 floats and walking it is a loop, so a machine
with nothing installed but python can run the model - which is the whole point.

A dump is only used when its sidecar matches the checkpoint's own mtime and
size. A retrained checkpoint therefore selects the torch path instead of
answering from the previous model's arithmetic.
"""
import ctypes
import json
import os

VOCAB = 260
BAND = 64


def weights_for(ckpt):
    return ckpt + ".rs.bin"


def sidecar_for(ckpt):
    return ckpt + ".rs.json"


def describe(ckpt):
    """The sidecar as a dict, or None when it is missing or unreadable."""
    try:
        with open(sidecar_for(ckpt)) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def fresh(ckpt):
    """Whether a dump exists that belongs to exactly this checkpoint.

    Identity is (size, mtime_ns) rather than a hash: the same pair the decode
    cache already keys on, and it costs one stat instead of reading 12 MB.
    """
    meta = describe(ckpt)
    if not meta:
        return False
    try:
        st = os.stat(ckpt)
    except OSError:
        return False
    return (meta.get("size") == st.st_size
            and meta.get("mtime_ns") == st.st_mtime_ns
            and not meta.get("index")
            and os.path.exists(weights_for(ckpt)))


class RustDecoder:
    """One model, one session of state.

    `step` advances the decoder by 1..64 tokens and returns the logits for the
    last one. Calls must not cross a 64-token tile edge, which `chunk` below
    respects and `step` refuses.
    """

    def __init__(self, lib_path, weights_path):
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
        if int(self.lib.rb_vocab()) != VOCAB:
            raise RuntimeError("the library serves %d tokens, not %d"
                               % (int(self.lib.rb_vocab()), VOCAB))
        self.h = self.lib.rb_open(weights_path.encode())
        if not self.h:
            raise RuntimeError("rb_open refused %s" % weights_path)
        self._out = (ctypes.c_float * VOCAB)()

    def reset(self):
        self.lib.rb_reset(self.h)

    def position(self):
        return int(self.lib.rb_position(self.h))

    def step(self, tokens):
        n = len(tokens)
        if n < 1 or n > BAND:
            raise ValueError("a call carries 1..%d tokens, not %d" % (BAND, n))
        arr = (ctypes.c_uint16 * n)(*[int(t) for t in tokens])
        rc = self.lib.rb_step(self.h, arr, n, self._out)
        if rc != 0:
            raise RuntimeError("rb_step returned %d at position %d"
                               % (rc, self.position()))
        return list(self._out)

    def close(self):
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
        self.dec.reset()

    def chunk(self, tokens):
        """Prefill from a clean state, then return the last position's logits.

        The reset belongs here rather than in `__init__` because the caller
        keeps one stepper for the process and starts a new decode with a chunk;
        the torch path gets the same effect by building a SlowStepper per
        decode. Without it, one question continues the previous one's window.
        """
        self.dec.reset()
        tokens = list(tokens)
        logits = None
        i = 0
        while i < len(tokens):
            room = BAND - (self.dec.position() % BAND)
            j = min(len(tokens), i + room)
            logits = self.dec.step(tokens[i:j])
            i = j
        return logits

    def byte(self, token):
        return self.dec.step([token])

    @property
    def position(self):
        return self.dec.position()


def load(ckpt, lib=None):
    """A fresh stepper for this checkpoint, or None when it cannot be served."""
    lib = lib or os.environ.get("REBAR_DECODER_RS_LIB", "").strip()
    if not lib:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        lib = os.path.join(here, "decoder-rs", "target", "release",
                           "librebar_decoder.so")
    if not os.path.exists(lib) or not fresh(ckpt):
        return None
    try:
        return Stepper(RustDecoder(lib, weights_for(ckpt)))
    except (OSError, RuntimeError):
        return None
