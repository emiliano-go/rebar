"""BERT-family models on ONNX Runtime (encoder-rs `rb_*` ABI): numpy and the tokenizer library.

A model folder holds config.json, tokenizer.json and, when the model has output layers,
head.safetensors. The encoder graph is `ONNX_ROOT/<folder name>/model.onnx` with its
`meta.json`. Retraining writes new weights into it (scripts/onnx_weights.py); a new
architecture needs a new export. Nothing here imports torch.

Every model is loaded from its own export. A missing export, a missing ONNX Runtime library
or a failed run is an error (QAError), never a fallback to another path.
"""
from __future__ import annotations

import ctypes
import glob
import importlib.util
import json
import mmap
import threading
import os
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from model.qa import MAX_ANSWER_TOKENS, QAError, SpanAnswer

_ROOT = Path(__file__).resolve().parents[1]
#: the encoder library (encoder-rs); its ONNX Runtime comes from REBAR_ORT_LIBRARY or the wheel
LIBRARY = _ROOT / "encoder-rs" / "target" / "release" / "librebar_encoder.so"
MODELS = Path(os.environ.get("REBAR_RUST_MODELS", _ROOT / "models" / "rust"))
ONNX_ROOT = Path(os.environ.get("REBAR_ONNX_MODELS", _ROOT / "models_onnx"))
BATCH = int(os.environ.get("REBAR_ENCODER_BATCH", "16"))
_I64 = ctypes.POINTER(ctypes.c_int64)
_F32 = ctypes.POINTER(ctypes.c_float)
_lib: list = []


def _ort_library() -> Path:
    """The ONNX Runtime shared library: REBAR_ORT_LIBRARY, else the onnxruntime wheel's."""
    explicit = os.environ.get("REBAR_ORT_LIBRARY")
    if explicit:
        return Path(explicit)
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        raise QAError("ort_missing", "onnxruntime is not installed and REBAR_ORT_LIBRARY is unset")
    found = sorted(glob.glob(str(Path(list(spec.submodule_search_locations)[0]) / "capi"
                                 / "libonnxruntime.so*")))
    if not found:
        raise QAError("ort_missing", "no libonnxruntime.so in the onnxruntime package")
    return Path(found[-1])


def _library():
    if not _lib:
        lib = ctypes.CDLL(str(LIBRARY))  # a missing library is an error, not a fallback
        lib.rb_init.restype = ctypes.c_int
        lib.rb_init.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
        lib.rb_load_onnx.restype = ctypes.c_void_p
        lib.rb_load_onnx.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.rb_run.restype = ctypes.c_int
        lib.rb_run.argtypes = [ctypes.c_void_p, _I64, _I64, _I64, ctypes.c_size_t,
                               ctypes.c_size_t, _F32]
        lib.rb_free_onnx.argtypes = [ctypes.c_void_p]
        threads = int(os.environ.get("REBAR_ORT_THREADS", "8"))
        if lib.rb_init(str(_ort_library()).encode(), threads):
            raise QAError("ort_failed", "ONNX Runtime did not start (see stderr)")
        _lib.append(lib)
    return _lib[0]


class _Encoding:
    """The ids and type ids of one sequence, as a tokenizer encoding has them."""

    def __init__(self, ids, types) -> None:
        self.ids = list(ids)
        self.type_ids = list(types)


#: one ONNX session per exported file, kept for the process. The lazy loaders above this are
#: not locked, so turns arriving together used to load a copy of the model each. A session is
#: behind a mutex in encoder-rs, so sharing it is safe.
_SESSIONS: dict = {}
_SESSIONS_LOCK = threading.Lock()


def _session(lib, model: Path, width: int):
    key = (str(model), model.stat().st_mtime_ns, width)
    with _SESSIONS_LOCK:
        if key not in _SESSIONS:
            handle = lib.rb_load_onnx(str(model).encode(), width)
            if not handle:
                raise QAError("not_cached", f"cannot load the ONNX model {model}")
            _SESSIONS[key] = handle
        return _SESSIONS[key]


def _belongs(folder: Path, export: Path) -> bool:
    """Were the graph and the folder's output layers trained together? The last layer norm of the
    folder's own weights must stand in the graph, byte for byte: a head on another training's
    encoder runs without a word and answers nonsense."""
    weights = folder / "model.safetensors"
    if not weights.is_file():
        return True             # nothing to compare: the folder holds no weights of its own
    with safe_open(str(weights), "np") as file:
        names = [n for n in file.keys() if n.endswith("LayerNorm.bias") or n.endswith("layer_norm.bias")]
        if not names:
            return True
        last = max(names, key=lambda n: ([int(x) for x in n.split(".") if x.isdigit()] or [-1], "output" in n, n))
        want = file.get_tensor(last).astype(np.float32).tobytes()
    for part in sorted(export.iterdir()):
        if part.name != "meta.json" and part.stat().st_size:
            with open(part, "rb") as raw, mmap.mmap(raw.fileno(), 0, access=mmap.ACCESS_READ) as held:
                if held.find(want) >= 0:
                    return True
    return False


class Encoder:
    def __init__(self, folder: Path, max_length: int = 384, dtype: str = "f32",
                 onnx_root: Path | None = None) -> None:
        folder = Path(folder)
        self.max_length = max_length
        if dtype != "f32":
            raise QAError("bad_dtype", f"the ONNX encoder runs f32 graphs, not {dtype!r}")
        export = (Path(onnx_root) if onnx_root is not None else ONNX_ROOT) / folder.name
        model, meta_file = export / "model.onnx", export / "meta.json"
        if not (model.is_file() and meta_file.is_file()):
            raise QAError("not_cached", f"no ONNX export in {export}; run "
                          f"the converter left with PyTorch (git history: scripts/export_onnx_encoders.py)")
        if not _belongs(folder, export):
            raise QAError("mixed_models", f"{export} was not made from the weights in {folder}")
        meta = json.loads(meta_file.read_text())
        self.layers = tuple(meta["layers"])
        self.width = int(meta["width"])
        self.lib = _library()
        self.handle = _session(self.lib, model, self.width)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length, strategy="longest_first")
        head = folder / "head.safetensors"
        self.head = load_file(str(head)) if head.exists() else {}

    def _run(self, encs, layers: tuple[int, ...]) -> list[np.ndarray]:
        """Padded batch of encodings; returns [tokens, width] per encoding."""
        if tuple(layers) != self.layers:
            raise QAError("bad_layers", f"this export outputs layers {self.layers}, "
                          f"not {tuple(layers)}")
        rows, cols = len(encs), max(len(e.ids) for e in encs)
        ids = np.zeros((rows, cols), np.int64)
        types = np.zeros((rows, cols), np.int64)
        mask = np.zeros((rows, cols), np.int64)
        for r, e in enumerate(encs):
            n = len(e.ids)
            ids[r, :n] = e.ids
            types[r, :n] = e.type_ids
            mask[r, :n] = 1
        out = np.empty((rows, cols, self.width), np.float32)
        code = self.lib.rb_run(self.handle, ids.ctypes.data_as(_I64), types.ctypes.data_as(_I64),
                               mask.ctypes.data_as(_I64), rows, cols,
                               out.ctypes.data_as(_F32))
        if code:
            raise QAError("forward_failed", "the encoder failed (see stderr)")
        return [out[r, : len(e.ids)] for r, e in enumerate(encs)]

    def hidden(self, ids: list[int], types: list[int],
               layers: tuple[int, ...] = ()) -> np.ndarray:
        """Last layer, or the named layer outputs (1 to the last) joined."""
        return self._run([_Encoding(ids, types)], tuple(layers))[0]

    def states(self, encoded):
        """Hidden states of several encodings, in order. Batches are sorted by length."""
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i].ids))
        out: list = [None] * len(encoded)
        for start in range(0, len(order), BATCH):
            index = order[start:start + BATCH]
            for i, state in zip(index, self._run([encoded[i] for i in index], self.layers)):
                out[i] = state
        return out

    def layer(self, name: str, x: np.ndarray) -> np.ndarray:
        return x @ self.head[name + ".weight"].T + self.head[name + ".bias"]


class Reader(Encoder):
    """answer(question, contexts): one SpanAnswer or None per context, as model.qa.load_qa had."""

    def answer(self, question: str, contexts: list[str], emit_best: bool = False) -> list[SpanAnswer | None]:
        results: list[SpanAnswer | None] = []
        encoded = [self.tokenizer.encode(question, context) for context in contexts]
        for context, enc, state in zip(contexts, encoded, self.states(encoded)):
            logits = self.layer("qa_outputs", state)
            start, end = logits[:, 0], logits[:, 1]
            inside = np.array([s == 1 for s in enc.sequence_ids])
            scores = start[:, None] + end[None, :]
            allowed = np.triu(np.ones_like(scores, bool)) & np.tril(
                np.ones_like(scores, bool), MAX_ANSWER_TOKENS - 1)
            scores = np.where(allowed & inside[:, None] & inside[None, :], scores, -np.inf)
            i, j = np.unravel_index(int(np.argmax(scores)), scores.shape)
            margin = float(scores[i, j] - (start[0] + end[0]))
            text = context[enc.offsets[i][0]:enc.offsets[j][1]] if np.isfinite(margin) else ""
            if not text.strip() or not np.isfinite(margin):
                results.append(None)
                continue
            if not emit_best and margin <= 0:
                results.append(None)
                continue
            # RoBERTa's tokens carry the space before a word
            begin = enc.offsets[i][0] + len(text) - len(text.lstrip())
            text = text.strip()
            results.append(SpanAnswer(text, begin, begin + len(text), margin))
        return results


class Ranker(Encoder):
    """Cross-encoder: one score per (question, text) pair."""

    def __call__(self, question: str, texts: list[str]) -> list[float]:
        out = []
        for state in self.states([self.tokenizer.encode(question, t) for t in texts]):
            first = state[0]
            pooled = np.tanh(self.layer("pooler", first))
            out.append(float(self.layer("classifier", pooled)[0]))
        return out


_SHARED: dict = {}
_SHARED_LOCK = threading.Lock()


def shared(cls, folder, onnx_root: Path | None = None):
    """One instance per process for a (class, folder): a model two call paths need is held once.
    Each Encoder holds its own ONNX session and weights, so a second instance doubles the memory."""
    key = (cls.__name__, str(Path(folder).resolve()),
           str(Path(onnx_root).resolve()) if onnx_root is not None else "")
    with _SHARED_LOCK:
        if key not in _SHARED:
            _SHARED[key] = (cls(folder, onnx_root=onnx_root)
                            if onnx_root is not None else cls(folder))
        return _SHARED[key]


class Embedder(Encoder):
    """Mean of the token states, unit length (e5)."""

    def __init__(self, folder: Path, max_length: int = 256) -> None:
        super().__init__(folder, max_length)
        self.tokenizer.enable_truncation(max_length)  # one text: there is no second to cut

    def __call__(self, texts: list[str]) -> np.ndarray:
        rows = []
        for state in self.states([self.tokenizer.encode(t) for t in texts]):
            mean = state.mean(axis=0)
            rows.append(mean / np.linalg.norm(mean))
        return np.stack(rows) if rows else np.empty((0, self.width), np.float32)


_shared: dict = {}
_shared_lock = threading.Lock()


def embedder(name: str, max_length: int = 256) -> Embedder:
    """The process's one Embedder of the model folder `name`, at one truncation length."""
    with _shared_lock:
        key = (name, max_length)
        if key not in _shared:
            _shared[key] = Embedder(MODELS / name, max_length)
        return _shared[key]
