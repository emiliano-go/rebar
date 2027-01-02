"""Rust CPU runtime for the web reader and verbose answer generator.

The neural work runs in a persistent ``web_serve`` child process built from
``web-rs`` (candle-core, CPU only, no torch, no CUDA). Python keeps the
REBAR pipeline and talks JSON-lines to the child: model load happens once, the
round trip is sub-millisecond.

Environment:
  REBAR_WEB_BIN       override the web_serve binary path

Files:
  models/web_runtime/minilm/{model.safetensors,vocab.txt}
  models/web_runtime/t5/{rl.safetensors,tokenizer.json,meta.json}
"""
from __future__ import annotations

import atexit
import itertools
import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parents[1]
_BIN = _REPO / "web-rs" / "target" / "release" / "web_serve"
_QA_WEIGHTS = _REPO / "models" / "web_runtime" / "minilm" / "model.safetensors"
_QA_VOCAB = _REPO / "models" / "web_runtime" / "minilm" / "vocab.txt"
_T5_WEIGHTS = _REPO / "models" / "web_runtime" / "t5" / "rl.safetensors"
_T5_TOKENIZER = _REPO / "models" / "web_runtime" / "t5" / "tokenizer.json"
_T5_META = _REPO / "models" / "web_runtime" / "t5" / "meta.json"
_LOOPED_WEIGHTS = _REPO / "models" / "writer_350m" / "writer_350m_cq3.rbcq"
_WRITER_MANIFEST = _REPO / "models" / "writer_350m" / "writer_350m_cq3.manifest.json"
_DECODER_SO = _REPO / "decoder-rs" / "target" / "release" / "librebar_decoder.so"
_WRITER_VOCAB = _REPO / "models" / "writer" / "fixed_vocab.json"

_PROC: Optional[subprocess.Popen] = None
_LOCK = threading.Lock()
_WRITER_LOCK = threading.Lock()
_WRITER_CACHE: Optional[Tuple[Path, Any, Any, Dict[int, str]]] = None
_IDS = itertools.count(1)
_ERR_LINES: List[str] = []
_ERR_THREAD: Optional[threading.Thread] = None
_READY = False
_LOAD_ERROR = ""


def qa_paths() -> Tuple[Path, Path]:
    """QA weights/vocab: bundled MiniLM unless REBAR_WEB_QA_MODEL names a dir."""
    raw = os.environ.get("REBAR_WEB_QA_MODEL", "").strip()
    if raw:
        p = Path(raw)
        if p.is_dir() and (p / "model.safetensors").is_file() \
                and (p / "vocab.txt").is_file():
            return p / "model.safetensors", p / "vocab.txt"
        if p.is_file() and p.suffix == ".safetensors":
            return p, p.parent / "vocab.txt"
    return _QA_WEIGHTS, _QA_VOCAB


def looped_weights_path() -> Path:
    """Looped composer weights (safetensors + loop.json sidecar)."""
    raw = os.environ.get("REBAR_LOOPED_T5_WEIGHTS", "").strip()
    if raw:
        return Path(raw)
    raw_dir = os.environ.get("REBAR_LOOPED_T5_DIR", "").strip()
    if raw_dir:
        return Path(raw_dir) / "model.safetensors"
    return _LOOPED_WEIGHTS


def looped_available() -> bool:
    return looped_weights_path().is_file()


def binary_path() -> Path:
    override = os.environ.get("REBAR_WEB_BIN", "").strip()
    return Path(override) if override else _BIN


def available() -> Tuple[bool, str]:
    """Whether the Rust runtime can start; second item is a reason on failure."""
    binary = binary_path()
    if not binary.is_file():
        return False, ("missing %s (build: cargo build --release --manifest-path "
                       "web-rs/Cargo.toml)" % binary)
    qa_w, qa_v = qa_paths()
    for path in (qa_w, qa_v, _T5_WEIGHTS, _T5_TOKENIZER):
        if not path.is_file():
            return False, "missing %s" % path
    return True, ""


def t5_meta() -> Dict[str, Any]:
    return json.loads(_T5_META.read_text())


def _drain_stderr(proc: subprocess.Popen) -> None:
    for line in proc.stderr:  # type: ignore[union-attr]
        _ERR_LINES.append(str(line).rstrip())
        if len(_ERR_LINES) > 40:
            del _ERR_LINES[:20]


def _ensure() -> subprocess.Popen:
    global _PROC, _ERR_THREAD, _READY, _LOAD_ERROR
    if _PROC is not None and _PROC.poll() is None:
        return _PROC
    ok, reason = available()
    if not ok:
        raise RuntimeError(reason)
    qa_w, qa_v = qa_paths()
    cmd = [
        str(binary_path()),
        "--qa-weights", str(qa_w),
        "--qa-vocab", str(qa_v),
        "--t5-weights", str(_T5_WEIGHTS),
        "--t5-tokenizer", str(_T5_TOKENIZER),
    ]
    meta = t5_meta()
    cmd += [
        "--t5-max-input", str(int(meta.get("max_input", 512))),
        "--t5-max-target", str(int(meta.get("max_target", 192))),
    ]
    looped = looped_weights_path()
    if looped.is_file() and looped.suffix == ".safetensors":
        cmd += ["--t5-looped-weights", str(looped)]
    env = dict(os.environ)
    env.setdefault("RAYON_NUM_THREADS",
                   str(max(1, min(8, os.cpu_count() or 1))))
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, bufsize=1, encoding="utf-8",
        errors="replace", env=env,
    )
    _PROC = proc
    _ERR_THREAD = threading.Thread(target=_drain_stderr, args=(proc,), daemon=True)
    _ERR_THREAD.start()
    _READY = True
    return proc


def _call(payload: Dict[str, Any], timeout_s: float = 120.0) -> Dict[str, Any]:
    """One JSON-lines round trip. A child that does not answer raises; nothing is retried."""
    global _PROC, _LOAD_ERROR
    with _LOCK:
        proc = _ensure()
        payload = dict(payload)
        payload["id"] = next(_IDS)
        proc.stdin.write(json.dumps(payload) + "\n")  # type: ignore[union-attr]
        proc.stdin.flush()  # type: ignore[union-attr]
        line = proc.stdout.readline()  # type: ignore[union-attr]
        if not line:
            _LOAD_ERROR = _ERR_LINES[-1] if _ERR_LINES else "rust runtime closed"
            proc.kill()
            _PROC = None
            raise RuntimeError("web runtime: " + _LOAD_ERROR)
        return json.loads(line)


def qa_spans(question: str, contexts: Sequence[str],
             max_len: int = 384) -> List[Tuple[str, float]]:
    """Per-context (answer, score), same contract as the torch reader `_span`."""
    resp = _call({
        "op": "qa",
        "question": question,
        "contexts": list(contexts),
        "max_len": int(max_len),
    })
    if resp.get("error"):
        raise RuntimeError("rust qa: %s" % resp["error"])
    out: List[Tuple[str, float]] = []
    for item in resp.get("results") or []:
        ans = str(item[0] or "")
        score = float(item[1])
        out.append((ans, score))
    return out


def generate(source: str) -> str:
    """Greedy T5 answer for an already-built source string."""
    resp = _call({"op": "gen", "source": source})
    if resp.get("error"):
        raise RuntimeError("rust gen: %s" % resp["error"])
    return str(resp.get("text") or "")


def status() -> Dict[str, Any]:
    ok, reason = available()
    return {
        "runtime": "rust",
        "available": ok,
        "reason": reason,
        "running": bool(_PROC is not None and _PROC.poll() is None),
        "binary": str(binary_path()),
        "last_error": _LOAD_ERROR,
    }


def shutdown() -> None:
    global _PROC
    proc = _PROC
    _PROC = None
    if proc is None:
        return
    if proc.stdin:
        proc.stdin.close()
    proc.wait(timeout=10)


atexit.register(shutdown)


def _load_writer_350m(path: Path) -> Tuple[Any, Any, Dict[int, str]]:
    """Lazy-load the 350M Graph-Bound Writer + GraphJEPAEncoder once on CPU."""
    global _WRITER_CACHE
    with _WRITER_LOCK:
        if _WRITER_CACHE is not None and _WRITER_CACHE[0] == path:
            return _WRITER_CACHE[1], _WRITER_CACHE[2], _WRITER_CACHE[3]
        import torch
        from organ.graph.jepa_writer import GraphJEPAEncoder
        from training.writer.train_350m_writer import GraphBoundWriter350M

        enc = GraphJEPAEncoder(d_out=1024, n_rounds=2)
        writer = GraphBoundWriter350M(use_ckpt=False)
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict) and "enc" in ckpt and "writer" in ckpt:
            enc.load_state_dict(ckpt["enc"], strict=False)
            writer.load_state_dict(ckpt["writer"], strict=False)
        elif isinstance(ckpt, dict):
            writer.load_state_dict(ckpt, strict=False)
        enc.eval()
        writer.eval()

        raw_vocab = json.loads(_WRITER_VOCAB.read_text()) if _WRITER_VOCAB.is_file() else {}
        id_to_tok: Dict[int, str] = {}
        if isinstance(raw_vocab, dict) and "id_to_token" in raw_vocab:
            raw_map = raw_vocab["id_to_token"]
            if isinstance(raw_map, dict):
                id_to_tok = {int(k): str(v) for k, v in raw_map.items()}
            elif isinstance(raw_map, list):
                id_to_tok = {i: str(v) for i, v in enumerate(raw_map)}
        elif isinstance(raw_vocab, dict) and "token_to_id" in raw_vocab:
            id_to_tok = {int(v): str(k) for k, v in raw_vocab["token_to_id"].items()}

        _WRITER_CACHE = (path, enc, writer, id_to_tok)
        return enc, writer, id_to_tok


def _generate_writer_350m(source: str, path: Path, max_new_tokens: int = 64) -> str:
    """Greedy generation from the 350M Graph-Bound Writer on CPU."""
    import torch
    from organ.graph.jepa_writer import (
        ABSTAIN_ID, BOS_ID, EOS_ID, MODE_ANSWER, V_FIXED, project_turn_graph,
    )
    from organ.graph.turn_graph import TurnGraph

    enc, writer, id_to_tok = _load_writer_350m(path)
    g = TurnGraph()
    req_id = g.request(str(source or "")[:240] or "write")
    words = [w for w in str(source or "").split() if w][:48]
    surfaces: List[str] = [str(source or "")[:80]]
    for idx_i, w in enumerate(words):
        g.add(
            "evidence",
            {"subtype": "evidence", "surface": w, "pos": idx_i, "role_tokens": [w]},
            move="write",
            for_=req_id,
        )
        surfaces.append(w)

    pg = project_turn_graph(g)
    n_live = len(g.nodes(live_only=False))
    seq = [V_FIXED + i for i in range(n_live)] + [BOS_ID, MODE_ANSWER]
    out_tokens: List[str] = []
    with torch.no_grad():
        z_graph = enc(pg)
        for _ in range(max_new_tokens):
            ids = torch.tensor([seq], dtype=torch.long)
            logits = writer(ids, z_graph)
            next_id = int(torch.argmax(logits[0, -1]).item())
            if next_id in (EOS_ID, ABSTAIN_ID):
                break
            seq.append(next_id)
            if next_id >= V_FIXED:
                node_idx = next_id - V_FIXED
                if 0 <= node_idx < len(surfaces):
                    out_tokens.append(surfaces[node_idx])
            else:
                tok = id_to_tok.get(next_id, "")
                if tok and not (tok.startswith("<") and tok.endswith(">")):
                    out_tokens.append(tok)
    return " ".join(out_tokens).strip()


_CQ3_LOCK = threading.Lock()
_CQ3_CACHE: Optional[Tuple[Path, Any, Any, Dict[str, int], Dict[int, str]]] = None


def _load_writer_cq3(path: Path) -> Tuple[Any, Any, Dict[str, int], Dict[int, str]]:
    """Lazy-load pure-Rust CqWriterDecoder (librebar_decoder.so, zero PyTorch)."""
    global _CQ3_CACHE
    with _CQ3_LOCK:
        if _CQ3_CACHE is not None and _CQ3_CACHE[0] == path:
            return _CQ3_CACHE[1], _CQ3_CACHE[2], _CQ3_CACHE[3], _CQ3_CACHE[4]
        import ctypes

        lib = ctypes.CDLL(str(_DECODER_SO))
        lib.rb_writer_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.rb_writer_load.restype = ctypes.c_void_p
        lib.rb_writer_generate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.rb_writer_generate.restype = ctypes.c_int32

        manifest = path.with_suffix(".manifest.json")
        if not manifest.is_file():
            manifest = _WRITER_MANIFEST
        handle = lib.rb_writer_load(str(path).encode("utf-8"), str(manifest).encode("utf-8"))
        if not handle:
            raise RuntimeError(f"rb_writer_load failed for {path}")

        raw_vocab = json.loads(_WRITER_VOCAB.read_text()) if _WRITER_VOCAB.is_file() else {}
        tok_to_id: Dict[str, int] = {}
        id_to_tok: Dict[int, str] = {}
        if isinstance(raw_vocab, dict) and "token_to_id" in raw_vocab:
            tok_to_id = {str(k): int(v) for k, v in raw_vocab["token_to_id"].items()}
            id_to_tok = {int(v): str(k) for k, v in raw_vocab["token_to_id"].items()}
        elif isinstance(raw_vocab, dict) and "id_to_token" in raw_vocab:
            raw_map = raw_vocab["id_to_token"]
            if isinstance(raw_map, list):
                id_to_tok = {i: str(v) for i, v in enumerate(raw_map)}
                tok_to_id = {str(v): i for i, v in enumerate(raw_map)}

        _CQ3_CACHE = (path, lib, handle, tok_to_id, id_to_tok)
        return lib, handle, tok_to_id, id_to_tok


def _generate_writer_cq3(source: str, path: Path, max_new_tokens: int = 64) -> str:
    """Pure-Rust CQ3 greedy generation via librebar_decoder.so (161-181 tok/s, zero PyTorch)."""
    import ctypes
    from organ.graph.jepa_writer import ABSTAIN_ID, BOS_ID, EOS_ID, MODE_ANSWER

    lib, handle, tok_to_id, id_to_tok = _load_writer_cq3(path)
    prompt_ids = [BOS_ID, MODE_ANSWER]
    for w in str(source or "").split()[:96]:
        tid = tok_to_id.get(w) or tok_to_id.get(w.lower())
        if tid is not None:
            prompt_ids.append(int(tid))
    p_arr = (ctypes.c_uint32 * len(prompt_ids))(*prompt_ids)
    o_arr = (ctypes.c_uint32 * max_new_tokens)()
    n = lib.rb_writer_generate(
        handle, p_arr, len(prompt_ids), EOS_ID, ABSTAIN_ID, max_new_tokens, o_arr
    )
    if n < 0:
        raise RuntimeError("rb_writer_generate failed")
    out_tokens: List[str] = []
    for i in range(n):
        tok = id_to_tok.get(int(o_arr[i]), "")
        if tok and not (tok.startswith("<") and tok.endswith(">")):
            out_tokens.append(tok)
    return " ".join(out_tokens).strip()


def generate_looped(source: str, loops: int = 2) -> str:
    """Greedy generation from the pure-Rust CQ3 350M Graph-Bound Writer."""
    path = looped_weights_path()
    if not path.is_file():
        raise FileNotFoundError("looped weights missing: %s" % path)
    max_new = max(16, min(96, 32 * max(1, int(loops))))
    if path.suffix == ".rbcq":
        return _generate_writer_cq3(source, path, max_new_tokens=max_new)
    if path.suffix == ".pt":
        return _generate_writer_350m(source, path, max_new_tokens=max_new)
    resp = _call({"op": "gen_looped", "source": str(source or ""),
                  "loops": int(loops)})
    if resp.get("error"):
        raise RuntimeError(str(resp["error"]))
    return str(resp.get("text") or "").strip()
