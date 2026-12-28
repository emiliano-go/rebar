"""Rust CPU runtime for the web reader and verbose answer generator.

The neural work runs in a persistent ``web_serve`` child process built from
``web-rs`` (candle-core, CPU only, no torch, no CUDA). Python keeps the
REBAR pipeline and talks JSON-lines to the child: model load happens once, the
round trip is sub-millisecond.

Environment:
  REBAR_WEB_RUNTIME   rust (default) or torch (legacy offline reference)
  REBAR_WEB_BIN       override the web_serve binary path

Files:
  models/web_runtime/minilm/{model.safetensors,vocab.txt}
  models/web_runtime/t5/{rl.safetensors,tokenizer.json,meta.json}
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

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
_LOOPED_WEIGHTS = _REPO / "models" / "answer_head" / "looped_v1_rust" / "model.safetensors"

_PROC: Optional[subprocess.Popen] = None
_LOCK = threading.Lock()
_IDS = itertools.count(1)
_ERR_LINES: List[str] = []
_ERR_THREAD: Optional[threading.Thread] = None
_READY = False
_LOAD_ERROR = ""


def runtime() -> str:
    raw = os.environ.get("REBAR_WEB_RUNTIME", "rust")
    val = raw.strip().lower()
    if val in ("torch", "legacy", "python"):
        return "torch"
    return "rust"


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
    try:
        return json.loads(_T5_META.read_text())
    except Exception:
        _fell_back()
        return {"max_input": 512, "max_target": 192, "style_control": False}


def _drain_stderr(proc: subprocess.Popen) -> None:
    try:
        for line in proc.stderr:  # type: ignore[union-attr]
            _ERR_LINES.append(str(line).rstrip())
            if len(_ERR_LINES) > 40:
                del _ERR_LINES[:20]
    except Exception:
        _fell_back()
        pass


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
    if looped.is_file():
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
    """One JSON-lines round trip; restarts the child once on a broken pipe."""
    global _PROC, _LOAD_ERROR
    for attempt in range(2):
        with _LOCK:
            proc = _ensure()
            payload = dict(payload)
            payload["id"] = next(_IDS)
            try:
                proc.stdin.write(json.dumps(payload) + "\n")  # type: ignore[union-attr]
                proc.stdin.flush()  # type: ignore[union-attr]
                line = proc.stdout.readline()  # type: ignore[union-attr]
            except Exception as exc:
                _fell_back()
                line = ""
                _LOAD_ERROR = "%s: %s" % (type(exc).__name__, exc)
            if line:
                try:
                    return json.loads(line)
                except Exception as exc:
                    _fell_back()
                    return {"error": "bad json: %s" % exc}
            _LOAD_ERROR = (_ERR_LINES[-1] if _ERR_LINES else
                           _LOAD_ERROR or "rust runtime closed")
            try:
                proc.kill()
            except Exception:
                _fell_back()
                pass
            _PROC = None
            if attempt == 1:
                return {"error": _LOAD_ERROR}
    return {"error": _LOAD_ERROR or "rust runtime unavailable"}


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
        "runtime": runtime(),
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
    try:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=2)
    except Exception:
        _fell_back()
        try:
            proc.kill()
        except Exception:
            _fell_back()
            pass


atexit.register(shutdown)


def generate_looped(source: str, loops: int = 2) -> str:
    """Greedy generation from the looped T5 composer (CPU rust runtime)."""
    if runtime() != "rust":
        raise RuntimeError("looped backend requires REBAR_WEB_RUNTIME=rust")
    path = looped_weights_path()
    if not path.is_file():
        raise FileNotFoundError("looped weights missing: %s" % path)
    resp = _call({"op": "gen_looped", "source": str(source or ""),
                  "loops": int(loops)})
    if resp.get("error"):
        raise RuntimeError(str(resp["error"]))
    return str(resp.get("text") or "").strip()
