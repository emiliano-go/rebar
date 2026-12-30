"""Run the input head beside today's router and only log what it would have done
(REBAR_INPUT_SHADOW=1). It changes no reply and runs no action."""
from __future__ import annotations

import json
import os
import threading
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from core_py.paths import BUNDLED
from model import input_rust
from organ.graph import understand

REGISTRY = os.environ.get("REBAR_TOOL_REGISTRY") or BUNDLED      # the tool server's own list
_LOADING = threading.Lock()
_LOADED: list = []
# one at a time, after the reply has gone its own way: watching must not slow it
_WATCH = ThreadPoolExecutor(1, thread_name_prefix="input-shadow")


def enabled() -> bool:
    return os.environ.get("REBAR_INPUT_SHADOW", "0").strip() == "1"


def missing() -> str:
    """Why shadow mode cannot start, or ""."""
    if not (input_rust.FOLDER / "model.safetensors").is_file():
        return f"missing {input_rust.FOLDER}"
    if not Path(REGISTRY).is_file():
        return f"missing the tool registry {REGISTRY}"
    return ""


def loaded() -> tuple[Any, list]:
    """The model and the registry's tools, read once."""
    with _LOADING:  # turns arriving together would each load a copy of the model
        if not _LOADED:
            data = json.loads(Path(REGISTRY).read_text())
            rows = data["tools"] if isinstance(data, dict) and "tools" in data else data
            if isinstance(rows, dict):
                rows = [dict(v, name=k) for k, v in rows.items()]
            _LOADED.extend((input_rust.RustInput(), understand.from_registry(rows)))
    return _LOADED[0], _LOADED[1]


def observe(text: str, trace: Any) -> None:
    for got in understand.understand_all(loaded()[0], text, loaded()[1]):
        trace.decision("input_head", "shadow", f"{got.tool}.{got.action}".rstrip("."),
                       reason="would ask" if got.ask else "sure" if got.tool != "none" else "",
                       scores={"sure": round(got.sure, 2)},
                       candidates=sorted(got.values))  # field names only, never the words


def later(text: str, open_trace: Any) -> None:
    """Watch this message on another thread. `open_trace` starts the trace turn to write to."""
    def watch():
        try:
            trace = open_trace()
            observe(text, trace)
            trace.close("input_head", "")
        except Exception as error:  # watching never breaks a chat, and never fails unseen
            sys.stderr.write("input shadow: %s: %s\n" % (type(error).__name__, error))

    _WATCH.submit(watch)
