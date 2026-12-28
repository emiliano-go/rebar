"""A word problem the parsers cannot read: the small model writes the arithmetic, code does it.

The model's output is held by a grammar to numbers that appear in what the user said (and a few
everyday constants), so it cannot introduce a figure. The reply is the computed value with the
expression that gave it, so a wrong reading is visible.

The model runs in llama.cpp, started on first use and stopped with the process.
REBAR_WORD_MODEL names the GGUF file; REBAR_LLAMA_SERVER the llama-server binary.
"""
from __future__ import annotations

import ast
import atexit
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from training.reason.expr_data import CONSTANTS, OK, numbers

SYSTEM = ("Turn the word problem into one arithmetic expression that computes the answer. "
          "Use only numbers that appear in the problem. Reply with the expression only.")
_ASKS = re.compile(r"\bhow (?:many|much|long|far|old)\b|\btotal\b|\baltogether\b|\bcu[aá]nt[oa]s?\b", re.I)
_LOCK = threading.Lock()
_SERVER: list = []  # [process, port]


def model_path() -> Path | None:
    path = Path(os.environ.get("REBAR_WORD_MODEL")
                or Path(__file__).resolve().parents[2] / "models" / "reason" / "word.gguf")
    return path if path.is_file() else None


def _grammar(offered: list[str]) -> str:
    ids = " | ".join(json.dumps(n) for n in offered)
    return ('root ::= expr\nexpr ::= term (" " op " " term){0,5}\nterm ::= num | "(" expr ")"\n'
            f'op ::= "+" | "-" | "*" | "/"\nnum ::= {ids}\n')


def _port() -> int:
    if _SERVER and _SERVER[0].poll() is None:
        return _SERVER[1]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    binary = os.environ.get("REBAR_LLAMA_SERVER", "llama-server")
    proc = subprocess.Popen(
        [binary, "-m", str(model_path()), "--host", "127.0.0.1", "--port", str(port), "-c", "1024",
         "-t", str(min(8, os.cpu_count() or 4)), "--jinja", "--cache-ram", "0", "--no-webui"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    atexit.register(proc.kill)
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError(f"{binary} exited with {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            _SERVER[:] = [proc, port]
            return port
        except OSError:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError(f"{binary} did not answer")


def _value(node):
    if isinstance(node, ast.Expression):
        return _value(node.body)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp):
        return -_value(node.operand)
    a, b = _value(node.left), _value(node.right)
    if isinstance(node.op, ast.Add):
        return a + b
    if isinstance(node.op, ast.Sub):
        return a - b
    return a * b if isinstance(node.op, ast.Mult) else a / b


def solve(question: str, said: tuple[str, ...] = ()) -> tuple[str, float, str] | None:
    """(reply, value, expression), or None when this is not a quantity question or has no numbers.

    `said` is what the user said earlier in the conversation, oldest first.
    """
    if model_path() is None or not _ASKS.search(question):
        return None
    facts = [s for s in said if numbers(s)][-4:]
    text = " ".join([*facts, question])
    offered = numbers(text)
    if not offered:
        return None
    offered = list(dict.fromkeys([*offered, *CONSTANTS]))
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            "max_tokens": 60, "temperature": 0, "grammar": _grammar(offered)}
    with _LOCK:
        request = urllib.request.Request(
            f"http://127.0.0.1:{_port()}/v1/chat/completions", json.dumps(body).encode(),
            {"content-type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            expr = json.load(response)["choices"][0]["message"]["content"].strip()
    try:
        tree = ast.parse(expr, mode="eval")
        assert all(isinstance(n, OK) for n in ast.walk(tree))
        value = _value(tree)
    except (SyntaxError, AssertionError, ZeroDivisionError):
        return None
    shown = int(value) if abs(value - round(value)) < 1e-9 else round(value, 2)
    return f"{shown}\n\n{expr} = {shown}", value, expr
