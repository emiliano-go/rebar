"""Start a server command, send requests, report peak RSS and weight-file bytes.

Usage:
  python scripts/measure/rss.py --cmd "python -m server --port 9000" \
      --ready-url http://127.0.0.1:9000/health \
      --request-file reqs.jsonl [--repeat 3] \
      --model name=/path/to/model_dir [--model ...] [--report out.json]

--request-file holds one JSON object per line: {"method": "POST", "path": "/x",
"body": {...}}. "method" defaults to POST when "body" is present, else GET.
--ready-url is polled until any HTTP response arrives (timeout --ready-timeout).

Peak RSS is the maximum over samples of the summed VmRSS of the server process and
its descendants (sampled every --interval seconds), plus the largest VmHWM any of
those processes reported. Weight bytes are summed file sizes under each model dir
for weight-like files (safetensors, bin, pt, pth, gguf, onnx, ckpt, npz).

The server is killed (process group) on exit. Nothing is written except the report.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx", ".ckpt", ".npz")


def weight_bytes(model_dir: Path) -> dict:
    """Return the weight-file bytes under a directory, with a per-file list."""
    files = []
    for p in sorted(model_dir.rglob("*")):
        if p.is_file() and p.name.lower().endswith(WEIGHT_SUFFIXES):
            files.append({"file": p.relative_to(model_dir).as_posix(),
                          "bytes": p.stat().st_size})
    return {"dir": str(model_dir), "bytes": sum(f["bytes"] for f in files), "files": files}


def _status_kb(pid: int, field: str) -> int | None:
    try:
        with open("/proc/%d/status" % pid, encoding="ascii") as fh:
            for line in fh:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    return None


def process_tree(root_pid: int) -> list[int]:
    """Return root_pid and all descendants, read from /proc stat files."""
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % entry, encoding="ascii") as fh:
                stat = fh.read()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        ppid = int(stat.rsplit(")", 1)[1].split()[1])
        children.setdefault(ppid, []).append(int(entry))
    out, stack = [], [root_pid]
    while stack:
        pid = stack.pop()
        out.append(pid)
        stack.extend(children.get(pid, []))
    return out


def sample(root_pid: int) -> tuple[int, int, int]:
    """Return (summed VmRSS bytes, largest VmHWM bytes, process count) for the tree."""
    rss_total, hwm_max, count = 0, 0, 0
    for pid in process_tree(root_pid):
        rss = _status_kb(pid, "VmRSS")
        if rss is None:
            continue
        count += 1
        rss_total += rss * 1024
        hwm_max = max(hwm_max, (_status_kb(pid, "VmHWM") or 0) * 1024)
    return rss_total, hwm_max, count


def wait_ready(url: str, timeout: float, proc: subprocess.Popen) -> float:
    """Poll url until any HTTP response arrives. Returns seconds waited."""
    start = time.monotonic()
    while True:
        if proc.poll() is not None:
            raise SystemExit("rss: server exited with status %s before ready" % proc.returncode)
        try:
            with urllib.request.urlopen(url, timeout=2):
                return time.monotonic() - start
        except urllib.error.HTTPError:
            return time.monotonic() - start
        except (urllib.error.URLError, OSError):
            pass
        if time.monotonic() - start > timeout:
            raise SystemExit("rss: server not ready at %s after %.0fs" % (url, timeout))
        time.sleep(0.2)


def load_requests(path: Path) -> list[dict]:
    reqs = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit("rss: %s line %d is not JSON: %s" % (path, n, exc)) from exc
        if "path" not in obj:
            raise SystemExit("rss: %s line %d has no path" % (path, n))
        reqs.append(obj)
    return reqs


def send(base: str, req: dict) -> int:
    """Send one request and return the HTTP status (0 when no response)."""
    body = req.get("body")
    data = None if body is None else json.dumps(body).encode("utf-8")
    method = req.get("method") or ("POST" if body is not None else "GET")
    request = urllib.request.Request(base + req["path"], data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=float(req.get("timeout", 600))) as resp:
            resp.read()
            return resp.status
    except urllib.error.HTTPError as exc:
        exc.read()
        return exc.code
    except (urllib.error.URLError, OSError):
        return 0


def measure(args: argparse.Namespace) -> dict:
    reqs = load_requests(Path(args.request_file))
    cmd = shlex.split(args.cmd)
    proc = subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, cwd=args.cwd or None)
    peak = {"rss": 0, "hwm": 0, "procs": 0}
    done = threading.Event()

    def sampler() -> None:
        while not done.is_set():
            rss, hwm, n = sample(proc.pid)
            peak["rss"] = max(peak["rss"], rss)
            peak["hwm"] = max(peak["hwm"], hwm)
            peak["procs"] = max(peak["procs"], n)
            done.wait(args.interval)

    statuses: list[int] = []
    thread = threading.Thread(target=sampler, daemon=True)
    try:
        ready_s = wait_ready(args.ready_url, args.ready_timeout, proc)
        thread.start()
        for _ in range(args.repeat):
            for req in reqs:
                statuses.append(send(args.base_url, req))
        time.sleep(args.settle)
    finally:
        done.set()
        if thread.is_alive():
            thread.join()
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    models = []
    for spec in args.model or []:
        name, _, path = spec.partition("=")
        if not name or not path:
            raise SystemExit("rss: --model expects NAME=DIR, got %r" % spec)
        models.append({"name": name, **weight_bytes(Path(path))})
    ok = sum(1 for s in statuses if 200 <= s < 300)
    return {
        "cmd": cmd,
        "ready_seconds": round(ready_s, 2),
        "requests": len(statuses),
        "http_2xx": ok,
        "http_other": len(statuses) - ok,
        "peak_rss_bytes": peak["rss"],
        "peak_rss_mib": round(peak["rss"] / 2**20, 1),
        "peak_vmhwm_bytes": peak["hwm"],
        "max_process_count": peak["procs"],
        "models": models,
        "weight_bytes_total": sum(m["bytes"] for m in models),
    }


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cmd", required=True, help="server command line")
    p.add_argument("--ready-url", required=True)
    p.add_argument("--base-url", help="prefix for request paths (default: ready-url origin)")
    p.add_argument("--request-file", required=True)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--interval", type=float, default=0.1, help="RSS sampling period, seconds")
    p.add_argument("--settle", type=float, default=1.0)
    p.add_argument("--ready-timeout", type=float, default=600.0)
    p.add_argument("--cwd")
    p.add_argument("--model", action="append", metavar="NAME=DIR")
    p.add_argument("--report", help="write JSON here as well as printing it")
    args = p.parse_args(argv)
    if args.base_url is None:
        from urllib.parse import urlsplit
        parts = urlsplit(args.ready_url)
        args.base_url = "%s://%s" % (parts.scheme, parts.netloc)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    report = measure(args)
    text = json.dumps(report, indent=2)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
