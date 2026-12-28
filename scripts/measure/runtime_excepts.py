"""Count which broad except handlers actually catch an exception during a run.

Usage:
  python scripts/measure/runtime_excepts.py [--report PATH] -- script.py [args...]
  python scripts/measure/runtime_excepts.py [--report PATH] -- -m package.module [args...]

The target runs in this process under sys.settrace. A handler counts as fired when
an exception event is seen in its frame and the next line event in that frame is
the handler's `except` line. Only frames whose file is in the census sites are traced.
Exceptions are not swallowed here: the target's own exit status is passed through,
and the report is written in a finally block.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import runpy
import sys
import threading
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load_census():
    spec = importlib.util.spec_from_file_location("except_census", HERE / "except_census.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["except_census"] = module
    spec.loader.exec_module(module)
    return module


class Tracer:
    """Counts handler entries for the census sites; one instance per run."""

    def __init__(self, sites, root: Path = ROOT) -> None:
        self.by_file: dict[str, dict[int, object]] = {}
        for s in sites:
            self.by_file.setdefault(os.path.join(root, s.path), {})[s.line] = s
        self.pending: dict[int, str] = {}
        self.counts: Counter = Counter()
        self.exc_types: dict[tuple[str, int], Counter] = {}

    def global_trace(self, frame, event, arg):
        if event == "call" and frame.f_code.co_filename in self.by_file:
            return self.local_trace
        return None

    def local_trace(self, frame, event, arg):
        if event == "exception":
            self.pending[id(frame)] = arg[0].__name__
        elif event == "line":
            exc_name = self.pending.pop(id(frame), None)
            if exc_name is not None:
                site = self.by_file[frame.f_code.co_filename].get(frame.f_lineno)
                if site is not None:
                    key = (site.path, site.line)
                    self.counts[key] += 1
                    self.exc_types.setdefault(key, Counter())[exc_name] += 1
        return self.local_trace

    def install(self) -> None:
        sys.settrace(self.global_trace)
        threading.settrace(self.global_trace)

    def remove(self) -> None:
        sys.settrace(None)
        threading.settrace(None)


def build_report(census, sites, tracer: Tracer, command: list[str], exit_status) -> dict:
    fired = []
    for s in sites:
        key = (s.path, s.line)
        if key in tracer.counts:
            fired.append({
                "file": s.path, "line": s.line, "handler": s.handler,
                "silent": s.silent, "on_api_path": s.on_api_path,
                "count": tracer.counts[key],
                "exception_types": dict(tracer.exc_types[key]),
            })
    fired.sort(key=lambda r: -r["count"])
    return {
        "command": command,
        "exit_status": exit_status,
        "sites_total": len(sites),
        "sites_fired": len(fired),
        "sites_silent_fired": sum(1 for r in fired if r["silent"]),
        "sites_api_path_fired": sum(1 for r in fired if r["on_api_path"]),
        "fired": fired,
    }


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    if "--" not in argv:
        raise SystemExit("usage: runtime_excepts.py [--report PATH] -- TARGET [args...]")
    cut = argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--report", help="write the JSON report to this path")
    args = parser.parse_args(argv[:cut])
    target = argv[cut + 1:]
    if not target:
        raise SystemExit("runtime_excepts: no target after --")
    return args, target


def run_target(target: list[str]):
    """Run a script or -m module as __main__, with sys.argv set as the target would see it."""
    if target[0] == "-m":
        if len(target) < 2:
            raise SystemExit("runtime_excepts: -m needs a module name")
        sys.argv = [target[1]] + target[2:]
        runpy.run_module(target[1], run_name="__main__", alter_sys=True)
    else:
        sys.argv = list(target)
        runpy.run_path(target[0], run_name="__main__")


def main(argv: list[str] | None = None) -> int:
    args, target = parse_args(list(sys.argv[1:] if argv is None else argv))
    census = _load_census()
    sites = census.collect_sites(ROOT)
    tracer = Tracer(sites)
    status = None
    tracer.install()
    try:
        run_target(target)
    except SystemExit as exc:
        status = exc.code if isinstance(exc.code, int) or exc.code is None else 1
        raise
    finally:
        tracer.remove()
        report = build_report(census, sites, tracer, target, status)
        text = json.dumps(report, indent=2)
        if args.report:
            Path(args.report).write_text(text + "\n", encoding="utf-8")
        else:
            print(text, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
