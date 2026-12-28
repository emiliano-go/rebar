"""Tool descriptions from open data, one catalogue per file, one JSON schema per line.

    python -m training.open_tool_docs [--out DIR]

The source is Team-ACE/ToolACE (Apache-2.0). Tools that share a name with a BFCL evaluation
function are left out. `refuse_benchmark` is called by every trainer that reads tool files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

OUT = "/data/agent-work/open_tool_docs"


def refuse_benchmark(path: str) -> str:
    """A benchmark folder is never a training source, whatever the option says."""
    low = str(Path(path).resolve()).lower()
    if any(mark in low for mark in ("bfcl", "gorilla/berkeley", "gaia", "longmemeval")):
        raise SystemExit(f"refusing to train from benchmark data: {path}")
    return path


def main() -> None:
    from training.decision.toolace import conversations
    from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    out = Path(ap.parse_args().out)
    banned = bfcl_eval_function_names()   # read only to exclude these names
    if not banned:
        raise SystemExit("no benchmark names found: cannot exclude them, so not writing")
    out.mkdir(parents=True, exist_ok=True)
    seen, files, dropped = set(), 0, 0
    for tools, _ in conversations(False):
        fresh = []
        for tool in tools:
            name = tool["name"]
            if name in banned or sanitize_tool_name(name) in banned:
                dropped += 1
            elif name not in seen:
                seen.add(name)
                fresh.append(tool)
        if len(fresh) >= 2:
            (out / f"catalogue_{files:05d}.json").write_text("".join(json.dumps(t) + "\n" for t in fresh))
            files += 1
        if files >= 400:
            break
    print(f"== {files} catalogues, {len(seen)} tools, {dropped} benchmark-named tools left out")


if __name__ == "__main__":
    main()
