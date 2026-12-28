"""Tool descriptions from open data, one catalogue per file, one JSON schema per line.

    python -m training.open_tool_docs [--out DIR]

The source is Team-ACE/ToolACE (Apache-2.0). Tools that share a name with a BFCL evaluation
function are left out. `refuse_benchmark` is called by every trainer that reads tool files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.eval_guard import (
    bfcl_eval_function_names,
    bfcl_schema_hashes,
    refuse_benchmark,
    sanitize_tool_name,
    schema_hash,
)

OUT = "/data/agent-work/open_tool_docs"


def main() -> None:
    from training.decision.toolace import conversations

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    out = Path(refuse_benchmark(ap.parse_args().out))
    banned = bfcl_eval_function_names()   # read only to exclude these names
    if not banned:
        raise SystemExit("no benchmark names found: cannot exclude them, so not writing")
    eval_hashes = bfcl_schema_hashes()
    out.mkdir(parents=True, exist_ok=True)
    seen, files, dropped = set(), 0, 0
    for tools, _ in conversations(False):
        fresh = []
        for tool in tools:
            name = tool["name"]
            if (name in banned or sanitize_tool_name(name) in banned
                    or schema_hash(tool) in eval_hashes):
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
