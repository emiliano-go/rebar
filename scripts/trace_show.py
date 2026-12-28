"""Print one chat turn's calls as a tree, errors marked.

    python scripts/trace_show.py <trace dir>            # the last turn
    python scripts/trace_show.py <trace dir> <turn id>
    python scripts/trace_show.py <trace dir> --errors   # every call that raised
"""
import json
import sys
from pathlib import Path


def read(folder: Path):
    for path in sorted(folder.glob("calls-*.jsonl")):
        with open(path, encoding="utf-8") as lines:
            for line in lines:
                yield path.stem.rsplit("-", 1)[-1], json.loads(line)


def main() -> None:
    folder = Path(sys.argv[1])
    calls, ends, order = {}, {}, []
    for pid, row in read(folder):
        key = (pid, row["id"])
        if row["type"] == "call":
            calls[key] = row
            order.append(key)
        else:
            ends[key] = row
    if "--errors" in sys.argv:
        for key in order:
            if ends.get(key, {}).get("type") == "error":
                print(calls[key]["turn"], calls[key]["fn"], ends[key]["error"], calls[key]["args"])
        return
    turns = [calls[k]["turn"] for k in order if calls[k]["turn"]]
    wanted = sys.argv[2] if len(sys.argv) > 2 else (turns[-1] if turns else "")
    depth = {}
    for key in order:
        call = calls[key]
        if call["turn"] != wanted:
            continue
        pid = key[0]
        depth[key] = depth.get((pid, call["parent"]), -1) + 1
        end = ends.get(key, {})
        mark = "!! " + end["error"] if end.get("type") == "error" else \
            "-> " + json.dumps(end.get("result"), ensure_ascii=False)[:120]
        print(f"{'  ' * depth[key]}{call['fn']} ({end.get('ms', '?')} ms) "
              f"{json.dumps(call['args'], ensure_ascii=False)[:120]} {mark}")


if __name__ == "__main__":
    main()
