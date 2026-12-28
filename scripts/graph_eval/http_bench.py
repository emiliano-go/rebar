"""Benchmarks through the server's chat API, so every part of the system takes its turn.

    python scripts/graph_eval/http_bench.py gaia <run> [--limit N]
    python scripts/graph_eval/http_bench.py bfcl <run> [--limit N] [--categories a,b]

Questions and answers stay in the run folder under /data/agent-work/graph-eval; only counts are
printed. Nothing here tunes or trains on them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

SERVER = "http://127.0.0.1:8797/v1/chat/completions"


def ask(messages, tools=None, timeout=600):
    body = {"model": "rebar", "messages": messages}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(SERVER, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as out:
        return json.load(out)["choices"][0]["message"]


def _json_schema(node):
    """BFCL writes "dict" and "float" where the chat API says "object" and "number"."""
    if isinstance(node, dict):
        names = {"dict": "object", "float": "number", "tuple": "array"}
        return {k: names.get(v, v) if k == "type" and isinstance(v, str) else _json_schema(v)
                for k, v in node.items()}
    return [_json_schema(x) for x in node] if isinstance(node, list) else node


def bfcl(run: Path, limit: int, wanted: str) -> None:
    common.setup_env()
    import bfcl_official as V3
    import bfcl_run
    import bfcl_v4_official as V4
    V3._prepare_bfcl()
    V4.install_v4_checker_shims()
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    totals = [0, 0]
    for category in (wanted.split(",") if wanted else V4.SINGLE_TURN):
        instances = V4.load_category(category)
        possible = V4.load_possible_answers(category)
        language = V4._language(category)
        rows = instances[:limit] if limit else instances
        right = called = errors = 0
        with open(run / f"{category}.jsonl", "w", encoding="utf-8") as out:
            for inst in rows:
                tools = [{"type": "function", "function": _json_schema(f)}
                         for f in inst["function"]]
                ok, calls, problem = False, [], ""
                try:
                    reply = ask(inst["question"][0], tools)
                    raw = [(c["function"]["name"], json.loads(c["function"]["arguments"] or "{}"))
                           for c in reply.get("tool_calls") or []]
                    called += bool(raw)
                    if "irrelevance" in category:
                        ok = not raw
                    elif "relevance" in category:
                        ok = bool(raw)
                    else:
                        specs = bfcl_run._instance_specs(inst["function"])
                        calls = [V3.render_call(n, a, V3._spec_entry(specs[n])[0], language)
                                 for n, a in raw]
                        ok = bool(raw) and bool(ast_checker(
                            inst["function"], calls, possible.get(inst["id"], []), language,
                            category, V3.MODEL_NAME).get("valid"))
                except Exception as exc:  # counted as wrong, and said so
                    errors, problem = errors + 1, f"{type(exc).__name__}: {exc}"[:200]
                right += ok
                out.write(json.dumps({"id": inst["id"], "ok": ok, "calls": calls,
                                      "error": problem}, default=str) + "\n")
        totals = [totals[0] + right, totals[1] + len(rows)]
        print(f"== {category}: {right}/{len(rows)} = {100 * right / len(rows):.1f}% "
              f"(made a call on {called}, errors {errors})", flush=True)
    print(f"== SINGLE TURN {totals[0]}/{totals[1]} = {100 * totals[0] / totals[1]:.1f}%", flush=True)


def gaia(run: Path, limit: int) -> None:
    sys.path.insert(0, str(common.REPO / "bench" / "gaia_full"))
    import pyarrow.parquet as parquet
    from gaia_scorer import question_scorer

    data = "/data/agent-work/tmp/gaia_gdpval/gaia_text_only/data/validation-00000-of-00001.parquet"
    rows = parquet.read_table(data).to_pylist()
    rows = rows[:limit] if limit else rows
    truth = "Final answer" if "Final answer" in rows[0] else "answer"
    right = anywhere = empty = errors = 0
    began = time.time()
    with open(run / "gaia.jsonl", "w", encoding="utf-8") as out:
        for n, row in enumerate(rows, 1):
            text, problem = "", ""
            try:
                text = ask([{"role": "user", "content": row.get("Question") or row["question"]}]
                           ).get("content") or ""
            except Exception as exc:
                errors, problem = errors + 1, f"{type(exc).__name__}: {exc}"[:200]
            gold = str(row[truth])
            ok = bool(text) and question_scorer(text, gold)
            loose = any(question_scorer(line.strip(), gold) for line in text.split("\n"))
            right, anywhere, empty = right + ok, anywhere + loose, empty + (not text)
            out.write(json.dumps({"n": n, "ok": ok, "loose": loose, "reply": text,
                                  "error": problem}) + "\n")
            if n % 20 == 0 or n == len(rows):
                print(f"== gaia {n}/{len(rows)}: exact {right}, on a line of its own {anywhere}, "
                      f"empty {empty}, errors {errors}, {time.time() - began:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("bfcl", "gaia"))
    ap.add_argument("run")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--categories", default="")
    args = ap.parse_args()
    run = common.run_dir_for(args.run)
    run.mkdir(parents=True, exist_ok=True)
    if args.what == "bfcl":
        bfcl(run, args.limit, args.categories)
    else:
        gaia(run, args.limit)


if __name__ == "__main__":
    main()
