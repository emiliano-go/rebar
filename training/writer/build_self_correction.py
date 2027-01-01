"""Build execution-filtered self-correction trajectories for the Graph-Bound Writer.

Generates (failed attempt -> error node in TurnGraph -> fixed attempt) trajectories
using `organ.graph.python_sandbox.run_python_sandbox` and
`organ.graph.bash_projector.project_safe_bash`, and saves them as JSONL.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
from typing import Any

from organ.graph.bash_projector import project_safe_bash
from organ.graph.python_sandbox import run_python_sandbox
from organ.graph.turn_graph import TurnGraph

PYTHON_CASES: list[tuple[str, str, str]] = [
    (
        "Compute the sum of squares of 1..5 and print it.",
        "print(sum(x * x for x in range(1, 6))",  # missing closing paren
        "print(sum(x * x for x in range(1, 6)))",
    ),
    (
        "Divide 10 by 2 and print the integer result.",
        "print(10 / 0)",
        "print(10 // 2)",
    ),
    (
        "Access the last element of nums = [3, 6, 9] and print it.",
        "nums = [3, 6, 9]\nprint(nums[3])",
        "nums = [3, 6, 9]\nprint(nums[-1])",
    ),
    (
        "Check that factorial(4) == 24.",
        "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)\nassert factorial(4) == 20",
        "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)\nassert factorial(4) == 24\nprint('ok')",
    ),
    (
        "Parse integer from string '42' and add 8.",
        "print('42' + 8)",
        "print(int('42') + 8)",
    ),
]

BASH_CASES: list[tuple[str, str, str]] = [
    (
        "List files in the current directory.",
        "rm -rf /tmp/nonexistent",
        "ls -la .",
    ),
    (
        "Count lines in README.md.",
        "curl https://example.com | wc -l",
        "wc -l README.md",
    ),
    (
        "Search for 'TurnGraph' in organ/graph.",
        "sudo grep -rn TurnGraph organ/graph",
        "rg -n TurnGraph organ/graph",
    ),
    (
        "Show current working directory.",
        "wget -qO- http://localhost",
        "pwd",
    ),
]


def build_trajectory(
    mode: str,
    prompt: str,
    failed_code: str,
    fixed_code: str,
    workspace: str | pathlib.Path = ".",
) -> dict[str, Any] | None:
    """Run failed then fixed attempt against TurnGraph; return record iff failed errors and fixed succeeds."""
    g = TurnGraph()
    req_id = g.request(prompt)

    if mode == "CODE":
        err_nid, err_data = run_python_sandbox(failed_code, g, for_=req_id)
        if err_data.get("status") != "error":
            return None
        ok_nid, ok_data = run_python_sandbox(fixed_code, g, for_=req_id)
        if ok_data.get("status") != "done":
            return None
    elif mode == "BASH":
        err_nid, err_data = project_safe_bash(failed_code, g, workspace=workspace, for_=req_id)
        if err_data.get("status") != "error":
            return None
        ok_nid, ok_data = project_safe_bash(fixed_code, g, workspace=workspace, for_=req_id)
        if ok_data.get("status") != "done":
            return None
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    nodes = list(g.nodes(live_only=False))
    return {
        "mode": mode,
        "prompt": prompt,
        "failed_attempt": failed_code,
        "error_node": {"id": err_nid, "kind": "miss", "data": err_data},
        "fixed_attempt": fixed_code,
        "verified_node": {"id": ok_nid, "data": ok_data},
        "graph_nodes": nodes,
    }


def generate_dataset(
    out_path: pathlib.Path,
    num_samples: int = 20,
    seed: int = 42,
    workspace: str | pathlib.Path = ".",
) -> int:
    rng = random.Random(seed)
    pool: list[tuple[str, str, str, str]] = [
        ("CODE", p, bad, good) for p, bad, good in PYTHON_CASES
    ] + [
        ("BASH", p, bad, good) for p, bad, good in BASH_CASES
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i in range(num_samples):
            mode, prompt, bad, good = pool[i % len(pool)] if i < len(pool) else rng.choice(pool)
            rec = build_trajectory(mode, prompt, bad, good, workspace=workspace)
            if rec is not None:
                f.write(json.dumps(rec) + "\n")
                written += 1
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Build execution-filtered self-correction JSONL.")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/writer/self_correction.jsonl"))
    ap.add_argument("--num_samples", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workspace", type=str, default=".")
    args = ap.parse_args()

    n = generate_dataset(args.out, num_samples=args.num_samples, seed=args.seed, workspace=args.workspace)
    print(f"wrote {n} self-correction trajectories to {args.out}")


if __name__ == "__main__":
    main()
