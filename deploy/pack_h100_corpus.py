#!/usr/bin/env python3
"""Fast, comprehensive local corpus packer for H100 writer training.

Scans local Python files (CPython stdlib, rebar, rebar-math) for CODE + 30% FIM,
local JSONL datasets under rebar/data/ for ANSWER + <ABSTAIN>, and generates
25,000 synthetic COMPUTE (SQL + SymPy) + BASH + swapped-role twins_role rows.
Writes sharded JSONL files to /data/writer_full/ (or /tmp/writer_full/).
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Iterator

SHARD_SIZE = 50_000
RNG = random.Random(42)

# Simple delexicalization: normalize absolute user paths & long hex/uuid literals
_ABS_PATH_RE = re.compile(r"/home/[^/\s\"']+/")
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{16,}\b")


def delex(text: str) -> str:
    text = _ABS_PATH_RE.sub("/workspace/", text)
    text = _HEX_RE.sub("<HEX>", text)
    return text


def iter_python_rows() -> Iterator[dict]:
    roots: list[Path] = []
    uv_py = Path("/home/eclipse/.local/share/uv/python")
    if uv_py.exists():
        roots.append(uv_py)
    else:
        roots.append(Path(sys.prefix))
    for p in (
        Path("/home/eclipse/Documents/GitHub/rebar"),
        Path("/home/eclipse/Documents/GitHub/rebar-math"),
    ):
        if p.exists():
            roots.append(p)

    seen_hashes: set[int] = set()
    for root in roots:
        for py_path in root.rglob("*.py"):
            # Skip huge/irrelevant vendored or cache dirs
            parts = py_path.parts
            if any(x in parts for x in ("__pycache__", ".git", "node_modules", "target", ".venv")):
                continue
            try:
                raw = py_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if len(raw) < 40 or len(raw) > 200_000:
                continue
            code = delex(raw.strip())
            h = hash(code)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            rel = py_path.name
            # 30% FIM rows, 70% standard CODE rows
            if RNG.random() < 0.30 and len(code) >= 120:
                n = len(code)
                a = RNG.randint(int(n * 0.15), int(n * 0.45))
                b = RNG.randint(int(n * 0.55), int(n * 0.85))
                pre, mid, suf = code[:a], code[a:b], code[b:]
                yield {
                    "mode": "CODE",
                    "subtype": "fim",
                    "request": f"Fill in the middle for {rel}",
                    "source": f"<FIM_PRE>{pre}<FIM_SUF>{suf}",
                    "target": mid,
                }
            else:
                # Split into chunks of ~2000 chars so sequence lengths stay bounded
                for i in range(0, len(code), 2000):
                    chunk = code[i : i + 2000]
                    if len(chunk) < 40:
                        continue
                    yield {
                        "mode": "CODE",
                        "subtype": "code",
                        "request": f"Write Python code for {rel}",
                        "source": "",
                        "target": chunk,
                    }


def iter_jsonl_rows() -> Iterator[dict]:
    data_root = Path("/home/eclipse/Documents/GitHub/rebar/data")
    subdirs = [
        "open_real_80k",
        "discriminative_core_40k",
        "open_hotpotqa",
        "open_musique",
        "open_plan",
    ]
    for sub in subdirs:
        sub_path = data_root / sub
        if not sub_path.exists():
            continue
        for jpath in sub_path.rglob("*.jsonl"):
            try:
                with jpath.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        q = str(
                            row.get("question")
                            or row.get("request")
                            or row.get("query")
                            or row.get("prompt")
                            or ""
                        ).strip()
                        ev = str(
                            row.get("evidence")
                            or row.get("context")
                            or row.get("source")
                            or ""
                        ).strip()
                        ans = row.get("target") or row.get("answer") or row.get("output")
                        is_neg = bool(row.get("abstain") or row.get("unanswerable") or row.get("label") == 0)
                        if is_neg or not ans or str(ans).strip() == "":
                            target = "<ABSTAIN>"
                        else:
                            target = delex(str(ans).strip())
                        yield {
                            "mode": "ANSWER",
                            "subtype": sub,
                            "request": delex(q[:240] if q else f"Answer from {sub}"),
                            "source": delex(ev[:1800]),
                            "target": target,
                        }
            except OSError:
                continue


def iter_synthetic_rows(count: int = 25_000) -> Iterator[dict]:
    tables = ["orders", "users", "events", "invoices", "sessions", "products"]
    cols = ["id", "user_id", "amount", "created_at", "status", "region"]
    cmds = ["rg", "find", "wc -l", "sort", "uniq -c", "du -sh", "git status", "pytest -q"]
    roles_a = ["Alice", "Bob", "Carol", "Dave", "Eve"]
    roles_b = ["manager", "engineer", "analyst", "reviewer", "auditor"]

    for i in range(count):
        kind = i % 4
        if kind == 0:
            # SQL COMPUTE
            t = tables[i % len(tables)]
            c = cols[i % len(cols)]
            thresh = (i % 50) * 10 + 5
            yield {
                "mode": "COMPUTE",
                "subtype": "sql",
                "request": f"Count rows in {t} where {c} > {thresh}",
                "source": f"TABLE {t} ({', '.join(cols)})",
                "target": f"SELECT COUNT(*) FROM {t} WHERE {c} > {thresh};",
            }
        elif kind == 1:
            # SymPy COMPUTE
            a = (i % 19) + 2
            b = (i % 13) + 1
            yield {
                "mode": "COMPUTE",
                "subtype": "sympy",
                "request": f"Differentiate {a}*x**3 + {b}*x with respect to x",
                "source": "sympy",
                "target": f"{3 * a}*x**2 + {b}",
            }
        elif kind == 2:
            # BASH
            cmd = cmds[i % len(cmds)]
            yield {
                "mode": "COMPUTE",
                "subtype": "bash",
                "request": f"Run {cmd} on workspace",
                "source": "shell: bash",
                "target": f"{cmd} .",
            }
        else:
            # Swapped-role twins_role
            p1 = roles_a[i % len(roles_a)]
            p2 = roles_a[(i + 1) % len(roles_a)]
            r1 = roles_b[i % len(roles_b)]
            r2 = roles_b[(i + 1) % len(roles_b)]
            yield {
                "mode": "ANSWER",
                "subtype": "twins_role",
                "request": f"Who is the {r2}?",
                "source": f"[S1] {p1} is the {r1} and {p2} is the {r2}.",
                "target": f"{p2} [S1].",
            }


def pick_out_dir() -> Path:
    primary = Path("/data/writer_full")
    try:
        primary.mkdir(parents=True, exist_ok=True)
        probe = primary / ".write_test"
        probe.write_text("ok")
        probe.unlink()
        return primary
    except OSError:
        fallback = Path("/tmp/writer_full")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def main() -> None:
    out_dir = pick_out_dir()
    # Clean old shards if any
    for old in out_dir.glob("shard_*.jsonl"):
        old.unlink()

    total_rows = 0
    total_chars = 0
    shard_idx = 0
    shard_rows = 0
    shard_file = (out_dir / f"shard_{shard_idx:04d}.jsonl").open("w", encoding="utf-8")

    def write_row(row: dict) -> None:
        nonlocal total_rows, total_chars, shard_idx, shard_rows, shard_file
        line = json.dumps(row, ensure_ascii=False) + "\n"
        shard_file.write(line)
        total_rows += 1
        total_chars += len(line)
        shard_rows += 1
        if shard_rows >= SHARD_SIZE:
            shard_file.close()
            shard_idx += 1
            shard_rows = 0
            shard_file = (out_dir / f"shard_{shard_idx:04d}.jsonl").open("w", encoding="utf-8")

    for row in iter_python_rows():
        write_row(row)
    for row in iter_jsonl_rows():
        write_row(row)
    for row in iter_synthetic_rows(25_000):
        write_row(row)

    shard_file.close()

    total_bytes = sum(p.stat().st_size for p in out_dir.glob("shard_*.jsonl"))
    est_tokens = total_chars // 4
    mb = total_bytes / (1024 * 1024)
    gb = total_bytes / (1024 * 1024 * 1024)
    print(f"OUT_DIR={out_dir}")
    print(f"SHARDS={shard_idx + 1}")
    print(f"TOTAL_ROWS={total_rows}")
    print(f"EST_TOKENS={est_tokens}")
    print(f"TOTAL_MB={mb:.2f}")
    print(f"TOTAL_GB={gb:.4f}")


if __name__ == "__main__":
    main()
