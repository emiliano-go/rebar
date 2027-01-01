"""Deterministic JSONL dataset builders for Stage A 350M Writer under data/writer/."""

from __future__ import annotations

import ast
import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "data/writer"
ANSWER_SRC = REPO_ROOT / "data/open_plan/answer_gen_train.jsonl"

SKIP_DIRS = {".venv", ".git", "__pycache__", ".pytest_cache", "node_modules", "build", "dist"}


def write_jsonl(path: Path, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def format_fim_sample(snippet: str, rng: random.Random) -> dict[str, str] | None:
    """Split a code snippet into delexicalized <PREFIX>, <SUFFIX>, <MIDDLE> FIM format."""
    lines = snippet.splitlines(keepends=True)
    if len(lines) < 3:
        return None
    start = rng.randint(1, len(lines) - 2)
    end = rng.randint(start + 1, len(lines) - 1)
    prefix = "".join(lines[:start])
    middle = "".join(lines[start:end])
    suffix = "".join(lines[end:])
    return {
        "prefix": prefix,
        "suffix": suffix,
        "middle": middle,
        "prompt": f"<PREFIX>{prefix}<SUFFIX>{suffix}<MIDDLE>",
        "target": middle,
    }


def build_code_train(
    max_rows: int = 20000,
    fim_ratio: float = 0.30,
    seed: int = 42,
) -> list[dict]:
    """Extract function/class AST samples from repo Python files (~30% as FIM tasks)."""
    rng = random.Random(seed)
    rows: list[dict] = []
    py_files = sorted(
        p for p in REPO_ROOT.rglob("*.py")
        if not any(part in SKIP_DIRS for part in p.parts)
    )
    for py_path in py_files:
        try:
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src)
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        lines = src.splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if not hasattr(node, "lineno") or not hasattr(node, "end_lineno") or node.end_lineno is None:
                continue
            snippet = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            if len(snippet) < 20 or len(snippet) > 4000:
                continue
            doc = ast.get_docstring(node) or ""
            fim_data = format_fim_sample(snippet, rng) if rng.random() < fim_ratio else None
            if fim_data is not None:
                rows.append({
                    "id": f"code:{rel}:{node.name}:{node.lineno}",
                    "task": "code_fim",
                    "fim": True,
                    "file": rel,
                    "symbol": node.name,
                    "kind": type(node).__name__,
                    "docstring": doc,
                    "prefix": fim_data["prefix"],
                    "suffix": fim_data["suffix"],
                    "middle": fim_data["middle"],
                    "prompt": fim_data["prompt"],
                    "target": fim_data["target"],
                })
            else:
                rows.append({
                    "id": f"code:{rel}:{node.name}:{node.lineno}",
                    "task": "code",
                    "fim": False,
                    "file": rel,
                    "symbol": node.name,
                    "kind": type(node).__name__,
                    "docstring": doc,
                    "target": snippet,
                })
            if len(rows) >= max_rows:
                return rows
    return rows


def build_answer_train(max_rows: int = 50000) -> list[dict]:
    """Build answer_train.jsonl from data/open_plan/answer_gen_train.jsonl."""
    rows: list[dict] = []
    if not ANSWER_SRC.exists():
        return rows
    with ANSWER_SRC.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if len(rows) >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            src = json.loads(line)
            rows.append({
                "id": f"ans:{src.get('chain_id', idx)}:{src.get('hop', 0)}",
                "task": "answer",
                "question": src.get("question", ""),
                "evidence": src.get("evidence", []),
                "target": src.get("target") or src.get("answer", ""),
                "source": src.get("source", ""),
            })
    return rows


def build_compute_train(n_rows: int = 10000, seed: int = 42) -> list[dict]:
    """Generate deterministic arithmetic, unit, and aggregation compute samples."""
    rng = random.Random(seed)
    rows: list[dict] = []
    ops = [
        ("add", "+", lambda a, b: a + b),
        ("sub", "-", lambda a, b: a - b),
        ("mul", "*", lambda a, b: a * b),
    ]
    for i in range(n_rows):
        kind = i % 3
        if kind == 0:
            op_name, sym, fn = ops[i % len(ops)]
            a, b = rng.randint(2, 999), rng.randint(2, 999)
            rows.append({
                "id": f"compute:arith:{i}",
                "task": "compute",
                "subtype": op_name,
                "prompt": f"Compute {a} {sym} {b}.",
                "target": str(fn(a, b)),
            })
        elif kind == 1:
            items = rng.randint(2, 25)
            price = rng.randint(5, 120)
            rows.append({
                "id": f"compute:total:{i}",
                "task": "compute",
                "subtype": "total_cost",
                "prompt": f"If {items} units cost ${price} each, what is the total?",
                "target": f"${items * price}",
            })
        else:
            days = rng.randint(1, 30)
            hours = days * 24
            rows.append({
                "id": f"compute:unit:{i}",
                "task": "compute",
                "subtype": "days_to_hours",
                "prompt": f"Convert {days} days to hours.",
                "target": f"{hours} hours",
            })
    return rows


def build_twins_role(n_pairs: int = 500, seed: int = 42) -> list[dict]:
    """Generate twin-sentence pairs with identical surface words but swapped roles."""
    rng = random.Random(seed)
    items = ["notebooks", "sensors", "tickets", "servers", "crates", "licenses"]
    places = ["Austin", "Berlin", "Kyoto", "Toronto", "Lisbon", "Oslo"]
    rows: list[dict] = []
    for i in range(n_pairs):
        a = rng.randint(12, 95)
        b = rng.randint(12, 95)
        while b == a:
            b = rng.randint(12, 95)
        item = items[i % len(items)]
        place = places[i % len(places)]
        rows.append({
            "id": f"twin:{i}:A",
            "twin_group": i,
            "task": "twins_role",
            "text": f"Ordered {a} {item} for {b} dollars in {place}.",
            "roles": {"count": a, "price": b, "item": item, "place": place},
        })
        rows.append({
            "id": f"twin:{i}:B",
            "twin_group": i,
            "task": "twins_role",
            "text": f"Ordered {b} {item} for {a} dollars in {place}.",
            "roles": {"count": b, "price": a, "item": item, "place": place},
        })
    return rows


def build_exam_unseen_libs() -> list[dict]:
    """Generate 20 synthetic unseen libraries for out-of-distribution exam evaluation."""
    libs = [
        ("zephyr_cache", "TTLStore", "put(key, val, ttl_sec)", "Store a key with 60s TTL."),
        ("quarry_orm", "TableView", "filter_eq(col, val)", "Filter rows where status == 'active'."),
        ("lumina_plot", "Canvas2D", "draw_bar(x, y, color)", "Render a bar chart with blue bars."),
        ("kestrel_rpc", "Channel", "call_async(method, payload)", "Invoke 'ping' RPC asynchronously."),
        ("bramble_fs", "Vault", "atomic_write(path, data)", "Atomically write bytes to config.bin."),
        ("solstice_tz", "Clock", "shift_zone(dt, zone)", "Convert UTC timestamp to Asia/Tokyo."),
        ("cobalt_vec", "Index", "top_k(query_vec, k=5)", "Retrieve top 5 nearest neighbors."),
        ("harbor_queue", "Broker", "ack_batch(msg_ids)", "Acknowledge a batch of message IDs."),
        ("thistle_cfg", "Schema", "load_strict(yaml_path)", "Load and validate strict YAML config."),
        ("verdigris_log", "Span", "emit_metric(name, value)", "Emit latency_ms metric of 14.2."),
        ("anvil_diff", "Patcher", "apply_hunk(src, hunk)", "Apply a unified diff hunk cleanly."),
        ("cirrus_stream", "Window", "tumbling(sec=30)", "Create a 30-second tumbling window."),
        ("mosaic_grid", "TileMap", "merge_adjacent(tiles)", "Merge adjacent grid tiles."),
        ("pyrite_hash", "Digest", "blake3_hex(stream)", "Compute BLAKE3 hex digest of stream."),
        ("fern_graph", "DAG", "topo_order(nodes)", "Return topological ordering of DAG."),
        ("basalt_kv", "Engine", "scan_prefix(prefix)", "Iterate keys starting with 'user:'."),
        ("opal_lint", "Checker", "check_ast(tree, rules)", "Run lint rules over parsed AST."),
        ("tundra_lock", "Lease", "renew(lease_id, sec=15)", "Renew distributed lease for 15s."),
        ("vesper_mail", "Mailer", "send_signed(to, body)", "Send DKIM-signed email."),
        ("cairn_trace", "Recorder", "flush_ring(max_items=100)", "Flush up to 100 trace events."),
    ]
    rows: list[dict] = []
    for idx, (lib, cls_name, method_sig, task_desc) in enumerate(libs):
        rows.append({
            "id": f"exam_lib:{idx:02d}:{lib}",
            "task": "exam_unseen_libs",
            "library": lib,
            "api": f"{lib}.{cls_name}.{method_sig}",
            "prompt": f"Using `{lib}` (`{cls_name}.{method_sig}`), {task_desc}",
            "target": f"from {lib} import {cls_name}\nobj = {cls_name}()\n# {method_sig}",
        })
    return rows


def main() -> None:
    counts = {
        "code_train.jsonl": write_jsonl(OUT_DIR / "code_train.jsonl", build_code_train()),
        "answer_train.jsonl": write_jsonl(OUT_DIR / "answer_train.jsonl", build_answer_train()),
        "compute_train.jsonl": write_jsonl(OUT_DIR / "compute_train.jsonl", build_compute_train()),
        "twins_role.jsonl": write_jsonl(OUT_DIR / "twins_role.jsonl", build_twins_role()),
        "exam_unseen_libs.jsonl": write_jsonl(OUT_DIR / "exam_unseen_libs.jsonl", build_exam_unseen_libs()),
    }
    for name, count in counts.items():
        print(f"{OUT_DIR / name}: {count} rows")


if __name__ == "__main__":
    main()
