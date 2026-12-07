"""Collect a byte-level source-code corpus from installed source trees.

The training arms so far read prose (TinyStories) or synthetic traces. This
builds the missing control: real source code as plain bytes, split into
train/val files that mkplain.py can turn into shards.

Selection rules are explicit because an unfair corpus would flatter the result:
  * only known source extensions,
  * no file with a NUL byte (that is an object file or a binary blob),
  * no file that is mostly non-printable,
  * exact-duplicate contents dropped (vendored copies of the same header),
  * a document is a whole file, so BOS/EOT land on file boundaries.

Usage:
  mkcode.py --out /data/ornith-byte/text/code --limit-mb 120 \
            --roots /usr/lib/python3.14 /usr/include
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

EXTS = (".py", ".pyi", ".h", ".hpp", ".c", ".cc", ".cpp", ".rs", ".go", ".js", ".ts")
SKIP_DIRS = {"__pycache__", ".git", "node_modules", "site-packages", "test", "tests",
             "venv", ".venv", "env", "dist", "build", ".next", "target", ".cache"}
SEP = b"\n<|doc|>\n"


def printable(raw: bytes) -> bool:
    """Reject binaries while keeping source that uses tabs and CRLF."""
    if b"\x00" in raw:
        return False
    bad = sum(1 for b in raw if b < 9 or (13 < b < 32) or b > 126)
    return bad * 20 <= len(raw)


def collect(roots, limit, max_file, min_bytes, holdout_every):
    seen: set[str] = set()
    train: list[bytes] = []
    val: list[bytes] = []
    total = 0
    stats = {"files": 0, "skipped_binary": 0, "skipped_small": 0, "skipped_dup": 0}
    t0 = time.time()
    for root in roots:
        for p in sorted(Path(root).rglob("*")):
            if not p.is_file() or p.suffix not in EXTS:
                continue
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            try:
                raw = p.read_bytes()
            except OSError:
                continue
            if len(raw) < min_bytes:
                stats["skipped_small"] += 1
                continue
            if len(raw) > max_file:
                raw = raw[:max_file]
            if not printable(raw):
                stats["skipped_binary"] += 1
                continue
            h = hashlib.sha1(raw).hexdigest()
            if h in seen:
                stats["skipped_dup"] += 1
                continue
            seen.add(h)
            stats["files"] += 1
            (val if stats["files"] % holdout_every == 0 else train).append(raw)
            total += len(raw)
            if total >= limit:
                break
        print("done %-30s %.1f MB train=%d val=%d %.0fs"
              % (root, total / 1e6, len(train), len(val), time.time() - t0), flush=True)
        if total >= limit:
            break
    return train, val, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="prefix; writes <out>-train.txt / <out>-val.txt")
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--limit-mb", type=float, default=120.0)
    ap.add_argument("--max-file-kb", type=int, default=64)
    ap.add_argument("--min-bytes", type=int, default=512)
    ap.add_argument("--holdout-every", type=int, default=50,
                    help="every Nth accepted file goes to val")
    a = ap.parse_args()

    train, val, stats = collect(a.roots, a.limit_mb * 1e6, a.max_file_kb * 1024,
                                a.min_bytes, a.holdout_every)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for name, docs in (("train", train), ("val", val)):
        p = Path(str(out) + f"-{name}.txt")
        with p.open("wb") as f:
            for d in docs:
                f.write(d.rstrip(b"\n") + SEP)
        print("wrote %-40s %8.2f MB %6d docs" % (p.name, p.stat().st_size / 1e6, len(docs)))
    print(json.dumps({**stats, "train_docs": len(train), "val_docs": len(val),
                      "train_mb": round(sum(map(len, train)) / 1e6, 2),
                      "val_mb": round(sum(map(len, val)) / 1e6, 2)}, indent=2))


if __name__ == "__main__":
    main()
