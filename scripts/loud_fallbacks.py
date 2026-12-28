#!/usr/bin/env python3
"""Make every silent broad `except` in the given files announce itself. Safe to run again.

    python3 scripts/loud_fallbacks.py [--check] FILE...
"""
import ast
import sys

LOUD = ("raise", "log", "warn", "trace", "print", "fell_back", "record", "_say", "decision", "stderr", "event")
IMPORT = "from core_py.loud import fell_back as _fell_back"


def silent(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            broad = node.type is None or (isinstance(node.type, ast.Name)
                                          and node.type.id in ("Exception", "BaseException"))
            body = " ".join(ast.unparse(x) for x in node.body).lower()
            if broad and not any(k in body for k in LOUD):
                yield node


def rewrite(source: str) -> tuple[str, int]:
    tree = ast.parse(source)
    found = sorted(silent(tree), key=lambda n: -n.body[0].lineno)
    if not found:
        return source, 0
    lines = source.split("\n")
    for node in found:
        first = node.body[0]
        if first.lineno == node.lineno:          # `except Exception: pass` on one line
            row = lines[first.lineno - 1]
            head, tail = row[:first.col_offset].rstrip(), row[first.col_offset:]
            indent = " " * (len(row) - len(row.lstrip()) + 4)
            lines[first.lineno - 1:first.lineno] = [head, indent + "_fell_back()", indent + tail]
        else:
            lines.insert(first.lineno - 1, " " * first.col_offset + "_fell_back()")
    if IMPORT not in source:
        head = 0
        for stmt in tree.body:
            docstring = isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            future = isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__"
            if not (docstring or future):
                break
            head = stmt.end_lineno
        lines.insert(head, IMPORT)
    out = "\n".join(lines)
    ast.parse(out)
    return out, len(found)


if __name__ == "__main__":
    check = "--check" in sys.argv
    total = 0
    for path in (a for a in sys.argv[1:] if a != "--check"):
        with open(path) as fh:
            new, n = rewrite(fh.read())
        total += n
        if n and not check:
            with open(path, "w") as fh:
                fh.write(new)
    print(f"{total} silent handlers {'found' if check else 'made loud'}")
    sys.exit(1 if check and total else 0)
