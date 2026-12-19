#!/usr/bin/env python3
"""code_grounding_probe: deterministic code grounding, measured end to end.

The code lane is copy, not generation: the command kind comes from the user's
words, values are copied out of the same sentence, and a mis-copied token is
resolved against the repository's own identifiers. This probe measures that
contract on saved rows - it never loads a checkpoint and needs no GPU.

For every mode it reports, per row:

  exact    the production parser extracted the same command and values as the
           canonical target
  done     it recognised a code command at all
  wrong    it recognised one but with a different value
  abstain  it refused to claim the turn
  p50/p95  wall time per row

Modes are cumulative: ``strict`` is the grammar before grounding (what the
lane did with a typo: nothing), ``grounded`` adds typo-tolerant source
parsing, ``grounded+vocab`` also resolves paths/names against the archive's
file list. ``--perturb N`` re-messes every row N more times (glued keyword,
dropped/doubled byte, synonym verb, filler) so the numbers are not only the
saved split's own noise. ``--general`` scores a non-code row file and reports
how many rows each mode wrongly sends to the code lane: tolerance must not
cost general routing.

Usage:
  python3 bench/code/code_grounding_probe.py \
      --rows /data/agent-work/tmp/codeintent_holdout/val_held.jsonl \
      --files "src/roles.py,pkg/reader.rs,tests/test_policy.py" --perturb 1
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core_py import code_commands as cc  # noqa: E402
from core_py import code_ground as cg  # noqa: E402

PARSERS = (cc.generate_command, cc.scaffold_command, cc.outline_command,
           cc.review_command)
SYNONYM = {"review": ["look over", "check", "audit"],
           "outline": ["map out", "summarize the structure of"],
           "explain": ["walk me through", "describe"],
           "generate": ["stamp", "create"],
           "scaffold": ["bootstrap", "set up"]}


def load(path, limit=0):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def repo_files(root, max_files):
    out = []
    root = os.path.abspath(root)
    for base, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs
                   if d not in (".git", "__pycache__", ".venv", "node_modules",
                                "target", "models")]
        for name in names:
            out.append(os.path.relpath(os.path.join(base, name), root))
            if len(out) >= max_files:
                return out
    return out


def perturb(text, kind, rng):
    """One seeded messing of a command, of the kinds the lane must survive."""
    ws = text.split()
    if not ws:
        return text
    op = rng.randrange(5)
    if op == 0:  # glue a keyword to its neighbour: "ledger from" -> "ledgerfrom"
        at = [i for i, w in enumerate(ws) if w.lower() in ("from", "renaming",
                                                          "to")]
        if at:
            i = rng.choice(at)
            if i > 0:
                ws[i - 1] += ws[i]
                del ws[i]
            elif i + 1 < len(ws):
                ws[i] += ws[i + 1]
                del ws[i + 1]
    elif op == 1:  # drop one byte from a path-shaped token
        at = [i for i, w in enumerate(ws) if "/" in w or "." in w]
        if at:
            i = rng.choice(at)
            w = ws[i]
            if len(w) > 4:
                j = rng.randrange(1, len(w))
                ws[i] = w[:j] + w[j + 1:]
    elif op == 2:  # double one byte of a keyword
        at = [i for i, w in enumerate(ws) if w.lower() in ("from", "renaming",
                                                          "to")]
        if at:
            i = rng.choice(at)
            w = ws[i]
            j = rng.randrange(len(w))
            ws[i] = w[:j] + w[j] + w[j:]
    elif op == 3:  # a synonym verb
        words = SYNONYM.get(kind) or []
        if words and ws:
            ws[0] = rng.choice(words)
    elif op == 4:  # filler in front
        ws.insert(0, rng.choice(["please", "hey", "can you", "quickly"]))
    return " ".join(ws)


def parse(text, vocab, fuzzy):
    for fn in PARSERS:
        got = fn(text, vocab=vocab, fuzzy=fuzzy)
        if got is not None:
            return got
    return None


def semantic(got):
    """The comparable command identity of one parser result."""
    if got is None:
        return None
    if "new_name" in got:
        return ("generate", got["new_name"], got["template"],
                tuple(cg.source_slots(got.get("command", ""))["rename_pairs"]))
    if "name" in got and "templates" in got:
        return ("scaffold", got["name"], got["templates"],
                tuple(cg.source_slots(got.get("command", ""))["rename_pairs"]))
    if "kind" in got:
        return ("outline", got.get("path"), got.get("payload"))
    return ("review", got.get("path"), got.get("payload"),
            bool(got.get("security")))


def measure(rows, vocab, fuzzy, perturb_n, seed):
    rng = random.Random(seed)
    exact = done = wrong = 0
    times = []
    misses = []
    for row in rows:
        text = row["text"]
        for _ in range(perturb_n):
            text = perturb(text, row.get("kind") or "", rng)
        want = semantic(parse(row["target"], None, fuzzy=False))
        started = time.perf_counter()
        got = parse(text, vocab, fuzzy)
        times.append(time.perf_counter() - started)
        if got is None:
            continue
        done += 1
        if semantic(got) == want:
            exact += 1
        else:
            wrong += 1
            if len(misses) < 5:
                misses.append((text, row["target"], got))
    times.sort()

    def pct(p):
        return times[min(len(times) - 1, int(len(times) * p))] * 1000.0

    return {"n": len(rows), "exact": exact, "done": done, "wrong": wrong,
            "abstain": len(rows) - done, "p50_ms": pct(0.50),
            "p95_ms": pct(0.95), "misses": misses}


def report(name, m):
    print("%-16s n=%4d  exact %4d %5.1f%%  done %4d %5.1f%%  wrong %3d  "
          "abstain %3d  p50 %6.2f ms  p95 %6.2f ms"
          % (name, m["n"], m["exact"], 100.0 * m["exact"] / max(1, m["n"]),
             m["done"], 100.0 * m["done"] / max(1, m["n"]), m["wrong"],
             m["abstain"], m["p50_ms"], m["p95_ms"]))
    for text, target, got in m["misses"]:
        print("    no  %r -> %r (want %r)" % (text[:70], got, target[:70]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="/data/agent-work/tmp/codeintent_holdout/"
                                     "val_held.jsonl")
    ap.add_argument("--files", default="",
                    help="comma list of archive files (the repair vocabulary)")
    ap.add_argument("--repo", default="",
                    help="checkout whose file list is the vocabulary")
    ap.add_argument("--max-files", type=int, default=5000)
    ap.add_argument("--general", default="",
                    help="non-code JSONL rows; counts false code routes")
    ap.add_argument("--general-limit", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--perturb", type=int, default=0,
                    help="extra seeded messings applied to every row")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--min-exact", type=float, default=0.0,
                    help="exit 1 when grounded+vocab exact falls below this")
    a = ap.parse_args()

    files = [f for f in a.files.split(",") if f]
    if a.repo:
        files += repo_files(a.repo, a.max_files)
    vocab = cg.vocab_from_files(files) if files else None

    rows = load(a.rows, a.limit)
    print("rows=%d  vocab=%s  perturb=%d  seed=%d"
          % (len(rows), len(vocab) if vocab else "none", a.perturb, a.seed))
    results = {}
    for name, v, fuzzy in (("strict", None, False),
                          ("grounded", None, True),
                          ("grounded+vocab", vocab, True)):
        m = measure(rows, v, fuzzy, a.perturb, a.seed)
        results[name] = m
        report(name, m)

    if a.general:
        general = load(a.general, a.general_limit)
        for name, v, fuzzy in (("strict", None, False),
                              ("grounded", None, True),
                              ("grounded+vocab", vocab, True)):
            hits = [r for r in general if parse(r.get("text", ""), v, fuzzy)]
            print("general %-10s code-routed %d/%d"
                  % (name, len(hits), len(general)))
            for h in hits[:5]:
                print("    fp  %r" % h.get("text"))

    if a.min_exact and (results["grounded+vocab"]["exact"]
                        < a.min_exact * len(rows)):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
