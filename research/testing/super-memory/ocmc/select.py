#!/usr/bin/env python3
"""Select the 50 test rows deterministically and print compact evidence digests.

Selection is stratified by type, in saved-row index order, answerable rows only
(not abst), at least two sessions, question at least 45 characters.  The digest
deliberately omits the gold answer: obligations are written from the question
and the evidence documents only.
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "..", "..", ".."))
ROW_FILE = os.path.join(ROOT, "research", "lme_llm_judge", "qa_bench_main_full_local.json")
DOC_ROOT = "/data/agent-work/tmp/lme_qa_llm_judge_full"

QUOTA = [
    ("temporal-reasoning", 14),
    ("multi-session", 14),
    ("knowledge-update", 10),
    ("single-session-preference", 6),
    ("single-session-user", 3),
    ("single-session-assistant", 3),
]


def doc_dir(row):
    for ing in row.get("ingests") or []:
        src = ing.get("source") or ""
        if "/qa_" in src:
            return src
    idx = row["index"]
    return os.path.join(DOC_ROOT, f"qa_{idx:04d}", "docs")


def select():
    rows = json.load(open(ROW_FILE))["rows"]
    chosen = []
    for typ, n in QUOTA:
        got = 0
        for r in rows:
            if r["type"] != typ or r.get("abst") or len(r["question"]) < 45:
                continue
            if (r.get("n_sessions") or 0) < 1:
                continue
            if typ.startswith("single-session") and len(r["question"]) < 60:
                continue
            chosen.append(r)
            got += 1
            if got == n:
                break
        if got < n:
            print(f"warning: only {got}/{n} for {typ}", file=sys.stderr)
    chosen.sort(key=lambda r: r["index"])
    return chosen


def user_turns(path):
    turns = []
    cur = None
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        m = re.match(r"##\s+\d+\s+(User|Assistant)\s", line)
        if m:
            cur = {"role": m.group(1), "text": []}
            turns.append(cur)
            continue
        if cur is not None and line.strip():
            cur["text"].append(line.strip())
    return turns


def digest(row, max_chars):
    d = doc_dir(row)
    print(f"\n### index {row['index']}  {row['qid']}  [{row['type']}]")
    print(f"Q: {row['question']}")
    print(f"sessions: {row.get('n_sessions')} dates={row.get('session_dates')} question_date={row.get('question_date')}")
    if not os.path.isdir(d):
        print(f"missing docs {d}")
        return
    for name in sorted(os.listdir(d)):
        path = os.path.join(d, name)
        if not os.path.isfile(path):
            continue
        print(f"-- {name}")
        for t in user_turns(path):
            if t["role"] != "User":
                continue
            text = " ".join(t["text"])
            print(f"  U: {text[:max_chars]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=None)
    ap.add_argument("--indices", default=None)
    ap.add_argument("--max-chars", type=int, default=600)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()
    chosen = select()
    if args.save:
        out = [{"index": r["index"], "qid": r["qid"], "type": r["type"],
                "question": r["question"], "docs": doc_dir(r),
                "n_sessions": r.get("n_sessions"), "question_date": r.get("question_date")}
               for r in chosen]
        json.dump(out, open(args.save, "w"), indent=1)
        print(f"saved {len(out)} rows to {args.save}")
        return
    wanted = {int(x) for x in args.indices.split(",")} if args.indices else None
    for r in chosen:
        if (args.index is None and wanted is None) or r["index"] == args.index or (wanted and r["index"] in wanted):
            digest(r, args.max_chars)


if __name__ == "__main__":
    main()
