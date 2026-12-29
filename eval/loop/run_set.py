"""Run one split (dev or test) through the docs path and grade every reply against code-computed gold.

Usage: run_set.py SET_DIR SPLIT OUT_JSON
Environment: the same as the recall harness (REBAR_DATA_ROOT, REBAR_ORGAN_RS_BIN, PYTHONPATH...)
plus REBAR_LOOP=0|1 to choose the answer path, and REBAR_OBSERVE=info,docs=trace with REBAR_OBSERVE_DIR for the step journal (loop-steps.jsonl).

Grades: right = every gold value is quoted and no must-not value appears; wrong = an answer that is
not right; declined = abstain. Items with no gold (ambiguous, unanswerable) are right when declined.
"""
import json
import os
import sys
import time
import collections


def grade(item, reply, status):
    gold, bad = item["gold"], item["must_not"]
    if gold is None:
        return "declined" if status != "done" else "wrong"
    if status != "done":
        return "declined"
    if reply.startswith("Answer: "):
        # a compared or computed answer is stated first; its quotes may name the other side
        reply = reply.split(" From ", 1)[0]
    if any(b in reply for b in bad):
        return "wrong"
    return "right" if all(g in reply for g in gold) else "wrong"


def main():
    set_dir, split, out = sys.argv[1], sys.argv[2], sys.argv[3]
    from rebar_mcp_server.engine_tool_ctl import ToolCtl
    data = os.environ["REBAR_DATA_ROOT"]
    items = json.load(open(os.path.join(set_dir, f"{split}.json")))
    corpus = os.path.join(set_dir, "corpus")
    c = ToolCtl(user="default", data=data)
    t = time.time()
    c.handle(f"ingest {corpus}")
    c.close()
    print("INGEST", round(time.time() - t), "s", flush=True)
    rows = []
    for it in items:
        c = ToolCtl(user="default", data=data)
        t = time.time()
        r = c.handle(it["q"])
        c.close()
        reply = str(r.get("value") or r.get("say") or r.get("detail") or "")
        status = r.get("status")
        rows.append(it | {"reply": reply, "status": status, "s": round(time.time() - t, 2),
                          "grade": grade(it, reply, status)})
        json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1)
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        by[r["cat"]][r["grade"]] += 1
    tot = collections.Counter(r["grade"] for r in rows)
    for cat, n in sorted(by.items()):
        print(f"{cat:14s} {dict(n)}")
    secs = sorted(r["s"] for r in rows)
    print("TOTAL", dict(tot), "median s", secs[len(secs) // 2], "p90", secs[int(len(secs) * 0.9)], flush=True)


if __name__ == "__main__":
    main()
