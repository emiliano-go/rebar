"""Runs the web lanes over questions.jsonl, interleaved per question (live pages drift).

  run_lane.py OUT.jsonl [legacy,find] [limit]
legacy = organ.web_research.run_grounded_research (searx + page fetch + MMR findings)
find   = organ.web_research.run_find_research (organ.web_find passages + organ.grounded quotes)
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
from organ import web_research as wr  # noqa: E402


def run(system, q):
    user = "eval-" + system
    if system == "legacy":
        return wr.run_grounded_research(q, max_pages=3, timeout_s=6.0, user=user)
    return wr.run_find_research(q, user=user)


def main():
    out = sys.argv[1]
    systems = (sys.argv[2] if len(sys.argv) > 2 else "legacy,find").split(",")
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    qs = [json.loads(l) for l in open(os.path.join(HERE, "questions.jsonl"))]
    if limit:
        qs = qs[:limit]
    with open(out, "w") as fh:
        for r in qs:
            for system in systems:
                t0 = time.time()
                try:
                    res = run(system, r["q"])
                    err = None
                except Exception as exc:  # loud: recorded, the run continues
                    res, err = {"status": "error"}, "%s: %s" % (type(exc).__name__, exc)
                row = {"id": r["id"], "split": r["split"], "answerable": r["answerable"],
                       "system": system, "q": r["q"], "gold": r["gold"],
                       "status": res.get("status"), "reason": res.get("reason"),
                       "value": res.get("value", ""), "sources": res.get("sources", []),
                       "ms": round(1000 * (time.time() - t0)), "error": err}
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                fh.flush()
                print(r["id"], system, row["status"], row["ms"], err or "", flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
