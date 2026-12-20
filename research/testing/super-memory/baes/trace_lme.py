#!/usr/bin/env python3
"""Extract a per-case memory trace from the LongMemEval oracle split.

Rebar is a byte-level decoder, so one token is one byte of UTF-8 text: session
sizes below are bytes, not whitespace words.  Each case is one request; the
sessions in its haystack are the sequences that can be resident together, and
the gold answer sessions are the evidence that has to be admitted for the
answer to be reachable.

Output (lme-trace.json): a list of cases
  {id, type, question_bytes, answer_bytes,
   sessions: [{id, bytes, gold}], gold_bytes, total_bytes}

Usage:
  python3 trace_lme.py [--data /data/longmemeval/data/longmemeval_oracle.json]
                       [--out lme-trace.json]
"""
import argparse
import json


def text_bytes(value):
    if value is None:
        return 0
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    return len(value.encode("utf-8"))


def session_bytes(session):
    return sum(text_bytes(turn.get("content")) for turn in session or [])


def case_trace(q):
    ids = q.get("haystack_session_ids") or []
    sessions = q.get("haystack_sessions") or []
    gold = set(q.get("answer_session_ids") or [])
    rows = []
    for i, session in enumerate(sessions):
        sid = ids[i] if i < len(ids) else "session-%d" % i
        rows.append({"id": sid, "bytes": session_bytes(session), "gold": sid in gold})
    return {
        "id": q.get("question_id"),
        "type": q.get("question_type"),
        "question_bytes": text_bytes(q.get("question")),
        "answer_bytes": text_bytes(q.get("answer")),
        "sessions": rows,
        "gold_bytes": sum(r["bytes"] for r in rows if r["gold"]),
        "total_bytes": sum(r["bytes"] for r in rows),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/longmemeval/data/longmemeval_oracle.json")
    ap.add_argument("--out", default="lme-trace.json")
    args = ap.parse_args()
    with open(args.data, encoding="utf-8") as fh:
        cases = json.load(fh)
    traces = [case_trace(q) for q in cases]
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(traces, fh, indent=1)
        fh.write("\n")

    def med(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else 0

    types = sorted({t["type"] for t in traces})
    print("cases %d -> %s" % (len(traces), args.out))
    for t in types:
        sub = [x for x in traces if x["type"] == t]
        print("%-24s n=%3d sessions med=%d max=%d  case bytes med=%d  gold bytes med=%d"
              % (t, len(sub), med([len(x["sessions"]) for x in sub]),
                 max(len(x["sessions"]) for x in sub),
                 med([x["total_bytes"] for x in sub]),
                 med([x["gold_bytes"] for x in sub])))


if __name__ == "__main__":
    main()
