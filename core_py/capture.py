"""The songe loop's recording half - what the model failed to understand.

Every doorman abstain that reaches the intent decoder is one data point:
the words the user actually typed, the reason the doorman refused, what
the decoder proposed, and whether the gates accepted the repair. Those are
the examples the synthetic battery cannot invent, because they are the
phrasings real people reach for.

JSONL, append-only, one event per line. Off unless REBAR_CAPTURE names a
file: a capture file is training data about the user, so recording is
opt-in per deployment and never a side effect of answering a question.

    REBAR_CAPTURE=~/.rebar/capture.jsonl
    python tool_system/capture.py report          # what was captured
    python tool_system/capture.py export out.jsonl  # accepted repairs ->

The export rows are the shape intent_data.py emits ({"text","target"}), so
a cycle trains on them with no glue code.
"""

import json
import os
import sys
import time

try:
    from core_py import jsonl
except ImportError:                   # run as a script, not as a package
    import jsonl

ACCEPTED = "accepted"
# Every verdict the engine emits. A verdict missing here raised inside record()
# and took a live turn down, so the engine's literals are checked against this
# tuple by a test instead of being trusted to stay in step by hand.
VERDICTS = (ACCEPTED, "rejected", "copy_rejected", "no_proposal",
            "contract_rejected", "name_disagreement", "cross_tool")


def path():
    return (os.environ.get("REBAR_CAPTURE") or "").strip()


def record(text, reason, verdict, proposal=None, replay=None, user=None):
    """Append one decoder encounter. Returns the row, or None if disabled."""
    p = path()
    if not p or not text:
        return None
    if verdict not in VERDICTS:
        raise ValueError("unknown capture verdict: %r" % (verdict,))
    row = {"ts": round(time.time(), 3), "text": text, "reason": reason,
           "verdict": verdict}
    if user:
        # who, never what: consolidation counts distinct people, and a row
        # without this key contributes uses only, never a person
        row["user"] = user
    if proposal is not None:
        row["proposal"] = proposal
    if replay:
        row["replay"] = replay
    try:
        d = os.path.dirname(os.path.abspath(p))
        if d and not os.path.isdir(d):
            os.makedirs(d)
        jsonl.append(p, row)
    except Exception as e:  # never break a turn over a journal write
        sys.stderr.write("rebar capture failed: %s\n" % e)
        return None
    return row


def read(p=None, user=None):
    """Captured rows, optionally only one workspace's.

    The file is shared by every workspace that points REBAR_CAPTURE at it,
    and a row names the user it belongs to. A caller that reads for one user
    gets that user's rows; a row written before rows carried a user is
    treated as the default workspace's, because handing it to a named user
    would attribute someone else's words to them.
    """
    p = p or path()
    if not p or not os.path.exists(p):
        return []
    out = []
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a torn last line is not a reason to lose the rest
            if user is not None and isinstance(row, dict):
                owner = str(row.get("user") or "")
                if owner != str(user) and not (
                        owner == "" and str(user) == "default"):
                    continue
            out.append(row)
    return out


def export(out_path, p=None, accepted_only=True, user=None):
    """Turn captures into intent training rows, deduped on (text, target).

    ``user`` narrows the export to one workspace's rows, the same rule
    :func:`read` applies. A caller that trains must pass it (or prove the
    journal holds one owner): rows from two people are two training sets,
    and pooling them teaches one person's phrasing to the other's model.
    """
    rows, seen = [], set()
    for e in read(p, user=user):
        if accepted_only and e.get("verdict") != ACCEPTED:
            continue
        text = (e.get("text") or "").strip()
        tgt = (e.get("proposal") or "").strip()
        if not text or not tgt:
            continue
        k = (text.lower(), tgt.lower())
        if k in seen:
            continue
        seen.add(k)
        rows.append({"text": text, "target": tgt})
    with open(out_path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def report(p=None):
    events = read(p)
    by = {}
    for e in events:
        by[e.get("verdict")] = by.get(e.get("verdict"), 0) + 1
    return {"total": len(events), "by_verdict": by,
            "missing": [e.get("text") for e in events
                        if e.get("verdict") == "no_proposal"][-10:]}


def main(argv):
    if len(argv) < 2 or argv[1] not in ("report", "export"):
        print(__doc__)
        return 2
    if argv[1] == "report":
        print(json.dumps(report(), indent=2, ensure_ascii=False))
        return 0
    if len(argv) < 3:
        print("usage: capture.py export OUT.jsonl")
        return 2
    n = export(argv[2])
    print("exported %d accepted repairs -> %s" % (n, argv[2]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
