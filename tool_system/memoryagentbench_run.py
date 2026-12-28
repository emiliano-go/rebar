#!/usr/bin/env python3
"""MemoryAgentBench (accurate retrieval) over Rebar's document archive.

Dataset: ``ai-hyz/MemoryAgentBench`` parquet splits - context, questions,
answers, metadata.  The Accurate_Retrieval split is RULER-style: one long
haystack context per row (hundreds of thousands of characters) and many
questions whose gold answers come as several accepted variants.

Protocol, adapted and said so:
* each row's context is written as one document and ingested into a fresh
  data root and organ archive (the memory is the haystack);
* every question is asked through the user-facing turn surface
  (``ToolCtl.handle``), deterministic rules track;
* a prediction is scored EM/F1 against the best of the released answer
  variants with the same SQuAD-style normalisation qa_bench uses.  The
  benchmark's own harness judges some splits with an LLM; this run reports
  EM/F1 only and never calls one.

Run:
  python3 tool_system/memoryagentbench_run.py --split Accurate_Retrieval \\
      --limit 2 --max-questions 15 --out mab.json
"""
import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("REBAR_DECODER", "0")

import longmemeval_run as L  # noqa: E402

DATA = os.environ.get("REBAR_MAB_DATA", "")
SPLITS = ("Accurate_Retrieval", "Conflict_Resolution", "Long_Range_Understanding",
          "Test_Time_Learning")
# One haystack row is a single string of hundreds of thousands of characters.
# Written as one document it is one archive SECTION, so retrieval can only
# rank the whole haystack and hand the reader a giant window: the sentence
# that answers is a needle inside it. Splitting on line boundaries keeps the
# same bytes in the archive while giving the section index real granularity.
CONTEXT_CHUNK = int(os.environ.get("REBAR_MAB_CHUNK") or 12000)


def write_context(docs_dir, context):
    """Write one haystack as line-aligned documents of CONTEXT_CHUNK chars."""
    if CONTEXT_CHUNK <= 0 or len(context) <= CONTEXT_CHUNK:
        with open(os.path.join(docs_dir, "context.md"), "w",
                  encoding="utf-8") as fh:
            fh.write(context)
        return 1
    parts, cur = [], []
    size = 0
    for line in context.splitlines(True):
        if cur and size + len(line) > CONTEXT_CHUNK:
            parts.append("".join(cur))
            cur, size = [], 0
        cur.append(line)
        size += len(line)
    if cur:
        parts.append("".join(cur))
    for i, part in enumerate(parts):
        with open(os.path.join(docs_dir, "context_%03d.md" % i), "w",
                  encoding="utf-8") as fh:
            fh.write(part)
    return len(parts)


def load_rows(split, limit):
    import pyarrow.parquet as pq
    path = os.path.join(DATA, split + ".parquet")
    table = pq.read_table(path)
    rows = table.to_pylist()
    return rows[:limit] if limit else rows


def variants(ans):
    """Released gold variants for one question, as a flat list of strings."""
    out = []
    if isinstance(ans, (list, tuple)):
        for a in ans:
            if isinstance(a, (list, tuple)):
                out.extend(str(x) for x in a if str(x).strip())
            elif str(a).strip():
                out.append(str(a))
    elif str(ans).strip():
        out.append(str(ans))
    seen, uniq = set(), []
    for a in out:  # the released variants repeat the same gold several times
        if a not in seen:
            seen.add(a)
            uniq.append(a)
    return uniq or [""]


def run_row(index, row, work, max_questions=0, timeout=900):
    folder = os.path.join(work, "row_%03d" % index)
    import shutil
    shutil.rmtree(folder, ignore_errors=True)
    data_dir = os.path.join(folder, "data")
    docs_dir = os.path.join(folder, "docs")
    archive = os.path.join(folder, "organ")
    os.makedirs(docs_dir, exist_ok=True)
    n_docs = write_context(docs_dir, row["context"])
    saved = {k: os.environ.get(k) for k in
             ("REBAR_ORGAN_RS_ARCHIVE", "REBAR_DATA_ROOT", "REBAR_BASE_DATE")}
    os.environ["REBAR_ORGAN_RS_ARCHIVE"] = archive
    os.environ["REBAR_DATA_ROOT"] = data_dir
    out = []
    started = time.time()
    try:
        ctl = L._ctl_for(None, data_dir)
        ing = ctl._docs_ingest(docs_dir)
        ingest = ing if isinstance(ing, dict) else {"status": str(ing)}
        qs = row.get("questions") or []
        ans = row.get("answers") or []
        if max_questions:
            qs, ans = qs[:max_questions], ans[:max_questions]
        for qi, (q, a) in enumerate(zip(qs, ans)):
            t0 = time.time()
            rec = {"row": index, "qi": qi, "question": q, "gold": variants(a),
                   "status": None, "reason": None, "tool": None, "pred": "",
                   "em": 0, "f1": 0.0, "latency_s": 0.0, "error": None}
            try:
                r = ctl.handle(str(q))
                rec["status"] = r.get("status") if isinstance(r, dict) else None
                rec["reason"] = r.get("reason") if isinstance(r, dict) else None
                rec["tool"] = r.get("tool") if isinstance(r, dict) else None
                rec["pred"] = L.extract_pred(r)
                if rec["pred"]:
                    rec["em"], rec["f1"] = L.em_f1(rec["pred"], rec["gold"])
            except Exception as exc:
                rec["status"] = "error"
                rec["error"] = "%s: %s" % (type(exc).__name__, exc)
            rec["latency_s"] = round(time.time() - t0, 3)
            out.append(rec)
    finally:
        L._close_client()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return {"row": index, "ingest": ingest, "context_chars": len(row["context"]),
            "context_docs": n_docs,
            "n_questions": len(out), "elapsed_s": round(time.time() - started, 1),
            "rows": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="Accurate_Retrieval", choices=SPLITS)
    ap.add_argument("--limit", type=int, default=2, help="rows (haystacks)")
    ap.add_argument("--max-questions", type=int, default=15)
    ap.add_argument("--work", default=os.environ.get("REBAR_MAB_WORK")
                    or os.path.join(tempfile.gettempdir(), "mab_work"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rows = load_rows(args.split, args.limit)
    os.makedirs(args.work, exist_ok=True)
    reports = [run_row(i, r, args.work, args.max_questions) for i, r in enumerate(rows)]
    qa = [x for rep in reports for x in rep["rows"]]
    n = len(qa) or 1
    summary = {
        "split": args.split, "haystacks": len(reports), "questions": len(qa),
        "context_chars": sum(r["context_chars"] for r in reports),
        "ingest_ok": sum(1 for r in reports if r["ingest"].get("status") == "done"),
        "em": sum(x["em"] for x in qa) / n,
        "f1": sum(x["f1"] for x in qa) / n,
        "answered": sum(1 for x in qa if x["pred"]),
        "abstain": sum(1 for x in qa if x["status"] == "abstain"),
        "errors": sum(1 for x in qa if x["status"] == "error"),
        "latency_median_s": sorted(x["latency_s"] for x in qa)[len(qa) // 2] if qa else 0,
    }
    print("MAB %s haystacks=%d questions=%d ingest_ok=%d"
          % (args.split, summary["haystacks"], summary["questions"],
             summary["ingest_ok"]))
    print("  EM %.4f F1 %.4f  answered %d  abstain %d  errors %d  median %.2fs"
          % (summary["em"], summary["f1"], summary["answered"],
             summary["abstain"], summary["errors"], summary["latency_median_s"]))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"summary": summary, "reports": reports}, fh, indent=1)
        print("wrote", args.out)
    print("MAB-RUN-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
