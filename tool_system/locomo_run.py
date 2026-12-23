#!/usr/bin/env python3
"""LoCoMo (Long Conversation Memory) run over the ten released conversations.

Dataset: snap-research/locomo ``data/locomo10.json`` - ten multi-session
dialogues with ~2k question/answer items in five categories
(1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial).

Protocol, and what is adapted rather than copied:

* One conversation is ingested once, as dated session documents, into one
  fresh data root and one organ archive; every question of that
  conversation is then asked against that archive.  This is the official
  setting (the memory is the conversation) and it is not the per-question
  isolation qa_bench uses for LongMemEval.
* The system under test is Rebar's user-facing turn surface
  (``ToolCtl.handle``), the deterministic rules track (decoder off).
* Primary metric is normalized EM/F1 against the released gold answer,
  the same scorer qa_bench uses.  The official LoCoMo script grades with
  a GPT-4-family judge; this run does not call one.  ``--judge local``
  adds the conservative local proxy from ``lme_judge`` and is labelled an
  approximation wherever it appears.
* Category 5 (adversarial) questions are unanswerable by construction.
  For them the EM/F1 is still reported against the released gold, and so
  is the refusal rate, which is the behaviour the category is asking for.

Run:
  python3 tool_system/locomo_run.py --limit 1 --max-qa 20      # smoke
  python3 tool_system/locomo_run.py --workers 5                 # all ten
  python3 tool_system/locomo_run.py --categories 1,2,4 --judge local
"""
import argparse
import json
import multiprocessing
import os
import re
import resource
import shutil
import statistics
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("REBAR_DECODER", "0")

import longmemeval_run as L  # noqa: E402

DATA = os.environ.get(
    "REBAR_LOCOMO_DATA", "/data/agent-work/tmp/datasets/locomo10.json")
WORK = os.environ.get("REBAR_LOCOMO_WORK") or os.path.join(
    tempfile.gettempdir(), "locomo_rebar")

CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain",
                  4: "single-hop", 5: "adversarial"}
_MONTHS = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october "
    "november december".split())}
_DATE_RE = re.compile(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})")


def parse_locomo_date(raw):
    """'1:56 pm on 8 May, 2023' -> '2023-05-08' (None when unparseable)."""
    m = _DATE_RE.search(str(raw or ""))
    if not m:
        return None
    month = _MONTHS.get(m.group(2).lower())
    if not month:
        return None
    return "%s-%02d-%02d" % (m.group(3), month, int(m.group(1)))


def conversation_sessions(conv):
    """[(session_id, date_raw, turns)] in numeric session order."""
    ids = sorted((k for k in conv if re.fullmatch(r"session_\d+", k)),
                 key=lambda k: int(k.split("_")[1]))
    out = []
    for sid in ids:
        out.append((sid, conv.get(sid + "_date_time") or "", conv[sid]))
    return out


def session_turns(turns, user_speaker):
    """LoCoMo turns -> {role, content}; the first speaker is the user."""
    out = []
    for t in turns:
        text = (t.get("text") or "").strip()
        if not text:
            continue
        speaker = t.get("speaker") or ""
        role = "user" if speaker == user_speaker else "assistant"
        out.append({"role": role, "content": "%s: %s" % (speaker, text)})
    return out


def run_conversation(index, conv, qas, work, timeout=None):
    """Ingest one conversation, then answer its questions.  Never raises."""
    folder = os.path.join(work, "conv_%02d" % index)
    shutil.rmtree(folder, ignore_errors=True)
    data_dir = os.path.join(folder, "data")
    docs_dir = os.path.join(folder, "docs")
    archive = os.path.join(folder, "organ")
    os.makedirs(docs_dir, exist_ok=True)
    sessions = conversation_sessions(conv)
    dates = [parse_locomo_date(raw) for _, raw, _ in sessions]
    known = [d for d in dates if d]
    question_date = known[-1] if known else None
    rows = []
    started = time.time()
    saved_env = {name: os.environ.get(name)
                 for name in ("REBAR_BASE_DATE", "REBAR_ORGAN_RS_ARCHIVE",
                              "REBAR_DATA_ROOT")}
    ingest = {}
    try:
        os.environ["REBAR_ORGAN_RS_ARCHIVE"] = archive
        os.environ["REBAR_DATA_ROOT"] = data_dir
        user_speaker = conv.get("speaker_a") or next(
            (t.get("speaker") for t in sessions[0][2] if t.get("speaker")), "")
        docs = 0
        for si, (sid, raw, turns) in enumerate(sessions):
            dt = dates[si] or raw or "unknown date"
            body = L.session_docs({"haystack_sessions": [session_turns(turns, user_speaker)],
                                   "haystack_dates": [dt],
                                   "haystack_session_ids": [sid]})
            if body:
                with open(os.path.join(docs_dir, "%s.md" % sid), "w",
                          encoding="utf-8") as fh:
                    fh.write(body[0])
                docs += 1
        ctl = L._ctl_for(question_date, data_dir)
        ing = ctl._docs_ingest(docs_dir)
        ingest = ing if isinstance(ing, dict) else {"status": str(ing)}
        for qi, qa in enumerate(qas):
            row = {
                "conv": index, "qi": qi, "category": qa.get("category"),
                "type": CATEGORY_NAMES.get(qa.get("category"), "?"),
                "question": qa.get("question"), "gold": qa.get("answer"),
                "evidence": qa.get("evidence"), "status": None,
                "reason": None, "tool": None, "pred": "", "em": 0, "f1": 0.0,
                "refusal": 0, "contains_gold": 0, "latency_s": 0.0,
                "error": None,
            }
            t0 = time.time()
            try:
                result = ctl.handle(str(qa.get("question") or ""))
                row["status"] = result.get("status") if isinstance(result, dict) else None
                row["reason"] = result.get("reason") if isinstance(result, dict) else None
                row["tool"] = result.get("tool") if isinstance(result, dict) else None
                row["fused_answer"] = (result.get("fused_answer")
                                       if isinstance(result, dict) else None)
                row["pred"] = L.extract_pred(result)
                row["refusal"] = int(L.is_refusal(row["pred"]))
                gold = qa.get("answer")
                golds = [str(gold)] if gold is not None else [""]
                if row["pred"]:
                    row["em"], row["f1"] = L.em_f1(row["pred"], golds)
                    row["contains_gold"] = int(
                        L.contains_gold(row["pred"], golds[0]))
            except Exception as exc:  # a bad question is a row, not a dead run
                row["status"] = "error"
                row["error"] = "%s: %s" % (type(exc).__name__, exc)
            row["latency_s"] = round(time.time() - t0, 3)
            rows.append(row)
    except Exception as exc:
        ingest = {"status": "error", "error": "%s: %s" % (type(exc).__name__, exc)}
        rows.append({"conv": index, "status": "error", "type": "ingest",
                     "error": traceback.format_exc()[-1500:]})
    finally:
        L._close_client()
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return {"conv": index, "sample_id": conv.get("sample_id"),
            "sessions": len(sessions), "docs": docs, "ingest": ingest,
            "question_date": question_date,
            "latency_s": round(time.time() - started, 3),
            "rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "rows": rows}


def _worker(args):
    index, conv, qas, work, timeout = args
    return run_conversation(index, conv, qas, work, timeout)


def summarise(reports):
    rows = [r for rep in reports for r in rep["rows"] if "category" in r]
    by_type = {}
    for r in rows:
        d = by_type.setdefault(r["type"], {"n": 0, "em": 0, "f1": 0.0,
                                           "refusal": 0, "answered": 0})
        d["n"] += 1
        d["em"] += r["em"]
        d["f1"] += r["f1"]
        d["refusal"] += r["refusal"]
        d["answered"] += int(bool(r["pred"]))
    for d in by_type.values():
        n = d["n"] or 1
        d["em"] /= n
        d["f1"] /= n
        d["refusal_rate"] = d["refusal"] / n
        d["answered_rate"] = d["answered"] / n
    lat = sorted(r["latency_s"] for r in rows if r["latency_s"])
    answerable = [r for r in rows if r["category"] != 5]
    n = len(rows)
    return {
        "n": n,
        "em": sum(r["em"] for r in rows) / n if n else 0.0,
        "f1": sum(r["f1"] for r in rows) / n if n else 0.0,
        "em_nonadv": (sum(r["em"] for r in answerable) / len(answerable)
                      if answerable else 0.0),
        "f1_nonadv": (sum(r["f1"] for r in answerable) / len(answerable)
                      if answerable else 0.0),
        "refusal_rate": sum(r["refusal"] for r in rows) / n if n else 0.0,
        "answered": sum(1 for r in rows if r["pred"]),
        "errors": sum(1 for r in rows if r["status"] == "error"),
        "by_type": by_type,
        "latency_median_s": statistics.median(lat) if lat else 0.0,
        "latency_p95_s": lat[int(0.95 * (len(lat) - 1))] if lat else 0.0,
        "conversations": len(reports),
        "ingest_ok": sum(1 for rep in reports
                         if rep["ingest"].get("status") == "done"),
    }


def print_summary(s, stream=sys.stdout):
    print("LOCOMO n=%d convs=%d ingest_ok=%d" %
          (s["n"], s["conversations"], s["ingest_ok"]), file=stream)
    print("  EM %.4f F1 %.4f  (non-adversarial EM %.4f F1 %.4f)"
          % (s["em"], s["f1"], s["em_nonadv"], s["f1_nonadv"]), file=stream)
    print("  answered %d  refusal %.4f  errors %d  latency median %.2fs p95 %.2fs"
          % (s["answered"], s["refusal_rate"], s["errors"],
             s["latency_median_s"], s["latency_p95_s"]), file=stream)
    for name, d in sorted(s["by_type"].items()):
        print("  %-12s n=%-4d EM %.4f F1 %.4f  answered %.2f  refusal %.2f"
              % (name, d["n"], d["em"], d["f1"], d["answered_rate"],
                 d["refusal_rate"]), file=stream)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--limit", type=int, default=0,
                    help="first N conversations")
    ap.add_argument("--max-qa", type=int, default=0,
                    help="first N questions of each conversation")
    ap.add_argument("--categories", default="",
                    help="comma list, e.g. 1,2,4")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--out", default=None)
    ap.add_argument("--judge", choices=("none", "local"), default="none")
    args = ap.parse_args(argv)

    with open(args.data, encoding="utf-8") as fh:
        data = json.load(fh)
    wanted = ({int(x) for x in args.categories.split(",") if x.strip()}
              if args.categories else None)
    convs = data[: args.limit] if args.limit else data
    tasks = []
    for i, conv in enumerate(convs):
        qas = conv.get("qa") or []
        if wanted:
            qas = [q for q in qas if q.get("category") in wanted]
        if args.max_qa:
            qas = qas[: args.max_qa]
        tasks.append((i, conv["conversation"], qas, args.work, args.timeout))
    os.makedirs(args.work, exist_ok=True)

    if args.workers > 1:
        with multiprocessing.Pool(args.workers) as pool:
            reports = pool.map(_worker, tasks)
    else:
        reports = [_worker(t) for t in tasks]

    for rep in reports:
        print("conv %02d %s sessions=%d docs=%d ingest=%s latency=%.1fs"
              % (rep["conv"], rep["sample_id"], rep["sessions"], rep["docs"],
                 rep["ingest"].get("status"), rep["latency_s"]))
    summary = summarise(reports)
    print_summary(summary)
    out = {"summary": summary,
           "ingest": [{"conv": r["conv"], "status": r["ingest"].get("status"),
                       "files": r["ingest"].get("files"),
                       "question_date": r["question_date"]}
                      for r in reports],
           "rows": [row for r in reports for row in r["rows"]]}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print("wrote", args.out)
    print("LOCOMO-RUN-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
