#!/usr/bin/env python3
"""In-process cProfile of one LME case through the real engine.

The shipped path is MCP, but the engine code is the same object; running it
in-process lets cProfile see the consumer/retrieval frames that the parent's
wall clock hides.  Stage marks are emitted as synthetic events between
profile sections so the per-stage split stays readable.

Usage: python3 profile_inproc.py [case index]
"""
import cProfile
import io
import json
import os
import pstats
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool_system"))
sys.path.insert(0, REPO)
if os.environ.get("REBAR_MCP_HOME"):
    sys.path.insert(0, os.environ["REBAR_MCP_HOME"])
os.environ["REBAR_TOTEM"] = "0"

import longmemeval_run as L  # noqa: E402
from rebar_mcp_server import testing  # noqa: E402

MARKS = []


def main(argv):
    index = int(argv[0]) if argv else 0
    cases = L.load_cases()
    q = cases[index]
    work = "/data/agent-work/tmp/mv-inproc"
    shutil.rmtree(work, ignore_errors=True)
    folder = os.path.join(work, "qa_%04d" % index)
    data_dir = os.path.join(folder, "data")
    docs_dir = os.path.join(folder, "docs")
    archive = os.path.join(folder, "organ")
    os.makedirs(docs_dir, exist_ok=True)
    os.environ["REBAR_ORGAN_RS_ARCHIVE"] = archive
    os.environ["REBAR_DATA_ROOT"] = data_dir
    os.environ["REBAR_BASE_DATE"] = L.session_date(q, 0) or L.question_date(q)
    docs = L.session_docs(q)
    for si, text in enumerate(docs):
        with open(os.path.join(docs_dir, "s%03d.md" % si), "w",
                  encoding="utf-8") as fh:
            fh.write(text)
    ctl = testing.engine_ctl(user="default", data=data_dir)

    marks = []

    def stage(name, fn, *a, **kw):
        if os.environ.get("NO_STAGE_PROF"):
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                marks.append((name, time.perf_counter() - t0))
        prof = cProfile.Profile()
        t0 = time.perf_counter()
        prof.enable()
        try:
            return fn(*a, **kw)
        finally:
            prof.disable()
            sec = time.perf_counter() - t0
            marks.append((name, sec))
            if sec >= 0.05:
                stream = io.StringIO()
                st = pstats.Stats(prof, stream=stream)
                st.sort_stats("cumulative").print_stats(12)
                if os.environ.get("PSTATS_CALLERS"):
                    for fn in ("_compile", "re.compile", "search", "finditer", "sub"):
                        st.print_callers(fn)
                print("=== %s %.3fs ===" % (name, sec))
                print(stream.getvalue())

    stage("ingest", ctl._docs_ingest, docs_dir)
    taught = set()
    for si, sess in enumerate(q["haystack_sessions"]):
        os.environ["REBAR_BASE_DATE"] = (L.session_date(q, si)
                                         or L.question_date(q))
        for turn in sess:
            stage("teach", L.teach_from_text, ctl,
                  turn.get("content", ""), taught, turn.get("role", "user"))
    os.environ["REBAR_BASE_DATE"] = L.question_date(q)
    result = stage("question", ctl.handle, q["question"])

    print("STAGE MARKS")
    agg = {}
    for name, sec in marks:
        agg.setdefault(name, [0, 0.0])
        agg[name][0] += 1
        agg[name][1] += sec
    for name, (n, sec) in agg.items():
        print("  %-10s n=%-3d %.3fs" % (name, n, sec))
    print(json.dumps({"pred": L.extract_pred(result),
                      "em": L.em_f1(L.extract_pred(result), [q["answer"]])[0]}))


if __name__ == "__main__":
    main(sys.argv[1:])
