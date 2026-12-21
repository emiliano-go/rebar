#!/usr/bin/env python3
"""cProfile of ONE warm teach call, filtered to project frames.

Cold-start noise (lazy imports, first regex compile) is paid once per process
before the profiled call, so the report is the steady-state write cost.
"""
import cProfile
import io
import os
import pstats
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool_system"))
sys.path.insert(0, REPO)
if os.environ.get("REBAR_MCP_HOME"):
    sys.path.insert(0, os.environ["REBAR_MCP_HOME"])
os.environ["REBAR_TOTEM"] = "0"

import longmemeval_run as L  # noqa: E402
from rebar_mcp_server import testing  # noqa: E402


def main(argv):
    index = int(argv[0]) if argv else 0
    q = L.load_cases()[index]
    work = "/data/agent-work/tmp/mv-oneteach"
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    folder = os.path.join(work, "qa")
    data_dir = os.path.join(folder, "data")
    docs_dir = os.path.join(folder, "docs")
    archive = os.path.join(folder, "organ")
    os.makedirs(docs_dir, exist_ok=True)
    os.environ["REBAR_ORGAN_RS_ARCHIVE"] = archive
    os.environ["REBAR_DATA_ROOT"] = data_dir
    os.environ["REBAR_BASE_DATE"] = L.session_date(q, 0) or L.question_date(q)
    for si, text in enumerate(L.session_docs(q)):
        open(os.path.join(docs_dir, "s%03d.md" % si), "w").write(text)
    ctl = testing.engine_ctl(user="default", data=data_dir)
    ctl._docs_ingest(docs_dir)

    # Collect the teach statements the harness would send, then profile one
    # warm (not first) call with a real write.
    taught = set()
    calls = []

    class Spy:
        def __init__(self, inner):
            self.inner = inner

        def handle(self, text, **kw):
            calls.append(text)
            return self.inner.handle(text, **kw)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    spy = Spy(ctl)
    for sess in q["haystack_sessions"]:
        for turn in sess:
            L.teach_from_text(spy, turn.get("content", ""), taught,
                              turn.get("role", "user"))
    print("teach calls: %d" % len(calls))
    target = calls[len(calls) // 2] if len(calls) > 1 else (
        calls[0] if calls else "remember that my favorite color is blue")
    ctl.handle(target)  # warm
    prof = cProfile.Profile()
    prof.enable()
    res = ctl.handle(target)
    prof.disable()
    print("profiled: %r -> %s" % (target, {k: res.get(k) for k in
                                          ("status", "action", "tool",
                                           "reason")}))
    stream = io.StringIO()
    st = pstats.Stats(prof, stream=stream)
    st.sort_stats("cumulative")
    rows = []
    for func, (cc, nc, tt, ct, callers) in st.stats.items():
        fname = func[0]
        if fname.startswith(REPO) or fname.startswith(
                os.environ.get("REBAR_MCP_HOME", "///")):
            rows.append((ct, nc, func[2], fname.replace(REPO + "/", "")
                         .replace(os.environ.get("REBAR_MCP_HOME", "") + "/",
                                  "mcp:")))
    rows.sort(reverse=True)
    for ct, nc, name, where in rows[:30]:
        print("%7.3fs %6d  %-32s %s" % (ct, nc, name, where))


if __name__ == "__main__":
    main(sys.argv[1:])
