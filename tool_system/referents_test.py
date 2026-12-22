"""Session-referent suite: 20 multi-turn follow-up cases.

Each case is a short conversation. Earlier turns leave referents behind
(a search, a file, a command's output, a pipeline answer), then a follow-up
must resolve against exactly those referents - or must refuse to guess and
offer a clarification instead. The table is explicit, bounded and journaled,
so the suite also pins persistence/reload, ordering, session isolation and
trace visibility.

Run: .venv/bin/python tool_system/referents_test.py
Exit 0 = all 20 cases hold.
"""
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Every case gets its own scratch journal: the suite must never write
# conversation referents into the checkout's .rebar directory.
SCRATCH = os.path.join(tempfile.gettempdir(), "rebar_suites", "referents_test")
shutil.rmtree(SCRATCH, ignore_errors=True)
os.makedirs(SCRATCH, exist_ok=True)
os.environ["REBAR_REFERENT_JOURNAL_DIR"] = os.path.join(SCRATCH, "journal")
os.environ.setdefault("REBAR_TOTEM", "0")

from core_py import referents  # noqa: E402

fails = 0
chk_n = 0


def chk(name, cond, detail=""):
    global fails, chk_n
    chk_n += 1
    print("%-4s %-58s %-4s %s" %
          ("S%d" % chk_n, name, "ok" if cond else "FAIL", detail))
    if not cond:
        fails += 1
    return bool(cond)


def table(session="s1", journal=None, ttl=8):
    return referents.SessionReferents(session, journal_path=journal,
                                      ttl_turns=ttl)


def search(t, n=3, host="example.com"):
    rows = [{"url": "https://%s/%d" % (host, i),
             "title": "Result %d" % i,
             "snippet": "snippet number %d about the subject" % i}
            for i in range(1, n + 1)]
    t.note_search(rows, query="subject")
    return rows


# -- the 20 cases ----------------------------------------------------------

def case_01_hash_index():
    t = table()
    search(t)
    r = t.resolve("summarize #2")
    return (r.text == "summarize https://example.com/2"
            and r.trace and r.trace[0]["status"] == "resolved"
            and r.trace[0]["provenance"] == "search_results[2].url",
            r.text)


def case_02_second_link():
    t = table()
    search(t)
    r = t.resolve("open the second link")
    return (r.text == "open https://example.com/2"
            and r.trace[0]["slot"] == "last_search_results[2]",
            r.text)


def case_03_fifth_result():
    t = table()
    search(t, 5)
    r = t.resolve("summarize #5")
    return (r.text == "summarize https://example.com/5"
            and len(t.snapshot()["last_search_results"]) == 5,
            r.text)


def case_04_out_of_range():
    t = table()
    search(t, 3)
    r = t.resolve("summarize #7")
    return (r.text == "summarize #7" and r.offer
            and "#1..#3" in r.offer
            and r.trace[-1]["status"] == "clarify",
            r.offer)


def case_05_no_search_yet():
    t = table()
    r = t.resolve("summarize #1")
    return (r.text == "summarize #1" and r.offer
            and "don't have search results" in r.offer,
            r.offer)


def case_06_expired():
    t = table(ttl=1)
    search(t)
    t.tick()
    t.tick()
    r = t.resolve("summarize #1")
    return (r.text == "summarize #1" and r.offer
            and "expired" in r.offer,
            r.offer)


def case_07_that_file():
    t = table()
    t.note_file("/repo/core_py/referents.py", line=12)
    r = t.resolve("explain that file")
    return (r.text == "explain /repo/core_py/referents.py"
            and r.trace[0]["provenance"] == "file.path",
            r.text)


def case_08_that_file_missing():
    t = table()
    r = t.resolve("explain that file")
    return (r.text == "explain that file" and r.offer
            and "don't have a file" in r.offer,
            r.offer)


def case_09_that_error():
    t = table()
    t.note_bash("running tests\nTraceback (most recent call last):\n"
                "ValueError: bad input\n", command="pytest")
    r = t.resolve("explain that error")
    return (r.text.startswith("explain ValueError: bad input")
            and r.trace[0]["provenance"] == "bash.stdout.error",
            r.text)


def case_10_last_output():
    t = table()
    t.note_bash("line one\nline two\n", command="ls")
    r = t.resolve("summarize the last output")
    return (r.text == "summarize line one"
            and r.payload.get("bash_stdout") == "line one\nline two",
            r.text)


def case_11_that_url():
    t = table()
    t.note_url("https://docs.example.org/page")
    r = t.resolve("fetch that url")
    return (r.text == "fetch https://docs.example.org/page"
            and r.trace[0]["slot"] == "last_url",
            r.text)


def case_12_that_symbol():
    t = table()
    t.note_symbol("NonGenerativePipeline", path="organ/non_generative_pipeline.py")
    r = t.resolve("show that symbol")
    return (r.text == "show NonGenerativePipeline"
            and r.trace[0]["provenance"] == "symbol.name",
            r.text)


def case_13_that_answer():
    t = table()
    span = SimpleNamespace(span_id="ev1", source="https://example.com/doc",
                           text="The answer is forty two.", line_start=3,
                           line_end=3)
    result = SimpleNamespace(answer="forty two", citations=(span,))
    t.observe(result)
    r = t.resolve("quote that answer")
    return (r.text == "quote The answer is forty two."
            and t.snapshot()["last_answer_spans"][0]["source"]
            == "https://example.com/doc",
            r.text)


def case_14_session_isolation():
    a, b = table("a"), table("b")
    search(a, 2, host="a.example")
    search(b, 2, host="b.example")
    ra, rb = a.resolve("#2"), b.resolve("#2")
    return (ra.text == "https://a.example/2" and rb.text == "https://b.example/2",
            "%s | %s" % (ra.text, rb.text))


def case_15_journal_reload():
    path = os.path.join(SCRATCH, "reload.jsonl")
    t = table("reload", journal=path)
    search(t)
    t.note_file("/tmp/x.py")
    t.note_bash("boom\n", command="false", exit_code=1)
    t.tick()
    again = table("reload", journal=path)
    want = t.snapshot(trace=0)
    got = again.snapshot(trace=0)
    return (want == got and again.turn == 1
            and again.last_file == "/tmp/x.py",
            "rev=%d rows=%d" % (again.revision, len(again.journal_rows())))


def case_16_journal_ordering():
    path = os.path.join(SCRATCH, "order.jsonl")
    t = table("order", journal=path)
    search(t, 5)
    reloaded = table("order", journal=path)
    fifth = reloaded.resolve("#5").text
    search(reloaded, 2, host="new.example")
    first = reloaded.resolve("#1").text
    return (fifth == "https://example.com/5"
            and first == "https://new.example/1"
            and len(reloaded.snapshot()["last_search_results"]) == 2,
            "%s then %s" % (fifth, first))


def case_17_trace_visible():
    t = table()
    search(t)
    r = t.resolve("#2")
    entry = r.trace[0]
    snap = t.snapshot()["trace"]
    return (all(k in entry for k in ("phrase", "status", "slot", "value",
                                    "provenance"))
            and snap and snap[-1]["phrase"] == "#2",
            str(entry))


def case_18_multiple_refs_in_order():
    t = table()
    search(t)
    r = t.resolve("#1 then #2")
    return (r.text == "https://example.com/1 then https://example.com/2"
            and [e["slot"] for e in r.trace]
            == ["last_search_results[1]", "last_search_results[2]"],
            r.text)


def case_19_bare_anaphor():
    one = table()
    one.note_file("/tmp/only.py")
    resolved = one.resolve("summarize that")
    two = table()
    two.note_file("/tmp/a.py")
    two.note_bash("output\n")
    ambiguous = two.resolve("summarize that")
    return (resolved.text == "summarize /tmp/only.py"
            and ambiguous.text == "summarize that" and ambiguous.offer,
            "%s | %s" % (resolved.text, ambiguous.offer))


def case_20_expand_entry_point():
    ctl = SimpleNamespace(
        _last_referent={"tool": "meetings", "id": "m1", "label": "standup",
                        "fields": {"time": "15:00", "date": "2026-12-18"}})
    t = referents.session_table(ctl)
    search(t)
    text, steps = referents.expand(
        ctl, "schedule another one at the same time about #2")
    offer_before = referents.take_offer(ctl)
    referents.expand(ctl, "summarize #9")
    offer_after = referents.take_offer(ctl)
    return (text == ("schedule another one on 2026-12-18 at 3pm about "
                     "https://example.com/2")
            and len(steps) == 2 and offer_before is None
            and offer_after and "#9" in offer_after,
            "%s | %s" % (text, steps))


CASES = [
    ("hash index #2", case_01_hash_index),
    ("the second link", case_02_second_link),
    ("fifth result #5", case_03_fifth_result),
    ("out-of-range index offers", case_04_out_of_range),
    ("missing search offers", case_05_no_search_yet),
    ("expired search offers", case_06_expired),
    ("that file resolves", case_07_that_file),
    ("missing file offers", case_08_that_file_missing),
    ("that error from output", case_09_that_error),
    ("last output keeps payload", case_10_last_output),
    ("that url resolves", case_11_that_url),
    ("that symbol resolves", case_12_that_symbol),
    ("that answer from pipeline span", case_13_that_answer),
    ("sessions stay isolated", case_14_session_isolation),
    ("journal reload restores table", case_15_journal_reload),
    ("journal keeps result order", case_16_journal_ordering),
    ("trace carries provenance", case_17_trace_visible),
    ("several refs resolve left to right", case_18_multiple_refs_in_order),
    ("bare anaphor resolves or asks", case_19_bare_anaphor),
    ("expand entry point integrates", case_20_expand_entry_point),
]


def main():
    passed = 0
    for index, (name, case) in enumerate(CASES, 1):
        try:
            ok, detail = case()
        except Exception as exc:  # a crashing case is a failing case
            ok, detail = False, "%s: %s" % (type(exc).__name__, exc)
        if chk("case %02d %s" % (index, name), ok, detail):
            passed += 1
    print("\n%d/20 cases passed" % passed)
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
