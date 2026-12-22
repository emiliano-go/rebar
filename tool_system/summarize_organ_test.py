#!/usr/bin/env python3
"""Universal extractive summarizer suite.

Part A pins the organ itself: structure-aware chunking (headings, lists,
code fences, diff hunks), the four modes, verbatim provenance, 100%
sentence grounding, determinism, and the <50ms 1MB budget.

Part B pins the routing turn with a fake controller: a paste, a file, a URL,
a diff, the last bash output and the last-file referent each reach the
summarizer; an unknown path abstains with an offer instead of falling
through to an unrelated tool.

Run: .venv/bin/python tool_system/summarize_organ_test.py
Exit 0 = every gate holds.
"""
import json
import os
import re
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (ROOT, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

os.environ.setdefault("REBAR_TOTEM", "0")

from organ import summarize as S  # noqa: E402
from organ.consumer.ingest import read_file  # noqa: E402

FIX = os.path.join(ROOT, "bench", "fixtures", "daily100")
ok = 0
fail = 0


def gate(name, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print("ok   %s" % name)
    else:
        fail += 1
        print("FAIL %s  %s" % (name, str(detail)[:240]))


def fixture(rel):
    path = os.path.join(FIX, rel)
    blob, _kind = read_file(path)
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError:
        text = blob.decode("latin-1", "replace")
    return path, text


def source(rel):
    path, text = fixture(rel)
    return S.from_file(path, text, root=FIX)


# ---------------------------------------------------------------------------
# A. The organ
# ---------------------------------------------------------------------------

def test_chunking():
    text = ("# Title\n\nIntro one. Intro two.\n\n## Section A\n- item one\n"
            "- item two\n\n```py\nx = 1\n```\n")
    src = S.from_text(text)
    segs = S.segments(src)
    kinds = [s.kind for s in segs]
    gate("headings are their own segments", kinds.count("heading") == 2, kinds)
    gate("list items stay whole", kinds.count("list") == 2, kinds)
    gate("a code fence is one code segment", kinds.count("code") == 1, kinds)
    gate("prose splits into sentences", kinds.count("sentence") == 2, kinds)
    gate("a heading scopes the blocks under it",
         {s.section for s in segs if s.kind == "list"} == {"Section A"},
         [(s.kind, s.section) for s in segs])
    gate("every segment text is an exact slice",
         all(src.text[s.start:s.end] == s.text for s in segs))


def test_tldr():
    src = source("md/incident-postmortem.md")
    summ = S.summarize(src, mode="tldr", query="summarize this incident")
    gate("tldr selects one or two sentences", 1 <= len(summ.items) <= 2,
         len(summ.items))
    gate("tldr is 100% grounded", S.verify(summ)["rate"] == 1.0,
         S.verify(summ))
    gate("tldr cites the file with a line range",
         all(re.match(r".+\.md:L\d+(?:-L\d+)?$", i.provenance)
             for i in summ.items), [i.provenance for i in summ.items])
    gate("tldr does not repeat the same sentence",
         len({i.text for i in summ.items}) == len(summ.items))


def test_bullets():
    src = source("docs/architecture.md")
    summ = S.summarize(src, mode="bullets", query="summarize this file")
    gate("bullets returns four to seven lines", 4 <= len(summ.items) <= 7,
         len(summ.items))
    gate("bullets is 100% grounded", S.verify(summ)["rate"] == 1.0,
         S.verify(summ))
    sections = [i.section for i in summ.items if i.section]
    firsts = []
    for name in sections:
        if name not in firsts:
            firsts.append(name)
    gate("bullets are grouped by section (a section is not reopened)",
         sections == sorted(sections, key=firsts.index), sections)
    gate("bullets are not duplicates",
         len({i.text for i in summ.items}) == len(summ.items))


def test_key_facts():
    src = source("md/meeting-notes.md")
    summ = S.summarize(src, mode="key_facts", query="what are the action items?")
    body = "\n".join(i.text for i in summ.items)
    gate("key_facts finds the checkbox action items",
         body.count("[ ]") >= 3, body)
    gate("key_facts keeps a date", re.search(r"\d{4}-\d{2}-\d{2}", body),
         body)
    gate("key_facts cites every line", all(i.provenance for i in summ.items))
    gate("key_facts is grounded", S.verify(summ)["rate"] == 1.0)
    invoice = source("pdf/invoice.pdf")
    inv = S.summarize(invoice, mode="key_facts", query="what is the total?")
    inv_body = "\n".join(i.text for i in inv.items)
    gate("key_facts reads a PDF's numbers", "1234.50" in inv_body, inv_body)
    gate("key_facts keeps document ids", "INV-1001" in inv_body, inv_body)


def test_diff():
    src = S.from_diff(fixture("diff/feature.patch")[1],
                      path=os.path.join(FIX, "diff/feature.patch"), root=FIX)
    summ = S.summarize(src, mode="diff_summary")
    body = "\n".join(i.text for i in summ.items)
    gate("diff summary names the file", "ingest.py" in body, body)
    gate("diff summary names the added symbol", "load_many" in body, body)
    gate("diff summary quotes a changed line", "encoding" in body, body)
    gate("diff summary is grounded", S.verify(summ)["rate"] == 1.0,
         S.verify(summ))
    test_diff = ("diff --git a/tests/test_x.py b/tests/test_x.py\n"
                 "--- a/tests/test_x.py\n+++ b/tests/test_x.py\n"
                 "@@ -1,2 +1,3 @@\n def test_a():\n-    assert 1\n"
                 "+    assert 2\n+def test_b():\n+    assert 3\n")
    tsrc = S.from_diff(test_diff)
    tsum = S.summarize(tsrc, mode="diff_summary")
    tbody = "\n".join(i.text for i in tsum.items)
    gate("diff summary reports test impact", "test" in tbody.lower(), tbody)


def test_web():
    rows = [{"title": "Mutex - Wikipedia",
             "url": "https://en.wikipedia.org/wiki/Mutex",
             "content": "A mutex is a synchronization primitive that grants "
                        "one thread at a time access to a shared resource."},
            {"title": "std::mutex - cppreference",
             "url": "https://en.cppreference.com/w/cpp/thread/mutex",
             "content": "The mutex class protects shared data from being "
                        "accessed by multiple threads at once."}]
    src = S.from_web("https://en.wikipedia.org/wiki/Mutex", rows)
    summ = S.summarize(src, mode="tldr", query="what's on this page?")
    gate("web tldr cites [n] host",
         all(re.match(r"\[\d+\] \S+$", i.provenance) for i in summ.items),
         [i.provenance for i in summ.items])
    gate("web tldr is grounded", S.verify(summ)["rate"] == 1.0)
    gate("web tldr keeps the subject sentence",
         any("synchronization primitive" in i.text for i in summ.items),
         [i.text for i in summ.items])


def test_code():
    src = source("code/demo.py")
    summ = S.summarize(src, mode="bullets", query="what does this do?")
    body = "\n".join(i.text for i in summ.items)
    gate("code summary names a class", "Retry" in body, body)
    gate("code summary names a function", "multiply" in body, body)
    gate("code summary is grounded", S.verify(summ)["rate"] == 1.0)


def test_folder():
    folder = tempfile.mkdtemp(prefix="summ_folder_")
    with open(os.path.join(folder, "alpha.md"), "w") as fh:
        fh.write("# Alpha\n\nThe alpha service reads the queue. It retries "
                 "with exponential backoff when a worker dies.\n")
    with open(os.path.join(folder, "beta.md"), "w") as fh:
        fh.write("# Beta\n\nThe beta service writes the ledger. It rejects "
                 "an unbalanced entry.\n")
    summ = S.summarize_path(folder, mode="bullets", query="what is here?")
    names = {i.provenance.split(":")[0] for i in summ.items}
    gate("a folder is summarized file by file",
         names == {"alpha.md", "beta.md"}, names)
    gate("a folder summary is grounded", S.verify(summ)["rate"] == 1.0,
         S.verify(summ))


def test_grounding_gate():
    src = S.from_text("The parser reads a line. It keeps the key and value.")
    summ = S.summarize(src, mode="tldr")
    real = S.verify(summ)
    gate("a real summary grounds", real["rate"] == 1.0, real)
    fake = S.Summary(mode="tldr", source=src, items=[
        S.Item(text="The parser invents a number 42.", pieces=(
            "The parser invents a number 42.",), provenance="[TEXT_1]")])
    gate("an invented sentence fails the same check",
         S.verify(fake)["rate"] < 1.0, S.verify(fake))


def test_empty_and_determinism():
    empty = S.summarize(S.from_text(""))
    gate("an empty source yields no items", not empty.items)
    gate("an empty source says why", bool(empty.notes))
    src = source("md/changelog.md")
    a = S.summarize(src, mode="bullets", query="summarize").text()
    b = S.summarize(src, mode="bullets", query="summarize").text()
    gate("the same source gives the same summary", a == b)


def test_latency():
    base, _text = fixture("md/incident-postmortem.md")
    with open(base, encoding="utf-8") as fh:
        block = fh.read()
    text = (block + "\n\n") * (1024 * 1024 // (len(block) + 2))
    src = S.from_text(text)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        S.summarize(src, mode="tldr", query="summarize this")
        times.append((time.perf_counter() - t0) * 1000.0)
    median = statistics.median(times)
    gate("1MB summarized in <50ms (median of 3)", median < 50.0,
         "%.1fms of %s" % (median, [round(t, 1) for t in times]))


# ---------------------------------------------------------------------------
# B. The routing turn (fake controller: no engine, no network)
# ---------------------------------------------------------------------------

class _Policy:
    def allowed(self, user, req):
        return True, None


class FakeCtl:
    """The attributes summarize_turn reads from a controller."""

    user = "suite"
    policy = _Policy()

    def __init__(self, payload=None, session="s1"):
        self._payload = payload
        self.session_id = session
        self.data = tempfile.mkdtemp(prefix="summ_route_")

    def turn_payload(self):
        return self._payload


def route(text, payload=None, session="s1"):
    from core_py import summarize_cmd
    return summarize_cmd.summarize_turn(FakeCtl(payload, session), text,
                                        text.lower())


def test_route():
    from core_py import payload as P

    plain = route("add milk to my shopping list")
    gate("an ordinary turn is not a summary", plain is None, plain)

    pasted = ("Sleep and memory\n\nAcross a night the brain cycles through "
              "light sleep, slow-wave sleep and REM sleep. Slow-wave sleep "
              "drives consolidation of facts and skills. Cutting sleep short "
              "removes the stages that do the consolidation.")
    r = route("summarize this:\n\n" + pasted, P.detach("summarize this:\n\n"
                                                      + pasted))
    gate("a pasted summarize turn is answered",
         r and r.get("status") == "done", r)
    gate("a pasted summarize turn is grounded",
         r and r["grounding"]["rate"] == 1.0, r and r.get("grounding"))

    path = os.path.join(FIX, "md", "incident-postmortem.md")
    r = route("summarize %s" % path)
    gate("a file summarize turn is answered",
         r and r.get("status") == "done"
         and "incident-postmortem.md:L" in r.get("value", ""), r)

    missing = os.path.join(FIX, "md", "does-not-exist.md")
    r = route("summarize %s" % missing)
    gate("an unknown path abstains cleanly",
         r and r.get("status") == "abstain"
         and r.get("reason") == "missing_input", r)
    gate("an unknown path offers a recovery",
         r and "paste" in (r.get("advice") or "").lower(), r)

    import web_fetch
    old = web_fetch._fetch
    web_fetch._fetch = lambda _q: {"results": [
        {"title": "Retry - example", "url": "https://example.com/retry",
         "content": "Retry with exponential backoff and jitter so clients "
                    "do not retry at once."}]}
    try:
        r = route("summarize https://example.com/retry")
    finally:
        web_fetch._fetch = old
    gate("a URL summarize turn is answered",
         r and r.get("status") == "done", r)
    gate("a URL summarize turn cites the domain",
         r and "example.com" in r.get("value", ""), r)

    diff_text = ("diff --git a/retry.py b/retry.py\n--- a/retry.py\n"
                 "+++ b/retry.py\n@@ -1,2 +1,2 @@\n-def backoff(x):\n"
                 "+def backoff(x, cap=30.0):\n")
    r = route("summarize this diff:\n\n" + diff_text,
              P.detach("summarize this diff:\n\n" + diff_text))
    gate("a pasted diff routes to diff_summary",
         r and r.get("mode") == "diff_summary", r)

    from core_py.session_referents import session_table
    ctl = FakeCtl()
    table = session_table(ctl)
    table.note_bash("line one\nline two\n")
    from core_py import summarize_cmd
    r = summarize_cmd.summarize_turn(ctl, "summarize the last output",
                                     "summarize the last output")
    gate("the last bash stdout is a source", r and r.get("status") == "done",
         r)

    ctl2 = FakeCtl(session="s2")
    path2 = os.path.join(FIX, "md", "meeting-notes.md")
    session_table(ctl2).note_file(path2)
    r = summarize_cmd.summarize_turn(ctl2, "just the action items",
                                     "just the action items")
    gate("the last-file referent is a source",
         r and r.get("status") == "done" and "Ben" in r.get("value", ""), r)

    r = route("summarize the last output")
    gate("a missing referent abstains instead of guessing",
         r and r.get("status") == "abstain", r)


def main():
    for test in (test_chunking, test_tldr, test_bullets, test_key_facts,
                 test_diff, test_web, test_code, test_folder,
                 test_grounding_gate,
                 test_empty_and_determinism, test_latency, test_route):
        test()
    print("\n%d/%d gates pass" % (ok, ok + fail))
    if fail:
        print("FAILS: %d" % fail)
        return 1
    print("SUMMARIZE-ORGAN-TEST-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
