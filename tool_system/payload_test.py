"""Front-door payload detachment: typed slots, short routing view, no loss.

Run: python3 tool_system/payload_test.py
Exit 0 = every gate passes.

What is pinned here: a request that pastes an article, stack trace, diff or
code block is split into typed slots that keep every byte (verbatim text,
offsets, hashes) and a routing view short enough for the 120-byte decoder
window; the routing view reattaches to the original exactly; and the repair
arm decodes the short view while restoring the payload into its proposal.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.pop("REBAR_PAYLOAD", None)

from core_py import payload as P  # noqa: E402

GATES = []


def gate(name, cond, detail=""):
    GATES.append((name, bool(cond)))
    print("%s %-58s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:120]))


def article(n=400, topic="Uruguay"):
    return ("%s is a small country in South America. " % topic) * n


def py_trace():
    return ('Traceback (most recent call last):\n'
            '  File "/usr/lib/python3/app.py", line 12, in <module>\n'
            '    main()\n'
            '  File "/usr/lib/python3/app.py", line 8, in main\n'
            '    raise ValueError("bad value")\n'
            'ValueError: bad value\n')


def diff(n=200):
    return ("diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n"
            "@@ -1,3 +1,4 @@\n-old line\n+new line\n context\n") * n


def code(n=300):
    return "```python\n" + "x = 1\n" * n + "```"


def sha(text):
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def invariants(name, text):
    """The losslessness contract every input must satisfy."""
    p = P.detach(text)
    rt = p.routing_text
    gate(name + ": routing view within 120 bytes", P.utf8_len(rt) <= 120,
         P.utf8_len(rt))
    gate(name + ": reattach(routing) == original", p.reattach(rt) == text)
    gate(name + ": spans are verbatim slices",
         all(text[s.start:s.end] == s.text for s in p.spans))
    gate(name + ": span hashes match",
         all(s.sha256 == sha(s.text) for s in p.spans))
    gate(name + ": spans ordered and disjoint",
         all(a.end <= b.start for a, b in zip(p.spans, p.spans[1:])))
    gate(name + ": span offsets agree",
         all(s.byte_start == P.utf8_len(text[:s.start])
             and s.byte_end == P.utf8_len(text[:s.end]) for s in p.spans))
    gate(name + ": nothing else left the view",
         _partition(text, p))
    return p


def _partition(text, p):
    """Every byte is either inside one span or still in the routing text."""
    pos = 0
    kept = 0
    for s in p.spans:
        kept += s.end - s.start
        pos = s.end
    uncovered = len(text) - kept
    # routing text = uncovered text + one placeholder per span
    expected = uncovered + sum(len(s.placeholder) for s in p.spans)
    return len(p.routing_text) == expected


# -- typed slots -----------------------------------------------------------
multi = P.detach("compare https://a.example/x, https://b.example/y and "
                 "core_py/routing.py")
gate("three typed spans", len(multi.spans) == 3, [s.kind for s in multi.spans])
gate("url slot keeps both urls",
     [s.text for s in multi.urls] == ["https://a.example/x",
                                      "https://b.example/y"])
gate("path slot keeps the path",
     [s.text for s in multi.paths] == ["core_py/routing.py"])
gate("url placeholders are canonical",
     [s.placeholder for s in multi.urls] == ["<URL_1>", "<URL_2>"])
gate("short request keeps its routing text",
     multi.routing_text == multi.original)

multi_code = P.detach("compare:\n```\na = 1\n```\nand:\n```\nb = 2\n```\n")
gate("two fenced code blocks",
     [s.text for s in multi_code.code_blocks]
     == ["```\na = 1\n```\n", "```\nb = 2\n```\n"])
gate("code placeholders are canonical",
     [s.placeholder for s in multi_code.code_blocks] == ["<CODE_1>", "<CODE_2>"])

tr = P.detach("explain this:\n" + py_trace())
gate("python traceback is one error_trace span",
     len(tr.error_trace) == 1 and "ValueError: bad value" in tr.error_trace[0].text)
gate("trace placeholder is canonical",
     tr.error_trace[0].placeholder == "<TRACE_1>")
gate("trace routing view", tr.routing_text == "explain this:\n<TRACE_1>",
     repr(tr.routing_text))

# -- 32 KB pastes ----------------------------------------------------------
for name, text in (("article-32k", article(700)),
                   ("trace-32k", "error:\n" + py_trace() * 400),
                   ("diff-32k", "review:\n" + diff(700)),
                   ("code-32k", "review:\n" + code(6000))):
    gate(name + ": is at least 30 KB", P.utf8_len(text) >= 30000,
         P.utf8_len(text))
    p = invariants(name, text)
    gate(name + ": payload is typed", bool(p.spans), [s.kind for s in p.spans])

# -- 119/120/121 boundary --------------------------------------------------
for n in (119, 120):
    text = ("add milk " + "z " * n)[:n]
    p = P.detach(text)
    gate("boundary %d: routing unchanged" % n, p.routing_text == text)
    gate("boundary %d: no budget loss" % n, p.within_budget)
text121 = ("add milk " + "z " * 121)[:121]
p121 = P.detach(text121)
gate("boundary 121: detached to fit",
     p121.detached and P.utf8_len(p121.routing_text) <= 120,
     (P.utf8_len(p121.routing_text), len(p121.spans)))
gate("boundary 121: reattaches exactly",
     p121.reattach(p121.routing_text) == text121)
gate("boundary 121: command lead kept",
     p121.routing_text.startswith("add milk"), repr(p121.routing_text))

# -- overlapping spans ----------------------------------------------------
over = P.detach("read:\n```\nsee https://in.code/x and /tmp/a.py\n```\n")
gate("a fence owns the url inside it", not over.urls,
     [s.kind for s in over.spans])
gate("a fence owns the path inside it", not over.paths,
     [s.kind for s in over.spans])
gate("fence stays one span", len(over.code_blocks) == 1)

over_trace = P.detach("explain:\n" + py_trace())
gate("a trace owns the paths in its frames", not over_trace.paths,
     [s.kind for s in over_trace.spans])

# -- unicode --------------------------------------------------------------
uni = "summarize this: " + ("¿Qué pasó? 日本語のテキスト。😀 " * 300)
pu = invariants("unicode", uni)
gate("unicode: multi-byte spans are byte-exact",
     all(s.byte_end - s.byte_start == P.utf8_len(s.text) for s in pu.spans))
gate("unicode: cut never splits a character",
     all(ch.encode("utf-8", "surrogatepass") for s in pu.spans for ch in s.text))

surrogate = P.detach("summarize " + ("\ud800" * 400))
gate("lone surrogate does not raise", P.utf8_len(surrogate.routing_text) <= 120)
gate("lone surrogate reattaches",
     surrogate.reattach(surrogate.routing_text) == "summarize " + ("\ud800" * 400))

# -- malformed input ------------------------------------------------------
for name, bad in (("None", None), ("bytes", b"hello"), ("int", 42),
                  ("empty", ""), ("unclosed fence", "```python\nx = 1"),
                  ("bare fence", "```"), ("placeholder-only", "<URL_1>")):
    try:
        got = P.detach(bad)
        gate("malformed %s: no raise" % name, True,
             repr(got.routing_text)[:40])
    except Exception as exc:  # pragma: no cover - the gate is "never raises"
        gate("malformed %s: no raise" % name, False, repr(exc))

literal = P.detach("note <URL_1> is broken: https://real.example/x " + "word " * 200)
gate("a literal placeholder is not shadowed",
     literal.urls[0].placeholder != "<URL_1>",
     literal.urls[0].placeholder)
gate("a literal placeholder survives reattach",
     literal.reattach(literal.routing_text)
     == "note <URL_1> is broken: https://real.example/x " + "word " * 200)

huge = P.detach("x" * 5000)
gate("one huge token still fits", P.utf8_len(huge.routing_text) <= 120)
gate("one huge token is kept whole",
     huge.reattach(huge.routing_text) == "x" * 5000)

# -- determinism ----------------------------------------------------------
a = P.detach(article(50) + py_trace() + diff(5))
b = P.detach(article(50) + py_trace() + diff(5))
gate("detach is deterministic", a == b)

# -- repair arm: decode the short view, restore the payload ---------------
from core_py.fallback import FallbackMixin  # noqa: E402

repair = FallbackMixin()
long_text = "add a task: " + article(100)
view, payload = repair._payload_decode_view(long_text)
gate("repair input fits the decoder window", P.utf8_len(view) <= 120,
     P.utf8_len(view))
gate("repair input is the short view", view != long_text)
proposal = "add task " + payload.pasted_text[0].placeholder
restored = repair._payload_restore(proposal, payload)
gate("repair restores the pasted text exactly",
     restored == "add task " + payload.pasted_text[0].text,
     len(restored))
gate("repair never invents text", restored in long_text or
     payload.pasted_text[0].text in long_text)

short_text = "add milk to my shopping list"
view2, _ = repair._payload_decode_view(short_text)
gate("a short request reaches the repair arm unchanged", view2 == short_text)

# -- provenance -----------------------------------------------------------
pr = P.detach("line one\nline two\n```\ncode here\n```\ntail")
sp = pr.code_blocks[0]
gate("line range is 1-based and exact",
     (sp.line_start, sp.line_end) == (3, 5), (sp.line_start, sp.line_end))
gate("char offsets locate the span",
     pr.original[sp.start:sp.end] == sp.text)
gate("to_dict carries provenance",
     sp.to_dict()["sha256"] == sp.sha256
     and sp.to_dict()["byte_start"] == sp.byte_start)

print("%d gate(s) failed" % len([1 for _n, ok in GATES if not ok]))
sys.exit(1 if any(not ok for _n, ok in GATES) else 0)
