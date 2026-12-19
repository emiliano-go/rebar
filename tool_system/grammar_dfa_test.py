"""Unit gates for the byte DFA, TrieGrammar and TailGrammar (Track 1).

Pure grammar tests need no checkpoint. Run:
  python tool_system/grammar_dfa_test.py
Exit 0 = all gates pass.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from organ import grammar as G  # noqa: E402
from organ import decoder as D  # noqa: E402

FAILS = []


def gate(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print("%-56s %s %s" % (name, "ok" if ok else "FAIL",
                          detail if not ok else ""), flush=True)


def _equivalence(strings, templates):
    dfa = G.dfa_for(tuple(templates))
    for s in strings:
        nfa = G.Grammar(templates)
        trie = G.TrieGrammar(dfa)
        live_n = live_t = True
        for b in s:
            if live_n:
                an, tn = nfa.allowed()
            else:
                an, tn = set(), False
            if live_t:
                at, tt = trie.allowed()
            else:
                at, tt = (), False
            if set(an) != set(at) or bool(tn) != bool(tt):
                return False, ("mask mismatch", s[:40], b, len(an), len(at))
            if live_n:
                live_n = nfa.step(b)
            if live_t:
                live_t = trie.step(b)
            if live_n != live_t:
                return False, ("death mismatch", s[:40], b)
            if not live_n:
                break
        if live_n and nfa.accepts() != trie.accepts():
            return False, ("accept mismatch", s[:40])
    return True, ""


def main():
    templates = D.battery_templates()
    dfa = G.dfa_for(templates)
    gate("templates include none", "none" in templates)
    gate("dfa built and shared", len(dfa) > 0
         and G.dfa_for(list(templates)) is dfa,
         "states=%d" % len(dfa))
    gate("longest_tail sane",
         G.longest_tail(templates) >= max(len(t) for t in templates))

    # Code-mode commands share the canonical grammar with the record lane.
    # Each entry is the canonical form, a filled instance and the parser in
    # core_py/code_commands that must still recognise it.
    from core_py import code_commands as CC  # noqa: E402
    code_templates = [
        ("review {path}", "review src/roles.py", CC.review_command),
        ("outline {path}", "outline src/roles.py", CC.outline_command),
        ("explain {path}", "explain src/roles.py", CC.outline_command),
        ("generate {name} from {path}", "generate audit_cmd from src/roles.py",
         CC.generate_command),
        ("scaffold {name} from {path}", "scaffold audit_cmd from src/roles.py",
         CC.scaffold_command),
    ]
    trie = G.TrieGrammar(dfa)
    nfa = G.Grammar(templates)
    for tmpl, sample, parser in code_templates:
        gate("code template in grammar: %s" % tmpl, tmpl in templates)
        gate("code command parses: %r" % sample, parser(sample) is not None)
        gate("code grammar accepts: %r" % sample,
             nfa.feed(sample) and trie.feed(sample))
    # Path slots carry '_' (mod_name.py); the record slot class already had
    # every other path byte, so this is the one class widening to pin.
    gate("path slot accepts underscore",
         nfa.feed("review src/mod_name.py") and trie.feed("review src/mod_name.py"))
    # The record lane must be untouched by the code templates.
    for record in ("add milk to my shopping list",
                   "remember that my wifi is net5",
                   "schedule a meeting with Nina on monday at 3pm"):
        gate("record grammar still accepts: %r" % record,
             nfa.feed(record) and trie.feed(record))

    # Systematic filled instances of every template and all their prefixes.
    rng = random.Random(7)
    filled = []
    for t in templates:
        if "{" in t:
            t = __import__("re").sub(r"\{[a-z0-9]+\}",
                                     lambda m: rng.choice(
                                         ["milk", "Ana", "2pm", "Forty",
                                          "café", "x y"]), t)
        filled.append(t)
    strings = []
    for t in filled:
        bs = t.encode()
        for i in range(len(bs) + 1):
            strings.append(bs[:i])
    # random prefixes and random bytes
    alphabet = (b"abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                b"0123456789.,:/-'{}\x80\xc3\xa9\xff\n")
    for _ in range(1500):
        base = rng.choice(filled).encode()
        cut = rng.randrange(0, len(base) + 1)
        s = base[:cut] + bytes(rng.choice(alphabet)
                               for _ in range(rng.randrange(0, 12)))
        strings.append(s)
    for _ in range(1500):
        strings.append(bytes(rng.choice(alphabet)
                             for _ in range(rng.randrange(0, 24))))
    ok, why = _equivalence(strings, templates)
    gate("NFA/DFA masks equal on prefixes and random bytes", ok, str(why))
    gate("NFA/DFA masks equal on full templates",
         _equivalence([t.encode() for t in filled], templates)[0])

    # TailGrammar unit gates
    def tail(**kw):
        return G.TailGrammar(G.TrieGrammar(dfa), **kw)

    g = tail()
    allow, term = g.allowed()
    gate("trace masks newline and forbids EOT",
         term is False and 10 not in allow and 256 not in allow
         and len(allow) == 255)
    gate("trace not accepting before marker", not g.accepts())
    gate("newline step dies in trace", not g.step(10))
    g = tail()
    for b in b"tool shopping | action create | item milk":
        assert g.step(b), b
    gate("trace after text still not accepting", not g.accepts())
    for b in b" >> ":
        assert g.step(b), b
    allow, term = g.allowed()
    gate("tail starts constrained", not term and "a".encode()[0] in allow)
    for b in b"add milk to my shopping list":
        assert g.step(b), b
    allow, term = g.allowed()
    gate("accepting tail allows termination", g.accepts() and term is True)
    gate("none tail accepted",
         _accepts_after(tail(), b"tool x >> none"))
    gate("marker without tail not accepted",
         _accepts_after(tail(), b"tool x >> ") is False)
    gate("tail without marker not accepted",
         _accepts_after(tail(), b"add milk to my shopping list") is False)
    gate("bad tail dies", not _accepts_after(tail(), b"tool x >> add milk"))
    gate("tail grammar strict", tail().strict is True)

    cg = G.CompoundGrammar(templates, max_clauses=2)
    gate("compound grammar single", cg.feed("add milk to my shopping list"))
    gate("compound grammar pair", cg.feed(
        "add milk to my shopping list and mark milk as bought"))
    gate("compound grammar none", cg.feed("none"))
    gate("compound grammar final-slot value with and", cg.feed(
        "remember that my dentist is Ana and Leo"))
    gate("compound grammar rejects third clause", not cg.feed(
        "add milk to my shopping list and mark milk as bought and "
        "remove milk from my shopping list"))
    gate("compound grammar rejects trailing junk", not cg.feed(
        "add milk to my shopping list and mark milk as bought and junk"))

    # trace cap forces marker completion
    g = tail(trace_max=3)
    for b in b"abc":
        assert g.step(b), b
    allow, term = g.allowed()
    gate("trace cap forces next marker byte",
         allow == (b" "[0],) and term is False)
    for b in b" >> ":
        assert g.step(b), b
    gate("forced marker reaches tail", g._in_tail and not g.accepts())
    for b in b"none":
        assert g.step(b), b
    gate("forced marker tail accepts none", g.accepts())

    # decoder flag/cache-key isolation without loading a model
    saved = {k: os.environ.get(k) for k in (
        "REBAR_CONSTRAIN_TAIL", "REBAR_GRAMMAR_DFA",
        "REBAR_GRAMMAR_SEGMENTED", "REBAR_TRACE_MAX",
        "REBAR_GRAMMAR_TEMPLATES", "REBAR_CANONICAL_TEMPLATES")}
    try:
        for k in saved:
            os.environ.pop(k, None)
        gate("default _fsm off is None", D._fsm(False) is None)
        gate("default _fsm on is the shared DFA",
             isinstance(D._fsm(True), G.TrieGrammar))
        os.environ["REBAR_GRAMMAR_DFA"] = "0"
        gate("explicit 0 keeps the per-decode NFA",
             isinstance(D._fsm(True), G.Grammar))
        os.environ.pop("REBAR_GRAMMAR_DFA", None)
        key0 = D._grammar_key()
        os.environ["REBAR_CONSTRAIN_TAIL"] = "1"
        gate("tail flag selects TailGrammar",
             isinstance(D._fsm(True), G.TailGrammar))
        gate("tail mode accepts compound after marker",
             _accepts_after(D._fsm(True),
                            b"tool shopping | x >> add milk to my shopping "
                            b"list and mark milk as bought"))
        gate("tail mode rejects incomplete tail after marker",
             not _accepts_after(D._fsm(True), b"tool shopping | x >> "))
        gate("tail flag changes cache key", D._grammar_key() != key0)
        os.environ.pop("REBAR_CONSTRAIN_TAIL", None)
        os.environ["REBAR_GRAMMAR_DFA"] = "1"
        gate("dfa flag selects TrieGrammar",
             isinstance(D._fsm(True), G.TrieGrammar))
        gate("templates kwarg selects TrieGrammar under dfa flag",
             isinstance(D._fsm(True, list(templates)), G.TrieGrammar))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("grammar_dfa_test: %s"
          % ("FAIL " + ", ".join(FAILS) if FAILS else "all gates ok"))
    return 1 if FAILS else 0


def _accepts_after(g, data):
    for b in data:
        if not g.step(b):
            return False
    return g.accepts()


if __name__ == "__main__":
    sys.exit(main())
