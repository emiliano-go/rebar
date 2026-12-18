"""Standalone regression suite for anchor_recover.

Plain script, no pytest:

    python training/anchor_recover_test.py

Covers recover() target-independence (a row dict with only text/family/out),
no rewriting of already-exact outputs, one inline fixture per known miss
class, idempotence, family/template structure handling, general typo
tolerance (repeated letters / one edit, generated rather than listed) and the
guard/abstain path.  Every fixture is inline, so the suite has no data-path
dependency and runs in well under a second.
"""
import ast
import inspect
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import anchor_recover as AR  # noqa: E402
import bound_rules as BR  # noqa: E402

# name, text, family, generated out, expected changed, expected reason,
# expected recovered line (None means "same as out").
CASES = [
    # repeated garbage line
    ("repetition", "add milk to my shopping list", "cmdcopy-shop",
     "add xxxxxxxxxx to my shopping list", True, "repetition",
     "add milk to my shopping list"),
    # malformed family template
    ("template", "my boiler is 30 psi", "cmdcopy-fact",
     "remember that my boiler", True, "template",
     "remember that my boiler is 30 psi"),
    # no person in the request, but date/time are: drop the invented "with x"
    ("no-person-drop-with", "schedule a meeting on monday at noon",
     "cmdcopy-meet", "schedule a meeting with x on monday at noon", True,
     "person", "schedule a meeting on monday at noon"),
    # generated slot is not a span of the request
    ("slot-not-request-candidate", "put accordingly on my shopping list",
     "cmdcopy-shop", "add according to my shopping list", True,
     "slot-not-request-candidate", "add accordingly to my shopping list"),
    # slot is a strict prefix of the request anchor
    ("truncation-or-extension", "i want to read the book about cats",
     "cmdcopy-read", "add the book to my reading list", True,
     "truncation-or-extension",
     "add the book about cats to my reading list"),
    # slot swallowed the destination phrase
    ("destination-in-slot",
     "note that my boiler is low pressure, put it on my list",
     "cmdcopy-fact", "remember that my boiler is on my list", True,
     "destination-in-slot", "remember that my boiler is low pressure"),
    # slot and anchor are both request spans but differ
    ("anchor-mismatch", "my boiler is a b c d e f please", "cmdcopy-fact",
     "remember that my boiler is b c d e f", True, "anchor-mismatch",
     "remember that my boiler is a b c d e f"),
    # wrong device noun in the generated line
    ("device", "my boiler is 30 psi", "cmdcopy-fact",
     "remember that my heating is 30 psi", True, "device",
     "remember that my boiler is 30 psi"),
    # guard: never invent a date/time the request did not yield
    ("person-only-kept", "schedule a meeting with bob", "cmdcopy-meet",
     "schedule a meeting with bob", False, "kept", None),
    # well-formed line whose slot parses empty
    ("empty-slot", "my boiler is 30 psi", "cmdcopy-fact",
     "remember that my boiler is ,", True, "empty-slot",
     "remember that my boiler is 30 psi"),
    # spelling canonicalisation of the request anchor (lexicon-guarded)
    ("spelling-compound", "we need nounsett from the store", "cmdcopy-shop",
     "add nounsett to my shopping list", True, "truncation-or-extension",
     "add nounset to my shopping list"),
    ("spelling-trailing-letter", "i wnat to raed normalizee", "cmdcopy-read",
     "add normalizee to my reading list", True, "truncation-or-extension",
     "add normalize to my reading list"),
    ("spelling-hyphen-segment", "my reading list to, add set-group-idd",
     "cmdcopy-read", "add set-group-idd to my reading list", True,
     "truncation-or-extension", "add set-group-id to my reading list"),
    # "withh" in the generated template is repaired from the request parse
    ("withh-template", "set up a meeting withh Bob for 15/12/26 at 11am",
     "cmdcopy-meet", "schedule a meeting withh Bob on 15/12/26 at 11am", True,
     "template", "schedule a meeting with Bob on 15/12/26 at 11am"),
]

EXACT_LINES = [
    ("add substantial to my reading list", "cmdcopy-read",
     "add substantial to my reading list"),
    ("my boiler is 30 psi", "cmdcopy-fact",
     "remember that my boiler is 30 psi"),
    ("schedule a meeting with bob on monday at noon", "cmdcopy-meet",
     "schedule a meeting with bob on monday at noon"),
    ("put milk on my shopping list", "cmdcopy-shop",
     "add milk to my shopping list"),
    # "withh": the tolerant parser still finds the anchor, so the exact line
    # is left untouched (not rewritten from an empty parse).
    ("schedule a meeting withh Research on saturday at 6pm", "cmdcopy-meet",
     "schedule a meeting with Research on saturday at 6pm"),
    # canonical anchors are never rewritten
    ("we need nounset from the store", "cmdcopy-shop",
     "add nounset to my shopping list"),
    ("my reading list to, add set-group-id", "cmdcopy-read",
     "add set-group-id to my reading list"),
]

PURE_FUNCS = ("recover", "parse_request", "parse_fact", "parse_meet",
              "parse_list", "structural_family", "slot", "template",
              "_device", "_well_formed", "ranked", "candidates", "units",
              "canon_anchor", "_fix_token", "_fix_segment", "_compound",
              "lexicon")


def _run(name, fn):
    try:
        fn()
    except AssertionError as exc:
        print("FAIL %s: %s" % (name, exc))
        raise
    print("PASS %s" % name)


def _double(word, k):
    return word[:k] + word[k] * 2 + word[k + 1:]


def _drop(word, k):
    return word[:k] + word[k + 1:]


def test_target_independence():
    # recover() takes scalars only: no row dict, so no target/values.
    params = list(inspect.signature(AR.recover).parameters)
    assert params == ["text", "family", "out", "selector"], params
    # A row dict with only text/family/out is enough for the rules stage.
    row = {"text": "put accordingly on my shopping list",
           "family": "cmdcopy-shop",
           "out": "add according to my shopping list"}
    only = BR.apply_rules(row)
    assert only == "add according to my shopping list", only
    rec = AR.recover(row["text"], row["family"], row["out"])
    assert rec == ("add accordingly to my shopping list", True,
                   "slot-not-request-candidate"), rec
    # Adding target/values must not change anything.
    poisoned = dict(row, target="add accordingly to my shopping list",
                    values=["accordingly"])
    assert BR.apply_rules(poisoned) == only
    assert AR.recover(poisoned["text"], poisoned["family"],
                      poisoned["out"]) == rec
    # Static check: no non-training function mentions target/values.
    src = open(AR.__file__, encoding="utf-8").read()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name not in PURE_FUNCS:
            continue
        seg = ast.get_source_segment(src, node)
        for bad in ('["target"]', '["values"]', "'target'", "'values'"):
            assert bad not in seg, (node.name, bad)
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        assert "target" not in names and "values" not in names, node.name
    # The one anchor read is training-only (Selector.fit over train rows).
    fit = next(n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "fit")
    fit_seg = ast.get_source_segment(src, fit)
    assert 'r["values"][0]' in fit_seg


def test_no_rewrite_exact():
    for text, family, out in EXACT_LINES:
        line, changed, why = AR.recover(text, family, out)
        assert line == out and not changed and why == "kept", (
            text, line, changed, why)


def test_known_miss_classes():
    assert len({c[0] for c in CASES}) == 14, "need 14 distinct miss classes"
    for name, text, family, out, want_changed, want_why, want_line in CASES:
        line, changed, why = AR.recover(text, family, out)
        assert changed is want_changed, (name, changed, want_changed)
        assert why == want_why, (name, why, want_why)
        if want_line is not None:
            assert line == want_line, (name, line, want_line)
        else:
            assert line == out, (name, line, out)


def test_idempotent():
    for name, text, family, out, want_changed, _why, _line in CASES:
        first, changed, _ = AR.recover(text, family, out)
        if not changed:
            continue
        second, changed2, _ = AR.recover(text, family, first)
        assert second == first and not changed2, (name, first, second,
                                                  changed2)
    for text, family, out in EXACT_LINES:
        first, changed, _ = AR.recover(text, family, out)
        second, changed2, _ = AR.recover(text, family, first)
        assert second == first and not changed2, (text, first, second)


def test_family_template_structure():
    samples = [
        ("my boiler is 30 psi", "cmdcopy-fact"),
        ("schedule a meeting with bob on monday at noon", "cmdcopy-meet"),
        ("i want to read the book about cats", "cmdcopy-read"),
        ("put milk on my shopping list", "cmdcopy-shop"),
    ]
    for text, family in samples:
        parsed = AR.parse_request(text, family)
        line = AR.template(parsed)
        assert AR._well_formed(line, parsed["family"]), (text, parsed, line)
        assert parsed["anchor"], (text, parsed)
    # Request-only family fallback: a meeting request routed as read is meet.
    assert AR.structural_family(
        "schedule a meeting with bob", "cmdcopy-read") == "cmdcopy-meet"
    # List name follows the family, not the request wording.
    assert AR.template(AR.parse_request(
        "i want to read alpha", "cmdcopy-read")) == \
        "add alpha to my reading list"
    assert AR.template(AR.parse_request(
        "put alpha on my shopping list", "cmdcopy-shop")) == \
        "add alpha to my shopping list"


def test_general_typo_tolerance():
    # The tolerance is a property of the matcher, not a list of literals:
    # any doubled letter or single deletion of a cue word still matches.
    for w in ("meeting", "with", "want", "read", "save", "need", "store",
              "shopping", "reading", "add", "put"):
        assert AR._near(w, w), w
        if len(w) >= 4:
            for k in range(1, len(w)):
                assert AR._near(_double(w, k), w), (w, k)
        if len(w) >= 5:
            for k in range(2, len(w) - 1):
                assert AR._near(_drop(w, k), w), (w, k)
    # Unrelated words are not pulled in by the tolerance.
    for a, b in (("milk", "meeting"), ("list", "with"), ("cat", "read")):
        assert not AR._near(a, b), (a, b)


def test_general_typo_parsing():
    meet = "set up a meeting with Bob on monday at noon"
    variants = [meet, meet.replace("meeting", "meeeting"),
                meet.replace("meeting", "meting"),
                meet.replace("with", "withh"), meet.replace("with", "wiith"),
                meet.replace("with", "wth")]
    for text in variants:
        assert AR.parse_meet(text) == "Bob", (text, AR.parse_meet(text))
    for text, want in [
        ("i want to read alpha", "alpha"),
        ("i waant to reed alpha", "alpha"),
        ("savee beta on my shopping list", "beta"),
        ("savve beta on my shopping list", "beta"),
        ("we neeed gamma from the stoe", "gamma"),
        ("my reading list to, add delta", "delta"),
        ("i'm out of epsilon", "epsilon"),
    ]:
        assert AR.parse_list(text) == want, (text, AR.parse_list(text))
    assert AR.structural_family(
        "set up a meeeting withh Bob", "cmdcopy-read") == "cmdcopy-meet"
    assert AR.structural_family(
        "put x on my shopping list", "cmdcopy-read") == "cmdcopy-shop"
    assert AR.structural_family(
        "save x for my next read", "cmdcopy-read") == "cmdcopy-read"


def test_guard_abstain():
    # No date/time in the request: keep the line instead of inventing one.
    line, changed, why = AR.recover(
        "schedule a meeting with bob", "cmdcopy-meet",
        "schedule a meeting with bob")
    assert line == "schedule a meeting with bob" and not changed
    assert why == "kept", why
    # Ambiguous input: a day but no time -> keep the original line.
    line, changed, why = AR.recover(
        "schedule a meeting with bob on monday", "cmdcopy-meet",
        "schedule a meeting with bob on monday")
    assert line == "schedule a meeting with bob on monday" and not changed
    assert why == "kept", why
    # Ambiguous input: the request is only a destination, so no anchor can
    # be parsed; keep the line instead of rewriting it.
    line, changed, why = AR.recover(
        "on my shopping list", "cmdcopy-shop", "add  to my shopping list")
    assert line == "add  to my shopping list" and not changed
    assert why == "kept-no-anchor", why


def test_ambiguous_no_crash():
    samples = ["", "   ", "...", "on my shopping list", "schedule a meeting",
               "my boiler", "totally unknown wording", "add",
               "my boiler is \u2728 weird"]
    for text in samples:
        for family in ("cmdcopy-fact", "cmdcopy-meet", "cmdcopy-read",
                       "cmdcopy-shop"):
            res = AR.recover(text, family, "")
            assert isinstance(res, tuple) and len(res) == 3, (text, family, res)
            assert isinstance(res[0], str) and isinstance(res[1], bool)
            assert isinstance(res[2], str), (text, family, res)


VALID_ANCHORS = [
    "substantial", "royalty-free", "kangaroo", "dirspell", "randomness",
    "small", "hashall", "strcoll", "licensee", "Three", "kqueues", "course",
    "Thiss", "address", "misspelled", "C-shell", "savannah", "The Bash type",
]


def test_spelling_canon():
    # General repair, driven by the system word list, not by listed literals.
    for typo, want in (("nounsett", "nounset"),
                       ("normalizee", "normalize"),
                       ("set-group-idd", "set-group-id")):
        got = AR.canon_anchor(typo)
        assert got == want, (typo, got, want)
        assert AR.canon_anchor(got) == got, (typo, "not idempotent")
    # Valid anchors (incl. OOV technical words) are never altered.
    for a in VALID_ANCHORS:
        assert AR.canon_anchor(a) == a, (a, AR.canon_anchor(a))
        assert AR.canon_anchor(AR.canon_anchor(a)) == a, a
    # No lexicon available is covered by test_lexicon_no_sources_degrades.
    # Flags and mixed tokens are out of scope for the repair.
    for a in ("--enable-single-help-strings", "15/12/26", "x86_64", "a.b",
              "12noon"):
        assert AR.canon_anchor(a) == a, (a, AR.canon_anchor(a))


def _restore_lexicon_env(saved):
    if saved is None:
        os.environ.pop(AR.LEXICON_ENV, None)
    else:
        os.environ[AR.LEXICON_ENV] = saved


def test_lexicon_package_without_host_dict():
    saved_lexicon = AR.LEXICON
    saved_env = os.environ.pop(AR.LEXICON_ENV, None)
    AR.LEXICON = "/nonexistent/cracklib-small"
    AR._LEX_CACHE.clear()
    try:
        lex = AR.lexicon()
        assert len(lex) > 200000, len(lex)
        assert {"noun", "set", "normalize"} <= lex
        for typo, want in (("nounsett", "nounset"),
                           ("normalizee", "normalize"),
                           ("set-group-idd", "set-group-id")):
            got = AR.canon_anchor(typo)
            assert got == want, (typo, got, want)
        assert AR.canon_anchor("address") == "address"
    finally:
        AR.LEXICON = saved_lexicon
        _restore_lexicon_env(saved_env)
        AR._LEX_CACHE.clear()


def test_lexicon_package_preferred_over_host():
    saved_lexicon = AR.LEXICON
    saved_env = os.environ.pop(AR.LEXICON_ENV, None)
    saved_load = AR._load_source
    calls = []

    def fake_load(kind, ref):
        calls.append((kind, ref))
        return {"package-word"} if kind == "package" else {"host-word"}

    AR.LEXICON = "/fake/host-dictionary"
    AR._load_source = fake_load
    AR._LEX_CACHE.clear()
    try:
        assert AR.lexicon() == frozenset({"package-word"})
        assert calls == [("package", AR._PACKAGE_LEXICON)], calls
    finally:
        AR.LEXICON = saved_lexicon
        AR._load_source = saved_load
        _restore_lexicon_env(saved_env)
        AR._LEX_CACHE.clear()


def test_lexicon_host_fallback_when_package_missing():
    saved_lexicon = AR.LEXICON
    saved_env = os.environ.pop(AR.LEXICON_ENV, None)
    saved_load = AR._load_source
    calls = []

    def fake_load(kind, ref):
        calls.append((kind, ref))
        if kind == "package":
            raise ImportError("simulated missing english-words")
        return {"host-word"}

    AR.LEXICON = "/fake/host-dictionary"
    AR._load_source = fake_load
    AR._LEX_CACHE.clear()
    try:
        assert AR.lexicon() == frozenset({"host-word"})
        assert calls == [("package", AR._PACKAGE_LEXICON),
                         ("file", "/fake/host-dictionary")], calls
    finally:
        AR.LEXICON = saved_lexicon
        AR._load_source = saved_load
        _restore_lexicon_env(saved_env)
        AR._LEX_CACHE.clear()


def test_lexicon_env_override():
    saved_env = os.environ.get(AR.LEXICON_ENV)
    saved_load = AR._load_source
    calls = []

    def fake_load(kind, ref):
        calls.append((kind, ref))
        return {"nounset"}

    os.environ[AR.LEXICON_ENV] = "/fake/override-lexicon"
    AR._load_source = fake_load
    AR._LEX_CACHE.clear()
    try:
        assert AR.lexicon() == frozenset({"nounset"})
        assert calls == [("file", "/fake/override-lexicon")], calls
        assert AR.canon_anchor("nounsett") == "nounset"
    finally:
        AR._load_source = saved_load
        _restore_lexicon_env(saved_env)
        AR._LEX_CACHE.clear()


def test_lexicon_no_sources_degrades():
    saved_lexicon = AR.LEXICON
    saved_env = os.environ.pop(AR.LEXICON_ENV, None)
    saved_load = AR._load_source

    def unavailable(kind, ref):
        raise ImportError("simulated unavailable %s source" % kind)

    AR.LEXICON = "/nonexistent/cracklib-small"
    AR._load_source = unavailable
    AR._LEX_CACHE.clear()
    try:
        assert AR.lexicon() == frozenset()
        assert AR.canon_anchor("nounsett") == "nounsett"
    finally:
        AR.LEXICON = saved_lexicon
        AR._load_source = saved_load
        _restore_lexicon_env(saved_env)
        AR._LEX_CACHE.clear()


def test_meeting_date_anchor():
    # "Today" is the person anchor; the numeric date is the date slot.
    line, changed, why = AR.recover(
        "set up a meeting with Today for 15/12/26 at 11am", "cmdcopy-meet",
        "schedule a meeting with Today on Today at 11am")
    assert line == "schedule a meeting with Today on 15/12/26 at 11am", line
    assert not changed and why == "kept", (changed, why)
    # `for` is canonicalised to `on` when the tail is a date.
    assert AR.parse_meet("meeting withh Bob for 15/12/26 at 11am") == "Bob"


def test_meeting_parser_fields():
    # General request forms only; no held-out row is reproduced here.
    assert AR.parse_meet("add a meeting tomorrow with a pamela at six") \
        == "pamela"
    assert AR.parse_meet(
        "set reminder for tennis game with peter on sunday at four p. m.") \
        == "peter"
    parsed = AR.parse_request("schedule a meeting on tuesday", "cmdcopy-meet")
    assert AR.template(parsed) == "schedule a meeting on tuesday", \
        AR.template(parsed)
    line, changed, why = AR.recover("schedule a meeting on tuesday",
                                   "cmdcopy-meet",
                                   "schedule a meeting with tuesday")
    assert line == "schedule a meeting on tuesday" and changed, \
        (line, changed, why)
    line, changed, why = AR.recover("set a meeting with hongbin",
                                   "cmdcopy-meet",
                                   "schedule a meeting with hongbin")
    assert line == "schedule a meeting with hongbin" and not changed, \
        (line, changed, why)


def test_general_wrapper_stripping():
    # General grammar only: destination, tail, modal and intent wrappers are
    # removed instead of leaking into the canonical target.
    assert AR.parse_list("could you save quark for later reading") == "quark"
    assert AR.parse_list("keep zeta on my to-read pile") == "zeta"
    assert AR.parse_list("shopping: omega") == "omega"
    assert AR.parse_list("we're out of sigma, add it to the list") == "sigma"
    assert AR.parse_list("i need to buy tau") == "tau"
    # Person spans stop at a complete multi-word date/time span.
    assert AR.parse_meet("lunch with Ana on Dec 22 at 7:15") == "Ana"
    assert AR.parse_meet(
        "Marisol and i are meeting this weekend at 7:15") == "Marisol"
    assert AR.parse_meet("put Bob in my calendar for 31/1/27 at 6") == "Bob"
    assert AR.parse_fact("my coffee machine is broken") == ("coffee machine",
                                                           "broken")


def test_meeting_person_qualifiers():
    cases = [
        ("set an appointment for allen on tomorrow", "allen"),
        ("remember to fix a meeting between me and the players tomorrow",
         "players"),
        ("sally's birthday on saturday", "sally's"),
        ("please remind me about swatishs birthday", "swatishs"),
        ("add meeting with my parents in law on sunday", ""),
        ("set a remainder at three p. m. to pick jo", "jo"),
    ]
    for text, want in cases:
        got = AR.parse_meet(text)
        assert got == want, (text, got, want)
    line, changed, why = AR.recover(
        "set a reminder for vacation next month", "cmdcopy-meet",
        "schedule a meeting with month on next month")
    assert line == "schedule a meeting on next month" and changed \
        and why == "person", (line, changed, why)


def main():
    tests = [test_target_independence, test_no_rewrite_exact,
             test_known_miss_classes, test_idempotent,
             test_family_template_structure, test_general_typo_tolerance,
             test_general_typo_parsing, test_guard_abstain,
             test_ambiguous_no_crash, test_spelling_canon,
             test_lexicon_package_without_host_dict,
             test_lexicon_package_preferred_over_host,
             test_lexicon_host_fallback_when_package_missing,
             test_lexicon_env_override, test_lexicon_no_sources_degrades,
             test_meeting_date_anchor, test_meeting_parser_fields,
             test_general_wrapper_stripping]
    tests.append(test_meeting_person_qualifiers)
    for fn in tests:
        _run(fn.__name__, fn)
    print("ALL %d TESTS PASSED" % len(tests))
    return 0


if __name__ == "__main__":
    sys.exit(main())
