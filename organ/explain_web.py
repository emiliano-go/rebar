"""The web-backed recipes: a command, a concept, or A vs B.

A CLI question is answered from the program's own help (allowlisted, no
shell, timeout) and from the product's web docs; a concept is a definition
quoted from the web layer; a comparison retrieves both sides in parallel and
places only overlapping, quoted attributes in a side-by-side table. Each cell
carries its source, and a side with no evidence says so.
"""
from __future__ import annotations

from core_py import attest
from core_py.voice_lines import say

import os
import re
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor

try:
    from .explain_card import (
        HELP_SAFE, Card, Row, Section, Source, _VS, _lines, _plan_check, _sentences,
        _web_rows)
except ImportError:  # flat: organ/ on sys.path
    from explain_card import (
        HELP_SAFE, Card, Row, Section, Source, _VS, _lines, _plan_check, _sentences,
        _web_rows)


# ------------------------------------------------------------------ cli recipe

def _command_text(text):
    """The command a CLI question is about, or ""."""
    quoted = re.findall(r"`([^`]+)`", str(text or ""))
    for span in quoted:
        first = span.split()[0] if span.split() else ""
        if len(span.split()) > 1 or first in HELP_SAFE or first.startswith("-"):
            return span.strip()
    match = re.search(
        r"(?:what (?:is|does)|explain|how do i(?: use)?|usage of)\s+"
        r"([\w./+-]+(?:\s+[-\w./=:]+)*)", str(text or ""), re.I)
    if match:
        return match.group(1).strip().rstrip("?.")
    return ""


def _split_command(command):
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    return tokens


def _safe_help(tokens, cwd):
    """(argv, stdout) for a program's own help, or ([], "").

    Only an allowlisted program is run, only with a help flag, never through
    a shell, with a timeout and a pager that cannot take over the terminal.
    """
    if not tokens:
        return [], ""
    prog = os.path.basename(tokens[0])
    if prog not in HELP_SAFE:
        return [], ""
    # The user's flags are never passed to the program: `tar -xzf archive`
    # with a --help appended still extracts first in some implementations.
    # Only the program, at most one subcommand word, and the help flag run.
    if prog in ("python", "python3") and "-m" in tokens:
        idx = tokens.index("-m")
        argv = tokens[:idx + 2] + ["--help"]
    elif prog == "git":
        sub = [t for t in tokens[1:] if not t.startswith("-")][:1]
        argv = ["git"] + sub + ["-h"]
    else:
        sub = [t for t in tokens[1:2] if not t.startswith("-")]
        argv = [tokens[0]] + sub + ["--help"]
    env = dict(os.environ, PAGER="cat", MANPAGER="cat", GIT_PAGER="cat",
               LC_ALL="C")
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=6,
                             cwd=cwd if cwd and os.path.isdir(cwd) else None,
                             stdin=subprocess.DEVNULL, env=env)
    except (OSError, subprocess.SubprocessError):
        return argv, ""
    body = (out.stdout or "") + (("\n" + out.stderr) if out.stderr else "")
    return argv, body


def _help_lines(help_text):
    """Usage lines, flag lines and example lines from a help page."""
    lines = _lines(help_text)
    usage, flags, examples = [], [], []
    in_examples = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^(?:usage|synopsis)\b", stripped, re.I):
            usage.append(stripped)
            continue
        if re.match(r"^examples?\b", stripped, re.I):
            in_examples = True
            continue
        if in_examples and (line.startswith((" ", "\t")) or stripped.startswith("$")):
            examples.append(stripped)
            continue
        if re.match(r"^(?:options?|flags?|commands?)\b", stripped, re.I):
            in_examples = False
            continue
        if re.match(r"^-{1,2}[\w\[\],=| <>-]+", stripped) or \
                re.match(r"^\s{1,6}-{1,2}[\w\[\],=| <>-]+", line):
            flags.append(stripped)
    return usage[:3], flags[:12], examples[:4]


def _cli_card(text, root=None, web=True):
    root = root or os.getcwd()
    card = Card(title=say(None, "explain.explain_command"), kind="cli")
    command = _command_text(text)
    if not command:
        card.abstained = True
        card.reason = say(None, "explain.no_command_or_flag_was_named")
        return card
    card.title = "Explain: `%s`" % command
    tokens = _split_command(command)
    prog = os.path.basename(tokens[0]) if tokens else ""
    argv, help_text = _safe_help(tokens, root)
    if help_text:
        card.remember(help_text)
    usage, flags, examples = _help_lines(help_text)
    # web docs: the preferred source for a general concept or a flag
    rows, reason = ([], "web lookup is off") if not web else _web_rows(
        command, limit=3)
    if web and not rows:
        rows, reason = _web_rows(" ".join(
            [prog] + [t for t in tokens[1:] if t.startswith("-")]) or command,
            limit=3)
    web_sentences = []
    for row in rows:
        card.remember(row["snippet"])
        src = Source(kind="web", label=row["title"], url=row["url"])
        for sentence in _sentences(row["snippet"])[:2]:
            web_sentences.append((sentence, src))
    if web_sentences:
        lead = web_sentences[0][0]
        checked = _plan_check(text, lead, "\n".join(
            [row["snippet"] for row in rows]))
        if checked:
            card.trace["answer_plan"] = checked
        card.add(say(None, "explain.what_it_is"), [Row(sentence, src)
                                for sentence, src in web_sentences[:2]])
    elif usage:
        card.add(say(None, "explain.what_it_is"), [Row(usage[0], Source(
            kind="command", label=" ".join(argv), path=" ".join(argv)))])
    if usage or flags:
        src = Source(kind="command", label=" ".join(argv), path=" ".join(argv))
        rows_out = [Row(line, src) for line in usage]
        rows_out += [Row(line, src) for line in flags[:8]]
        card.add(say(None, "explain.syntax_flags"), rows_out)
    if examples:
        src = Source(kind="command", label=" ".join(argv), path=" ".join(argv))
        card.add(say(None, "explain.verbatim_example"), [Row(line, src) for line in examples])
    if argv:
        # the provenance of the help quotes is the command that printed them
        shown = " ".join(argv)
        card.remember(shown)
        card.add(say(None, "explain.source"), [Row(shown, Source(kind="command", label=shown,
                                              path=shown))])
    if not card.sections:
        card.abstained = True
        card.reason = reason or say(None, "explain.no_local_help_and_no_web_docs")
        card.trace["tried"] = [say(None, "explain.local_help", what=attest.read("document", str(prog))) if prog else say(None, "explain.local_help_2"),
                               say(None, "explain.web_lookup_for_the_command")]
    return card.finalize()


# ------------------------------------------------------------------ compare recipe

_ATTRS = (
    ("Purpose", re.compile(r"\b(?:is|are|joins|replays|extracts|serves|calls|"
                           r"prints|discovers|provides|converts|creates)\b", re.I)),
    ("Licence", re.compile(r"\blicen[cs]e\b", re.I)),
    ("Size / speed", re.compile(
        r"\b(?:fast|slow|speed|performance|optimized|optimised|columnar|"
        r"row-oriented|storage|memory|overhead|latency|throughput|in-process)\b",
        re.I)),
    ("Key features", re.compile(
        r"\b(?:supports?|provides?|offers?|includes?|feature|discovers?|"
        r"fixtures?|parametrization|xUnit|TestCase|factory|raises?)\b", re.I)),
    ("Pros", re.compile(
        r"\b(?:advantage|benefit|efficient|simple|easy|good at|preserves?|"
        r"isolated|safe)\b", re.I)),
    ("Cons", re.compile(
        r"\b(?:limitation|drawback|downside|at the cost|slower|expensive|"
        r"overhead|requires?)\b", re.I)),
)


def _compare_sides(text):
    """(A, B) when the request compares two things, else None."""
    body = re.sub(r"^\s*(?:compare|explain (?:the )?difference between|"
                  r"what is the difference between)\s+", "", str(text or ""),
                  flags=re.I).strip(" ?.")
    body = re.sub(r"\s+for\s+\w+$", "", body, flags=re.I)
    match = _VS.search(body)
    if match:
        a, b = body[:match.start()], body[match.end():]
    else:
        match = re.search(r"\bdifference between (.+?) and (.+)$", body, re.I)
        if match:
            a, b = match.group(1), match.group(2)
        else:
            match = re.search(r"^(.+?) and (.+)$", body)
            if not match or not re.search(r"\bcompare\b|\bdifference\b",
                                         text, re.I):
                return None
            a, b = match.group(1), match.group(2)
    a = re.sub(r"\b(?:in|for|on)\s+\w+$", "", a.strip(), flags=re.I).strip()
    b = re.sub(r"\b(?:in|for|on)\s+\w+$", "", b.strip(), flags=re.I).strip()
    if not a or not b or a.lower() == b.lower():
        return None
    return a, b


def _mention_re(side):
    """A word-boundary matcher for a side's name, tolerant of plural forms.

    Plain substring matching made "dict" a mention of "defaultdict", which
    handed the dict column the other library's own sentence.
    """
    words = re.findall(r"[a-z0-9][a-z0-9+.#_-]*", str(side or "").lower())
    if not words:
        return None
    head = "".join(re.escape(w) + r"[\s_-]+" for w in words[:-1])
    tail = re.escape(words[-1]) + r"(?:e?s)?"
    return re.compile(r"\b%s%s\b" % (head, tail), re.I)


def _side_sentences(rows, side):
    """[(sentence, source, names_side)] for one side, best mention first."""
    out = []
    matcher = _mention_re(side)
    for row in rows:
        src = Source(kind="web", label=row["title"], url=row["url"])
        for sentence in _sentences(row["snippet"]):
            named = bool(matcher and matcher.search(sentence))
            out.append((sentence, src, named))
    out.sort(key=lambda item: (not item[2],))  # stable: mentions first
    return out


def _pick_attribute(sentences, cue):
    for sentence, src, _names in sentences:
        if cue.search(sentence):
            return sentence, src
    return None


def _compare_card(text, root=None, web=True):
    card = Card(title=say(None, "explain.explain_comparison"), kind="compare")
    sides = _compare_sides(text)
    if not sides:
        card.abstained = True
        card.reason = say(None, "explain.no_two_things_to_compare_were_named")
        return card
    a, b = sides
    card.title = "Compare: %s vs %s" % (a, b)
    with ThreadPoolExecutor(max_workers=2) as pool:
        if web:
            future_a = pool.submit(_web_rows, a, 3)
            future_b = pool.submit(_web_rows, b, 3)
        else:
            future_a = future_b = None
        rows_a, reason_a = (future_a.result() if future_a
                            else ([], "web lookup is off"))
        rows_b, reason_b = (future_b.result() if future_b
                            else ([], "web lookup is off"))
    for row in rows_a + rows_b:
        card.remember(row["snippet"])
    if not rows_a and not rows_b:
        card.abstained = True
        card.reason = reason_a or reason_b or say(None, "explain.no_web_evidence_for_either_side")
        card.trace["tried"] = [say(None, "explain.web_lookup_for", what=attest.read("document", str(a))), say(None, "explain.web_lookup_for", what=attest.read("document", str(b)))]
        return card
    sent_a = _side_sentences(rows_a, a) if rows_a else []
    sent_b = _side_sentences(rows_b, b) if rows_b else []
    table = []
    for name, cue in _ATTRS:
        pick_a = _pick_attribute(sent_a, cue) if sent_a else None
        pick_b = _pick_attribute(sent_b, cue) if sent_b else None
        if pick_a or pick_b:
            table.append((name, pick_a, pick_b))
    # every side always gets one row: its lead sentence, so no evidence is
    # silently dropped just because it matched no attribute cue
    if sent_a and sent_b:
        lead_a = next((s for s in sent_a if s[2]), sent_a[0])
        lead_b = next((s for s in sent_b if s[2]), sent_b[0])
        if any(lead_a[0] == pick_a[0] for _n, pick_a, _pick_b in table
               if pick_a):
            pass
        else:
            table.insert(0, ("Evidence", lead_a, lead_b))
    if not table:
        card.abstained = True
        card.reason = say(None, "explain.no_quotable_attribute_was_found_for_either")
        return card
    header = "| Attribute | %s | %s |" % (a, b)
    sep = "| --- | --- | --- |"
    lines = [header, sep]
    for name, pick_a, pick_b in table:
        cell_a = _cell(pick_a, card)
        cell_b = _cell(pick_b, card)
        lines.append("| %s | %s | %s |" % (name, cell_a, cell_b))
    card.sections.append(Section("Side by side", prose="\n".join(lines)))
    return card.finalize()


def _cell(pick, card):
    if not pick:
        return "no evidence"
    # Comparison candidates carry (sentence, source, matched-names); older
    # callers pass a (sentence, source) pair.  Accept both shapes.
    sentence, src = pick[0], pick[1]
    if not card._supported(sentence):
        return "no evidence"
    return "%s %s" % (sentence.replace("|", "\\|"), card.cite(src))


# ------------------------------------------------------------------ concept recipe

# The explanation frame is not part of the subject: "like I'm ten" or
# "in simple words" would otherwise be searched and match unrelated pages.
_FRAME_RE = re.compile(
    r"\s*,?\s*(?:(?:like|as if)\s+(?:i\s*(?:'m|am|’m)|i\s+was|im)\s+\w+(?:\s+years?\s+old)?"
    r"|(?:in|with)\s+(?:simple|plain|easy|layman'?s?)\s+(?:words|terms|english)"
    r"|for\s+(?:a\s+)?(?:beginner|child|kid|dummies|newbie)s?"
    r"|simply|briefly|in\s+short|please|for\s+me)\s*$", re.I)
_PRONOUN_ONLY = {"it", "this", "that", "they", "them", "he", "she", "one",
                 "thing", "stuff", "something", "anything", "i", "me", "you",
                 "way", "like", "a", "an", "the"}


def _concept_query(text):
    body = re.sub(r"^(?:can|could|would|will)\s+you\s+", "",
                  str(text or ""), flags=re.I)
    body = re.sub(r"^\s*(?:explain|describe|define|tell me about)\s+", "",
                  body, flags=re.I)
    body = re.sub(r"^what\s+(?:is|are|does|do)\s+", "", body, flags=re.I)
    body = re.sub(r"^(?:a|an|the)\s+", "", body, flags=re.I)
    body = re.sub(r"\s+(?:is|are|does|do)$", "", body, flags=re.I)
    body = body.strip(" ?.!")
    # strip trailing frames, repeatedly ("..., like I'm ten, please")
    while True:
        cut = _FRAME_RE.sub("", body).strip(" ?.!,")
        if cut == body:
            break
        body = cut
    return body


def _has_subject(query):
    """A query with a content word; "it like I" has none, so it is refused."""
    words = re.findall(r"[a-z0-9']+", (query or "").lower())
    return any(w not in _PRONOUN_ONLY for w in words)


def _concept_card(text):
    query = _concept_query(text)
    card = Card(title=say(None, "explain.explain_2", what=attest.read("document", str(query or str(text or "")))),
                kind="concept")
    if not _has_subject(query):
        card.abstained = True
        card.reason = say(None, "explain.no_subject_to_look_up")
        card.trace["tried"] = [say(None, "explain.query_has_no_content_word")]
        return card
    rows, reason = _web_rows(query, limit=3)
    if not rows:
        card.abstained = True
        card.reason = reason or say(None, "explain.no_web_docs_answered")
        card.trace["tried"] = [say(None, "explain.web_lookup_for_the_question")]
        return card
    sentences = []
    for row in rows:
        card.remember(row["snippet"])
        src = Source(kind="web", label=row["title"], url=row["url"])
        for sentence in _sentences(row["snippet"]):
            sentences.append((sentence, src))
    if not sentences:
        card.abstained = True
        card.reason = say(None, "explain.the_web_rows_carried_no_quotable_sentence")
        return card
    checked = _plan_check(text, sentences[0][0], "\n".join(
        row["snippet"] for row in rows))
    if checked:
        card.trace["answer_plan"] = checked
    card.add(say(None, "explain.what_it_is"), [Row(sentences[0][0], sentences[0][1])])
    more = [(s, src) for s, src in sentences[1:3]]
    if more:
        card.add(say(None, "explain.more"), [Row(s, src) for s, src in more])
    return card.finalize()
