"""Nothing is said that cannot be traced: every reply is cut into pieces, and each piece is one of
  fixed   a whole piece of the program's own wording (core_py/locales)
  read    words read this turn, in a row: the user's own, a record's field, a page, a document
  worked  a number code worked out from numbers it read (the sum is done again here)
  glue    spaces, punctuation and list marks

`split` looks for such a cut. `valid` checks one, and is the Python twin of `valid` in
proofs/RebarAttest.lean, where it is proven that a reply it accepts holds nothing else. Python also
refuses an arithmetic equation whose sides do not agree (`equations_ok`) and a rendered line that
was only approximated by read pieces (`near_lines_ok`). `split` is not trusted: whatever it gets
wrong can only refuse a reply.

This says where words come from. It does not say that a page is right or that a quote answers the
question: those are measured.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from typing import Any, NamedTuple

GLUE = frozenset(" \n\t.,:;!?—–-…\"'“”‘’()[]*`_|/#•=+<>×÷")
OWN = ("asked", "record")   # the user's own words, said or saved, may be repeated in any piece
PARTS = ".;!?\n|"          # marks that end a sentence, a line or a cell
JOINS = " '’`*_-"          # marks that end nothing
OPS = ("+", "-", "*", "/")
ROW = 4                     # words in a row that a piece of a longer text needs


class Unattested(Exception):
    """A reply holds words that nothing accounts for."""


class Piece(NamedTuple):
    kind: str               # fixed | read | raised (read, its first letter made a capital) | worked | glue
    ref: int                # which wording, source or sum; for glue, 0
    start: int
    length: int


class Read(NamedTuple):
    kind: str               # asked | record | page | search | document | clock | table | tool
    text: str
    row: int = 0            # the record it is a field of; 0 when it is not one


class Sum(NamedTuple):
    """`shown` is what `parts` come to. "work": numbers and + - * / in reverse Polish order.
    "count": how many parts there are. Every number in it was read."""
    op: str
    parts: tuple[str, ...]
    shown: str


@dataclass
class Ledger:
    reads: list[Read] = field(default_factory=list)
    works: list[tuple[str, ...]] = field(default_factory=list)      # worked out, not shown yet
    counts: list[tuple[str, ...]] = field(default_factory=list)
    sums: list[Sum] = field(default_factory=list)                   # shown in the reply
    known: set = field(default_factory=set)
    rows: dict = field(default_factory=dict)                        # a record's fields -> its number
    lines: list[str] = field(default_factory=list)                  # worded lines rendered this turn


_LEDGER: ContextVar[Ledger | None] = ContextVar("attest", default=None)
_STATIC: list[str] = []             # fixed lines rendered before a turn (module constants)


def start() -> Any:
    return _LEDGER.set(Ledger())


def stop(token: Any) -> None:
    _LEDGER.reset(token)


def ledger() -> Ledger | None:
    return _LEDGER.get()


def note_line(text: str) -> None:
    """A worded line the program rendered, exactly as its slots filled it."""
    book = _LEDGER.get()
    if book is not None and text and text not in book.lines:
        book.lines.append(text)


def note_static(text: str) -> None:
    """A fixed line rendered without slots before any turn started."""
    if text and text not in _STATIC:
        _STATIC.append(text)


def read(kind: str, what: Any) -> Any:
    """Note that this was read, field by field; hands it back so that a call can be wrapped."""
    book = _LEDGER.get()
    if book is not None:
        if kind == "record" and isinstance(what, (list, tuple)):
            for one in what:
                _note(book, kind, one, _row(book, one))
        else:
            _note(book, kind, what, _row(book, what) if kind == "record" else 0)
    return what


KEPT_FOR_US = {"owner", "tenant", "created", "updated", "acl", "space", "source", "ts", "valid_from", "stated_since"}


def _row(book: Ledger, one: Any) -> int:
    return book.rows.setdefault(repr(one), len(book.rows) + 1) if isinstance(one, dict) else 0


def _note(book: Ledger, kind: str, what: Any, at: int) -> None:
    if at:      # what the store writes for itself is not something to say
        what = {k: v for k, v in what.items() if k not in KEPT_FOR_US and not str(k).startswith("_")}
    for text in _texts(what):
        if text.strip() and (kind, text, at) not in book.known:
            book.known.add((kind, text, at))
            book.reads.append(Read(kind, text, at))


def _texts(what: Any) -> Iterator[str]:
    if isinstance(what, str):
        yield what
    elif isinstance(what, bool) or what is None:
        return
    elif isinstance(what, (int, float)):
        yield from dict.fromkeys((str(what), "%g" % what, "%.2f" % what, f"{what:,}"))
    elif isinstance(what, dict):
        for v in what.values():
            yield from _texts(v)
    elif isinstance(what, (list, tuple)):
        for v in what:
            yield from _texts(v)


def _keep(book: Ledger, one: Read) -> None:
    if tuple(one) not in book.known:
        book.known.add(tuple(one))
        book.reads.append(one)


def spelled(value: Fraction | int | float) -> str:
    """A number as the ledger holds it: the spelling it was read in, if it was read."""
    exact = Fraction(repr(value)) if isinstance(value, float) else Fraction(value)
    book, places = _LEDGER.get(), 0
    while (exact * 10 ** places).denominator != 1:
        places += 1
        if places > 30:
            return ""                   # not a decimal: it was not read as one
    text = f"{abs(exact):.{places}f}" if places == 0 else f"{abs(int(exact * 10 ** places)):0{places + 1}d}"
    if places:
        text = text[:-places] + "." + text[-places:]
    whole, dot, rest = text.partition(".")
    forms = [w + dot + rest + more for w in (whole, f"{int(whole):,}")
             for more in (("", "0", "00") if dot else ("", ".0", ".00"))]
    return next((f for f in forms if book and any(_holds(r.text, f) for r in book.reads)), text)


def steps_to(value: Fraction) -> tuple[str, ...]:
    """How a figure was come by: read as it is, or by the steps of an earlier sum."""
    text, book = spelled(value), _LEDGER.get()
    if text and value >= 0:
        work((text,))           # shown again in another spelling: 1,200 as 1200
    if book is not None and not (text and _accounted(text, book)):
        for steps in book.works:
            if outcome(steps) == value:
                return steps
    return (text,) if text and value >= 0 else ()


def work(parts: Any) -> None:
    """A figure was worked out, by these steps (see Sum). Its wording comes later."""
    book, parts = _LEDGER.get(), tuple(parts)
    if book is not None and parts not in book.works:
        book.works.append(parts)


def expression(text: str) -> None:
    """The steps of a plain sum, e.g. "(1200) * (1 - 15/100)". Its numbers must have been read; only
    the 1 and the 100 of a percentage are the formula's own."""
    if _LEDGER.get() is None:
        return

    def steps(node: ast.AST) -> tuple[str, ...]:
        if isinstance(node, ast.Constant):
            held = spelled(node.value)
            return (read("table", held),) if held in ("1", "100") else steps_to(Fraction(str(node.value)))
        if isinstance(node, ast.UnaryOp):
            inner = steps(node.operand)
            out = (read("table", "0"), *inner, "-") if inner and isinstance(node.op, ast.USub) else inner
        elif isinstance(node, ast.BinOp):
            left, right = steps(node.left), steps(node.right)
            sign = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(type(node.op))
            if not left or not right:
                return ()
            if sign:
                out = (*left, *right, sign)
            elif isinstance(node.op, ast.Pow) and (outcome(right) or 0) >= 1 and outcome(right).denominator == 1:
                out = left + (*left, "*") * (int(outcome(right)) - 1)
            else:
                return ()
        else:
            return ()
        if out:
            work(out)
        return out
    steps(ast.parse(text.strip(), mode="eval").body)


def total(values: Any, times: str = "", over: str = "") -> None:
    held = [spelled(v) for v in values]
    if held:
        steps = [held[0], *(x for v in held[1:] for x in (v, "+"))]
        work([*steps, *((read("table", times), "*") if times else ()), *((over, "/") if over else ())])


def average(values: Any) -> None:
    many = len(values)
    total(values, over=read("table", str(many)) if many else "")


def counted(things: Any) -> None:
    book = _LEDGER.get()
    if book is not None:
        book.counts.append(tuple(str(x) for x in things))


def packed() -> dict[str, Any]:
    """The ledger of a call in another process, as plain data."""
    book = _LEDGER.get()
    return {"reads": [list(r) for r in book.reads], "works": [list(x) for x in book.works],
            "counts": [list(x) for x in book.counts], "lines": list(book.lines)} if book else {}


def unpack(data: dict[str, Any] | None) -> None:
    """Add what a call in another process read and worked out. Its numbers are spelled again, as
    this turn read them."""
    book = _LEDGER.get()
    if not data or book is None:
        return
    rows: dict[int, int] = {}
    for kind, text, at in data["reads"]:
        if at and at not in rows:
            rows[at] = book.rows.setdefault(("sent", repr([r for r in data["reads"] if r[2] == at])), len(book.rows) + 1)
        _note(book, kind, text, 0) if not at else _keep(book, Read(kind, text, rows[at]))

    def again(part: str) -> str:
        held = number(part)
        return part if part in OPS or held is None or _accounted(part, book) else spelled(Fraction(held[0], 10 ** held[1]))
    for steps in data["works"]:
        work([again(x) for x in steps])
    for things in data["counts"]:
        counted(again(x) for x in things)
    for line in data.get("lines", ()):
        note_line(line)


# ---- the checker (twin of the Lean one)

def number(text: str) -> tuple[int, int] | None:
    """'1,200.50' -> (120050, 2), which is 120050 / 10^2."""
    digits = text.replace(",", "")
    whole, dot, rest = digits.partition(".")
    if not whole or (dot and not rest) or not all(c in "0123456789" for c in whole + rest):
        return None
    return int(whole + rest), len(rest)


def comes_to(s: Sum) -> bool:
    """Does the sum come to what is shown, to the last place shown?"""
    shown = number(s.shown)
    if shown is None:
        return False
    if s.op == "count":
        return shown == (len(s.parts), 0)
    got = outcome(s.parts)
    return got is not None and abs(2 * (got * 10 ** shown[1] - shown[0])) <= 1


def outcome(parts: tuple[str, ...]) -> Fraction | None:
    held: list[Fraction] = []
    for x in parts:
        if x in OPS:
            if len(held) < 2:
                return None
            b, a = held.pop(), held.pop()
            if x == "/" and not b:
                return None
            held.append(a + b if x == "+" else a - b if x == "-" else a * b if x == "*" else a / b)
        else:
            n = number(x)
            if n is None:
                return None
            held.append(Fraction(n[0], 10 ** n[1]))
    return held[0] if len(held) == 1 else None


def _raise(text: str) -> str:
    return (text[0].upper() if "a" <= text[0] <= "z" else text[0]) + text[1:]


def row(text: str) -> int:
    return len(text.split(" "))


def _in_word(c: str) -> bool:
    return c.isalnum() if c.isascii() else c not in GLUE


def _edge(text: str, at: int) -> bool:
    """Is `at` between two words, not inside one?"""
    return not (0 < at < len(text) and _in_word(text[at - 1]) and _in_word(text[at]))


def valid(pieces: list[Piece], reply: str, wording: list[str], book: Ledger) -> bool:
    said = []
    for p in pieces:
        if p.kind == "glue":
            text = reply[p.start:p.start + p.length]
            if not all(c in GLUE for c in text):
                return False
        elif p.kind == "fixed":
            if not 0 <= p.ref < len(wording):
                return False
            text = wording[p.ref]
        elif p.kind == "worked":
            if not (0 <= p.ref < len(book.sums) and comes_to(book.sums[p.ref])
                    and all(x in OPS or _accounted(x, book) for x in book.sums[p.ref].parts)):
                return False
            text = book.sums[p.ref].shown
        elif p.kind in ("read", "raised"):
            if not 0 <= p.ref < len(book.reads):
                return False
            source = book.reads[p.ref]
            end = p.start + p.length
            if not (p.start >= 0 and p.length > 0 and end <= len(source.text)
                    and _edge(source.text, p.start) and _edge(source.text, end)):
                return False
            text = source.text[p.start:end]
            if p.kind == "raised":
                text = _raise(text)
            if not (source.kind in OWN or p.length == len(source.text) or row(text) >= ROW):
                return False
        else:
            return False
        said.append(text)
    return ("".join(said) == reply and unstitched(pieces, reply, book)
            and bound(pieces, reply, book) and equations_ok(reply))


_ARITH = frozenset("0123456789.,+-*/%()$€£×÷^ ")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _shown_number(text: str) -> Fraction | None:
    text = text.strip().strip(".,; ").replace(",", "").replace("$", "").replace("€", "").replace("£", "")
    text = text[:-1] if text.endswith("%") else text
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text):
        return None
    return Fraction(text)


def _places(text: str) -> int:
    text = text.strip().strip(".,; ").replace(",", "").replace("$", "").replace("€", "").replace("£", "")
    text = text[:-1] if text.endswith("%") else text
    return len(text.split(".", 1)[1]) if "." in text else 0


def _evaluate(node: ast.AST) -> Fraction | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand)
        return value if value is None or isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
        a, b = _evaluate(node.left), _evaluate(node.right)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return None if b == 0 else a / b
        return a ** int(b) if b.denominator == 1 and -1000 <= int(b) <= 1000 else None
    return None


def _one_equation(left: str, right: str) -> bool:
    """Whether a shown arithmetic equation holds; an unparsed one is not ours to judge."""
    if _ISO_DATE.search(left) or _ISO_DATE.search(right):
        return True
    left = (left.replace("×", "*").replace("÷", "/").replace(",", "")
            .replace("$", "").replace("€", "").replace("£", ""))
    left = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", left).strip()
    if not left:
        return True
    shown = _shown_number(right)
    if shown is None:
        return True
    try:
        got = _evaluate(ast.parse(left, mode="eval").body)
    except SyntaxError:
        return True
    if got is None:
        return True
    places = _places(right)
    return abs(got - shown) <= Fraction(1, 2 * 10 ** places) + Fraction(1, 10 ** 12)


def equations_ok(reply: str) -> bool:
    """Every arithmetic equation shown in the reply must come to what it says."""
    for at, char in enumerate(reply):
        if char != "=" or (at and reply[at - 1] in "=<>!") or reply[at + 1:at + 2] == "=":
            continue
        j = at
        while j > 0 and reply[j - 1] in _ARITH:
            j -= 1
        k = at + 1
        while k < len(reply) and reply[k] in _ARITH:
            k += 1
        left = reply[j:at].strip()
        while (cut := left.rfind(". ")) >= 0:
            left = left[cut + 2:].strip()
        while left.startswith(("**", "--", "$$")) or left.startswith(("+", "-")):
            if left.startswith(("$$", "**")):
                left = left[2:].strip()
            else:
                break
        right = reply[at + 1:k].strip()
        if left and right and any(c.isdigit() for c in left):
            if not _one_equation(left, right):
                return False
    return True


def bound(pieces: list[Piece], reply: str, book: Ledger) -> bool:
    """Two fields side by side ("lunch, 14") are fields of one record. Fixed wording, a figure that
    was worked out or the end of a sentence or line comes between those of different ones."""
    last = 0
    for p in pieces:
        if p.kind in ("read", "raised"):
            at = book.reads[p.ref].row
            if at and last and at != last:
                return False
            last = at or last
        elif p.kind != "glue" or any(c in PARTS for c in reply[p.start:p.start + p.length]):
            last = 0
    return True


def _part(p: Piece, book: Ledger) -> bool:
    """A stretch out of a longer text, not all of it."""
    return not (p.start == 0 and p.length == len(book.reads[p.ref].text))


def unstitched(pieces: list[Piece], reply: str, book: Ledger) -> bool:
    """No two parts of what was read stand side by side with nothing that ends the first: "I am" and
    "allergic" out of "I am not allergic" would be a new sentence."""
    after = False
    for p in pieces:
        if p.kind in ("read", "raised"):
            if _part(p, book):
                if after:
                    return False
                after = True
        elif not (p.kind == "glue" and all(c in JOINS for c in reply[p.start:p.start + p.length])):
            after = False
    return True


def _accounted(part: str, book: Ledger) -> bool:
    """A number in a sum stands in something that was read."""
    return any(_holds(r.text, part) for r in book.reads)


def _holds(text: str, part: str) -> bool:
    if not part:
        return False
    at = text.find(part)
    while at >= 0:
        if _edge(text, at) and _edge(text, at + len(part)):
            return True
        at = text.find(part, at + 1)
    return False


# ---- the search (not trusted)

_FIGURE = re.compile(r"\d[\d,]*(?:\.\d+)?(?<!,)")


@lru_cache(maxsize=4)
def wording(lang: str | None = None) -> tuple[str, ...]:
    """Every whole piece of the program's own messages, between their slots."""
    from core_py import voice_lines
    out: dict[str, None] = {}

    def walk(x: Any) -> None:
        if isinstance(x, str):
            for part in re.split(r"\{[^{}]*\}", x):
                part = part.strip()
                if part and not all(c in GLUE for c in part):
                    out[part] = out[part[0].upper() + part[1:]] = None
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(voice_lines.catalog(lang)["messages"])
    return tuple(out)


def fixed_lines(book: Ledger, lang: str | None = None) -> list[str]:
    """Whole lines that may be said: static fixed text and this turn's rendered say() lines
    whose fixed words and values are each accounted for by the catalog, reads and sums."""
    base = wording(lang)
    out: list[str] = []
    for line in [*_STATIC, *book.lines]:
        if line in out:
            continue
        pieces, _ = split(line, base, book)
        if pieces and valid(pieces, line, list(base), book):
            out.append(line)
    return out


_WORD = re.compile(r"\w+", re.UNICODE)


def _close_words(a: tuple[str, ...], b: tuple[str, ...], limit: int = 2) -> bool:
    """Whether two word lists differ by at most `limit` insertions, deletions or replacements."""
    if abs(len(a) - len(b)) > limit:
        return False
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1] <= limit


def near_lines_ok(reply: str, book: Ledger) -> bool:
    """A rendered line is either said whole or not approximated by separate read pieces.

    Exact rendered lines are allowed (including another line that shares most of its words);
    a window of words within two edits of a rendered line that is not itself a rendered line
    is a changed sentence and is refused.
    """
    known: list[tuple[str, ...]] = []
    for line in [*_STATIC, *book.lines]:
        words = tuple(_WORD.findall(line))
        if len(words) >= 4 and words not in known:
            known.append(words)
    if not known:
        return True
    said = tuple(_WORD.findall(reply))
    exact_spans: list[tuple[int, int]] = []
    for line in known:
        for at in range(len(said) - len(line) + 1):
            if said[at:at + len(line)] == line:
                exact_spans.append((at, at + len(line)))

    def in_exact(at: int, end: int) -> bool:
        return any(at < stop and start < end for start, stop in exact_spans)

    for line in known:
        size = len(line)
        widths = range(max(1, size - 2), size + 3)
        for width in widths:
            for at in range(len(said) - width + 1):
                if in_exact(at, at + width):
                    continue
                window = said[at:at + width]
                if _close_words(line, window):
                    return False
    return True


def split(reply: str, words: tuple[str, ...], book: Ledger) -> tuple[list[Piece], int]:
    """A cut of the reply, and how far it got: all the way, or where the first word nobody
    accounts for begins."""
    by_first: dict[str, list[int]] = {}
    for i, w in enumerate(words):
        by_first.setdefault(w[0], []).append(i)
    counts = [Sum("count", c, str(len(c))) for c in book.counts]
    first = (0, False, 0)           # a place, whether a quoted stretch just ended, whose record is being told
    back: dict[tuple[int, bool, int], tuple[tuple[int, bool, int], Piece]] = {first: (first, Piece("glue", 0, 0, 0))}
    todo, far, last = [first], 0, None
    while todo:
        here = todo.pop()
        at, after, whose = here
        far = max(far, at)
        if at == len(reply):
            last = here
            break
        nexts: list[tuple[int, Piece]] = []
        if reply[at] in GLUE:
            nexts.append((at + 1, Piece("glue", 0, at, 1)))
        for i in by_first.get(reply[at], ()):
            if reply.startswith(words[i], at) and _edge(reply, at + len(words[i])):
                nexts.append((at + len(words[i]), Piece("fixed", i, 0, len(words[i]))))
        figure = _FIGURE.match(reply, at) if _edge(reply, at) else None
        if figure:
            made = next((x for x in [*(Sum("work", w, figure.group()) for w in book.works), *counts]
                         if x.shown == figure.group() and comes_to(x)), None)
            if made:
                if made not in book.sums:
                    book.sums.append(made)
                nexts.append((figure.end(), Piece("worked", book.sums.index(made), 0, len(figure.group()))))
        for i, source in enumerate(book.reads):
            if reply.startswith(source.text, at):
                nexts.append((at + len(source.text), Piece("read", i, 0, len(source.text))))
        if _edge(reply, at) and _in_word(reply[at]):
            for i, source in enumerate(book.reads):
                nexts += _longest(reply, at, i, source)
                if "A" <= reply[at] <= "Z":
                    lowered = reply[:at] + reply[at].lower() + reply[at + 1:]
                    nexts += [(e, x._replace(kind="raised")) for e, x in _longest(lowered, at, i, source)]
        for end, piece in sorted(nexts, key=lambda n: n[0]):
            quoted = piece.kind in ("read", "raised")
            part = quoted and _part(piece, book)
            if part and after:
                continue
            at_row = book.reads[piece.ref].row if quoted else 0
            if at_row and whose and at_row != whose:
                continue
            told = (at_row or whose) if quoted else whose if piece.kind == "glue" and reply[piece.start] not in PARTS else 0
            there = (end, part or (after and (quoted or (piece.kind == "glue" and reply[piece.start] in JOINS))), told)
            if there not in back:
                back[there] = (here, piece)
                todo.append(there)
    if last is None:
        return [], far
    out: list[Piece] = []
    while last != first:
        last, piece = back[last]
        out.append(piece)
    return out[::-1], len(reply)


def _longest(reply: str, at: int, i: int, source: Read) -> list[tuple[int, Piece]]:
    first = re.compile(r"\w+").match(reply, at)
    word = first.group() if first else reply[at]
    best: tuple[int, int] | None = None
    seek = source.text.find(word)
    while seek >= 0:
        n = 0
        while at + n < len(reply) and seek + n < len(source.text) and reply[at + n] == source.text[seek + n]:
            n += 1
        while n and not (_edge(reply, at + n) and _edge(source.text, seek + n)):
            n -= 1
        if n and _edge(source.text, seek) and (best is None or n > best[1]):
            best = (seek, n)
        seek = source.text.find(word, seek + 1)
    if best is None:
        return []
    start, n = best
    text = source.text[start:start + n]
    ends = [n] if source.kind not in OWN else [m.end() for m in re.finditer(r"\w+", text)] + [n]
    return [(at + e, Piece("read", i, start, e)) for e in dict.fromkeys(ends)
            if _edge(source.text, start + e) and (source.kind in OWN or e == len(source.text) or row(text[:e]) >= ROW)]


def check(reply: str, book: Ledger | None = None) -> list[Piece]:
    """The pieces of a reply that may be sent; raises with the first words nobody accounts for."""
    book = book or _LEDGER.get()
    if book is None:
        raise Unattested("nothing was read: this reply was written outside the loop")
    words = fixed_lines(book)
    pieces, far = split(reply, words, book)
    if not valid(pieces, reply, words, book):
        if not equations_ok(reply):
            raise Unattested("an equation shown does not come to what it says")
        raise Unattested("nothing accounts for %r" % reply[far:far + 60])
    if not near_lines_ok(reply, book):
        raise Unattested("a rendered line was changed")
    return pieces
