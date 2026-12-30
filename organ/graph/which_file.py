"""Which file is meant by "the 2025 file", "the pdf from yesterday", "the one about the boiler"?

Code only, and every choice says why. A word of the description is a clue when it fits some of the
files and not all of them: it is in the name (a slip in the spelling allowed), it is the kind of file,
it says when it was last changed, or, weakest, it is in the contents. A word that fits no file or every
file tells nothing apart. One file that fits every clue is the one; of several, the person is asked.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from typing import NamedTuple

from organ.internal import past_when
from organ.internal.timex import say_day
from organ.internal.think import _words

# what people call files by their ending: a table of formats
KINDS = {"pdf": ("pdf",), "spreadsheet": ("csv", "tsv", "xls", "xlsx", "ods"), "sheet": ("csv", "tsv", "xls", "xlsx", "ods"), "excel": ("xls", "xlsx"),
         "csv": ("csv",), "table": ("csv", "tsv", "xls", "xlsx", "ods"), "word": ("doc", "docx", "odt"), "markdown": ("md",), "text": ("txt", "md"),
         "photo": ("jpg", "jpeg", "png", "heic", "webp"), "picture": ("jpg", "jpeg", "png", "heic", "webp", "gif"), "image": ("jpg", "jpeg", "png", "heic", "webp", "gif"),
         "scan": ("pdf", "jpg", "jpeg", "png", "tif", "tiff"), "slides": ("ppt", "pptx", "odp"), "presentation": ("ppt", "pptx", "odp"),
         "json": ("json",), "xml": ("xml",), "script": ("py", "sh", "js", "ts", "rs"), "page": ("html", "htm")}
FILE = frozenset("file document doc paper attachment upload".split())      # any file at all
_GRAMMAR = frozenset("""the a an my our your this that these those it its is are was were in on of from for to with and or not no nope yes
one ones i we you he she they me us what which who when where how why did do does have has had can could would should will be been
about at by as so but if then there here please look check see open read find show tell say said called named please thanks mean meant want""".split())
_IN = frozenset("in from of on inside within per".split())
_DETERMINERS = frozenset("the a an my our your this that these those".split())
ALIKE = 0.8         # how alike two spellings of one word are
SLACK = timedelta(days=1)       # a file worked on yesterday may have been saved again since
SHOWN = 5


class Held(NamedTuple):
    name: str
    changed: datetime


class Clue(NamedTuple):
    word: str           # as it was said
    way: str            # name | kind | when | contents
    fits: frozenset     # the names of the files it fits


class Found(NamedTuple):
    files: tuple[str, ...]          # best first
    sure: bool                      # one file, and nothing said speaks against it
    why: dict[str, tuple[Clue, ...]]
    against: tuple[Clue, ...] = ()  # clues the best file does not fit
    other: tuple[str, ...] = ()     # words that fit no file: the message speaks of something else too

    @property
    def told(self) -> bool:
        """Is a file described by its name, kind or time, and not only by a word that stands in it?"""
        return any(c.way != "contents" for cs in self.why.values() for c in cs)

    @property
    def kind_only(self) -> bool:
        """"The pdfs": a kind of file, and nothing that says which."""
        return bool(self.why) and all(c.way == "kind" for cs in self.why.values() for c in cs)


def _pieces(name: str) -> list[str]:
    stem = name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return [p.lower() for p in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", stem)]


def _same(word: str, piece: str) -> bool:
    return word == piece or bool(_words(word) and _words(word) == _words(piece))


def _alike(word: str, piece: str) -> bool:
    if word.isdigit() or piece.isdigit() or min(len(word), len(piece)) < 4:     # 2024 is not 2025 misspelt
        return False
    return word[0] == piece[0] and SequenceMatcher(None, word, piece).ratio() >= ALIKE


_ORDER = {w: i for i, ws in enumerate((("first", "1", "one"), ("second", "2", "two"), ("third", "3", "three"), ("fourth", "4", "four"), ("fifth", "5", "five"))) for w in ws}


def nth(text: str, count: int) -> int | None:
    """"The second one", "2", "the last": its place in a list that was shown. None when more is said."""
    said = [w for w in re.findall(r"[^\W_]+", text.lower()) if w not in _GRAMMAR and w not in FILE] or [
        w for w in re.findall(r"[^\W_]+", text.lower()) if w == "one"][:1]
    if len(said) != 1:
        return None
    at = count - 1 if said[0] == "last" else _ORDER.get(said[0], count)
    return at if 0 <= at < count and (said[0] != "one" or text.strip(" .!").lower() == "one") else None


def _named(text: str, name: str) -> bool:
    """The whole name is said, with or without its ending."""
    leaf = name.rsplit("/", 1)[-1]
    return any(re.search(r"(?<![\w.-])%s(?![\w-])" % re.escape(x.lower()), text.lower()) for x in (leaf, leaf.rsplit(".", 1)[0]) if len(x) > 3)


def spoken(text: str, name: str) -> tuple[int, int] | None:
    """Where the name is said the way people say it: "the garden plan" is garden_plan.txt. Every word of
    it in order, and at least two: a file called notes.txt is not meant by every "notes"."""
    words = [p for p in _pieces(name) if len(p) > 1 or p.isdigit()]
    if len(words) < 2:
        return None
    found = re.search(r"(?<![\w.-])%s(?![\w-]|\.\w)" % r"[\W_]+".join(map(re.escape, words)), text, re.I)
    return found.span() if found else None


def named(text: str, names: Iterable[str]) -> str:
    """The text with a file said by its words given its whole name. As it was when two files are called so."""
    hits = {n: at for n in names if (at := spoken(text, n)) and not _named(text, n)}
    longest = max((b - a for a, b in hits.values()), default=0)
    best = [n for n, (a, b) in hits.items() if b - a == longest]
    if len(best) != 1:
        return text
    a, b = hits[best[0]]
    return text[:a] + best[0].rsplit("/", 1)[-1] + text[b:]


def changed(one: Held, now: datetime) -> str:
    """When it was last changed, in words, with the year when it is not this one."""
    return say_day(one.changed.date(), now.date()) + ("" if one.changed.year == now.year else " %d" % one.changed.year)


def mentions(text: str) -> bool:
    """Does it speak of one file, or a kind of file? "My documents" are all of them."""
    said = re.findall(r"[a-z]+", text.lower())
    return any(w in FILE or w in KINDS for w in said)


def clues(text: str, files: Sequence[Held], now: datetime, contents: Callable[[str], Iterable[str]] | None = None) -> tuple[list[Clue], list[str]]:
    """What in `text` tells these files apart, and the words that fit none. `contents(word)`: the files
    whose text has that word."""
    every, out, other = frozenset(f.name for f in files), [], []

    def add(word: str, way: str, fits: Iterable[str]) -> bool:
        kept = frozenset(fits) & every
        if kept and kept != every:
            out.append(Clue(word, way, kept))
        return bool(kept)
    when = past_when.read(text, now)
    if when:
        start, end = when
        add("when", "when", (f.name for f in files if start <= f.changed <= end + SLACK))
    said = [w for w in re.findall(r"[^\W_]+", text.lower()) if w not in _GRAMMAR and w not in FILE and w.rstrip("s") not in FILE and not (when and w in past_when.WORDS)]
    for word in dict.fromkeys(said):
        kind = KINDS.get(word) or KINDS.get(word.rstrip("s"))
        if kind and add(word, "kind", (f.name for f in files if f.name.rsplit(".", 1)[-1].lower() in kind)):
            continue
        if add(word, "name", (f.name for f in files if any(_same(word, p) for p in _pieces(f.name)))):
            continue
        if re.fullmatch(r"(?:19|20)\d\d", word) and add(word, "when", (f.name for f in files if f.changed.year == int(word))):
            continue
        # a word that stands in a file is no misspelt name: "leave" is not "lease"
        if contents is not None and add(word, "contents", contents(word)):
            continue
        if not add(word, "name", (f.name for f in files if any(_alike(word, p) for p in _pieces(f.name)))):
            other.append(word)
    return out, other


def without(text: str, found: Found) -> str:
    """The question without the words that only say in which file: "what is the deposit in the lease
    file?" is "what is the deposit?" once that file is open. As it was when the file is what it asks about."""
    told = {c.word for cs in found.why.values() for c in cs if c.way in ("name", "kind")}
    whole = [n for n in found.files if _named(text, n) and not itself(text, found)]
    if found.sure and whole:            # "what does the_file say X": it is open, so "it" says enough
        leaf = whole[0].rsplit("/", 1)[-1]
        inside = re.search(r"\s*\b(?:%s)\s+(?:(?:%s)\s+)*%s(?![\w-])" % ("|".join(sorted(_IN)), "|".join(sorted(_DETERMINERS)), re.escape(leaf)), text, re.I)
        if inside:
            rest = (text[:inside.start()] + text[inside.end():]).strip(" ,;")
            return rest if any(w.lower() not in _GRAMMAR for w in re.findall(r"[^\W_]+", rest)) else text
        return re.sub(r"(?:\b(?:%s)\s+)?(?<![\w.-])%s(?![\w-])" % ("|".join(sorted(_DETERMINERS)), re.escape(leaf)), "it", text, flags=re.I)
    timed = any(c.way == "when" for cs in found.why.values() for c in cs)
    words = [(m.start(), m.end(), m[0].lower()) for m in re.finditer(r"[^\W_](?:[\w.'-]*\w)?", text)]
    names = lambda w: w in told or w in FILE or w in KINDS or w.rstrip("s") in KINDS
    for i in range(len(words)):
        if words[i][2] not in _IN:
            continue
        j = i + 1
        while j < len(words) and (words[j][2] in _DETERMINERS or names(words[j][2])):
            j += 1
        if not any(names(w[2]) for w in words[i + 1:j]):
            continue
        if timed:           # "... we worked on yesterday"
            last = max((k for k in range(j, len(words)) if words[k][2] in past_when.WORDS), default=j - 1)
            j = max(j, last + 1)
        rest = (text[:words[i][0]].rstrip(" ,;") + text[words[j - 1][1]:]).strip(" ,;")
        return rest if any(w[2] not in _GRAMMAR for w in words[:i] + words[j:]) else text
    # "what pressure does the boiler manual file say": it is still a file, whichever
    for i in range(len(words)):
        j = i
        while j < len(words) and words[j][2] in told:
            j += 1
        if j > i and j < len(words) and words[j][2] in FILE:
            return text[:words[i][0]] + text[words[j][0]:]
    return text


def itself(text: str, found: Found) -> bool:
    """Is it the file that is asked for ("show me the file from yesterday", "which file is about the
    ferry?"), and nothing that stands in it?"""
    told = {c.word: c.way for cs in found.why.values() for c in cs}
    words = re.findall(r"[^\W_](?:[\w.'-]*\w)?", text.lower())
    file = next((i for i, w in enumerate(words) if w in FILE or w in KINDS or w.rstrip("s") in FILE or w.rstrip("s") in KINDS), None)
    if file is None:
        return False
    if "when" in told:          # "the file we worked on yesterday"
        last = max((i for i, w in enumerate(words) if w in past_when.WORDS), default=file)
        words = words[:file + 1] + words[max(file, last) + 1:]
    which = file > 0 and words[file - 1] in ("which", "what")
    return all(w in _GRAMMAR or w in FILE or w in KINDS or w.rstrip("s") in KINDS or w in past_when.WORDS
               or (w in told and (told[w] != "contents" or which)) for w in words) and not (words[0] == "what" and file != 1)


def settle(strong: Sequence[bool], rows: Sequence[Sequence[bool]]) -> int | None:
    """The one file to take without asking, or None. `rows`: for each file, which clues fit. It fits every
    strong clue (every clue, when none is strong) and scores above all others. proofs/RebarWhichFile.lean."""
    scores = [(sum(s and f for s, f in zip(strong, row)), sum(row)) for row in rows]
    for i, row in enumerate(rows):
        fits = all(f for s, f in zip(strong, row) if s) and (any(strong) or all(row))
        if fits and all(j == i or scores[i] > other for j, other in enumerate(scores)):
            return i
    return None


def find(text: str, files: Sequence[Held], now: datetime, contents: Callable[[str], Iterable[str]] | None = None) -> Found:
    whole = [f.name for f in files if _named(text, f.name)]
    if whole:           # the longest name said: "fees_2025.txt" is not "fees"
        whole.sort(key=len, reverse=True)
        best = [n for n in whole if not any(n.rsplit(".", 1)[0] != o.rsplit(".", 1)[0] and n.rsplit(".", 1)[0] in o for o in whole)]
        return Found(tuple(best), len(best) == 1, {n: (Clue(n, "name", frozenset(best)),) for n in best})
    told, other = clues(text, files, now, contents)
    strong = [c for c in told if c.way != "contents"]
    if not told:
        return Found((), False, {}, other=tuple(other))
    changed = {f.name: f.changed for f in files}

    def rank(name: str) -> tuple:
        return (sum(name in c.fits for c in strong), sum(name in c.fits for c in told), changed[name])
    names = sorted((n for n in changed if any(n in c.fits for c in told)), key=rank, reverse=True)
    # the strong clues decide; the contents only between files that fit those equally
    best = [n for n in names if rank(n)[:2] == rank(names[0])[:2]]
    against = tuple(c for c in told if names[0] not in c.fits)
    every = list(changed)
    taken = settle([c.way != "contents" for c in told], [[n in c.fits for c in told] for n in every])
    sure = taken is not None
    if sure:
        best = [every[taken]]
    shown = best if sure else [n for n in names if rank(n)[0]] or names     # a word inside it alone puts no file beside these
    return Found(tuple(shown[:SHOWN]), sure, {n: tuple(c for c in told if n in c.fits) for n in shown[:SHOWN]}, against, tuple(other))
