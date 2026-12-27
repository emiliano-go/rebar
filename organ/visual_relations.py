"""Where things are in a picture: "what is left of X", "is A inside B".

The geometry is `organ.graph.spatial.holds` over boxes: object boxes from the
registered detector (`organ.visual_boxes`) and OCR word and line boxes. All
wording, both the phrases that are read and the sentences that are said, is in
``core_py/locales``. A name that is not located is reported as not detected,
never as absent.
"""
from __future__ import annotations

import io
import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core_py import voice_lines
from organ.graph.spatial import holds
from organ.visual_boxes import Box, registered_detector
from organ.visual_core import ImagePayload, OcrLine, OcrResult, VisualAnswer
from organ.visual_layout import analyze_layout

_LOG = logging.getLogger(__name__)

RELATIONS = ("left_of", "right_of", "above", "below", "inside")
#: Longest name, in words, on either side of the relation.
MAX_NAME_WORDS = 5
#: Most things named in one list reply.
MAX_LISTED = 5
#: A title starts within this fraction of the picture height.
TITLE_BAND = 0.15


@dataclass(frozen=True)
class Query:
    """A parsed relation question. `subject` is "" when any thing will do."""

    relation: str
    subject: str
    reference: str
    lang: str
    yes_no: bool
    subject_is_text: bool
    reference_is_text: bool
    determined: bool


@dataclass(frozen=True)
class Item:
    """One located thing: an object or a piece of text, in upright image pixels."""

    name: str
    box: Tuple[float, float, float, float]
    source: str
    detail: str
    is_text: bool


# --- reading the question ------------------------------------------------------

def _fold(text: str) -> str:
    """Lower case, no accents: typed questions often leave them out."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower())
                   if not unicodedata.combining(c))


def _vocabulary(lang: str) -> Dict[str, Dict[str, List[str]]]:
    """What is read, not said: relation phrases, word classes, object names."""
    return voice_lines.catalog(lang)["spatial"]


def _words(lang: str, key: str) -> List[str]:
    return [_fold(w) for w in _vocabulary(lang)["words"][key]]


def _find_cue(text: str, lang: str) -> Optional[Tuple[str, int, int]]:
    """(relation, start, end) of the longest relation phrase in `text`."""
    cues = sorted(((_fold(cue), rel) for rel in RELATIONS
                   for cue in _vocabulary(lang)["cue"][rel]),
                  key=lambda c: -len(c[0]))
    for cue, rel in cues:
        m = re.search(r"(?<!\w)%s(?!\w)" % re.escape(cue), text)
        if m:
            return rel, m.start(), m.end()
    return None


def _strip_edges(tokens: List[str], drop: set) -> List[str]:
    while tokens and tokens[0] in drop:
        tokens = tokens[1:]
    while tokens and tokens[-1] in drop:
        tokens = tokens[:-1]
    return tokens


def parse_question(question: str) -> Optional[Query]:
    """The relation question in `question`, in whichever catalog language it is."""
    for lang in voice_lines.languages():
        query = _parse(question, lang)
        if query is not None:
            return query
    return None


def _parse(question: str, lang: str) -> Optional[Query]:
    quoted = [_fold(q) for q in re.findall(r"[\"“«']([^\"”»']{1,60})[\"”»'](?!\w)", question)]
    text = " ".join(re.sub(r"[¿?¡!.,;:\"“”«»()]|(?<!\w)'|'(?!\w)", " ", _fold(question)).split())
    found = _find_cue(text, lang)
    if found is None:
        return None
    rel, start, end = found
    for suffix in _words(lang, "suffix"):
        if text.endswith(" " + suffix) and len(text) - len(suffix) > end:
            text = text[:-len(suffix)].rstrip()
    head, tail = text[:start].split(), text[end:].split()
    if not tail or (head and head[0] in _words(lang, "quantity")):
        return None

    wh = set(_words(lang, "wh"))
    whether = set(_words(lang, "whether"))
    filler = set(_words(lang, "filler"))
    article = set(_words(lang, "article"))
    generic = set(_words(lang, "generic"))
    textish = set(_words(lang, "text"))
    asks_wh = any(t in wh for t in head[:3])
    if not (asks_wh or (head and head[0] in whether) or question.strip().endswith("?")):
        return None

    determined = (tail[0] in article
                  or text[start:end].split()[-1] in _words(lang, "contracted"))
    reference = _strip_edges(tail, article | filler)
    reference_is_text = bool(quoted) and any(q in " ".join(tail) for q in quoted)
    if len(reference) > 1 and any(t in textish for t in (reference[0], reference[-1])):
        reference = _strip_edges(reference, textish | article)
        reference_is_text = True

    subject = _strip_edges(head, wh | whether | filler | article)
    subject_is_text = any(t in textish for t in subject)
    subject = _strip_edges(subject, generic | textish | article | filler)
    if any(t in whether for t in subject):
        return None  # "what colour is the cup left of X" asks about the cup

    if not reference or reference[0] in _words(lang, "picture"):
        return None
    if re.match(r"[\W_]*\d", reference[0]) or reference[0][0] in "$€£":
        return None
    if len(reference) > MAX_NAME_WORDS or len(subject) > MAX_NAME_WORDS - 1:
        return None
    yes_no = bool(subject) and not asks_wh
    return Query(rel, " ".join(subject), " ".join(reference), lang, yes_no,
                 subject_is_text, reference_is_text, determined)


# --- names ----------------------------------------------------------------------

def _forms(name: str) -> List[str]:
    """A name and its likely singulars."""
    out = [name]
    if name.endswith("es"):
        out.append(name[:-2])
    if name.endswith("s"):
        out.append(name[:-1])
    return out


def _known_labels(name: str, lang: str, aliases: Dict[str, str]) -> set:
    """The detector labels a typed name can mean."""
    forms = set(_forms(name))
    folded = {_fold(k): _fold(v) for k, v in aliases.items()}
    out = {folded[f] for f in forms if f in folded}
    for label, words in _vocabulary(lang)["labels"].items():
        if forms & {_fold(w) for w in words}:
            out.add(label)
    return out


def _matches_label(label: str, name: str, lang: str, aliases: Dict[str, str]) -> bool:
    label = _fold(label)
    return label in _forms(name) or label in _known_labels(name, lang, aliases)


def _shortened(name: str, lang: str) -> List[Tuple[str, str]]:
    """(head noun phrase, dropped words): "red mug" -> "mug", "taza roja" -> "taza"."""
    words = name.split()
    head_last = _words(lang, "head") == ["last"]
    return [(" ".join(words[n:] if head_last else words[:-n]),
             " ".join(words[:n] if head_last else words[-n:]))
            for n in range(1, len(words))]


def _means_class(name: str, lang: str, aliases: Dict[str, str]) -> bool:
    """Whether the name, or its head noun, is a thing the detector has a class for."""
    return any(_known_labels(n, lang, aliases)
               for n in [name] + [head for head, _ in _shortened(name, lang)])


# --- boxes ------------------------------------------------------------------------

def _orientation(data: bytes) -> Tuple[int, int, int]:
    """(EXIF orientation, stored width, stored height)."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return int(im.getexif().get(274, 1)), im.width, im.height


def upright(box: Sequence[float], orientation: int, width: int,
            height: int) -> Tuple[float, float, float, float]:
    """A stored-grid box as the picture is shown (EXIF orientations 1 to 8)."""
    def point(x: float, y: float) -> Tuple[float, float]:
        return {2: (width - x, y), 3: (width - x, height - y), 4: (x, height - y),
                5: (y, x), 6: (height - y, x), 7: (height - y, width - x),
                8: (y, width - x)}.get(orientation, (x, y))

    (ax, ay), (bx, by) = point(box[0], box[1]), point(box[2], box[3])
    return (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))


class _Page:
    """The boxes of one picture."""

    def __init__(self, image: ImagePayload, ocr: OcrResult) -> None:
        self.frame = _orientation(image.data)
        self.ocr = ocr

    def box(self, xyxy: Sequence[float]) -> Tuple[float, float, float, float]:
        return upright(xyxy, *self.frame)

    def ocr_item(self, text: str, boxes: Sequence[Sequence[int]], line: int) -> Optional[Item]:
        """One text item from OCR (left, top, width, height) boxes, or None if empty."""
        scale = self.ocr.scale
        x0 = min(b[0] for b in boxes) / scale
        y0 = min(b[1] for b in boxes) / scale
        x1 = max(b[0] + b[2] for b in boxes) / scale
        y1 = max(b[1] + b[3] for b in boxes) / scale
        if x1 <= x0 or y1 <= y0:
            return None
        return Item(text, self.box((x0, y0, x1, y1)), "image:ocr:L%d" % line, text, True)

    def _line_words(self, line: OcrLine) -> list:
        return [w for w in self.ocr.words if w.line_index == line.line_index]

    def find_text(self, name: str) -> List[Item]:
        """Every place the words of `name` are written, in order, on one line."""
        wanted = [t for t in re.split(r"\W+", name) if t]
        out: List[Item] = []
        for line in self.ocr.lines:
            words = self._line_words(line)
            keys = ["".join(re.split(r"\W+", _fold(w.text))) for w in words]
            i = 0
            while wanted and i + len(wanted) <= len(words):
                if keys[i:i + len(wanted)] == wanted:
                    hit = words[i:i + len(wanted)]
                    item = self.ocr_item(" ".join(w.text for w in hit),
                                         [w.bbox for w in hit], line.line_index)
                    if item is not None:
                        out.append(item)
                    i += len(wanted)
                else:
                    i += 1
        return out

    def title(self, image: ImagePayload) -> Optional[Item]:
        """The topmost block, if it is short, not tabular and near the top."""
        height = image.height * self.ocr.scale
        layout = analyze_layout(self.ocr, page_height=int(height))
        for block in sorted(layout.blocks, key=lambda b: b.y0)[:1]:
            if (block.kind in ("title", "section", "text") and len(block.lines) <= 2
                    and block.y0 <= TITLE_BAND * height):
                return self.ocr_item(block.text, [ln.bbox for ln in block.lines],
                                     block.lines[0].line_index)
        return None

    def writes_any(self, names: Sequence[str], skip: set) -> bool:
        """Whether any content word of the names is written in the picture."""
        written = set(re.split(r"\W+", _fold(self.ocr.full_text)))
        return any(w in written for name in names for w in name.split()
                   if len(w) > 2 and w not in skip)

    def text_items(self, without: Sequence[Item]) -> List[Item]:
        """OCR lines, cut around the words that are the reference itself."""
        out: List[Item] = []
        for line in self.ocr.lines:
            runs: List[list] = [[]]
            for word in self._line_words(line):
                item = self.ocr_item(word.text, [word.bbox], line.line_index)
                if item is not None and any(holds("inside", item.box, r.box)
                                            or item.box == r.box for r in without):
                    runs.append([])
                else:
                    runs[-1].append(word)
            for run in filter(None, runs):
                item = self.ocr_item(" ".join(w.text for w in run),
                                     [w.bbox for w in run], line.line_index)
                if item is not None:
                    out.append(item)
        return out


# --- answering ----------------------------------------------------------------------

def _rank(relation: str, item: Item, ref: Item) -> Tuple[bool, float]:
    """In line with the reference first, then nearest."""
    a, b = item.box, ref.box
    cross = 1 if relation in ("left_of", "right_of") else 0
    aligned = min(a[cross + 2], b[cross + 2]) > max(a[cross], b[cross])
    dx = (a[0] + a[2] - b[0] - b[2]) / 2.0
    dy = (a[1] + a[3] - b[1] - b[3]) / 2.0
    return (not aligned, dx * dx + dy * dy)


class _Reply:
    def __init__(self, query: Query, matched_records: list) -> None:
        self.q = query
        self.records = matched_records
        self.notes: List[str] = []

    def say(self, key: str, **slots: Any) -> str:
        return voice_lines.say(None, key, lang=self.q.lang, **slots)

    def name(self, item_or_word: Any) -> str:
        """A located thing by what was detected, or an asked word as typed."""
        if isinstance(item_or_word, Item):
            if item_or_word.is_text:
                return self.say("spatial.name.text", name=item_or_word.name)
            words = _vocabulary(self.q.lang)["labels"].get(_fold(item_or_word.name))
            return self.say("spatial.name.object",
                            name=words[0] if words else item_or_word.name)
        return self.say("spatial.name.asked", name=item_or_word)

    def done(self, answer: str, reason: str, items: Sequence[Item] = (),
             answered: bool = True) -> VisualAnswer:
        text = " ".join([answer, *self.notes])
        cites = []
        for item in items:
            box = ", ".join(str(round(v)) for v in item.box)
            cites.append({"source": item.source, "text": "%s [%s]" % (item.detail, box)})
        md = "\n".join([text, ""] + ["- `%s` %s" % (c["source"], c["text"]) for c in cites])
        return VisualAnswer(answered=answered, abstained=not answered, answer=text,
                            markdown=md.strip(), reason=reason, citations=cites,
                            matched_records=self.records)


def answer_relation_question(image: ImagePayload, ocr: OcrResult, question: str,
                             matched_records: list) -> Optional[VisualAnswer]:
    """The answer to a relation question about this picture, or None if it is not one."""
    q = parse_question(question)
    if q is None:
        return None
    detector = registered_detector()
    aliases = dict(detector.aliases) if detector else {}
    reply = _Reply(q, matched_records)
    page = _Page(image, ocr)
    title_words = set(_words(q.lang, "title"))
    known = _means_class(q.reference, q.lang, aliases)
    is_title = q.reference.split()[-1] in title_words
    if not (q.determined or known or is_title or q.reference_is_text
            or page.find_text(q.reference)):
        return None  # "below freezing": not about a thing in the picture

    objects: List[Item] = []
    if detector is not None:
        names = tuple(n for n in (q.subject, q.reference) if n)
        try:
            boxes: Sequence[Box] = detector.detect(image.data, names)
            objects = [
                Item(b.label, page.box(b.xyxy), "image:box:%d" % i,
                     "%s %.2f" % (b.label, b.score), False)
                for i, b in enumerate(boxes) if b.score >= detector.min_score]
        except Exception:
            _LOG.exception("object detector failed")
            return reply.done(reply.say("spatial.detector_failed"),
                              "spatial_detector_failed", answered=False)

    def labelled(name: str) -> List[Item]:
        return [o for o in objects if _matches_label(o.name, name, q.lang, aliases)]

    def locate(name: str, as_text: bool) -> List[Item]:
        """Objects with that label, else the words as written, else the head noun."""
        if not as_text:
            hits = labelled(name)
            # a thing the detector has a class for is not looked up as a word
            if hits or _known_labels(name, q.lang, aliases):
                return hits
        hits = page.find_text(name)
        if hits:
            return hits
        if name.split()[-1] in title_words:
            title = page.title(image)
            if title is None:
                return []
            reply.notes.append(reply.say("spatial.title_note", text=title.name))
            return [title]
        for head, dropped in [] if as_text else _shortened(name, q.lang):
            hits = labelled(head)
            if hits:
                reply.notes.append(reply.say("spatial.modifier", word=dropped))
                return hits
            if _known_labels(head, q.lang, aliases):
                break
        return []

    refs = locate(q.reference, q.reference_is_text)
    subjects = locate(q.subject, q.subject_is_text) if q.subject else []

    # A named value in a document ("is the total above the budget", "the rate
    # under the agreement") is a question for the text readers, not geometry.
    names_a_thing = (known or _means_class(q.subject, q.lang, aliases) if q.subject
                     else True) or any(not i.is_text for i in refs + subjects)
    marked = q.reference_is_text or q.subject_is_text
    sideways = q.relation in ("left_of", "right_of")
    if (not names_a_thing and not (q.yes_no and (sideways or marked))
            and page.writes_any((q.subject, q.reference),
                                set(_words(q.lang, "article") + _words(q.lang, "filler")))):
        return None

    if not refs and is_title:
        return reply.done(reply.say("spatial.no_title"), "spatial_not_detected",
                          answered=False)

    missing = [name for name, hits in ((q.subject, subjects), (q.reference, refs))
               if name and not hits]
    if missing:
        listed = voice_lines.join_words([reply.name(n) for n in missing], "or", lang=q.lang)
        if detector is None:
            return reply.done(reply.say("spatial.no_detector", names=listed),
                              "spatial_no_detector", answered=False)
        return reply.done(reply.say("spatial.not_detected", names=listed),
                          "spatial_not_detected", answered=False)

    if (q.subject and q.subject != q.reference and not refs[0].is_text
            and {i.box for i in subjects} == {i.box for i in refs}):
        return reply.done(reply.say("spatial.same_label", a=reply.say("spatial.name.asked", name=q.subject),
                                    b=reply.say("spatial.name.asked", name=q.reference),
                                    label=reply.name(refs[0])),
                          "spatial_same_label", refs, answered=False)
    if detector is None:
        reply.notes.append(reply.say("spatial.text_only"))

    if q.yes_no:
        pairs = [(a, b) for a in subjects for b in refs if a.box != b.box]
        if not pairs:
            return reply.done(reply.say("spatial.same_thing"), "spatial_not_detected",
                              answered=False)
        true = [(a, b) for a, b in pairs if holds(q.relation, a.box, b.box)]
        verdict = "no" if not true else "yes" if len(true) == len(pairs) else "mixed"
        a, b = (true or pairs)[0]
        # overlapping boxes (a cat on a couch) do not settle left, right, above, below
        over = [p for p in pairs if holds("overlaps", p[0].box, p[1].box)]
        if not true and over and q.relation != "inside":
            verdict, (a, b) = "overlap", over[0]
        used = list(dict.fromkeys([x for pair in pairs for x in pair]))
        return reply.done(reply.say("spatial.%s.%s" % (verdict, q.relation),
                                    a=reply.name(a), b=reply.name(b)),
                          "spatial_relation_grounded", used)

    if q.subject:
        candidates = subjects
    elif q.subject_is_text:
        candidates = page.text_items(refs)
    else:
        candidates = objects + (page.text_items(refs) if refs[0].is_text else [])
    scored = []
    for item in candidates:
        ranks = [_rank(q.relation, item, r) for r in refs
                 if item.box != r.box and holds(q.relation, item.box, r.box)]
        if ranks:
            scored.append((min(ranks), item))
    scored.sort(key=lambda s: s[0])
    found = [item for _, item in scored]
    # on a page of text nearly every line is "left of" something: keep the aligned ones
    if found and found[0].is_text and not scored[0][0][0]:
        found = [item for rank, item in scored if not rank[0]]

    if len(refs) > 1:
        reply.notes.append(reply.say("spatial.several", n=len(refs), name=reply.name(refs[0])))
    b = reply.name(refs[0])
    if not found:
        return reply.done(reply.say("spatial.none." + q.relation, b=b),
                          "spatial_relation_grounded", refs)
    shown = found[:MAX_LISTED]
    items = voice_lines.join_words([reply.name(i) for i in shown], lang=q.lang)
    if len(found) > len(shown):
        reply.notes.append(reply.say("spatial.more", n=len(found) - len(shown)))
    return reply.done(reply.say("spatial.list." + q.relation, b=b, items=items),
                      "spatial_relation_grounded", shown + refs)
