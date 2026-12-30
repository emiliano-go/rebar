"""Answer presence, count and where questions about objects in a photo from detector boxes.

Only a question that is nothing but "is there / how many / where is <object>" is taken, so
relations, actions and attributes after the noun ("how many cats are on the train") stay
with the other readers. A label the detector does not find is reported as not found, never
as "no". Pages with text are left to the OCR readers. See ``model/detect.py``.
"""
from __future__ import annotations

from core_py import attest
from core_py.voice_lines import say
import re
from typing import Any, Dict, List, Optional, Tuple

from model.detect import spatial_detect
from organ.visual_boxes import register_detector

# The relation reader gets its object boxes from the same detectors. Thresholds are
# applied per detector inside, and no weights load until a question needs boxes.
register_detector(spatial_detect, min_score=0.0)

_PICTURE = r"(?: (?:in|on) (?:this|the) (?:picture|image|photo|photograph))?"
_NOUN = r"(?P<noun>[a-z][a-z-]*(?: [a-z][a-z-]*){0,2}?)"
_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("count", re.compile(
        rf"how many {_NOUN}(?: (?:are there|are in (?:this|the) (?:picture|image|photo)|do you see|"
        rf"can you see|can be seen|are visible|are shown))?{_PICTURE}")),
    ("presence", re.compile(rf"(?:is|are) there (?:(?:a|an|any|some) )?{_NOUN}{_PICTURE}")),
    ("presence", re.compile(rf"(?:do|can) you see (?:a|an|any|some|the) {_NOUN}{_PICTURE}")),
    ("presence", re.compile(
        rf"(?:does|do) (?:this|the) (?:picture|image|photo) (?:contain|show|have|include) "
        rf"(?:(?:a|an|any|some) )?{_NOUN}")),
    ("where", re.compile(rf"where(?: is|'s| are) (?:the )?{_NOUN}{_PICTURE}")),
)
#: A noun phrase containing one of these is a clause, not an object name.
_NOT_NOUN = frozenset("a an the are is was were be do does in on at of with and or not there "
                      "has have can you it they this that".split())
#: Things that are read off a page, not found by an object detector.
_PAGE_WORDS = frozenset(
    "word letter line row column number digit total price text date item page sentence "
    "paragraph field amount value bar cell slice point step arrow node color colour "
    "language error function variable entry record section header table chart graph".split())
#: Above this many OCR words the page is read, not looked at.
_MAX_WORDS = 25
#: Above this many OCR words a page the classifier calls text is left to the readers.
_MAX_WORDS_TEXT_PAGE = 8


def parse_question(question: str) -> Optional[Tuple[str, str]]:
    """(kind, noun phrase) for a plain object question, else None."""
    from model.detect import coco_class, singular

    q = " ".join((question or "").lower().split()).rstrip(" ?.!")
    q = q.removeprefix("please ").removesuffix(" please")
    for kind, pattern in _PATTERNS:
        match = pattern.fullmatch(q)
        if not match:
            continue
        noun = match.group("noun")
        words = noun.split()
        if _NOT_NOUN.intersection(words) or singular(noun).split()[-1] in _PAGE_WORDS:
            return None
        if coco_class(noun) is None and any(w.endswith("ing") for w in words[1:]):
            return None
        return kind, noun
    return None


def _plural(noun: str, n: int) -> str:
    from model.detect import singular

    one = singular(noun)
    if one == "people":
        one = "person"
    if n == 1:
        return one
    if one == "person":
        return "people"
    if noun != singular(noun):
        return noun
    return one + ("es" if one.endswith(("s", "x", "ch", "sh")) else "s")


def _side(box: Tuple[int, int, int, int], width: int, height: int) -> str:
    cx, cy = (box[0] + box[2]) / 2 / width, (box[1] + box[3]) / 2 / height
    col = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "center"
    row = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle"
    where = col if row == "middle" else row if col == "center" else "%s_%s" % (row, col)
    return say(None, "picture.at." + where)


def answer_from_boxes(image: Any, ocr: Any, classification: Any, question: str
                      ) -> Optional[Dict[str, Any]]:
    """Fields of a VisualAnswer, or None when this question is not for the detectors.

    Raises ``model.detect.DetectorError`` when a switched-on detector cannot run.
    """
    from model import detect as det

    parsed = parse_question(question)
    if parsed is None:
        return None
    kind, noun = parsed
    words = int(ocr.word_count)
    if words >= _MAX_WORDS or (words >= _MAX_WORDS_TEXT_PAGE
                               and classification.top_label != "photo_or_non_text"):
        return None
    if not det.covers(noun):
        return None
    pil = det.open_image(image.data)
    boxes = det.detect(pil, [noun])
    cites: List[Dict[str, Any]] = [
        {"type": "detection", "label": label, "score": round(score, 3),
         "box": [x0, y0, x1, y1]} for label, score, x0, y0, x1, y1 in boxes]
    if not boxes:
        return {"answered": False, "abstained": True, "reason": "detector_not_found",
                "answer": say(None, "picture.box_none", what=attest.read("document", _plural(noun, 2))),
                "citations": cites}
    n = len(boxes)
    seen = {"count": attest.read("document", str(n)), "what": attest.read("document", _plural(noun, n))}
    if kind == "count":
        answer = say(None, "picture.box_count", **seen)
    elif kind == "presence":
        answer = say(None, "picture.box_yes", **seen)
    else:
        places = [_side((x0, y0, x1, y1), pil.width, pil.height)
                  for _, _, x0, y0, x1, y1 in boxes]
        answer = say(None, "picture.box_where", places=", ".join(places), **seen)
    return {"answered": True, "abstained": False, "reason": f"detector_{kind}",
            "answer": answer, "citations": cites}
