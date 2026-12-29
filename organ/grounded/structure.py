"""Generic document-structure index and metadata-question route.

The index is built deterministically from markdown-style headings in any
document (books/chapters/verses, sections/parts/articles, etc.) and answers
structural questions without passage retrieval: counts, ordering, first/last,
largest/smallest, and first/last leaf text.
"""
from __future__ import annotations

import os

from organ.grounded.neural import tokenize

_UNITS = {
    "book": "book", "books": "book",
    "chapter": "chapter", "chapters": "chapter",
    "section": "section", "sections": "section",
    "part": "part", "parts": "part",
    "article": "article", "articles": "article",
    "lesson": "lesson", "lessons": "lesson",
    "unit": "unit", "units": "unit",
    "verse": "verse", "verses": "verse",
    "page": "page", "pages": "page",
}
_STOP = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "is", "are", "was", "were", "do", "does", "did", "the", "a", "an", "of",
    "in", "on", "at", "to", "for", "from", "by", "with", "and", "or", "is",
    "there", "this", "that", "these", "those", "contains", "contain", "has",
    "have", "many", "much", "most", "fewest", "least", "first", "last",
    "follows", "follow", "after", "before", "precedes", "longest", "shortest",
    "comes", "come", "next", "previous", "following", "preceding",
    "bible", "testament", "document", "documents", "book", "books", "chapter",
    "chapters", "verse", "verses", "section", "sections", "part", "parts",
    "article", "articles", "lesson", "lessons", "unit", "units",
}


class Node:
    __slots__ = ("level", "title", "start", "heading_end", "end", "children", "parent", "body")

    def __init__(self, level, title, start, heading_end, parent=None):
        self.level = level
        self.title = title
        self.start = start
        self.heading_end = heading_end
        self.end = heading_end
        self.children: list[Node] = []
        self.parent = parent
        self.body = ""

    @property
    def norm_title(self) -> list[str]:
        return tokenize(self.title)


def parse(text: str) -> tuple[Node, list[Node]]:
    virtual = Node(0, "", 0, 0)
    stack = [virtual]
    roots: list[Node] = []
    for line_start, line in _iter_lines(text):
        stripped = line.lstrip()
        if not stripped.startswith("#"):
            continue
        hashes = 0
        while hashes < len(stripped) and stripped[hashes] == "#":
            hashes += 1
        if hashes == 0 or hashes > 6 or hashes >= len(stripped) or stripped[hashes] != " ":
            continue
        title = stripped[hashes:].strip()
        node = Node(hashes, title, line_start, line_start + len(line))
        while stack and stack[-1].level >= node.level:
            done = stack.pop()
            done.end = line_start
        node.parent = stack[-1] if stack else virtual
        node.parent.children.append(node)
        if node.parent is virtual:
            roots.append(node)
        stack.append(node)
    for node in stack[1:]:
        node.end = len(text)
    if virtual.children:
        virtual.end = len(text)
    _set_bodies(virtual, text)
    return virtual, roots


def _iter_lines(text: str):
    pos = 0
    for line in text.splitlines(keepends=True):
        yield pos, line.rstrip("\r\n")
        pos += len(line)


def _set_bodies(root: Node, text: str) -> None:
    if root.parent is None:
        for child in root.children:
            _set_bodies(child, text)
        return
    root.body = text[root.heading_end:root.end]
    for child in root.children:
        _set_bodies(child, text)


def _descendants(node: Node):
    for child in node.children:
        yield child
        yield from _descendants(child)


def _all_nodes(virtual: Node) -> list[Node]:
    return list(_descendants(virtual))


def _unit(question: str) -> str | None:
    for word in tokenize(question):
        if word in _UNITS:
            return _UNITS[word]
    return None


def _target_node(question: str, virtual: Node) -> Node | None:
    qwords = [w for w in tokenize(question) if w not in _STOP and w not in _UNITS]
    if not qwords:
        return virtual
    best = None
    best_score = 0
    for node in _all_nodes(virtual):
        title_words = set(node.norm_title)
        overlap = len(title_words & set(qwords))
        long_overlap = sum(1 for w in qwords if len(w) > 4 and any(
            t.startswith(w) or w.startswith(t) for t in title_words if len(t) > 4))
        score = overlap + long_overlap
        if score > best_score:
            best, best_score = node, score
    return best or virtual


def _children_for_unit(scope: Node, unit: str) -> list[Node]:
    children = list(scope.children)
    if not children:
        return []
    matching = [n for n in children if unit in n.norm_title]
    if matching and len(matching) >= max(1, len(children) // 2):
        return matching
    return children


def _word_match(question_word: str, title_word: str) -> bool:
    """Loose inflection match without a morphological model."""
    if question_word == title_word:
        return True
    if len(question_word) < 3 or len(title_word) < 3:
        return False
    return (question_word.startswith(title_word)
            or title_word.startswith(question_word))


def _property_words(question: str, unit: str) -> list[str]:
    words = tokenize(question)
    for marker in ("are", "is", "called", "named"):
        if marker in words:
            after = words[words.index(marker) + 1:]
            return [
                w for w in after
                if w not in _STOP and w not in _UNITS and not w.isdigit()
            ]
    return []


def _answer(question: str, virtual: Node, roots: list[Node], source: str, doc: str) -> str | None:
    words = tokenize(question)
    if not words:
        return None
    wset = set(words)
    unit = _unit(question)
    if unit is None:
        return None
    qwords = [w for w in words if w not in _STOP and w not in _UNITS]
    if not qwords and len(roots) == 1:
        scope = roots[0]
    else:
        scope = _target_node(question, virtual)
        if scope is None:
            scope = virtual
    if (wset & {"old", "new"}) and scope is virtual:
        return None
    if "how many" in " ".join(words):
        children = _children_for_unit(scope, unit)
        if children:
            return str(len(children))
        return None
    if wset & {"most", "fewest", "least"} and unit:
        counted = [w for w in words if w in _UNITS]
        count_unit = _UNITS[counted[-1]] if counted else unit
        top = roots if len(roots) > 1 else (roots[0].children if roots else [])
        if not top:
            return None
        counts = [(len(_children_for_unit(n, count_unit)), i, n) for i, n in enumerate(top)]
        if not counts:
            return None
        pick = min(counts, key=lambda t: (t[0], t[1])) if wset & {"fewest", "least"} else max(counts, key=lambda t: (t[0], -t[1]))
        return pick[2].title
    if wset & {"longest", "shortest"}:
        scope_nodes = _children_for_unit(scope, unit) if scope.children else []
        if not scope_nodes:
            scope_nodes = [n for n in _all_nodes(virtual) if unit in n.norm_title]
        if not scope_nodes:
            return None
        key = (lambda n: len(tokenize(n.body))) if "longest" in wset else (lambda n: len(tokenize(n.body)))
        pick = max(scope_nodes, key=key) if "longest" in wset else min(scope_nodes, key=key)
        return pick.title
    structural = {"first", "last", "longest", "shortest", "most", "fewest", "least",
                  "follows", "follow", "after", "before", "precedes", "comes",
                  "come", "next", "previous", "following", "preceding"}
    if not (wset & structural) and not (wset & {"how", "many"}):
        props = _property_words(question, unit)
        if props:
            all_nodes = _all_nodes(virtual)
            unit_nodes = [n for n in all_nodes if unit in n.norm_title]
            for pool in (unit_nodes, all_nodes):
                matches = [
                    node.title for node in pool
                    if any(_word_match(p, t) for p in props for t in node.norm_title)
                ]
                if matches:
                    return ", ".join(dict.fromkeys(matches))
    before_words = {"before", "precedes", "previous", "preceding"}
    after_words = {"follows", "follow", "after", "next", "following"}
    relation = next((w for w in words if w in before_words), None)
    if relation is None:
        relation = next((w for w in words if w in after_words), None)
    if relation:
        target = _target_node(question, virtual)
        if target is None or target.parent is None:
            return None
        siblings = target.parent.children
        try:
            idx = siblings.index(target)
        except ValueError:
            return None
        delta = -1 if relation in before_words else 1
        nxt = idx + delta
        if 0 <= nxt < len(siblings):
            return siblings[nxt].title
        return None
    if wset & {"first", "last"}:
        if unit == "verse":
            leaves = [n for n in _all_nodes(virtual) if not n.children and n.body.strip()]
            if not leaves:
                return None
            leaf = leaves[0] if "first" in wset else leaves[-1]
            body = " ".join(leaf.body.split())
            for marker in ("*** END OF", "*** START OF"):
                pos = body.find(marker)
                if pos >= 0:
                    body = body[:pos].strip()
            return body[:400]
        children = _children_for_unit(scope, unit)
        if not children:
            return None
        return children[0].title if "first" in wset else children[-1].title
    return None


def answer_documents(question: str, doc: str, source: str = "documents") -> dict | None:
    if not doc or "?" not in question:
        return None
    virtual, roots = parse(doc)
    if not roots:
        return None
    value = _answer(question, virtual, roots, source, doc)
    if not value:
        return None
    pos = doc.find(value)
    citation = ({"source": source, "offset": pos, "length": len(value),
                 "quote": value} if pos >= 0 else None)
    text = f"{value} (derived from {source} structure)"
    return {
        "tool": "docs", "action": "query", "grounded": "derived", "status": "done",
        "value": text, "source": source, "source_text": doc,
        "evidence": [{"text": doc, "file": source}],
        "derived_evidence": [{
            "operation": "structure",
            "question": question,
            "value": value,
            "citation": citation,
        }],
    }


def answer_files(question: str, files: list[str]) -> dict | None:
    """Build the structure index over a file collection (one concatenated doc)."""
    parts = []
    for path in files or []:
        try:
            parts.append(open(path, encoding="utf-8", errors="ignore").read())
        except OSError:
            continue
    if not parts:
        return None
    source = os.path.basename(files[0]) if files else "documents"
    return answer_documents(question, "\n\n".join(parts), source=source)
