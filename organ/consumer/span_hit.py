"""Retrieval span that keeps the organ hit it came from.

``ranked_spans`` has always returned ``(text, header)`` pairs, and every
caller unpacks it that way.  The organ hit behind the pair carries
``doc_id/version/start/end/section`` and the exact section text; dropping
those fields is what left doc answers with only a citation string.  A
``SpanHit`` *is* the same two-tuple (so existing unpacking, indexing and
``isinstance(x, tuple)`` checks are unchanged) with the hit attached as
``.hit`` for the citation/evidence layer.
"""


class HitText(str):
    """Span text that still knows the organ hit it was retrieved from.

    The consumer rewrites spans into fresh ``(text, header)`` pairs in many
    answer branches; a plain str would lose the provenance there. A str
    subclass survives that copying (it compares, hashes and serialises as
    the same text) and carries the hit on ``.hit``.
    """

    def __new__(cls, value, hit=None):
        self = super().__new__(cls, value)
        self.hit = hit
        return self


class SpanHit(tuple):
    """``(text, header)`` pair with the originating organ hit on ``.hit``."""

    def __new__(cls, text, header, hit=None):
        if not isinstance(text, HitText):
            text = HitText(text, hit)
        self = super().__new__(cls, (text, header))
        self.hit = hit
        return self

    @property
    def evidence(self):
        """Citation metadata for the hit, or None when there was no hit."""
        h = self.hit
        if not isinstance(h, dict):
            return None
        return {"doc_id": h.get("doc_id"),
                "version": h.get("version"),
                "start": h.get("start"),
                "end": h.get("end"),
                "section": h.get("section") or "",
                "text": h.get("text") or ""}
