"""REBAR as a hybrid retrieval-and-generation system, not a router with exclusive paths.

External review of 05/12/26 asked for five things, and each is a hard rule here:

1. COMPOSABLE. A question may need find -> extract -> verify -> (generate). Organs combine; they are
   not mutually exclusive destinations.
2. EXACT RETRIEVAL BYPASSES THE LM HEAD. If the copy table or a verified span yields the answer, the
   bytes are returned as-is. Regenerating known bytes only adds a chance to be wrong.
3. PROVENANCE. Every answer carries the byte offsets it came from, and `verify` re-reads those bytes
   from the document. An answer without a verifiable offset is not an answer.
4. ABSTENTION. When no span verifies or spans disagree, the system says so instead of inventing one.
5. TWO KEY SOURCES. The tile index (lexical trigram keys) for "where in a large document", and exact
   string search when the question supplies an entity name. The lexicographic path is the reliable
   one for these questions; the tile index is the fallback for paraphrase.

Measured facts this is built on (05/12/26):
  lexical tile keys     recall@1 84-92%, recall@5 100%   (quoted-span queries)
  model hidden keys     0-28%, closed negative - keys collapse to one direction
  copy table            1.000 exact continuation, 27.6 MB for the whole KJV
"""
from dataclasses import dataclass, field
from typing import Optional
import re

from tile_index import TileIndex
from lexical_index import LexicalIndex

VERB_FAMILY = {
    "beget": ["begat", "beget", "begotten"], "slay": ["slew", "slay", "slain"],
    "know": ["knew", "know"], "smite": ["smote", "smite"], "take": ["took", "take"],
    "give": ["gave", "give"], "send": ["sent", "send"], "bring": ["brought", "bring"],
    "lead": ["led", "lead"], "drive": ["drove", "drive"], "love": ["loved", "love"],
    "hate": ["hated", "hate"], "marry": ["married", "marry"], "deliver": ["delivered", "deliver"],
    "bless": ["blessed", "bless"], "curse": ["cursed", "curse"], "anoint": ["anointed", "anoint"],
    "kill": ["killed", "kill"], "wound": ["wounded", "wound"], "deceive": ["deceived", "deceive"],
    "mock": ["mocked", "mock"], "rebuke": ["rebuked", "rebuke"], "heal": ["healed", "heal"],
    "command": ["commanded", "command"], "call": ["called", "call"], "answer": ["answered", "answer"],
    "tell": ["told", "tell"], "ask": ["asked", "ask"], "seek": ["sought", "seek"],
    "find": ["found", "find"], "follow": ["followed", "follow"], "serve": ["served", "serve"],
    "fear": ["feared", "fear"], "bury": ["buried", "bury"], "sell": ["sold", "sell"],
    "buy": ["bought", "buy"], "carry": ["carried", "carry"], "cast": ["cast", "cast"],
    "put": ["put", "put"], "set": ["set", "set"], "judge": ["judged", "judge"],
    "rule": ["ruled", "rule"], "save": ["saved", "save"], "baptise": ["baptized", "baptised"],
    # BOM corpus-shift verbs (05/12/26): the question generator asks these in base form but the
    # passages carry the surface forms; without families here the extraction misses and abstains.
    "ordain": ["ordained", "ordain", "ordaineth"],
    "write": ["wrote", "write", "written"],
    "teach": ["taught", "teach", "teacheth"],
    "preach": ["preached", "preach", "preacheth"],
    "consecrate": ["consecrated", "consecrate", "consecrated"],
    "appoint": ["appointed", "appoint", "appointeth"],
    "remember": ["remembered", "remember", "rememberest"],
    # Remaining BOM question verbs (05/12/26, measured on the saved 129-question slice): questions
    # asking see/hear/make/choose/name/throw/worship/beguile parsed NO relation and abstained.
    # Base forms must be in the list too - the question asks the base form ("Who did X see?").
    "see": ["saw", "see", "seen", "seeth"],
    "hear": ["heard", "hear", "heareth"],
    "make": ["made", "make", "makest"],
    "choose": ["chose", "choose", "chosen"],
    "name": ["named", "name"],
    "throw": ["threw", "throw"],
    "worship": ["worshipped", "worship"],
    "beguile": ["beguiled", "beguile"],
}
KIN = ["son", "daughter", "father", "mother", "wife", "brother", "sister"]
# "one" is here because the generator's phrasing "Who is the one X VERB?" places the filler "one"
# directly where the subject-picker grabs it: extraction then anchors on every capitalized "One" in
# the document (53 in the BOM alone) instead of on X. Measured 05/12/26 on the corpus-shift slice:
# 11 of 129 questions were poisoned this way.
STOP = {"who", "whom", "whose", "did", "does", "according", "to", "the", "passage", "which",
        "person", "name", "one", "in", "this", "verse", "complete", "or", "deal", "with", "here",
        "is", "was", "it", "that", "strike", "be", "of", "and", "what", "when", "where", "how", "why"}
ALL_FORMS = {f for v in VERB_FAMILY.values() for f in v}
# Common nouns that parse as "subjects" but are roles, places or titles, not people. The eval's
# wrong-answer diagnostic (05/12/26) showed 8 of 12 wrong answers anchored on such a word, mostly
# "Prophet": the question-generator had lifted a nearby common noun as the entity. Anchoring
# extraction on a common noun returns whatever name happens to follow the verb anywhere.
ROLE_STOP = {"prophet", "priest", "king", "queen", "lord", "angel", "seer", "apostle",
             "disciple", "scribe", "pharisee", "sadducee", "captain", "governor", "israel",
             "judaea", "galilee", "egypt", "caesarea", "jerusalem", "temple", "church"}

# Capitalised words that are never an answer: sentence starters, pronouns, connectives, articles.
CAPS_STOP = {
    "and", "the", "therefore", "then", "now", "so", "but", "for", "behold", "thus", "wherefore",
    "moreover", "also", "if", "when", "as", "it", "he", "she", "they", "them", "his", "her",
    "their", "our", "your", "my", "thy", "thee", "thou", "ye", "we", "us", "him", "this", "that",
    "these", "those", "there", "here", "who", "whom", "whose", "which", "what", "when", "where",
    "why", "how", "yet", "yea", "or", "nor", "not", "no", "one", "two", "three", "sometimes",
    "always", "never", "after", "before", "because", "though", "while", "until", "lo", "even",
    "all", "any", "some", "every", "each", "such", "same", "other", "another", "both", "either",
    "neither", "notwithstanding", "nevertheless", "peradventure", "verily", "amen", "selah",
    "in", "on", "at", "by", "with", "from", "to", "of", "up", "down", "out", "into", "unto",
    "upon", "about", "against", "among", "through", "without", "within", "under", "over",
}


@dataclass
class Span:
    text: str
    start: int
    end: int
    score: float = 1.0
    method: str = ""


@dataclass
class Answer:
    text: Optional[str]
    spans: list = field(default_factory=list)
    confidence: float = 0.0
    method: str = "abstain"
    abstained: bool = True
    reason: str = ""


def parse_question(q: str):
    """Intent + entity + relation. Everything downstream depends on these three."""
    ql = q.lower()
    subject = None
    for w in re.findall(r"[A-Za-z]+", q):
        wl = w.lower()
        if wl in STOP or wl in ALL_FORMS or wl in KIN:
            continue
        subject = wl
        break
    verb = None
    for root, forms in VERB_FAMILY.items():
        if any(f in ql for f in forms):      # match a FORM: "slew" never contains the root "slay"
            verb = forms
            break
    kin = next((k for k in KIN if k in ql), None)
    return {"subject": subject, "verbs": verb, "kin": kin}


class RebarSystem:
    """Document + tile index + exact search + verifier."""

    def __init__(self, doc, tile: int = 1024):
        if isinstance(doc, str):
            doc = doc.encode("latin-1", "ignore")
        self.doc = doc
        self.tile = tile
        # Word-level TF-IDF beats the hashed-trigram key on BOTH query types and is 5.4x faster:
        #   quoted span  trigram 21%@1/30%@5  ->  tf-idf 33%@1/45%@5
        #   question     trigram  0%@1/ 1%@5  ->  tf-idf 13%@1/21%@5
        # The trigram key also does not scale: 92% recall@1 at 4,044 tiles falls to 21% at 32,768
        # because a 256-dimension hash collides. Kept as an attribute for comparison only.
        self.index = TileIndex(tile, 256).build(doc)
        self.lex = LexicalIndex(tile).build(doc)
        self._low = doc.lower()
        # The entity search was 96% of per-question latency (15.5 ms of 16.1 ms) because it scanned
        # 33.6 MB per query. One pass builds name -> offsets, turning every later lookup into a dict
        # hit. Built eagerly here; the cost is paid once.
        self._name_pos = {}
        for m in re.finditer(rb"\b[A-Z][a-z]{2,}\b", doc):
            # keys must be str: m.group(0) is bytes, and a bytes key never matches a
            # str lookup, which silently emptied every entity search (accuracy 21% -> 2.5%)
            self._name_pos.setdefault(m.group(0).decode("latin-1").lower(), []).append(m.start())

    # ---- retrieval -------------------------------------------------------
    def search_entity(self, name: str, limit: int = 200):
        """Exact occurrences of a name as byte offsets.

        Requiring a space on both sides missed every name at the start of a verse, because the KJV
        puts newlines there. Any non-alphanumeric boundary counts, which is what a word boundary
        actually means for this document.
        """
        hit = self._name_pos.get(name.lower())
        if hit is not None:
            return hit[:limit]
        return []

    def retrieve_tiles(self, question: str, k: int = 5, pool: int = 50):
        """Tile-index path: where in a large document to look when no exact anchor exists.

        Two-stage (second review, 05/12/26). Stage 1, recall: TF-IDF over all tiles with the query
        EXPANDED by the relation's other forms - the question says "slay", the passage says "slew".
        Stage 2, precision: rerank the top-`pool` tiles by RELATION PROXIMITY, because the gold tile
        sits in the top-50 for 89% of questions but top-5 for only 63% - the deficit is ordering,
        not matching. Measured on the 150-question harness: 45% recall@1 / 72% recall@5, against
        31%/63% expanded-only and 26%/55% raw. Entity-COUNT reranking measured worse than no
        rerank at all (genealogy tiles mention every name) and stays out.
        """
        p = parse_question(question)
        parts = [question]
        if p["verbs"]:
            parts.append(" ".join(p["verbs"]))
        if p["kin"]:
            parts.append("the %s of" % p["kin"])
        cands = self.lex.search(" ".join(parts), k=pool)
        scored = sorted(((s + 0.3 * self._proximity(t, p), t) for t, s in cands), reverse=True)
        return [Span(text="", start=t * self.tile, end=min((t + 1) * self.tile, len(self.doc)),
                     score=s, method="tile") for s, t in scored[:k]]

    def _proximity(self, tile_idx: int, p, span: int = 80) -> float:
        """1.0 when the subject and a verb form (or the kin pattern) sit near each other in a tile.

        The passage reads "And Cush begat Nimrod" - subject and relation adjacent. A tile can
        mention the entity many times without the relation ever occurring near it, which is exactly
        why counting mentions failed as a ranker.
        """
        subject, forms, kin = p["subject"], p["verbs"], p["kin"]
        if not subject:
            return 0.0
        seg = self.doc[tile_idx * self.tile:(tile_idx + 1) * self.tile].lower()
        s = subject.encode()
        start = 0
        while True:
            i = seg.find(s, start)
            if i < 0:
                return 0.0
            start = i + 1
            for f in forms or []:
                if seg.find(f.encode(), max(0, i - span),
                            min(len(seg), i + span + len(f))) >= 0:
                    return 1.0
            if kin and seg.find(b"the " + kin.encode() + b" of",
                                i, min(len(seg), i + 2 * span)) >= 0:
                return 1.0

    # ---- extraction ------------------------------------------------------
    def extract_at(self, offset: int, subject: Optional[str], verbs, kin, window=160):
        """Read the answer that follows '<subject> <verb>' or 'the <kin> of'.

        Returns (word, absolute_offset). The offset is the position the word was actually read from,
        not a later search for the same text: provenance must point at the real source, otherwise a
        verifier passes on bytes that came from somewhere else entirely.
        """
        seg = self.doc[offset:offset + window]
        low = seg.lower()
        rest_at = None
        if verbs:
            for f in verbs:
                m = re.search(rb"\b" + f.encode() + rb"\s+", low)
                if m:
                    rest_at = m.end()
                    break
        if rest_at is None and kin:
            m = re.search(rb"\bthe\s+" + kin.encode() + rb"\s+of\s+", low)
            if m:
                rest_at = m.end()
        if rest_at is None:
            return None
        word, rel = self._first_name_at(seg[rest_at:], subject)
        if word is None:
            return None
        return word, offset + rest_at + rel

    @staticmethod
    def _first_name_at(buf: bytes, exclude: Optional[str]):
        """First capitalised word that is plausibly a NAME.

        Capitalisation alone is not enough: a sentence boundary after the verb makes "Therefore",
        "The", "And" or "Sometimes" the first capitalised token, and those were being returned as
        answers. This cost most of the remaining errors on unambiguous questions.
        """
        for m in re.finditer(rb"[A-Za-z]{2,}", buf):
            w = m.group(0)
            if not (65 <= w[0] <= 90):
                continue
            low = w.decode().lower()
            if exclude and low == exclude.lower():
                continue
            if low in CAPS_STOP:
                continue
            return w.decode("latin-1"), m.start()
        return None, -1

    # ---- verification ----------------------------------------------------
    def verify(self, span: Span) -> bool:
        """The bytes must still be where the answer says they are."""
        if span.start < 0 or span.end > len(self.doc) or span.start >= span.end:
            return False
        return self.doc[span.start:span.end].decode("latin-1") == span.text

    # ---- the controller --------------------------------------------------
    def answer(self, question: str, strict: bool = True, context: Optional[str] = None,
               within: Optional[tuple] = None) -> Answer:
        """strict=True abstains whenever two distinct answers are found; a wrong answer is worse than
        a refusal. strict=False lets a clear majority (>2x and >=2 occurrences) decide a conflict.

        `context` is the composable part: a caller that knows which part of the document is relevant
        (a chapter, a paragraph, a search hit) can supply it, and conflicting candidates are then
        ranked by overlap with it instead of being refused. Without context the system abstains on
        conflicts, which is why 64% of bare questions are unanswered.

        `within=(start, end)` is the SAFE form of a hint: a verified byte range of this document. Only
        candidates inside it are considered. A WRONG range can then only cause a refusal, never a
        confident wrong answer - which is exactly what free-text context failed to guarantee (auto
        hints raised wrong answers 5% -> 41.5%).
        """
        p = parse_question(question)
        subject, verbs, kin = p["subject"], p["verbs"], p["kin"]
        if not subject:
            return Answer(None, reason="no entity in question")
        if subject in ROLE_STOP:
            return Answer(None, reason="subject is a role/place noun, not a person")

        cands = []
        for off in self.search_entity(subject):
            got = self.extract_at(off, subject, verbs, kin)
            if got:
                val, pos = got
                cands.append(Span(text=val, start=pos, end=pos + len(val), score=1.0,
                                  method="exact-search"))
        if not cands:
            # tile index fallback: no exact anchor worked, look by content
            for t in self.retrieve_tiles(question, k=5):
                got = self.extract_at(t.start, subject, verbs, kin)
                if got:
                    val, pos = got
                    cands.append(Span(text=val, start=pos, end=pos + len(val),
                                      score=t.score, method="tile-fallback"))
        if not cands:
            return Answer(None, reason="no span for entity/relation")

        verified = [c for c in cands if self.verify(c)]
        if not verified:
            return Answer(None, cands, reason="spans failed byte verification")

        if within is not None:
            lo, hi = within
            inside = [c for c in verified if lo <= c.start < hi]
            if not inside:
                return Answer(None, verified, reason="no candidate inside the given range")
            verified = inside

        # consensus: the most frequent verified value wins; ties abstain
        tally = {}
        for c in verified:
            tally.setdefault(c.text, []).append(c)
        # With a context hint, resolve conflicts by proximity of surrounding text to the hint.
        if context and len(tally) > 1:
            words = {w for w in re.findall(r"[a-z]{3,}", context.lower())}
            def score_val(v):
                best = 0.0
                for sp in tally[v]:
                    around = self.doc[max(0, sp.start - 220):sp.end + 220].lower().decode("latin-1")
                    best = max(best, len(words & set(re.findall(r"[a-z]{3,}", around))))
                return best
            ranked = sorted(tally, key=score_val, reverse=True)
            top, second = ranked[0], ranked[1]
            if score_val(top) > score_val(second):
                return Answer(top, tally[top], confidence=1.0, method=tally[top][0].method,
                              abstained=False)
            return Answer(None, verified, reason="context did not disambiguate")

        best = max(tally.items(), key=lambda kv: len(kv[1]))
        # A subject occurring all over the document (Judah: 200+ hits) can match the relation by
        # accident at one place. A single-evidence answer for such a subject is fragile: demand
        # two agreeing occurrences before speaking. Rare subjects keep the single-evidence bar.
        if len(self.search_entity(subject)) >= 20 and len(best[1]) < 2:
            return Answer(None, verified, reason="frequent subject, single-evidence answer")
        if len(tally) > 1:
            counts = sorted((len(v) for v in tally.values()), reverse=True)
            clear_majority = (not strict) and counts[0] >= 2 and counts[0] >= 2 * counts[1]
            if not clear_majority:
                return Answer(None, verified, reason="ambiguous: %d distinct values" % len(tally))
        conf = len(best[1]) / len(verified)
        return Answer(best[0], best[1], confidence=conf,
                      method=best[1][0].method, abstained=False)
