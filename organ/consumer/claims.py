"""Typed memory claims: the unit the structured memory is built from.

A turn is a transcript; a claim is what the turn asserts about the world - an
event that happened, an attribute a thing has, a quantity attached to either,
a preference the speaker holds, an item in a list. Every claim keeps the turn
it came from and the character span inside it, so an answer can always name
its evidence and a correction can be ordered against what it replaces.

The fields are deliberately flat and JSON-serialisable: the ledger's row
format, the evidence renderer and any query over the claim log read the same
record, and a claim that survives a round-trip through JSON is the same
claim.

This module is the record plus the text normalisation and the
conversation-level alias pass; ``claim_rules`` is the extractor that builds
claims from a turn.
"""
import difflib
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field

try:
    from .consumer_text import token_stem
except ImportError:  # loaded flat (script/test path inserts the package dir)
    from consumer_text import token_stem

KINDS = ("event", "attribute", "preference", "list_item", "quantity")


@dataclass
class Claim:
    kind: str
    text: str
    session_id: str
    session_date: str          # ISO day the session happened
    turn: int
    speaker: str               # "user" | "assistant"
    time_start: str = None     # ISO day the claim is about
    time_end: str = None       # ISO day for spans / intervals
    time_source: str = "session"    # "explicit" | "session"
    entity: str = None         # subject surface (the thing remembered)
    predicate: str = None      # verb / attribute key
    value: str = None          # object value or attribute value
    quantity: float = None
    unit: str = None
    polarity: int = 1          # +1 asserted, -1 negated / disliked
    context: str = None        # situation a preference holds in
    collection: str = None     # list a list_item belongs to
    confidence: float = 0.5
    attrs: dict = field(default_factory=dict)
    # provenance / extraction metadata. Defaults keep older rows loadable and
    # the row's column list unchanged: the ledger persists attrs, and the
    # evidence renderer reads these fields straight off the claim object.
    sentence: str = None       # sentence the claim came from
    span_start: int = None     # char offsets inside the turn text
    span_end: int = None
    extractor: str = "rules"    # rules | openie
    rule_id: str = None        # pattern name, for error attribution
    modality: str = "asserted"  # asserted | planned | hypothetical | quoted

    def to_json(self):
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, raw):
        return cls(**json.loads(raw))

    @property
    def id(self):
        """Content id: the same assertion in two sessions is two claims.

        The source is part of the hash on purpose - a restatement is kept as
        a second source for the merge step, not silently dropped here.
        """
        raw = "|".join(str(x) for x in (
            self.kind, self.session_id, self.turn, self.text,
            self.time_start, self.entity, self.predicate, self.value,
            self.quantity, self.unit, self.polarity))
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

    @property
    def search_text(self):
        return " ".join(str(x) for x in (
            self.text, self.entity, self.predicate, self.value, self.context)
            if x)


def normalise_surface(text):
    """A stable comparison form for an entity or value surface.

    Case, determiners, possessives and punctuation are spelling, not
    identity: "My sister, Anna" and "my sister Anna" are one subject.
    """
    s = str(text or "").strip().lower()
    s = re.sub(r"^(?:my|your|our|their|his|her|the|a|an)\s+", "", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return singular(s)


def singular(word):
    """Fold a trailing plural to one form, without a stemmer's overreach."""
    out = []
    for w in str(word or "").split():
        if len(w) > 3 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith(("ses", "xes", "zes", "ches", "shes")):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return " ".join(out)


def stems(text):
    """Stem set with inflection folded together.

    ``token_stem`` strips one suffix, so "wedding" and "weddings" stem apart,
    "running" and "runs" too, and a plural or gerund question misses every
    base-form mention. The variant set is symmetric - applied to both the
    question and the stored text - so no match depends on which side was
    written first.
    """
    out = set()
    for w in re.findall(r"[a-z0-9']+", str(text).lower()):
        if len(w) < 2:
            continue
        forms = {w}
        if w.endswith("ing") and len(w) > 5:
            forms |= {w[:-3], w[:-3] + "e"}
        if w.endswith("ed") and len(w) > 4:
            forms |= {w[:-2], w[:-1]}
        if w.endswith("ies") and len(w) > 4:
            forms.add(w[:-3] + "y")
        if w.endswith("es") and len(w) > 4:
            forms |= {w[:-2], w[:-1]}
        if w.endswith("s") and len(w) > 3:
            forms.add(w[:-1])
        elif len(w) > 3:
            forms.add(w + "s")
        if w.endswith("ly") and len(w) > 4:
            forms.add(w[:-2])
        for f in list(forms):
            if len(f) > 3 and f[-1] == f[-2]:
                forms.add(f[:-1])  # running -> runn -> run
        for f in forms:
            out.add(token_stem(f))
    return out


# ------------------------------------------------------------------ aliases

_PERSON = {"he", "she", "him", "her", "his", "hers", "they", "them",
           "their", "themselves"}
_THING = {"it", "its", "this", "that", "these", "those"}
_REL_KEYS = {"sister", "brother", "partner", "wife", "husband", "mom",
             "mother", "dad", "father", "daughter", "son", "cousin",
             "friend", "boss", "manager", "dentist", "doctor", "therapist",
             "trainer", "roommate", "landlord"}
_NAME_RE = re.compile(r"^[A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+)?$")


class AliasTable:
    """One conversation's surface -> canonical table.

    A pronoun does not cross a session boundary in these chats, so the
    table resets its pronoun targets when the session changes; the explicit
    links (a name attribute, a fuzzy spelling variant) persist because a
    person named in session one is still that person in session five.
    """

    def __init__(self):
        self.alias = {}
        self.last_person = None
        self.last_thing = None
        self.last_session = None

    def _fuzzy(self, surface):
        key = normalise_surface(surface)
        if not key:
            return None
        best, score = None, 0.0
        for known, canon in self.alias.items():
            ratio = difflib.SequenceMatcher(None, key, known).ratio()
            if ratio > score:
                best, score = canon, ratio
        return best if score >= 0.9 else None

    def link(self, surface, canonical):
        if not surface or not canonical:
            return
        self.alias[normalise_surface(surface)] = canonical
        self.alias[normalise_surface(canonical)] = canonical

    def resolve(self, surface):
        if not surface:
            return surface
        low = surface.strip().lower()
        if low in _PERSON and self.last_person:
            return self.last_person
        # "it" only points at a short, recent noun phrase: a pronoun that
        # swallows a whole clause makes a worse entity than no resolution.
        if low in _THING and self.last_thing \
                and len(self.last_thing.split()) <= 5:
            return self.last_thing
        key = normalise_surface(surface)
        if key in self.alias:
            return self.alias[key]
        return self._fuzzy(surface) or surface

    def observe(self, claim):
        if claim.entity:
            self.last_thing = claim.entity
        # A relation stated with a person's name names that person even when
        # the pattern that read it was the copular "my sister is Anna" rather
        # than an explicit ``name`` predicate: the next "she" is Anna, not a
        # new surface.
        if claim.kind == "attribute" and claim.entity and claim.value:
            val = str(claim.value).strip()
            if _NAME_RE.match(val) and (
                    claim.predicate == "name"
                    or normalise_surface(claim.entity) in _REL_KEYS):
                self.last_person = val


def resolve_stream(claims):
    """Rewrite entities in place and return the same list."""
    table = AliasTable()
    for c in claims:
        if c.session_id != table.last_session:
            table.last_session = c.session_id
            table.last_person = table.last_thing = None
        named = (c.kind == "attribute" and c.entity and c.value
                 and _NAME_RE.match(str(c.value).strip())
                 and (c.predicate == "name"
                      or normalise_surface(c.entity) in _REL_KEYS))
        if named:
            table.link(c.entity, c.value)
        if c.entity:
            new = table.resolve(c.entity)
            if new != c.entity:
                c.attrs["alias_from"] = c.entity
                c.entity = new
        table.observe(c)
    return claims


def resolve_conversation(sessions):
    """sessions: [[Claim, ...], ...] -> one flat resolved stream."""
    flat = [c for session in sessions for c in session]
    return resolve_stream(flat)
