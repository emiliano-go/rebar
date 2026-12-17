"""Two-tier grounding gate for extractive claims.

The web condenser may only say what its source span says.  The old gate
demanded exact multiset equality of content tokens, so ``developed`` could
never become ``built``: the only honest renderings were verbatim or
reordered, and the answer read as a paste.  This gate keeps the part that
must not move and lets only the part that may.

Tier A - immutable anchors, compared verbatim as a multiset:

* numbers, percentages and ordinals (``3.11``, ``50%``, ``2nd``)
* currencies (``$``, ``EUR``) and the number beside them
* dates and versions (``2024-01-02``, ``17/12/2026``, ``v1.2.3``)
* code and identifiers (``os.path``, ``foo_bar``, ``HTTP/2``, ``pip``)
* proper nouns (``Bash``, ``Unix``, ``HTTP``)
* negation polarity, which is a status rather than a token: the parity of
  negation cues must be the same on both sides, so dropping or adding a
  ``not`` fails even when every other token survives.

Tier B - predicates, adjectives, discourse glue and redundant modifiers.
They may differ only by morphological normalisation (``creates`` /
``created``) or by one of the curated synonym pairs below.  Everything else
in a candidate must already occur in the source.

The check is entailment-shaped and deliberately one-directional: every
candidate content word must be licensed by the source (or its synonym map),
so a candidate can be weaker than the source but never add a claim.  No ML,
no network, no model: a fixed tokenizer, a small inflection table and the
curated map are the whole mechanism.
"""

from __future__ import annotations

import re
from collections import Counter, namedtuple

# Closed-class words carry no claim on their own.  This is the single
# definition used by both the gate and the condenser's legacy helpers.
STOPWORDS = frozenset("""
a an and are as at be been but by for from had has have he her his i if in
into is it its me my no not of on or our she so than that the their them
then there these they this to was we were what when where which who why
will with would you your
""".split())

# Redundant modifiers: degree words that add emphasis, not a claim.  They
# are Tier B glue, so a candidate may add or drop one without changing what
# is asserted (``very fast`` still asserts ``fast``).
GLUE = frozenset("""
very highly quite really actually basically extremely fairly rather
somewhat particularly especially
""".split())

# Curated synonym pairs.  Each entry is symmetric and is applied at the
# normalised (lemma) level.  The comment says why the swap cannot change
# meaning for a technical definition: a synonym that could add a capability,
# a quantity or an actor is not in this table.
_SYNONYM_PAIRS = (
    ("develop", "build",
     "a program is developed or built by the same act; neither word adds a capability"),
    ("create", "make",
     "a file or value that is created is made; no quantity or identity changes"),
    ("use", "employ",
     "'use' and 'employ' name the same relation between a tool and its user"),
    ("provide", "offer",
     "both assert the thing is available; neither says how"),
    ("contain", "include",
     "for a definition, membership is the same claim"),
    ("allow", "permit",
     "permission is the same claim in either word"),
    ("start", "begin",
     "the same event boundary, with no added cause"),
    ("end", "finish",
     "the same event boundary, with no added cause"),
    ("show", "display",
     "for output, the visible result is the same"),
    ("run", "execute",
     "a program that runs is executed; the actor is unchanged"),
    ("fast", "quick",
     "speed is the only dimension either word names"),
    ("small", "little",
     "size is the only dimension either word names"),
    ("large", "big",
     "size is the only dimension either word names"),
    ("error", "mistake",
     "in a technical description both name a wrong result"),
    ("remove", "delete",
     "for stored data both name the same disappearance"),
)

# Irregular inflections the suffix rules cannot reach.  Keys and values are
# surface words; values are normalised like every other word.
_IRREGULAR = {
    "is": "be", "are": "be", "was": "be", "were": "be", "been": "be",
    "being": "be", "am": "be",
    "has": "have", "had": "have", "having": "have",
    "does": "do", "did": "do", "done": "do", "doing": "do",
    "made": "make", "built": "build", "wrote": "write", "written": "write",
    "ran": "run", "held": "hold", "gave": "give", "given": "give",
    "took": "take", "taken": "take", "saw": "see", "seen": "see",
    "found": "find", "left": "leave", "kept": "keep", "said": "say",
    "went": "go", "gone": "go", "better": "good", "best": "good",
    "worse": "bad", "worst": "bad", "children": "child", "men": "man",
    "women": "woman", "people": "person",
}

_NEGATION_CUES = frozenset("""
not no never none nobody nothing neither nor without cannot can't won't
isn't aren't wasn't weren't doesn't don't didn't hasn't haven't hadn't
shouldn't wouldn't couldn't mustn't mightn't needn't hardly barely scarcely
rarely seldom lacks lacking lacked absent fails failed fail
""".split())

_TOKEN_RE = re.compile(r"""
    (?P<date>\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4})
  | (?P<num>\d+(?:[.,]\d+)*(?:%|st|nd|rd|th)?)
  | (?P<cur>[$€£¥₹])
  | (?P<code>`[^`]+`|[A-Za-z_]\w*(?:[._/:#]\w+)+)
  | (?P<word>[A-Za-z]+(?:'[A-Za-z]+)?)
  | (?P<other>\S)
""", re.X)

# Dotted abbreviations are prose, not identifiers.
_NOT_CODE = frozenset(("e.g", "i.e", "etc", "vs", "cf", "al"))

Token = namedtuple("Token", "kind text start")


def _tokens(text):
    """Tokens with a sentence-start flag; punctuation is kept as ``other``."""
    out = []
    start = True
    for m in _TOKEN_RE.finditer(text or ""):
        tok = m.group()
        out.append(Token(m.lastgroup, tok, start))
        start = bool(tok) and tok[-1] in ".!?;:"
    return out


def norm_word(word):
    """Light inflectional normalisation: the word's lemma key.

    Only inflection is removed (plural, -ed, -ing, a final silent ``e``)
    plus an irregular table.  Derivational endings such as ``-ly`` are kept:
    ``hardly`` is not ``hard``, and that difference is exactly a meaning
    change the gate must not wave through.
    """
    w = (word or "").lower()
    if not w.isalpha():
        return w
    if w in _IRREGULAR:
        w = _IRREGULAR[w]
    else:
        if w.endswith("'s"):
            w = w[:-2]
        if w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith("es") and len(w) > 4:
            base = w[:-2]
            w = base if base.endswith(("s", "x", "z", "ch", "sh")) else w[:-1]
        elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            w = w[:-1]
        if w.endswith("ing") and len(w) > 5:
            w = w[:-3]
        elif w.endswith("ed") and len(w) > 4:
            w = w[:-2]
        if len(w) >= 2 and w[-1] == w[-2] and w[-1] not in "aeiou":
            w = w[:-1]
    return w[:-1] if w.endswith("e") and len(w) > 3 else w


SYNONYMS = {}
for _a, _b, _why in _SYNONYM_PAIRS:
    _ka, _kb = norm_word(_a), norm_word(_b)
    SYNONYMS.setdefault(_ka, set()).add(_kb)
    SYNONYMS.setdefault(_kb, set()).add(_ka)
SYNONYMS = {k: frozenset(v) for k, v in SYNONYMS.items()}


def _capitalised(word):
    return bool(word) and word[0].isupper()


def _acronym(word):
    return len(word) >= 2 and word.isupper()


def _mixed_case(word):
    return any(c.isupper() for c in word[1:])


def _established(tokens):
    """Surface words and lemmas the text itself uses in lowercase.

    A capitalised word is a proper noun only when the text has no ordinary
    lowercase use of it.  ``Bash`` qualifies; ``Python`` in a source that
    also writes ``python`` does not, so a rendering may move or recase it.
    Established forms come from lowercase tokens only: a mid-sentence
    capital (``Unix``) is itself the proper-noun evidence.
    """
    surface, lemmas = set(), set()
    for t in tokens:
        if t.kind == "word" and t.text.islower():
            surface.add(t.text)
            lemmas.add(norm_word(t.text))
    return surface, lemmas


def _is_proper(t, established_surface, established_lemmas):
    word = t.text
    if t.kind != "word" or not _capitalised(word):
        return False
    low = word.lower()
    if low in STOPWORDS:
        return False
    if _acronym(word) or _mixed_case(word):
        return True
    if low in established_surface:
        return False
    lem = norm_word(low)
    if lem in established_lemmas:
        return False
    if SYNONYMS.get(lem, frozenset()) & established_lemmas:
        return False
    return True


_ANCHOR_KINDS = frozenset(("date", "num", "cur", "code"))


def anchors(text, reference=None):
    """Tier A anchors of ``text`` as a multiset of (kind, verbatim) pairs.

    ``reference`` is the source span: it decides whether a capitalised word
    is a proper noun (the candidate is judged against the source's own
    lowercase vocabulary, so a reordered first word is not mistaken for a
    new name).
    """
    toks = _tokens(text)
    ref = _tokens(reference) if reference is not None else toks
    return anchors_tokens(toks, ref)


def negation_parity(text):
    """0 for an affirmative span, 1 for a negated one (cue count mod 2).

    Negation is a status, not a word: the surface cue may change
    (``not`` -> ``never``) as long as the polarity does not.  ``not only``
    is not a negation and is subtracted before the parity is taken.
    """
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", (text or "").lower())
    count = sum(1 for w in words
                if w.endswith("n't") or w in _NEGATION_CUES)
    count -= sum(1 for i in range(len(words) - 1)
                 if words[i] == "not" and words[i + 1] == "only")
    return count % 2


def _tier_b_ok(cand_tokens, src_tokens):
    """Every candidate content word is licensed by the source or the map."""
    src_surface = {t.text.lower() for t in src_tokens if t.kind == "word"}
    src_lemmas = {norm_word(w) for w in src_surface}
    for t in cand_tokens:
        if t.kind != "word":
            continue
        low = t.text.lower()
        if low in STOPWORDS or low in GLUE:
            continue
        if low in src_surface:
            continue
        lem = norm_word(low)
        if lem in src_lemmas:
            continue
        if SYNONYMS.get(lem, frozenset()) & src_lemmas:
            continue
        return False
    return True


def grounded(candidate, source):
    """True when ``candidate`` says nothing ``source`` does not already say.

    Three conditions, all required: the Tier A anchor multiset is equal,
    negation polarity is unchanged, and every Tier B content word is either
    in the source or a curated synonym of one.  A failure is a rejection,
    never a repair.
    """
    cand = _tokens(candidate)
    src = _tokens(source)
    if anchors_tokens(cand, src) != anchors_tokens(src, src):
        return False
    if negation_parity(candidate) != negation_parity(source):
        return False
    return _tier_b_ok(cand, src)


def anchors_tokens(cand_tokens, reference_tokens):
    """``anchors`` for already-tokenised input (avoids re-tokenising)."""
    est_surface, est_lemmas = _established(reference_tokens)
    out = []
    for t in cand_tokens:
        if t.kind in _ANCHOR_KINDS:
            if t.kind == "code" and t.text.lower() in _NOT_CODE:
                continue
            out.append((t.kind, t.text))
        elif _is_proper(t, est_surface, est_lemmas):
            out.append(("word", t.text))
    return Counter(out)
