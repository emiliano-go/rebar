"""A paragraph, not a quote: role + company + scale + distinctive deeds + family.

The model cannot write (free generation collapses to "Sentai Sentai ..."), so the paragraph is
COMPOSED. What makes it read as thought rather than copying is that half the clauses are DERIVED
facts that appear in no single verse: how many verses name him, which people he is mentioned beside,
and which of his deeds are distinctive rather than ubiquitous.
"""
import re, sys
from collections import Counter, defaultdict

verses = [v.strip() for v in open("_paper/kjv.txt", encoding="utf-8").read().split("\n") if v.strip()]
NAME = re.compile(r"\b([A-Z][a-z]{2,})\b")
STOP = {"And", "But", "For", "Then", "Now", "So", "Behold", "Yet", "Thus", "Therefore", "Wherefore",
        "Moreover", "Also", "If", "When", "As", "It", "He", "She", "They", "I", "We", "Ye", "Thou",
        "The", "This", "That", "These", "Those", "Unto", "And", "LORD", "God", "Israel", "Egypt"}
ROLE_WORDS = ("apostle", "prophet", "king", "priest", "shepherd", "father", "mother", "son",
              "daughter", "wife", "husband", "servant", "disciple", "judge", "scribe", "builder",
              "man", "woman", "teacher", "brother", "sister", "captain", "ruler", "child")
VERBS = ("said spake went came took gave made called answered told slew smote built builded killed "
         "healed baptized baptised loved feared followed served saw found met brought sent cast "
         "arose departed returned wept prayed preached denied walked rebuked").split()

def names_in(v):
    return {m.group(1) for m in NAME.finditer(v)} - STOP

def profile(name, index=None):
    # index: optional name -> verses map. Without it this rescans all 31k verses per call,
    # which is fine for one entity and quadratic for a corpus.
    if index is not None:
        vs = index.get(name, [])
    else:
        vs = [v for v in verses if re.search(r"\b%s\b" % name, v)]
    roles, rels, deeds, company = [], [], [], Counter()
    for v in vs:
        for o in names_in(v):
            if o != name:
                company[o] += 1
        for m in re.finditer(r"\b%s\b\s+(?:was|is)\s+(?:a|an|the)\s+([a-z][a-z ]{2,59})" % name, v):
            roles.append(m.group(1).strip())
        for m in re.finditer(r"\b%s\b\s+(?:thy|your|his|her|their|my|our)\s+([a-z]+)" % name, v):
            if m.group(1) in ROLE_WORDS:
                roles.append(m.group(1))
        for m in re.finditer(r"\b%s\b,\s+(?:the|an?)\s+([a-z]+(?: of [A-Z][a-z]+)?)" % name, v):
            roles.append(m.group(1))
        # "Moses the servant of God": no comma, no copula, but it is the text's own title
        for m in re.finditer(r"\b%s\s+the\s+([a-z]+)" % name, v):
            if m.group(1) in ROLE_WORDS:
                roles.append(m.group(1))
        for rel in ("father", "mother", "son", "daughter", "wife", "husband", "brother", "sister"):
            m = re.search(r"\b%s\b(?:\s+\w+){0,2}?\s+(?:was|is|,)\s+(?:the\s+)?%s\s+of\s+([A-Z][a-z]+)"
                          % (name, rel), v)
            if m and m.group(1) != name:
                rels.append((rel, m.group(1)))
        for verb in VERBS:
            m = re.search(r"\b%s\b[^.,;:]{0,24}?\b%s\b\s+([^.,;:]{3,60})" % (name, verb), v)
            if m:
                gap = v[m.start():m.start(1)]
                if re.search(r"\b(he|she|they|him|her)\b", gap) or len(names_in(gap)) > 1:
                    continue
                deeds.append((verb, m.group(1).strip()))
    # rarity of each verb across the whole corpus -> distinctive deeds first
    verb_doc = Counter()
    for v in verses:
        for w in set(re.findall(r"[a-z]+", v)):
            if w in VERBS:
                verb_doc[w] += 1
    # Rank for SIGNIFICANCE, not rarity. Pure rarity surfaced "gave to Ornan six hundred
    # shekels" over "slew the Philistine". Famed verbs and named objects score highest.
    FAMED = {"slew": 3, "smote": 3, "built": 3, "builded": 3, "healed": 3, "denied": 3,
             "baptized": 3, "baptised": 3, "prayed": 2, "preached": 2, "arose": 2,
             "departed": 1, "cast": 2, "called": 1, "anointed": 3, "led": 2}
    scored = []
    for vb, rest in deeds:
        if len(rest) >= 55:
            rest = re.sub(r"\s+\w{1,8}$", "", rest).strip(" ,;")  # only when the capture cap cut a word
        person = 2.0 if (names_in(rest) - {"LORD", "God"}) else 0.0
        score = FAMED.get(vb, 0) + person + 0.5 * (verb_doc.get(vb, 0) < 200) - len(rest) / 120.0
        scored.append((score, vb, rest))
    scored.sort(reverse=True)
    seen = set()
    dedup = []
    for sc, vb, rest in scored:
        if rest in seen:
            continue
        seen.add(rest)
        dedup.append((sc, vb, rest))
    scored = dedup
    return {"n": len(vs), "roles": roles, "rels": rels, "company": company,
            "deeds": [(s[1], s[2]) for s in scored]}

def paragraph(name):
    p = profile(name)
    if p["n"] == 0:
        return None
    lines = []
    RANK = {"apostle": 0, "prophet": 0, "king": 0, "priest": 0, "judge": 0, "disciple": 0,
            "shepherd": 0, "builder": 0, "father": 1, "mother": 1, "son": 2, "daughter": 2,
            "wife": 2, "servant": 3, "man": 4, "woman": 4}
    roles = sorted([r for r in set(p["roles"]) if r.split()[0] in RANK],
                   key=lambda r: (RANK[r.split()[0]], -len(r)))
    head = "%s" % name
    if not roles and p["rels"]:
        rel0, other0 = p["rels"][0]
        roles = [rel0]
    if roles:
        r0 = roles[0]
        art = "" if r0.split()[0] in ("a", "an", "the") else ("an " if r0[0] in "aeiou" else "a ")
        head += " was %s%s" % (art, r0)
    lines.append(head + ".")
    top = [n for n, _ in p["company"].most_common(3)]
    if top:
        lines.append("%s is named in %d verses, most often beside %s."
                     % (name, p["n"], ", ".join(top[:-1]) + (" and " if len(top) > 1 else "") + top[-1]))
    FEMALE = {"Sarah", "Rebekah", "Rachel", "Leah", "Hannah", "Ruth", "Esther", "Mary",
              "Martha", "Dinah", "Miriam", "Deborah", "Hagar"}
    pron = "she" if name in FEMALE else "he"
    if p["deeds"]:
        d = ["%s %s" % (vb, rest) for vb, rest in p["deeds"][:3]]
        body = ", ".join(d[:-1]) + (", and " if len(d) > 1 else "") + d[-1]
        lines.append("What %s is recorded as doing includes %s." % (pron, body))
    if p["rels"]:
        rel, other = p["rels"][0]
        lines.append("%s was the %s of %s." % (name, rel, other))
    return " ".join(lines)

for name in ("Peter", "Abraham", "Moses", "Jonah", "David", "Noah", "Sarah", "Paul"):
    print("\n" + "=" * 74)
    print(paragraph(name))
