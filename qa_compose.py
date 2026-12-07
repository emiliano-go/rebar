"""Full-sentence Bible answers composed from extracted facts.

For a person, gather three kinds of data and compose one sentence:
  role       "Peter, an apostle of Jesus Christ"        -> "an apostle of Jesus Christ"
  relations  "X the father of Y" / "Y the son of X"     -> (father of, Y)
  deeds      "X healed a lame man"                      -> "healed a lame man"
"""
import re, sys
from collections import defaultdict

verses = [v.strip() for v in open("_paper/kjv.txt", encoding="utf-8").read().split("\n") if v.strip()]
NAME = r"[A-Z][a-z]+"
ROLE_WORDS = ("apostle", "prophet", "king", "priest", "shepherd", "father", "mother", "son",
              "daughter", "wife", "husband", "servant", "disciple", "judge", "scribe",
              "builder", "man", "woman", "teacher", "brother", "sister", "captain", "ruler")
REL_WORDS = ("father", "mother", "son", "daughter", "wife", "husband", "brother", "sister")
VERBS = ("said spake went came took gave made called answered told slew smote built builded "
         "killed healed baptized baptised loved feared followed served saw found met "
         "brought sent cast arose departed returned wept prayed preached denied").split()

ROLE_AFTER = re.compile(r"\b(%s)\b[,]?\s+(?:who is |which is |the |an |a )?(\w+(?: of %s)?)"
                        % (NAME, NAME))
APPOS_RIGHT = re.compile(r"\b(%s),\s+(?:the|an?)\s+([a-z]+(?: of %s)?)" % (NAME, NAME))
THE_ROLE = re.compile(r"\b(%s)\s+the\s+([a-z]+)" % NAME)

def profile(name):
    out = {"roles": [], "relations": [], "deeds": []}
    for v in verses:
        if not re.search(r"\b%s\b" % name, v):
            continue
        # role: "Name, an apostle of Jesus Christ" (strongest), then "Name the prophet"
        # possessive role: the KJV says "Abraham THY FATHER", not "Abraham was the father
        # of ...". Without this, Abraham and Sarah produced nothing at all.
        for m in re.finditer(r"\b%s\b\s+(?:thy|your|his|her|their|my|our)\s+([a-z]+)"
                             % name, v):
            if m.group(1) in ROLE_WORDS:
                out["roles"].append(m.group(1))
        # copula role: "Noah was a just man", "Abraham was a father of many nations"
        for m in re.finditer(r"\b%s\b\s+(?:was|is)\s+(?:a|an|the)\s+([a-z][a-z ]{2,59})" % name, v):
            phr = m.group(1).strip()
            # accept any copula predicate: "Noah was a just man" was rejected because
            # "just" is not in ROLE_WORDS, which dropped Noah's only description.
            if phr.split()[0] not in ("hundred", "thousand", "good", "great"):
                out["roles"].append(phr)
        for pat in (APPOS_RIGHT, THE_ROLE):
            for m in pat.finditer(v):
                if m.group(1) != name:
                    continue
                phrase = m.group(2).strip()
                if phrase.split()[0] in ROLE_WORDS:
                    out["roles"].append(phrase)
        # relations: the relation must attach to THIS name with no other capitalised
        # name in the gap. Without that, "Milcah ... sister of Nebajoth" was attributed
        # to Abraham (measured: Abraham -> "sister of Nebajoth").
        for rel in REL_WORDS:
            # a COPULA is required: "Sarah SAW the son of Hagar" is not Sarah's relation.
            strict = (r"\b%s\b(?:\s+\w+){0,2}?\s+(?:was|is|,)\s+(?:the\s+)?%s\s+of\s+(%s)"
                      % (name, rel, NAME))
            m = re.search(strict, v)
            if m:
                out["relations"].append((rel + " of", m.group(1)))
            # reverse direction: "A was the son of NAME" says NAME is A's PARENT.
            # Recording it as "NAME is the son of A" inverted the meaning and produced
            # "Sarah was son of Hagar" from "Hagar ... her son".
            rev = (r"\b(%s)\s+(?:was\s+)?(?:the\s+)?%s\s+of\s+%s\b" % (NAME, rel, name))
            m = re.search(rev, v)
            if m and m.group(1) != name:
                if rel in ("father", "mother"):
                    out["relations"].append((rel + " of", m.group(1)))
                else:
                    out["relations"].append(("parent of", m.group(1)))
        # deed: Name <verb> <phrase to end of clause>
        for verb in VERBS:
            m = re.search(r"\b%s\b[^.,;:]{0,24}?\b%s\b\s+([^.,;:]{3,50})" % (name, verb), v)
            if m:
                gap = v[m.start():m.start(1)]
                # a pronoun or another name between the subject and the verb means the
                # deed may belong to someone else
                if re.search(r"\b(he|she|they|him|her)\b", gap):
                    continue
                if len(re.findall(r"\b%s\b" % NAME, gap)) > 1:
                    continue
                out["deeds"].append("%s %s" % (verb, m.group(1).strip()))
    for k in out:
        seen, uniq = set(), []
        for x in out[k]:
            if x not in seen:
                seen.add(x); uniq.append(x)
        out[k] = uniq
    return out

def compose(name, p):
    if not (p["roles"] or p["relations"] or p["deeds"]):
        return None
    parts = []
    # rank by specificity: "David thy servant" is how the text addresses him, but
    # "king" is what he is. "servant" wins only when nothing better exists.
    RANK = {"apostle": 0, "prophet": 0, "king": 0, "priest": 0, "judge": 0, "disciple": 0,
            "shepherd": 0, "builder": 0, "scribe": 0, "teacher": 0,
            "father": 1, "mother": 1, "son": 2, "daughter": 2, "wife": 2, "husband": 2,
            "brother": 2, "sister": 2, "servant": 3, "man": 4, "woman": 4}
    ROLES = sorted([r for r in p["roles"] if r.split()[0] in RANK],
                   key=lambda r: (RANK[r.split()[0]], -len(r)))
    def article(phr):
        # keep captured phrases inside the regex word budget; never cut mid-word
        phr = re.sub(r"\s+\w{1,2}$", "", phr).strip().rstrip(" ,;")
        if phr.split()[0] in ("a", "an", "the"):
            return phr
        return ("an " if phr[0] in "aeiou" else "a ") + phr
    if ROLES:
        parts.append("%s was %s" % (name, article(ROLES[0])))
    elif p["roles"]:
        parts.append("%s was %s" % (name, article(p["roles"][0])))
    elif p["relations"]:
        rel, other = p["relations"][0]
        parts.append("%s was %s %s" % (name, rel, other))
    else:
        parts.append("%s" % name)
    sent = parts[0]
    FEMALE = {"Sarah", "Rebekah", "Rachel", "Leah", "Hannah", "Ruth", "Esther", "Mary",
              "Martha", "Rachel", "Dinah", "Miriam", "Deborah", "Hagar"}
    pron = "she" if name in FEMALE else "he"
    if p["deeds"]:
        d = p["deeds"][:2]
        if len(d) == 1:
            sent += ", and %s %s" % (pron, d[0])
        else:
            sent += ", and %s %s and %s" % (pron, d[0], d[1])
    if p["relations"]:
        rel, other = p["relations"][0]
        tail = "%s was the %s %s" % (name, rel, other)
        if tail.split()[2] == tail.split()[-1] and rel in ("parent of",):
            tail = "one of his children was %s" % other
        if not sent.rstrip().endswith(name):
            sent += "; " + tail
    return sent.rstrip(" ,;") + "."

for name in ("Peter", "Abraham", "Moses", "Jonah", "David", "Noah", "Sarah", "Paul"):
    p = profile(name)
    s = compose(name, p)
    print("\n%s" % ("=" * 68))
    print(s if s else "(nothing found)")
    print("  roles:     %s" % (p["roles"][:3] or "-"))
    print("  relations: %s" % (p["relations"][:3] or "-"))
    print("  deeds:     %s" % (p["deeds"][:3] or "-"))
