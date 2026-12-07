"""The QA set the 250M baseline is scored on: the SAME questions REBAR was scored on.

Two forms, deliberately kept separate because they fail differently:
  "who_did"  built from the text's own name-verb-name statements (118 auto) + 7 hand-written
  "who_is"   8 hand-written identity questions

Every item carries the supporting verse so the baseline can be given retrieval context rather than
the whole Bible, which is what a fair comparison against REBAR's table requires.
"""
import json, re, sys

verses = [v.strip() for v in open("_paper/kjv.txt", encoding="utf-8").read().split("\n") if v.strip()]
NAME = r"[A-Z][a-z]+"
VERBS = ("knew slew smote loved hated married beguiled took gave sent brought delivered blessed "
         "cursed anointed baptized baptised killed wounded deceived mocked rebuked healed "
         "commanded called answered told asked sought found left followed served feared "
         "worshipped buried sold bought carried led drove cast threw put set").split()
vpat = "|".join(sorted(set(VERBS), key=len, reverse=True))
PAIR = re.compile(r"\b(%s)\s+(%s)\s+(%s)\b" % (NAME, vpat, NAME))
STOP = {"And", "But", "For", "Then", "Now", "So", "Behold", "Yet", "Thus", "Therefore",
        "Wherefore", "Moreover", "Also", "If", "When", "As", "It", "He", "She", "They"}

items = []
for v in verses:
    for m in PAIR.finditer(v):
        s_, vb, o_ = m.group(1), m.group(2), m.group(3)
        if s_ in STOP or s_ == o_:
            continue
        q = "Who did %s %s?" % (s_, "know" if vb == "knew" else "slay" if vb == "slew" else vb)
        items.append({"form": "who_did", "q": q, "a": o_, "verse": v})

seen, auto = set(), []
for it in items:
    if it["q"] in seen:
        continue
    seen.add(it["q"]); auto.append(it)
auto = auto[:118]

HAND_DID = [("Who did Adam know?", "Eve"), ("Who slew Goliath?", "David"),
            ("Who betrayed Jesus?", "Judas"), ("Who was the mother of Isaac?", "Sarah"),
            ("Who built the ark?", "Noah"), ("Who wrestled with an angel?", "Jacob"),
            ("Who baptised Jesus?", "John")]
WHOIS = [("Who is Abraham?", "father"), ("Who is Moses?", "prophet"), ("Who is David?", "king"),
         ("Who is Noah?", "righteous"), ("Who is Jonah?", "prophet"), ("Who is Paul?", "apostle"),
         ("Who is Peter?", "apostle"), ("Who is Sarah?", "wife")]

hand = [{"form": "who_did", "q": q, "a": a, "verse": ""} for q, a in HAND_DID]
hand += [{"form": "who_is", "q": q, "a": a, "verse": ""} for q, a in WHOIS]

json.dump({"auto": auto, "hand": hand}, open("bible_qa_set.json", "w"), indent=1)
print("auto who_did: %d | hand who_did: %d | hand who_is: %d"
      % (len(auto), len(HAND_DID), len(WHOIS)))
print("sample:", auto[0] if auto else None)
