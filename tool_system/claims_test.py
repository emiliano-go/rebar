"""Claim extraction and claim-evidence gates.

The claim record is the unit the structured memory is built from, so the
first block names one mechanism per gate: schema normalisation, the OpenIE
candidate generator (the high-recall half), rule provenance, modality,
corrections and quantities. The second block drives the same extractor
through the ledger: the claim log is kept per document, survives a JSON
round trip, a sequential re-ingest replaces exactly the re-read document,
and ``evidence`` renders the matching sentences back for the reader without
duplicating a retrieved turn or admitting a hypothetical.

Synthetic archives only, in the turn-heading shape the ingest writes; no
dataset, no answer text.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "organ", "consumer"))
sys.path.insert(0, os.path.join(ROOT, "model"))

from organ.consumer import claim_rules as CR          # noqa: E402
from organ.consumer import ledger as LG              # noqa: E402
from organ.consumer.claims import (Claim, normalise_surface,  # noqa: E402
                                  resolve_stream)
from organ.consumer.ingest import session_markdown    # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %-58s %s" % ("PASS" if ok else "FAIL", name, str(note)[:120]))
    if not ok:
        fails += 1


def claims(text, speaker="user", day="2023-02-01", turn=0):
    return CR.extract_claims(text, session_id="s1", session_date=day,
                             turn=turn, speaker=speaker)


def build(docs):
    """[(doc_id, date, turns)] -> LedgerIndex through the real ingest shape."""
    items = []
    for doc_id, date, turns in docs:
        raw = session_markdown(doc_id, date, turns)
        items.append((doc_id, raw.decode("latin-1")
                      if isinstance(raw, (bytes, bytearray)) else str(raw)))
    led = LG.LedgerIndex()
    led.add_documents(items)
    return led


# ---- schema --------------------------------------------------------------
gate("schema: case/determiner/plural are one surface",
     normalise_surface("My Sister") == normalise_surface("sisters"))

# ---- sentence splitting, in every language the archive holds ------------
got = CR.sentences("Hola. ¿Qué tal? Bien.")
gate("sentences: Spanish opening marks start a sentence",
     got == ["Hola.", "¿Qué tal?", "Bien."], got)
got = CR.sentences("La Sra. Gómez firmó el contrato. Vence en marzo.")
gate("sentences: a Spanish title does not split a name",
     got == ["La Sra. Gómez firmó el contrato.", "Vence en marzo."], got)
got = CR.sentences("M. Dupont arrive. Mme. Martin part.")
gate("sentences: French titles stay inside their sentence", len(got) == 2, got)

# ---- OpenIE --------------------------------------------------------------
cl = CR.clauses("The Plesiosaur had a blue scaly body.")
gate("openie: finds the main verb 'had'", cl and cl[0]["verb"] == "had",
     repr(cl))
cl = CR.clauses("The stand mixer had 550 watts.")
gate("openie: prefers 'had' over the noun 'stand'",
     cl and cl[0]["verb"] == "had", repr(cl))
cl = CR.clauses("6S is implemented in the SIAC_GEE tool.")
gate("openie: keeps the copula for a passive",
     cl and cl[0]["verb"] == "is", repr(cl))
gate("openie: a question is not a clause",
     CR.clauses("What is the capital of Peru?") == [])

# ---- rules v1 ------------------------------------------------------------
got = claims("My sister is Anna. She works at Acme Health.")
gate("rules: a named relation is extracted",
     any(c.entity == "sister" and "anna" in str(c.value).lower()
         for c in got), str([(c.predicate, c.value) for c in got]))
gate("rules: every claim keeps provenance",
     bool(got) and all(c.session_id == "s1" and c.extractor
                       and c.sentence and c.span_start is not None
                       for c in got),
     str([(c.extractor, c.span_start) for c in got]))
direct = claims("I spent $120 on repairs.")
gate("rules: money stays a typed quantity",
     any(c.quantity == 120 and c.unit == "USD" for c in direct),
     str([(c.quantity, c.unit) for c in direct]))
planned = claims("I am planning to go to a concert next month.")
gate("modality: a plan is kept and marked planned",
     any(c.modality == "planned" for c in planned),
     str([(c.kind, c.modality) for c in planned]))
hypo = claims("If I had a boat, I would sail to Hawaii.")
gate("modality: a hypothetical is marked and down-weighted",
     any(c.modality == "hypothetical" and c.confidence <= 0.2 for c in hypo),
     str([(c.kind, c.modality, c.confidence) for c in hypo]))
corr = claims("My favorite color is green. Actually, my favorite color is blue.")
gate("correction: a corrected statement carries the cue",
     any(c.attrs.get("correction") for c in corr),
     str([(c.value, c.attrs) for c in corr]))
qty = claims("I read 3 books and spent 2 hours on it.")
gate("quantities: count and duration keep their units",
     any(c.quantity == 3 and c.unit == "book" for c in qty)
     and any(c.quantity == 2 and c.unit == "hours" for c in qty),
     str([(c.quantity, c.unit) for c in qty]))

# ---- aliases -------------------------------------------------------------
c1 = Claim(kind="attribute", text="My sister is Anna.", entity="sister",
           predicate="name", value="Anna", session_id="s1",
           session_date="2023-01-01", turn=0, speaker="user")
c2 = Claim(kind="attribute", text="She works at Acme Health.", entity="She",
           predicate="workplace", value="Acme Health", session_id="s1",
           session_date="2023-01-01", turn=1, speaker="user")
resolve_stream([c1, c2])
gate("alias: 'she' resolves to the named person", c2.entity == "Anna",
     c2.entity)
c3 = Claim(kind="attribute", text="She moved to Denver.", entity="She",
           predicate="city", value="Denver", session_id="s2",
           session_date="2023-02-01", turn=0, speaker="user")
resolve_stream([c1, c3])
gate("alias: a pronoun does not cross a session", c3.entity == "She",
     c3.entity)

# ---- ledger --------------------------------------------------------------
CONV = [
    ("s1", "2023/05/01 (Mon) 10:00", [
        {"role": "user",
         "content": "My sister is Anna. She works at Acme Health."},
        {"role": "user", "content": "I bought a bike helmet for $120."},
        {"role": "assistant",
         "content": "Anna sounds great - your helmet was $120, noted!"},
    ]),
    ("s2", "2023/06/10 (Sat) 09:00", [
        {"role": "user",
         "content": "My favorite color is green. If I had a boat, I would "
                    "sail to Hawaii."},
    ]),
]
led = build(CONV)
gate("ledger: the claim log is kept beside the entries",
     bool(led.claims) and bool(led.entries), (len(led.claims), len(led.entries)))
gate("ledger: every claim names its document",
     all((c.attrs or {}).get("doc_id") in ("s1", "s2") for c in led.claims))
gate("ledger: assistant claims are kept unfiltered",
     any(c.speaker == "assistant" for c in led.claims),
     str([(c.speaker, c.text[:40]) for c in led.claims if c.speaker ==
          "assistant"][:3]))
back = LG.LedgerIndex.from_dict(json.loads(json.dumps(led.to_dict())))
gate("ledger: the claim log survives a JSON round trip",
     [c.text for c in back.claims] == [c.text for c in led.claims]
     and len(back.entries) == len(led.entries))
gate("ledger: evidence is deterministic",
     led.evidence("Where does my sister work?")
     == back.evidence("Where does my sister work?"))
rows = led.evidence("bike helmet")
gate("evidence: a matching claim is rendered as its sentence",
     rows and rows[0]["text"] == "I bought a bike helmet for $120.",
     str([(r["text"][:50], r["score"]) for r in rows[:3]]))
gate("evidence: a rendered claim keeps speaker and date",
     rows and rows[0]["speaker"] == "user" and rows[0]["date"],
     str(rows[:1]))
gate("evidence: an unrelated question renders nothing",
     led.evidence("What is the airspeed of a swallow?") == [])
gate("evidence: a hypothetical is not evidence",
     all("Hawaii" not in r["text"]
         for r in led.evidence("sail boat Hawaii")),
     str([r["text"][:50] for r in led.evidence("sail boat Hawaii")]))

# sequential ingest: s1 re-read, s2 kept
led.add_documents([CONV[0][0] and (
    "s1", session_markdown(*CONV[0]).decode("latin-1"))])
gate("ingest: a re-read document replaces its claims",
     len([c for c in led.claims if c.attrs.get("doc_id") == "s1"])
     == len([c for c in build([CONV[0]]).claims]),
     len([c for c in led.claims if c.attrs.get("doc_id") == "s1"]))
gate("ingest: a sequential ingest keeps the other document",
     any(c.attrs.get("doc_id") == "s2" for c in led.claims)
     and any(e["evidence_span"].get("doc_id") == "s2" for e in led.entries))

print()
if fails:
    print("CLAIMS-FAILED (%d failed)" % fails)
    sys.exit(1)
print("CLAIMS-OK")
