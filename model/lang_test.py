"""One install, one language: the pack is chosen at start and refuses quietly.

Four things are measured here, because each has a way of going wrong that is
invisible until a person asks a question in the wrong language:

- English still classifies exactly as it did when the phrases were inline, so
  moving the words into a pack did not move the behaviour;
- a code that is not shipped refuses at import rather than falling back to
  English, checked through a real process because that is where an install
  setting actually gets read;
- every pack declares every marker qtype reads, so shipping a language later is
  a one line change in SHIPPED instead of a hunt for an AttributeError at
  question time;
- the deferred Spanish pack is measured over a Spanish battery rather than
  described, because "present but not shipped" said nothing about whether the
  work was any good. It read twelve of sixteen before this measurement existed:
  verify, diff and expire were empty lists and one verb was missing.

Run: python3 lang_test.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebar_lang
import rebar_lang.es as es
import consumer_extract as ce

ok = True


def check(name, cond, note=""):
    global ok
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:110]))
    ok = ok and bool(cond)


# --- 1. the install's language is chosen once, and English is the default ----
saved = os.environ.pop("REBAR_LANG", None)
try:
    check("english is the default", rebar_lang.code() == "en", rebar_lang.code())
    pack = rebar_lang.load()
    check("the default pack loads", hasattr(pack, "WHATIS"))
    check("english ships", "en" in rebar_lang.SHIPPED, rebar_lang.SHIPPED)

    # --- 2. an unshipped code refuses, it does not fall back to English ------
    for bad in ("xx", "es"):
        try:
            rebar_lang.load(bad)
            check("REBAR_LANG=%s refuses" % bad, False, "loaded silently")
        except ValueError as e:
            check("REBAR_LANG=%s refuses" % bad, "not a shipped language pack" in str(e),
                  str(e)[:88])
finally:
    if saved is not None:
        os.environ["REBAR_LANG"] = saved

# --- 3. the refusal happens where the install setting is read ---------------
env = dict(os.environ, REBAR_LANG="es")
p = subprocess.run([sys.executable, "-c", "import consumer_extract"],
                   cwd=HERE, env=env, capture_output=True, text=True, timeout=120)
check("a Spanish install refuses at import", p.returncode != 0,
      (p.stderr.strip().splitlines() or ["no error"])[-1][:88])
check("the refusal names what ships", "shipped: en" in p.stderr, p.stderr[-90:].strip())

# --- 4. English behaviour is the behaviour, not a rewrite -------------------
CASES = [
    # the document arm still owns a named document
    ("Find the document where I discussed the warranty.", "doc"),
    ("Which file talks about the delivery?", "doc"),
    ("Is it true that the warranty covers parts?", "verify"),
    ("What changed between the two quotes?", "diff"),
    # a stated expiry outranks the time interrogative, as before
    ("When does the subscription expire?", "expire"),
    # the time arm outranks a content word: "charge" is money, but "when" wins
    ("When is the plumber charge?", "date"),
    ("How much is the plumber charge?", "money"),
    ("How much did I spend in total?", "sum"),
    ("What is the name of my vet?", "name"),
    # a specialised interrogative owns its content word
    ("What is the delivery date?", "date"),
    ("Draft me the architecture of the ingest path.", "diagram"),
    ("What is a monad?", "whatis"),
    ("Where is the kettle element?", "whatis"),
    ("Where was the insurance card?", "whatis"),
    ("Explain the warranty.", "whatis"),
    ("Tell me more about the warranty.", "whatis"),
    # the arm stays narrow: an opinion is not a definition
    ("Which is better, the kettle or the fridge?", "unknown"),
]
wrong = [(q, want, ce.qtype(q)) for q, want in CASES if ce.qtype(q) != want]
check("english classifies as it did before the move", not wrong, wrong[:3])

# --- 5. a pack declares everything qtype reads ------------------------------
REQUIRED = ("DOC", "VERIFY", "DIFF", "EXPIRE", "DATE", "MONEY", "SUM", "NAME",
            "DATE_AGAIN", "DIAGRAM_NOUN", "DIAGRAM_LATE", "DRAW", "WHATIS")
for label, mod in (("english", pack), ("deferred spanish", es)):
    missing = [n for n in REQUIRED if not hasattr(mod, n)]
    check("%s declares every marker qtype reads" % label, not missing, missing)
check("the deferred pack is not shipped", "es" not in rebar_lang.SHIPPED,
      rebar_lang.SHIPPED)

# --- 6. the Spanish pack is measured, not described --------------------------
# A Spanish install today reads the shape of none of these: the shipped pack is
# English and every marker is an English word. The deferred pack reads them, and
# the number is the point - "present but not shipped" without a measure says
# nothing about whether the work was any good. Questions are folded the way the
# answer path folds them before classifying, because that is where they are read.
ES_CASES = [
    # money owns its own interrogatives, and an aggregate narrows them
    ("¿Cuánto gasté en total?", "sum"),
    ("cuánto cuesta el gas", "money"),
    ("cuánto gasté en el supermercado", "money"),
    # time before any content word
    ("¿Cuándo compré la leche?", "date"),
    ("cuando es la reunion", "date"),
    # a named document is a file back, not a topic
    ("¿Qué documento habla de la garantía?", "doc"),
    ("cual archivo habla de la entrega", "doc"),
    # who and what-is
    ("¿Cuál es el nombre de mi veterinario?", "name"),
    ("quien es mi veterinario", "name"),
    ("qué es una monada", "whatis"),
    ("dónde está la pava", "whatis"),
    ("explícame la garantía", "whatis"),
    # a deliverable noun outranks a definition
    ("dibújame la arquitectura", "diagram"),
    # the three shapes that claimed nothing at all
    ("¿Cuándo vence la suscripción?", "expire"),
    ("¿Es cierto que la garantía cubre piezas?", "verify"),
    ("¿Qué cambió entre las dos cotizaciones?", "diff"),
]


def classified(pack):
    # qtype's pack global lives in its defining module (consumer_text after
    # the consumer_extract split); set it there, not on the re-exporter
    mod = sys.modules[ce.qtype.__module__]
    had = mod._L
    mod._L = pack
    try:
        return [ce.qtype(ce._fold(q)) for q, _ in ES_CASES]
    finally:
        mod._L = had


got_es = classified(es)
got_en = classified(pack)
misses = [(q, want, got) for (q, want), got in zip(ES_CASES, got_es)
          if got != want]
check("the deferred pack reads every Spanish shape", not misses,
      "%d/%d, misses %s" % (len(ES_CASES) - len(misses), len(ES_CASES),
                            misses[:3]))
en_hits = sum(1 for (q, want), got in zip(ES_CASES, got_en) if got == want)
check("an English install reads none of them", en_hits == 0,
      "%d of %d" % (en_hits, len(ES_CASES)))
check("the shapes that were empty lists now name something",
      all(len(getattr(es, n)) for n in ("VERIFY", "DIFF", "EXPIRE")),
      {n: len(getattr(es, n)) for n in ("VERIFY", "DIFF", "EXPIRE")})

print("LANG-TEST %s" % ("PASS" if ok else "FAILS"))
sys.exit(0 if ok else 1)
