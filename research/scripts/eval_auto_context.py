"""Can the hierarchy produce the context hint itself?

The 21% -> 73.5% jump used the QUESTION'S OWN PASSAGE as the hint, which is oracle information. The
honest question is whether the system can generate a usable hint unaided: retrieve the best section
(64 KB) with TF-IDF, use its text as the context, and let disambiguation work inside it.

Three points on one curve:
  no hint            - abstains on 74% of questions
  AUTO hint (section) - the system chooses the hint itself
  passage hint       - oracle, upper bound
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import RebarSystem

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
S = RebarSystem(doc)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]
TILE, TPS = 1024, 64

def auto_hint(q):
    """Top section's text, chosen by the section index - no oracle information."""
    sq = S.lex.sect_vec.transform([q]) if hasattr(S.lex, "sect_vec") else None
    if sq is None:
        return None
    sims = (S.lex.sections @ sq.T).toarray().ravel()
    b = int(sims.argmax())
    return doc[b * TPS * TILE:(b + 1) * TPS * TILE].decode("latin-1", "ignore")

def run(label, hint_fn):
    ok = wrong = abst = 0
    for it in pairs:
        h = hint_fn(it)
        a = S.answer(it["q"], context=h)
        if a.abstained:
            abst += 1
        elif a.text and a.text.lower() == it["a"].lower():
            ok += 1
        else:
            wrong += 1
    n = len(pairs)
    print("%-22s correct %3d (%.1f%%)  wrong %3d (%.1f%%)  abstain %3d (%.1f%%)"
          % (label, ok, 100*ok/n, wrong, 100*wrong/n, abst, 100*abst/n), flush=True)

try:
    # LexicalIndex has no section index; build one here so the comparison is honest.
    from sklearn.feature_extraction.text import TfidfVectorizer
    chunks = [doc[i*TILE:(i+1)*TILE].decode("latin-1", "ignore") for i in range(len(doc)//TILE)]
    secs = [" ".join(chunks[s:s+TPS]) for s in range(0, len(chunks), TPS)]
    vec = TfidfVectorizer(lowercase=True, sublinear_tf=True, token_pattern=r"[A-Za-z]{2,}",
                          dtype="float32")
    mat = vec.fit_transform(secs)
    def auto_hint_real(q):
        sims = (mat @ vec.transform([q]).T).toarray().ravel()
        b = int(sims.argmax())
        return secs[b]
    run("no hint", lambda it: None)
    run("AUTO hint (section)", lambda it: auto_hint_real(it["q"]))
    run("passage hint (oracle)", lambda it: it["passage"])
except Exception as e:
    print("section index unavailable: %s" % e)
print("AUTO-CONTEXT-DONE", flush=True)
