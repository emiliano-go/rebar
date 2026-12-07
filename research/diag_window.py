"""Why do the 9 'relation not near subject' BOM abstentions fail, and what window would fix them?

For each no-span abstention: measure the true distance (forward and backward) from the subject's
occurrences to the asked verb form, check the 200-occurrence cap, and - the decisive column - at
which window width the GOLD answer would first be extracted. A window that surfaces wrong names
instead of the gold is not a fix, so this reports the values a wider window would return.
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebar_system import RebarSystem, parse_question

DIR = os.path.dirname(os.path.abspath(__file__))
book = open(os.path.join(DIR, "_paper/bom.txt"), encoding="utf-8", errors="ignore").read()
doc = book.encode("utf-8", errors="ignore")
S = RebarSystem(doc)
rows = json.load(open(os.path.join(DIR, "corpus_shift_questions.json")))

for r in rows:
    q, gold = r["q"], r["a"]
    a = S.answer(q)
    if not a.abstained or "no span" not in (a.reason or ""):
        continue
    p = parse_question(q)
    subj, verbs, kin = p["subject"], p["verbs"], p["kin"]
    if not subj or not verbs:
        continue
    offs = S.search_entity(subj)
    hits_all = len(S._name_pos.get(subj.lower(), []))
    # forward distance from an occurrence to the nearest form start
    fwd_best = None
    for off in offs:
        seg = doc[off:off + 1024]
        for f in verbs:
            m = re.search(rb"\b" + f.encode() + rb"\s+", seg.lower())
            if m and (fwd_best is None or m.start() < fwd_best):
                fwd_best = m.start()
    # does a wider window extract the GOLD anywhere (and what does it extract first)?
    win_report = []
    for W in (160, 240, 320, 512):
        vals = set()
        for off in offs:
            got = S.extract_at(off, subj, verbs, kin, window=W)
            if got:
                vals.add(got[0])
        win_report.append((W, len(vals), gold in vals))
    # is the fact's own verse occurrence beyond the 200 cap?
    poff = doc.find(r["passage"][:60].encode())
    beyond = poff >= 0 and sum(1 for o in offs if o <= poff) == 0
    print("%-52s subj=%-12s hits=%d/%d fwd=%s gold-at-win=%s verse-beyond-cap=%s"
          % (q[:52], subj[:12], len(offs), hits_all,
             (str(fwd_best) if fwd_best is not None else "none"),
             ",".join("W%d:%s%s" % (w, n, "*" if g else "") for w, n, g in win_report),
             beyond), flush=True)
print("WINDOW-DIAG-DONE", flush=True)
