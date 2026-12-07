"""The 6 kin no-span BOM cases: real window distance, or something else?

Also simulates the 'one'-parse fix on the 3 verb cases by forcing the real subject, to check they
would extract the GOLD (and only then count as recoverable).
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebar_system import RebarSystem, parse_question

DIR = os.path.dirname(os.path.abspath(__file__))
book = open(os.path.join(DIR, "_paper/bom.txt"), encoding="utf-8", errors="ignore").read()
doc = book.encode("utf-8", errors="ignore")
S = RebarSystem(doc)
rows = json.load(open(os.path.join(DIR, "corpus_shift_questions.json")))

print("=== kin no-span cases ===", flush=True)
for r in rows:
    q, gold = r["q"], r["a"]
    a = S.answer(q)
    if not a.abstained or "no span" not in (a.reason or ""):
        continue
    p = parse_question(q)
    if not (p["kin"] and p["subject"]):
        continue
    subj, kin = p["subject"], p["kin"]
    offs = S.search_entity(subj)
    pat = re.compile(rb"\bthe\s+" + kin.encode() + rb"\s+of\s+", re.I)
    fwd_best = bwd_best = None
    for off in offs:
        m = pat.search(doc[off:off + 1024])
        if m and (fwd_best is None or m.start() < fwd_best):
            fwd_best = m.start()
        m2 = pat.search(doc[max(0, off - 1024):off])
        if m2 and (bwd_best is None or (1024 - m2.start()) < bwd_best):
            bwd_best = 1024 - m2.start()
    vals = set()
    for off in offs:
        got = S.extract_at(off, subj, None, kin, window=512)
        if got:
            vals.add(got[0])
    print("%-46s subj=%-10s kin=%-8s hits=%d fwd=%s bwd=%s vals@512=%s gold=%s"
          % (q[:46], subj[:10], kin, len(offs),
             fwd_best if fwd_best is not None else "none",
             bwd_best if bwd_best is not None else "none",
             sorted(vals)[:3], gold), flush=True)

print("\n=== 'one'-parse cases with the REAL subject forced ===", flush=True)
for r in rows:
    q, gold = r["q"], r["a"]
    if " the one " not in q:
        continue
    p = parse_question(q)
    if p["subject"] != "one":
        continue
    # real subject: the name that follows 'the one'
    m = re.search(r"the one ([A-Z][a-z]+)", q)
    if not m:
        continue
    subj = m.group(1)
    offs = S.search_entity(subj)
    vals = set()
    for off in offs:
        got = S.extract_at(off, subj, p["verbs"], p["kin"], window=160)
        if got:
            vals.add(got[0])
    print("%-48s real-subj=%-11s hits=%d vals@160=%s gold=%s hits>=20:%s"
          % (q[:48], subj, len(offs), sorted(vals)[:3], gold,
             len(offs) >= 20), flush=True)
print("KIN-DIAG-DONE", flush=True)
