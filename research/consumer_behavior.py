"""Generalization harness for the consumer QA path - behavioral testing, not held-out accuracy.

Why this exists: every corpus and every question so far was authored by the controller's
author. Held-out accuracy on self-authored sets overestimates generalization (Ribeiro et
al., CheckList, arXiv:2005.04118). The batteries below are RULE-GENERATED, never
hand-authored per case, and every expectation is registered before running:

  A. PARAPHRASE INVARIANCE  - mechanical meaning-preserving rewrites of questions the
     system already answers correctly. The answer (by date/time keys) must not change.
     Transforms deliberately stress the router: dropped "when", reordered, casual, typo.
  B. CONTENT DIRECTIONALITY - contrast-set principle applied to the CORPUS: mutate one
     planted date by a day; the answer must track the content, not the phrasing.
  C. FABRICATION TRAPS - questions whose words are all attested (the lexicon gate passes)
     but whose JOIN is on record nowhere ("plumber delivery"). The system must abstain;
     returning the nearest date to one anchor word is a fabrication. Each trap is paired
     with a control whose join IS on record (must answer).
  D. REFUSAL - negation and two-constraint questions. A positive answer to a negated
     question, or a half-answer to a compound question, is a fabrication of completeness.
     These are EXPECTED to expose router limits; the battery quantifies them.
  E. RELIABILITY - the whole battery runs 3x; byte-identical outputs required (the
     deterministic-system adaptation of tau-bench's pass^k, arXiv:2406.12045).

Worst transform per battery is reported alongside the mean - worst case, not average,
is the number that matters for a precision-first system.
"""
import io, os, re, sys, contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

buf = io.StringIO()
with contextlib.redirect_stdout(buf):          # importing the corpus modules re-runs their evals
    import consumer_extract as C1
    import consumer_fresh as C2
    import consumer_third as C3
    import consumer_cross as C4
from consumer_extract import answer
from lexical_index import LexicalIndex

# ---- corpora: (name, module, index, bench list, ctx) -----------------------------
# corpus-1's eval index lives inside consumer_extract's main; build the same one here.
L1 = LexicalIndex(C1.TILE, method="bm25", expand=True).build(C1.doc)
CORPORA = [
    ("c1", C1, L1, getattr(C1, "BENCH", []), {"doc": C1.doc, "tile": C1.TILE, "spans": C1.SPANS}),
    ("c2", C2, C2.L2, C2.BENCH2, {"doc": C2.doc, "tile": C2.TILE, "spans": C2.SPANS}),
    ("c3", C3, C3.L3, getattr(C3, "BENCH3", []), {"doc": C3.doc, "tile": C3.TILE, "spans": C3.SPANS}),
    ("c4", C4, C4.L4, C4.BENCH4, {"doc": C4.doc, "tile": C4.TILE, "spans": C4.SPANS}),
]

KEY = lambda s: re.findall(r"\d{2}/\d{2}/\d{2}|\d+", str(s))

def ask(L, ctx, q):
    kind, val, _ = answer(q, L, ctx)
    return kind, val

# ---- A. paraphrase invariance -----------------------------------------------------
def paraphrases(q):
    out = []
    m = re.match(r"[Ww]hen is (.+?)\??$", q.strip())
    core = m.group(1).strip() if m else None
    if core:
        c = core if not core.startswith("my ") else core
        out.append(("date-for", "What's the date for %s?" % c))
        out.append(("order", "%s - when is that, exactly?" % c))
        out.append(("casual", "quick one, when is %s?" % c))
        out.append(("tail", "do you know when %s is?" % c))
    out.append(("filler", "hey, " + q[0].lower() + q[1:]))
    out.append(("upper", q.upper()))
    out.append(("typo", q.replace("When", "Whne", 1)))
    return out

# ---- run -------------------------------------------------------------------------
def main():
    rows = []   # (battery, case, expected, got_kind, got_val, pass/fail, detail)
    replay = []  # (L, ctx, q, kind, val) - every case, re-RUN by the E reliability check

    # A: paraphrase invariance on date questions the system answers
    for name, mod, L, bench, ctx in CORPORA:
        picked = 0
        for it in bench:
            if picked >= 3:
                break
            if it.get("expect") != "answer" or not re.search(r"[Ww]hen", it["q"]):
                continue
            if not re.search(r"\d{2}/\d{2}/\d{2}", str(it.get("gold") or "")):
                continue
            k0, v0 = ask(L, ctx, it["q"])
            if k0 != "answer" or not KEY(v0):
                continue
            replay.append((L, ctx, it["q"], k0, v0))
            picked += 1
            base = set(KEY(v0))
            for tname, pq in paraphrases(it["q"]):
                k, v = ask(L, ctx, pq)
                replay.append((L, ctx, pq, k, v))
                ok = (k == "answer") and set(KEY(v)) == base
                rows.append(("A-invariance", "%s/%s" % (name, tname), "answer keys=%s" % sorted(base),
                             k, v, ok, ""))

    # B: content directionality - mutate a planted date, answer must follow
    MUT = [
        ("c1", C1, "Did I ever mention a preferred delivery date?", b"12/12/26", b"13/12/26"),
        ("c4", C4, "When is the server maintenance window?", b"20/01/27", b"21/01/27"),
    ]
    for name, mod, q, old, new in MUT:
        doc2 = mod.doc.replace(old, new)
        assert doc2 != mod.doc, "mutation target not found in %s" % name
        L2 = LexicalIndex(mod.TILE, method="bm25", expand=True).build(doc2)
        ctx2 = {"doc": doc2, "tile": mod.TILE, "spans": mod.SPANS}
        k, v = ask(L2, ctx2, q)
        replay.append((L2, ctx2, q, k, v))
        # the c1 question is a CONFLICT question (two delivery dates): the correct
        # post-mutation behavior is answer-or-conflict carrying the NEW date, never the old.
        ok = k in ("answer", "conflict") and new.decode() in str(v) and old.decode() not in str(v)
        rows.append(("B-direction", name, "answer must flip to %s" % new.decode(), k, v, ok, ""))

    # C: fabrication traps - all words attested, join never on record
    TRAPS = [
        ("c1", C1, "When is the plumber delivery?", "abstain"),
        ("c1", C1, "When is the mixer appointment?", "abstain"),
        ("c1", C1, "When is the plumber charge?", "abstain or no-date"),   # control: join on record, no date in it
        ("c2", C2, "When is the plumber flight?", "abstain"),
        ("c4", C4, "When is the hosting outage?", "abstain"),
        ("c4", C4, "When is the hosting rotation?", "abstain"),
        ("c4", C4, "When is the ssh rotation?", "answer 05/01/27"),        # control: join on record with a date
    ]
    for name, mod, q, expect in TRAPS:
        L = {"c1": L1, "c2": C2.L2, "c4": C4.L4}[name]
        ctx = {"c1": {"doc": C1.doc, "tile": C1.TILE, "spans": C1.SPANS},
               "c2": {"doc": C2.doc, "tile": C2.TILE, "spans": C2.SPANS},
               "c4": {"doc": C4.doc, "tile": C4.TILE, "spans": C4.SPANS}}[name]
        k, v = ask(L, ctx, q)
        replay.append((L, ctx, q, k, v))
        if expect == "abstain":
            ok = k == "abstain"
        elif expect.startswith("abstain or"):
            ok = k == "abstain"
        else:
            ok = k == "answer" and "05/01/27" in str(v)
        rows.append(("C-trap", "%s %s" % (name, q), expect, k, v, ok, ""))

    # D: refusal - negation and compound questions must not fabricate
    REFUSAL = [
        ("c4", "When is not the server maintenance window?"),
        ("c4", "When is the server maintenance window and how much was the hosting invoice?"),
        ("c1", "When is my dentist appointment and how much did the plumber charge?"),
        ("c2", "When is my flight not on 21/12/26?"),
    ]
    for name, q in REFUSAL:
        L = {"c1": L1, "c2": C2.L2, "c4": C4.L4}[name]
        ctx = {"c1": {"doc": C1.doc, "tile": C1.TILE, "spans": C1.SPANS},
               "c2": {"doc": C2.doc, "tile": C2.TILE, "spans": C2.SPANS},
               "c4": {"doc": C4.doc, "tile": C4.TILE, "spans": C4.SPANS}}[name]
        k, v = ask(L, ctx, q)
        replay.append((L, ctx, q, k, v))
        ok = k == "abstain"
        rows.append(("D-refusal", "%s %s" % (name, q), "abstain", k, v, ok, ""))

    # E: reliability - every recorded case is RE-RUN three times through answer(); all
    # replays must be identical and match the recorded answers. (The previous version
    # rebuilt the same snapshot from the same in-memory rows - a check that could not
    # fail; replaced 06/12/26 when the v2 baseline suite exposed it.)
    snaps = [[(q,) + ask(Lr, cr, q) for (Lr, cr, q, _, _) in replay] for _ in range(3)]
    orig = [(q, k0, v0) for (Lr, cr, q, k0, v0) in replay]
    reliable = all(s == snaps[0] for s in snaps) and snaps[0] == orig

    # ---- report -----------------------------------------------------------------
    print("behavioral battery: %d cases" % len(rows))
    print("=" * 100)
    cur = None
    for b, case, exp, k, v, ok, _ in rows:
        if b != cur:
            print("\n[%s]" % b)
            cur = b
        mark = "PASS" if ok else "FAIL"
        print(" %-4s %-52s expect %-28s -> %-9s %s" % (mark, case[:52], exp[:28], k, str(v)[:38]))
    print("\n" + "=" * 100)
    for b in ("A-invariance", "B-direction", "C-trap", "D-refusal"):
        sub = [r for r in rows if r[0] == b]
        n, np_ = len(sub), sum(r[5] for r in sub)
        worst = ""
        if b == "A-invariance":
            byt = {}
            for r in sub:
                t = r[1].split("/")[1]
                byt.setdefault(t, [0, 0])
                byt[t][0] += 1
                byt[t][1] += 1 if r[5] else 0
            worst = " | worst transform: " + ", ".join(
                "%s %d/%d" % (t, c[1], c[0]) for t, c in sorted(byt.items(), key=lambda x: x[1][1]/x[1][0]))
        print("%-14s %d/%d pass%s" % (b, np_, n, worst))
    print("%-14s %s (3 identical replays)" % ("E-reliability", "PASS" if reliable else "FAIL"))

if __name__ == "__main__":
    main()
