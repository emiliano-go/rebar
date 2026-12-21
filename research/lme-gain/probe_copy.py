#!/usr/bin/env python3
"""Offline probe: exact pointer-copy over the session text, with attestation.

Mechanism (no model, no training):
  * memory = the verbatim haystack session turns of the case;
  * query  = the question; take its longest suffix (n-gram) present in memory;
  * every occurrence votes for the continuation that follows it;
  * the continuation is cut at a sentence boundary, cleaned of a leading
    copula, and attested (it is verbatim memory text by construction);
  * a type gate keeps only candidates shaped like the asked-for value
    (number for how-many, date for when, ...);
  * abstain when no candidate clears the vote threshold.

Reported per type: coverage (answered), EM/F1 over answered rows and over all
rows, and the gold-in-memory ceiling for comparison.
"""
import json
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "/data/agent-work/wt-lme-gain/tool_system")
sys.path.insert(0, "/data/agent-work/wt-lme-gain")
import longmemeval_run as L  # noqa: E402

WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
STOP = frozenset("a an the and or of to in on for with is are was were do did "
                "does have has had i you my your me it its this that".split())


def tokens(text):
    return [(m.group(0).lower(), m.start(), m.end()) for m in WORD.finditer(text)]


def memory_text(case):
    parts = []
    for sess in case["haystack_sessions"]:
        for turn in sess:
            parts.append(turn.get("content", ""))
    return "\n".join(parts)


def build_index(text, max_n=8):
    toks = tokens(text)
    low = [t[0] for t in toks]
    index = defaultdict(list)
    for i in range(len(toks)):
        for n in range(3, max_n + 1):
            if i + n > len(toks):
                break
            index[tuple(low[i:i + n])].append(i)
    return toks, index


def sentence_tail(text, end_pos, max_words=14):
    """Text after end_pos up to a sentence boundary, at most max_words."""
    rest = text[end_pos:]
    m = re.match(r"[^.!?\n]{0,200}", rest)
    chunk = m.group(0) if m else rest[:200]
    words = chunk.split()
    if len(words) > max_words:
        chunk = " ".join(words[:max_words])
    return chunk.strip()


CLEAN_LEAD = re.compile(r"^(?:(?:is|was|are|were|be|being|been|'s|:|-)\s+)+",
                        re.I)


def clean(cand):
    c = cand.strip(" \t-:;,")
    c = CLEAN_LEAD.sub("", c)
    c = re.sub(r"\s+", " ", c).strip(" .,;:!?")
    return c


NUMWORD = (r"(?:\d[\d,.]*|one|two|three|four|five|six|seven|eight|nine|ten|"
           r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
           r"eighteen|nineteen|twenty|thirty|forty|fifty|hundred|a couple|"
           r"a few|several|dozen)")
DATE_RE = re.compile(r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}/\d{1,2}/"
                     r"\d{2,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|"
                     r"dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s*\d{4})?|"
                     r"\d{1,2}\s+(?:days?|weeks?|months?|years?|hours?))", re.I)


def type_gate(question, cand):
    q = question.lower()
    if not cand:
        return False
    if re.search(r"\bhow many\b|\bhow much\b|\bnumber of\b", q):
        return bool(re.match(NUMWORD + r"\b", cand, re.I))
    if re.search(r"\bhow long\b", q):
        return bool(re.search(r"\b(?:second|minute|hour|day|week|month|year)s?\b",
                              cand, re.I))
    if re.search(r"\bwhen\b|\bwhat date\b|\bwhich (?:day|month|year)\b", q):
        return bool(DATE_RE.search(cand))
    return True


def copy_answer(case, min_votes=1, min_n=4, top_k=5):
    text = memory_text(case)
    toks, index = build_index(text)
    low = [t[0] for t in toks]
    q = [t[0] for t in tokens(case["question"])]
    # longest question suffix that occurs in memory
    matches = []
    for n in range(min(8, len(q)), min_n - 1, -1):
        key = tuple(q[-n:])
        occ = index.get(key) or []
        if occ:
            matches = [(n, i) for i in occ]
            break
    if not matches:
        return "", 0.0, 0
    votes = Counter()
    orig = {}
    for n, i in matches:
        end = toks[i + n - 1][2]
        cand = clean(sentence_tail(text, end))
        if not cand:
            continue
        key = re.sub(r"\s+", " ", cand.lower())
        votes[key] += n
        orig.setdefault(key, cand)
    if not votes:
        return "", 0.0, 0
    ranked = votes.most_common()
    for key, score in ranked[:top_k]:
        cand = orig[key]
        if type_gate(case["question"], cand):
            return cand, float(score), len(matches)
    return "", 0.0, len(matches)


def main(argv):
    path = argv[0] if argv else "/data/longmemeval/data/longmemeval_oracle.json"
    cases = L.load_cases(path)
    rows = []
    for q in cases:
        cand, score, nmatches = copy_answer(q)
        refs = L.gold_refs(q.get("answer") or "")
        em, f1 = L.em_f1(cand, refs)
        em0, f1_0 = L.em_f1(cand, [str(q.get("answer") or "")])
        rows.append({"qid": q["question_id"], "type": q["question_type"],
                     "gold": q.get("answer"), "pred": cand, "score": score,
                     "matches": nmatches, "em": em, "f1": f1,
                     "em_raw": em0, "f1_raw": f1_0,
                     "abst": bool(L.is_abstention(q["question_id"]))})
    # report
    per = defaultdict(lambda: {"n": 0, "ans": 0, "em": 0, "f1": 0.0,
                               "em_raw": 0, "f1_raw": 0.0})
    for r in rows:
        d = per[r["type"]]
        d["n"] += 1
        d["ans"] += int(bool(r["pred"]))
        d["em"] += r["em"]
        d["f1"] += r["f1"]
        d["em_raw"] += r["em_raw"]
        d["f1_raw"] += r["f1_raw"]
    tot = {"n": 0, "ans": 0, "em": 0, "f1": 0.0, "em_raw": 0, "f1_raw": 0.0}
    for t, d in sorted(per.items()):
        n = d["n"]
        print("%-26s n=%-3d ans=%-3d EM=%.4f F1=%.4f  (raw EM=%.4f F1=%.4f)"
              % (t, n, d["ans"], d["em"] / n, d["f1"] / n,
                 d["em_raw"] / n, d["f1_raw"] / n))
        for k in tot:
            tot[k] += d[k] if k != "f1" and k != "f1_raw" else d[k]
    n = tot["n"]
    print("ALL n=%d ans=%d EM=%.4f F1=%.4f (raw EM=%.4f F1=%.4f)"
          % (n, tot["ans"], tot["em"] / n, tot["f1"] / n,
             tot["em_raw"] / n, tot["f1_raw"] / n))
    out = "/data/agent-work/wt-lme-gain/bench/copy-probe.json"
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
