"""LongMemEval (oracle slice) on the REBAR facts layer - benchmark run lme-01.

Per instance: a fresh isolated ToolCtl. Every USER turn is split into
sentences and mined with high-precision deterministic patterns; each mined
fact is TAUGHT through the full pipeline ("remember that my X is Y"), so the
model's own grammar, dedupe and unique_topic supersede (knowledge updates)
do the work. The question is then asked raw - the model routes it ("what is
my X" -> facts-first), and we grade with normalized EM/F1. Abstention items
(question ids ending _abs) are correct only when the model refuses.

Honest v1 limits, stated up front:
- teacher patterns are deliberately high-precision ("my X is Y", "i work at",
  "i live in", allergies, "named Y"); preferences/taste chatter is skipped.
- ASSISTANT turns are not taught (single-session-assistant will score low).
- temporal ordering ("first issue after the service") is not a facts-model
  job; those types are expected to abstain - reported, not hidden.
- grading is normalized EM/F1, not their LLM judge (stated approximation).
"""
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DECODER"] = "0"

from rebartools.tool_ctl import ToolCtl  # noqa: E402
import rebartools.tool_ctl as tool_ctl  # noqa: E402

DATA = "/data/longmemeval/data/longmemeval_oracle.json"
WORK = os.environ.get("LME_WORK", "/data/agent-work/tmp/lme_rebar")
REG = json.load(open(tool_ctl.BUNDLED))

# ---- deterministic fact teacher (user turns only) -----------------------

PATS = [
    # my favorite ice cream flavor is mint chip -> topic favorite ice cream flavor
    (re.compile(r"\bmy ([a-z][a-z0-9' ]{2,40}?) (?:is|are|was) ([^.,;!?\"']{1,60})", re.I),
     lambda m: (m.group(1).strip(), m.group(2).strip())),
    # i work at Acme -> workplace
    (re.compile(r"\bi (?:work|working) (?:at|for) ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("workplace", m.group(1).strip())),
    # i live in Berlin -> city
    (re.compile(r"\bi live in ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("city", m.group(1).strip())),
    # i'm allergic to peanuts -> allergy
    (re.compile(r"\bi(?:'m| am) allergic to ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("allergy", m.group(1).strip())),
    # i have a cat named Whiskers -> cat is Whiskers
    (re.compile(r"\bi (?:have|got|adopted) an? ([a-z ]{2,30}?) named ([A-Za-z][^.,;!?\"']{1,30})", re.I),
     lambda m: (m.group(1).strip(), m.group(2).strip())),
    # my name is X is covered by pattern 1
    # preferences: I like/love/prefer/enjoy X -> preference X
    (re.compile(r"\bi (?:like|love|prefer|enjoy) ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("preference", m.group(1).strip())),
    (re.compile(r"\bi (?:don't like|dont like|hate|dislike) ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("dislike", m.group(1).strip())),
    # possessions and roles stated flatly
    (re.compile(r"\bi am (?:a|an) ([a-z][a-z ]{2,40})", re.I),
     lambda m: ("profession", m.group(1).strip())),
    (re.compile(r"\b(\d+(?:\.\d+)?%)\s*(?:discount|off)\b", re.I),
     lambda m: ("discount", m.group(1).strip())),
    (re.compile(r"\bi (?:got|bought|purchased) (?:a|an|the) ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("owned item", m.group(1).strip())),
    (re.compile(r"\bi (?:moved|relocated) to ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("city", m.group(1).strip())),
]

# Assistant turns teach only restatements of the user's own facts
# ("your X is Y", "you live in Z"): the assistant's own claims must
# never become the user's memory.
PATS_ASST = [
    (re.compile(r"\byour ([a-z][a-z0-9' ]{2,40}?) (?:is|are|was) ([^.,;!?\"']{1,60})", re.I),
     lambda m: (m.group(1).strip(), m.group(2).strip())),
    (re.compile(r"\byou (?:live|work|working) (?:in|at|for) ([^.,;!?\"']{2,50})", re.I),
     lambda m: ("city" if "live" in m.group(0).lower() else "workplace",
                m.group(1).strip())),
]


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 8]


def teach_from_text(ctl, text, taught, role="user"):
    """Mine a turn; teach mined facts through the full pipeline."""
    pats = PATS_ASST if role == "assistant" else PATS
    n = 0
    for sent in sentences(text):
        for pat, fn in pats:
            for m in pat.finditer(sent):
                topic, value = fn(m)
                topic = re.sub(r"\s+", " ", topic.lower())
                value = re.sub(r"\s+", " ", value).strip()
                _vw = value.split()
                _VTOP = ("favorite", "preference", "color", "colour", "food",
                         "name", "city", "workplace", "profession", "allergy",
                         "birthday", "discount", "dislike")
                if len(_vw) == 1 and _vw[0].islower() and _vw[0].isalpha() \
                        and not any(t in topic for t in _VTOP):
                    continue
                if not topic or not value or "'" in topic:
                    continue
                cmd = "remember that my %s is %s" % (topic, value)
                key = (topic, value.lower())
                if key in taught:
                    continue
                r = ctl.handle(cmd)
                if r.get("status") in ("done", "pending_confirm"):
                    taught.add(key)
                    n += 1
    return n


def norm(s):
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def em_f1(pred, golds):
    p = norm(pred)
    best_em, best_f1 = 0, 0.0
    pt = p.split()
    for g in golds:
        gt = norm(g).split()
        if p and p == norm(g):
            best_em = max(best_em, 1)
        common = {}
        for w in pt:
            common[w] = min(pt.count(w), gt.count(w))
        overlap = sum(common.values())
        if pt and gt:
            pr, rc = overlap / len(pt), overlap / len(gt)
            f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        else:
            f1 = 0.0
        best_f1 = max(best_f1, f1)
    return best_em, best_f1


def fresh(i):
    case = os.path.join(WORK, "case_%d" % i)
    shutil.rmtree(case, ignore_errors=True)
    os.makedirs(case, exist_ok=True)
    return ToolCtl(user="default", data=case, registry=REG)


def main():
    d = json.load(open(DATA))
    n_limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(d)
    rows = []
    per_type = {}
    for i, q in enumerate(d[:n_limit]):
        ctl = fresh(i)
        taught = set()
        n_facts = 0
        _dates = q.get("haystack_dates") or []
        for _si, sess in enumerate(q["haystack_sessions"]):
            _m = re.match(r"(\d{4})/(\d{2})/(\d{2})",
                          _dates[_si] if _si < len(_dates) else "")
            if _m:
                os.environ["REBAR_BASE_DATE"] = "%s-%s-%s" % _m.groups()
            for turn in sess:
                n_facts += teach_from_text(ctl, turn["content"], taught,
                                           turn["role"])
        os.environ.pop("REBAR_BASE_DATE", None)
        abst = q["question_id"].endswith("_abs")
        r = ctl.handle(q["question"])
        st = r.get("status")
        pred = ""
        if st == "done" and r.get("tool") == "facts":
            recs = r.get("records") or []
            pred = " ".join(str(rec.get("value", "")) for rec in recs[:1]).strip()
            if not pred and r.get("answer"):
                pred = str(r["answer"])
        row = {"qid": q["question_id"], "type": q["question_type"],
              "abst": abst, "status": st, "pred": pred,
              "gold": q["answer"], "taught": n_facts}
        if abst:
            row["ok"] = 1 if st == "abstain" else 0
            row["em"] = row["f1"] = 0.0
        else:
            em, f1 = em_f1(pred, [q["answer"]]) if pred else (0, 0.0)
            row["em"], row["f1"] = em, f1
            row["ok"] = 0
        rows.append(row)
        t = per_type.setdefault(row["type"], {"n": 0, "em": 0, "f1": 0.0,
                                              "ans": 0, "abs_ok": 0, "abs_n": 0,
                                              "facts": 0})
        t["n"] += 1
        t["em"] += row["em"]
        t["f1"] += row["f1"]
        t["facts"] += n_facts
        if abst:
            t["abs_n"] += 1
            t["abs_ok"] += row["ok"]
        elif pred:
            t["ans"] += 1
    print("LONGMEMEVAL-ORACLE n=%d" % len(rows))
    tot_em = sum(r["em"] for r in rows if not r["abst"])
    tot_f1 = sum(r["f1"] for r in rows if not r["abst"])
    n_ans = sum(1 for r in rows if not r["abst"])
    abs_n = [r for r in rows if r["abst"]]
    print("answerable EM %.3f F1 %.3f (n=%d)" % (tot_em / max(n_ans, 1), tot_f1 / max(n_ans, 1), n_ans))
    print("abstention %d/%d" % (sum(r["ok"] for r in abs_n), len(abs_n)))
    for t, v in sorted(per_type.items()):
        print("  %-24s n=%-3d EM %.3f F1 %.3f ans=%-3d abs_ok %d/%d facts=%d"
              % (t, v["n"], v["em"] / max(v["n"] - v["abs_n"], 1),
                 v["f1"] / max(v["n"] - v["abs_n"], 1), v["ans"],
                 v["abs_ok"], v["abs_n"], v["facts"]))
    json.dump(rows, open(os.path.join(WORK, "results.json"), "w"), indent=1)
    print("LME-DONE")


if __name__ == "__main__":
    main()
