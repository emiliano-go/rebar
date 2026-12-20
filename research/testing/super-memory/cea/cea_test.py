#!/usr/bin/env python3
"""Offline test of super-memory second-pass candidate 08: Certified Evidence Admission (CEA).

Certificate levels, computed deterministically over saved LongMemEval rows:

  P (pool)      : audited interval on gold recall.  The saved rows expose the
                  haystack size and the gold session ids, so the audit is a
                  uniform sample of the haystack (the known gold universe) and
                  the capture-recapture determinant a*d - b*c gives the bias
                  sign of the pool-only estimate.
  A (admission) : per-axis eligibility (principal, purpose, intent, consumer
                  time) plus authority and currency, with a coverage ledger.
  S (support)   : every demand extracted from the question is either supported
                  by an admitted record or an explicit gap; the support set is
                  closed under the question's AND/OR structure.
  J (judge)     : equivalence tier T0..T3 with a false-accept bound.

Decision rule (finding 08):
  not P -> expand_pool; not A -> qualify/next admissible support;
  not S -> expand missing demand; not J -> repair/abstain; else accept.

No model, no GPU, stdlib only.  Seeds are fixed; the output is reproducible.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

# ----------------------------------------------------------------- constants
AUDIT_Q = 0.25           # fraction of the haystack audited
AUDIT_REPS = 400         # audit draws for the recall interval
TAU_P = 0.50             # certified pool recall lower bound
INTERVAL = (0.05, 0.95)   # percentile interval
BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 20261220
AUDIT_SEED = 20261220
COVERAGE_TARGET = 0.25
MIN_DELTA = 0.10

STOP = set("""a an the and or but if then else of to in on at for from by with about as is are was were be been being
do does did done have has had i me my mine we our you your he she it they them their this that these those
what which who whom whose when where why how many much more most some any all each every no not only just
can could should would will shall may might must please tell give show list name""".split())

SYNONYMS = {
    "prefer": {"prefer", "like", "love", "favorite", "favourite", "enjoy", "want"},
    "like": {"prefer", "like", "love", "favorite", "favourite", "enjoy"},
    "when": {"date", "dated", "day", "month", "year", "time"},
    "how": {"count", "number", "many", "long"},
    "count": {"count", "number", "many", "total"},
    "date": {"date", "day", "month", "year"},
    "duration": {"week", "day", "month", "year", "hour", "minute", "duration", "long"},
    "cost": {"cost", "price", "paid", "dollar", "usd", "spent", "budget"},
    "meet": {"meet", "meeting", "met"},
}

DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
TIME_UNIT_RE = re.compile(r"\b(day|days|week|weeks|month|months|year|years|hour|hours|minute|minutes)\b", re.I)
PREF_RE = re.compile(r"\b(prefer|like|love|favorite|favourite|enjoy|want|rather)\b", re.I)
ABSTAIN_CUES = re.compile(
    r"\b(don't know|do not know|no (?:information|record|idea)|not (?:sure|enough)|can't|cannot|unable|none|nothing|never mentioned|not mentioned|no answer)\b",
    re.I,
)


def text_of(value) -> str:
    """Flatten the heterogeneous saved-row fields to text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(text_of(v) for v in value)
    if isinstance(value, dict):
        return " ".join(text_of(v) for v in value.values())
    return str(value)


def norm_tokens(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"['’]s\b", "", s)
    toks = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s)
    out = []
    for t in toks:
        if t in STOP:
            continue
        # light stemming: plural / gerund / past
        for suf in ("ing", "ies", "es", "ed", "s"):
            if len(t) > 3 and t.endswith(suf):
                t = t[: -len(suf)] + ("y" if suf == "ies" else "")
                break
        out.append(t)
    return out


def expand_tokens(tokens: list[str]) -> set[str]:
    out = set(tokens)
    for t in tokens:
        out |= SYNONYMS.get(t, set())
        for k, v in SYNONYMS.items():
            if t in v:
                out.add(k)
                out |= v
    return out


def parse_date(s: str) -> str | None:
    m = DATE_RE.search(s or "")
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.search(r"(\d{4})/(\d{2})/(\d{2})", s or "")
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None


def parse_session(s: str) -> str | None:
    m = re.search(r"Session\s+(\S+)", s or "")
    return m.group(1) if m else None


# ----------------------------------------------------------------- data access
class Row:
    """A saved row with the fields CEA consumes, parsed once."""

    def __init__(self, raw: dict):
        self.raw = raw
        self.qid = raw["qid"]
        self.type = raw["type"]
        self.abst = bool(raw.get("abst"))
        self.question = text_of(raw.get("question"))
        self.gold = text_of(raw.get("gold"))
        self.pred = text_of(raw.get("pred"))
        self.status = raw.get("status") or ""
        self.em = int(raw.get("em") or 0)
        self.f1 = float(raw.get("f1") or 0.0)
        self.contains_gold = int(raw.get("contains_gold") or 0)
        self.judge_label = bool(raw.get("judge_label"))
        self.correct = int(raw.get("correct") or 0)
        self.n_sessions = int(raw.get("n_sessions") or 0)
        self.answer_session_ids = list(raw.get("answer_session_ids") or [])
        self.session_dates = list(raw.get("session_dates") or [])
        self.question_date = parse_date(raw.get("question_date") or "")
        self.chunks = []
        result = raw.get("result") or {}
        for e in result.get("evidence") or []:
            section = e.get("section") or ""
            sid = parse_session(section)
            date = parse_date(section)
            if date is None and sid in self.answer_session_ids:
                idx = self.answer_session_ids.index(sid)
                if idx < len(self.session_dates):
                    date = self.session_dates[idx]
            role = "user" if " User " in f" {section} " else (
                "assistant" if " Assistant " in f" {section} " else "unknown")
            self.chunks.append({
                "session": sid, "date": date, "role": role,
                "text": e.get("text") or "", "section": section,
            })
        # pool = evidence sessions + claim sessions in fused candidates + source sessions
        pool = {c["session"] for c in self.chunks if c["session"]}
        fused = result.get("fused_answer") or {}
        for cand in fused.get("candidates") or []:
            m = re.match(r"claim:Session\s+(\S+)", text_of(cand.get("source")))
            if m:
                pool.add(m.group(1))
        m = re.search(r"Session\s+(\S+)", text_of(result.get("source")))
        if m:
            pool.add(m.group(1))
        self.pool = pool
        self.gold_set = set(self.answer_session_ids)
        self.evidence_text = " \n ".join(c["text"] for c in self.chunks if c["text"])
        self.pred_tokens = norm_tokens(self.pred)
        self.gold_tokens = norm_tokens(self.gold)


# ----------------------------------------------------------------- P: pool
def p_level(row: Row, rng: random.Random, q: float = AUDIT_Q, reps: int = AUDIT_REPS,
            tau: float = TAU_P, frame: str = "universe") -> dict:
    """Audited interval on gold recall.

    Universe slots are the n_sessions sessions; answer_session_ids enumerates
    the whole haystack in the saved rows (verified: len(answer_session_ids) ==
    n_sessions for all 500 rows), so the known gold universe is the haystack.
    """
    n = row.n_sessions
    r_gold = len(row.pool & row.gold_set)
    r = min(n, max(r_gold, len(row.pool)))
    g = len(row.gold_set)
    if n <= 0:
        return {"level": "P", "certified": False, "unknown": True, "reason": "empty universe"}
    k = max(1, int(round(q * n)))
    if frame == "pool":
        k = min(k, r)
    estimates, dets = [], []
    for _ in range(reps):
        if frame == "pool":
            # audit drawn from the pool itself: shared misses are invisible
            sampled_pool = k
            sampled_gold_only = 0
        else:
            # hypergeometric draw over categories: gold&pool, pool only, gold only, neither
            gold_only = g - r_gold
            pool_only = r - r_gold
            neither = n - r_gold - gold_only - pool_only
            cats = [r_gold, pool_only, gold_only, neither]
            draws = [0, 0, 0, 0]
            left = n
            for _i in range(k):
                x = rng.randrange(left)
                for ci in range(4):
                    avail = cats[ci] - draws[ci]
                    if x < avail:
                        draws[ci] += 1
                        break
                    x -= avail
                left -= 1
            sampled_pool = draws[0] + draws[1]
            sampled_gold_only = draws[2]
        a = sampled_pool if frame == "pool" else draws[0]
        b = r_gold - a
        c = sampled_gold_only
        d = (g - r_gold) - c
        n_hat = (r + 1) * (k + 1) / (sampled_pool + 1) - 1
        outside = max(0.0, n_hat - r)
        frac_gold_out = c / max(1, k - sampled_pool) if k > sampled_pool else 0.0
        total_gold = r_gold + frac_gold_out * outside
        est = (r_gold / total_gold) if total_gold > 0 else 0.0
        est = min(1.0, max(0.0, est))
        estimates.append(est)
        dets.append(a * d - b * c)
    estimates.sort()
    lo = estimates[int(INTERVAL[0] * (len(estimates) - 1))]
    hi = estimates[int(math.ceil(INTERVAL[1] * (len(estimates) - 1)))]
    true_recall = r_gold / g if g else 1.0
    med = estimates[len(estimates) // 2]
    det_pos = sum(1 for x in dets if x > 0)
    det_neg = sum(1 for x in dets if x < 0)
    det_zero = len(dets) - det_pos - det_neg
    return {
        "level": "P", "certified": bool(lo >= tau), "unknown": False,
        "n": n, "pool": r, "gold": g, "pool_gold": r_gold,
        "recall_true": round(true_recall, 4),
        "recall_hat_median": round(med, 4),
        "interval": [round(lo, 4), round(hi, 4)],
        "interval_covers_true": bool(lo <= true_recall <= hi),
        "bias_sign_positive_frac": round(det_pos / reps, 4),
        "bias_sign_negative_frac": round(det_neg / reps, 4),
        "bias_sign_zero_frac": round(det_zero / reps, 4),
        "optimistic_when_det_positive": None,  # filled by the aggregate
        "tau": tau, "audit_q": q, "frame": frame,
    }


# ----------------------------------------------------------------- A: admission
def classify_purpose(row: Row) -> str:
    q = row.question.lower()
    if row.abst:
        return "absence"
    if row.type == "single-session-preference" or re.search(r"\b(prefer|like|love|favorite|favourite)\b", q):
        return "preference"
    if row.type == "temporal-reasoning" or re.search(r"\b(when|how long|how many (?:days|weeks|months|years)|before|after|order)\b", q):
        return "temporal"
    if row.type == "knowledge-update" or re.search(r"\b(current|currently|now|latest|still|most recent|updated?)\b", q):
        return "update"
    if row.type == "multi-session":
        return "multi"
    return "fact"


def classify_intent(row: Row) -> str:
    q = row.question.lower()
    if re.search(r"\b(when|what date|which day|what year|how long|how many (?:days|weeks|months|years|hours))\b", q):
        return "date_or_duration"
    if re.search(r"\bhow many\b|\bhow much\b|\bcount\b|\bnumber of\b", q):
        return "count"
    if re.search(r"\b(list|what are|which ones|name all)\b", q):
        return "list"
    if re.search(r"\b(prefer|like|love|favorite|favourite)\b", q):
        return "preference"
    if re.search(r"\b(did i|have i|do i|is there|are there|any)\b", q):
        return "boolean"
    if re.search(r"\bwho\b", q):
        return "person"
    if re.search(r"\bwhere\b", q):
        return "place"
    return "entity"


def a_level(row: Row) -> dict:
    chunks = row.chunks
    ledger = {k: 0 for k in ("principal", "purpose", "intent", "consumer_time")}
    if not chunks:
        return {
            "level": "A", "certified": False, "unknown": True,
            "axes": {k: "unknown" for k in ledger},
            "excluded_by_axis": ledger, "authority_ok": False, "currency_ok": None,
            "gold_retained_estimate": None,
        }
    required_principal = "assistant" if row.type == "single-session-assistant" else "user"
    principal_ok = any(c["role"] == required_principal for c in chunks)
    if not principal_ok:
        ledger["principal"] = sum(1 for c in chunks if c["role"] != required_principal)

    purpose = classify_purpose(row)
    ptxt = row.evidence_text.lower()
    if purpose == "preference":
        purpose_ok = bool(PREF_RE.search(ptxt))
    elif purpose == "temporal":
        purpose_ok = bool(DATE_RE.search(ptxt) or TIME_UNIT_RE.search(ptxt) or NUM_RE.search(ptxt))
    elif purpose == "update":
        purpose_ok = bool(DATE_RE.search(ptxt) or len({c["session"] for c in chunks}) >= 2
                          or re.search(r"\b(now|currently|latest|still|no longer|updated?)\b", ptxt))
    elif purpose == "multi":
        purpose_ok = True
    elif purpose == "absence":
        purpose_ok = True
    else:
        purpose_ok = True
    if not purpose_ok:
        ledger["purpose"] = len(chunks)

    intent = classify_intent(row)
    if intent == "date_or_duration":
        intent_ok = bool(DATE_RE.search(ptxt) or (NUM_RE.search(ptxt) and TIME_UNIT_RE.search(ptxt)))
    elif intent == "count":
        intent_ok = bool(NUM_RE.search(ptxt))
    elif intent == "list":
        intent_ok = len(chunks) >= 2 or ptxt.count(",") >= 2
    elif intent == "preference":
        intent_ok = bool(PREF_RE.search(ptxt))
    elif intent == "boolean":
        intent_ok = True
    else:
        intent_ok = bool(ptxt.strip())
    if not intent_ok:
        ledger["intent"] = len(chunks)

    dated = [c["date"] for c in chunks if c["date"]]
    if row.question_date and dated:
        future = [d for d in dated if d > row.question_date]
        currency_ok = not future
        if future:
            ledger["consumer_time"] = len(future)
    else:
        currency_ok = None  # unresolved without a date on both sides

    authority_ok = principal_ok  # source authority is carried by the principal role
    axes = {
        "principal": "ok" if principal_ok else "excluded",
        "purpose": "ok" if purpose_ok else "excluded",
        "intent": "ok" if intent_ok else "excluded",
        "consumer_time": "ok" if currency_ok is True else ("excluded" if currency_ok is False else "unknown"),
    }
    certified = bool(principal_ok and purpose_ok and intent_ok and currency_ok is True and authority_ok)
    return {
        "level": "A", "certified": certified, "unknown": currency_ok is None,
        "axes": axes, "excluded_by_axis": ledger,
        "authority_ok": authority_ok, "currency_ok": currency_ok,
        "gold_retained_estimate": round(len(row.pool & row.gold_set) / max(1, len(row.gold_set)), 4),
        "purpose_class": purpose, "intent_class": intent,
    }


# ----------------------------------------------------------------- S: support
def split_demands(q: str) -> tuple[list[str], str]:
    q = q.strip()
    # sentence-level demands first
    sentences = [s.strip() for s in re.split(r"(?<=[?.])\s+", q) if s.strip()]
    if len(sentences) <= 1:
        sentences = [q]
    demands: list[str] = []
    structure = "AND"
    for s in sentences:
        if re.search(r"\bor\b", s, re.I):
            structure = "OR"
        parts = re.split(r"\s+(?:and|or|;|, and|, also)\s+", s, flags=re.I)
        demands.extend(p.strip(" ?.,") for p in parts if p.strip(" ?.,"))
    # de-duplicate, keep order
    seen, out = set(), []
    for d in demands:
        key = d.lower()
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out or [q], structure


def demand_supported(demand: str, evidence_tokens: set[str], evidence_text: str) -> bool:
    toks = expand_tokens(norm_tokens(demand))
    if not toks:
        return True
    hit = toks & evidence_tokens
    ratio = len(hit) / len(toks)
    if ratio >= 0.5:
        return True
    nums = set(NUM_RE.findall(demand))
    if nums and any(n in evidence_text for n in nums):
        return True
    return False


def s_level(row: Row) -> dict:
    demands, structure = split_demands(row.question)
    ev_tokens: set[str] = set()
    for t in norm_tokens(row.evidence_text):
        ev_tokens.add(t)
        ev_tokens |= expand_tokens([t])
    supported, missing, gaps = [], [], []
    explicit_gap = row.status == "abstain" and bool(ABSTAIN_CUES.search(row.pred or ""))
    for d in demands:
        if demand_supported(d, ev_tokens, row.evidence_text):
            supported.append(d)
        elif explicit_gap:
            gaps.append(d)
        else:
            missing.append(d)
    if structure == "OR":
        closure = bool(supported) or (bool(gaps) and not missing)
    else:
        closure = not missing
    unknown = (not row.chunks) and (not explicit_gap)
    return {
        "level": "S", "certified": bool(closure and not unknown), "unknown": bool(unknown),
        "demands": demands, "supported": supported, "missing": missing, "gaps": gaps,
        "closure": bool(closure), "frontier": missing,
        "structure": structure,
    }


# ----------------------------------------------------------------- J: judge
def j_level(row: Row, independent: dict | None) -> dict:
    pred = re.sub(r"[^a-z0-9 ]+", " ", (row.pred or "").lower())
    gold = re.sub(r"[^a-z0-9 ]+", " ", (row.gold or "").lower())
    pred = " ".join(pred.split())
    gold = " ".join(gold.split())
    if row.em == 1 or (pred and gold and (pred == gold or (gold in pred and pred in gold))):
        tier = "T0"
    elif (independent or {}).get("local_label") == "yes" or (independent is None and row.judge_label):
        tier = "T1"
    elif independent is not None and independent.get("rubric_pass") == "1" and float(independent.get("rubric_coverage") or 0) >= 0.5:
        tier = "T2"
    elif independent is None and row.f1 >= 0.5 and row.contains_gold:
        tier = "T2"
    else:
        tier = "T3"
    return {
        "level": "J", "tier": tier, "certified": tier in ("T0", "T1", "T2"),
        "false_accept_bound": None, "judge_calls": 1,
    }


# ----------------------------------------------------------------- certificate
LEVELS = ("P", "A", "S", "J")


def certificate(row: Row, rng: random.Random, independent: dict | None,
                tau: float = TAU_P, q: float = AUDIT_Q, reps: int = AUDIT_REPS,
                p_frame: str = "universe") -> dict:
    p = p_level(row, rng, q=q, reps=reps, tau=tau, frame=p_frame)
    a = a_level(row)
    s = s_level(row)
    j = j_level(row, independent)
    levels = {"P": p, "A": a, "S": s, "J": j}
    binding = None
    for name in LEVELS:
        if not levels[name]["certified"]:
            binding = name
            break
    accepted = binding is None
    return {
        "qid": row.qid, "type": row.type, "abst": row.abst, "accepted": accepted,
        "binding": binding,
        "levels": levels,
        "P": p["certified"], "A": a["certified"], "S": s["certified"], "J": j["certified"],
    }


# ----------------------------------------------------------------- evaluation
def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial interval by bisection on the binomial CDF."""
    if n == 0:
        return (0.0, 1.0)

    def binom_cdf(x: float, kk: int, nn: int) -> float:
        if x <= 0:
            return 1.0
        if x >= 1:
            return 0.0
        return sum(math.comb(nn, i) * x ** i * (1 - x) ** (nn - i) for i in range(kk + 1))

    def solve(target: float, kk: int) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2
            if binom_cdf(mid, kk, n) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lo = 0.0 if k == 0 else solve(1 - alpha / 2, k - 1)
    hi = 1.0 if k == n else solve(alpha / 2, k)
    return (lo, hi)


def summarize(certs: list[dict], labels: dict[str, bool]) -> dict:
    n = len(certs)
    acc = [c for c in certs if c["accepted"]]
    hits = sum(1 for c in acc if labels.get(c["qid"]))
    base_hits = sum(1 for c in certs if labels.get(c["qid"]))
    binding = Counter(c["binding"] for c in certs)
    fail = Counter()
    removed = defaultdict(lambda: {"rows": 0, "gold": 0})
    for c in certs:
        for lv in LEVELS:
            if not c["levels"][lv]["certified"]:
                fail[lv] += 1
        if c["binding"] is not None:
            removed[c["binding"]]["rows"] += 1
            removed[c["binding"]]["gold"] += int(labels.get(c["qid"], False))
    per_type = defaultdict(lambda: {"n": 0, "accepted": 0, "hits": 0, "base_hits": 0, "binding": Counter()})
    for c in certs:
        d = per_type[c["type"]]
        d["n"] += 1
        d["base_hits"] += int(labels.get(c["qid"], False))
        if c["accepted"]:
            d["accepted"] += 1
            d["hits"] += int(labels.get(c["qid"], False))
        d["binding"][c["binding"]] += 1
    for d in per_type.values():
        d["binding"] = dict(d["binding"])
        d["precision"] = round(d["hits"] / d["accepted"], 4) if d["accepted"] else None
        d["coverage"] = round(d["accepted"] / d["n"], 4) if d["n"] else 0.0
    return {
        "n": n,
        "accepted": len(acc),
        "coverage": round(len(acc) / n, 4) if n else 0.0,
        "accepted_hits": hits,
        "accepted_precision": round(hits / len(acc), 4) if acc else None,
        "baseline_accuracy": round(base_hits / n, 4) if n else 0.0,
        "delta": round(hits / len(acc) - base_hits / n, 4) if acc else None,
        "binding_counts": {k: binding.get(k, 0) for k in ("P", "A", "S", "J", None)},
        "level_failure_counts": {k: fail.get(k, 0) for k in LEVELS},
        "gold_removed_by_binding": {k: dict(v) for k, v in removed.items()},
        "per_type": dict(per_type),
    }


def bootstrap(certs: list[dict], labels: dict[str, bool], reps: int = BOOTSTRAP_REPS,
              seed: int = BOOTSTRAP_SEED, min_cov: float = COVERAGE_TARGET) -> dict:
    rng = random.Random(seed)
    n = len(certs)
    deltas, precs, covs = [], [], []
    all_deltas, all_covs = [], []
    kept = 0
    for _ in range(reps):
        sample = [certs[rng.randrange(n)] for _ in range(n)]
        acc = [c for c in sample if c["accepted"]]
        cov = len(acc) / n
        hits = sum(1 for c in acc if labels.get(c["qid"]))
        base = sum(1 for c in sample if labels.get(c["qid"])) / n
        prec = hits / len(acc) if acc else None
        delta = (prec - base) if acc else None
        all_covs.append(cov)
        if delta is not None:
            all_deltas.append(delta)
        if cov < min_cov:
            continue
        kept += 1
        covs.append(cov)
        if delta is not None:
            precs.append(prec)
            deltas.append(delta)

    def pct(xs: list[float], p: float) -> float | None:
        if not xs:
            return None
        xs = sorted(xs)
        return round(xs[int(p * (len(xs) - 1))], 4)

    return {
        "reps": reps, "kept_coverage_ge_target": kept,
        "delta_ci95": [pct(deltas, 0.025), pct(deltas, 0.975)],
        "delta_median": pct(deltas, 0.5),
        "precision_ci95": [pct(precs, 0.025), pct(precs, 0.975)],
        "coverage_ci95": [pct(covs, 0.025), pct(covs, 0.975)],
        "frac_delta_positive": round(sum(1 for d in deltas if d > 0) / len(deltas), 4) if deltas else None,
        "excludes_zero": bool(deltas and pct(deltas, 0.025) is not None and pct(deltas, 0.025) > 0),
        "unconditional": {
            "coverage_ci95": [pct(all_covs, 0.025), pct(all_covs, 0.975)],
            "delta_ci95": [pct(all_deltas, 0.025), pct(all_deltas, 0.975)],
            "delta_median": pct(all_deltas, 0.5),
            "frac_delta_positive": round(sum(1 for d in all_deltas if d > 0) / len(all_deltas), 4) if all_deltas else None,
        },
    }


def p_interval_audit(rows: list[Row], q: float = AUDIT_Q, reps: int = 200,
                     tau: float = TAU_P) -> dict:
    """Prediction 4: pool-only audit frame does not cover true recall."""
    out = {}
    for frame in ("universe", "pool"):
        rng = random.Random(AUDIT_SEED + (1 if frame == "pool" else 0))
        p = [p_level(r, rng, q=q, reps=reps, tau=tau, frame=frame) for r in rows]
        cover = sum(1 for x in p if x["interval_covers_true"])
        partial = [x for x in p if x["recall_true"] < 1.0]
        cover_partial = sum(1 for x in partial if x["interval_covers_true"])
        det_pos = [x for x in p if x["bias_sign_positive_frac"] > 0.5]
        opt = sum(1 for x in det_pos if x["recall_hat_median"] > x["recall_true"] + 1e-9)
        out[frame] = {
            "n": len(p),
            "interval_coverage": round(cover / len(p), 4) if p else None,
            "n_partial_recall": len(partial),
            "interval_coverage_partial": round(cover_partial / len(partial), 4) if partial else None,
            "certified": sum(1 for x in p if x["certified"]),
            "mean_true_recall": round(sum(x["recall_true"] for x in p) / len(p), 4) if p else None,
            "mean_hat_median": round(sum(x["recall_hat_median"] for x in p) / len(p), 4) if p else None,
            "det_positive_majority": len(det_pos),
            "optimistic_given_det_positive": round(opt / len(det_pos), 4) if det_pos else None,
        }
    return out


def subset_cert(c: dict, keep: tuple[str, ...]) -> dict:
    binding = next((lv for lv in LEVELS if lv in keep and not c["levels"][lv]["certified"]), None)
    return {**c, "accepted": binding is None, "binding": binding}


def ablation_summary(certs: list[dict], labels: dict[str, bool]) -> dict:
    out = {}
    for keep in (("P",), ("A",), ("S",), ("J",),
                 ("P", "A"), ("P", "A", "S"), ("P", "A", "S", "J"),
                 ("A", "S", "J"), ("P", "S", "J"), ("P", "A", "J"), ("P", "A", "S")):
        s = summarize([subset_cert(c, keep) for c in certs], labels)
        out["+".join(keep)] = {k: s[k] for k in ("accepted", "coverage", "accepted_precision",
                                                "baseline_accuracy", "delta", "binding_counts")}
    return out


def grid_sweep(rows120: list[Row], independent: dict, labels: dict[str, bool],
               reps: int = 100) -> list[dict]:
    """tau_P x J acceptance tier: is any point at coverage >= 25%?"""
    taus = (0.1, 0.2, 0.25, 1 / 3, 0.4, 0.5, 0.6, 0.75)
    jgates = {"T0": ("T0",), "T0T1": ("T0", "T1"), "T0T1T2": ("T0", "T1", "T2"), "any": ("T0", "T1", "T2", "T3")}
    cache = {}
    for tau in taus:
        rng = random.Random(AUDIT_SEED)
        certs = [certificate(r, rng, independent[r.qid], tau=tau, reps=reps) for r in rows120]
        cache[tau] = certs
    out = []
    for tau, certs in cache.items():
        for jname, allowed in jgates.items():
            adj = []
            for c in certs:
                j_ok = c["levels"]["J"]["tier"] in allowed
                levels = {**c["levels"], "J": {**c["levels"]["J"], "certified": j_ok}}
                binding = next((lv for lv in LEVELS if not levels[lv]["certified"]), None)
                adj.append({**c, "levels": levels, "binding": binding, "accepted": binding is None})
            s = summarize(adj, labels)
            out.append({"tau_P": round(tau, 4), "j_gate": jname,
                        "coverage": s["coverage"], "accepted": s["accepted"],
                        "precision": s["accepted_precision"], "delta": s["delta"],
                        "meets_both": bool(s["coverage"] >= COVERAGE_TARGET and
                                           s["delta"] is not None and s["delta"] >= MIN_DELTA)})
    return out


def sweep(certs_by_tau: dict[float, list[dict]], labels: dict[str, bool]) -> list[dict]:
    out = []
    for tau, certs in sorted(certs_by_tau.items()):
        s = summarize(certs, labels)
        out.append({
            "tau_P": tau, "coverage": s["coverage"], "accepted_precision": s["accepted_precision"],
            "delta": s["delta"], "accepted": s["accepted"],
            "meets_coverage": s["coverage"] >= COVERAGE_TARGET,
            "meets_delta": (s["delta"] is not None and s["delta"] >= MIN_DELTA
                            and s["coverage"] >= COVERAGE_TARGET),
        })
    return out


# ----------------------------------------------------------------- main
def load(repo: Path):
    data = json.loads((repo / "research/lme_llm_judge/qa_bench_main_full_local.json").read_text())
    raw = data["rows"]
    independent = {}
    for r in csv.DictReader((repo / "research/lme_llm_judge/per_case_pass1.csv").open()):
        independent[r["qid"]] = {
            "indep_label": r["indep_label"] == "yes",
            "local_label": r["local_label"],
            "rubric_pass": r["rubric_pass"], "rubric_coverage": r["rubric_coverage"],
            "note": r["note"],
        }
    return [Row(r) for r in raw], independent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[4])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--audit-reps", type=int, default=AUDIT_REPS)
    ap.add_argument("--bootstrap-reps", type=int, default=BOOTSTRAP_REPS)
    args = ap.parse_args()

    rows, independent = load(args.repo)
    by_qid = {r.qid: r for r in rows}
    sample_qids = list(independent)
    sample = [by_qid[q] for q in sample_qids]
    labels120 = {q: independent[q]["indep_label"] for q in sample_qids}

    # primary 120-row run
    rng = random.Random(AUDIT_SEED)
    certs120 = [certificate(r, rng, independent[r.qid], reps=args.audit_reps) for r in sample]
    primary = summarize(certs120, labels120)
    labels120_em = {q: bool(by_qid[q].em) for q in sample_qids}
    primary_em = summarize(certs120, labels120_em)
    boot = bootstrap(certs120, labels120, reps=args.bootstrap_reps)
    boot_j = bootstrap([subset_cert(c, ("J",)) for c in certs120], labels120, reps=args.bootstrap_reps)
    boot_p = bootstrap([subset_cert(c, ("P",)) for c in certs120], labels120, reps=args.bootstrap_reps)

    # A coverage ledger: per-axis exclusions/unknowns and the gold they remove
    a_axis = defaultdict(lambda: defaultdict(lambda: {"rows": 0, "gold": 0}))
    for c in certs120:
        for ax, v in (c["levels"]["A"].get("axes") or {}).items():
            if v != "ok":
                a_axis[ax][v]["rows"] += 1
                a_axis[ax][v]["gold"] += int(labels120[c["qid"]])
    a_axis_ledger = {k: {kk: dict(vv) for kk, vv in v.items()} for k, v in a_axis.items()}

    # threshold sweep (sensitivity, in-sample)
    sweep_certs = {}
    for tau in (0.1, 0.2, 0.25, 1/3, 0.4, 0.5, 0.6, 0.75):
        rng = random.Random(AUDIT_SEED)
        sweep_certs[round(tau, 4)] = [certificate(r, rng, independent[r.qid], tau=tau,
                                                  reps=max(100, args.audit_reps // 2)) for r in sample]
    sweep_rows = sweep(sweep_certs, labels120)
    ablations = ablation_summary(certs120, labels120)
    grid = grid_sweep(sample, independent, labels120, reps=max(100, args.audit_reps // 2))

    # full-500 run (J uses the saved local judge; target = saved judge label and EM)
    rng = random.Random(AUDIT_SEED)
    certs500 = [certificate(r, rng, None, reps=max(100, args.audit_reps // 2)) for r in rows]
    labels500_judge = {r.qid: r.judge_label for r in rows}
    labels500_em = {r.qid: bool(r.em) for r in rows}
    full_judge = summarize(certs500, labels500_judge)
    full_em = summarize(certs500, labels500_em)

    # P interval audit (prediction 4) on both samples
    p_audit120 = p_interval_audit(sample, reps=200)
    p_audit500 = p_interval_audit(rows, reps=100)

    # J false-accept bound on the 120
    tiers = defaultdict(lambda: {"n": 0, "fa": 0})
    for c in certs120:
        t = c["levels"]["J"]["tier"]
        tiers[t]["n"] += 1
        if t != "T3" and not labels120[c["qid"]]:
            tiers[t]["fa"] += 1
    fa_total = sum(v["fa"] for v in tiers.values())
    acc_total = sum(v["n"] for k, v in tiers.items() if k != "T3")
    j_bound = {
        "per_tier": {k: {"n": v["n"], "false_accepts": v["fa"]} for k, v in sorted(tiers.items())},
        "accepted": acc_total,
        "false_accepts": fa_total,
        "false_accept_rate": round(fa_total / acc_total, 4) if acc_total else None,
        "false_accept_upper95": [round(x, 4) for x in clopper_pearson(fa_total, acc_total)],
    }

    results = {
        "schema": "cea-test/v1",
        "config": {
            "audit_q": AUDIT_Q, "audit_reps": args.audit_reps, "interval": INTERVAL,
            "tau_P": TAU_P, "coverage_target": COVERAGE_TARGET, "min_delta": MIN_DELTA,
            "bootstrap_reps": args.bootstrap_reps, "bootstrap_seed": BOOTSTRAP_SEED,
            "audit_seed": AUDIT_SEED,
        },
        "sample_120": primary,
        "sample_120_em": primary_em,
        "sample_120_a_axis_ledger": a_axis_ledger,
        "sample_120_bootstrap": boot,
        "sample_120_bootstrap_j_only": boot_j,
        "sample_120_bootstrap_p_only": boot_p,
        "sample_120_j_false_accept": j_bound,
        "sample_120_ablations": ablations,
        "threshold_sweep_120": sweep_rows,
        "grid_sweep_120": grid,
        "full_500_judge_target": full_judge,
        "full_500_em_target": full_em,
        "p_interval_audit_120": p_audit120,
        "p_interval_audit_500": p_audit500,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=1))

    # per-row tables
    def write_rows(path: Path, certs: list[dict], extra: dict[str, dict]):
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["qid", "type", "abst", "accepted", "binding", "P", "A", "S", "J",
                        "P_interval", "P_recall_true", "P_recall_hat", "P_bias_pos",
                        "A_axes", "S_closure", "S_frontier", "J_tier", "target"])
            for c in certs:
                p = c["levels"]["P"]; a = c["levels"]["A"]; s = c["levels"]["S"]; j = c["levels"]["J"]
                w.writerow([c["qid"], c["type"], int(c["abst"]), int(c["accepted"]), c["binding"],
                            int(c["P"]), int(c["A"]), int(c["S"]), int(c["J"]),
                            p.get("interval"), p.get("recall_true"), p.get("recall_hat_median"),
                            p.get("bias_sign_positive_frac"),
                            json.dumps(a.get("axes"), sort_keys=True),
                            s.get("closure"), "|".join(s.get("frontier") or []), j.get("tier"),
                            extra.get(c["qid"])])

    write_rows(args.out / "per_row_120.csv", certs120,
               {q: ("indep=yes" if labels120[q] else "indep=no") for q in sample_qids})
    write_rows(args.out / "per_row_500.csv", certs500,
               {r.qid: f"judge={int(r.judge_label)};em={r.em}" for r in rows})

    print(json.dumps({
        "sample_120": {k: primary[k] for k in ("n", "accepted", "coverage", "accepted_precision",
                                               "baseline_accuracy", "delta", "binding_counts",
                                               "level_failure_counts")},
        "bootstrap": {k: boot[k] for k in ("delta_ci95", "frac_delta_positive", "excludes_zero",
                                          "kept_coverage_ge_target")},
        "j_false_accept": j_bound,
        "sweep": sweep_rows,
        "p_audit_120": p_audit120,
        "p_audit_500": p_audit500,
        "full_500_judge": {k: full_judge[k] for k in ("n", "accepted", "coverage", "accepted_precision",
                                                     "baseline_accuracy", "delta", "binding_counts")},
        "full_500_em": {k: full_em[k] for k in ("n", "accepted", "coverage", "accepted_precision",
                                               "baseline_accuracy", "delta", "binding_counts")},
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
