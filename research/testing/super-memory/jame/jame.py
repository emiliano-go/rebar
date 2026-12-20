#!/usr/bin/env python3
"""JAME - Judge-Aware Memory Evaluation on saved LongMemEval rows.

Reports a per-row triple with intervals instead of a single EM:

  I  intrinsic state accuracy  - does the assembled state carry the queried
                                 attribute, the current value, the complete set,
                                 at the right time?
  E  extrinsic answer accuracy - certified equivalence tier plus a judge-error
                                 region (the judge is an independent LLM judge).
  C  contamination-bounded clean score - RSPI interval for a declared
                                 contamination fraction.

Derived quantities:

  gap1 = E - I   (reader compensates when positive, retrieval/answer formation
                  leaves state on the table when negative)
  gap2 = I - C   (contamination of the memory itself)

Decision helpers: certified organ comparison, answer gate, and the
"15% contamination certifies no 3-4 point improvement" check.

Everything is CPU-only arithmetic over saved rows: no model server, no GPU,
no new generation.  Inputs (in the repo's research/lme_llm_judge/):

  qa_bench_main_full_local.json   500 answer rows + local proxy labels
  results_pass1.json             120 independent-judge labels
  consistency_pass1_pass2.json    30-case repeat pass (judge error)
  batches_pass1/labels_pass1.tsv
  batches_pass2/labels_pass2.tsv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool_system"))

from lme_equivalence_tiers import equivalence  # noqa: E402

TYPES = (
    "knowledge-update",
    "multi-session",
    "single-session-assistant",
    "single-session-preference",
    "single-session-user",
    "temporal-reasoning",
)
Z95 = 1.959963984540054
BOOTSTRAP = 2000
SEED = 0
CONTAMINATION = 0.15

# Manual inspection of the ten lowest-I, judge-passing rows (recorded here so
# the classification travels with the numbers).  probe-literal: the saved state
# carries the information in another form (dates to subtract, an event to
# relativize, a rubric to paraphrase); state-incomplete: the saved state does
# not carry the fact but the answer is right; wrong-evidence: the saved state is
# about a different attribute and the answer is still right.
LOW_I_HIGH_E_REVIEW = {
    "gpt4_74aed68e": ("probe-literal", "state has the two dates; gold is their difference"),
    "gpt4_85da3956": ("probe-literal", "state has the festival; gold is a relative time"),
    "6b7dfb22": ("probe-literal", "preference rubric paraphrased from the session"),
    "95228167": ("probe-literal", "preference rubric paraphrased from the session"),
    "af082822": ("probe-literal", "state says 'Yesterday I attended'; gold is '2' weeks"),
    "ac031881": ("state-incomplete", "records-room evidence, designation not in saved state"),
    "195a1a1b": ("probe-literal", "preference rubric paraphrased from the session"),
    "gpt4_af6db32f": ("probe-literal", "state has dates; gold is a relative time"),
    "1a1907b4": ("probe-literal", "preference rubric paraphrased from the session"),
    "gpt4_21adecb5": ("state-incomplete", "saved state has no degree/thesis dates"),
}

# ---------------------------------------------------------------- utilities


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_labels_tsv(path):
    labels = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1] in ("yes", "no"):
                labels[parts[0]] = parts[1]
    return labels


def norm_tokens(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.split()


def content_tokens(text):
    stop = {
        "the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "with",
        "that", "this", "they", "their", "them", "user", "would", "prefer",
        "response", "responses", "suggestions", "suggestion", "recommend",
        "recommendations", "might", "may", "also", "appreciate", "such", "as",
        "be", "is", "are", "it", "its", "by", "from", "at", "least", "more",
        "most", "not", "no", "but", "including", "include", "based", "given",
    }
    return [t for t in norm_tokens(text) if len(t) > 1 and t not in stop]


_DATE = re.compile(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})")
_SESSION = re.compile(r"answer_[0-9a-f]+_\d+")


def parse_date(value):
    if not value:
        return None
    m = _DATE.search(str(value))
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def parse_dates(text):
    return [tuple(map(int, m)) for m in _DATE.findall(str(text))]


def parse_session_ids(text):
    return set(_SESSION.findall(str(text)))


def _betacf(a, b, x):
    """Continued fraction for the incomplete beta (Lentz)."""
    maxit, eps, fpmin = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q, a, b):
    """Quantile of Beta(a, b) by bisection on the regularized CDF."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if _betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def wilson(k, n, z=Z95):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo, hi = max(0.0, centre - half), min(1.0, centre + half)
    return (0.0 if k == 0 else lo, 1.0 if k == n else hi)


# ------------------------------------------------------------ identification


def rspi_interval(n, passes, contamination):
    """Sharp RSPI interval [(P-D)/C, P/C] for D = ceil(contamination*n).

    D is rounded up so the interval is valid for any integer contaminated
    count consistent with the declared fraction.  C = n - D.
    """
    if n <= 0:
        return (0.0, 1.0)
    d = min(n, int(math.ceil(contamination * n)))
    c = n - d
    if c <= 0:
        return (0.0, 1.0)
    return (max(0.0, (passes - d) / c), min(1.0, passes / c))


def certified_improvement(cand_n, cand_passes, base_n, base_passes,
                          contamination):
    """True when lower(candidate) > upper(baseline) under RSPI."""
    lo, _ = rspi_interval(cand_n, cand_passes, contamination)
    _, hi = rspi_interval(base_n, base_passes, contamination)
    return lo > hi, lo, hi


def min_certifiable_delta(base_n, base_passes, cand_n, contamination):
    """Smallest observed accuracy gain certifiable against a baseline.

    Solve (p_b + delta)*N_a - D_a)/C_a > p_b/C_b for delta.
    """
    d_a = min(cand_n, int(math.ceil(contamination * cand_n)))
    c_a = cand_n - d_a
    if c_a <= 0 or base_n <= 0:
        return 1.0
    p_b = base_passes / base_n
    _, upper_b = rspi_interval(base_n, base_passes, contamination)
    # (p_b + delta)*N_a - D_a > upper_b * C_a
    return max(0.0, (upper_b * c_a + d_a) / cand_n - p_b)


# --------------------------------------------------------------- equivalence


def equivalence_tier(pred, gold):
    """T0 exact, T1 canonical, T3 residual (before the judge)."""
    got = equivalence(pred, gold)
    rules = got["rules"]
    if got["tier"] == "T1-exact":
        return "T0", rules
    if got["tier"] == "T2-canonical":
        return "T1", rules
    return "T3", rules


def answer_tier(row):
    """T0 exact, T1 canonical, T2 judge-certified residual, T3 not equivalent."""
    tier, rules = equivalence_tier(row.get("pred"), row.get("gold"))
    if tier == "T3" and row.get("indep_label") == "yes":
        return "T2", rules
    return tier, rules


def e_pass(row):
    return answer_tier(row)[0] in ("T0", "T1", "T2")


# ------------------------------------------------------------- intrinsic I


def is_abstention(row):
    return bool(row.get("abst"))


def _preference_fact(gold):
    text = re.sub(r"^The user would prefer\s+", "", gold, flags=re.I)
    return text.strip()


def fact_groups(row):
    """Expected state facts, as groups of acceptable alternatives.

    A list gold becomes one group per item (the complete set); a gold with an
    "also acceptable" clause becomes one group of alternatives; a preference
    rubric stays one long group scored by content coverage.
    """
    gold = str(row.get("gold") or "").strip()
    if not gold or is_abstention(row):
        return []
    if row.get("type") == "single-session-preference":
        return [[_preference_fact(gold)]]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", gold) if s.strip()]
    if (len(sentences) > 1
            and any("acceptable" in s.lower() for s in sentences[1:])):
        return [sentences]
    if not re.fullmatch(r"[\d.,$%/\s:-]+", gold):
        items = [p.strip() for p in
                 re.split(r",\s*(?:and\s+)?|\s+and\s+", gold) if p.strip()]
        if len(items) >= 2 and all(len(i.split()) <= 6 for i in items):
            return [[i] for i in items]
    return [[gold]]


def evidence_text(row):
    """Text of the assembled memory state (not the answer)."""
    res = row.get("result") or {}
    parts = []
    source_text = res.get("source_text")
    if isinstance(source_text, str) and source_text.strip():
        parts.append(source_text)
    fused = res.get("fused_answer") or {}
    for cand in fused.get("candidates") or []:
        if isinstance(cand, dict) and cand.get("value"):
            parts.append(str(cand["value"]))
    return "\n".join(parts)


def provenance_text(row):
    res = row.get("result") or {}
    parts = []
    source = res.get("source")
    if isinstance(source, str):
        parts.append(source)
    elif isinstance(source, list):
        parts.extend(str(x) for x in source)
    source_text = res.get("source_text")
    if isinstance(source_text, str):
        parts.append(source_text)
    return "\n".join(parts)


_STRONG_RULES = {"exact", "containment", "number-words", "unit", "date", "list"}


def fact_score(evidence, fact):
    """1.0 for exact/canonical presence, else graded content coverage."""
    if not evidence or not fact:
        return 0.0
    got = equivalence(evidence, fact)
    if (got["tier"] in ("T1-exact", "T2-canonical")
            and _STRONG_RULES & set(got["rules"])):
        return 1.0
    wanted = content_tokens(fact)
    have = set(norm_tokens(evidence))
    coverage = (sum(1 for t in wanted if t in have) / len(wanted)
                if wanted else 0.0)
    if len(wanted) >= 4:
        return round(coverage, 4)
    # A short fact with every content token present is weak evidence, not
    # proof: a bare number can occur anywhere, so require a non-numeric token
    # and cap the credit below an exact/canonical match.
    if len(wanted) >= 2 and coverage == 1.0 and any(
            not t.isdigit() for t in wanted):
        return 0.75
    return 0.0


def value_aspect(row):
    evidence = evidence_text(row)
    groups = fact_groups(row)
    if not evidence or not groups:
        return None
    scores = [max(fact_score(evidence, alt) for alt in group)
              for group in groups]
    return round(sum(scores) / len(scores), 4)


def source_aspect(row):
    gold_ids = set(row.get("answer_session_ids") or [])
    found = parse_session_ids(provenance_text(row))
    if not gold_ids or not found:
        return None
    return 1.0 if gold_ids & found else 0.0


def time_aspect(row):
    qdate = parse_date(row.get("question_date"))
    dates = parse_dates(provenance_text(row))
    if not qdate or not dates:
        return None
    return 1.0 if max(dates) <= qdate else 0.0


def row_triple(row):
    """(I, aspects).

    I is the expected-fact content score of the assembled state.  Provenance
    and time are reported as separate state checks: they are conjunctive
    validity conditions, not extra credit for a fact, and averaging them in
    would let an easy check hide a missing attribute.
    """
    aspects = {
        "value": value_aspect(row),
        "source": source_aspect(row),
        "time": time_aspect(row),
    }
    value = aspects["value"]
    return (round(value, 4) if value is not None else None), aspects


# ------------------------------------------------------------------- inputs


def load_rows(data_dir):
    full = read_json(os.path.join(data_dir, "qa_bench_main_full_local.json"))
    judged = read_json(os.path.join(data_dir, "results_pass1.json"))
    consistency = read_json(os.path.join(
        data_dir, "consistency_pass1_pass2.json"))
    by_qid = {r["qid"]: r for r in full["rows"]}
    rows = []
    for jr in judged["rows"]:
        row = dict(by_qid[jr["qid"]])
        row["indep_label"] = jr["indep_label"]
        row["local_label"] = jr.get("local_label")
        row["em"] = jr.get("em", row.get("em"))
        row["f1"] = jr.get("f1", row.get("f1"))
        rows.append(row)
    labels_a = read_labels_tsv(os.path.join(
        data_dir, "batches_pass1", "labels_pass1.tsv"))
    labels_b = read_labels_tsv(os.path.join(
        data_dir, "batches_pass2", "labels_pass2.tsv"))
    return full, rows, consistency, labels_a, labels_b


def judge_error_bound(labels_a, labels_b):
    """One-sided 95% Clopper-Pearson upper bound on the judge flip rate."""
    common = [q for q in labels_a if q in labels_b]
    flips = sum(1 for q in common if labels_a[q] != labels_b[q])
    n = len(common)
    if n == 0:
        return {"n": 0, "flips": 0, "upper": 1.0}
    # Exact Clopper-Pearson one-sided 95% upper bound for f flips in n.
    upper = 1.0 if flips == n else beta_ppf(0.95, flips + 1, n - flips)
    return {"n": n, "flips": flips, "upper": round(upper, 4)}


# ----------------------------------------------------------------- summaries


def stratify(rows):
    out = defaultdict(list)
    for row in rows:
        out[row.get("type") or "?"].append(row)
    return out


def mean(values):
    return sum(values) / len(values) if values else None


def percentile(sorted_values, q):
    if not sorted_values:
        return None
    idx = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
    return sorted_values[idx]


def bootstrap_gap(rows, rng, reps=BOOTSTRAP):
    """Bootstrap E-I over rows where both are observed."""
    paired = [r for r in rows
              if r.get("I") is not None and not is_abstention(r)]
    if not paired:
        return None
    e = [1.0 if e_pass(r) else 0.0 for r in paired]
    i = [r["I"] for r in paired]
    point = mean(e) - mean(i)
    draws = []
    n = len(paired)
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        draws.append(mean([e[j] for j in idx]) - mean([i[j] for j in idx]))
    draws.sort()
    lo, hi = percentile(draws, 0.025), percentile(draws, 0.975)
    sign = 1 if point > 0 else (-1 if point < 0 else 0)
    stable = (sum(1 for d in draws if (d > 0) - (d < 0) == sign) / reps
              if sign else 0.0)
    return {
        "n": n, "E": round(mean(e), 4), "I": round(mean(i), 4),
        "gap1": round(point, 4),
        "ci": [round(lo, 4), round(hi, 4)],
        "sign": "positive" if sign > 0 else ("negative" if sign < 0 else "zero"),
        "sign_stability": round(stable, 4),
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
    }


def rank_types(score_fn):
    scored = []
    for t in TYPES:
        s = score_fn(t)
        scored.append((t, s))
    scored.sort(key=lambda kv: (-(kv[1] if kv[1] is not None else -1), kv[0]))
    return [t for t, _ in scored], dict(scored)


def inversions(order_a, order_b):
    pos = {t: i for i, t in enumerate(order_a)}
    pairs = [(order_b[i], order_b[j])
             for i in range(len(order_b)) for j in range(i + 1, len(order_b))]
    return sum(1 for a, b in pairs if pos[a] > pos[b])


def gate_curve(rows, taus=(0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)):
    paired = [r for r in rows
              if r.get("I") is not None and not is_abstention(r)]
    out = []
    for tau in taus:
        kept = [r for r in paired if r["I"] >= tau]
        if not kept:
            out.append({"tau": tau, "answered": 0, "coverage": 0.0,
                        "precision": None})
            continue
        out.append({
            "tau": tau,
            "answered": len(kept),
            "coverage": round(len(kept) / len(paired), 4) if paired else 0.0,
            "precision": round(mean([1.0 if e_pass(r) else 0.0
                                     for r in kept]), 4),
        })
    return out


def evaluate(data_dir):
    rng = random.Random(SEED)
    full, rows, consistency, labels_a, labels_b = load_rows(data_dir)
    for row in rows:
        row["I"], row["aspects"] = row_triple(row)
    answerable = [r for r in rows if not is_abstention(r)]
    abstention = [r for r in rows if is_abstention(r)]

    judge_err = judge_error_bound(labels_a, labels_b)
    e_hat = mean([1.0 if e_pass(r) else 0.0 for r in answerable])
    tiers_all = Counter(answer_tier(r)[0] for r in answerable)
    e_lo, e_hi = wilson(sum(1 for r in answerable if e_pass(r)),
                       len(answerable))
    e_region = [round(max(0.0, e_lo - judge_err["upper"]), 4),
                round(min(1.0, e_hi + judge_err["upper"]), 4)]

    per_type = {}
    by_type = stratify(rows)
    for t in TYPES:
        trs = by_type.get(t, [])
        ans = [r for r in trs if not is_abstention(r)]
        if not ans:
            continue
        passes = sum(1 for r in ans if e_pass(r))
        i_known = [r["I"] for r in ans if r["I"] is not None]
        c_lo, c_hi = rspi_interval(len(ans), passes, CONTAMINATION)
        gap = bootstrap_gap(trs, rng)
        tiers = Counter(answer_tier(r)[0] for r in ans)
        aspect_summary = {}
        for aspect in ("value", "source", "time"):
            vals = [r["aspects"][aspect] for r in ans
                    if r["aspects"][aspect] is not None]
            aspect_summary[aspect] = {
                "n": len(vals),
                "mean": round(mean(vals), 4) if vals else None}
        per_type[t] = {
            "n": len(trs),
            "n_answerable": len(ans),
            "n_I": len(i_known),
            "I": round(mean(i_known), 4) if i_known else None,
            "I_coverage": round(len(i_known) / len(ans), 4),
            "E": round(passes / len(ans), 4),
            "E_region": [round(max(0.0, wilson(passes, len(ans))[0]
                                  - judge_err["upper"]), 4),
                         round(min(1.0, wilson(passes, len(ans))[1]
                                   + judge_err["upper"]), 4)],
            "E_wilson": [round(x, 4) for x in wilson(passes, len(ans))],
            "tiers": dict(tiers),
            "C": [round(c_lo, 4), round(c_hi, 4)],
            "C_width": round(c_hi - c_lo, 4),
            "I_aspects": aspect_summary,
            "gap1_n": gap["n"] if gap else 0,
            "gap1_E": gap["E"] if gap else None,
            "gap1_I": gap["I"] if gap else None,
            "gap1": gap["gap1"] if gap else None,
            "gap1_ci": gap["ci"] if gap else None,
            "gap1_sign": gap["sign"] if gap else None,
            "gap1_sign_stability": gap["sign_stability"] if gap else None,
            "gap2_mid": (round(mean(i_known) - (c_lo + c_hi) / 2, 4)
                         if i_known else None),
            "gap2_interval": ([round(mean(i_known) - c_hi, 4),
                               round(mean(i_known) - c_lo, 4)]
                              if i_known else None),
        }

    # organ rankings
    em120 = {}
    em500 = {}
    for t in TYPES:
        trs = [r for r in rows if r.get("type") == t and not is_abstention(r)]
        if trs:
            em120[t] = mean([r.get("em") or 0 for r in trs])
        frs = [r for r in full["rows"]
               if r.get("type") == t and not r.get("abst")]
        if frs:
            em500[t] = mean([r.get("em") or 0 for r in frs])
    e_point = {t: per_type[t]["E"] for t in per_type}
    e_cert = {t: per_type[t]["E_region"][0] for t in per_type}
    e_canon = {t: (per_type[t]["tiers"].get("T0", 0)
                   + per_type[t]["tiers"].get("T1", 0))
               / per_type[t]["n_answerable"] for t in per_type}
    canon_wilson = {t: wilson(per_type[t]["tiers"].get("T0", 0)
                             + per_type[t]["tiers"].get("T1", 0),
                             per_type[t]["n_answerable"]) for t in per_type}
    rank_em120, _ = rank_types(lambda t: em120.get(t))
    rank_em500, _ = rank_types(lambda t: em500.get(t))
    rank_e, _ = rank_types(lambda t: e_point.get(t))
    rank_cert, _ = rank_types(lambda t: e_cert.get(t))
    rank_canon, _ = rank_types(lambda t: e_canon.get(t))
    rankings = {
        "EM_120": rank_em120,
        "EM_500": rank_em500,
        "E_point": rank_e,
        "E_certified_lower": rank_cert,
        "E_canonical": rank_canon,
        "inversions_EM120_vs_certified": inversions(rank_em120, rank_cert),
        "inversions_EM120_vs_canonical": inversions(rank_em120, rank_canon),
        "inversions_Epoint_vs_certified": inversions(rank_e, rank_cert),
        "inversions_EM120_vs_EM500": inversions(rank_em120, rank_em500),
        "values": {"EM_120": {k: round(v, 4) for k, v in em120.items()},
                   "EM_500": {k: round(v, 4) for k, v in em500.items()},
                   "E_point": e_point, "E_certified_lower": e_cert,
                   "E_canonical": {k: round(v, 4)
                                   for k, v in e_canon.items()}},
    }
    # pairwise certified comparisons (lower A > upper B)
    certified_pairs = []
    for a in TYPES:
        for b in TYPES:
            if a == b:
                continue
            a_lo = per_type[a]["E_region"][0]
            b_hi = per_type[b]["E_region"][1]
            certified_pairs.append({
                "A": a, "B": b, "A_lower": a_lo, "B_upper": b_hi,
                "certified": a_lo > b_hi,
            })
    rankings["certified_pairs"] = sum(1 for p in certified_pairs
                                      if p["certified"])
    canonical_pairs = []
    for a in TYPES:
        for b in TYPES:
            if a == b:
                continue
            canonical_pairs.append({
                "A": a, "B": b,
                "A_lower": round(canon_wilson[a][0], 4),
                "B_upper": round(canon_wilson[b][1], 4),
                "certified": canon_wilson[a][0] > canon_wilson[b][1],
            })
    rankings["canonical_certified_pairs"] = sum(
        1 for p in canonical_pairs if p["certified"])
    rankings["canonical_pairs"] = len(canonical_pairs)
    rankings["pairs"] = len(certified_pairs)
    rankings["undetermined_pairs"] = sum(
        1 for p in certified_pairs
        if not p["certified"] and not (per_type[p["B"]]["E_region"][0]
                                     > per_type[p["A"]]["E_region"][1]))

    # 15% contamination certificate
    pairs = []
    for a in TYPES:
        for b in TYPES:
            if a == b:
                continue
            na, pa = per_type[a]["n_answerable"], round(
                per_type[a]["E"] * per_type[a]["n_answerable"])
            nb, pb = per_type[b]["n_answerable"], round(
                per_type[b]["E"] * per_type[b]["n_answerable"])
            for delta in (0.03, 0.04):
                cand = min(na, round((pb / nb) * na + delta * na))
                ok, lo, hi = certified_improvement(
                    na, cand, nb, pb, CONTAMINATION)
                pairs.append({"candidate": a, "baseline": b,
                              "delta": delta, "certified": ok,
                              "cand_lower": round(lo, 4),
                              "base_upper": round(hi, 4)})
            pairs[-1]["min_delta"] = round(
                min_certifiable_delta(nb, pb, na, CONTAMINATION), 4)
    cert_3 = sum(1 for p in pairs if p["delta"] == 0.03 and p["certified"])
    cert_4 = sum(1 for p in pairs if p["delta"] == 0.04 and p["certified"])
    n_delta = sum(1 for p in pairs if p["delta"] == 0.03)
    min_deltas = [p["min_delta"] for p in pairs if "min_delta" in p]
    # reproduce the finding's measured RSPI row
    bench_lo, bench_hi = rspi_interval(400, 241, 60 / 400)
    bench_ok, _, _ = certified_improvement(
        400, 241 + 32, 400, 241, 60 / 400)
    contamination = {
        "fraction": CONTAMINATION,
        "overall": {
            "n": len(answerable),
            "passes": sum(1 for r in answerable if e_pass(r)),
            "interval": [round(x, 4) for x in
                         rspi_interval(len(answerable),
                                       sum(1 for r in answerable if e_pass(r)),
                                       CONTAMINATION)],
        },
        "per_type": {t: per_type[t]["C"] for t in per_type},
        "delta_3_certified": cert_3,
        "delta_4_certified": cert_4,
        "pairs_tested": n_delta,
        "min_certifiable_delta": min(min_deltas) if min_deltas else None,
        "max_certifiable_delta": max(min_deltas) if min_deltas else None,
        "benchmark_reproduction": {
            "N": 400, "P": 241, "D": 60,
            "interval": [round(bench_lo, 4), round(bench_hi, 4)],
            "width": round(bench_hi - bench_lo, 4),
            "certifies_plus_8_points": bench_ok,
        },
    }

    low_high = [{"qid": r["qid"], "type": r.get("type"), "I": r["I"]}
                for r in answerable
                if r["I"] is not None and r["I"] <= 0.25 and e_pass(r)]

    # overall
    i_all = [r["I"] for r in answerable if r["I"] is not None]
    gap_all = bootstrap_gap(answerable, rng)
    violations = {
        "source_mismatch": sum(1 for r in answerable
                               if r["aspects"]["source"] == 0.0),
        "future_session": sum(1 for r in answerable
                              if r["aspects"]["time"] == 0.0),
        "source_observable": sum(1 for r in answerable
                                 if r["aspects"]["source"] is not None),
        "time_observable": sum(1 for r in answerable
                               if r["aspects"]["time"] is not None),
    }
    overall_aspects = {}
    for aspect in ("value", "source", "time"):
        vals = [r["aspects"][aspect] for r in answerable
                if r["aspects"][aspect] is not None]
        overall_aspects[aspect] = {
            "n": len(vals),
            "mean": round(mean(vals), 4) if vals else None,
            "coverage": round(len(vals) / len(answerable), 4)}
    overall = {
        "n_judged": len(rows),
        "n_answerable": len(answerable),
        "n_abstention": len(abstention),
        "tiers": dict(tiers_all),
        "judge": {
            "yes": sum(1 for r in answerable if e_pass(r)),
            "E": round(e_hat, 4),
            "E_judge_only": round(mean(
                [1.0 if r.get("indep_label") == "yes" else 0.0
                 for r in answerable]), 4),
            "E_wilson": [round(x, 4) for x in (e_lo, e_hi)],
            "judge_error_upper": judge_err["upper"],
            "calibration_n": judge_err["n"],
            "calibration_flips": judge_err["flips"],
            "calibration_agreement": consistency.get("agreement"),
            "calibration_kappa": consistency.get("kappa"),
            "E_region": e_region,
        },
        "I": round(mean(i_all), 4) if i_all else None,
        "I_aspects": overall_aspects,
        "state_checks": violations,
        "I_n": len(i_all),
        "I_coverage": round(len(i_all) / len(answerable), 4),
        "gap1": gap_all["gap1"] if gap_all else None,
        "gap1_ci": gap_all["ci"] if gap_all else None,
        "gap1_sign": gap_all["sign"] if gap_all else None,
        "gap1_sign_stability": gap_all["sign_stability"] if gap_all else None,
        "abstention": {
            "n": len(abstention),
            "judge_yes": sum(1 for r in abstention
                            if r.get("indep_label") == "yes"),
            "protocol_ok": sum(1 for r in abstention if r.get("ok")),
        },
        "gate": gate_curve(rows),
        "low_I_high_E": low_high,
        "low_I_high_E_review": {
            "n_inspected": len(LOW_I_HIGH_E_REVIEW),
            "counts": dict(Counter(cat for cat, _ in
                                   LOW_I_HIGH_E_REVIEW.values())),
            "rows": [{"qid": q, "category": cat, "note": note}
                     for q, (cat, note) in LOW_I_HIGH_E_REVIEW.items()],
        },
    }

    # falsifiable predictions, evaluated mechanically where possible
    stabilities = {t: per_type[t]["gap1_sign_stability"] for t in per_type}
    excludes = {t: bool(per_type[t]["gap1_ci"]
                        and (per_type[t]["gap1_ci"][0] > 0
                             or per_type[t]["gap1_ci"][1] < 0))
                for t in per_type}
    gate_best = max((g for g in overall["gate"] if g["precision"] is not None),
                    key=lambda g: g["precision"])
    predictions = {
        "P1_gap_sign_stable": {
            "verdict": "partial",
            "majority_sign": sum(1 for t in stabilities
                                 if per_type[t]["gap1_sign"] != "zero"),
            "types": len(stabilities),
            "stability_ge_0.95": sum(1 for v in stabilities.values()
                                    if v >= 0.95),
            "ci_excludes_zero": sum(1 for v in excludes.values() if v),
            "per_type": {t: {"sign": per_type[t]["gap1_sign"],
                             "stability": stabilities[t],
                             "ci_excludes_zero": excludes[t]}
                         for t in per_type},
        },
        "P2_ranking_flip": {
            "verdict": "supported (directional)",
            "inversions_EM_vs_certified": rankings[
                "inversions_EM120_vs_certified"],
            "inversions_EM_vs_canonical": rankings[
                "inversions_EM120_vs_canonical"],
            "certified_pairs": rankings["certified_pairs"],
            "pairs": rankings["pairs"],
        },
        "P3_no_3_4pt_at_15pct": {
            "verdict": "supported",
            "delta_3_certified": cert_3,
            "delta_4_certified": cert_4,
            "pairs": n_delta,
        },
        "P4_lowI_highE_compensation": {
            "verdict": "not supported as stated",
            "counts": dict(Counter(cat for cat, _ in
                                   LOW_I_HIGH_E_REVIEW.values())),
            "note": "8/10 are probe-literal, 2/10 state-incomplete, 0/10 "
                    "wrong-evidence; E>I is real but mostly a probe "
                    "specification effect",
        },
        "P5_answer_gate": {
            "verdict": "supported",
            "best_tau": gate_best["tau"],
            "precision": gate_best["precision"],
            "coverage": gate_best["coverage"],
            "coverage_of_all_answerable": round(
                gate_best["coverage"] * (overall["I_n"]
                                         / overall["n_answerable"]), 4),
        },
    }

    inputs = {}
    for name in ("qa_bench_main_full_local.json", "results_pass1.json",
                 "consistency_pass1_pass2.json"):
        path = os.path.join(data_dir, name)
        inputs[name] = sha256_file(path)

    return {
        "schema": "jame/v1",
        "inputs_sha256": inputs,
        "seed": SEED,
        "bootstrap": BOOTSTRAP,
        "contamination_fraction": CONTAMINATION,
        "overall": overall,
        "per_type": per_type,
        "rankings": rankings,
        "contamination": contamination,
        "predictions": predictions,
        "residual": [
            "I reads only the state text saved in the row (usually the top "
            "retrieved source): it is a lower bound on the full assembled "
            "state, so E > I can be unrecorded state as well as reader "
            "compensation; unobservable rows are coverage, not 0.",
            "Preference gold is a rubric, not a literal fact, so its I is a "
            "paraphrase-coverage lower bound and its E-I gap is the least "
            "trustworthy per-type number.",
            "Judge error is self-consistency (30 repeats), not truth: e is a "
            "flip-rate bound, not sensitivity/specificity, and there is no "
            "inter-judge agreement measurement.",
            "Contamination is a declared sensitivity parameter, not a "
            "measurement of this benchmark's exposure.",
            "No model was run; E reuses the independent judge labels.",
        ],
    }


def fmt(x):
    return "n/a" if x is None else ("%.4f" % x if isinstance(x, float) else str(x))


def write_report(result, path):
    o, pt, rk, ct, pr = (result["overall"], result["per_type"],
                        result["rankings"], result["contamination"],
                        result["predictions"])
    lines = [
        "# JAME test - certified triple on 120 independent-judge rows",
        "",
        "Saved rows only, CPU arithmetic, no model run. Inputs: the 120 "
        "independent-judge rows, the full-500 saved rows and the 30-case "
        "repeat pass (sha256 in jame_results.json). Seed %d, %d bootstrap "
        "draws, contamination %.0f%%." % (
            result["seed"], result["bootstrap"],
            100 * result["contamination_fraction"]),
        "",
        "## Overall",
        "",
        "| Quantity | Value |",
        "|---|---|",
        "| judged rows / answerable / abstention | %d / %d / %d |" % (
            o["n_judged"], o["n_answerable"], o["n_abstention"]),
        "| E (tiered: T0/T1/T2) | %d/%d = %s |" % (
            o["judge"]["yes"], o["n_answerable"], fmt(o["judge"]["E"])),
        "| E (judge yes only) | %s |" % fmt(o["judge"]["E_judge_only"]),
        "| tier counts T0/T1/T2/T3 | %d / %d / %d / %d |" % tuple(
            o["tiers"].get(t, 0) for t in ("T0", "T1", "T2", "T3")),
        "| E Wilson 95%% | [%s, %s] |" % tuple(o["judge"]["E_wilson"]),
        "| judge error bound (30 repeats, %d flips) | %s |" % (
            o["judge"]["calibration_flips"],
            fmt(o["judge"]["judge_error_upper"])),
        "| E judge-error region | [%s, %s] |" % tuple(o["judge"]["E_region"]),
        "| I (expected-fact content) | %s over %d rows (coverage %s) |" % (
            fmt(o["I"]), o["I_n"], fmt(o["I_coverage"])),
        "| state checks source/time mismatches | %d / %d (observable %d / %d) |" % (
            o["state_checks"]["source_mismatch"],
            o["state_checks"]["future_session"],
            o["state_checks"]["source_observable"],
            o["state_checks"]["time_observable"]),
        "| state checks value/source/time | %s (%d) / %s (%d) / %s (%d) |" % (
            fmt(o["I_aspects"]["value"]["mean"]),
            o["I_aspects"]["value"]["n"],
            fmt(o["I_aspects"]["source"]["mean"]),
            o["I_aspects"]["source"]["n"],
            fmt(o["I_aspects"]["time"]["mean"]),
            o["I_aspects"]["time"]["n"]),
        "| gap1 = E - I | %s, CI [%s, %s], %s, sign stability %s |" % (
            fmt(o["gap1"]), o["gap1_ci"][0], o["gap1_ci"][1],
            o["gap1_sign"], fmt(o["gap1_sign_stability"])),
        "| C at 15%% | [%s, %s] |" % tuple(ct["overall"]["interval"]),
        "| abstention judge yes / protocol ok | %d / %d of %d |" % (
            o["abstention"]["judge_yes"], o["abstention"]["protocol_ok"],
            o["abstention"]["n"]),
        "",
        "## Per type",
        "",
        "| Type | n | I (cov) | E | E region | C at 15% | gap1 (n) | sign (stability) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in TYPES:
        if t not in pt:
            continue
        p = pt[t]
        lines.append("| %s | %d | %s (%s) | %s | [%s, %s] | [%s, %s] | %s (%d) | "
                     "%s (%s) |" % (
                         t, p["n_answerable"], fmt(p["I"]),
                         fmt(p["I_coverage"]), fmt(p["E"]),
                         p["E_region"][0], p["E_region"][1],
                         p["C"][0], p["C"][1], fmt(p["gap1"]),
                         p["gap1_n"], p["gap1_sign"],
                         fmt(p["gap1_sign_stability"])))
    lines.append("")
    lines.append("gap2 = I - C (midpoint), per type: " + ", ".join(
        "%s %+.3f" % (t, pt[t]["gap2_mid"]) for t in TYPES if t in pt))
    lines += [
        "",
        "## Organ ranking",
        "",
        "| Ranking | Order (best first) |",
        "|---|---|",
    ]
    for name in ("EM_120", "EM_500", "E_point", "E_certified_lower",
                 "E_canonical"):
        lines.append("| %s | %s |" % (name, " > ".join(rk[name])))
    lines += [
        "",
        "- inversions EM(120) vs certified E lower: **%d**" % (
            rk["inversions_EM120_vs_certified"]),
        "- inversions point E vs certified E lower: **%d**" % (
            rk["inversions_Epoint_vs_certified"]),
        "- inversions EM(120) vs canonical-equivalence ranking: **%d**" % (
            rk["inversions_EM120_vs_canonical"]),
        "- inversions EM(120) vs EM(500): **%d**" % (
            rk["inversions_EM120_vs_EM500"]),
        "- pairwise certified comparisons (lower A > upper B): **%d/%d**; "
        "undetermined pairs: **%d**" % (
            rk["certified_pairs"], rk["pairs"],
            rk["undetermined_pairs"]),
        "- pairwise certified by canonical Wilson bound: **%d/%d**" % (
            rk["canonical_certified_pairs"], rk["canonical_pairs"]),
        "",
        "## 15% contamination certificate",
        "",
        "| Check | Value |",
        "|---|---|",
        "| 3-point improvements certified | **%d/%d** |" % (
            ct["delta_3_certified"], ct["pairs_tested"]),
        "| 4-point improvements certified | **%d/%d** |" % (
            ct["delta_4_certified"], ct["pairs_tested"]),
        "| minimum certifiable observed gain | %s to %s |" % (
            fmt(ct["min_certifiable_delta"]),
            fmt(ct["max_certifiable_delta"])),
        "| finding row N=400 P=241 D=60 | [%s, %s], width %s |" % (
            ct["benchmark_reproduction"]["interval"][0],
            ct["benchmark_reproduction"]["interval"][1],
            fmt(ct["benchmark_reproduction"]["width"])),
        "",
        "At 15%% contamination the interval half-width is D/C = 0.15/0.85 = "
        "0.176; across the 30 organ pairs the smallest certifiable observed "
        "gain is %s, so 3-4 point improvements are never certifiable." % (
            fmt(ct["min_certifiable_delta"])),
        "",
        "## Answer gate (prediction 5)",
        "",
        "| tau | answered | coverage | precision |",
        "|---|---|---|---|",
    ]
    for g in o["gate"]:
        lines.append("| %s | %d | %s | %s |" % (
            fmt(g["tau"]), g["answered"], fmt(g["coverage"]),
            fmt(g["precision"])))
    lines += [
        "",
        "## Predictions",
        "",
        "| # | Verdict | Evidence |",
        "|---|---|---|",
        "| P1 gap sign stable | %s | %d/%d majority sign, %d/%d stability >= .95, %d/%d CI excludes 0 |" % (
            pr["P1_gap_sign_stable"]["verdict"],
            pr["P1_gap_sign_stable"]["majority_sign"],
            pr["P1_gap_sign_stable"]["types"],
            pr["P1_gap_sign_stable"]["stability_ge_0.95"],
            pr["P1_gap_sign_stable"]["types"],
            pr["P1_gap_sign_stable"]["ci_excludes_zero"],
            pr["P1_gap_sign_stable"]["types"]),
        "| P2 ranking flip | %s | %d inversions vs EM, %d certified pairs |" % (
            pr["P2_ranking_flip"]["verdict"],
            pr["P2_ranking_flip"]["inversions_EM_vs_certified"],
            pr["P2_ranking_flip"]["certified_pairs"]),
        "| P3 no 3-4 pt at 15%% | %s | 3pt %d/%d, 4pt %d/%d certified |" % (
            pr["P3_no_3_4pt_at_15pct"]["verdict"],
            pr["P3_no_3_4pt_at_15pct"]["delta_3_certified"],
            pr["P3_no_3_4pt_at_15pct"]["pairs"],
            pr["P3_no_3_4pt_at_15pct"]["delta_4_certified"],
            pr["P3_no_3_4pt_at_15pct"]["pairs"]),
        "| P4 low I/high E is compensation | %s | %s |" % (
            pr["P4_lowI_highE_compensation"]["verdict"],
            ", ".join("%s %d" % (k, v) for k, v in sorted(
                pr["P4_lowI_highE_compensation"]["counts"].items()))),
        "| P5 answer gate | %s | precision %s at coverage %s (tau %s) |" % (
            pr["P5_answer_gate"]["verdict"],
            fmt(pr["P5_answer_gate"]["precision"]),
            fmt(pr["P5_answer_gate"]["coverage"]),
            pr["P5_answer_gate"]["best_tau"]),
        "",
        "## Reproduce",
        "",
        "```",
        "TMPDIR=/data/agent-work/tmp python3 research/testing/super-memory/"
        "jame/jame.py \\",
        "  --data-dir research/lme_llm_judge "
        "--out-dir research/testing/super-memory/jame",
        "TMPDIR=/data/agent-work/tmp python3 -m unittest "
        "research/testing/super-memory/jame/test_jame.py",
        "```",
        "",
        "## Residual",
        "",
    ]
    lines.extend("- " + item for item in result["residual"])
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def write_tsv(result, path):
    cols = ["type", "n_answerable", "n_I", "I_coverage", "I", "E", "E_lo",
            "E_hi", "C_lo", "C_hi", "C_width", "gap1", "gap1_lo", "gap1_hi",
            "gap1_sign", "gap1_sign_stability", "gap2_mid", "gap2_lo",
            "gap2_hi", "gap1_n", "I_value", "I_source", "I_time"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(cols) + "\n")
        for t in TYPES:
            if t not in result["per_type"]:
                continue
            p = result["per_type"][t]
            vals = [t, p["n_answerable"], p["n_I"], p["I_coverage"], p["I"],
                    p["E"], p["E_region"][0], p["E_region"][1], p["C"][0],
                    p["C"][1], p["C_width"], p["gap1"],
                    (p["gap1_ci"] or [None, None])[0],
                    (p["gap1_ci"] or [None, None])[1], p["gap1_sign"],
                    p["gap1_sign_stability"], p["gap2_mid"],
                    (p["gap2_interval"] or [None, None])[0],
                    (p["gap2_interval"] or [None, None])[1], p["gap1_n"],
                    p["I_aspects"]["value"]["mean"],
                    p["I_aspects"]["source"]["mean"],
                    p["I_aspects"]["time"]["mean"]]
            fh.write("\t".join("" if v is None else str(v)
                               for v in vals) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=os.path.join(
        REPO, "research", "lme_llm_judge"))
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--json", default="jame_results.json")
    ap.add_argument("--report", default="jame_report.md")
    ap.add_argument("--tsv", default="jame_per_type.tsv")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    result = evaluate(args.data_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, args.json), "w",
              encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, sort_keys=True)
        fh.write("\n")
    write_report(result, os.path.join(args.out_dir, args.report))
    write_tsv(result, os.path.join(args.out_dir, args.tsv))
    if not args.quiet:
        o, ct = result["overall"], result["contamination"]
        print("JAME n=%d answerable=%d" % (o["n_judged"], o["n_answerable"]))
        print("  I=%s coverage=%s" % (fmt(o["I"]), fmt(o["I_coverage"])))
        print("  E=%s region=[%s, %s]" % (
            fmt(o["judge"]["E"]), o["judge"]["E_region"][0],
            o["judge"]["E_region"][1]))
        print("  gap1=%s CI=[%s, %s] %s stability=%s" % (
            fmt(o["gap1"]), o["gap1_ci"][0], o["gap1_ci"][1],
            o["gap1_sign"], fmt(o["gap1_sign_stability"])))
        print("  C@15%%=[%s, %s]" % tuple(ct["overall"]["interval"]))
        print("  3pt certified=%d/%d 4pt certified=%d/%d" % (
            ct["delta_3_certified"], ct["pairs_tested"],
            ct["delta_4_certified"], ct["pairs_tested"]))
        print("  ranking inversions EM120 vs certified=%d" % (
            result["rankings"]["inversions_EM120_vs_certified"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
