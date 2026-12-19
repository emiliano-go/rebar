#!/usr/bin/env python3
"""Stable LongMemEval reports: determinism, comparison gate, error buckets.

``qa_bench.py`` writes one JSON report per run.  This module turns a set of
those reports into the things a benchmark loop actually needs:

* ``determinism`` - repeat the same selection and measure how much of the
  result moved.  A benchmark whose per-case verdict flips between identical
  runs cannot support a comparison, so flips are counted per field and per
  question type instead of being hidden in an average.
* ``compare`` / ``gate`` - pair two reports on (qid, seed, repeat), report
  per-type deltas for EM/F1/accuracy/judge/latency/RSS, and fail a gate when
  a delta is larger than the tolerance or the two runs are not comparable
  (different dataset, split, selection or variant set).
* ``cluster_errors`` - group the remaining failures by an observable feature
  (abstained with the evidence present/absent, gold in the prediction but
  not EM, invented number, partial overlap, no overlap, error).  Question
  ids appear only as examples; no bucket is keyed on a specific id.
* ``headroom`` - oracle upper bounds per bucket, so "how much is left" is a
  measured number: judge-yes-but-EM-0, declared alternate gold, contains
  gold, evidence present but abstained.  These are ceilings, not promises.
* ``attribute`` - one causal record per case (retrieval coverage, answer
  source, abstention, invented numbers, question type/date/answer format)
  and exact oracle headroom per attributed bucket.  The attribution names
  the layer that has to change (retrieval, evidence assembly, date
  arithmetic, preference, role, paraphrase, grader, abstention), never a
  question id, so it is a to-do list for the system rather than for the
  benchmark.

Everything here is a pure function over report dictionaries; it never runs a
case or imports the tool server, so it is safe to run on archived reports.

CLI:
  python3 lme_report.py compare A.json B.json [--gate] [--noise R1.json R2.json]
  python3 lme_report.py determinism R1.json R2.json
  python3 lme_report.py cluster A.json [--examples 5]
  python3 lme_report.py headroom A.json [--cases /data/.../longmemeval_oracle.json]
  python3 lme_report.py attribute A.json [--cases /data/.../longmemeval_oracle.json]
"""
import argparse
import hashlib
import json
import sys

SCHEMA = "lme-report/v1"
# Fields whose disagreement between repeats is a real flip, not a formatting
# difference.  Latency and RSS are excluded: they always vary.
STABLE_FIELDS = ("status", "reason", "tool", "pred", "em", "f1", "ok",
                 "correct", "contains_gold", "invented_numbers")
FLIP_FIELDS = ("em", "status_abstain", "answered", "correct")


def _avg(values):
    return sum(values) / len(values) if values else 0.0


def _pct(values):
    return sum(1 for v in values if v) / len(values) if values else 0.0


# ---- report shape ------------------------------------------------------

def rows_of(report):
    """Rows of a report, accepting both the full and a rows-only document."""
    if isinstance(report, list):
        return report
    return list(report.get("rows") or [])


def summary_of(report):
    return report.get("summary") or {} if isinstance(report, dict) else {}


def row_key(row):
    """Identity of one executed job: question, variant seed, repeat."""
    return (str(row.get("qid")), int(row.get("seed") or 0),
            int(row.get("repeat") or 0))


def index_rows(report):
    return {row_key(r): r for r in rows_of(report)}


def dataset_digest(cases):
    """Stable digest of the question ids and gold answers, for comparability."""
    h = hashlib.sha256()
    for q in sorted(cases, key=lambda x: str(x.get("question_id"))):
        h.update(str(q.get("question_id")).encode())
        h.update(b"\0")
        h.update(str(q.get("answer")).encode())
        h.update(b"\0")
    return h.hexdigest()


def run_meta(report):
    """What a comparison must agree on before any delta means anything."""
    s = summary_of(report)
    meta = s.get("run_meta") or {}
    rows = rows_of(report)
    return {
        "dataset_sha256": meta.get("dataset_sha256"),
        "split": meta.get("split", s.get("split")),
        "seed": meta.get("seed", s.get("seed")),
        "variants": meta.get("variants", s.get("variants")),
        "requested": meta.get("requested", s.get("requested")),
        "repeat": meta.get("repeat", 1),
        "n_rows": len(rows),
        "qids_sha256": hashlib.sha256(
            "\n".join(sorted({str(r.get("qid")) for r in rows}))
            .encode()).hexdigest(),
    }


# ---- determinism -------------------------------------------------------

def _flags(row):
    return {
        "em": int(row.get("em") or 0),
        "status_abstain": int(row.get("status") == "abstain"),
        "answered": int(bool(row.get("pred"))),
        "correct": int(bool(row.get("correct"))),
    }


def determinism(runs, examples=10):
    """Agreement across repeated executions of the same selection.

    ``runs`` is a list of row lists (one per repeat, in any order).  A field
    flip is counted only when the same (qid, seed, repeat-base) appears in
    every run; missing rows are reported separately instead of being counted
    as agreement.  ``stable`` requires zero flips in em/abstain/answered.
    """
    # Repeats differ only in the ``repeat`` tag, so the alignment key drops
    # it: comparing (qid, seed, repeat) would find zero common rows between
    # repeat 0 and repeat 1 and call that agreement.
    def det_index(rows):
        return {(str(r.get("qid")), int(r.get("seed") or 0)): r for r in rows}

    indexed = [det_index(r) for r in runs]
    if not indexed:
        return {"runs": 0, "stable": None, "n_common": 0}
    common = set(indexed[0])
    for other in indexed[1:]:
        common &= set(other)
    keys = sorted(common)
    field_flips = {}
    for field in STABLE_FIELDS:
        flips = [k for k in keys
                 if len({json.dumps(indexed[i][k].get(field), sort_keys=True)
                         for i in range(len(indexed))}) > 1]
        field_flips[field] = len(flips)
    flip_qids = {}
    for field in FLIP_FIELDS:
        if field in ("em", "correct", "status_abstain", "answered"):
            bad = [k for k in keys
                   if len({_flags(indexed[i][k])[field]
                           for i in range(len(indexed))}) > 1]
        else:
            bad = []
        flip_qids[field] = {
            "n": len(bad),
            "rate": len(bad) / len(keys) if keys else 0.0,
            "qids": [k[0] for k in bad[:examples]],
        }
    by_type = {}
    for k in keys:
        t = indexed[0][k].get("type")
        d = by_type.setdefault(t, {"n": 0, "em_flips": 0, "abstain_flips": 0})
        d["n"] += 1
        if len({indexed[i][k].get("em") for i in range(len(indexed))}) > 1:
            d["em_flips"] += 1
        if len({indexed[i][k].get("status") for i in range(len(indexed))}) > 1:
            d["abstain_flips"] += 1
    metric_spread = {}
    for name, get in (("em", lambda r: float(r.get("em") or 0)),
                      ("f1", lambda r: float(r.get("f1") or 0)),
                      ("correct", lambda r: float(bool(r.get("correct"))))):
        per_run = [_avg([get(indexed[i][k]) for k in keys])
                   for i in range(len(indexed))]
        metric_spread[name] = {"min": min(per_run), "max": max(per_run),
                               "spread": max(per_run) - min(per_run)}
    em_flips = field_flips["em"]
    abstain_flips = len({k for k in keys
                         if len({indexed[i][k].get("status")
                                 for i in range(len(indexed))}) > 1})
    stable = None if not keys else (em_flips == 0 and abstain_flips == 0)
    return {
        "runs": len(indexed), "n_common": len(keys),
        "n_missing": [len(set(indexed[i]) ^ common) for i in range(len(indexed))],
        "stable": stable, "field_flips": field_flips,
        "flips": flip_qids, "by_type": dict(sorted(by_type.items())),
        "metric_spread": metric_spread,
        "noise": {name: round(v["spread"], 6)
                  for name, v in metric_spread.items()},
    }


def determinism_from_report(report):
    """Determinism section of one report that ran with ``--repeat``."""
    rows = [r for r in rows_of(report)
            if r.get("variant", "baseline") == "baseline"]
    repeats = sorted({int(r.get("repeat") or 0) for r in rows})
    if len(repeats) < 2:
        return None
    runs = [[r for r in rows if int(r.get("repeat") or 0) == i]
            for i in repeats]
    return determinism(runs)


# ---- comparison and gate ----------------------------------------------

def _metric_block(rows):
    ans = [r for r in rows if not r.get("abst")]
    abst = [r for r in rows if r.get("abst")]
    judged = [r for r in ans if r.get("judge_label") is not None]
    return {
        "n": len(rows), "n_answerable": len(ans),
        "em": _avg([float(r.get("em") or 0) for r in ans]),
        "f1": _avg([float(r.get("f1") or 0) for r in ans]),
        "em_alt": _avg([float(r.get("em_alt") or 0) for r in ans]),
        "acc": _avg([float(bool(r.get("correct"))) for r in rows]),
        "answered": sum(1 for r in ans if r.get("pred")),
        "abstain_ok": [sum(1 for r in abst if r.get("ok")), len(abst)],
        "judge_acc": _avg([1.0 if r.get("judge_label") else 0.0
                           for r in judged]),
        "judge_n": len(judged),
        "latency": _avg([float(r.get("latency_s") or 0) for r in rows]),
        "rss_kb": max((int(r.get("rss_kb") or 0) for r in rows), default=0),
        "invented_numbers": sum(len(r.get("invented_numbers") or [])
                                for r in rows),
    }


def compare(report_a, report_b, noise=None, name_a="A", name_b="B"):
    """Paired per-type deltas B - A, plus the flips behind each average.

    ``noise`` is an optional determinism() result (or a plain {"em": x}
    dict); its metric spread is reported beside every delta as the measured
    floor below which a difference is not distinguishable from repetition.
    """
    ia, ib = index_rows(report_a), index_rows(report_b)
    common = sorted(set(ia) & set(ib))
    meta_a, meta_b = run_meta(report_a), run_meta(report_b)
    compatibility = {}
    for field in ("dataset_sha256", "split", "seed", "variants", "requested",
                  "qids_sha256"):
        va, vb = meta_a.get(field), meta_b.get(field)
        compatibility[field] = {"a": va, "b": vb,
                                "same": va == vb or va is None or vb is None}
    compatible = all(v["same"] for v in compatibility.values())
    rows_a = [ia[k] for k in common]
    rows_b = [ib[k] for k in common]
    by_type = {}
    for t in sorted({r.get("type") for r in rows_a} | {r.get("type") for r in rows_b}):
        ba = _metric_block([r for r in rows_a if r.get("type") == t])
        bb = _metric_block([r for r in rows_b if r.get("type") == t])
        by_type[t] = {
            "n": ba["n"],
            "em": [ba["em"], bb["em"]], "delta_em": bb["em"] - ba["em"],
            "f1": [ba["f1"], bb["f1"]], "delta_f1": bb["f1"] - ba["f1"],
            "acc": [ba["acc"], bb["acc"]], "delta_acc": bb["acc"] - ba["acc"],
            "judge_acc": [ba["judge_acc"], bb["judge_acc"]],
            "delta_judge": bb["judge_acc"] - ba["judge_acc"],
            "answered": [ba["answered"], bb["answered"]],
            "abstain_ok": [ba["abstain_ok"], bb["abstain_ok"]],
        }
    flips = {}
    for field in FLIP_FIELDS:
        lost, gained = [], []
        for k in common:
            fa, fb = _flags(ia[k])[field], _flags(ib[k])[field]
            if fa and not fb:
                lost.append(k[0])
            elif fb and not fa:
                gained.append(k[0])
        flips[field] = {"lost": len(lost), "gained": len(gained),
                        "lost_qids": lost[:10], "gained_qids": gained[:10]}
    total_a, total_b = _metric_block(rows_a), _metric_block(rows_b)
    noise_out = {}
    if noise:
        for name in ("em", "f1", "correct"):
            src = noise.get("noise") if isinstance(noise, dict) else {}
            src = src or noise.get("metric_spread") or {}
            noise_out[name] = (src.get(name) or {}).get("spread") \
                if isinstance(src.get(name), dict) else src.get(name)
    return {
        "schema": SCHEMA, "a": name_a, "b": name_b,
        "compatible": compatible, "compatibility": compatibility,
        "n_common": len(common), "n_a": len(ia), "n_b": len(ib),
        "overall": {
            "em": [total_a["em"], total_b["em"]],
            "delta_em": total_b["em"] - total_a["em"],
            "f1": [total_a["f1"], total_b["f1"]],
            "delta_f1": total_b["f1"] - total_a["f1"],
            "acc": [total_a["acc"], total_b["acc"]],
            "delta_acc": total_b["acc"] - total_a["acc"],
            "judge_acc": [total_a["judge_acc"], total_b["judge_acc"]],
            "delta_judge": total_b["judge_acc"] - total_a["judge_acc"],
            "answered": [total_a["answered"], total_b["answered"]],
            "abstain_ok": [total_a["abstain_ok"], total_b["abstain_ok"]],
            "latency": [total_a["latency"], total_b["latency"]],
            "delta_latency": total_b["latency"] - total_a["latency"],
            "rss_kb": [total_a["rss_kb"], total_b["rss_kb"]],
        },
        "flips": flips, "per_type": by_type, "noise_band": noise_out,
    }


def gate(comparison, max_em_drop=0.02, max_judge_drop=0.05,
         max_type_em_drop=None, require_compatible=True, noise_factor=0.0):
    """Pass/fail a comparison against tolerances widened by measured noise.

    A drop is a regression only when it exceeds ``max(configured, noise)``:
    with a deterministic harness the noise is zero and the configured
    tolerance is the whole budget; with a noisy one, a delta inside the
    observed spread is not evidence.
    """
    reasons = []
    if require_compatible and not comparison.get("compatible"):
        bad = [k for k, v in comparison.get("compatibility", {}).items()
               if not v.get("same")]
        reasons.append("runs are not comparable: %s" % ", ".join(bad))
    band = comparison.get("noise_band") or {}
    em_noise = float(band.get("em") or 0.0) * float(noise_factor)
    judge_noise = float(band.get("correct") or 0.0) * float(noise_factor)
    em_budget = max(float(max_em_drop), em_noise)
    judge_budget = max(float(max_judge_drop), judge_noise)
    overall = comparison.get("overall") or {}
    if overall.get("delta_em", 0.0) < -em_budget:
        reasons.append("EM dropped %.4f (budget %.4f)"
                       % (-overall["delta_em"], em_budget))
    if overall.get("delta_judge", 0.0) < -judge_budget:
        reasons.append("judge accuracy dropped %.4f (budget %.4f)"
                       % (-overall["delta_judge"], judge_budget))
    type_budget = (em_budget if max_type_em_drop is None
                   else float(max_type_em_drop))
    type_drops = {t: v["delta_em"] for t, v in
                  (comparison.get("per_type") or {}).items()
                  if v["delta_em"] < -type_budget}
    for t, d in sorted(type_drops.items()):
        reasons.append("%s EM dropped %.4f (budget %.4f)"
                       % (t, -d, type_budget))
    return {
        "pass": not reasons, "reasons": reasons,
        "tolerance": {"em": em_budget, "judge": judge_budget,
                      "per_type_em": type_budget,
                      "noise_factor": noise_factor},
        "em_delta": overall.get("delta_em"),
        "judge_delta": overall.get("delta_judge"),
    }


# ---- error clustering --------------------------------------------------

def _gold_in_text(gold, text):
    """Token-subsequence containment, matching the harness's norm()."""
    import re
    def norm(s):
        s = str(s).lower()
        s = re.sub(r"\b(a|an|the)\b", " ", s)
        s = re.sub(r"[^a-z0-9 ]", " ", s)
        return s.split()
    g, t = norm(gold), norm(text)
    if not g or len(g) > len(t):
        return False
    return any(t[i:i + len(g)] == g for i in range(len(t) - len(g) + 1))


def case_index(cases):
    """qid -> the case's own text, for the evidence-present buckets."""
    out = {}
    for q in cases or []:
        parts = [str(q.get("question") or "")]
        for sess in q.get("haystack_sessions") or []:
            for turn in sess or []:
                parts.append(str(turn.get("content") or ""))
        out[str(q.get("question_id"))] = "\n".join(parts)
    return out


def classify(row, case_text=None):
    """One observable bucket per row; ids are never part of the rule."""
    if row.get("error") or row.get("status") in ("error", "timeout"):
        return "error"
    if row.get("abst"):
        return "abstention_ok" if row.get("ok") else "abstention_missed"
    if row.get("em"):
        return "correct"
    pred = str(row.get("pred") or "")
    gold = row.get("gold")
    if not pred:
        if case_text is not None and _gold_in_text(gold, case_text):
            return "abstained_gold_present"
        return "abstained_gold_absent"
    if row.get("em_alt"):
        return "declared_alt_only"
    if row.get("contains_gold"):
        return "gold_in_pred_not_em"
    if row.get("invented_numbers"):
        return "invented_number"
    f1 = float(row.get("f1") or 0)
    if f1 > 0:
        return "partial_overlap"
    return "no_overlap"


BUCKET_ORDER = ("error", "abstention_missed", "abstained_gold_present",
                "abstained_gold_absent", "declared_alt_only",
                "gold_in_pred_not_em", "invented_number", "partial_overlap",
                "no_overlap", "correct", "abstention_ok")
# Buckets that are not failures: a correct answer and a correct refusal.
NOT_FAILURES = ("correct", "abstention_ok")


def cluster_errors(rows, cases=None, examples=5):
    """Failure buckets with counts, types and example ids (analysis only)."""
    texts = case_index(cases) if cases else {}
    buckets = {}
    for r in rows:
        b = classify(r, texts.get(str(r.get("base_qid") or r.get("qid")))
                     if texts else None)
        d = buckets.setdefault(b, {
            "n": 0, "answerable": 0, "abstention": 0, "types": {},
            "statuses": {}, "reasons": {}, "tools": {},
            "examples": []})
        d["n"] += 1
        d["answerable"] += int(not r.get("abst"))
        d["abstention"] += int(bool(r.get("abst")))
        d["types"][r.get("type")] = d["types"].get(r.get("type"), 0) + 1
        d["statuses"][str(r.get("status"))] = \
            d["statuses"].get(str(r.get("status")), 0) + 1
        if r.get("reason"):
            d["reasons"][str(r["reason"])] = \
                d["reasons"].get(str(r["reason"]), 0) + 1
        if r.get("tool"):
            d["tools"][str(r["tool"])] = d["tools"].get(str(r["tool"]), 0) + 1
        if len(d["examples"]) < examples:
            d["examples"].append({
                "qid": r.get("qid"), "type": r.get("type"),
                "status": r.get("status"), "reason": r.get("reason"),
                "tool": r.get("tool"),
                "gold": str(r.get("gold"))[:160],
                "pred": str(r.get("pred"))[:160],
                "f1": r.get("f1"), "judge": r.get("judge_label"),
                "invented_numbers": r.get("invented_numbers"),
            })
    for d in buckets.values():
        for k in ("types", "statuses", "reasons", "tools"):
            d[k] = dict(sorted(d[k].items(), key=lambda kv: -kv[1]))
    total = sum(d["n"] for d in buckets.values())
    n_failed = sum(d["n"] for b, d in buckets.items() if b not in NOT_FAILURES)
    return {"schema": SCHEMA, "n_rows": len(rows),
            "buckets": {b: buckets[b] for b in BUCKET_ORDER if b in buckets},
            "other": {b: d for b, d in buckets.items() if b not in BUCKET_ORDER},
            "n_failed": n_failed,
            "share_of_failures": {
                b: (d["n"] / n_failed if n_failed else 0.0)
                for b, d in buckets.items() if b not in NOT_FAILURES}}


# ---- headroom ----------------------------------------------------------

def headroom(rows, cases=None):
    """Oracle ceilings: how many failures each measurement could explain.

    Buckets are not additive promises.  ``judge_yes_em_no`` and
    ``contains_gold_em_no`` overlap (both need a better grader), and
    ``evidence_present_abstained`` needs a better answer path.  The
    ``achievable`` block reports the disjoint union of the grader fixes (a
    case counted once) separately from the retrieval/answering ceiling, and
    every number is an upper bound on this run, not an expectation.
    """
    texts = case_index(cases) if cases else {}
    ans = [r for r in rows if not r.get("abst")]
    judge_yes = [r for r in ans
                 if r.get("judge_label") is not None and r.get("judge_label")]
    judge_no = [r for r in ans
                if r.get("judge_label") is not None and not r.get("judge_label")]
    judge_err = [r for r in ans if r.get("judge_error")]
    contains = [r for r in ans if r.get("contains_gold") and not r.get("em")]
    alt = [r for r in ans if r.get("em_alt") and not r.get("em")]
    evidence_present = []
    if texts:
        evidence_present = [
            r for r in ans if not r.get("pred")
            and _gold_in_text(r.get("gold"),
                              texts.get(str(r.get("base_qid") or r.get("qid")),
                                        ""))]
    # The local judge saying yes on an EM-0 row is grader headroom too: the
    # official judge may credit a paraphrase EM cannot.  It is a ceiling,
    # not a claim that every judge-yes row is truly correct.
    grader_fix = ({row_key(r) for r in contains}
                  | {row_key(r) for r in alt}
                  | {row_key(r) for r in judge_yes if not r.get("em")})
    abst_fix = {row_key(r) for r in evidence_present}
    answered_wrong = [r for r in ans if r.get("pred") and not r.get("em")]
    by_type = {}
    for r in ans:
        t = r.get("type")
        d = by_type.setdefault(t, {"n": 0, "em_correct": 0,
                                   "judge_yes": 0, "contains_gold": 0,
                                   "evidence_present_abstained": 0})
        d["n"] += 1
        d["em_correct"] += int(bool(r.get("em")))
        d["judge_yes"] += int(bool(r.get("judge_label")))
        d["contains_gold"] += int(bool(r.get("contains_gold")))
        if texts and any(row_key(r) == row_key(x) for x in evidence_present):
            d["evidence_present_abstained"] += 1
    return {
        "schema": SCHEMA, "n": len(rows), "n_answerable": len(ans),
        "em": _avg([float(r.get("em") or 0) for r in ans]),
        "judge_acc": _avg([1.0 if r.get("judge_label") else 0.0
                           for r in judge_yes + judge_no]),
        "judge_yes_em_no": len([r for r in judge_yes if not r.get("em")]),
        "judge_no_em_yes": len([r for r in judge_no if r.get("em")]),
        "judge_errors": len(judge_err),
        "contains_gold_em_no": len(contains),
        "declared_alt_em_no": len(alt),
        "evidence_present_abstained": len(evidence_present),
        "answered_wrong": len(answered_wrong),
        "achievable": {
            "grader_union": len(grader_fix),
            "evidence_union": len(abst_fix - grader_fix),
            "any_union": len(grader_fix | abst_fix),
            "note": "oracle upper bounds on this run, not expectations",
        },
        "per_type": dict(sorted(by_type.items())),
    }


# ---- failure attribution ----------------------------------------------
#
# ``classify`` groups failures by an observable symptom.  This section goes
# one step further and names the layer that has to change for the case to be
# recovered, then asks what an oracle *of that layer alone* would recover.
# Nothing is keyed on a question id or a gold string at answer time: the
# buckets are question shapes (aggregate, date arithmetic, preference,
# assistant voice) and measured archive facts (were the marked evidence
# turns retrieved, does the archive state the gold anywhere).

ATTRIBUTION_BUCKETS = (
    "error", "abstention_missed", "abstention", "retrieval",
    "evidence_assembly", "aggregation", "date_arithmetic", "preference",
    "role_assistant", "paraphrase", "invented_number", "answer_selection",
    "grader_normalization", "no_overlap", "correct", "abstention_correct",
)
# Buckets whose oracle is "the reader gets the evidence right".
READER_BUCKETS = frozenset({
    "evidence_assembly", "aggregation", "date_arithmetic", "preference",
    "role_assistant", "paraphrase", "invented_number", "answer_selection",
})
ATTRIBUTION_NOT_FAILURES = ("correct", "abstention_correct")

_AGG_RE = None
_DATE_Q_RE = None
_DURATION_RE = None
_MONTH_RE = None


def _rx():
    """The question-shape regexes, compiled once on first use."""
    global _AGG_RE, _DATE_Q_RE, _DURATION_RE, _MONTH_RE
    if _AGG_RE is not None:
        return
    import re
    _AGG_RE = re.compile(
        r"\b(?:how many|how much|how long|in total|total|altogether|"
        r"combined|average|all the|every)\b", re.I)
    _DATE_Q_RE = re.compile(
        r"\b(?:how many|how long|how much|days?|weeks?|months?|years?|"
        r"hours?|minutes?|ago|when|between|first|last|before|after|"
        r"earlier|later|older|newer|date)\b", re.I)
    _DURATION_RE = re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:day|days|week|weeks|month|months|year|years|"
        r"hour|hours|minute|minutes)\b", re.I)
    _MONTH_RE = re.compile(
        r"\b(?:january|february|march|april|may|june|july|august|september|"
        r"october|november|december)\b", re.I)


def _norm_text(s):
    """The harness's SQuAD normalization, mirrored here to stay import-free."""
    import re
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _gold_variants(gold):
    """Gold plus only the alternatives the gold text itself declares.

    Mirrors ``longmemeval_run.gold_refs``: "X. Y is also acceptable",
    "answers ranging from A to B", and a parenthesized "(or X)".  A rubric
    that merely contains "or" stays one reference.
    """
    import re
    base = str(gold).strip()
    refs = [base]
    low = base.lower()
    if "also acceptable" in low:
        parts = re.split(r"(?<=\.)\s+", base)
        if len(parts) > 1:
            refs.append(parts[0].strip())
            for part in parts[1:]:
                p = re.sub(r"\s*\([^)]*\)", "", part)
                p = re.sub(r"(?:is|are) also acceptable.*$", "", p,
                           flags=re.I).strip(" .")
                if p:
                    refs.append(p)
        m = re.search(r"ranging from (\d+) ([a-z]+) to (\d+) \2", low)
        if m:
            a, unit, b = int(m.group(1)), m.group(2), int(m.group(3))
            if 0 <= b - a <= 10:
                refs.extend("%d %s" % (n, unit) for n in range(a, b + 1))
    for m in re.finditer(r"\(or ([^)]+)\)", base):
        refs.append(m.group(1).strip())
    out = []
    for ref in refs:
        if ref and _norm_text(ref) not in {_norm_text(x) for x in out}:
            out.append(ref)
    return out


def _contains_gold(pred, gold):
    """The normalized gold as a token subsequence of the prediction."""
    g = _norm_text(gold).split()
    p = _norm_text(pred).split()
    if not g or len(g) > len(p):
        return False
    return any(p[i:i + len(g)] == g for i in range(len(p) - len(g) + 1))


def _answer_format(gold):
    """The shape an answer has to take, from the gold text alone."""
    import re
    _rx()
    s = str(gold).strip()
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s.replace(",", "")):
        return "number"
    if _DURATION_RE.search(s):
        return "duration"
    if _MONTH_RE.search(s) or re.search(r"\b\d{4}\b", s) \
            or re.search(r"\b\d{1,2}/\d{1,2}\b", s):
        return "date"
    if re.match(r"^(?:yes|no)\b", s, re.I) and len(s.split()) <= 4:
        return "boolean"
    if len(s.split()) > 8 or "," in s:
        return "list"
    return "entity"


def _retrieved_text(row):
    """Every passage the answer path actually had in front of it."""
    res = row.get("result") or {}
    parts = []
    for ev in res.get("evidence") or []:
        if isinstance(ev, dict):
            parts.append(str(ev.get("text") or ""))
    if res.get("source_text"):
        parts.append(str(res["source_text"]))
    src = res.get("source")
    parts.append(src if isinstance(src, str) else json.dumps(src))
    return "\n".join(p for p in parts if p)


def _shingles(tokens, k=5):
    if len(tokens) < k:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}


def _turn_coverage(turn_text, text_shingles):
    """Fraction of a turn's 5-grams present in the retrieved text."""
    tokens = _norm_text(turn_text).split()
    if not tokens:
        return 0.0
    sh = _shingles(tokens)
    return len(sh & text_shingles) / len(sh) if sh else 0.0


def _evidence_coverage(row, case):
    """Did retrieval surface the turns the dataset marks as evidence?

    ``has_answer`` is the precise marker; when a case has none, the
    ``answer_session_ids`` sessions stand in.  A turn counts as retrieved at
    half of its 5-grams, which tolerates a window boundary without calling a
    topical neighbour a hit.
    """
    empty = {"turns": 0, "retrieved": 0, "coverage": 0.0,
             "any": False, "all": False}
    if not case:
        return empty
    text_shingles = _shingles(_norm_text(_retrieved_text(row)).split())
    marked = []
    for sess in case.get("haystack_sessions") or []:
        for turn in sess or []:
            if isinstance(turn, dict) and turn.get("has_answer"):
                marked.append(str(turn.get("content") or ""))
    if not marked:
        wanted = set(case.get("answer_session_ids") or [])
        ids = case.get("haystack_session_ids") or []
        sessions = case.get("haystack_sessions") or []
        for i, sid in enumerate(ids):
            if sid in wanted and i < len(sessions):
                marked.append(" ".join(
                    str(t.get("content") or "") for t in sessions[i]
                    if isinstance(t, dict)))
    covs = [_turn_coverage(m, text_shingles) for m in marked]
    hit = sum(1 for c in covs if c >= 0.5)
    return {"turns": len(marked), "retrieved": hit,
            "coverage": (sum(covs) / len(covs)) if covs else 0.0,
            "any": hit > 0, "all": bool(marked) and hit == len(marked)}


def _archive(case):
    """What the whole archive holds: marked turns and a literal gold."""
    if not case:
        return {"turns": False, "gold": False}
    turns = any(t.get("has_answer")
                for sess in case.get("haystack_sessions") or []
                for t in sess or [] if isinstance(t, dict))
    text = case_index([case]).get(str(case.get("question_id")), "")
    gold = any(_contains_gold(text, g) for g in _gold_variants(
        case.get("answer")))
    return {"turns": turns, "gold": gold}


def _source_path(row):
    """Where the answer came from: memory store, document lanes, or none."""
    res = row.get("result") or {}
    src = res.get("source")
    if isinstance(src, (list, tuple)):
        return "docs" if src else "none"
    if not isinstance(src, str) or not src.strip():
        return "none"
    low = src.lower()
    if low.startswith("memory"):
        return "memory"
    if ".md" in low:
        return "docs"
    return "other"


def attribute_case(row, case=None):
    """One case's evidence, answer path, outcome and blamed layer."""
    _rx()
    case = case or {}
    ev = _evidence_coverage(row, case)
    arc = _archive(case)
    question = str(row.get("question") or case.get("question") or "")
    qtype = row.get("type") or case.get("question_type")
    pred = str(row.get("pred") or "")
    gold = row.get("gold", case.get("answer"))
    retrieved_text = _retrieved_text(row)
    retrieved_gold = any(_contains_gold(retrieved_text, g)
                         for g in _gold_variants(gold))
    refused = not pred
    aggregate = bool(_AGG_RE.search(question))
    date_q = bool(_DATE_Q_RE.search(question)) and qtype == \
        "temporal-reasoning"
    pref = qtype == "single-session-preference"
    asst = qtype == "single-session-assistant"
    invented = list(row.get("invented_numbers") or [])
    f1 = float(row.get("f1") or 0)
    em = int(row.get("em") or 0)
    em_alt = int(row.get("em_alt") or 0)
    cg = int(row.get("contains_gold") or 0)
    judge = row.get("judge_label")
    abst = bool(row.get("abst"))
    ok = int(row.get("ok") or 0)

    if row.get("error") or row.get("status") in ("error", "timeout"):
        bucket = "error"
    elif abst:
        bucket = "abstention_correct" if ok else "abstention_missed"
    elif em:
        bucket = "correct"
    elif em_alt or cg or judge:
        bucket = "grader_normalization"
    elif refused:
        if ev["any"] or retrieved_gold:
            bucket = "abstention"
        elif arc["turns"] or arc["gold"]:
            bucket = "retrieval"
        else:
            bucket = "no_overlap"
    elif ev["any"] or retrieved_gold:
        if aggregate:
            bucket = "aggregation"
        elif date_q:
            bucket = "date_arithmetic"
        elif pref:
            bucket = "preference"
        elif asst:
            bucket = "role_assistant"
        elif invented:
            bucket = "invented_number"
        elif f1 >= 0.5:
            bucket = "paraphrase"
        else:
            bucket = "evidence_assembly"
    elif arc["turns"] or arc["gold"]:
        bucket = "retrieval"
    else:
        bucket = "no_overlap"

    flags = []
    if abst and not ok:
        flags.append("abstention_missed")
    if refused and not abst and ev["any"]:
        flags.append("refused_with_evidence")
    if aggregate:
        flags.append("aggregate_intent")
    if date_q:
        flags.append("date_arithmetic")
    if pref:
        flags.append("preference")
    if asst:
        flags.append("assistant_role")
    if invented:
        flags.append("invented_number")
    if f1 >= 0.5 and not em:
        flags.append("paraphrase")
    if not ev["all"] and not abst:
        flags.append("evidence_incomplete")
    if ev["any"] and not refused and not em and not (em_alt or cg):
        flags.append("evidence_present_wrong")

    rec = {
        "qid": row.get("qid"), "type": qtype, "abst": abst,
        "ok": ok,
        "question_date": row.get("question_date"),
        "gold": str(gold), "gold_format": _answer_format(gold),
        "pred": pred, "pred_format": _answer_format(pred) if pred else None,
        "em": em, "f1": round(f1, 4), "em_alt": em_alt,
        "f1_alt": round(float(row.get("f1_alt") or 0), 4),
        "contains_gold": cg, "judge": judge,
        "rubric_pass": row.get("rubric_pass"),
        "status": row.get("status"), "reason": row.get("reason"),
        "tool": row.get("tool"), "answer_source": _source_path(row),
        "fusion_verdict": (row.get("fusion") or {}).get("verdict"),
        "fusion_matched": len((row.get("fusion") or {}).get("matched") or []),
        "fusion_missed": len((row.get("fusion") or {}).get("missed") or []),
        "fusion_candidates": len(
            (row.get("fusion") or {}).get("candidates") or []),
        "evidence_turns": ev["turns"], "evidence_retrieved": ev["retrieved"],
        "evidence_coverage": round(ev["coverage"], 3),
        "evidence_any": ev["any"], "evidence_all": ev["all"],
        "retrieved_gold": retrieved_gold,
        "archive_turns": arc["turns"], "archive_gold": arc["gold"],
        "refused": refused, "answered_on_abstain": abst and bool(pred),
        "invented_numbers": invented, "flags": flags, "bucket": bucket,
    }
    rec["oracle_local"] = _local_oracle(bucket, rec)
    rec["oracle_ladder"] = _ladder(rec)
    return rec


def _local_oracle(bucket, rec):
    """Could a perfect version of *this bucket's layer alone* recover it?"""
    if bucket in ATTRIBUTION_NOT_FAILURES or bucket == "error":
        return False
    if bucket == "grader_normalization":
        return True
    if bucket == "abstention_missed":
        return True
    if bucket == "abstention":
        return bool(rec["evidence_any"] or rec["retrieved_gold"])
    if bucket in READER_BUCKETS:
        return bool(rec["evidence_all"] or rec["retrieved_gold"])
    if bucket in ("retrieval", "no_overlap"):
        return bool(rec["archive_turns"] or rec["archive_gold"])
    return False


def _ladder(rec):
    """Cheapest layer that can recover the case, counting other layers as is.

    The order is the cost order: a grader/normalization fix is free, an
    abstention decision is local, retrieval is the next layer, and only then
    does the reader have to reason.  ``unreachable`` means no layer-local
    oracle recovers it from this run's observations.
    """
    bucket = rec["bucket"]
    if bucket in ATTRIBUTION_NOT_FAILURES:
        return "solved"
    if bucket == "error":
        return "unreachable"
    if bucket == "grader_normalization":
        return "grader_normalization"
    if bucket == "abstention_missed":
        return "abstention"
    if bucket == "abstention":
        return ("abstention" if (rec["evidence_any"] or rec["retrieved_gold"])
                else "retrieval")
    if not (rec["evidence_all"] or rec["retrieved_gold"]) \
            and (rec["archive_turns"] or rec["archive_gold"]):
        return "retrieval"
    if rec["evidence_all"] or rec["retrieved_gold"]:
        return bucket if bucket in READER_BUCKETS else "reader"
    return "unreachable"


def _judged(rows, backend):
    """Rows with the judge's label/rubric columns, or the rows unchanged.

    The judge is optional on purpose: the attribution is a pure function of
    a report, and a report without judge columns still decomposes.  The
    import is lazy so the default path never loads the judge harness.
    """
    if not backend or backend == "none":
        return rows
    try:
        import lme_judge as J
    except ImportError:
        return rows
    harness = J.JudgeHarness(J.make_backend(backend))
    return J.judge_rows(rows, harness)[0]


def attribute(rows, cases=None, examples=5, judge=None):
    """Per-case attribution plus exact oracle headroom per bucket.

    Two headroom numbers are reported for every bucket:

    ``local``   a perfect oracle of that bucket's own layer, with every other
                layer exactly as it ran.  It answers "if I fix this layer,
                how many cases can move?".
    ``ladder``  the case is charged to the cheapest layer that could recover
                it, so buckets do not double-count the same case.  It answers
                "what is the first thing to fix?".

    Both are ceilings on this run, not expectations.
    """
    rows = _judged(rows, judge)
    case_by_id = {str(q.get("question_id")): q for q in cases or []}
    per_case = [attribute_case(r, case_by_id.get(
        str(r.get("base_qid") or r.get("qid")))) for r in rows]
    buckets = {}
    for rec in per_case:
        d = buckets.setdefault(rec["bucket"], {
            "n": 0, "answerable": 0, "abstention": 0, "types": {},
            "flags": {}, "formats": {}, "sources": {},
            "local": 0, "ladder": 0, "examples": []})
        d["n"] += 1
        d["answerable"] += int(not rec["abst"])
        d["abstention"] += int(rec["abst"])
        for key, field in (("types", "type"), ("formats", "gold_format"),
                           ("sources", "answer_source")):
            value = str(rec.get(field))
            d[key][value] = d[key].get(value, 0) + 1
        for flag in rec["flags"]:
            d["flags"][flag] = d["flags"].get(flag, 0) + 1
        d["local"] += int(rec["oracle_local"])
        # The ladder charges each case to exactly one layer, so a bucket
        # counts only the cases whose cheapest recovery is this bucket.
        d["ladder"] += int(
            rec["oracle_ladder"] == rec["bucket"]
            or (rec["bucket"] == "abstention_missed"
                and rec["oracle_ladder"] == "abstention"))
        if len(d["examples"]) < examples:
            d["examples"].append({
                "qid": rec["qid"], "type": rec["type"],
                "gold": rec["gold"][:120], "pred": rec["pred"][:120],
                "evidence": [rec["evidence_retrieved"], rec["evidence_turns"]],
                "status": rec["status"], "reason": rec["reason"],
            })
    for d in buckets.values():
        for key in ("types", "flags", "formats", "sources"):
            d[key] = dict(sorted(d[key].items(), key=lambda kv: -kv[1]))
    n_failed = sum(d["n"] for b, d in buckets.items()
                   if b not in ATTRIBUTION_NOT_FAILURES)
    n_answerable = sum(1 for r in per_case if not r["abst"])
    correct = sum(1 for r in per_case if r["em"])
    answerable = [r for r in per_case if not r["abst"]]
    local_fix = sum(1 for r in answerable if r["oracle_local"])
    ladder_fix = sum(1 for r in answerable
                     if r["oracle_ladder"] not in ("solved", "unreachable"))
    abstention_fix = sum(1 for r in per_case
                         if r["abst"] and not r["em"] and not r["ok"])
    per_type = {}
    for rec in per_case:
        if rec["abst"]:
            continue
        d = per_type.setdefault(rec["type"], {
            "n": 0, "em": 0, "local": 0, "ladder": 0, "buckets": {}})
        d["n"] += 1
        d["em"] += rec["em"]
        d["local"] += int(rec["oracle_local"])
        d["ladder"] += int(rec["oracle_ladder"] not in
                           ("solved", "unreachable"))
        d["buckets"][rec["bucket"]] = d["buckets"].get(rec["bucket"], 0) + 1
    for d in per_type.values():
        d["buckets"] = dict(sorted(d["buckets"].items(), key=lambda kv: -kv[1]))
    inventory = {
        "cases": len(per_case),
        "with_evidence_turns": sum(1 for r in per_case if r["evidence_turns"]),
        "evidence_retrieved": sum(1 for r in per_case if r["evidence_any"]),
        "evidence_all": sum(1 for r in per_case if r["evidence_all"]),
        "answer_source": {},
        "judged": sum(1 for r in per_case if r["judge"] is not None),
        "rubric": sum(1 for r in per_case if r["rubric_pass"] is not None),
        "abstention": sum(1 for r in per_case if r["abst"]),
        "invented_number": sum(1 for r in per_case if r["invented_numbers"]),
        "question_date": sum(1 for r in per_case if r["question_date"]),
        "gold_format": {},
    }
    for r in per_case:
        inventory["answer_source"][r["answer_source"]] = \
            inventory["answer_source"].get(r["answer_source"], 0) + 1
        inventory["gold_format"][r["gold_format"]] = \
            inventory["gold_format"].get(r["gold_format"], 0) + 1
    return {
        "schema": SCHEMA, "n": len(per_case),
        "n_answerable": n_answerable,
        "em": (correct / n_answerable) if n_answerable else 0.0,
        "correct": correct, "n_failed": n_failed,
        "buckets": {b: buckets[b] for b in ATTRIBUTION_BUCKETS
                    if b in buckets},
        "other": {b: d for b, d in buckets.items()
                  if b not in ATTRIBUTION_BUCKETS},
        "headline": {
            "local_oracle_em": ((correct + local_fix) / n_answerable)
            if n_answerable else 0.0,
            "local_oracle_fix": local_fix,
            "ladder_oracle_em": ((correct + ladder_fix) / n_answerable)
            if n_answerable else 0.0,
            "ladder_oracle_fix": ladder_fix,
            "abstention_fix": abstention_fix,
            "remaining": n_answerable - correct - ladder_fix,
            "note": "ceilings from this run's observations, not expectations",
        },
        "inventory": inventory,
        "per_type": dict(sorted(per_type.items())),
        "per_case": per_case,
    }


def print_attribution(result, stream=sys.stdout):
    h = result["headline"]
    print("ATTRIBUTION n=%d answerable=%d EM %.4f"
          % (result["n"], result["n_answerable"], result["em"]), file=stream)
    inv = result.get("inventory") or {}
    if inv:
        print("  fields: evidence-turn recall %d/%d, judged %d, rubric %d, "
              "abstention %d, invented %d, answer source %s"
              % (inv.get("evidence_retrieved", 0), inv.get("cases", 0),
                 inv.get("judged", 0), inv.get("rubric", 0),
                 inv.get("abstention", 0), inv.get("invented_number", 0),
                 ", ".join("%s=%d" % kv for kv in
                           sorted((inv.get("answer_source") or {}).items(),
                                  key=lambda kv: -kv[1])[:5])), file=stream)
    for name, d in result["buckets"].items():
        print("  %-24s n=%-3d local-fix=%-3d ladder=%-3d types=%s"
              % (name, d["n"], d["local"], d["ladder"],
                 ", ".join("%s=%d" % kv for kv in
                           list(d["types"].items())[:3])), file=stream)
        if d["examples"] and name not in ATTRIBUTION_NOT_FAILURES:
            e = d["examples"][0]
            print("    e.g. %s [%s] ev=%d/%d gold=%r pred=%r"
                  % (e["qid"], e["type"], e["evidence"][0],
                     e["evidence"][1], e["gold"][:60], e["pred"][:60]),
                  file=stream)
    print("  local-oracle EM %.4f (+%d)  ladder EM %.4f (+%d)  "
          "abstention +%d  remaining %d"
          % (h["local_oracle_em"], h["local_oracle_fix"],
             h["ladder_oracle_em"], h["ladder_oracle_fix"],
             h["abstention_fix"], h["remaining"]), file=stream)
    for t, d in result["per_type"].items():
        print("  %-26s n=%-3d EM %-3d local+%-3d ladder+%-3d  %s"
              % (t, d["n"], d["em"], d["local"], d["ladder"],
                 ", ".join("%s=%d" % kv for kv in
                           list(d["buckets"].items())[:3])), file=stream)


# ---- printing ----------------------------------------------------------

def print_determinism(d, stream=sys.stdout):
    if not d:
        print("DETERMINISM no repeated runs in this report", file=stream)
        return
    print("DETERMINISM runs=%d common=%d stable=%s"
          % (d["runs"], d["n_common"], d["stable"]), file=stream)
    print("  field flips: %s" % ", ".join(
        "%s=%d" % kv for kv in d["field_flips"].items()), file=stream)
    for f, v in d["flips"].items():
        print("  %-14s %d flips (%.2f%%) %s"
              % (f, v["n"], 100 * v["rate"], ", ".join(v["qids"])),
              file=stream)
    print("  metric spread: %s" % ", ".join(
        "%s=%.4f" % (k, v["spread"]) for k, v in d["metric_spread"].items()),
        file=stream)


def print_comparison(c, g=None, stream=sys.stdout):
    print("COMPARE %s -> %s  comparable=%s  common=%d"
          % (c["a"], c["b"], c["compatible"], c["n_common"]), file=stream)
    o = c["overall"]
    print("  EM %.4f -> %.4f (%+.4f)  F1 %.4f -> %.4f (%+.4f)  acc %+.4f"
          % (o["em"][0], o["em"][1], o["delta_em"], o["f1"][0], o["f1"][1],
             o["delta_f1"], o["delta_acc"]), file=stream)
    if o["judge_acc"][1] or o["judge_acc"][0]:
        print("  judge %.4f -> %.4f (%+.4f)  answered %s  abstain %s"
              % (o["judge_acc"][0], o["judge_acc"][1], o["delta_judge"],
                 o["answered"], o["abstain_ok"]), file=stream)
    print("  flips: %s" % ", ".join(
        "%s lost=%d gained=%d" % (f, v["lost"], v["gained"])
        for f, v in c["flips"].items()), file=stream)
    for t, v in c["per_type"].items():
        print("  %-26s EM %+.4f  F1 %+.4f  judge %+.4f  n=%d"
              % (t, v["delta_em"], v["delta_f1"], v["delta_judge"], v["n"]),
              file=stream)
    if g is not None:
        print("GATE %s  %s" % ("PASS" if g["pass"] else "FAIL",
                               "; ".join(g["reasons"]) or "within tolerance"),
              file=stream)


def print_clusters(c, stream=sys.stdout):
    print("CLUSTERS rows=%d failed=%d" % (c["n_rows"], c["n_failed"]),
          file=stream)
    for b, d in c["buckets"].items():
        share = c["share_of_failures"].get(b)
        print("  %-26s n=%-3d%s types %s"
              % (b, d["n"], "" if share is None else " (%5.1f%%)" % (100 * share),
                 ", ".join("%s=%d" % kv for kv in list(d["types"].items())[:3])),
              file=stream)
        for e in d["examples"][:2]:
            print("    %s status=%s reason=%s tool=%s"
                  % (e["qid"], e["status"], e["reason"], e["tool"]),
                  file=stream)
            print("      gold: %s" % e["gold"], file=stream)
            print("      pred: %s" % e["pred"].replace("\n", " "),
                  file=stream)


def print_headroom(h, stream=sys.stdout):
    print("HEADROOM answerable=%d EM %.4f judge %.4f"
          % (h["n_answerable"], h["em"], h["judge_acc"]), file=stream)
    print("  judge-yes but EM 0        %d" % h["judge_yes_em_no"], file=stream)
    print("  contains-gold but EM 0    %d" % h["contains_gold_em_no"],
          file=stream)
    print("  declared-alt gold, EM 0   %d" % h["declared_alt_em_no"],
          file=stream)
    print("  evidence present, abstain %d" % h["evidence_present_abstained"],
          file=stream)
    print("  answered wrong            %d" % h["answered_wrong"], file=stream)
    print("  oracle union              %d (grader %d + evidence %d)"
          % (h["achievable"]["any_union"], h["achievable"]["grader_union"],
             h["achievable"]["evidence_union"]), file=stream)


# ---- CLI ---------------------------------------------------------------

def _load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("compare", help="paired deltas and gate between reports")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--noise", nargs="*", default=None,
                   help="reports from repeated runs, for the noise band")
    p.add_argument("--gate", action="store_true")
    p.add_argument("--max-em-drop", type=float, default=0.02)
    p.add_argument("--max-judge-drop", type=float, default=0.05)
    p.add_argument("--max-type-em-drop", type=float, default=None)
    p.add_argument("--noise-factor", type=float, default=0.0)
    p.add_argument("--out", default=None)
    p = sub.add_parser("determinism", help="flip rates across repeated reports")
    p.add_argument("reports", nargs="+")
    p.add_argument("--out", default=None)
    p = sub.add_parser("cluster", help="failure buckets of one report")
    p.add_argument("report")
    p.add_argument("--cases", default=None,
                   help="LongMemEval JSON, for the evidence-present bucket")
    p.add_argument("--examples", type=int, default=5)
    p.add_argument("--out", default=None)
    p = sub.add_parser("headroom", help="oracle ceilings of one report")
    p.add_argument("report")
    p.add_argument("--cases", default=None)
    p.add_argument("--out", default=None)
    p = sub.add_parser("attribute",
                       help="causal per-case attribution and oracle headroom")
    p.add_argument("report")
    p.add_argument("--cases", default=None,
                   help="LongMemEval JSON, for evidence-turn coverage")
    p.add_argument("--examples", type=int, default=5)
    p.add_argument("--judge", choices=["none", "local", "api"],
                   default="none",
                   help="add judge/rubric columns before decomposing "
                        "(local = the deterministic proxy)")
    p.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.cmd == "compare":
        noise = determinism([rows_of(_load(x)) for x in args.noise]) \
            if args.noise else None
        c = compare(_load(args.a), _load(args.b), noise=noise,
                    name_a=args.a, name_b=args.b)
        g = gate(c, max_em_drop=args.max_em_drop,
                 max_judge_drop=args.max_judge_drop,
                 max_type_em_drop=args.max_type_em_drop,
                 noise_factor=args.noise_factor) if args.gate else None
        print_comparison(c, g)
        if args.out:
            json.dump({"comparison": c, "gate": g}, open(args.out, "w"),
                      indent=1)
        return 0 if (g is None or g["pass"]) else 3
    if args.cmd == "determinism":
        d = determinism([rows_of(_load(x)) for x in args.reports])
        print_determinism(d)
        if args.out:
            json.dump(d, open(args.out, "w"), indent=1)
        return 0 if d.get("stable") else 1
    if args.cmd == "cluster":
        cases = _load(args.cases) if args.cases else None
        c = cluster_errors(rows_of(_load(args.report)), cases,
                           examples=args.examples)
        print_clusters(c)
        if args.out:
            json.dump(c, open(args.out, "w"), indent=1)
        return 0
    if args.cmd == "headroom":
        cases = _load(args.cases) if args.cases else None
        h = headroom(rows_of(_load(args.report)), cases)
        print_headroom(h)
        if args.out:
            json.dump(h, open(args.out, "w"), indent=1)
        return 0
    if args.cmd == "attribute":
        cases = _load(args.cases) if args.cases else None
        a = attribute(rows_of(_load(args.report)), cases,
                      examples=args.examples, judge=args.judge)
        print_attribution(a)
        if args.out:
            json.dump(a, open(args.out, "w"), indent=1)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
