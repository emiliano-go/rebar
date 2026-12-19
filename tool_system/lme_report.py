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

Everything here is a pure function over report dictionaries; it never runs a
case or imports the tool server, so it is safe to run on archived reports.

CLI:
  python3 lme_report.py compare A.json B.json [--gate] [--noise R1.json R2.json]
  python3 lme_report.py determinism R1.json R2.json
  python3 lme_report.py cluster A.json [--examples 5]
  python3 lme_report.py headroom A.json [--cases /data/.../longmemeval_oracle.json]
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
    return 2


if __name__ == "__main__":
    sys.exit(main())
