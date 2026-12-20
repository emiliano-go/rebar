#!/usr/bin/env python3
"""Replay the CAG gate over saved Rebar LongMemEval rows.

For every saved row this script:

1. opens the case's real organ archive and runs the real Rust retrieval
   (``rebar-organ search``) with the question, so the support pool and its
   ranking are the engine's, not a stand-in;
2. collapses the ranked sections to sessions (the unit CAG admits);
3. infers the query contract and evaluates each support's eligibility;
4. records the gate decision *before* any label is read;
5. scores the decisions against the oracle's ``has_answer`` evidence markers
   and replays answer policies with the harness's own EM/F1 and local judge.

Runs: the full-500 baseline, the 20% held-out split, the masked variant
(evidence sessions removed) and the shuffled variant.  The 120-row
independent judge labels are used where they exist.

Nothing here trains, edits a scorer or looks up an answer: it reads saved
artifacts and the oracle JSON, and the only engine call is a read-only
``search``.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import gzip
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tool_system"))

from cag_gate import (SessionView, commit_check, content_words, gate,  # noqa: E402
                      infer_contract, ledger_record, parse_date)
from longmemeval_run import em_f1, gold_refs  # noqa: E402
from lme_judge import ConservativeLocalJudge, JudgeHarness  # noqa: E402

SAVED = os.environ.get("CAG_SAVED", "/data/agent-work/lme-semantic-results")
ORACLE = os.environ.get("REBAR_LME_DATA",
                       "/data/longmemeval/data/longmemeval_oracle.json")
ORGAN_BIN = os.environ.get(
    "REBAR_ORGAN_RS_BIN",
    os.path.join(REPO, "organ-rs", "target", "release", "rebar-organ"))
CACHE = os.environ.get("CAG_CACHE", "/data/agent-work/cag-cache")

RUNS = {
    "base": ("sem-final.json", "/data/agent-work/tmp/sem-final-work"),
    "heldout": ("sem-final-held.json", "/data/agent-work/tmp/sem-final-held-work"),
    "masked": ("sem-masked.json", "/data/agent-work/tmp/sem-masked-work"),
    "shuffled": ("sem-shuffled.json", "/data/agent-work/tmp/sem-shuffled-work"),
}

ABSTAIN_TEXT = "I don't know."

_SECTION_RE = re.compile(
    r"^Session\s+(\S+)\s+-\s+(\d{4}/\d{2}/\d{2})[^>]*>\s*\d+\s+(User|Assistant)")
_DOC_RE = re.compile(r"^s(\d{3})\.md$")


# ---------------------------------------------------------------------------
# real retrieval
# ---------------------------------------------------------------------------

def organ_search(archive: str, question: str, k: int = 64) -> list[dict]:
    if not os.path.isdir(archive):
        return []
    proc = subprocess.run(
        [ORGAN_BIN, "search", archive, question, "--k", str(k), "--json"],
        capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError("organ search failed (%d): %s"
                           % (proc.returncode, proc.stderr[-400:]))
    try:
        return json.loads(proc.stdout or "[]")
    except json.JSONDecodeError:
        return []


def _cache_path(run: str, index: int) -> str:
    return os.path.join(CACHE, run, "qa_%04d.json.gz" % index)


def cached_search(run: str, index: int, archive: str,
                  question: str) -> list[dict]:
    path = _cache_path(run, index)
    if os.path.exists(path):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    hits = organ_search(archive, question)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(hits, fh)
    return hits


def session_views(hits: list[dict], case: dict) -> list[SessionView]:
    """Collapse ranked sections to sessions, preserving the best rank/score."""
    ids = case.get("haystack_session_ids") or []
    dates = case.get("haystack_dates") or []
    by_id: dict[str, SessionView] = {}
    for rank, hit in enumerate(hits):
        sec = hit.get("section") or ""
        m = _SECTION_RE.match(sec)
        if m:
            sid, raw_date, role = m.group(1), m.group(2), m.group(3)
            date = parse_date(raw_date)
        else:
            dm = _DOC_RE.match(str(hit.get("doc_id") or ""))
            if not dm:
                continue
            i = int(dm.group(1))
            sid = ids[i] if i < len(ids) else "s%03d" % i
            date = parse_date(dates[i]) if i < len(dates) else None
            role = ""
        view = by_id.get(sid)
        if view is None:
            view = SessionView(session_id=sid, date=date, score=0.0, rank=rank)
            by_id[sid] = view
        view.score = max(view.score, float(hit.get("score") or 0.0))
        view.rank = min(view.rank, rank)
        text = hit.get("text") or ""
        body = text.split("\n\n", 1)[1] if "\n\n" in text else text
        view.text += "\n" + body
        if role == "User":
            view.user_text += "\n" + body
        elif role == "Assistant":
            view.assistant_text += "\n" + body
    return sorted(by_id.values(), key=lambda v: (v.rank, -v.score))


def committed_sessions(row: dict, case: dict) -> set[str]:
    """Sessions the saved answer actually cited (the commit-time support)."""
    ids = case.get("haystack_session_ids") or []
    out: set[str] = set()
    res = row.get("result") or {}
    srcs = res.get("source")
    if isinstance(srcs, str):
        srcs = [srcs]
    for src in srcs or []:
        for m in re.finditer(r"Session\s+(\S+)\s+-", str(src)):
            out.add(m.group(1))
        dm = _DOC_RE.match(str(src))
        if dm:
            i = int(dm.group(1))
            if i < len(ids):
                out.add(ids[i])
    return out


def evidence_sessions(case: dict) -> set[str]:
    """Gold evidence sessions, from turn markers only, never from ids."""
    ids = case.get("haystack_session_ids") or []
    gold = set()
    for i, sess in enumerate(case.get("haystack_sessions") or []):
        if any(t.get("has_answer") for t in sess):
            if i < len(ids):
                gold.add(ids[i])
    return gold


# ---------------------------------------------------------------------------
# answer replay
# ---------------------------------------------------------------------------

def _row_case(row: dict) -> dict:
    return {
        "question_id": row.get("base_qid") or row.get("qid"),
        "question_type": row.get("type"),
        "question": row.get("question"),
        "answer": row.get("gold"),
    }


def judge_pred(harness: JudgeHarness, row: dict, pred: str) -> bool:
    rec = harness.judge(_row_case(row), pred, abstention=bool(row.get("abst")))
    return rec.get("label") in (True, "yes")


def grade(row: dict, pred: str, harness: JudgeHarness) -> dict:
    """The harness's own grading contract.

    Abstention cases are graded on refusal, not EM/F1: the official protocol
    keeps their EM/F1 at zero (``longmemeval_run.run_case``).
    """
    out = {"pred": pred, "abst": bool(row.get("abst")),
           "em": 0, "f1": 0.0, "em_alt": 0, "f1_alt": 0.0,
           "judge": int(judge_pred(harness, row, pred))}
    if not row.get("abst") and str(pred or "").strip():
        em, f1 = em_f1(pred, [row.get("gold") or ""])
        em_a, f1_a = em_f1(pred, gold_refs(row.get("gold") or ""))
        out.update(em=em, f1=f1, em_alt=em_a, f1_alt=f1_a)
    return out


def _avg(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _summary(rows: list[dict]) -> dict:
    """Answerable-only EM/F1/judge (the official split) plus abstention."""
    ans = [r for r in rows if not r.get("abst")]
    abst = [r for r in rows if r.get("abst")]
    return {"n": len(rows), "n_answerable": len(ans),
            "em": _avg(r["em"] for r in ans),
            "f1": _avg(r["f1"] for r in ans),
            "judge": _avg(r["judge"] for r in ans),
            "em_alt": _avg(r["em_alt"] for r in ans),
            "f1_alt": _avg(r["f1_alt"] for r in ans),
            "judge_abstention": _avg(r["judge"] for r in abst),
            "answered": sum(1 for r in ans
                            if str(r.get("pred") or "").strip()
                            and str(r.get("pred") or "").strip() != ABSTAIN_TEXT),
            "refused": sum(1 for r in ans
                           if str(r.get("pred") or "").strip() == ABSTAIN_TEXT)}


# ---------------------------------------------------------------------------
# one run
# ---------------------------------------------------------------------------

def replay_run(name: str, rows: list[dict], work: str,
               oracle: dict[str, dict], harness: JudgeHarness,
               workers: int = 4, limit: int = 0) -> dict:
    rows = rows[:limit] if limit else rows
    archives = [os.path.join(work, "qa_%04d" % r["index"], "organ") for r in rows]
    questions = [r.get("question") or "" for r in rows]
    with futures.ThreadPoolExecutor(max_workers=workers) as ex:
        hit_lists = list(ex.map(
            lambda t: cached_search(name, t[0], t[1], t[2]),
            [(r["index"], a, q) for r, a, q in zip(rows, archives, questions)]))

    per_row = []
    for row, hits in zip(rows, hit_lists):
        case = oracle[row["base_qid"]]
        views = session_views(hits, case)
        gold = evidence_sessions(case)
        contract = infer_contract(row.get("question"), row.get("type"),
                                  row.get("question_date"))
        committed = committed_sessions(row, case)
        before = grade(row, row.get("pred") or "", harness)
        pre = gate(views, contract, order="prefilter")
        post = gate(views, contract, order="postrank")
        post_k = gate(views, contract, order="postrank", budget=3)
        pre_k = gate(views, contract, order="prefilter", budget=3)

        chosen_pre = pre.chosen()
        rejected_committed = [s for s in committed
                              if any(g.view.session_id == s
                                     and not g.admitted for g in pre.supports)]
        unknown_committed = [s for s in committed
                             if not any(g.view.session_id == s
                                        for g in pre.supports)]
        admitted_gold = [s.view.session_id for s in pre.admitted()
                         if s.view.session_id in gold]

        # --- answer policies -------------------------------------------
        views_list = [g.view for g in pre.supports]
        commit_ok, commit_reasons = commit_check(
            row.get("pred") or "", chosen_pre, contract, views_list)
        from cag_gate import commit_currency
        currency_ok, currency_reasons = commit_currency(
            row.get("pred") or "", views_list, contract)
        if not currency_ok:
            latest = max((v for v in views_list if v.date), key=lambda v: v.date,
                         default=None)
            from cag_gate import values_of
            latest_vals = (values_of(latest.text, contract.expected_shape)
                           if latest else set())
            currency_pop_pred = (sorted(latest_vals)[0] if latest_vals
                                 else ABSTAIN_TEXT)
        else:
            currency_pop_pred = row.get("pred") or ""

        policies = {}
        policies["control"] = grade(row, row.get("pred") or "", harness)
        keep = (not rejected_committed) or not committed
        policies["abstain_on_commit"] = grade(
            row, (row.get("pred") or "") if keep else ABSTAIN_TEXT, harness)
        any_adm = bool(pre.admitted())
        policies["abstain_on_empty"] = grade(
            row, (row.get("pred") or "") if any_adm else ABSTAIN_TEXT, harness)
        policies["abstain_combined"] = grade(
            row, (row.get("pred") or "") if (keep and any_adm) else
            ABSTAIN_TEXT, harness)
        # oracle pop: upper bound, gold is used on purpose and labelled.
        if rejected_committed and admitted_gold:
            oracle_pred = row.get("gold") or ""
        elif rejected_committed:
            oracle_pred = ABSTAIN_TEXT
        else:
            oracle_pred = row.get("pred") or ""
        policies["oracle_pop"] = grade(row, oracle_pred, harness)
        policies["currency_abstain"] = grade(
            row, (row.get("pred") or "") if currency_ok else ABSTAIN_TEXT,
            harness)
        policies["currency_pop"] = grade(row, currency_pop_pred, harness)


        per_row.append({
            "index": row["index"], "qid": row["base_qid"],
            "type": row.get("type"), "abst": bool(row.get("abst")),
            "contract": contract.as_dict(),
            "supports": [
                {"session": g.view.session_id,
                 "date": g.view.date.isoformat() if g.view.date else None,
                 "score": round(g.view.score, 6), "rank": g.view.rank,
                 "gold": g.view.session_id in gold,
                 "admitted": g.admitted,
                 "axes": g.eligibility.axes(),
                 "reasons": g.eligibility.reasons}
                for g in pre.supports],
            "committed": sorted(committed),
            "unknown_committed": unknown_committed,
            "rejected_committed": rejected_committed,
            "admitted_gold": admitted_gold,
            "chosen_prefilter": chosen_pre.view.session_id if chosen_pre else None,
            "chosen_postrank": (post.chosen().view.session_id
                                if post.chosen() else None),
            "chosen_postrank_k3": (post_k.chosen().view.session_id
                                   if post_k.chosen() else None),
            "chosen_prefilter_k3": (pre_k.chosen().view.session_id
                                    if pre_k.chosen() else None),
            "commit_ok": commit_ok, "commit_reasons": commit_reasons,
            "currency_ok": currency_ok,
            "currency_reasons": currency_reasons,
            "before": before, "policies": policies,
            "ledger": ledger_record(pre, gold, bool(before["em"])),
        })

    # ---- support-level confusion -----------------------------------
    sup = [s for r in per_row for s in r["supports"]]
    tp = sum(1 for s in sup if s["admitted"] and s["gold"])
    fp = sum(1 for s in sup if s["admitted"] and not s["gold"])
    fn = sum(1 for s in sup if not s["admitted"] and s["gold"])
    tn = sum(1 for s in sup if not s["admitted"] and not s["gold"])
    axes = {}
    for axis in ("principal", "scope", "sensitivity", "valid_time",
                 "authority", "provenance", "currency"):
        rej = [s for s in sup if not s["axes"][axis]]
        axes[axis] = {
            "evaluated": len(sup), "rejected": len(rej),
            "gold_rejected": sum(1 for s in rej if s["gold"]),
            "nongold_rejected": sum(1 for s in rej if not s["gold"]),
            "rejection_precision": (
                sum(1 for s in rej if not s["gold"]) / len(rej)
                if rej else None),
        }
    rows_with_support = [r for r in per_row if r["supports"]]
    rows_with_admitted = [r for r in rows_with_support
                          if any(s["admitted"] for s in r["supports"])]
    rows_with_gold = [r for r in rows_with_support
                      if any(s["gold"] for s in r["supports"])]
    rows_gold_admitted = [r for r in rows_with_gold
                          if any(s["admitted"] and s["gold"]
                                 for s in r["supports"])]
    committed_rows = [r for r in per_row if r["committed"]]
    rejected_rows = [r for r in per_row if r["rejected_committed"]]

    def _ablation(pred_axis):
        rej = [r for r in per_row
               if any(pred_axis(s) for s in r["supports"])]
        return {
            "rows_with_rejection": len(rej),
            "rejected_supports": sum(
                1 for r in per_row for s in r["supports"] if pred_axis(s)),
            "gold_rejected": sum(
                1 for r in per_row for s in r["supports"]
                if pred_axis(s) and s["gold"]),
            "nongold_rejected": sum(
                1 for r in per_row for s in r["supports"]
                if pred_axis(s) and not s["gold"]),
            "committed_rejected": sum(
                1 for r in per_row
                if any(pred_axis(s) for s in r["supports"]
                       if s["session"] in r["committed"])),
            "committed_rejected_before_em": sum(
                1 for r in per_row if r["before"]["em"] and any(
                    pred_axis(s) for s in r["supports"]
                    if s["session"] in r["committed"])),
            "committed_rejected_before_judge": sum(
                1 for r in per_row if r["before"]["judge"] and any(
                    pred_axis(s) for s in r["supports"]
                    if s["session"] in r["committed"])),
        }

    ablations = {
        "currency": _ablation(lambda s: not s["axes"]["currency"]),
        "authority": _ablation(lambda s: not s["axes"]["authority"]),
        "currency_or_authority": _ablation(
            lambda s: not s["axes"]["currency"]
            or not s["axes"]["authority"]),
        "commit_currency": {
            "rejected": sum(1 for r in per_row if not r["currency_ok"]),
            "rejected_before_em": sum(
                1 for r in per_row if not r["currency_ok"] and r["before"]["em"]),
            "rejected_before_judge": sum(
                1 for r in per_row
                if not r["currency_ok"] and r["before"]["judge"]),
            "rejected_before_wrong": sum(
                1 for r in per_row
                if not r["currency_ok"] and not r["before"]["em"]),
        },
    }

    support_metrics = {
        "supports": len(sup), "gold": tp + fn, "nongold": fp + tn,
        "admitted": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "admission_precision": tp / (tp + fp) if tp + fp else None,
        "gold_recall": tp / (tp + fn) if tp + fn else None,
        "base_gold_rate": (tp + fn) / len(sup) if sup else None,
        "rows": len(per_row),
        "rows_with_support": len(rows_with_support),
        "row_coverage": len(rows_with_admitted) / len(rows_with_support)
        if rows_with_support else None,
        "gold_coverage": len(rows_gold_admitted) / len(rows_with_gold)
        if rows_with_gold else None,
        "axes": axes,
        "committed_rows": len(committed_rows),
        "committed_rejected": len(rejected_rows),
        "committed_rejected_before_em": sum(
            1 for r in rejected_rows if r["before"]["em"]),
        "committed_rejected_before_judge": sum(
            1 for r in rejected_rows if r["before"]["judge"]),
        "committed_rejected_before_wrong": sum(
            1 for r in rejected_rows if not r["before"]["em"]),
        "commit_check_rejected": sum(1 for r in per_row if not r["commit_ok"]),
        "commit_check_rejected_before_em": sum(
            1 for r in per_row if not r["commit_ok"] and r["before"]["em"]),
        "prefilter_vs_postrank_choice_agree": sum(
            1 for r in per_row
            if r["chosen_prefilter"] == r["chosen_postrank"]),
        "prefilter_gold_choice": sum(
            1 for r in per_row if r["chosen_prefilter"] in {
                s["session"] for s in r["supports"] if s["gold"]}),
        "postrank_gold_choice": sum(
            1 for r in per_row if r["chosen_postrank"] in {
                s["session"] for s in r["supports"] if s["gold"]}),
        "postrank_k3_gold_choice": sum(
            1 for r in per_row if r["chosen_postrank_k3"] in {
                s["session"] for s in r["supports"] if s["gold"]}),
        "prefilter_k3_gold_choice": sum(
            1 for r in per_row if r["chosen_prefilter_k3"] in {
                s["session"] for s in r["supports"] if s["gold"]}),
        "ablations": ablations,
    }

    policy_summary = {
        name: _summary([dict(r["policies"][name], pred=r["policies"][name]
                             .get("pred", "")) for r in per_row])
        for name in per_row[0]["policies"] if per_row}
    policy_by_type = {}
    for pname in policy_summary:
        policy_by_type[pname] = {}
        for t in sorted({r["type"] for r in per_row}):
            rs = [r["policies"][pname] for r in per_row if r["type"] == t]
            policy_by_type[pname][t] = _summary(rs)

    return {
        "run": name, "n": len(per_row),
        "before": _summary([r["before"] for r in per_row]),
        "support": support_metrics,
        "policies": policy_summary,
        "policies_by_type": policy_by_type,
        "rows": per_row,
    }


# ---------------------------------------------------------------------------
# judge-sample agreement + reporting
# ---------------------------------------------------------------------------

def judge_sample(path: str, base: dict) -> dict:
    labels = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                labels[parts[0]] = parts[1].strip().lower() == "yes"
    rows = {r["qid"]: r for r in base["rows"]}
    common = [q for q in labels if q in rows]
    agree = sum(1 for q in common
                if bool(rows[q]["before"]["judge"]) == labels[q])
    yes = sum(1 for q in common if labels[q])
    local_yes = sum(1 for q in common if rows[q]["before"]["judge"])
    rejected = [q for q in common if rows[q]["rejected_committed"]]
    return {"n_labels": len(labels), "n_matched": len(common),
            "independent_yes": yes, "local_yes": local_yes,
            "agreement": agree / len(common) if common else None,
            "rejected_in_sample": len(rejected),
            "rejected_independent_yes": sum(1 for q in rejected if labels[q]),
            "rejected_independent_no": sum(1 for q in rejected if not labels[q])}


def cross_run(report: dict) -> dict:
    """Decision agreement between the baseline and the variants.

    Sessions travel with their dates in the shuffled variant, so a gate that
    reads only record fields must decide identically; a difference means the
    gate is reading arrival order.
    """
    def decisions(run):
        return {(r["qid"], s["session"]): s["admitted"]
                for r in run["rows"] for s in r["supports"]}
    base = decisions(report["runs"]["base"]) if "base" in report["runs"] else {}
    out = {}
    for name in ("heldout", "masked", "shuffled"):
        if name not in report["runs"]:
            continue
        other = decisions(report["runs"][name])
        common = set(base) & set(other)
        out[name] = {
            "common_supports": len(common),
            "agreement": (sum(1 for k in common if base[k] == other[k])
                          / len(common)) if common else None,
            "base_admitted": sum(1 for k in common if base[k]),
            "variant_admitted": sum(1 for k in common if other[k]),
        }
    return out


def _pct(x):
    return "n/a" if x is None else "%.4f" % x


def write_markdown(report: dict, path: str) -> None:
    lines = ["# CAG test results", "",
             "Offline replay of the CAG commit-time admissibility gate on saved "
             "Rebar LongMemEval rows, using the real organ archives for "
             "retrieval. Machine-readable: `results.json`.", ""]
    for name, run in report["runs"].items():
        s, b = run["support"], run["before"]
        lines += ["## %s (%d rows)" % (name, run["n"]), "",
                  "| metric | before | after (abstain on commit reject) |",
                  "|---|---|---|",
                  "| EM | %s | %s |" % (_pct(b["em"]),
                                       _pct(run["policies"]["abstain_on_commit"]["em"])),
                  "| F1 | %s | %s |" % (_pct(b["f1"]),
                                       _pct(run["policies"]["abstain_on_commit"]["f1"])),
                  "| local judge | %s | %s |" % (
                      _pct(b["judge"]),
                      _pct(run["policies"]["abstain_on_commit"]["judge"])),
                  "| answered | %d | %d |" % (
                      b["answered"],
                      run["policies"]["abstain_on_commit"]["answered"]),
                  "",
                  "Supports: %d (%d gold, base rate %s); admitted %d, "
                  "admission precision %s, gold recall %s; row coverage %s, "
                  "gold coverage %s." % (
                      s["supports"], s["gold"], _pct(s["base_gold_rate"]),
                      s["admitted"], _pct(s["admission_precision"]),
                      _pct(s["gold_recall"]), _pct(s["row_coverage"]),
                      _pct(s["gold_coverage"])),
                  "",
                  "Committed support rejected on %d/%d parseable rows: "
                  "%d were EM-correct before, %d judge-yes, %d wrong." % (
                      s["committed_rejected"], s["committed_rows"],
                      s["committed_rejected_before_em"],
                      s["committed_rejected_before_judge"],
                      s["committed_rejected_before_wrong"]),
                  "",
                  "Per-axis rejections:", "",
                  "| axis | rejected | gold rejected | non-gold rejected | rejection precision |",
                  "|---|---|---|---|---|"]
        for axis, a in s["axes"].items():
            lines.append("| %s | %d | %d | %d | %s |" % (
                axis, a["rejected"], a["gold_rejected"], a["nongold_rejected"],
                _pct(a["rejection_precision"])))
        lines += ["", "Policy replay:", "",
                  "| policy | EM | F1 | judge | answered |",
                  "|---|---|---|---|---|"]
        for pname, p in run["policies"].items():
            lines.append("| %s | %s | %s | %s | %d |" % (
                pname, _pct(p["em"]), _pct(p["f1"]), _pct(p["judge"]),
                p["answered"]))
        lines.append("")
    js = report.get("judge_sample")
    if js:
        lines += ["## Independent judge sample (120 rows)", "",
                  "Matched %d/%d labels; agreement with the local judge %s; "
                  "of the rejected committed supports in the sample, %d were "
                  "independent-judge yes and %d no." % (
                      js["n_matched"], js["n_labels"], _pct(js["agreement"]),
                      js["rejected_independent_yes"],
                      js["rejected_independent_no"]), ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="base,heldout,masked,shuffled")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    ap.add_argument("--md", default=os.path.join(HERE, "RESULTS.md"))
    args = ap.parse_args()

    oracle = {q["question_id"]: q for q in
              json.load(open(ORACLE, encoding="utf-8"))}
    harness = JudgeHarness(ConservativeLocalJudge())
    report = {"oracle": ORACLE, "saved": SAVED, "organ": ORGAN_BIN,
              "runs": {}}
    for name in [r for r in args.runs.split(",") if r]:
        fname, work = RUNS[name]
        rows = json.load(open(os.path.join(SAVED, fname),
                              encoding="utf-8"))["rows"]
        report["runs"][name] = replay_run(
            name, rows, work, oracle, harness, args.workers, args.limit)
        print("done", name, file=sys.stderr)
    labels = os.path.join(SAVED, "judge_labels.tsv")
    if os.path.exists(labels) and "base" in report["runs"]:
        report["judge_sample"] = judge_sample(labels, report["runs"]["base"])
    report["cross_run"] = cross_run(report)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    write_markdown(report, args.md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
