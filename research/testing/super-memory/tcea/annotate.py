#!/usr/bin/env python3
"""Offline clock/aspect annotation of saved LongMemEval oracle rows.

TCEA (super-memory finding 3.1) says event, ingest and consumer time are
different clocks, and aspect is a first-class field.  This script tags each
question with the clock(s) its answer governs, tags whether aspect can
matter, locates the session(s) that actually carry the gold answer, and then
joins a saved qa_bench report against those tags.

Everything here is deterministic and reads only the dataset and a saved
report: no engine, no model, no judge.

Usage:
  python3 annotate.py --rows <qa_bench.json> --out <annotation.json> [--md out.md]
"""
import argparse
import json
import os
import re

DATA = "/data/longmemeval/data/longmemeval_oracle.json"

_DATE_RE = re.compile(r"(\d{4})/(\d{2})/(\d{2})")


def parse_date(raw):
    m = _DATE_RE.search(str(raw or ""))
    return "%s-%s-%s" % m.groups() if m else None


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def tokens(text):
    return set(norm(text).split())


# ---------------------------------------------------------------- clocks
_CONSUMER = re.compile(
    r"\b(?:current(?:ly)?|now|nowadays|these days|still|latest|most recent|"
    r"right now|at the moment|so far|today|as of)\b", re.I)
_EVENT = re.compile(
    r"\b(?:when|what date|what day|which (?:day|month|year|date)|how many "
    r"(?:days|weeks|months|years|hours|minutes|times)|how long|how old|"
    r"between|before|after|first|last|earliest|latest|order|duration|ago|"
    r"since|weekend|week|month|year)\b", re.I)
_INGEST = re.compile(
    r"\b(?:initial(?:ly)?|original(?:ly)?|at first|previous(?:ly)?|used to|"
    r"before (?:i|the) (?:changed|updated|switched)|when did i (?:first|last)|"
    r"first told|last told|update[ds]?|correction)\b", re.I)


def clock_tags(q, qtype):
    """(primary, all) governing clocks for one question.

    ``consumer``: the answer is the value current at the question date.
    ``event``: the answer is a date/interval/order/count over events.
    ``ingest``: the answer is which statement arrived first/last, not when
    the event happened.
    """
    text = q.get("question") or ""
    tags = []
    if qtype == "knowledge-update":
        tags.append("consumer")
    if _CONSUMER.search(text):
        tags.append("consumer")
    if _EVENT.search(text):
        tags.append("event")
    if _INGEST.search(text):
        tags.append("ingest")
    # a one-session question has nothing to select between: the clock is a
    # reading problem, not a retrieval problem.
    if len(q.get("haystack_sessions") or []) <= 1:
        tags.append("single")
    out = []
    for t in tags:
        if t not in out:
            out.append(t)
    primary = out[0] if out else ("single" if len(
        q.get("haystack_sessions") or []) <= 1 else "event")
    return primary, out


# --------------------------------------------------------------- aspect
_ASPECT_STANDING = re.compile(
    r"\b(?:is|are|am|keep|keeps|own|owns|like|likes|prefer|prefers|have|has|"
    r"always|usually|normally)\b", re.I)
_ASPECT_ONGOING = re.compile(
    r"\b(?:still|currently|ongoing|since|so far|have been|has been|"
    r"for the past|these days|now|until now)\b", re.I)
_ASPECT_COMPLETED = re.compile(
    r"\b(?:used to|no longer|finished|ended|stopped|sold|returned|moved out|"
    r"gave (?:it|them|away)|completed|was|were|had|last (?:year|month|week)|"
    r"\d+ (?:days?|weeks?|months?|years?) ago|until)\b", re.I)


def aspect_of(text):
    """Aspect of a statement: completed > ongoing > standing > unknown.

    A completed marker wins because "I used to own it" is past even though
    the word "own" is present; an ongoing marker next, because "still have"
    is present even though it names an end state.  This is a surface
    classifier, deliberately simple and reported as a heuristic.
    """
    s = str(text or "")
    if _ASPECT_COMPLETED.search(s):
        return "completed"
    if _ASPECT_ONGOING.search(s):
        return "ongoing"
    if _ASPECT_STANDING.search(s):
        return "standing"
    return "unknown"


_ASPECT_Q_ONGOING = re.compile(
    r"\b(?:still|currently|how long|so far|ongoing|these days|now)\b", re.I)
_ASPECT_Q_COMPLETED = re.compile(
    r"\b(?:used to|no longer|before|previous(?:ly)?|how many .* did|"
    r"how long did|finished|ended|initially|originally)\b", re.I)


def question_aspect(q):
    text = q.get("question") or ""
    if _ASPECT_Q_COMPLETED.search(text):
        return "completed"
    if _ASPECT_Q_ONGOING.search(text):
        return "ongoing"
    return "standing"


def answer_kind(q):
    """Shape of the gold answer, by its own form (not the question's)."""
    a = q.get("answer")
    s = str(a or "")
    if isinstance(a, (int, float)) or re.fullmatch(r"\d+(?:\.\d+)?", s.strip()):
        return "count" if not re.search(r"[a-z]", s.lower()) else "other"
    if re.search(r"\b\d+ (?:days?|weeks?|months?|years?|hours?|minutes?)\b",
                 s, re.I):
        return "duration"
    if re.search(r"\b(?:19|20)\d{2}\b|\b(?:january|february|march|april|may|"
                 r"june|july|august|september|october|november|december)\b",
                 s, re.I):
        return "date"
    if re.search(r"[$€£]\s?\d", s):
        return "money"
    if len(s.split()) <= 4:
        return "name"
    return "other"


# ------------------------------------------------------- gold bearing
def session_text(sess):
    return "\n".join(str(t.get("content") or "") for t in sess or [])


def gold_bearing_sessions(q):
    """Sessions whose text carries the gold answer.

    Sentence-level and fuzzy on purpose.  A LongMemEval gold answer is often
    a short value the turn states in a longer sentence ("level 100" inside
    "my coffee level is 100"), so exact whole-session containment misses it.
    A sentence matches when it contains the normalized answer, or when it
    holds every content token of the answer (numbers and dates included).
    Empty when the answer is a rubric or a paraphrase no turn repeats -
    reported as unknown, never guessed.
    """
    ans = str(q.get("answer") or "")
    na = norm(ans)
    if not na:
        return []
    toks = [t for t in na.split() if len(t) > 1]
    out = []
    for sid, sess in zip(q.get("haystack_session_ids") or [],
                        q.get("haystack_sessions") or []):
        full = norm(session_text(sess))
        if na and na in full:
            out.append(sid)
            continue
        for sent in re.split(r"(?<=[.!?])\s+", session_text(sess)):
            txt = norm(sent)
            if not txt:
                continue
            words = set(txt.split())
            if toks and all(t in words for t in toks):
                out.append(sid)
                break
    return out


# ------------------------------------------------------------- row join
_SRC_SESSION = re.compile(r"Session\s+(\S+?)\s+-\s+(\d{4}/\d{2}/\d{2})")
_SRC_FILE = re.compile(r"\bs(\d{3})\.md\b")


def cited_sessions(row, session_ids=()):
    """(session ids, dates) named by a saved row's source strings.

    The archive writes sessions as s000.md in haystack order, so a
    file-level citation maps back to the session id at that index; an
    explicit "Session <id> - <date>" is used as written.
    """
    res = row.get("result") or {}
    vals = []
    src = res.get("source")
    if isinstance(src, str):
        vals.append(src)
    elif isinstance(src, list):
        vals.extend(str(s) for s in src)
    for rec in res.get("records") or []:
        s = rec.get("source") if isinstance(rec, dict) else None
        if isinstance(s, str):
            vals.append(s)
    ids, dates = [], []
    for v in vals:
        for m in _SRC_SESSION.finditer(v):
            if m.group(1) not in ids:
                ids.append(m.group(1))
            dates.append(parse_date(m.group(2)))
        for m in _SRC_FILE.finditer(v):
            i = int(m.group(1))
            if i < len(session_ids) and session_ids[i] not in ids:
                ids.append(session_ids[i])
    return ids, dates


def annotate_case(q):
    primary, tags = clock_tags(q, q.get("question_type"))
    gold_sessions = gold_bearing_sessions(q)
    sessions = q.get("haystack_sessions") or []
    dates = [parse_date(d) for d in (q.get("haystack_dates") or [])]
    qdate = parse_date(q.get("question_date"))
    aspects = [aspect_of(session_text(s)) for s in sessions]
    # ingest order is the haystack order the runner writes s000.md, s001.md;
    # event order is the session date.  They disagree when the slice is not
    # chronological, which is exactly the clock distinction TCEA names.
    order_inversions = 0
    for i in range(len(dates)):
        for j in range(i + 1, len(dates)):
            if dates[i] and dates[j] and dates[i] > dates[j]:
                order_inversions += 1
    return {
        "qid": q.get("question_id"),
        "type": q.get("question_type"),
        "question": q.get("question"),
        "answer": q.get("answer"),
        "answer_kind": answer_kind(q),
        "question_date": qdate,
        "clock_primary": primary,
        "clock_tags": tags,
        "question_aspect": question_aspect(q),
        "aspect_required": (question_aspect(q) != "standing"
                            or answer_kind(q) in ("date", "duration")),
        "n_sessions": len(sessions),
        "session_dates": dates,
        "ingest_order_inversions": order_inversions,
        "ingest_disagrees_with_event": order_inversions > 0,
        "answer_session_ids": q.get("answer_session_ids") or [],
        "gold_bearing_sessions": gold_sessions,
        "gold_bearing_known": bool(gold_sessions),
        "session_aspects": dict(zip(q.get("haystack_session_ids") or [],
                                   aspects)),
    }


def join_rows(cases, rows):
    by_qid = {c["qid"]: c for c in cases}
    out = []
    for r in rows:
        if r.get("variant") not in (None, "baseline"):
            continue
        c = by_qid.get(r.get("base_qid") or r.get("qid"))
        if not c:
            continue
        ids, dates = cited_sessions(r, c["answer_session_ids"])
        latest = max((d for d in c["session_dates"] if d), default=None)
        cited_date = max((d for d in dates if d), default=None)
        gold = set(c["gold_bearing_sessions"])
        cited = set(ids)
        # The session the governing clock would select, when the gold-bearing
        # set makes that decidable: consumer time asks for the newest gold
        # session, ingest time for the one that arrived last, event time for
        # the dated one (all dates equal on a tie).
        gold_dates = {sid: c["session_dates"][i]
                      for i, sid in enumerate(c["answer_session_ids"])
                      if i < len(c["session_dates"]) and sid in gold}
        clock_session = None
        if gold_dates:
            if c["clock_primary"] == "consumer":
                clock_session = max(gold_dates, key=lambda s: gold_dates[s] or "")
            elif c["clock_primary"] == "ingest":
                order = {sid: i for i, sid in
                         enumerate(c["answer_session_ids"])}
                clock_session = max(gold_dates, key=lambda s: order.get(s, 0))
            else:
                clock_session = max(gold_dates, key=lambda s: gold_dates[s] or "")
        if r.get("abst"):
            err = "abstention"
        elif not cited:
            err = "no_citation"
        elif gold and cited & gold:
            err = "right_session" if r.get("em") else "right_session_wrong_value"
        elif gold:
            err = "wrong_session"
        else:
            err = "unknown_gold"
        rec = dict(c)
        rec.update({
            "em": r.get("em") or 0, "f1": r.get("f1") or 0.0,
            "correct": r.get("correct") or 0, "abst": bool(r.get("abst")),
            "judge": r.get("judge_label"),
            "status": r.get("status"), "pred": r.get("pred"),
            "cited_sessions": ids,
            "cited_date": cited_date,
            "cited_any": bool(ids),
            "clock_session": clock_session,
            "clock_correct": (bool(clock_session in cited)
                              if clock_session and cited else None),
            "error_class": err,
            "consumer_violation": bool(cited_date and c["question_date"]
                                       and cited_date > c["question_date"]),
            "gold_session_hit": (bool(gold & cited) if gold and cited
                                 else None),
            "stale_for_current": bool(
                c["clock_primary"] == "consumer" and cited_date and latest
                and cited_date < latest),
            "aspect_error": None,
        })
        if c["aspect_required"] and cited:
            ca = [c["session_aspects"].get(s, "unknown") for s in cited]
            rec["aspect_error"] = int(any(a == "completed" for a in ca)
                                      and c["question_aspect"] == "ongoing")
        out.append(rec)
    return out


def summarize(joined):
    groups = {}
    for key in ("clock_primary", "type", "answer_kind", "aspect_required",
                "ingest_disagrees_with_event", "error_class"):
        for j in joined:
            k = (key, str(j.get(key)))
            g = groups.setdefault(k, {"n": 0, "em": 0, "f1": 0.0,
                                      "judge_yes": 0, "judge_n": 0,
                                      "gold_hit": 0, "gold_n": 0,
                                      "stale": 0, "consumer_viol": 0,
                                      "aspect_err": 0, "aspect_n": 0,
                                      "cited": 0})
            g["n"] += 1
            g["em"] += j["em"]
            g["f1"] += j["f1"]
            if j["judge"] in (True, False):
                g["judge_n"] += 1
                g["judge_yes"] += int(bool(j["judge"]))
            if j["gold_session_hit"] is not None:
                g["gold_n"] += 1
                g["gold_hit"] += int(j["gold_session_hit"])
            g["stale"] += int(j["stale_for_current"])
            g["consumer_viol"] += int(j["consumer_violation"])
            if j["aspect_error"] is not None:
                g["aspect_n"] += 1
                g["aspect_err"] += int(j["aspect_error"])
            g["cited"] += int(j["cited_any"])
    out = {}
    for (key, val), g in groups.items():
        n = g["n"] or 1
        out.setdefault(key, {})[val] = {
            "n": g["n"], "em": round(g["em"] / n, 4),
            "f1": round(g["f1"] / n, 4),
            "judge": (round(g["judge_yes"] / g["judge_n"], 4)
                      if g["judge_n"] else None),
            "gold_session_hit": (round(g["gold_hit"] / g["gold_n"], 4)
                                 if g["gold_n"] else None),
            "stale_for_current": g["stale"],
            "consumer_violation": g["consumer_viol"],
            "aspect_error": (round(g["aspect_err"] / g["aspect_n"], 4)
                             if g["aspect_n"] else None),
            "cited_any": round(g["cited"] / n, 4),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="saved qa_bench JSON")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md")
    args = ap.parse_args()

    cases = [annotate_case(q) for q in json.load(open(args.data))]
    rows = json.load(open(args.rows)).get("rows") or []
    joined = join_rows(cases, rows)
    keep_case = ("qid", "type", "clock_primary", "clock_tags",
                 "question_aspect", "aspect_required", "answer_kind",
                 "n_sessions", "session_dates", "ingest_order_inversions",
                 "ingest_disagrees_with_event", "answer_session_ids",
                 "gold_bearing_sessions", "gold_bearing_known",
                 "session_aspects", "question_date")
    keep_row = ("qid", "type", "clock_primary", "clock_tags", "em", "f1",
                "judge", "status", "cited_sessions", "cited_date",
                "clock_session", "clock_correct", "error_class",
                "gold_session_hit", "stale_for_current", "consumer_violation",
                "aspect_error", "aspect_required", "question_aspect",
                "answer_kind", "n_sessions")
    report = {
        "rows_file": os.path.basename(args.rows),
        "n_cases": len(cases),
        "n_joined_rows": len(joined),
        "cases": [{k: c.get(k) for k in keep_case} for c in cases],
        "rows": [{k: j.get(k) for k in keep_row} for j in joined],
        "summary": summarize(joined),
        "dataset_stats": {
            "n": len(cases),
            "clock_primary": {k: sum(1 for c in cases
                                     if c["clock_primary"] == k)
                              for k in ("event", "consumer", "ingest",
                                        "single")},
            "aspect_required": sum(1 for c in cases if c["aspect_required"]),
            "gold_bearing_known": sum(1 for c in cases
                                      if c["gold_bearing_known"]),
            "ingest_disagrees_with_event": sum(
                1 for c in cases if c["ingest_disagrees_with_event"]),
            "session_date_after_question": sum(
                1 for c in cases
                if any(d and c["question_date"] and d > c["question_date"]
                       for d in c["session_dates"])),
        },
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    print(json.dumps(report["dataset_stats"], indent=1))
    if args.md:
        lines = ["# Clock/aspect annotation - %s" % args.rows, "",
                 "| clock | n | EM | F1 | judge | gold-session hit | stale-for-current | consumer violation | aspect error |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for val, g in sorted(report["summary"]["clock_primary"].items()):
            lines.append("| %s | %d | %.4f | %.4f | %s | %s | %d | %d | %s |" % (
                val, g["n"], g["em"], g["f1"], g["judge"],
                g["gold_session_hit"], g["stale_for_current"],
                g["consumer_violation"], g["aspect_error"]))
        lines += ["", "| type | n | EM | F1 | judge | gold-session hit | stale-for-current |",
                  "|---|---|---|---|---|---|---|"]
        for val, g in sorted(report["summary"]["type"].items()):
            lines.append("| %s | %d | %.4f | %.4f | %s | %s | %d |" % (
                val, g["n"], g["em"], g["f1"], g["judge"],
                g["gold_session_hit"], g["stale_for_current"]))
        lines += ["", "| error class | n | EM | F1 |",
                  "|---|---|---|---|"]
        for val, g in sorted(report["summary"]["error_class"].items()):
            lines.append("| %s | %d | %.4f | %.4f |" % (
                val, g["n"], g["em"], g["f1"]))
        open(args.md, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
