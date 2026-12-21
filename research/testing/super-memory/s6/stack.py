#!/usr/bin/env python3
"""S6: proof-carrying memory stack over saved LongMemEval rows.

ASC -> IIMT -> CEA -> OCMC -> JAME, with BAES optional for serving cost.

The candidate answer is the saved Rebar engine prediction for the row.  Each
stage emits a certificate over that candidate using only the question, the
session documents, their dates and the candidate text (never the gold answer,
the judge label, the answer session ids or the has_answer turn flags).  An arm
accepts a row only when its certificates close; a rejected row abstains.

Everything is deterministic, stdlib-only and CPU-only.  The component modules
are imported from their own test directories unchanged; this file is glue.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SM = ROOT / "research" / "testing" / "super-memory"
for _p in (SM / "asc", SM / "iimt", SM / "cea", SM / "ocmc", SM / "jame",
           SM / "baes", ROOT / "tool_system", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import asc  # noqa: E402
import cea_test  # noqa: E402
import iimt  # noqa: E402
import jame  # noqa: E402
import ocmc  # noqa: E402
import longmemeval_run as lme  # noqa: E402
from core_py import memory_imprint as mi  # noqa: E402

ORACLE = "/data/longmemeval/data/longmemeval_oracle.json"
JUDGE_DIR = ROOT / "research" / "lme_llm_judge"
SAVED = JUDGE_DIR / "qa_bench_main_full_local.json"
INDEP = JUDGE_DIR / "results_pass1.json"

TOPK = 3
ASC_BUDGET = 256
OCMC_BUDGET = 8
CONTAMINATION = 0.15
SEED = 20261220
BOOTSTRAP = 5000


# ---------------------------------------------------------------------------
# small numeric helpers
# ---------------------------------------------------------------------------

def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_ci(values, reps=BOOTSTRAP, alpha=0.05, seed=SEED):
    values = list(values)
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(reps):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (means[int((alpha / 2) * reps)],
            means[min(reps - 1, int((1 - alpha / 2) * reps))])


def auroc(scores, labels):
    """Rank AUROC with ties counted half; labels are 0/1."""
    pairs = sorted(zip(scores, labels), key=lambda z: z[0])
    n_pos = sum(1 for _, y in pairs if y)
    n_neg = len(pairs) - n_pos
    if not n_pos or not n_neg:
        return None
    rank = 0.0
    i = 0
    pos_rank = 0.0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if pairs[k][1]:
                pos_rank += avg_rank
        i = j
    return (pos_rank - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def daynum(value):
    """ISO date -> integer day number (None when unparseable)."""
    if not value:
        return None
    try:
        return dt.date.fromisoformat(str(value)[:10]).toordinal()
    except ValueError:
        return None


def content_tokens(text):
    return cea_test.norm_tokens(str(text or ""))


def coverage_of(needle, hay):
    toks = content_tokens(needle)
    if not toks:
        return 0.0
    have = set(content_tokens(hay))
    return sum(1 for t in toks if t in have) / len(toks)


# ---------------------------------------------------------------------------
# rows and conditions
# ---------------------------------------------------------------------------

@dataclass
class Ctx:
    qid: str
    base_qid: str
    condition: str
    type: str
    abst: bool
    question: str
    gold: str
    pred: str
    question_date: str | None
    sessions: list = field(default_factory=list)  # (sid, date, text), date-sorted
    answer_session_ids: list = field(default_factory=list)
    gold_sids: set = field(default_factory=set)   # has_answer sessions, diagnostic
    saved: dict = field(default_factory=dict)
    indep: dict | None = None

    def text_of(self, idx):
        return self.sessions[idx][2]

    def date_of(self, idx):
        return self.sessions[idx][1]


def load_inputs():
    cases = lme.load_cases(ORACLE)
    saved = {r["qid"]: r for r in json.loads(SAVED.read_text())["rows"]}
    indep = {r["qid"]: r for r in json.loads(INDEP.read_text())["rows"]}
    return cases, saved, indep


def sessions_of(case):
    docs = lme.session_docs(case)
    dates = [lme.parse_date(d) for d in case.get("haystack_dates") or []]
    ids = case.get("haystack_session_ids") or []
    out = []
    for i, text in enumerate(docs):
        out.append((ids[i] if i < len(ids) else "s%03d" % i,
                    dates[i] if i < len(dates) else None, text))
    out.sort(key=lambda z: (z[1] or "", z[0]))
    return out


def build_ctx(case, saved, indep):
    qid = case["question_id"]
    base = case.get("_base_qid") or qid
    row = saved.get(base) or saved.get(qid) or {}
    ids = case.get("haystack_session_ids") or []
    gold_sids = {ids[i] for i, sess in enumerate(case.get("haystack_sessions") or [])
                 if i < len(ids) and any(t.get("has_answer") for t in sess)}
    if not gold_sids:
        gold_sids = set(case.get("answer_session_ids") or [])
    return Ctx(qid=qid, base_qid=base,
               condition=case.get("_variant", "baseline"),
               type=case.get("question_type") or row.get("type") or "",
               abst=bool(case.get("abst", row.get("abst", False))),
               question=case.get("question") or row.get("question") or "",
               gold=case.get("answer") or row.get("gold") or "",
               pred=str(row.get("pred") or ""),
               question_date=lme.question_date(case),
               sessions=sessions_of(case),
               answer_session_ids=list(case.get("answer_session_ids") or []),
               gold_sids=gold_sids,
               saved=row, indep=indep.get(qid))


def condition_rows(cases, saved, indep, condition):
    if condition == "baseline":
        picked = cases
    elif condition == "heldout":
        picked = [c for c in cases if lme.heldout(c["question_id"])]
    elif condition in ("masked", "masked_turns", "shuffled", "noise"):
        picked = [lme.make_variant(c, condition, seed=i)
                  for i, c in enumerate(cases)]
    else:
        raise ValueError(condition)
    return [build_ctx(c, saved, indep) for c in picked]


# ---------------------------------------------------------------------------
# retrieval (shared BM25 scorer, one per row)
# ---------------------------------------------------------------------------

def bm25_rank(texts, question, allowed, dates, budget=TOPK):
    bm = iimt.BM25([iimt.tokenize(t) for t in texts] + [iimt.tokenize(question)])
    qi = bm.n - 1
    scored = [(bm.score(qi, di), dates[di] or 0, di) for di in allowed]
    scored.sort(key=lambda z: (z[0], z[1]), reverse=True)
    return [di for _, _, di in scored[:budget]]


def question_time(ctx):
    t = daynum(ctx.question_date)
    if t is not None:
        return t
    dates = [daynum(d) for _, d, _ in ctx.sessions if d]
    return (max(dates) + 1) if dates else 0


def flat_retrieval(ctx, budget=TOPK):
    texts = [s[2] for s in ctx.sessions]
    dates = [daynum(s[1]) for s in ctx.sessions]
    return bm25_rank(texts, ctx.question, list(range(len(texts))), dates, budget)


def iimt_retrieval(ctx, budget=TOPK):
    """Three-clock index over the sessions; returns the alive top-k.

    Knowledge-update rows are the dataset's one lineage: every session is a
    version and the latest session is current (the 'latest' reconstruction of
    the IIMT test, which reads no gold).  All other rows are single-version
    lineages keyed by session id.
    """
    n = len(ctx.sessions)
    texts = [s[2] for s in ctx.sessions]
    dates = [daynum(s[1]) or 0 for s in ctx.sessions]
    T = question_time(ctx)
    ku = ctx.type == "knowledge-update"
    versions = list(range(n)) if ku else []
    current = max(versions, key=lambda i: dates[i]) if versions else None
    m = iimt.MemoryIndex()
    for i, (sid, date, text) in enumerate(ctx.sessions):
        d = daynum(date) or 0
        attr = "fact" if ku else sid
        m.add(iimt.MemoryRecord(rid=sid, entity=ctx.qid, attribute=attr,
                                value=sid, payload=text,
                                event_iv=iimt.Interval(d, iimt.INF),
                                ingest_iv=iimt.Interval(d, iimt.INF)))
    m.close_superseded()
    if current is not None:
        for i in versions:
            if i != current:
                m.revoke(i, T - 1)
    alive = sorted({r.winner for r in m.current(T, adjudicate=False)})
    tainted = set(m.tainted_at(T))
    got = bm25_rank(texts, ctx.question, alive, dates, budget)
    gold_idx = {i for i, (sid, _, _) in enumerate(ctx.sessions)
                if sid in ctx.gold_sids}
    return {
        "got": got, "alive": alive, "tainted": sorted(tainted),
        "n_versions": len(versions), "current": current,
        "gold_recall": (len(gold_idx & set(got)) / min(budget, len(gold_idx))
                        if gold_idx else 0.0),
        "outdated_frac": (sum(1 for i in got if ku and i != current) / len(got)
                          if got else 0.0),
        "tainted_frac": (sum(1 for i in got if i in tainted) / len(got)
                         if got else 0.0),
        "future_frac": (sum(1 for i in got if dates[i] > T) / len(got)
                        if got else 0.0),
        "T": T,
    }


# ---------------------------------------------------------------------------
# ASC: event log from the session documents, flat vs shape-preserving memory
# (helpers copied from research/testing/super-memory/asc/run_asc_test.py)
# ---------------------------------------------------------------------------

def events_for_ctx(ctx):
    events = []
    for si, (sid, date, text) in enumerate(ctx.sessions):
        d = date or ctx.question_date
        if not d:
            continue
        candidates, _stats = mi.extract(text, documentary=True)
        for cand in candidates:
            events.append(asc.Event(
                seq=len(events), entity=cand.key, value=cand.value,
                aspect=asc.infer_aspect(cand.text), start=asc.day(d),
                source="s%03d" % si))
    return events


def horizon_of(ctx, events):
    qd = ctx.question_date
    if qd:
        return asc.day(qd)
    return max((e.start for e in events), default=0.0)


_OP_RULES = (
    ("duration", re.compile(
        r"how (?:long|much time)|duration|time between|"
        r"how many (?:days|weeks|months|years|hours|minutes)|days between|"
        r"days after|weeks after", re.I)),
    ("count", re.compile(r"how many|number of|count of|how often", re.I)),
    ("total", re.compile(r"in total|total (?:amount|cost|spent|distance)|"
                         r"altogether|combined", re.I)),
    ("first", re.compile(r"\bfirst\b|\bearliest\b|\bbefore\b|\bprior to\b|"
                         r"which .* (?:first|earlier)", re.I)),
    ("current", re.compile(r"\bcurrently\b|\bcurrent\b|\blatest\b|"
                           r"\bmost recent\b|\bthese days\b|\bnow\b", re.I)),
)
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


def question_op(question):
    text = str(question or "")
    for op, rule in _OP_RULES:
        if rule.search(text):
            return op
    return "single"


def _stem_set(text):
    return {mi._stem(w) for w in mi._TOKEN_RE.findall(str(text).lower())
            if w not in mi._STOP and len(w) > 1}


def link_entities(question, events):
    wanted = _stem_set(question)
    scored = []
    for entity in {e.entity for e in events}:
        overlap = len(wanted & _stem_set(entity))
        if overlap:
            scored.append((overlap, entity))
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [entity for _score, entity in scored]


def _numbers(text):
    out = []
    for raw in _NUMBER.findall(str(text or "")):
        try:
            out.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return out


def real_answer_flat(memory, op, entities, horizon):
    if not entities:
        return ""
    entry = max((e for e in memory.entries
                 if e.entity == entities[0] and e.seq in memory.kept),
                key=lambda e: (e.start, e.seq), default=None)
    if entry is None:
        return ""
    if op == "count":
        return "1"
    if op == "duration":
        return "0"
    if op == "total":
        nums = _numbers(entry.value)
        return str(int(sum(nums))) if nums else ""
    return entry.value


def real_answer_asc(memory, op, entities, horizon):
    if not entities:
        return ""
    entity = entities[0]
    node = memory.summary(entity)
    if op == "count":
        return str(len(node.counts_by_value)) if node is not None else ""
    if op == "duration":
        if node is None:
            return ""
        return str(int(asc.fold_interval(node.children, horizon)["duration"]))
    rows = [e for e in memory.leaves
            if e.seq in memory.kept and e.entity == entity
            and e.start <= horizon]
    if not rows:
        return ""
    if op == "first":
        return min(rows, key=lambda e: (e.start, e.seq)).value
    if op == "total":
        nums = [n for e in rows for n in _numbers(e.value)]
        return str(int(sum(nums))) if nums else ""
    if op == "current":
        return asc.structured_answer(rows, "current", horizon) or ""
    return max(rows, key=lambda e: (e.start, e.seq)).value


def flat_violations(memory, full_events):
    per = defaultdict(list)
    for e in full_events:
        per[e.entity].append(e)
    out = {}
    for entry in memory.entries:
        rows = per.get(entry.entity) or []
        changes = sum(1 for a, b in zip(asc.fold_order(rows),
                                       asc.fold_order(rows)[1:])
                      if asc._norm(a.value) != asc._norm(b.value))
        out[entry.entity] = {
            "aspect_promoted": entry.aspect == "completed",
            "changes_dropped": max(0, changes),
            "no_interval": any(e.aspect in asc.TEMPORARY for e in rows),
        }
    return out


# ---------------------------------------------------------------------------
# certificates
# ---------------------------------------------------------------------------

@dataclass
class Gate:
    name: str
    passed: bool
    reason: str
    detail: dict = field(default_factory=dict)

    def as_dict(self):
        return {"passed": self.passed, "reason": self.reason,
                "detail": self.detail}


def gate_asc(ctx):
    t0 = time.perf_counter()
    events = events_for_ctx(ctx)
    if not events:
        return Gate("asc", False, "no_events", {"ms": (time.perf_counter() - t0) * 1e3})
    tree = asc.asc_consolidate(events)
    if tree is None:
        return Gate("asc", False, "shape_audit",
                    {"n_events": len(events),
                     "ms": (time.perf_counter() - t0) * 1e3})
    horizon = horizon_of(ctx, events)
    flat = asc.flat_consolidate(events)
    flat_lim, flat_lines = asc.with_budget(flat, horizon, ASC_BUDGET)
    asc_lim, asc_lines = asc.with_budget(tree, horizon, ASC_BUDGET)
    entities = link_entities(ctx.question, events)
    op = question_op(ctx.question)
    a_ans = real_answer_asc(asc_lim, op, entities, horizon)
    f_ans = real_answer_flat(flat_lim, op, entities, horizon)
    match = coverage_of(ctx.pred, a_ans) if a_ans else 0.0
    retention_asc = coverage_of(ctx.pred, " ".join(asc_lines))
    retention_flat = coverage_of(ctx.pred, " ".join(flat_lines))
    # ASC's claim is shape-preserving consolidation, not answer generation:
    # the candidate is consolidated when at least half of its content survives
    # the matched budget and ASC keeps at least as much as flat.
    passed = bool(entities and retention_asc >= 0.5
                  and retention_asc >= retention_flat)
    viol = flat_violations(flat, events)
    linked_viol = {e: viol[e] for e in entities if e in viol}
    detail = {
        "n_events": len(events), "n_entities": len(entities),
        "op": op, "asc_answer": a_ans, "flat_answer": f_ans,
        "pred_match": round(match, 4),
        "retention_asc": round(retention_asc, 4),
        "retention_flat": round(retention_flat, 4),
        "asc_lines": len(asc_lines), "flat_lines": len(flat_lines),
        "asc_tokens": sum(asc.n_tokens(x) for x in asc_lines),
        "flat_tokens": sum(asc.n_tokens(x) for x in flat_lines),
        "shape_violations": sum(1 for v in linked_viol.values()
                                if v["aspect_promoted"] or v["changes_dropped"]
                                or v["no_interval"]),
        "ms": (time.perf_counter() - t0) * 1e3,
    }
    return Gate("asc", passed,
                "consolidated" if passed else
                ("unlinked" if not entities else "not_retained"), detail)


def gate_iimt(ctx, ret):
    t0 = time.perf_counter()
    got = ret["got"]
    T = ret["T"]
    tainted = set(ret["tainted"])
    support = [i for i in got
               if coverage_of(ctx.pred, ctx.sessions[i][2]) >= 0.5]
    tainted_in = [i for i in got if i in tainted]
    future = [i for i in got
              if (daynum(ctx.sessions[i][1]) or 0) > T]
    passed = bool(got) and bool(support) and not tainted_in and not future
    reason = ("supported_alive" if passed else
              "no_retrieval" if not got else
              "unsupported" if not support else
              "tainted" if tainted_in else "future")
    return Gate("iimt", passed, reason, {
        "n_alive": len(ret["alive"]), "n_returned": len(got),
        "support": support, "tainted_in": tainted_in, "future_in": future,
        "gold_recall": round(ret["gold_recall"], 4),
        "outdated_frac": round(ret["outdated_frac"], 4),
        "tainted_frac": round(ret["tainted_frac"], 4),
        "future_frac": round(ret["future_frac"], 4),
        "ms": (time.perf_counter() - t0) * 1e3})


def cea_row(ctx, retrieved):
    """A CEA Row whose pool and evidence are the retrieved sessions."""
    chunks = []
    for i in retrieved:
        sid, date, text = ctx.sessions[i]
        role = "user" if re.search(r"^##\s+\d+\s+User\b", text, re.M | re.I) \
            else "assistant"
        chunks.append({"section": "Session %s - %s %s" % (
            sid, date or "unknown date", role.capitalize()),
            "text": text})
    raw = {
        "qid": ctx.qid, "type": ctx.type, "abst": ctx.abst,
        "question": ctx.question, "gold": ctx.gold, "pred": ctx.pred,
        "status": ctx.saved.get("status") or "",
        "em": ctx.saved.get("em") or 0, "f1": ctx.saved.get("f1") or 0.0,
        "contains_gold": ctx.saved.get("contains_gold") or 0,
        "judge_label": bool(ctx.saved.get("judge_label")),
        "correct": ctx.saved.get("correct") or 0,
        "n_sessions": len(ctx.sessions),
        "answer_session_ids": ctx.answer_session_ids,
        "session_dates": [d for _, d, _ in ctx.sessions],
        "question_date": ctx.question_date,
        "result": {
            "evidence": [{"section": c["section"], "text": c["text"]}
                         for c in chunks],
            "source": chunks[0]["section"] if chunks else "",
            "fused_answer": {"candidates": []},
        },
    }
    return cea_test.Row(raw)


def gate_cea(ctx, retrieved, name="cea", reps=100):
    t0 = time.perf_counter()
    row = cea_row(ctx, retrieved)
    a = cea_test.a_level(row)
    s = cea_test.s_level(row)
    j = cea_test.j_level(row, ctx.indep)
    p = cea_test.p_level(row, random.Random(SEED), reps=reps)
    passed = bool(a["certified"] and s["certified"])
    reason = "admitted" if passed else (
        "A" if not a["certified"] else "S" if not s["certified"] else "?")
    return Gate(name, passed, reason, {
        "P": bool(p["certified"]), "A": bool(a["certified"]),
        "S": bool(s["certified"]), "J_tier": j["tier"],
        "axes": a.get("axes"), "demands": s.get("demands"),
        "missing": s.get("missing"), "closure": s.get("closure"),
        "pool_size": len(row.pool),
        "gold_in_pool": len(row.pool & row.gold_set),
        "evidence_tokens": len(ctx.text_of(0).split()) if retrieved else 0,
        "ms": (time.perf_counter() - t0) * 1e3})


def gate_cea_full(ctx, retrieved, name="cea_full", reps=100):
    """The CEA certificate as its own test composed it (P and J included).

    This is the leaky upper bound, not a deployable gate: P reads the gold
    session ids and J reads the saved judge/EM labels.
    """
    t0 = time.perf_counter()
    row = cea_row(ctx, retrieved)
    a = cea_test.a_level(row)
    s = cea_test.s_level(row)
    j = cea_test.j_level(row, ctx.indep)
    p = cea_test.p_level(row, random.Random(SEED), reps=reps)
    passed = bool(p["certified"] and a["certified"] and s["certified"]
                  and j["certified"])
    return Gate(name, passed, "accepted" if passed else "pending", {
        "P": bool(p["certified"]), "A": bool(a["certified"]),
        "S": bool(s["certified"]), "J_tier": j["tier"],
        "ms": (time.perf_counter() - t0) * 1e3})


def obligation_tree(ctx, corpus):
    """AND/OR tree of lookup obligations, one leaf per question demand.

    A demand is discharged when one line carries the rarest half of its
    content tokens (at most four): the tokens that distinguish it from the
    rest of the corpus, co-occurring, which is the same majority idea CEA's
    S level uses.
    """
    demands, structure = cea_test.split_demands(ctx.question)
    leaves = {}
    children = []
    for k, demand in enumerate(demands):
        toks = cea_test.norm_tokens(demand)
        if toks:
            uniq = sorted(set(toks))
            df = {t: len(corpus.find(re.escape(t))) for t in uniq}
            need = min(4, max(1, math.ceil(len(toks) / 2)))
            chosen = sorted(uniq, key=lambda t: (df[t], t))[:need]
            pattern = "".join("(?=.*%s)" % re.escape(t) for t in chosen)
        else:
            pattern = re.escape(demand[:40]) or ".*"
        lid = "L%d" % k
        leaves[lid] = ocmc.Leaf(lid, "entity", demand, 1,
                               {"op": "lookup", "pattern": pattern})
        children.append({"leaf": lid})
    tree = {"op": "AND" if structure == "AND" else "OR", "children": children}
    return tree, leaves, demands, structure


def gate_ocmc(ctx, retrieved, name="ocmc", budget=OCMC_BUDGET):
    t0 = time.perf_counter()
    corpus = ocmc.Corpus([(ctx.sessions[i][0], ctx.sessions[i][2])
                          for i in retrieved])
    tree, leaves, demands, structure = obligation_tree(ctx, corpus)
    if not demands:
        return Gate(name, False, "no_obligations",
                    {"ms": (time.perf_counter() - t0) * 1e3})
    picks = ocmc.allocate(tree, leaves, budget, {"entity": 0.5})
    for lid in picks:
        leaves[lid].resolve(corpus, ctx.question)
    closure = ocmc.close(tree, leaves)
    cert_pass = all(leaves[lid].status == "pass"
                    for lid in closure.cert_leaves)
    sound = ocmc.sound(tree, leaves, corpus, ctx.question)
    passed = bool(closure.closed and closure.value is True)
    return Gate(name, passed, closure.act, {
        "n_demands": len(demands), "structure": structure,
        "checked": picks, "value": closure.value,
        "cert_pass": cert_pass, "sound": sound,
        "closed_unsound": bool(closure.closed and closure.value is True
                               and not sound),
        "frontier": [f["id"] for f in closure.frontier],
        "corpus_lines": len(corpus.lines),
        "ms": (time.perf_counter() - t0) * 1e3})


# ---------------------------------------------------------------------------
# JAME: certified triple (intrinsic state, answer tier, contamination bound)
# ---------------------------------------------------------------------------

def jame_triple(ctx, retrieved):
    evidence = "\n".join(ctx.sessions[i][2] for i in retrieved)
    provenance = " ".join(ctx.sessions[i][0] for i in retrieved)
    row = dict(ctx.saved)
    row.update({
        "pred": ctx.pred, "gold": ctx.gold, "question": ctx.question,
        "type": ctx.type, "abst": ctx.abst,
        "answer_session_ids": ctx.answer_session_ids,
        "question_date": ctx.question_date,
        "indep_label": (ctx.indep or {}).get("indep_label"),
        "result": {
            "source_text": evidence, "source": provenance,
            "fused_answer": {"candidates": []},
        },
    })
    I, aspects = jame.row_triple(row)
    tier, rules = jame.answer_tier(row)
    return {"I": I, "aspects": aspects, "E_tier": tier, "rules": rules}


_BAES = None


def baes_module():
    global _BAES
    if _BAES is None:
        cwd = os.getcwd()
        os.chdir(SM / "baes")
        try:
            import baes_model
        finally:
            os.chdir(cwd)
        _BAES = baes_model
    return _BAES


def baes_costs(ctx, retrieved):
    """Modeled serving ms for this row's evidence under static vs BAES."""
    bm = baes_module()
    case = {"sessions": [1] * len(retrieved),
            "total_bytes": sum(len(ctx.sessions[i][2].encode("utf-8"))
                               for i in retrieved)}
    static = bm.window_cost([case], bm.STATIC)[0]
    baes = bm.window_cost([case], bm.BAES)[0]
    return static * 1e3, baes * 1e3


# ---------------------------------------------------------------------------
# one row through every stage
# ---------------------------------------------------------------------------

STAGES = ("asc", "iimt", "cea", "ocmc")


def run_row(ctx, with_baes=True):
    t0 = time.perf_counter()
    flat = flat_retrieval(ctx)
    ii = iimt_retrieval(ctx)
    gates = {
        "asc": gate_asc(ctx),
        "iimt": gate_iimt(ctx, ii),
        "cea": gate_cea(ctx, flat, "cea"),
        "cea_full": gate_cea_full(ctx, flat, "cea_full"),
        "cea_iimt": gate_cea(ctx, ii["got"], "cea_iimt"),
        "ocmc": gate_ocmc(ctx, flat, "ocmc"),
        "ocmc_iimt": gate_ocmc(ctx, ii["got"], "ocmc_iimt"),
    }
    triple = jame_triple(ctx, ii["got"])
    static_ms, baes_ms = baes_costs(ctx, ii["got"]) if with_baes else (None, None)
    g = {k: v.passed for k, v in gates.items()}
    ocmc_proof = bool(g["ocmc_iimt"]
                      and gates["ocmc_iimt"].detail.get("cert_pass"))
    core = (g["asc"], g["iimt"], g["cea_iimt"], ocmc_proof)
    judge = bool(ctx.saved.get("judge_label"))
    indep = (ctx.indep or {}).get("indep_label")
    em = int(ctx.saved.get("em") or 0)
    f1 = float(ctx.saved.get("f1") or 0.0)
    arms = {
        "baseline": True,
        "oracle_ceiling": bool(judge),
        "asc": g["asc"],
        "iimt": g["iimt"],
        "cea": g["cea"],
        "cea_full": g["cea_full"],
        "ocmc": g["ocmc"],
        "ocmc_proof": bool(g["ocmc"] and gates["ocmc"].detail.get("cert_pass")),
        "cea_iimt": g["cea_iimt"],
        "ocmc_iimt": g["ocmc_iimt"],
        "stack_any": any(core),
        "stack_2": sum(core) >= 2,
        "stack_3": sum(core) >= 3,
        "stack_4": all(core),
        "no_asc": all((g["iimt"], g["cea_iimt"], g["ocmc_iimt"])),
        "no_iimt": all((g["asc"], g["cea"], g["ocmc"])),
        "no_cea": all((g["asc"], g["iimt"], ocmc_proof)),
        "no_ocmc": all((g["asc"], g["iimt"], g["cea_iimt"])),
    }
    out = {
        "qid": ctx.qid, "base_qid": ctx.base_qid, "condition": ctx.condition,
        "type": ctx.type, "abst": ctx.abst, "pred": ctx.pred,
        "gold": ctx.gold, "em": em, "f1": f1,
        "judge": judge, "indep": (None if indep is None else indep == "yes"),
        "n_sessions": len(ctx.sessions),
        "retrieval": {"flat": flat, "iimt": ii["got"],
                      "alive": len(ii["alive"]),
                      "gold_recall": round(ii["gold_recall"], 4),
                      "outdated_frac": round(ii["outdated_frac"], 4),
                      "tainted_frac": round(ii["tainted_frac"], 4),
                      "future_frac": round(ii["future_frac"], 4)},
        "gates": {k: v.as_dict() for k, v in gates.items()},
        "arms": arms,
        "n_pass": sum(core),
        "jame": triple,
        "baes_ms": {"static": static_ms, "baes": baes_ms},
        "ms": (time.perf_counter() - t0) * 1e3,
    }
    return out


# ---------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------

ARM_NAMES = ("baseline", "oracle_ceiling", "asc", "iimt", "cea", "cea_full",
             "ocmc", "ocmc_proof",
             "cea_iimt", "ocmc_iimt",
             "stack_any", "stack_2", "stack_3", "stack_4",
             "no_asc", "no_iimt", "no_cea", "no_ocmc")


def arm_summary(rows, arm):
    n = len(rows)
    acc = [r for r in rows if r["arms"][arm]]
    judged = [r for r in acc if r["indep"] is not None]
    em_sum = sum(r["em"] for r in acc)
    f1_sum = sum(r["f1"] for r in acc)
    judge_sum = sum(int(bool(r["judge"])) for r in acc)
    return {
        "n": n, "accepted": len(acc),
        "coverage": round(len(acc) / n, 4) if n else None,
        "em_all": round(em_sum / n, 4) if n else None,
        "f1_all": round(f1_sum / n, 4) if n else None,
        "em_accepted": round(mean(r["em"] for r in acc), 4) if acc else None,
        "judge_all": round(judge_sum / n, 4) if n else None,
        "judge_accepted": round(mean(r["judge"] for r in acc), 4) if acc else None,
        "indep_n": len(judged),
        "indep_accepted": (round(mean(r["indep"] for r in judged), 4)
                           if judged else None),
        "abstained_rows": sum(1 for r in rows if not r["arms"][arm] and r["abst"]),
        "correct_retained": round(
            em_sum / max(1, sum(r["em"] for r in rows)), 4),
    }


def paired_delta(rows, arm, base="baseline", key="em"):
    diffs = [(r[key] if r["arms"][arm] else 0.0)
             - (r[key] if r["arms"][base] else 0.0) for r in rows]
    return {"mean": round(mean(diffs), 4),
            "ci95": [round(x, 4) for x in bootstrap_ci(diffs)],
            "wins": sum(1 for d in diffs if d > 0),
            "losses": sum(1 for d in diffs if d < 0),
            "ties": sum(1 for d in diffs if d == 0)}


def gate_auroc(rows, key="judge"):
    """AUROC of each gate and of the stack count for the row's correctness."""
    labels = [int(bool(r[key])) for r in rows]
    out = {}
    for arm in ARM_NAMES:
        if arm == "baseline":
            continue
        out[arm] = auroc([1 if r["arms"][arm] else 0 for r in rows], labels)
    out["n_pass"] = auroc([r["n_pass"] for r in rows], labels)
    out["jame_I"] = auroc([r["jame"]["I"] or 0.0 for r in rows], labels)
    return {k: (round(v, 4) if v is not None else None) for k, v in out.items()}


def risk_coverage(rows, score_fn, key="judge"):
    order = sorted(rows, key=score_fn, reverse=True)
    out = []
    hit = 0
    for k, r in enumerate(order, 1):
        hit += int(bool(r[key]))
        if k in (10, 25, 50, 100, 200, 300, 400, 500) or k == len(order):
            out.append({"k": k, "coverage": round(k / len(order), 4),
                        "precision": round(hit / k, 4)})
    return out


def gate_overlap(rows, a, b):
    both = sum(1 for r in rows if r["arms"][a] and r["arms"][b])
    only_a = sum(1 for r in rows if r["arms"][a] and not r["arms"][b])
    only_b = sum(1 for r in rows if r["arms"][b] and not r["arms"][a])
    neither = len(rows) - both - only_a - only_b
    # of rows one gate accepts and the other rejects, which gate is right?
    a_right = sum(1 for r in rows if r["arms"][a] and not r["arms"][b] and r["judge"])
    b_right = sum(1 for r in rows if r["arms"][b] and not r["arms"][a] and r["judge"])
    return {"both": both, "only_" + a: only_a, "only_" + b: only_b,
            "neither": neither, a + "_right_when_disagree": a_right,
            b + "_right_when_disagree": b_right}


def jame_certificate(rows, arm, key="judge", contamination=CONTAMINATION):
    acc = [r for r in rows if r["arms"][arm]]
    n = len(acc)
    passes = sum(1 for r in acc if r[key])
    lo, hi = jame.rspi_interval(n, passes, contamination)
    base_n = len(rows)
    base_passes = sum(1 for r in rows if r[key])
    impro, lo_c, hi_b = jame.certified_improvement(n, passes, base_n,
                                                  base_passes, contamination)
    return {"n": n, "passes": passes,
            "point": round(passes / n, 4) if n else None,
            "rspi_15": [round(lo, 4), round(hi, 4)],
            "baseline_rspi_15": [round(x, 4) for x in
                                 jame.rspi_interval(base_n, base_passes,
                                                    contamination)],
            "certified_improvement": bool(impro),
            "min_certifiable_delta": round(jame.min_certifiable_delta(
                base_n, base_passes, n, contamination), 4) if n else None}


def condition_summary(rows):
    cea_binding = Counter()
    for r in rows:
        d = r["gates"]["cea_full"]["detail"]
        for level in ("P", "A", "S", "J"):
            if not d.get(level):
                cea_binding[level] += 1
                break
        else:
            cea_binding["accept"] += 1
    return {
        "n": len(rows),
        "types": dict(sorted((t, sum(1 for r in rows if r["type"] == t))
                             for t in {r["type"] for r in rows})),
        "arms": {a: arm_summary(rows, a) for a in ARM_NAMES},
        "delta_vs_baseline": {a: {"em": paired_delta(rows, a, key="em"),
                                  "judge": paired_delta(rows, a, key="judge")}
                              for a in ARM_NAMES if a != "baseline"},
        "auroc": gate_auroc(rows),
        "cea_full_binding": dict(sorted(cea_binding.items())),
        "diagnostics": {
            "asc_retention": round(mean(
                r["gates"]["asc"]["detail"].get("retention_asc", 0) for r in rows), 4),
            "flat_retention": round(mean(
                r["gates"]["asc"]["detail"].get("retention_flat", 0) for r in rows), 4),
            "asc_at_least_flat": round(mean(
                1 if r["gates"]["asc"]["detail"].get("retention_asc", 0)
                >= r["gates"]["asc"]["detail"].get("retention_flat", 0) else 0
                for r in rows), 4),
            "asc_shape_violations": round(mean(
                r["gates"]["asc"]["detail"].get("shape_violations", 0) for r in rows), 3),
            "ocmc_closed": sum(1 for r in rows if r["gates"]["ocmc"]["detail"].get("value")),
            "ocmc_closed_unsound": sum(1 for r in rows
                                       if r["gates"]["ocmc"]["detail"].get("closed_unsound")),
            "ocmc_proof": sum(1 for r in rows
                              if r["gates"]["ocmc"]["detail"].get("cert_pass")),
            "em_by_shape": {
                "violated": {
                    "n": sum(1 for r in rows if r["gates"]["asc"]["detail"].get("shape_violations", 0) > 0),
                    "em": round(mean(r["em"] for r in rows
                                     if r["gates"]["asc"]["detail"].get("shape_violations", 0) > 0), 4),
                },
                "clean": {
                    "n": sum(1 for r in rows if r["gates"]["asc"]["detail"].get("shape_violations", 0) == 0),
                    "em": round(mean(r["em"] for r in rows
                                     if r["gates"]["asc"]["detail"].get("shape_violations", 0) == 0), 4),
                },
            },
        },
        "jame_certificates": {a: jame_certificate(rows, a)
                              for a in ARM_NAMES},
        "risk_coverage": {
            "n_pass": risk_coverage(rows, lambda r: r["n_pass"]),
            "jame_I": risk_coverage(rows, lambda r: r["jame"]["I"] or 0.0),
            "cea": risk_coverage(rows, lambda r: 1 if r["arms"]["cea"] else 0),
        },
        "overlap": {
            "asc_vs_iimt": gate_overlap(rows, "asc", "iimt"),
            "cea_vs_ocmc": gate_overlap(rows, "cea", "ocmc"),
            "cea_flat_vs_iimt": gate_overlap(rows, "cea", "cea_iimt"),
            "ocmc_flat_vs_iimt": gate_overlap(rows, "ocmc", "ocmc_iimt"),
            "stack4_vs_oracle_gate": gate_overlap(rows, "stack_4", "oracle_ceiling"),
        },
        "leakage": {
            "mean_future_frac": round(mean(r["retrieval"]["future_frac"] for r in rows), 4),
            "mean_tainted_frac": round(mean(r["retrieval"]["tainted_frac"] for r in rows), 4),
            "mean_outdated_frac": round(mean(r["retrieval"]["outdated_frac"] for r in rows), 4),
            "masked_accepted": (sum(1 for r in rows if r["arms"]["stack_4"])
                                if rows and rows[0]["condition"] in ("masked", "masked_turns")
                                else None),
            "masked_accepted_correct": (sum(1 for r in rows
                                            if r["arms"]["stack_4"] and r["em"])
                                        if rows and rows[0]["condition"] in ("masked", "masked_turns")
                                        else None),
        },
        "tokens": {
            "mean_asc_tokens": round(mean(r["gates"]["asc"]["detail"].get("asc_tokens", 0) for r in rows), 1),
            "mean_flat_tokens": round(mean(r["gates"]["asc"]["detail"].get("flat_tokens", 0) for r in rows), 1),
            "mean_retrieved_sessions_iimt": round(mean(len(r["retrieval"]["iimt"]) for r in rows), 2),
        },
        "latency_ms": {
            "mean_row": round(mean(r["ms"] for r in rows), 2),
            "p95_row": round(sorted(r["ms"] for r in rows)[int(0.95 * (len(rows) - 1))], 2),
            "mean_asc": round(mean(r["gates"]["asc"]["detail"].get("ms", 0) for r in rows), 2),
            "mean_cea": round(mean(r["gates"]["cea"]["detail"].get("ms", 0) for r in rows), 2),
            "mean_ocmc": round(mean(r["gates"]["ocmc"]["detail"].get("ms", 0) for r in rows), 2),
            "mean_iimt": round(mean(r["gates"]["iimt"]["detail"].get("ms", 0) for r in rows), 2),
        },
        "baes_ms": {
            "static_mean": round(mean(r["baes_ms"]["static"] for r in rows
                                      if r["baes_ms"]["static"] is not None), 3),
            "baes_mean": round(mean(r["baes_ms"]["baes"] for r in rows
                                    if r["baes_ms"]["baes"] is not None), 3),
        },
    }
