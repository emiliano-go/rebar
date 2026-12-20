#!/usr/bin/env python3
"""OCM prototype over saved LongMemEval rows.

OCM (outcome-credited memory) weights a memory by its measured contribution to
a correct answer instead of by access count or similarity.  This prototype is
an offline replay over saved rows, as the candidate's own implementation
sketch says: no model is run, nothing is retrained, and the LongMemEval
scorer is untouched.

What is measured
----------------
A saved row carries the fused candidate list (source, value, score,
verified), the saved prediction, the gold answer and the judge labels.  For
one row the candidate set is the memory set; the value of a set is the best
support it contains, ``V(A) = max_{m in A} support(m)``, where support is the
fraction of the gold answer's content tokens covered by the candidate value
(a binary variant uses the local judge's exact containment contract).  The
leave-one-out contribution of a memory is then

    delta(m) = V(C) - V(C \\ {m})

which is exactly zero unless ``m`` is the unique best support in the row: a
memory that nothing else can replace.  Deltas are normalised per query
(``delta - mean delta``) before they are credited, so a row with many
supporting memories does not outvote a row with one.

Credit is stored per memory id and per feature key (source kind, score
bucket, verified flag, value length, rank bucket, session-mapped, question
type).  Id-level credit cannot transfer across LongMemEval questions (each
question owns its own haystack), so the feature-level table is the one that
can be evaluated on held-out rows; the id-level transfer rate is reported
rather than assumed.

Three rankings are compared on the held-out split: engine similarity
(candidate score), access count, and OCM (``score * (1 + gamma * w)``).
Metrics are support of the top-1, recall of positive-support candidates,
NDCG and per-row AUC.  The masked/shuffled variants are probes, not training
data: weights learned on the baseline rows are applied to them unchanged.

Run:
  python3 ocm.py --rows /data/agent-work/lme-semantic-results/sem-final.json \
      --held /data/agent-work/lme-semantic-results/sem-held.json \
      --masked /data/agent-work/lme-semantic-results/sem-masked.json \
      --shuffled /data/agent-work/lme-semantic-results/sem-shuffled.json \
      --judge-labels /data/agent-work/lme-semantic-results/judge_labels.tsv \
      --out results.json
"""
import argparse
import json
import math
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
for path in (ROOT, os.path.join(ROOT, "tool_system")):
    if path not in sys.path:
        sys.path.insert(0, path)

from longmemeval_run import heldout  # noqa: E402

# ---- rows ----------------------------------------------------------------

def load_rows(path):
    """The rows list of a qa_bench JSON, or a JSONL file."""
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data["rows"] if isinstance(data, dict) else data


def candidates(row):
    """The fused candidates, in the engine's deterministic rank order."""
    result = row.get("result") or {}
    fused = result.get("fused_answer") or {}
    cands = list(fused.get("candidates") or [])
    cands.sort(key=lambda c: (-float(c.get("score") or 0.0),
                             not bool(c.get("verified")),
                             str(c.get("source") or "")))
    return cands


def session_of(source):
    """The session id a candidate source names, or None."""
    text = str(source or "")
    match = re.search(r"Session\s+([A-Za-z0-9_\-]+)", text)
    return match.group(1) if match else None


def base_qid(row):
    return str(row.get("base_qid") or row.get("qid") or "")


def gold_sessions(row):
    return set(row.get("answer_session_ids") or [])


def memory_id(cand):
    return str(cand.get("source") or "")


# ---- support -------------------------------------------------------------

_TOK = re.compile(r"[a-z0-9]+")


def tokens(text):
    return _TOK.findall(str(text or "").lower())


def support_graded(value, gold):
    """Fraction of the gold answer's content tokens covered by the value.

    A number or date that the gold answer also states counts as full support
    even when the surrounding words differ, because LongMemEval answers are
    often one number and the memory around it is prose.
    """
    gold_tokens = tokens(gold)
    value_tokens = tokens(value)
    if not gold_tokens or not value_tokens:
        return 0.0
    gold_set, value_set = set(gold_tokens), set(value_tokens)
    covered = len(gold_set & value_set) / len(gold_set)
    numbers = {t for t in gold_set if t.isdigit()}
    if numbers and numbers <= value_set:
        covered = max(covered, 1.0)
    return covered


def support_binary(value, gold):
    """The local judge's contract: gold as a token subsequence of the value."""
    gold_tokens = tokens(gold)
    value_tokens = tokens(value)
    if not gold_tokens or len(gold_tokens) > len(value_tokens):
        return 0.0
    span = len(gold_tokens)
    for i in range(len(value_tokens) - span + 1):
        if value_tokens[i:i + span] == gold_tokens:
            return 1.0
    return 0.0


SUPPORT_FN = {"graded": support_graded, "binary": support_binary}


# ---- counterfactual deltas ----------------------------------------------

def row_deltas(row, support_fn=support_graded):
    """(candidate, raw delta, normalised delta) for one row.

    ``V(A) = max support in A``; removing a memory costs the row only when
    that memory was the unique best support.  The normalised credit is
    ``delta - mean(delta)`` so every row contributes zero net credit.
    """
    cands = candidates(row)
    if not cands:
        return []
    gold = row.get("gold")
    supports = [support_fn(c.get("value"), gold) for c in cands]
    best = max(supports)
    raw = []
    for i, cand in enumerate(cands):
        rest = supports[:i] + supports[i + 1:]
        raw.append(best - (max(rest) if rest else 0.0))
    mean = sum(raw) / len(raw)
    return [(cand, d, d - mean) for cand, d in zip(cands, raw)]


# ---- features ------------------------------------------------------------

def _score_bucket(score):
    edges = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
    if score <= 0:
        return "0"
    for i, edge in enumerate(edges[1:]):
        if score <= edge:
            return "%d" % (i + 1)
    return "7"


def _len_bucket(value):
    n = len(str(value or ""))
    return "0" if n <= 20 else "1" if n <= 60 else "2" if n <= 120 else "3"


def features(cand, row, rank, n_cands):
    source = str(cand.get("source") or "")
    kind = source.split(":", 1)[0] or "?"
    rank_bucket = "1" if rank == 1 else "2" if rank == 2 else \
        "3" if rank == 3 else "4"
    return [
        "kind=%s" % kind,
        "verified=%d" % bool(cand.get("verified")),
        "score=%s" % _score_bucket(float(cand.get("score") or 0.0)),
        "len=%s" % _len_bucket(cand.get("value")),
        "session=%d" % (session_of(source) is not None),
        "rank=%s" % rank_bucket,
    ]


def row_features(row):
    cands = candidates(row)
    out = []
    for i, cand in enumerate(cands):
        feats = features(cand, row, i + 1, len(cands))
        feats.append("type=%s" % row.get("type"))
        out.append((cand, feats))
    return out


# ---- credit --------------------------------------------------------------

class CreditTable:
    """Online credit with decay, a cap and per-query normalised updates."""

    def __init__(self, eta=0.1, decay=1.0, cap=5.0):
        self.eta, self.decay, self.cap = eta, decay, cap
        self.w = {}
        self.updates = 0

    def update(self, keys, delta):
        for key in keys:
            value = (self.w.get(key, 0.0) + self.eta * delta) * self.decay
            self.w[key] = max(-self.cap, min(self.cap, value))
        self.updates += 1

    def score(self, keys):
        return sum(self.w.get(k, 0.0) for k in keys)

    def mass(self):
        return sum(abs(v) for v in self.w.values())


def gate(row, independent=None, require_agreement=True):
    """Whether this row's outcome is reliable enough to credit.

    With an independent judge label the gate is agreement between the local
    judge and that judge; without one it is agreement between the local judge
    and EM.  ``require_agreement=False`` reproduces the ungated variant.
    """
    if not require_agreement:
        return True
    local = bool(row.get("judge_label"))
    qid = base_qid(row)
    if independent is not None and qid in independent:
        return local == independent[qid]
    return local == bool(row.get("correct"))


def train(rows, independent=None, level="feature", support_fn=support_graded,
          eta=0.1, decay=1.0, cap=5.0, gated=True):
    """One online pass; returns the credit table."""
    table = CreditTable(eta=eta, decay=decay, cap=cap)
    for row in rows:
        if gated and not gate(row, independent):
            continue
        feats = {id(c): f for c, f in row_features(row)}
        for cand, _raw, norm in row_deltas(row, support_fn):
            keys = [memory_id(cand)] if level == "id" else feats[id(cand)]
            table.update(keys, norm)
    return table


# ---- ranking and metrics -------------------------------------------------

def rank(row, scorer):
    """Candidates ordered by ``scorer(cand, features)``, best first."""
    feats = row_features(row)
    order = sorted(feats, key=lambda pair: -scorer(pair[0], pair[1]))
    return [cand for cand, _ in order]


def similarity(cand, _feats):
    return float(cand.get("score") or 0.0)


def length_scorer(cand, _feats):
    return float(len(str(cand.get("value") or "")))


def verified_scorer(cand, _feats):
    return 1.0 if cand.get("verified") else 0.0


def access_scorer(access):
    return lambda cand, _feats: access.get(memory_id(cand), 0)


def ocm_scorer(table, gamma):
    return lambda cand, feats: float(cand.get("score") or 0.0) * (
        1.0 + gamma * table.score(feats))


def ocm_scorer_masked(table, gamma, banned):
    """OCM scoring with named feature families ignored.

    Used to attribute any gain: if it survives removing the session-source
    and rank features, it is not only a gold-session or position artifact.
    """
    def score(cand, feats):
        weight = sum(table.w.get(f, 0.0) for f in feats
                     if not any(f.startswith(b) for b in banned))
        return float(cand.get("score") or 0.0) * (1.0 + gamma * weight)
    return score


def metrics(row, order, support_fn=support_graded):
    """Support-based metrics for one ranking of one row."""
    gold = row.get("gold")
    supports = {id(c): support_fn(c.get("value"), gold) for c in candidates(row)}
    ranked = [supports[id(c)] for c in order]
    if not ranked:
        return None
    best = max(supports.values())
    top1 = ranked[0]
    positive = sum(1 for s in ranked if s > 0)
    hits = sum(1 for s in ranked[:3] if s > 0)
    dcg = sum(s / math.log2(i + 2) for i, s in enumerate(ranked))
    ideal = sorted(ranked, reverse=True)
    idcg = sum(s / math.log2(i + 2) for i, s in enumerate(ideal))
    labels = [1 if s > 0 else 0 for s in ranked]
    # AUC of the ranking itself: a positive item ranked earlier is better.
    auc = _auc(labels, [-i for i in range(len(ranked))]) \
        if len(set(labels)) > 1 else None
    return {
        "top1": top1, "best": best, "gap": best - top1,
        "recall_at_3": hits / min(3, len(ranked)) if positive else 0.0,
        "ndcg": dcg / idcg if idcg else 0.0, "auc": auc,
    }


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def evaluate(rows, orders, support_fn=support_graded):
    per_row = []
    for row, order in zip(rows, orders):
        got = metrics(row, order, support_fn)
        if got:
            per_row.append(got)
    return {
        "n": len(per_row),
        "top1": _mean(g["top1"] for g in per_row),
        "gap": _mean(g["gap"] for g in per_row),
        "recall_at_3": _mean(g["recall_at_3"] for g in per_row),
        "ndcg": _mean(g["ndcg"] for g in per_row),
        "auc": _mean(g["auc"] for g in per_row),
        "n_auc": sum(1 for g in per_row if g["auc"] is not None),
        "per_row": per_row,
    }


def bootstrap_delta(a, b, key, rounds=1000, seed=0):
    """Paired bootstrap of mean(a[key]) - mean(b[key]) over rows."""
    pairs = [(x[key], y[key]) for x, y in zip(a["per_row"], b["per_row"])
             if x[key] is not None and y[key] is not None]
    if not pairs:
        return None
    diffs = [x - y for x, y in pairs]
    mean = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    samples = []
    for _ in range(rounds):
        draw = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        samples.append(sum(draw) / len(draw))
    samples.sort()
    return {"mean": mean, "n": len(diffs),
            "lo": samples[int(0.025 * rounds)],
            "hi": samples[int(0.975 * rounds)]}


def support_auc(rows, scorer, support_fn=support_graded):
    """AUC of a candidate scorer for predicting positive LOO support."""
    labels, scores = [], []
    for row in rows:
        gold = row.get("gold")
        for cand, feats in row_features(row):
            sup = support_fn(cand.get("value"), gold)
            labels.append(1 if sup > 0 else 0)
            scores.append(scorer(cand, feats))
    n_pos, n_neg = sum(labels), len(labels) - sum(labels)
    if not n_pos or not n_neg:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    pos_rank = sum(ranks[i] for i in range(len(labels)) if labels[i])
    return (pos_rank - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def delta_auc(rows, scorer, support_fn=support_graded):
    """AUC of a candidate scorer for predicting a positive LOO delta.

    This is the question OCM actually claims: does the learned credit rank a
    memory that is irreplaceable for the row above one that is not?
    """
    labels, scores = [], []
    for row in rows:
        feats = {id(c): f for c, f in row_features(row)}
        for cand, raw, _norm in row_deltas(row, support_fn):
            labels.append(1 if raw > 0 else 0)
            scores.append(scorer(cand, feats[id(cand)]))
    return {"n": len(labels), "pos": sum(labels),
            "auc": _auc(labels, scores) if len(set(labels)) > 1 else None}


# ---- independent judge labels -------------------------------------------

def load_judge_labels(path):
    labels = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1] in ("yes", "no"):
                labels[parts[0]] = parts[1] == "yes"
    return labels


# ---- report --------------------------------------------------------------

def _split(rows, name):
    if name == "heldout":
        return [r for r in rows if heldout(base_qid(r))]
    return [r for r in rows if not heldout(base_qid(r))]


def _access(rows):
    counts = {}
    for row in rows:
        for cand in candidates(row):
            counts[memory_id(cand)] = counts.get(memory_id(cand), 0) + 1
    return counts


def _transfer(rows_train, rows_test):
    seen = {memory_id(c) for r in rows_train for c in candidates(r)}
    test = [memory_id(c) for r in rows_test for c in candidates(r)]
    return {"test_candidates": len(test),
            "seen_in_train": sum(1 for m in test if m in seen),
            "rate": (sum(1 for m in test if m in seen) / len(test))
            if test else None}


def permute_gold(rows, seed=0):
    """Rows with gold answers rotated across rows: a leakage control."""
    rng = random.Random(seed)
    golds = [r.get("gold") for r in rows]
    rng.shuffle(golds)
    out = []
    for row, gold in zip(rows, golds):
        copy = dict(row)
        copy["gold"] = gold
        out.append(copy)
    return out


def leave_one_type_out(rows, independent=None, support_fn=support_graded,
                       eta=0.1, decay=1.0, cap=5.0, gamma=0.5, rounds=1000):
    """Train without one question type, test on it; pooled over the types.

    The candidate document names this evaluation explicitly, and it gives
    every row a test turn instead of the 85-row held-out slice.
    """
    types = sorted({str(r.get("type")) for r in rows})
    pooled = {name: [] for name in
              ("similarity", "access", "length", "verified", "ocm_gated",
               "ocm_ungated", "ocm_noleak", "ocm_norank")}
    per_type = {}
    for qtype in types:
        train_rows = [r for r in rows if str(r.get("type")) != qtype]
        test_rows = [r for r in rows if str(r.get("type")) == qtype]
        access = _access(train_rows)
        gated = train(train_rows, independent, support_fn=support_fn, eta=eta,
                      decay=decay, cap=cap, gated=True)
        ungated = train(train_rows, independent, support_fn=support_fn,
                        eta=eta, decay=decay, cap=cap, gated=False)
        scorers = {"similarity": similarity, "access": access_scorer(access),
                   "length": length_scorer, "verified": verified_scorer,
                   "ocm_gated": ocm_scorer(gated, gamma),
                   "ocm_ungated": ocm_scorer(ungated, gamma),
                   "ocm_noleak": ocm_scorer_masked(
                       gated, gamma, ("session=", "kind=claim")),
                   "ocm_norank": ocm_scorer_masked(gated, gamma, ("rank=",))}
        got = {}
        for name, scorer in scorers.items():
            ev = evaluate(test_rows, [rank(r, scorer) for r in test_rows],
                          support_fn)
            pooled[name].extend(ev["per_row"])
            got[name] = {k: ev[k] for k in
                         ("n", "top1", "recall_at_3", "ndcg", "auc")}
        per_type[qtype] = got
    pooled_ev = {name: _pool(rows) for name, rows in pooled.items()}
    paired = {name: {key: _paired(pooled_ev[name], pooled_ev["similarity"], key,
                                 rounds)
                     for key in ("top1", "recall_at_3", "ndcg")}
              for name in pooled_ev if name != "similarity"}
    return {"per_type": per_type, "pooled": {
        name: {k: pooled_ev[name][k] for k in
               ("n", "top1", "recall_at_3", "ndcg", "auc")}
        for name in pooled_ev}, "paired_vs_similarity": paired}


def _pool(per_row):
    return {
        "n": len(per_row),
        "top1": _mean(g["top1"] for g in per_row),
        "gap": _mean(g["gap"] for g in per_row),
        "recall_at_3": _mean(g["recall_at_3"] for g in per_row),
        "ndcg": _mean(g["ndcg"] for g in per_row),
        "auc": _mean(g["auc"] for g in per_row),
        "n_auc": sum(1 for g in per_row if g["auc"] is not None),
        "per_row": per_row,
    }


def _paired(a, b, key, rounds=1000, seed=0):
    pairs = [(x[key], y[key]) for x, y in zip(a["per_row"], b["per_row"])
             if x[key] is not None and y[key] is not None]
    if not pairs:
        return None
    diffs = [x - y for x, y in pairs]
    mean = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    samples = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs)
                     / len(diffs) for _ in range(rounds))
    return {"mean": mean, "n": len(diffs), "lo": samples[int(0.025 * rounds)],
            "hi": samples[int(0.975 * rounds)]}


def run(rows, held=None, masked=None, shuffled=None, independent=None,
        support_name="graded", eta=0.1, decay=1.0, cap=5.0, gamma=0.5,
        rounds=1000):
    support_fn = SUPPORT_FN[support_name]
    dev = _split(rows, "dev")
    test = held if held is not None else _split(rows, "heldout")
    access = _access(dev)

    gated = train(dev, independent, support_fn=support_fn, eta=eta,
                  decay=decay, cap=cap, gated=True)
    ungated = train(dev, independent, support_fn=support_fn, eta=eta,
                    decay=decay, cap=cap, gated=False)
    id_gated = train(dev, independent, level="id", support_fn=support_fn,
                     gated=True)

    scorers = {
        "similarity": similarity,
        "length": length_scorer,
        "verified": verified_scorer,
        "access": access_scorer(access),
        "ocm_gated": ocm_scorer(gated, gamma),
        "ocm_ungated": ocm_scorer(ungated, gamma),
        "ocm_noleak": ocm_scorer_masked(
            gated, gamma, ("session=", "kind=claim")),
        "ocm_norank": ocm_scorer_masked(gated, gamma, ("rank=",)),
    }
    evals = {name: evaluate(test, [rank(r, sc) for r in test],
                           support_fn) for name, sc in scorers.items()}
    headline = {}
    for name in [n for n in scorers if n != "similarity"]:
        headline[name] = {
            key: bootstrap_delta(evals[name], evals["similarity"], key,
                                 rounds=rounds)
            for key in ("top1", "gap", "recall_at_3", "ndcg")
        }

    credit_auc = {
        "support_positive": {
            "similarity": support_auc(test, similarity, support_fn),
            "access": support_auc(test, access_scorer(access), support_fn),
            "ocm_gated": support_auc(
                test, lambda c, f: gated.score(f), support_fn),
            "ocm_ungated": support_auc(
                test, lambda c, f: ungated.score(f), support_fn),
            "ocm_noleak": support_auc(
                test, lambda c, f: sum(
                    gated.w.get(x, 0.0) for x in f
                    if not x.startswith(("session=", "kind=claim"))),
                support_fn),
        },
        "loo_delta_positive": {
            "similarity": delta_auc(test, similarity, support_fn),
            "access": delta_auc(test, access_scorer(access), support_fn),
            "ocm_gated": delta_auc(
                test, lambda c, f: gated.score(f), support_fn),
            "ocm_ungated": delta_auc(
                test, lambda c, f: ungated.score(f), support_fn),
            "ocm_noleak": delta_auc(
                test, lambda c, f: sum(
                    gated.w.get(x, 0.0) for x in f
                    if not x.startswith(("session=", "kind=claim"))),
                support_fn),
        },
    }

    # gated vs ungated drift: |weight mass| when trained on rows whose outcome
    # is unreliable (masked probe) - the gate should suppress it.
    drift = None
    if masked is not None:
        m_gated = train(masked, independent, support_fn=support_fn,
                        eta=eta, decay=decay, cap=cap, gated=True)
        m_ungated = train(masked, independent, support_fn=support_fn,
                          eta=eta, decay=decay, cap=cap, gated=False)
        drift = {"masked_gated_mass": m_gated.mass(),
                 "masked_ungated_mass": m_ungated.mass(),
                 "masked_rows": len(masked)}

    probes = {}
    for name, probe in (("masked", masked), ("shuffled", shuffled)):
        if probe is None:
            continue
        probe_dev = _split(probe, "dev")
        probe_test = _split(probe, "heldout")
        probe_eval = {
            "similarity": evaluate(
                probe_test, [rank(r, similarity) for r in probe_test],
                support_fn),
            "ocm_gated": evaluate(
                probe_test, [rank(r, ocm_scorer(gated, gamma))
                             for r in probe_test], support_fn),
        }
        probes[name] = {
            "n": probe_eval["similarity"]["n"],
            "similarity_top1": probe_eval["similarity"]["top1"],
            "ocm_top1": probe_eval["ocm_gated"]["top1"],
            "delta_top1": bootstrap_delta(
                probe_eval["ocm_gated"], probe_eval["similarity"], "top1",
                rounds=rounds),
            "ocm_weight_mass_on_probe": train(
                probe_dev, independent, support_fn=support_fn,
                gated=False).mass(),
        }

    loto = leave_one_type_out(rows, independent, support_fn, eta, decay,
                              cap, gamma, rounds)

    # leakage control: the same pipeline with gold answers rotated across
    # rows.  A gain that survives the rotation is not a memory-credit gain.
    perm_rows = permute_gold(rows)
    perm_dev = _split(perm_rows, "dev")
    perm_test = _split(perm_rows, "heldout")
    perm_table = train(perm_dev, independent, support_fn=support_fn,
                       eta=eta, decay=decay, cap=cap, gated=True)
    perm_sim = evaluate(
        perm_test, [rank(r, similarity) for r in perm_test], support_fn)
    perm_ocm = evaluate(
        perm_test, [rank(r, ocm_scorer(perm_table, gamma))
                    for r in perm_test], support_fn)
    permutation = {
        "similarity": _summary(perm_sim),
        "ocm_gated": _summary(perm_ocm),
        "paired_top1": bootstrap_delta(perm_ocm, perm_sim, "top1", rounds),
        "paired_ndcg": bootstrap_delta(perm_ocm, perm_sim, "ndcg", rounds),
    }

    # gold-session leakage: does OCM credit track "is a gold session"?
    gold_auc = {}
    for name, table in (("ocm_gated", gated), ("ocm_ungated", ungated)):
        labels, scores = [], []
        for row in test:
            gold = gold_sessions(row)
            for cand, feats in row_features(row):
                sid = session_of(cand.get("source"))
                if sid is None:
                    continue
                labels.append(1 if sid in gold else 0)
                scores.append(table.score(feats))
        gold_auc[name] = {"n": len(labels), "pos": sum(labels),
                          "auc": _auc(labels, scores)}
    gold_auc["similarity"] = None
    labels, scores = [], []
    for row in test:
        gold = gold_sessions(row)
        for cand in candidates(row):
            sid = session_of(cand.get("source"))
            if sid is None:
                continue
            labels.append(1 if sid in gold else 0)
            scores.append(float(cand.get("score") or 0))
    gold_auc["similarity"] = {"n": len(labels), "pos": sum(labels),
                              "auc": _auc(labels, scores)}

    return {
        "config": {"support": support_name, "eta": eta, "decay": decay,
                   "cap": cap, "gamma": gamma, "bootstrap_rounds": rounds,
                   "dev_rows": len(dev), "test_rows": len(test)},
        "before": {"similarity": _summary(evals["similarity"]),
                   "access": _summary(evals["access"])},
        "after": {"ocm_gated": _summary(evals["ocm_gated"]),
                  "ocm_ungated": _summary(evals["ocm_ungated"])},
        "paired_vs_similarity": headline,
        "credit_auc_for_positive_support": credit_auc,
        "id_level": {"transfer": _transfer(dev, test),
                     "weights": len(id_gated.w), "mass": id_gated.mass()},
        "feature_level": {"weights": len(gated.w), "mass": gated.mass(),
                          "ungated_mass": ungated.mass(),
                          "top": sorted(gated.w.items(),
                                        key=lambda kv: -abs(kv[1]))[:15]},
        "masked_drift": drift,
        "probes": probes,
        "leave_one_type_out": loto,
        "permutation_control": permutation,
        "gold_session_leakage": gold_auc,
    }


def _auc(labels, scores):
    n_pos, n_neg = sum(labels), len(labels) - sum(labels)
    if not n_pos or not n_neg:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    pos_rank = sum(ranks[i] for i in range(len(labels)) if labels[i])
    return (pos_rank - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _summary(ev):
    return {key: ev[key] for key in
            ("n", "top1", "gap", "recall_at_3", "ndcg", "auc", "n_auc")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--held", default=None)
    ap.add_argument("--masked", default=None)
    ap.add_argument("--shuffled", default=None)
    ap.add_argument("--judge-labels", default=None)
    ap.add_argument("--support", choices=sorted(SUPPORT_FN), default="graded")
    ap.add_argument("--eta", type=float, default=0.1)
    ap.add_argument("--decay", type=float, default=1.0)
    ap.add_argument("--cap", type=float, default=5.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--bootstraps", type=int, default=1000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rows = load_rows(args.rows)
    result = run(
        rows,
        held=load_rows(args.held) if args.held else None,
        masked=load_rows(args.masked) if args.masked else None,
        shuffled=load_rows(args.shuffled) if args.shuffled else None,
        independent=(load_judge_labels(args.judge_labels)
                     if args.judge_labels else None),
        support_name=args.support, eta=args.eta, decay=args.decay,
        cap=args.cap, gamma=args.gamma, rounds=args.bootstraps)
    text = json.dumps(result, indent=1, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print("wrote %s" % args.out)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
