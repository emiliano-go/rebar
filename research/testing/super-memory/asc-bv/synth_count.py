#!/usr/bin/env python3
"""Synthetic count-task test for answer-space completion + pairwise verification.

Falsifiable evidence #2 of finding 14: a pairwise verifier beats chance on
held-out synthetic count tasks generated from event logs (not LongMemEval),
with top-1 >= .5.

The event logs are synthetic; the verifier sees only (question, retrieved
support sentences, candidate count), never the event ids or the gold. The
verifier backend is the cached potion-base-8M static embedder (CPU proxy for a
3M pairwise render verifier).

Run: python3 synth_count.py [--tasks 400] [--seed 0] [--out synth_results.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re

import numpy as np

from static_embed import StaticEmbedder

CATEGORIES = [
    ("shirt", "bought"), ("book", "read"), ("plant", "acquired"),
    ("movie", "watched"), ("concert", "attended"), ("bike", "repaired"),
    ("cake", "baked"), ("letter", "sent"), ("game", "played"),
    ("painting", "finished"), ("lamp", "fixed"), ("ticket", "booked"),
]
PLACES = ["the mall", "the nursery", "the bookstore", "the cinema", "the market",
          "the repair shop", "the bakery", "the post office", "the garage"]
DETAILS = ["on a rainy afternoon", "with a friend", "after work", "during the trip",
           "because it was on sale", "for the weekend", "in a rush", "on a whim"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
N_CANDIDATES = 13  # counts 0..12


def make_log(rng, n_events):
    events = []
    for i in range(n_events):
        noun, verb = rng.choice(CATEGORIES)
        month = rng.choice(MONTHS)
        day = rng.randint(1, 28)
        year = rng.choice([2023, 2024])
        events.append({
            "id": i,
            "noun": noun,
            "verb": verb,
            "date": f"{month} {day}, {year}",
            "month": month,
            "year": year,
            "place": rng.choice(PLACES),
            "detail": rng.choice(DETAILS),
        })
    return events


def event_text(ev):
    return (f"On {ev['date']} I {ev['verb']} a {ev['noun']} at {ev['place']} "
            f"{ev['detail']}.")


def make_question(rng, events):
    noun, verb = rng.choice(CATEGORIES)
    kind = rng.choice(["noun", "noun_verb", "noun_month"])
    if kind == "noun":
        q = f"How many {noun}s did I get?"
        pred = lambda ev: ev["noun"] == noun
    elif kind == "noun_verb":
        q = f"How many {noun}s did I {verb}?"
        pred = lambda ev: ev["noun"] == noun and ev["verb"] == verb
    else:
        month = rng.choice(MONTHS)
        q = f"How many {noun}s did I get in {month}?"
        pred = lambda ev: ev["noun"] == noun and ev["month"] == month
    return q, pred


def build_support(rng, events, question, embedder, recall=0.7, dup=0.2,
                  n_distract=8, top_k=14):
    gold_events = [ev for ev in events if ev["_match"]]
    kept = [ev for ev in gold_events if rng.random() < recall]
    lines = [event_text(ev) for ev in kept]
    # duplicated mentions of true events
    for ev in kept:
        if rng.random() < dup:
            lines.append(f"I remember: {event_text(ev)}")
    # near-miss events: same noun, different verb / month
    near = [ev for ev in events if ev["noun"] == gold_events[0]["noun"]
            and not ev["_match"]] if gold_events else []
    rng.shuffle(near)
    for ev in near[:max(2, n_distract // 2)]:
        lines.append(event_text(ev))
    # unrelated distractors
    others = [ev for ev in events if not ev["_match"]]
    rng.shuffle(others)
    for ev in others[:n_distract]:
        lines.append(event_text(ev))
    # retrieval: keep the top_k lines most similar to the question
    if len(lines) > top_k:
        qv = embedder.embed(question)[0]
        lv = embedder.embed(lines)
        sims = lv @ qv
        order = np.argsort(-sims)[:top_k]
        lines = [lines[i] for i in sorted(order)]
    rng.shuffle(lines)
    return lines


def estimate_n(question, support, embedder, tau, lex=False):
    if lex:
        q = set(re.findall(r"[a-z]+", question.lower()))
        sims = np.array([
            len(q & set(re.findall(r"[a-z]+", s.lower()))) / max(1, len(q))
            for s in support
        ])
        sv = embedder.embed(support)
    else:
        qv = embedder.embed(question)[0]
        sv = embedder.embed(support)
        sims = sv @ qv
    keep = [i for i, s in enumerate(sims) if s >= tau]
    kept = []
    for i in sorted(keep, key=lambda i: -sims[i]):
        if all(float(sv[i] @ sv[j]) < 0.9 for j in kept):
            kept.append(i)
    return len(kept)


def verifier_scores(kind, question, support, embedder, prior, rng, scale=1.0):
    if kind == "random":
        return np.array([rng.random() for _ in range(N_CANDIDATES)])
    if kind == "prior":
        return np.array([prior.get(k, 1e-6) for k in range(N_CANDIDATES)])
    if kind == "oracle":
        raise RuntimeError("oracle is added by the caller")
    if kind.startswith("emb_prior"):
        n_est = estimate_n(question, support, embedder, 0.35)
        return np.array([-abs(k - n_est) + np.log(prior.get(k, 1e-6))
                         for k in range(N_CANDIDATES)])
    if kind.startswith("emb_scaled"):
        n_est = estimate_n(question, support, embedder, 0.35)
        target = int(round(min(N_CANDIDATES - 1, max(0, scale * n_est))))
        return -np.array([abs(k - target) for k in range(N_CANDIDATES)])
    tau = {"emb": 0.35, "emb_low": 0.25, "emb_high": 0.45,
           "lex": 0.30, "lex_low": 0.20}.get(kind.split("_asym")[0], 0.35)
    n_est = estimate_n(question, support, embedder, tau,
                       lex=kind.startswith("lex"))
    if kind.endswith("_asym"):
        return -np.array([abs(k - n_est) + 0.5 * max(0, k - n_est)
                          for k in range(N_CANDIDATES)])
    return -np.array([abs(k - n_est) for k in range(N_CANDIDATES)])


def metrics(scores, gold):
    order = list(np.argsort(-scores))
    top = int(order[0])
    rank = order.index(gold) + 1
    pairs = 0.0
    n_pairs = 0
    for k in range(N_CANDIDATES):
        if k == gold:
            continue
        n_pairs += 1
        if scores[gold] > scores[k]:
            pairs += 1
        elif scores[gold] == scores[k]:
            pairs += 0.5
    return {"top1": float(top == gold), "mrr": 1.0 / rank,
            "pairwise": pairs / max(1, n_pairs)}


def band_batch(scores, prior_order, band=8):
    """Verify candidates band by band in prior order, exact early exit.

    A band is scored together (one packed sweep). After each band, stop when
    no unverified candidate can beat the best verified score under the
    verifier's range. Returns (winner, rows_verified).
    """
    best_i, best_s = None, -1e9
    done = 0
    order = list(prior_order)
    for start in range(0, len(order), band):
        chunk = order[start:start + band]
        for i in chunk:
            if scores[i] > best_s:
                best_i, best_s = i, scores[i]
        done += len(chunk)
        remaining = order[start + band:]
        if not remaining:
            break
        # exact bound for this verifier family: score = -|k - n_est| <= 0
        if best_s >= 0:
            break
    return best_i, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=400)
    ap.add_argument("--calib", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="synth_results.json")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    embedder = StaticEmbedder()

    # calibration split: estimate the count prior only (no gold into verifiers)
    calib_counts = []
    calib_pairs = []
    for _ in range(args.calib):
        events = make_log(rng, rng.randint(20, 60))
        q, pred = make_question(rng, events)
        for ev in events:
            ev["_match"] = pred(ev)
        gold = sum(ev["_match"] for ev in events)
        calib_counts.append(gold)
        if gold < N_CANDIDATES:
            support = build_support(rng, events, q, embedder)
            calib_pairs.append((estimate_n(q, support, embedder, 0.35), gold))
    num = sum(n * g for n, g in calib_pairs)
    den = sum(n * n for n, g in calib_pairs) or 1.0
    scale = num / den
    hist = np.bincount([min(c, N_CANDIDATES - 1) for c in calib_counts],
                      minlength=N_CANDIDATES) + 1
    prior = {k: float(hist[k] / hist.sum()) for k in range(N_CANDIDATES)}

    kinds = ["emb", "emb_low", "emb_high", "emb_asym", "emb_prior",
             "emb_scaled", "lex", "lex_low", "prior", "random"]
    agg = {k: {"top1": [], "mrr": [], "pairwise": []} for k in kinds + ["oracle"]}
    band_rows = []
    for t in range(args.tasks):
        events = make_log(rng, rng.randint(20, 60))
        q, pred = make_question(rng, events)
        for ev in events:
            ev["_match"] = pred(ev)
        gold = sum(ev["_match"] for ev in events)
        if gold >= N_CANDIDATES:
            continue
        support = build_support(rng, events, q, embedder)
        for kind in kinds:
            scores = verifier_scores(kind, q, support, embedder, prior, rng,
                                     scale=scale)
            for mk, mv in metrics(scores, gold).items():
                agg[kind][mk].append(mv)
        oracle = -np.abs(np.arange(N_CANDIDATES) - gold).astype(float)
        for mk, mv in metrics(oracle, gold).items():
            agg["oracle"][mk].append(mv)
        # band batching on the emb verifier
        scores = verifier_scores("emb", q, support, embedder, prior, rng)
        prior_order = sorted(range(N_CANDIDATES), key=lambda k: -prior[k])
        winner, rows = band_batch(scores, prior_order)
        band_rows.append({"gold": gold, "rows": rows,
                          "kept_top1": int(winner == int(np.argmax(scores)))})

    out = {"settings": vars(args), "n_scored": len(agg["emb"]["top1"]),
           "prior": prior, "scale": scale, "chance_top1": 1.0 / N_CANDIDATES,
           "variants": {}}
    for kind, vals in agg.items():
        out["variants"][kind] = {mk: float(np.mean(v)) for mk, v in vals.items()}
    rows = np.array([b["rows"] for b in band_rows])
    out["band_batch"] = {
        "band": 8, "n": len(band_rows),
        "mean_rows_verified": float(rows.mean()),
        "full_rows": N_CANDIDATES,
        "sweeps_band": int(math.ceil(N_CANDIDATES / 8)),
        "sweeps_token_major": N_CANDIDATES,
        "sweep_ratio": N_CANDIDATES / math.ceil(N_CANDIDATES / 8),
        "kept_top1": float(np.mean([b["kept_top1"] for b in band_rows])),
    }
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: out[k] for k in ("n_scored", "chance_top1")}, indent=1))
    for kind, vals in out["variants"].items():
        print(f"{kind:10s} top1={vals['top1']:.3f} mrr={vals['mrr']:.3f} "
              f"pairwise={vals['pairwise']:.3f}")
    print("band", out["band_batch"])


if __name__ == "__main__":
    main()
