#!/usr/bin/env python3
"""Offline probe: pretrained span reader with abstention over retrieved turns.

Capability under test: semantic span extraction (a real reader), not a ranker.
  * evidence = turn-level TF-IDF retrieval over the case's own sessions,
    ranked against the question, capped at a character budget;
  * reader = a pretrained extractive QA model (SQuAD2, no LME training),
    run on every selected turn, best span by start+end logit sum;
  * abstention = the span must beat the model's own null (CLS) score;
  * report EM/F1 per type, coverage, and the same rows composed with the
    saved pipeline baseline (reader answer only where the pipeline abstained).

The reader never sees the gold answer; the oracle-slice haystack is the only
memory it reads.
"""
import argparse
import json
import re
import sys
import time

sys.path.insert(0, "/data/agent-work/wt-lme-gain/tool_system")
sys.path.insert(0, "/data/agent-work/wt-lme-gain")
sys.path.insert(0, "/data/agent-work/tmp/lme-gain-py")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from transformers import (AutoModelForQuestionAnswering,  # noqa: E402
                          AutoTokenizer)

import longmemeval_run as L  # noqa: E402

MODEL = "deepset/minilm-uncased-squad2"
#: RoBERTa-style encoders have a single token type; BERT-style need the mask.
USE_TTYPE = True
MAX_LEN = 384
MAX_ANS_TOKENS = 16


def turns_of(case):
    out = []
    for si, sess in enumerate(case["haystack_sessions"]):
        for ti, turn in enumerate(sess):
            text = (turn.get("content") or "").strip()
            if text:
                out.append((si, ti, text))
    return out


def select_turns(case, turns, budget=4000):
    if not turns:
        return []
    docs = [t[2] for t in turns]
    try:
        vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        X = vec.fit_transform(docs + [case["question"]])
    except ValueError:
        return turns[:1]
    sims = (X[:-1] @ X[-1].T).toarray().ravel()
    order = np.argsort(-sims)
    picked, used = [], 0
    for i in order:
        if sims[i] <= 0 and picked:
            break
        ln = len(docs[i])
        if picked and used + ln > budget:
            continue
        picked.append(turns[i])
        used += ln
        if used >= budget:
            break
    return picked


def chunk(tokenizer, q, ctx, max_len=MAX_LEN, stride=64):
    """Manual sliding window: [CLS] q [SEP] ctx_window [SEP] per window."""
    q_ids = tokenizer(q, add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(ctx, add_special_tokens=False)["input_ids"]
    room = max_len - len(q_ids) - 3
    if room < 32:
        q_ids = q_ids[:max_len - 40]
        room = max_len - len(q_ids) - 3
    wins = []
    start = 0
    while start < max(1, len(c_ids)):
        piece = c_ids[start:start + room]
        ids = ([tokenizer.cls_token_id] + q_ids + [tokenizer.sep_token_id]
               + piece + [tokenizer.sep_token_id])
        ttype = [0] * (len(q_ids) + 2) + [1] * (len(piece) + 1)
        wins.append((ids, ttype))
        if start + room >= len(c_ids):
            break
        start += room - stride
    maxw = max(len(w[0]) for w in wins)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ids = [w[0] + [pad] * (maxw - len(w[0])) for w in wins]
    ttype = [w[1] + [0] * (maxw - len(w[1])) for w in wins]
    mask = [[1] * len(w[0]) + [0] * (maxw - len(w[0])) for w in wins]
    out = {"input_ids": torch.tensor(ids),
           "attention_mask": torch.tensor(mask),
           "token_type_ids": torch.tensor(ttype)}
    return out


STOP = frozenset("a an the and or of to in on for with is are was were do did "
                 "does have has had i you my your me it its this that".split())


def attested(span, question):
    """Value attestation for a copied span: a real value, not question echo."""
    toks = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", span)
    if not toks or len(toks) > 12:
        return False
    if all(t.lower() in STOP for t in toks):
        return False
    q = " ".join(re.findall(r"[a-z0-9]+", question.lower()))
    s = " ".join(re.findall(r"[a-z0-9]+", span.lower()))
    if s and s in q:  # the "answer" is a piece of the question
        return False
    return True


def answer_case(case, tok, mdl):
    turns = turns_of(case)
    picked = select_turns(case, turns)
    best = {"score": float("-inf"), "text": "", "turn": None, "null": None}
    n_chunks = 0
    for si, ti, text in picked:
        enc = chunk(tok, case["question"], text)
        feed = {k: v for k, v in enc.items()
                if k in ("input_ids", "attention_mask", "token_type_ids")
                and (k != "token_type_ids" or USE_TTYPE)}
        with torch.no_grad():
            out = mdl(**feed)
        n_chunks += 1
        for b in range(out.start_logits.shape[0]):
            s, e = out.start_logits[b], out.end_logits[b]
            mask = enc["attention_mask"][b].tolist()
            n = sum(mask)
            null = float(s[0] + e[0])
            # best valid spans, inside the real tokens only
            sv = s.tolist()
            ev = e.tolist()
            top = []
            for i in range(1, n):
                for j in range(i, min(i + MAX_ANS_TOKENS, n)):
                    top.append((sv[i] + ev[j], i, j))
            top.sort(reverse=True)
            chosen = None
            for v, i, j in top[:8]:
                text = tok.decode(enc["input_ids"][b][i:j + 1],
                                  skip_special_tokens=True).strip()
                if attested(text, case["question"]):
                    chosen = (v, text)
                    break
            if chosen and chosen[0] - null > best["score"]:
                best = {"score": chosen[0] - null, "text": chosen[1],
                        "turn": [si, ti], "null": null}
    return best, len(picked), n_chunks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-margin", type=float, default=0.0)
    ap.add_argument("--baseline", default=(
        "/data/agent-work/wt-lme-gain/bench/lme-baseline.json"))
    ap.add_argument("--out", default=(
        "/data/agent-work/wt-lme-gain/bench/reader-probe.json"))
    args = ap.parse_args(argv)
    cases = L.load_cases()
    if args.limit:
        cases = cases[:args.limit]
    global USE_TTYPE
    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForQuestionAnswering.from_pretrained(args.model)
    mdl.eval()
    USE_TTYPE = int(getattr(mdl.config, "type_vocab_size", 0) or 0) > 1
    t0 = time.time()
    rows = []
    for i, q in enumerate(cases):
        best, npicked, nchunks = answer_case(q, tok, mdl)
        pred = best["text"] if best["score"] > args.min_margin else ""
        refs = L.gold_refs(q.get("answer") or "")
        em, f1 = L.em_f1(pred, refs)
        rows.append({"qid": q["question_id"], "type": q["question_type"],
                     "gold": q.get("answer"), "pred": pred,
                     "margin": best["score"], "em": em, "f1": f1,
                     "abst": bool(L.is_abstention(q["question_id"])),
                     "n_turns": npicked, "n_chunks": nchunks})
        if (i + 1) % 50 == 0:
            print("  %d/%d %.0fs" % (i + 1, len(cases), time.time() - t0),
                  flush=True)
    # per-type report
    from collections import defaultdict
    per = defaultdict(lambda: {"n": 0, "ans": 0, "em": 0, "f1": 0.0})
    for r in rows:
        d = per[r["type"]]
        d["n"] += 1
        d["ans"] += int(bool(r["pred"]))
        d["em"] += r["em"]
        d["f1"] += r["f1"]
    N = len(rows)
    for t, d in sorted(per.items()):
        print("%-26s n=%-3d cov=%-3d EM=%.4f F1=%.4f"
              % (t, d["n"], d["ans"], d["em"] / d["n"], d["f1"] / d["n"]))
    print("ALL n=%d cov=%d EM=%.4f F1=%.4f"
          % (N, sum(d["ans"] for d in per.values()),
             sum(d["em"] for d in per.values()) / N,
             sum(d["f1"] for d in per.values()) / N))
    # composed with the pipeline baseline: reader only where the pipeline had
    # no answer at all
    if args.baseline:
        base = {r["qid"]: r for r in json.load(open(args.baseline))["rows"]}
        comp = []
        for r in rows:
            b = base.get(r["qid"])
            if not b:
                continue
            use = r["pred"] if (not b["pred"] and r["pred"]) else b["pred"]
            refs = L.gold_refs(b["gold"] or "")
            em, f1 = L.em_f1(use, refs)
            comp.append((r["type"], em, f1, bool(b["pred"]), bool(r["pred"])))
        n = len(comp)
        print("COMPOSED (reader fills pipeline no-answer) n=%d EM=%.4f F1=%.4f"
              % (n, sum(c[1] for c in comp) / n, sum(c[2] for c in comp) / n))
        for t in sorted({c[0] for c in comp}):
            sub = [c for c in comp if c[0] == t]
            print("  %-24s n=%-3d EM=%.4f F1=%.4f"
                  % (t, len(sub), sum(c[1] for c in sub) / len(sub),
                     sum(c[2] for c in sub) / len(sub)))
    json.dump(rows, open(args.out, "w"), indent=1)
    print("wrote", args.out, "in %.0fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
