"""Measure the span reader on the synthetic splits and on LME held-out rows.

Nothing here trains, tunes a threshold, or looks at LME during any fitting
step: thresholds come from the calibration artifact written by
train_span_reader.py on synthetic rows, and LME rows are read once, in this
script, as measurement only.

Reported together, never alone: candidate recall (the ceiling the head cannot
exceed), top-1 exact without abstention (the head's own number), coverage and
precision at the calibrated threshold (what a caller actually gets), start
accuracy (did it point at the right occurrence), and per-example cost.

    python3 training/eval_span_reader.py \
        --head /data/agent-work/span_reader_artifacts/head.npz \
        --calib /data/agent-work/span_reader_artifacts/head_calib.npz
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(ROOT, "model"), os.path.join(ROOT, "organ")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import span_data  # noqa: E402
import span_features  # noqa: E402
import span_reader as SR  # noqa: E402

EVAL_SPLITS = ("id", "heldout_template", "heldout_entity", "heldout_value")


def _reading_metrics(records):
    """Aggregate one split's per-row records into the reported numbers."""
    n = len(records)
    if not n:
        return {"n": 0}
    recall = np.mean([r["gold_in_candidates"] for r in records])
    top1 = np.mean([r["top1_exact"] for r in records])
    answered = [r for r in records if not r["abstained"]]
    cov = len(answered) / n
    prec = float(np.mean([r["answered_exact"] for r in answered])) if answered else None
    start = float(np.mean([r["start_ok"] for r in answered])) if answered else None
    contains = (float(np.mean([r["gold_in_pred"] for r in answered]))
                if answered else None)
    answerable = [r for r in records if r["gold_in_candidates"]]
    cov_answerable = (sum(not r["abstained"] for r in answerable) / len(answerable)
                      if answerable else None)
    return {
        "n": n,
        "candidate_recall": float(recall),
        "top1_exact": float(top1),
        "coverage": cov,
        "precision": prec,
        "start_accuracy": start,
        "gold_in_prediction": contains,
        "coverage_when_answerable": cov_answerable,
        "oracle_exact_at_recall": float(
            np.mean([r["top1_exact"] for r in answerable])) if answerable else None,
    }


def _row_record(reading, gold_text, gold_start, top1_text):
    """One row's outcomes. `top1_exact` is the ranking oracle, before
    abstention: conflating it with coverage would make a well-ranked but
    cautious reader look identical to a lost one."""
    gold = SR.normalize(gold_text)
    answered = not reading.abstained and reading.span is not None
    pred = SR.normalize(reading.span.text) if answered else ""
    return {
        "top1_exact": SR.normalize(top1_text) == gold,
        "abstained": bool(reading.abstained),
        "answered_exact": bool(answered and pred == gold),
        "start_ok": bool(answered and gold_start is not None
                         and reading.span.start == gold_start),
        "gold_in_pred": bool(answered and (gold in pred or pred in gold)),
        "confidence": reading.confidence,
        "n_candidates": reading.candidates,
    }


def _score_one(reader, query, evidence, enc):
    spans = SR.candidates(query, evidence, reader.max_tokens,
                          reader.max_candidates)
    if not spans:
        X0 = np.zeros((0, SR.head_input_dim(int(reader.head["d"]))),
                      np.float32)
        s0 = np.zeros(0, np.float32)
        return reader.decide(evidence, spans, X0, s0), spans, X0, s0
    X = SR.featurize(query, evidence, spans, enc["hidden"], enc["byte_lp"],
                     enc["q_slice"], enc["ev_start"])
    scores = SR.head_forward(reader.head, X)
    return reader.decide(evidence, spans, X, scores), spans, X, scores


def eval_synthetic(model, reader, split, n, seed):
    """One split of the synthetic corpus, with cost and candidate recall."""
    records = []
    t_cpu = 0.0
    t_gpu = 0.0
    baseline_hits = 0
    for row in span_data.corpus(split, n, seed):
        t0 = time.perf_counter()
        enc = span_features.encode(model, row["query"], row["evidence"])
        t_gpu += time.perf_counter() - t0
        t0 = time.perf_counter()
        reading, spans, X, scores = _score_one(
            reader, row["query"], enc["evidence"], enc)
        t_cpu += time.perf_counter() - t0
        gold_at = (row["gold_start"] if not enc["truncated"]
                   else enc["evidence"].find(row["gold_text"]))
        top1_text = spans[int(np.argmax(scores))].text if spans else ""
        rec = _row_record(reading, row["gold_text"], gold_at, top1_text)
        rec["gold_in_candidates"] = any(
            SR.normalize(sp.text) == SR.normalize(row["gold_text"])
            for sp in spans)
        if spans:
            # Ablation: rank by the trunk's own byte likelihood alone. This is
            # the "no head" baseline the head has to beat to be worth its cost.
            i_lp = (SR.N_HIDDEN_PARTS * int(reader.head["d"])
                    + SR.SCALARS.index("mean_byte_lp"))
            base = int(np.argmax(X[:, i_lp]))
            baseline_hits += SR.normalize(spans[base].text) == SR.normalize(
                row["gold_text"])
        records.append(rec)
    out = _reading_metrics(records)
    out["top1_exact_byte_likelihood_baseline"] = baseline_hits / max(1, n)
    out["gpu_seconds_per_row"] = t_gpu / max(1, n)
    out["cpu_seconds_per_row"] = t_cpu / max(1, n)
    return out


def _lme_evidence(row, query, budget=1800):
    """Lexical evidence selection from a haystack, preserving session order.

    Sentences are ranked by how many query content terms they carry and kept
    until the budget is full. This is retrieval, not reading, and the report
    says so: the reader is measured on what the retriever handed it, and a
    gold answer missing from the evidence is counted as missing rather than
    silently dropped.
    """
    qterms = set(SR.content_terms(query))
    pieces = []
    for sess in row.get("haystack_sessions", []):
        for turn in sess:
            content = (turn.get("content") or "").strip()
            if not content:
                continue
            for sent in content.replace("\n", " ").split(". "):
                sent = sent.strip()
                if sent:
                    pieces.append(sent + ".")
    scored = []
    for i, sent in enumerate(pieces):
        low = sent.lower()
        hit = sum(1 for t in qterms if t in low)
        scored.append((hit, -i, i))
    scored.sort(reverse=True)
    keep = set()
    used = 0
    for _hit, _neg, i in scored:
        extra = len(pieces[i]) + 1
        if used + extra > budget:
            continue
        keep.add(i)
        used += extra
    return " ".join(pieces[i] for i in sorted(keep))


def eval_lme(model, reader, path, budget=1800, limit=None):
    """Held-out LME rows, measurement only, never fed to any fitting step."""
    with open(path) as f:
        data = json.load(f)
    records = []
    gold_missing = 0
    n = 0
    for row in data:
        qid = str(row["question_id"])
        if int(hashlib.sha1(qid.encode()).hexdigest(), 16) % 5 != 0:
            continue                     # deterministic 20% held-out slice
        if limit is not None and n >= limit:
            break
        n += 1
        query = row["question"]
        evidence = _lme_evidence(row, query, budget)
        enc = span_features.encode(model, query, evidence)
        reading, spans, X, scores = _score_one(
            reader, query, enc["evidence"], enc)
        gold = row.get("answer")
        if isinstance(gold, list):
            gold = gold[0] if gold else ""
        gold = "" if gold is None else str(gold)
        low_ev = enc["evidence"].lower()
        gold_at = enc["evidence"].find(gold)
        if gold_at < 0:
            gold_at = low_ev.find(gold.lower())
        if gold_at < 0:
            gold_missing += 1
        top1_text = spans[int(np.argmax(scores))].text if spans else ""
        rec = _row_record(reading, gold,
                          gold_at if gold_at >= 0 else None, top1_text)
        rec["gold_in_candidates"] = any(
            SR.normalize(sp.text) == SR.normalize(gold) for sp in spans)
        records.append(rec)
    out = _reading_metrics(records)
    out["gold_missing_from_evidence"] = gold_missing
    out["evidence_budget"] = budget
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="/data/ornith-byte/reason_arm8w2048.pt")
    ap.add_argument("--artifacts",
                    default="/data/agent-work/span_reader_artifacts")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--target", type=float, default=0.8)
    ap.add_argument("--lme", default="/data/longmemeval/data/longmemeval_oracle.json")
    ap.add_argument("--lme-limit", type=int, default=None)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    model = span_features.load_trunk(args.ckpt, args.device)
    report = {"target_precision": args.target, "splits": {}, "variants": {}}
    for name in ("head", "head_scalars"):
        hp = os.path.join(args.artifacts, name + ".npz")
        cp = os.path.join(args.artifacts, name + "_calib.npz")
        if not os.path.exists(hp) or not os.path.exists(cp):
            continue
        head = SR.head_load(hp)
        calib = SR.Calibrator.load(cp)
        threshold = calib.threshold_for(args.target)
        reader = SR.NumpySpanReader(head, calib, threshold,
                                    zero_hidden=(name == "head_scalars"))
        out = {"threshold": threshold,
               "head_params": SR.head_params_count(head),
               "trunk_params": sum(p.numel() for p in model.parameters()),
               "splits": {}}
        # Head-only CPU cost, isolated from candidate generation: this is the
        # number a Rust port has to reproduce, and the per-row figure above is
        # dominated by Python span enumeration rather than by the head.
        probe = np.random.RandomState(0).randn(
            120, SR.head_input_dim(int(head["d"]))).astype(np.float32)
        t0 = time.perf_counter()
        for _ in range(200):
            SR.head_forward(head, probe)
        out["head_ms_per_120_candidates"] = (
            (time.perf_counter() - t0) / 200 * 1000.0)
        for split in EVAL_SPLITS:
            out["splits"][split] = eval_synthetic(
                model, reader, split, args.n, args.seed)
            print("%-9s %-17s cov %.3f prec %s top1 %.3f recall %.3f"
                  % (name, split, out["splits"][split]["coverage"],
                     _fmt(out["splits"][split]["precision"]),
                     out["splits"][split]["top1_exact"],
                     out["splits"][split]["candidate_recall"]))
        if args.lme and os.path.exists(args.lme):
            out["lme_heldout"] = eval_lme(model, reader, args.lme,
                                          limit=args.lme_limit)
            print("%-9s %-17s cov %.3f prec %s top1 %.3f recall %.3f"
                  % (name, "lme-heldout", out["lme_heldout"]["coverage"],
                     _fmt(out["lme_heldout"]["precision"]),
                     out["lme_heldout"]["top1_exact"],
                     out["lme_heldout"]["candidate_recall"]))
        report["variants"][name] = out
    path = args.out or os.path.join(args.artifacts, "eval.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", path)
    return 0


def _fmt(v):
    return "-" if v is None else "%.3f" % v


if __name__ == "__main__":
    sys.exit(main())
