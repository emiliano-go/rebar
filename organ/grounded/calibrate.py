"""Fit the grounded chooser with explicit train/calibration/holdout splits.

The synthetic topic families are disjoint (DEV=train, CALIB=calibration,
TEST=holdout), so threshold/conflict-margin selection never sees the fit rows
or the holdout. The Bible measurement is never loaded here.

    python -m organ.grounded.calibrate [--n 400]
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from organ.grounded import neural, web_examples
from organ.grounded.choose import (
    AGREED,
    VERIFIER,
    far_ahead,
    features,
    probability,
    select_candidates,
)
from organ.grounded.examples import make
from organ.grounded.policy import (
    DEFAULT_CONFLICT_MARGIN,
    DEFAULT_CONFLICT_MATCH,
    write_policy,
)
from organ.grounded.quote import spans


def _hash_examples(examples) -> str:
    rows = [[q, list(docs), list(gold)] for q, docs, gold in examples]
    raw = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_examples(path: Path) -> list:
    """Read external open QA rows: {question, context|documents, gold|answers}."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        question = str(rec.get("question") or "").strip()
        docs = rec.get("documents")
        if docs is None and rec.get("context") is not None:
            docs = [rec["context"]]
        gold = rec.get("gold", rec.get("answers", []))
        if isinstance(gold, str):
            gold = [gold]
        if question and docs:
            out.append((question, [str(d) for d in docs], [str(g) for g in gold]))
    return out


def table(examples, reader, ranker, verifier):
    out = []
    for question, docs, gold in examples:
        pool = spans(docs)
        sentences = [docs[s.src][s.start:s.start + s.length] for s in pool]
        stated = [float(x) for x in verifier(question, sentences)]
        rows = features(question, docs, pool, reader, ranker,
                        verifier_scores=stated)
        out.append((question, rows, stated,
                    [any(str(g) in s for g in gold if str(g)) for s in sentences], sentences))
    return out


def fit(data, steps=4000, rate=0.3, ridge=1e-3):
    flat = [(r, y) for _, rows, _, labels, _ in data
            for r, y in zip(rows, labels)]
    w = [0.0] * len(flat[0][0])
    for _ in range(steps):
        g = [ridge * v for v in w]
        for row, y in flat:
            d = (probability(row, w) - y) / len(flat)
            g = [a + d * x for a, x in zip(g, row)]
        w = [a - rate * b for a, b in zip(w, g)]
    return w


def score(data, weights, threshold, conflict_margin=DEFAULT_CONFLICT_MARGIN,
          conflict_match=DEFAULT_CONFLICT_MATCH):
    right = wrong = declined = missed = answerable = unanswerable = 0
    policy = {"weights": weights, "threshold": threshold,
              "conflict_margin": conflict_margin,
              "conflict_match": conflict_match}
    for question, rows, stated, labels, sentences in data:
        picks, _ = select_candidates(
            question, rows, sentences, policy, verifier_scores=stated)
        if any(labels):
            answerable += 1
            right += bool(picks) and all(labels[i] for i in picks)
            missed += not picks
            wrong += bool(picks) and not all(labels[i] for i in picks)
        else:
            unanswerable += 1
            declined += not picks
    return {"answerable": answerable, "right": right, "wrong_quote": wrong,
            "wrongly_declined": missed, "unanswerable": unanswerable,
            "declined": declined}


def legacy_score(data, weights, threshold, verify):
    """Historical AND-gate score used only to record an A/B comparison."""
    right = wrong = declined = missed = answerable = unanswerable = 0
    for _, rows, stated, labels, _ in data:
        old_rows = [r[:4] for r in rows]
        ps = sorted(((probability(r, weights), i)
                     for i, r in enumerate(old_rows)), reverse=True)
        best = [(p, i) for p, i in ps[:2] if p >= threshold]
        if len(best) == 2 and best[1][0] < best[0][0] - 0.15:
            best = best[:1]
        picks = [i for _, i in best if stated[i] >= verify]
        if not picks:
            top = far_ahead(old_rows)
            if top is not None and stated[top] >= AGREED:
                picks = [top]
        if any(labels):
            answerable += 1
            right += bool(picks) and all(labels[i] for i in picks)
            missed += not picks
            wrong += bool(picks) and not all(labels[i] for i in picks)
        else:
            unanswerable += 1
            declined += not picks
    return {"answerable": answerable, "right": right, "wrong_quote": wrong,
            "wrongly_declined": missed, "unanswerable": unanswerable,
            "declined": declined}


def worth(s):
    return s["right"] + s["declined"] - 2 * s["wrong_quote"]


def _legacy_rows(data):
    return [(question, [row[:4] for row in rows], stated, labels, sentences)
            for question, rows, stated, labels, sentences in data]


def _legacy_baseline(train, cal, hold, steps):
    """Refit the retired 4-feature AND gate on current splits for A/B only."""
    train4, cal4, hold4 = (_legacy_rows(part) for part in (train, cal, hold))
    old_weights = fit(train4, steps=steps)
    old_threshold = max(
        (i / 100 for i in range(10, 96)),
        key=lambda t: worth(legacy_score(cal4, old_weights, t, float("-inf"))))
    old_verify = max(
        (i / 4 for i in range(-32, 33)),
        key=lambda v: worth(legacy_score(cal4, old_weights, old_threshold, v)))
    hold_old = legacy_score(hold4, old_weights, old_threshold, old_verify)
    return {
        "method": (
            "legacy AND-gate baseline refit on current train rows; threshold "
            "and verify selected on current calibration rows"),
        "weights_count": 4,
        "threshold": old_threshold,
        "verify": old_verify,
        "calibration": legacy_score(cal4, old_weights, old_threshold, old_verify),
        "holdout": hold_old,
        "holdout_worth": worth(hold_old),
    }


def _commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def main() -> None:
    os.environ.setdefault("RAYON_NUM_THREADS", "8")
    from model.rust_encoder import MODELS, Ranker, Reader

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--extra-calib", type=Path, default=None,
                    help="JSONL open QA rows mixed into calibration only")
    ap.add_argument("--extra-train", type=Path, default=None,
                    help="JSONL open QA rows mixed into train only")
    ap.add_argument("--web", type=Path,
                    help="eval/web_find/results: add find-dev to fit and report find-test")
    ap.add_argument("--out", type=Path, default=None,
                    help="artifact directory (default organ/grounded/artifacts/v1)")
    a = ap.parse_args()

    n_train = a.n
    n_cal = max(100, a.n // 2)
    n_hold = a.n
    train_examples = make("dev", n_train, a.seed)
    cal_examples = make("calib", n_cal, a.seed + 1000)
    hold_examples = make("test", n_hold, a.seed + 2000)

    reader = Reader(MODELS / "reader")
    ranker = Ranker(MODELS / "ranker")
    verifier = Ranker(VERIFIER)

    extra_train_examples = load_examples(a.extra_train) if a.extra_train else []
    extra_cal_examples = load_examples(a.extra_calib) if a.extra_calib else []
    extra_sources = {}
    for split, path, rows in (("train", a.extra_train, extra_train_examples),
                              ("calibration", a.extra_calib, extra_cal_examples)):
        if path is not None:
            extra_sources[split] = {
                "path": str(path),
                "n": len(rows),
                "file_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                "examples_sha256": _hash_examples(rows),
            }
    train_examples = list(train_examples) + extra_train_examples
    cal_examples = list(cal_examples) + extra_cal_examples
    train = table(train_examples, reader, ranker, verifier)
    cal = table(cal_examples, reader, ranker, verifier)
    hold = table(hold_examples, reader, ranker, verifier)

    web_info = None
    web_hold = []
    if a.web:
        web_fit_examples = web_examples.make(a.web / "find-dev.jsonl")
        web_hold_examples = web_examples.make(a.web / "find-test.jsonl")
        web_fit = table(web_fit_examples, reader, ranker, verifier)
        web_hold = table(web_hold_examples, reader, ranker, verifier)
        repeats = max(1, n_train // (2 * len(web_fit))) if web_fit else 0
        if web_fit:
            train = train + web_fit * repeats
        web_info = {
            "fit_n": len(web_fit_examples),
            "fit_sha256": _hash_examples(web_fit_examples),
            "fit_repeats": repeats,
            "holdout_n": len(web_hold_examples),
            "holdout_sha256": _hash_examples(web_hold_examples),
        }

    weights = fit(train, steps=a.steps)
    threshold = max(
        (i / 100 for i in range(10, 96)),
        key=lambda t: worth(score(cal, weights, t)))
    conflict_margin = max(
        (i / 100 for i in range(2, 61)),
        key=lambda m: worth(score(cal, weights, threshold, m)))
    conflict_match = max(
        (i / 20 for i in range(1, 20)),
        key=lambda m: worth(score(cal, weights, threshold, conflict_margin, m)))
    cal_metrics = score(cal, weights, threshold, conflict_margin, conflict_match)
    hold_metrics = score(hold, weights, threshold, conflict_margin, conflict_match)
    if web_info is not None:
        web_info["holdout"] = score(
            web_hold, weights, threshold, conflict_margin, conflict_match)
    legacy_ab = _legacy_baseline(train, cal, hold, a.steps)

    provenance = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": _commit(),
        "generator": "organ.grounded.examples:make",
        "split_policy": (
            "disjoint synthetic topic families: DEV=train, CALIB=calibration, "
            "TEST=holdout; threshold and conflict margin selected on calibration only"
            + ("; extra open JSONL rows stay in their declared split" if extra_sources else "")),
        "split": {
            "train": {"n": len(train_examples), "sha256": _hash_examples(train_examples),
                      "topics": "DEV"},
            "calibration": {"n": len(cal_examples), "sha256": _hash_examples(cal_examples),
                            "topics": "CALIB"},
            "holdout": {"n": len(hold_examples), "sha256": _hash_examples(hold_examples),
                        "topics": "TEST"},
        },
        "threshold_split": "calibration",
        "conflict_margin_split": "calibration",
        "conflict_match_split": "calibration",
        "metrics": {"calibration": cal_metrics, "holdout": hold_metrics},
        "legacy_ab": legacy_ab,
        "neural_artifacts": neural.model_manifest(),
        "caveat": (
            "Synthetic holdout validates split/calibration hygiene only; it is "
            "not evidence of performance on real corpora."),
    }
    if web_info is not None:
        provenance["web"] = web_info
    if extra_sources:
        provenance["extra_data"] = extra_sources

    manifest_path = write_policy(
        weights, threshold, provenance, out_dir=a.out,
        conflict_margin=conflict_margin, conflict_match=conflict_match)
    print("manifest", manifest_path)
    print("threshold", threshold, "conflict_margin", conflict_margin,
          "conflict_match", conflict_match)
    print("calibration", cal_metrics)
    print("holdout", hold_metrics)
    print("legacy A/B holdout", legacy_ab["holdout"])


if __name__ == "__main__":
    main()
