#!/usr/bin/env python3
"""Train/evaluate the small vision heads on cached frozen-encoder features.

Reads the ``.npz`` feature cache written by ``vision_features.py`` and writes
``results/vision_head.json`` plus a markdown table.  Every head is trained on
the open dataset's own train/dev split and evaluated on its held-out split;
nothing here looks at a benchmark answer to build a feature.

    REBAR_VISION_MODEL=/path/to/vision-encoder \
        python bench/multibench/run_vision_head.py

Set ``REBAR_VISION_HEAD=python`` to exercise the NumPy fallback instead of
the Rust organ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from organ.visual_head import (
    CCAlignment,
    CrossAttentionHead,
    VisionProbe,
    concept_scores,
    resolve_backend,
    retrieval_metrics,
    similarity,
    top1,
    top5,
)

CACHE = Path(os.environ.get("VISION_HEAD_CACHE", "/data/agent-work/tmp/vision-head-cache"))
RESULTS = Path(__file__).resolve().parent / "results"

TEMPLATES = (
    "This is a photo of {}.",
    "A photo of {}.",
    "A picture of {}.",
    "An image of {}.",
    "{}.",
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def load(name: str) -> Dict[str, np.ndarray]:
    path = CACHE / f"{name}.npz"
    if not path.is_file():
        raise SystemExit(f"missing feature cache {path}; run vision_features.py first")
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def text_features(key: str, texts: Sequence[str]) -> np.ndarray:
    """SigLIP2 text embeddings, cached by key so reruns skip the encoder."""
    path = CACHE / f"text_{key}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=True) as z:
            if list(z["texts"]) == list(texts):
                return z["x"]
    from bench.multibench.vision_features import encode_texts

    x = encode_texts(list(texts))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=x, texts=np.asarray(list(texts)))
    return x


def prompt_bank(names: Sequence[str], descriptions: Optional[Dict[str, str]] = None) -> np.ndarray:
    descriptions = descriptions or {}
    prompts = [t.format(descriptions.get(n, n)) for t in TEMPLATES for n in names]
    digest = hashlib.sha1("\x1f".join(names).encode("utf-8")).hexdigest()[:12]
    emb = text_features("prompt_" + digest, prompts)
    emb = emb.reshape(len(TEMPLATES), len(names), -1).mean(0)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)


def _norm_answer(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s%]+", "", s)
    return s.strip()


def vqa_accuracy(pred: str, answers: Sequence[str]) -> float:
    """Official VQAv2 average-over-annotators accuracy."""
    p = _norm_answer(pred)
    ans = [_norm_answer(a) for a in answers]
    if not ans:
        return 0.0
    total = 0.0
    for i in range(len(ans)):
        others = ans[:i] + ans[i + 1:]
        matches = sum(1 for a in others if a == p)
        total += min(matches / 3.0, 1.0)
    return total / len(ans)


def _timed(fn, *a, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    return out, (time.perf_counter() - t0) * 1000.0


def _predict_latency(probe_or_head, predict_fn, n: int) -> float:
    t0 = time.perf_counter()
    predict_fn()
    return round((time.perf_counter() - t0) * 1000.0 / max(1, n), 3)


def _probe(kind: str, dim: int, classes: int, **kw) -> VisionTask:
    return VisionTask(kind=kind, dim=dim, classes=classes, kw=kw)


class VisionTask:
    """One probe fit + its bookkeeping."""

    def __init__(self, kind: str, dim: int, classes: int, kw: Dict[str, Any]):
        self.kind, self.dim, self.classes, self.kw = kind, dim, classes, kw
        self.probe: Optional[VisionProbe] = None
        self.fit_ms = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> "VisionTask":
        self.probe = VisionProbe(self.dim, self.classes, self.kind, **self.kw)
        _, self.fit_ms = _timed(self.probe.fit, x, y)
        self.fit_ms = round(self.fit_ms, 2)
        return self

    def record(self, x_eval: np.ndarray, y_eval: np.ndarray, latency_n: Optional[int] = None) -> Dict[str, Any]:
        probs = self.probe.predict(x_eval)
        n = latency_n or len(x_eval)
        t0 = time.perf_counter()
        self.probe.predict(x_eval[:n])
        lat = (time.perf_counter() - t0) * 1000.0 / max(1, n)
        out = {
            "backend": self.probe.backend,
            "top1": top1(probs, y_eval),
            "params": int(self.probe.param_len()),
            "param_kb": round(self.probe.param_len() * 4 / 1024.0, 1),
            "fit_ms": self.fit_ms,
            "predict_ms_per_item": round(lat, 3),
        }
        if self.classes > 5:
            out["top5"] = top5(probs, y_eval)
        return out


# ---------------------------------------------------------------------------
# image classification + retrieval
# ---------------------------------------------------------------------------
def bench_classification(name: str, data: Dict[str, np.ndarray], split: Tuple[str, str],
                         descriptions: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    tr, te = split
    x_tr, y_tr = data[f"{tr}_x"], data[f"{tr}_y"]
    x_te, y_te = data[f"{te}_x"], data[f"{te}_y"]
    names = [str(v) for v in data["label_names"]]
    bank = prompt_bank(names, descriptions)

    zero = similarity(x_te, bank)
    zero_top1 = round(float((zero.argmax(1) == y_te).mean()), 4)
    before_ret = retrieval_metrics(similarity(x_te, bank), y_te)

    # Learned image->text CCA alignment for retrieval. The shrinkage is
    # chosen on a held-out slice of the train split, never on the eval split.
    rng = np.random.default_rng(0)
    order = rng.permutation(len(x_tr))
    cut = max(1, len(x_tr) // 5)
    hold, rest = order[:cut], order[cut:]
    best_lam, best_r1 = 1e-2, -1.0
    for lam_v in (1e-3, 1e-2, 1e-1, 1.0):
        a = CCAlignment(x_tr.shape[1], bank.shape[1], shrinkage=lam_v)
        a.fit(x_tr[rest], bank[y_tr][rest])
        r1 = retrieval_metrics(a.score(x_tr[hold], bank), y_tr[hold])["r@1"]
        if r1 > best_r1:
            best_lam, best_r1 = lam_v, r1
    align = CCAlignment(x_tr.shape[1], bank.shape[1], shrinkage=best_lam)
    _, cca_fit_ms = _timed(align.fit, x_tr, bank[y_tr])
    t0 = time.perf_counter()
    align.score(x_te, bank)
    cca_pred_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(x_te))
    after_ret = retrieval_metrics(align.score(x_te, bank), y_te)

    linear = _probe("linear", x_tr.shape[1], len(names), l2=1e-3).fit(x_tr, y_tr)
    mlp = _probe("mlp", x_tr.shape[1], len(names), hidden=256, epochs=30,
                 lr=0.003, seed=0).fit(x_tr, y_tr)
    return {
        "dataset": name,
        "n_train": int(len(x_tr)), "n_eval": int(len(x_te)), "classes": len(names),
        "zero_shot_top1": zero_top1,
        "linear_probe": linear.record(x_te, y_te),
        "mlp_probe": mlp.record(x_te, y_te),
        "retrieval_before": before_ret,
        "retrieval_after_learned_projection": after_ret,
        "projection_shrinkage": best_lam,
        "projection_backend": align.backend,
        "projection_params": int(align.param_len()),
        "projection_kb": round(align.param_len() * 4 / 1024.0, 1),
        "projection_fit_ms": round(cca_fit_ms, 2),
        "projection_predict_ms_per_item": round(cca_pred_ms, 3),
    }


# ---------------------------------------------------------------------------
# POPE: object presence with a multi-concept bank
# ---------------------------------------------------------------------------
_OBJ_RE = re.compile(r"\b(?:a|an|the)\s+(.+?)\s+(?:in|on)\s+the image", re.I)


def _pope_object(question: str) -> str:
    m = _OBJ_RE.search(question or "")
    if m:
        return m.group(1).strip()
    return " ".join(w for w in re.findall(r"[A-Za-z]+", question or "")
                     if w.lower() not in ("is", "there", "the", "image", "in", "on", "a", "an"))


def _bank_features(scores: np.ndarray, asked: np.ndarray) -> np.ndarray:
    """Query-conditioned summary of a concept-bank score matrix.

    The raw bank has one column per concept, so which column answers the
    question changes per row and a fixed linear head cannot see it. These
    seven statistics are row-local: the asked concept's score, the bank's
    best/2nd/3rd scores, the asked concept's rank, its margin over the best
    and how many concepts are confidently present.
    """
    n = len(scores)
    presence = scores[np.arange(n), asked]
    part = np.partition(scores, -3, axis=1)
    top1, top2, top3 = part[:, -1], part[:, -2], part[:, -3]
    rank = (scores > presence[:, None]).sum(1) / max(1, scores.shape[1])
    return np.stack([
        presence, top1, top2, top3, rank, presence - top1,
        (scores > 0.1).sum(1).astype(np.float32),
    ], axis=1).astype(np.float32)


def _cv_lambda(x: np.ndarray, y: np.ndarray, candidates: Sequence[float],
               folds: int = 3, seed: int = 0) -> float:
    """Pick a ridge penalty by cross-validation on the train split only."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    best_lam, best_acc = float(candidates[0]), -1.0
    for lam in candidates:
        accs = []
        for f in range(folds):
            hold = idx[f::folds]
            rest = np.setdiff1d(idx, hold)
            if len(np.unique(y[rest])) < 2:
                continue
            p = VisionProbe(x.shape[1], 2, "linear", l2=float(lam)).fit(x[rest], y[rest])
            accs.append(float((p.predict(x[hold]).argmax(1) == y[hold]).mean()))
        acc = float(np.mean(accs)) if accs else -1.0
        if acc > best_acc:
            best_lam, best_acc = float(lam), acc
    return best_lam


def bench_pope(data: Dict[str, np.ndarray], seed: int = 0) -> Dict[str, Any]:
    x, y = data["x"], data["y"].astype(np.int64)
    questions = [str(q) for q in data["questions"]]
    objects = [_pope_object(q) for q in questions]
    uniq = sorted(set(objects))
    obj_idx = np.asarray([uniq.index(o) for o in objects])
    obj_bank = text_features("pope_objects", uniq)
    scores = concept_scores(x, obj_bank)              # [N, concepts]
    presence = scores[np.arange(len(x)), obj_idx]     # the asked-about object

    yes_no = text_features("yes_no", ["yes", "no"])
    prompt_pred = similarity(x, yes_no).argmax(1)     # 0 = yes, 1 = no
    prompt_acc = round(float((prompt_pred == (1 - y)).mean()), 4)

    # Presence-only threshold 0: "yes" iff cosine is positive.
    raw_acc = round(float(((presence > 0).astype(np.int64) == y).mean()), 4)

    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng.shuffle(pos)
    rng.shuffle(neg)
    train = np.sort(np.concatenate([pos[: len(pos) // 2], neg[: len(neg) // 2]]))
    evalm = np.sort(np.concatenate([pos[len(pos) // 2:], neg[len(neg) // 2:]]))

    # Head A: query-conditioned multi-concept bank -> yes/no.
    bank_x = _bank_features(scores, obj_idx)
    bank_lam = _cv_lambda(bank_x[train], y[train], (1e-3, 1e-2, 0.1, 1.0, 10.0))
    cb = _probe("linear", bank_x.shape[1], 2, l2=bank_lam).fit(bank_x[train], y[train])
    cb_eval = cb.record(bank_x[evalm], y[evalm])
    # Head B: the asked concept's presence score alone.
    pres_x = presence.reshape(-1, 1).astype(np.float32)
    pres = _probe("linear", 1, 2, l2=1.0).fit(pres_x[train], y[train])
    pres_eval = pres.record(pres_x[evalm], y[evalm])
    # Head C: image embedding directly, penalty by CV.
    img_lam = _cv_lambda(x[train], y[train], (1e-3, 1e-2, 0.1, 1.0, 10.0))
    direct = _probe("linear", x.shape[1], 2, l2=img_lam).fit(x[train], y[train])
    direct_eval = direct.record(x[evalm], y[evalm])

    def _prf(pred, gold):
        pred, gold = np.asarray(pred), np.asarray(gold)
        tp = int(((pred == 1) & (gold == 1)).sum())
        fp = int(((pred == 1) & (gold == 0)).sum())
        fn = int(((pred == 0) & (gold == 1)).sum())
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        return {"precision": round(p, 4), "recall": round(r, 4),
                "f1": round(2 * p * r / max(1e-9, p + r), 4)}

    cb_pred = cb.probe.predict(bank_x[evalm]).argmax(1)
    return {
        "dataset": "POPE (400 balanced items: adversarial/popular/random)",
        "n": int(len(x)), "n_eval": int(len(evalm)), "concepts": len(uniq),
        "yes_rate": round(float(y.mean()), 4),
        "zero_shot_yes_no_prompt_acc": prompt_acc,
        "presence_threshold0_acc": raw_acc,
        "presence_only_head": pres_eval,
        "concept_bank_head": {**cb_eval, **_prf(cb_pred, y[evalm]),
                              "features": 7, "lambda": bank_lam},
        "direct_image_head": {**direct_eval, "lambda": img_lam},
        "concept_bank_kb": round(len(uniq) * obj_bank.shape[1] * 4 / 1024.0, 1),
    }


# ---------------------------------------------------------------------------
# VQAv2: cross-attention over patch tokens + OCR tokens
# ---------------------------------------------------------------------------
def _pool_patches(patches: np.ndarray, grid: int = 14, out: int = 7) -> np.ndarray:
    """[N, grid*grid, D] f16 -> [N, out*out, D] f32 by average pooling."""
    n, p, d = patches.shape
    if p != grid * grid:
        return patches.astype(np.float32)
    a = patches.reshape(n, out, grid // out, out, grid // out, d).astype(np.float32)
    return a.mean(axis=(2, 4)).reshape(n, out * out, d)


def bench_vqa(data: Dict[str, np.ndarray], max_ocr: int = 8, vocab_k: int = 100,
              epochs: int = 8, d: int = 32) -> Dict[str, Any]:
    q_tr = [str(v) for v in data["train_q"]]
    q_va = [str(v) for v in data["val_q"]]
    ans_tr = [json.loads(str(v)) for v in data["train_answers"]]
    ans_va = [json.loads(str(v)) for v in data["val_answers"]]
    gold_tr = [str(v) for v in data["train_gold"]]
    gold_va = [str(v) for v in data["val_gold"]]
    ocr_tr = [json.loads(str(v)) for v in data["train_ocr"]]
    ocr_va = [json.loads(str(v)) for v in data["val_ocr"]]

    # Answer vocabulary from the train split only.
    freq: Dict[str, int] = {}
    for a in gold_tr:
        k = _norm_answer(a)
        if k:
            freq[k] = freq.get(k, 0) + 1
    vocab = [k for k, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:vocab_k]]
    vindex = {v: i for i, v in enumerate(vocab)}

    qtext_tr = text_features("vqa_q_train", q_tr)
    qtext_va = text_features("vqa_q_val", q_va)
    all_ocr = sorted({_norm_answer(line) for lines in ocr_tr + ocr_va
                      for line in lines if _norm_answer(line)})
    ocr_emb = {t: e for t, e in zip(all_ocr, text_features("vqa_ocr", all_ocr))} if all_ocr else {}
    vocab_emb = text_features("vqa_answers", vocab)

    def build_tokens(patches, ocr_lines):
        pat = _pool_patches(patches)
        n, p, dim = pat.shape
        max_t = p + max_ocr
        out = np.zeros((n, max_t, dim), dtype=np.float32)
        counts = np.zeros(n, dtype=np.uint32)
        for i in range(n):
            out[i, :p] = pat[i]
            t = p
            for line in ocr_lines[i][:max_ocr]:
                e = ocr_emb.get(_norm_answer(line))
                if e is not None:
                    out[i, t] = e
                    t += 1
            counts[i] = t
        return out, counts, max_t

    tok_tr, cnt_tr, max_t = build_tokens(data["train_patches"], ocr_tr)
    tok_va, cnt_va, _ = build_tokens(data["val_patches"], ocr_va)

    keep = np.asarray([i for i, a in enumerate(gold_tr)
                       if _norm_answer(a) in vindex], dtype=np.int64)
    labels = np.asarray([vindex[_norm_answer(gold_tr[i])] for i in keep], dtype=np.uint32)

    # Baseline 1: most frequent train answer.
    majority = vocab[0]
    maj_acc = round(float(np.mean([vqa_accuracy(majority, a) for a in ans_va])), 4)
    # Baseline 2: frozen encoder image+question vs answer text.
    img_va = data["val_x"]
    scores = similarity(img_va, vocab_emb) + 0.5 * similarity(qtext_va, vocab_emb)
    zs_pred = [vocab[i] for i in scores.argmax(1)]
    zs_acc = round(float(np.mean([vqa_accuracy(p, a) for p, a in zip(zs_pred, ans_va)])), 4)

    head = CrossAttentionHead(qtext_tr.shape[1], tok_tr.shape[2], len(vocab), d=d,
                              l2=1e-4, epochs=epochs, lr=0.01, seed=0)
    _, fit_ms = _timed(head.fit, qtext_tr[keep], tok_tr[keep], cnt_tr[keep],
                       labels, max_t)
    t0 = time.perf_counter()
    probs = head.predict(qtext_va, tok_va, cnt_va, max_t)
    lat = (time.perf_counter() - t0) * 1000.0 / max(1, len(probs))
    pred_idx = probs.argmax(1)
    pred = [vocab[i] for i in pred_idx]
    head_acc = round(float(np.mean([vqa_accuracy(p, a) for p, a in zip(pred, ans_va)])), 4)
    covered = np.asarray([_norm_answer(g) in vindex for g in gold_va])
    closed = round(float(np.mean([pred_idx[i] == vindex[_norm_answer(gold_va[i])]
                                  for i in np.flatnonzero(covered)])), 4) if covered.any() else 0.0
    return {
        "dataset": "VQAv2 (train 500 / val 250 subset)",
        "n_train": int(len(q_tr)), "n_train_used": int(len(keep)),
        "n_eval": int(len(q_va)), "answer_vocab": len(vocab),
        "gold_coverage": round(float(covered.mean()), 4),
        "majority_baseline_vqa_acc": maj_acc,
        "zero_shot_alignment_vqa_acc": zs_acc,
        "cross_attention_head_vqa_acc": head_acc,
        "cross_attention_head_closed_set_acc": closed,
        "patch_tokens": int(_pool_patches(data["train_patches"][:1]).shape[1]),
        "max_memory_tokens": int(max_t),
        "backend": head.backend,
        "params": int(head.param_len()),
        "param_kb": round(head.param_len() * 4 / 1024.0, 1),
        "fit_ms": round(fit_ms, 2),
        "predict_ms_per_item": round(lat, 3),
    }


# ---------------------------------------------------------------------------
# MMBench: multiple-choice with a cross-modal pair head
# ---------------------------------------------------------------------------
def bench_mmbench(data: Dict[str, np.ndarray], seed: int = 0) -> Dict[str, Any]:
    x = data["x"]
    questions = [str(q) for q in data["questions"]]
    options = [json.loads(str(o)) for o in data["options"]]
    answers = [str(a).strip().upper() for a in data["answers"]]
    letters = "ABCD"
    keep = [i for i, a in enumerate(answers) if a in letters[: len(options[i])]]
    x = x[keep]
    questions = [questions[i] for i in keep]
    options = [options[i] for i in keep]
    answers = [answers[i] for i in keep]

    item = np.concatenate([[i] * len(o) for i, o in enumerate(options)])
    img_rows = np.repeat(x, [len(o) for o in options], axis=0)
    flat_opts = [o for oo in options for o in oo]
    opt_emb = text_features("mmbench_options", flat_opts)
    q_emb = text_features("mmbench_questions", [questions[i] for i in item])

    prod = (img_rows * opt_emb).sum(1)   # image-text alignment
    qo = (q_emb * opt_emb).sum(1)        # question-option textual fit

    def acc(score: np.ndarray, items) -> float:
        hits = []
        for i in items:
            rows = np.flatnonzero(item == i)
            hits.append(int(np.argmax(score[rows]) == letters.index(answers[i])))
        return float(np.mean(hits))

    chance = round(float(np.mean([1.0 / len(o) for o in options])), 4)
    raw_acc = round(acc(prod, range(len(x))), 4)

    # One calibration weight on the question-option term, cross-validated:
    # the alpha is chosen on one fold and scored on the other, twice.
    alphas = np.arange(-1.0, 1.51, 0.05)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    folds = [set(order[k::2].tolist()) for k in range(2)]
    fold_accs, chosen = [], []
    for k in range(2):
        tr = [i for i in range(len(x)) if i not in folds[k]]
        best = max(alphas, key=lambda a: acc(prod + a * qo, tr))
        chosen.append(round(float(best), 2))
        fold_accs.append(acc(prod + best * qo, folds[k]))
    calib_acc = round(float(np.mean(fold_accs)), 4)

    # A full pair-wise linear head over [img, opt, img*opt, img-opt] on half
    # the dev items; reported because it is the natural "trained head" and it
    # does not beat the frozen alignment at this sample size.
    pair_x = np.concatenate([img_rows, opt_emb, img_rows * opt_emb,
                            img_rows - opt_emb], axis=1).astype(np.float32)
    pair_y = np.zeros(len(pair_x), dtype=np.uint32)
    pos = 0
    for i, o in enumerate(options):
        pair_y[pos + letters.index(answers[i])] = 1
        pos += len(o)
    half = len(x) // 2
    tr_items, ev_items = set(order[:half].tolist()), set(order[half:].tolist())
    tr_rows = np.asarray([p for p in range(len(pair_x)) if item[p] in tr_items])
    ev_rows = np.asarray([p for p in range(len(pair_x)) if item[p] in ev_items])
    head = _probe("linear", pair_x.shape[1], 2, l2=10.0).fit(pair_x[tr_rows], pair_y[tr_rows])
    scores = head.probe.predict(pair_x[ev_rows])[:, 1]
    best: Dict[int, Tuple[float, int]] = {}
    for s, p in zip(scores, ev_rows):
        i = int(item[p])
        if i not in best or s > best[i][0]:
            best[i] = (float(s), int(p))
    head_acc = round(float(np.mean([
        int(best[i][1] == np.flatnonzero(item == i)[0] + letters.index(answers[i]))
        for i in ev_items])), 4)
    return {
        "dataset": "MMBench dev (image multiple-choice subset)",
        "n": int(len(x)), "n_calibration_train": half, "n_calibration_eval": len(x) - half,
        "max_options": max(len(o) for o in options),
        "chance": chance,
        "zero_shot_alignment_acc": raw_acc,
        "calibrated_alignment_cv_acc": calib_acc,
        "calibrated_alphas": chosen,
        "pair_head_eval_acc": head_acc,
        "pair_head": {**head.record(pair_x[ev_rows], pair_y[ev_rows])},
        "conclusion": "no head beats frozen alignment at n=200; reported as a negative",
    }


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "vision_head.json"))
    ap.add_argument("--only", nargs="+", default=["cifar100", "imagenette", "pope", "vqav2", "mmbench"])
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "backend": resolve_backend(),
        "encoder": "SigLIP2 base (frozen, 768-d, 196 patches @16px)",
        "feature_cache": str(CACHE),
        "notes": [
            "Subsets are fixed in vision_features.py LIMITS.",
            "GQA is not local, so it is not measured.",
            "ImageNet is represented by Imagenette-320 (10 ImageNet classes).",
            "POPE/MMBench/VQAv2 use their open HF releases; no answer text is"
            " used as an input feature, only as a training label.",
        ],
    }
    if "cifar100" in args.only:
        print("cifar100...", flush=True)
        report["cifar100"] = bench_classification(
            "CIFAR-100", load("cifar100"), ("train", "test"))
    if "imagenette" in args.only:
        print("imagenette...", flush=True)
        report["imagenette"] = bench_classification(
            "ImageNet subset: Imagenette-320 (10 classes)", load("imagenette"),
            ("train", "val"))
    if "pope" in args.only:
        print("pope...", flush=True)
        report["pope"] = bench_pope(load("pope"))
    if "vqav2" in args.only:
        print("vqav2...", flush=True)
        report["vqav2"] = bench_vqa(load("vqav2"))
    if "mmbench" in args.only:
        print("mmbench...", flush=True)
        report["mmbench"] = bench_mmbench(load("mmbench"))
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    md = Path(args.out).with_suffix(".md")
    md.write_text(render_markdown(report))
    print(json.dumps(report, indent=2))


def _pct(v: Any) -> str:
    return "-" if v is None else f"{100 * float(v):.1f}%"


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Vision heads over frozen SigLIP2 features",
        "",
        f"Generated {report.get('generated')} · backend `{report.get('backend')}` · "
        f"encoder: {report.get('encoder')}",
        "",
        "Every head is trained on an open dataset's own train/dev split and scored on "
        "its held-out split. The encoder is frozen; no benchmark answer is an input "
        "feature.",
        "",
        "## Before / after",
        "",
        "| Benchmark | Before | After (head) | Delta |",
        "|---|---:|---:|---:|",
    ]
    c = report.get("cifar100")
    if c:
        lines.append(
            f"| CIFAR-100 top-1 ({c['n_train']} train / {c['n_eval']} test) | "
            f"{_pct(c['zero_shot_top1'])} zero-shot | "
            f"{_pct(c['linear_probe']['top1'])} linear / {_pct(c['mlp_probe']['top1'])} MLP | "
            f"+{100 * (c['linear_probe']['top1'] - c['zero_shot_top1']):.1f} / "
            f"+{100 * (c['mlp_probe']['top1'] - c['zero_shot_top1']):.1f} pts |")
        lines.append(
            f"| CIFAR-100 image→text retrieval R@1 | "
            f"{_pct(c['retrieval_before']['r@1'])} | "
            f"{_pct(c['retrieval_after_learned_projection']['r@1'])} CCA | "
            f"+{100 * (c['retrieval_after_learned_projection']['r@1'] - c['retrieval_before']['r@1']):.1f} pts |")
    m = report.get("imagenette")
    if m:
        lines.append(
            f"| ImageNet subset (Imagenette-320) top-1 | {_pct(m['zero_shot_top1'])} zero-shot | "
            f"{_pct(m['linear_probe']['top1'])} linear / {_pct(m['mlp_probe']['top1'])} MLP | "
            "saturated |")
    p = report.get("pope")
    if p:
        lines.append(
            f"| POPE accuracy (400 items) | {_pct(p['zero_shot_yes_no_prompt_acc'])} yes/no prompt | "
            f"{_pct(p['concept_bank_head']['top1'])} concept bank + head | "
            f"+{100 * (p['concept_bank_head']['top1'] - p['zero_shot_yes_no_prompt_acc']):.1f} pts |")
    v = report.get("vqav2")
    if v:
        lines.append(
            f"| VQAv2 accuracy ({v['n_eval']} val) | {_pct(v['majority_baseline_vqa_acc'])} majority / "
            f"{_pct(v['zero_shot_alignment_vqa_acc'])} frozen alignment | "
            f"{_pct(v['cross_attention_head_vqa_acc'])} cross-attention | "
            f"+{100 * (v['cross_attention_head_vqa_acc'] - v['majority_baseline_vqa_acc']):.1f} pts vs majority |")
    b = report.get("mmbench")
    if b:
        lines.append(
            f"| MMBench dev accuracy ({b['n']} items, chance {_pct(b['chance'])}) | "
            f"{_pct(b['zero_shot_alignment_acc'])} frozen alignment | "
            f"{_pct(b['calibrated_alignment_cv_acc'])} calibrated / {_pct(b['pair_head_eval_acc'])} pair head | "
            "no gain (negative) |")
    lines += [
        "",
        "## Head size and latency",
        "",
        "| Head | Params | Size | Fit | Predict |",
        "|---|---:|---:|---:|---:|",
    ]
    if c:
        for key, label in (("linear_probe", "CIFAR linear"), ("mlp_probe", "CIFAR MLP")):
            h = c[key]
            lines.append(f"| {label} | {h['params']:,} | {h['param_kb']:.1f} KB | "
                         f"{h['fit_ms']:.0f} ms | {h['predict_ms_per_item']:.3f} ms/item |")
        lines.append(f"| CIFAR CCA alignment | {c['projection_params']:,} | "
                     f"{c['projection_kb']:.1f} KB | {c['projection_fit_ms']:.0f} ms | "
                     f"{c['projection_predict_ms_per_item']:.3f} ms/item |")
    if p:
        h = p["concept_bank_head"]
        lines.append(f"| POPE concept-bank head | {h['params']:,} | {h['param_kb']:.1f} KB | "
                     f"{h['fit_ms']:.2f} ms | {h['predict_ms_per_item']:.3f} ms/item |")
    if v:
        lines.append(f"| VQAv2 cross-attention | {v['params']:,} | {v['param_kb']:.1f} KB | "
                     f"{v['fit_ms']:.0f} ms | {v['predict_ms_per_item']:.3f} ms/item |")
    if b:
        h = b["pair_head"]
        lines.append(f"| MMBench pair head | {h['params']:,} | {h['param_kb']:.1f} KB | "
                     f"{h['fit_ms']:.0f} ms | {h['predict_ms_per_item']:.3f} ms/item |")
    lines += [
        "",
        "## Protocol limits",
        "",
        "- The encoder is SigLIP2 base (768-d, 196 patches at 16 px), frozen on CPU.",
        "- Subsets are fixed in `vision_features.py`; CIFAR-100 uses 5,000 train images,",
        "  the other sets use the sizes in `LIMITS`.",
        "- ImageNet is represented by Imagenette-320 (10 ImageNet classes), not the full 1k.",
        "- GQA is not available locally and is not measured.",
        "- POPE has ~23 distinct COCO images per 200 items (three questions per image),",
        "  so the per-image head is capped by that reuse; the question-conditioned bank",
        "  head is the one that solves it.",
        "- VQAv2 answer vocabulary is the 100 most frequent train answers; overall VQA",
        "  accuracy counts uncovered gold answers as zero, closed-set is on covered items.",
        "- MMBench uses the dev split; 100 items train the head and 100 score it.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
