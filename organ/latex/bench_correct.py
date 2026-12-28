"""Experiment for the correction pass.

Data: IAM lines (open data). Gold text is the source.
- scan: each gold line rendered as a noisy printed PNG, read by tesseract.
- hand: IAM handwriting image, read by TrOCR-small (base).
Tune split: IAM lines 0-99 (also the 'user corrected lines' used to learn
confusions and the user vocabulary). Held-out split: IAM lines 200-259, used
once with the parameters chosen on tune.

Recogniser used for image support: TrOCR forced-decode score of the line.
"""
from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
from collections import Counter
from typing import Dict, List

from PIL import Image

import random

from PIL import ImageDraw, ImageFilter

from .bench import _font
from .correct import BigramRanker, correct_line, learn_confusions, load_dictionary
from .htr import TrOCRLines
from .metrics import cer, normalize

IAM = "/data/agent-work/htr-eval/iam_lines"
WORK = "/data/agent-work/latex/correct"
TUNE = list(range(0, 100))
HELD = list(range(200, 260))


def _gold() -> List[str]:
    rows = [json.loads(l) for l in open(os.path.join(IAM, "corrected.jsonl"))]
    return [r["gold"] for r in rows]


def _line_png(text: str, path: str, seed: int) -> None:
    """One wide line per image (single-line recognition), light noise."""
    rnd = random.Random(seed)
    font = _font(26)
    w = int(font.getlength(text)) + 100
    img = Image.new("L", (w, 80), 255)
    ImageDraw.Draw(img).text((50, 20), text, fill=0, font=font)
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    px = img.load()
    for _ in range(img.width * img.height // 80):
        px[rnd.randrange(img.width), rnd.randrange(img.height)] = rnd.choice([0, 255])
    img.save(path)


def _tess_words(png: str):
    p = subprocess.run(["tesseract", png, "stdout", "--psm", "7", "tsv"],
                       capture_output=True, text=True, timeout=120)
    words = []
    for row in csv.DictReader(io.StringIO(p.stdout), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] == "5" and row["text"].strip():
            words.append((row["text"].strip(), max(0.0, float(row["conf"])) / 100.0))
    return words


def _score_cache(model: TrOCRLines, img: Image.Image, cache: Dict[str, float] = None):
    cache = {} if cache is None else cache

    def f(text: str) -> float:
        if text not in cache:
            cache[text] = model.forced_score(img, [text])[0]
        return cache[text]
    return f


def build(gold: List[str], idxs: List[int], tag: str, model: TrOCRLines):
    """Return per-line dicts: idx, gold, img, words [(w, conf)], nbest [str]."""
    items = []
    if tag == "scan":
        os.makedirs(os.path.join(WORK, "scan"), exist_ok=True)
        for i in idxs:
            png = os.path.join(WORK, "scan", "%03d.png" % i)
            _line_png(gold[i], png, seed=i)
            words = _tess_words(png)
            items.append({"idx": i, "gold": gold[i], "img": Image.open(png).convert("RGB"),
                          "words": words, "nbest": []})
    else:
        imgs = [Image.open(os.path.join(IAM, "iam_%05d.png" % i)).convert("RGB") for i in idxs]
        rec = model.recognize_scored(imgs)
        for i, im, r in zip(idxs, imgs, rec):
            items.append({"idx": i, "gold": gold[i], "img": im, "words": r["words"], "nbest": []})
            # n-best alternatives only needed where a word is unsure
            if any(c < 0.8 for _, c in r["words"]):
                nb = model.nbest_texts(im, beams=4)
                items[-1]["nbest"] = [t.split() for t in nb]
    return items


def run_line(model: TrOCRLines, it, thr: float, tau: float, confusions, vocab, ranker):
    words = [w for w, _ in it["words"]]
    confs = [c for _, c in it["words"]]
    score = _score_cache(model, it["img"], it.setdefault("cache", {}))
    nbest = it["nbest"]

    def alts(i):
        out = []
        for nb in nbest:
            if len(nb) == len(words) and nb[i] != words[i]:
                out.append(nb[i])
        return out

    corrected, changes, still = correct_line(words, confs, thr, line_score=score,
                                             alts_by_index=alts, confusions=confusions,
                                             vocab=vocab, ranker=ranker, tau=tau)
    return corrected, changes, still


def score_split(items, outs):
    """Corpus CER before/after and word-level breakage."""
    eb = ea = gl = 0
    fixed = broken = 0
    for it, (before, after) in zip(items, outs):
        g = normalize(it["gold"]).split()
        gl += len(normalize(it["gold"]))
        eb += _ed(normalize(it["gold"]), normalize(before))
        ea += _ed(normalize(it["gold"]), normalize(after))
        mb = _matched(g, before.split())
        ma = _matched(g, after.split())
        fixed += len(ma - mb)
        broken += len(mb - ma)
    return {"cer_before": round(eb / gl, 4), "cer_after": round(ea / gl, 4),
            "words_fixed": fixed, "words_broken": broken}


def _ed(a, b):
    from .metrics import edit_distance
    return edit_distance(a, b)


def _matched(gold_words, hyp_words):
    import difflib
    sm = difflib.SequenceMatcher(a=gold_words, b=hyp_words, autojunk=False)
    matched = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            matched.update(range(i1, i2))
    return matched


def apply(model, items, thr, tau, confusions, vocab_of, ranker):
    outs, changes_all, flags = [], [], []
    for it in items:
        words = [w for w, _ in it["words"]]
        before = " ".join(words)
        corrected, changes, still = run_line(model, it, thr, tau, confusions, vocab_of(it), ranker)
        outs.append((before, " ".join(corrected)))
        changes_all.append(changes)
        flags.append([corrected[i] for i in still])
    return outs, changes_all, flags


def main(argv=None):
    gold = _gold()
    model = TrOCRLines()
    dictionary = load_dictionary()
    results = {}
    for tag, thr_grid in [("scan", [60, 85]), ("hand", [0.5, 0.8])]:
        tune_items = build(gold, TUNE, tag, model)
        held_items = build(gold, HELD, tag, model)
        # Learn from the user's corrected lines (tune split only).
        tune_pairs = [(" ".join(w for w, _ in it["words"]), it["gold"]) for it in tune_items]
        confusions = learn_confusions(tune_pairs, min_count=2)
        user_vocab = {w.lower() for it in tune_items for w in it["gold"].split()}
        ranker = BigramRanker(it["gold"] for it in tune_items)

        def vocab_for(split_items, thr):
            confident = set()
            for it in split_items:
                for w, c in it["words"]:
                    if (tag == "scan" and c * 100 >= thr) or (tag == "hand" and c >= thr):
                        confident.add(w.strip(".,;:!?\"'()").lower())
            return dictionary | user_vocab | confident

        best = None
        grid = []
        for thr in thr_grid:
            for tau in [0.0, 0.1]:
                t_thr = thr / 100.0 if tag == "scan" else thr
                outs, _, _ = apply(model, tune_items, t_thr, tau, confusions,
                                   lambda it, s=tune_items, t=t_thr: vocab_for(s, t), ranker)
                sc = score_split(tune_items, outs)
                grid.append({"thr": thr, "tau": tau, **sc})
                if best is None or sc["cer_after"] < best[2]["cer_after"]:
                    best = (thr, tau, sc)
        thr, tau, _ = best
        t_thr = thr / 100.0 if tag == "scan" else thr
        outs, changes, flags = apply(model, held_items, t_thr, tau, confusions,
                                     lambda it, s=held_items, t=t_thr: vocab_for(s, t), ranker)
        held = score_split(held_items, outs)
        results[tag] = {"chosen": {"thr": thr, "tau": tau}, "tune_grid": grid,
                        "heldout": held, "heldout_changes": sum(len(c) for c in changes),
                        "heldout_flagged": sum(len(f) for f in flags),
                        "confusion_pairs_learned": len(confusions)}
        results[tag]["flagged_examples"] = [
            {"idx": it["idx"], "flagged": f} for it, f in zip(held_items, flags) if f][:20]
        with open(os.path.join(WORK, "results_%s.json" % tag), "w") as fh:
            json.dump(results[tag], fh, indent=1, ensure_ascii=False)
        print(tag, json.dumps({k: results[tag][k] for k in ("chosen", "heldout",
              "heldout_changes", "heldout_flagged")}), flush=True)
    return results


if __name__ == "__main__":
    main()
