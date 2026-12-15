#!/usr/bin/env python3
"""SQuAD 2.0 (dev) adapted run - extractive QA with unanswerables.

Setting: one paragraph ingested per item (the reading-comprehension
frame: the passage IS the corpus), every question answered through
consumer_extract.answer unchanged - citations, proof gates, stemvocab
lexicon gate, abstention-first. No passage is trained on; nothing is
cached across items.

Grading (official SQuAD normalization):
  answerable   EM / F1 of the extracted value vs the gold answers;
               abstain on an answerable question is an honest miss
               (safe, not wrong - reported separately)
  impossible   abstention accuracy - the zero-fabrication metric:
               an "answer" here is a fabrication, the worst outcome
"""
import json
import os
import re
import shutil
import string
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "model"), os.path.join(ROOT, "organ", "consumer"),
           os.path.join(ROOT, "organ"), os.path.join(ROOT, "tool_system")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

DATA = os.environ.get("REBAR_SQUAD_DATA", "/data/squad2_dev.json")
N_PARAS = int(sys.argv[1]) if len(sys.argv) > 1 else 100


def norm(s):
    """Official SQuAD normalization: lowercase, strip punct/articles."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, golds):
    tp = set(norm(pred).split())
    best = 0.0
    for g in golds:
        gt = set(norm(g).split())
        if not tp and not gt:
            return 1.0
        if not tp or not gt:
            continue
        ov = len(tp & gt)
        p, r = ov / len(tp), ov / len(gt)
        best = max(best, 2 * p * r / (p + r) if p + r else 0.0)
    return best


def em(pred, golds):
    n = norm(pred)
    return int(any(norm(g) == n for g in golds))


def main():
    isolated = None
    if not os.environ.get("REBAR_ORGAN_RS_ARCHIVE"):
        isolated = tempfile.mkdtemp(prefix="squad_rebar_")
        os.environ["REBAR_ORGAN_RS_ARCHIVE"] = os.path.join(isolated, "organ")
        os.environ.setdefault("REBAR_DATA_ROOT", isolated)
    import ingest
    import consumer_extract

    j = json.load(open(DATA))
    paras = []
    for art in j["data"]:
        for p in art["paragraphs"]:
            p["_title"] = art.get("title", "passage")
            paras.append(p)
            if len(paras) >= N_PARAS:
                break
        if len(paras) >= N_PARAS:
            break
    ans_n = ans_em = ans_f1 = ans_abstain = 0
    imp_n = imp_ok = imp_fab = 0
    status_ct = {}
    try:
        for p in paras:
            safe = re.sub(r"[^A-Za-z0-9]+", "_", p["_title"])[:40] or "passage"
            para_dir = tempfile.mkdtemp(prefix="squad_para_")
            path = os.path.join(para_dir, safe + ".txt")
            with open(path, "wb") as f:
                f.write(p["context"].encode())
            try:
                doc, L, ctx = ingest.ingest_files([path])
                _answer = (consumer_extract.answer_span
                           if os.environ.get("REBAR_SQUAD_SPAN", "1") != "0"
                           else consumer_extract.answer)
                for qa in p["qas"]:
                    golds = [a["text"] for a in qa.get("answers", [])]
                    st, val, span = _answer(
                        qa["question"], L, ctx)
                    status_ct[st] = status_ct.get(st, 0) + 1
                    if qa.get("is_impossible"):
                        imp_n += 1
                        if st == "abstain":
                            imp_ok += 1
                        else:
                            imp_fab += 1
                            if imp_fab <= 3:
                                print("FABRICATED %r -> %r" %
                                      (qa["question"][:60], str(val)[:80]))
                    else:
                        ans_n += 1
                        if st == "abstain":
                            ans_abstain += 1
                        else:
                            v = val if isinstance(val, str) else str(val)
                            ans_em += em(v, golds)
                            ans_f1 += f1(v, golds)
            finally:
                shutil.rmtree(para_dir, ignore_errors=True)
        print("paragraphs=%d answerable=%d impossible=%d"
              % (len(paras), ans_n, imp_n))
        if ans_n:
            print("ANSWERABLE: EM %.1f%%  F1 %.1f%%  (abstained on %d/%d = %.1f%%"
                  " - safe misses)"
                  % (100.0 * ans_em / ans_n, 100.0 * ans_f1 / ans_n,
                     ans_abstain, ans_n, 100.0 * ans_abstain / ans_n))
        if imp_n:
            print("IMPOSSIBLE: abstention %d/%d = %.1f%%  fabrications: %d"
                  % (imp_ok, imp_n, 100.0 * imp_ok / imp_n, imp_fab))
        print("status distribution: %s" % status_ct)
        print("SQUAD-RUN-DONE")
    finally:
        if isolated:
            shutil.rmtree(isolated, ignore_errors=True)


if __name__ == "__main__":
    main()
