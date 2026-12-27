#!/usr/bin/env python3
"""Build paragraph-level multi-hop reader QA pairs from open data.

Sources (both open, no BFCL labels):
  * MuSiQue train chains: each decomposition hop -> (subquestion, supporting
    paragraph) with the gold answer span; one distractor paragraph negative.
  * HotpotQA train distractor: final bridge question -> (question, supporting
    paragraphs) with the gold answer span; one non-supporting negative.

Dev/guard BFCL questions are used ONLY as a leakage filter (content-word
Jaccard > 0.6 drops a training pair). Holdout rows are not read.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
from build_query_rewriter_data import hop_query  # noqa: E402

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an the of in on at to for from by with as is are was were be been being "
    "and or but if then than that this these those it its their they them he "
    "she his her him who whom whose what which where when why how do does did "
    "done have has had having into over under after before during about more "
    "most some any each other such no not can could may might will would "
    "should shall also".split()
)


def content_words(text: str) -> set:
    return {w for w in _WORD.findall(str(text or "").lower())
            if len(w) > 2 and w not in _STOP}


def find_span(context: str, answer: str) -> Optional[Tuple[int, int]]:
    if not answer:
        return None
    ans = " ".join(str(answer).split())
    pat = r"(?<![A-Za-z0-9])" + re.escape(ans) + r"(?![A-Za-z0-9])"
    m = re.search(pat, context, re.I)
    if m:
        return m.start(), m.end()
    # punctuation / whitespace tolerant token window
    atoks = _WORD.findall(ans.lower())
    if not atoks:
        return None
    toks = [(t, m.start(), m.end())
            for m in re.finditer(r"[a-z0-9]+", context.lower())
            for t in [m.group(0)]]
    for i in range(0, len(toks) - len(atoks) + 1):
        if all(toks[i + k][0] == atoks[k] for k in range(len(atoks))):
            return toks[i][1], toks[i + len(atoks) - 1][2]
    return None


def crop_around(context: str, span: Tuple[int, int], limit: int = 1400
                ) -> Tuple[str, Tuple[int, int]]:
    if len(context) <= limit:
        return context, span
    st, en = span
    mid = (st + en) // 2
    lo = max(0, mid - limit // 2)
    hi = min(len(context), lo + limit)
    lo = max(0, hi - limit)
    new_ctx = context[lo:hi]
    m = find_span(new_ctx, context[st:en])
    if m is None:
        return context[:limit], find_span(context[:limit], context[st:en]) or span
    return new_ctx, m


def leak_filter(q: str, eval_words: List[set]) -> bool:
    qw = content_words(q)
    if not qw:
        return True
    for ew in eval_words:
        if not ew:
            continue
        j = len(qw & ew) / max(1, len(qw | ew))
        if j > 0.6:
            return True
    return False


def musique_rows(path: str, val_chains: set, eval_words: List[set],
                 rng: random.Random, val_frac: float
                 ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * val_frac))
    val_ids = {str(r.get("id")) for r in rows[:n_val]} | val_chains
    pools = {"train": ([], []), "val": ([], [])}
    skipped_leak = 0
    for r in rows:
        cid = str(r.get("id"))
        if r.get("answerable") is False:
            continue
        dec = r.get("question_decomposition") or []
        paras = r.get("paragraphs") or []
        if len(dec) < 2 or not paras:
            continue
        answers = [str(d.get("answer") or "").strip() for d in dec]
        if not all(answers):
            continue
        split = "val" if cid in val_ids else "train"
        pos, neg = pools[split]
        for i, step in enumerate(dec):
            q = hop_query(step, i, answers[:i])
            q = " ".join(str(q or "").split())
            ans = answers[i]
            if not q or not ans:
                continue
            if leak_filter(q, eval_words):
                skipped_leak += 1
                continue
            sidx = step.get("paragraph_support_idx")
            para = None
            if isinstance(sidx, int) and 0 <= sidx < len(paras):
                para = paras[sidx]
            if not para or not para.get("is_supporting"):
                para = next((p for p in paras if p.get("is_supporting")
                             and ans.lower() in str(p.get("paragraph_text") or "").lower()), None)
            if not para:
                continue
            title = str(para.get("title") or "").strip()
            body = str(para.get("paragraph_text") or "").strip()
            context = (title + ". " + body) if title and not body.lower().startswith(title.lower()) else body
            span = find_span(context, ans)
            if not span:
                continue
            context, span = crop_around(context, span)
            if len(ans.split()) > 12:
                continue
            pos.append({"question": q, "context": context,
                        "answers": [{"text": context[span[0]:span[1]],
                                     "start": span[0], "end": span[1]}],
                        "source": "musique", "chain_id": cid, "hop": i,
                        "gold": ans})
            # one non-supporting distractor not containing the answer
            cands = [p for p in paras if not p.get("is_supporting")
                     and ans.lower() not in str(p.get("paragraph_text") or "").lower()
                     and ans.lower() not in str(p.get("title") or "").lower()
                     and len(str(p.get("paragraph_text") or "")) >= 80]
            if cands:
                p = rng.choice(cands)
                t = str(p.get("title") or "").strip()
                b = str(p.get("paragraph_text") or "").strip()
                ctx = (t + ". " + b) if t and not b.lower().startswith(t.lower()) else b
                ctx, _ = crop_around(ctx, (0, min(1, len(ctx)))) if len(ctx) > 1400 else (ctx, (0, 0))
                neg.append({"question": q, "context": ctx, "answers": [],
                            "source": "musique", "chain_id": cid, "hop": i,
                            "gold": ans})
    return pools["train"][0], pools["train"][1], skipped_leak, pools["val"][0], pools["val"][1]


def hotpot_rows(path: str, eval_words: List[set], rng: random.Random,
                val_frac: float, max_rows: int = 0
                ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rng.shuffle(rows)
    if max_rows and len(rows) > max_rows:
        rows = rows[:max_rows]
    n_val = max(1, int(len(rows) * val_frac))
    val_ids = {str(r.get("id")) for r in rows[:n_val]}
    out = {"train": ([], []), "val": ([], [])}
    skipped_leak = 0
    for r in rows:
        q = " ".join(str(r.get("question") or "").split())
        ans = str(r.get("answer") or "").strip()
        if not q or not ans or len(ans.split()) > 12:
            continue
        if leak_filter(q, eval_words):
            skipped_leak += 1
            continue
        ctx = r.get("context") or {}
        titles = list(ctx.get("title") or [])
        sents = list(ctx.get("sentences") or [])
        if not titles or len(titles) != len(sents):
            continue
        paras = []
        for t, ss in zip(titles, sents):
            body = " ".join(str(x) for x in ss).strip()
            if not body:
                continue
            text = (str(t) + ". " + body) if t and not body.lower().startswith(str(t).lower()) else body
            paras.append((str(t), text))
        support = list((r.get("supporting_facts") or {}).get("title") or [])
        support_set = set(str(x) for x in support)
        supp = [text for t, text in paras if t in support_set]
        if not supp:
            continue
        # Put the answer-containing supporting paragraph first so truncation
        # never hides the span; keep the rest of supporting context after it.
        answer_idx = None
        for i, text in enumerate(supp):
            if find_span(text, ans):
                answer_idx = i
                break
        if answer_idx is None:
            continue
        ordered = [supp[answer_idx]] + [x for i, x in enumerate(supp) if i != answer_idx]
        combined = "\n".join(ordered)
        span = find_span(combined, ans)
        if not span:
            continue
        combined, span = crop_around(combined, span, limit=1500)
        split = "val" if str(r.get("id")) in val_ids else "train"
        pos, neg = out[split]
        pos.append({"question": q, "context": combined,
                    "answers": [{"text": combined[span[0]:span[1]],
                                 "start": span[0], "end": span[1]}],
                    "source": "hotpotqa", "chain_id": str(r.get("id")),
                    "hop": 0, "gold": ans})
        non = [(t, text) for t, text in paras
               if t not in support_set and ans.lower() not in text.lower()
               and len(text) >= 80]
        if non:
            t, text = rng.choice(non)
            text, _ = crop_around(text, (0, min(1, len(text)))) if len(text) > 1400 else (text, (0, 0))
            neg.append({"question": q, "context": text, "answers": [],
                        "source": "hotpotqa", "chain_id": str(r.get("id")),
                        "hop": 0, "gold": ans})
    return out["train"][0], out["train"][1], skipped_leak, out["val"][0], out["val"][1]


def balance(pos: List[Dict[str, Any]], neg: List[Dict[str, Any]],
            limit: int, pos_ratio: float, rng: random.Random
            ) -> List[Dict[str, Any]]:
    if limit <= 0:
        limit = len(pos) + len(neg)
    n_pos_target = int(limit * pos_ratio)
    n_neg_target = limit - n_pos_target
    p = list(pos)
    n = list(neg)
    rng.shuffle(p)
    rng.shuffle(n)
    out = p[:min(len(p), n_pos_target)] + n[:min(len(n), n_neg_target)]
    rng.shuffle(out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--musique", default="data/open_musique/chains_all.jsonl")
    ap.add_argument("--hotpot", default="data/open_hotpotqa/reader_train.jsonl")
    ap.add_argument("--devguard", default="bench/web_rerun/packets_devguard_0_40.jsonl")
    ap.add_argument("--out-train", default="data/open_plan/hop_reader_train.jsonl")
    ap.add_argument("--out-val", default="data/open_plan/hop_reader_val.jsonl")
    ap.add_argument("--train-limit", type=int, default=40000)
    ap.add_argument("--val-limit", type=int, default=2000)
    ap.add_argument("--pos-ratio", type=float, default=0.65)
    ap.add_argument("--val-frac", type=float, default=0.06)
    ap.add_argument("--hotpot-max", type=int, default=0)
    ap.add_argument("--seed", type=int, default=47)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    eval_words = []
    with open(args.devguard, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("question"):
                    eval_words.append(content_words(r["question"]))
    print("devguard questions for leak filter:", len(eval_words), flush=True)
    # Use held-out MuSiQue chain ids from the existing query-rewriter split.
    val_chains = set()
    rw_val = "data/open_plan/rewriter_train_val.jsonl"
    if os.path.isfile(rw_val):
        for line in open(rw_val, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            cid = str(r.get("row_id") or r.get("chain_id") or "")
            if cid:
                val_chains.add(cid.rsplit(":", 1)[0])
    m_pos, m_neg, m_leak, mv_pos, mv_neg = musique_rows(
        args.musique, val_chains, eval_words, rng, args.val_frac)
    h_pos, h_neg, h_leak, hv_pos, hv_neg = hotpot_rows(
        args.hotpot, eval_words, rng, args.val_frac, args.hotpot_max)
    train = balance(m_pos + h_pos, m_neg + h_neg, args.train_limit,
                    args.pos_ratio, rng)
    val = balance(mv_pos + hv_pos, mv_neg + hv_neg, args.val_limit,
                  args.pos_ratio, rng)
    for path, rows in ((args.out_train, train), (args.out_val, val)):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    def summarize(rows):
        return {"n": len(rows), "pos": sum(bool(r["answers"]) for r in rows),
                "neg": sum(not r["answers"] for r in rows),
                "musique": sum(r["source"] == "musique" for r in rows),
                "hotpot": sum(r["source"] == "hotpotqa" for r in rows)}
    print("POOLS musique pos=%d neg=%d val_pos=%d val_neg=%d leak_drop=%d" % (
        len(m_pos), len(m_neg), len(mv_pos), len(mv_neg), m_leak), flush=True)
    print("POOLS hotpot pos=%d neg=%d val_pos=%d val_neg=%d leak_drop=%d" % (
        len(h_pos), len(h_neg), len(hv_pos), len(hv_neg), h_leak), flush=True)
    print("WROTE", args.out_train, summarize(train), flush=True)
    print("WROTE", args.out_val, summarize(val), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
