#!/usr/bin/env python3
"""Build grounded teacher pairs for the central answer head (open data only).

Sources: MuSiQue, HotpotQA, SQuAD2 (no BFCL text in any target).  Every
question is hash-deduped against all BFCL v4 web_search rows.  Targets come
from the current T5-small RL generator when the row passes the projection +
copy/quote gates, else from the deterministic card.

Output JSONL row: {prompt, target, k, style, length, organ, teacher, qhash}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tool_system")]

from organ.answer_head import generator_evidence, render_card  # noqa: E402
from organ.answer_packet import (  # noqa: E402
    AnswerPacket,
    loops_for_length,
    serialize_prompt,
)
from organ.answer_verify import generated_ok  # noqa: E402

BFCL_WEB = os.environ.get("REBAR_BFCL_WEB", "")
STYLE = "answer-long"
LENGTH = "medium"


def norm_question(q: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", str(q or "").lower()).split())


def qhash(q: str) -> str:
    return hashlib.sha1(norm_question(q).encode("utf-8")).hexdigest()


def bfcl_hashes() -> set:
    out = set()
    if not BFCL_WEB:
        raise FileNotFoundError(
            "Set REBAR_BFCL_WEB to BFCL_v4_web_search.json before building "
            "answer-head training pairs (benchmark-exclusion check is required)")
    path = Path(BFCL_WEB)
    if not path.exists():
        raise FileNotFoundError(
            "REBAR_BFCL_WEB does not exist: %s" % BFCL_WEB)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            q = row.get("question")
            if isinstance(q, list):
                try:
                    q = q[0][0]["content"]
                except Exception:
                    q = " ".join(str(x) for x in q)
            if q:
                out.add(qhash(q))
    return out


def _window(text: str, answer: str, width: int = 300) -> str:
    t = " ".join(str(text or "").split())
    a = str(answer or "").strip().lower()
    idx = t.lower().find(a) if a else -1
    if idx < 0:
        return t[:width]
    start = max(0, idx - 120)
    return t[start:start + width].strip()


def _packet(question, answer, evidence, organ="web") -> AnswerPacket:
    rows = []
    for i, ev in enumerate(evidence, 1):
        if not ev.get("text"):
            continue
        rows.append({
            "text": " ".join(str(ev["text"]).split()),
            "citation": "S%d" % i,
            "url": "",
            "title": str(ev.get("title") or ""),
        })
    sources = [{"index": i, "title": r["title"] or "source", "url": ""}
               for i, r in enumerate(rows, 1)]
    return AnswerPacket(
        organ=organ, question=" ".join(str(question or "").split()),
        answer=" ".join(str(answer or "").split()), kind="answer",
        confidence="high", grounded=True, facts=rows[:2], evidence=rows,
        sources=sources, style=STYLE, length=LENGTH, format="explain",
        next_action="")


# ------------------------------------------------------------------ loaders

def load_musique(path: Path, limit: int) -> Iterable[Dict[str, Any]]:
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if limit and n >= limit:
                break
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not r.get("answerable") or not r.get("answer"):
                continue
            paras = r.get("paragraphs") or []
            sup = [p for p in paras if p.get("is_supporting")] or paras[:2]
            ev = [{"text": _window(p.get("paragraph_text"), r["answer"]),
                   "title": p.get("title") or ""} for p in sup[:2]]
            q, a = r.get("question"), r.get("answer")
            if not q or not a or not ev:
                continue
            n += 1
            yield {"source": "musique", "question": q, "answer": a, "evidence": ev}


def load_hotpot(path: Path, limit: int) -> Iterable[Dict[str, Any]]:
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if limit and n >= limit:
                break
            try:
                r = json.loads(line)
            except Exception:
                continue
            q, a = r.get("question"), r.get("answer")
            if not q or not a:
                continue
            ctx = r.get("context") or {}
            titles = ctx.get("title") or []
            sents = ctx.get("sentences") or []
            facts = r.get("supporting_facts") or {}
            ev = []
            ft = facts.get("title") or []
            fs = facts.get("sent_id") or []
            for t, si in zip(ft[:2], fs[:2]):
                if t in titles:
                    idx = titles.index(t)
                    para_sents = sents[idx]
                    para = " ".join(para_sents)
                    text = ""
                    # Prefer the sentence(s) that actually contain the answer;
                    # fall back to the annotated supporting sentence, then the
                    # paragraph window.
                    hits = [x for x in para_sents if a.lower() in x.lower()]
                    if hits:
                        text = " ".join(hits[:2])
                    elif si < len(para_sents):
                        text = para_sents[si]
                    else:
                        text = para
                    ev.append({"text": _window(text, a), "title": t})
            if not ev and titles:
                ev = [{"text": _window(" ".join(sents[i]), a), "title": titles[i]}
                      for i in range(min(2, len(titles)))]
            if not ev:
                continue
            n += 1
            yield {"source": "hotpotqa", "question": q, "answer": a, "evidence": ev}


def load_squad2(path: Path, limit: int) -> Iterable[Dict[str, Any]]:
    data = json.load(open(path, encoding="utf-8"))
    n = 0
    for article in data.get("data") or []:
        title = article.get("title") or ""
        for para in article.get("paragraphs") or []:
            context = para.get("context") or ""
            for qa in para.get("qas") or []:
                if limit and n >= limit:
                    return
                if qa.get("is_impossible") or not qa.get("answers"):
                    continue
                ans = qa["answers"][0]
                q, a = qa.get("question"), ans.get("text")
                if not q or not a:
                    continue
                ev = [{"text": _window(context, a, 300), "title": title or "SQuAD"}]
                n += 1
                yield {"source": "squad2", "question": q, "answer": a, "evidence": ev}


def make_example(src: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    packet = _packet(src["question"], src["answer"], src["evidence"])
    return {
        "prompt": serialize_prompt(packet),
        "packet": packet.to_dict(),
        "k": loops_for_length(packet.length),
        "style": STYLE,
        "length": LENGTH,
        "organ": packet.organ,
        "source": src["source"],
        "qhash": qhash(src["question"]),
    }


# ---------------------------------------------------------------- teacher

def _teach(row: Dict[str, Any]) -> Dict[str, Any]:
    """Worker: pick the T5 target when it passes the gates, else the card."""
    from organ.answer_packet import AnswerPacket
    from organ import web_answer_generator as G
    packet = AnswerPacket.from_dict(row["packet"])
    target = ""
    teacher = "card"
    try:
        text = G.generate(packet.question, packet.answer,
                          generator_evidence(packet)).strip()
        ok, _reason = generated_ok(text, packet)
        if ok:
            target = text
            teacher = "t5"
    except Exception:
        target = ""
    if not target:
        target = render_card(packet)
    out = {k: row[k] for k in ("prompt", "k", "style", "length", "organ",
                               "source", "qhash")}
    out["target"] = target
    out["teacher"] = teacher
    return out


def _clean_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Drop the packet dict before writing; keep only training fields."""
    return {k: row[k] for k in ("prompt", "target", "k", "style", "length",
                                "organ", "source", "teacher", "qhash")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/answer_head_pairs")
    ap.add_argument("--max-musique", type=int, default=0)
    ap.add_argument("--max-hotpot", type=int, default=0)
    ap.add_argument("--max-squad", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--card-only", action="store_true")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    bad = bfcl_hashes()
    seen = set()
    rows: List[Dict[str, Any]] = []
    stats = {"bfcl_hashes": len(bad), "bfcl_overlap": 0, "duplicate": 0}
    loaders = [
        ("musique", ROOT / "data/open_musique/chains_all.jsonl", args.max_musique,
         load_musique),
        ("hotpotqa", ROOT / "data/open_hotpotqa/reader_train.jsonl",
         args.max_hotpot, load_hotpot),
        ("squad2", ROOT / "data/open_squad/train-v2.0.json", args.max_squad,
         load_squad2),
    ]
    for name, path, limit, loader in loaders:
        if not path.exists():
            print("skip missing", path)
            continue
        before = len(rows)
        for src in loader(path, limit):
            h = qhash(src["question"])
            if h in bad:
                stats["bfcl_overlap"] += 1
                continue
            if h in seen:
                stats["duplicate"] += 1
                continue
            seen.add(h)
            ex = make_example(src)
            if ex:
                rows.append(ex)
        stats[name] = len(rows) - before
        print("loaded", name, stats[name], "total", len(rows))

    if args.card_only:
        for row in rows:
            from organ.answer_packet import AnswerPacket
            packet = AnswerPacket.from_dict(row["packet"])
            row["target"] = render_card(packet)
            row["teacher"] = "card"
    else:
        if args.workers > 1:
            ctx = mp.get_context("spawn")
            with ctx.Pool(args.workers) as pool:
                rows = pool.map(_teach, rows, chunksize=max(1, len(rows) // (args.workers * 4)))
        else:
            rows = [_teach(r) for r in rows]

    train, val = [], []
    for row in rows:
        if int(row["qhash"][:8], 16) % 100 < 5:
            val.append(_clean_row(row))
        else:
            train.append(_clean_row(row))

    for name, data in (("train.jsonl", train), ("val.jsonl", val)):
        with open(out_dir / name, "w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats.update({
        "train": len(train), "val": len(val),
        "teacher_t5": sum(1 for r in rows if r.get("teacher") == "t5"),
        "teacher_card": sum(1 for r in rows if r.get("teacher") == "card"),
    })
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
