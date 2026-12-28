#!/usr/bin/env python3
"""Generate P2 section-paraphrase targets with the local Dory 4-loop server.

Source: $REBAR_SQUAD2_DEV (open SQuAD2 dev contexts; no BFCL data).
Each paragraph yields up to two section tasks (different questions, two
evidence rows S1/S2).  Dory rewrites the evidence in fresh wording with [S#]
markers; only outputs that pass the section gate + no-quote + length checks
are written.  Resumable: existing ids in the output JSONL are skipped.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from organ.answer_packet import AnswerPacket, section_packet, serialize_prompt  # noqa: E402
from organ.answer_verify import section_ok  # noqa: E402


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", " ".join(str(text or "").split()))
    return [p for p in parts if p.strip()]


def split_half(sentences):
    if len(sentences) <= 1:
        return " ".join(sentences), ""
    mid = max(1, len(sentences) // 2)
    return " ".join(sentences[:mid]), " ".join(sentences[mid:])


def build_tasks(squad_path, per_paragraph=3, limit=3200):
    data = json.load(open(squad_path, encoding="utf-8"))
    tasks = []
    for art in data.get("data", []):
        title = str(art.get("title") or "Document")
        for p in art.get("paragraphs", []):
            ctx = str(p.get("context") or "")
            qas = p.get("qas") or []
            a, b = split_half(split_sentences(ctx))
            if len((a + " " + b).split()) < 35:
                continue
            questions = [str(q.get("question") or "") for q in qas if q.get("question")]
            generic = "What are the key points of %s?" % title
            for j in range(min(per_paragraph, max(1, len(questions)))):
                q = questions[j] if j < len(questions) else generic
                ev = [{"text": a, "citation": "S1", "title": title, "url": ""}]
                if b:
                    ev.append({"text": b, "citation": "S2", "title": title, "url": ""})
                src = [{"index": i + 1, "title": title, "url": ""} for i in range(len(ev))]
                base = AnswerPacket(organ="document", question=q, answer="",
                                    kind="section", grounded=True, style="explain",
                                    length="long", format="explain")
                topic = "Key points: %s" % title
                packet = section_packet(base, topic, ev, src,
                                        state="Section %d of %s" % (j + 1, title),
                                        word_limit=100)
                key = hashlib.sha1(("%s|%s|%s|%s" % (title, q, a, b)).encode()).hexdigest()[:16]
                tasks.append({"id": "sq2_" + key, "doc": title, "question": q,
                              "section_topic": topic, "packet": packet})
                if len(tasks) >= limit:
                    return tasks
    return tasks


def call_dory(server, messages, max_tokens=200):
    body = json.dumps({
        "model": "dory", "messages": messages, "max_tokens": max_tokens,
        "temperature": 0.2,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.load(resp)
    return str(data["choices"][0]["message"].get("content") or ""), data.get("usage") or {}


def ngram_overlap(text, evidence, n=8):
    def grams(s):
        w = re.findall(r"[a-z0-9]+", s.lower())
        return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}
    g = grams(text)
    if not g:
        return 0.0
    ref = grams(" ".join(str(ev.get("text") or "") for ev in evidence))
    return round(len(g & ref) / len(g), 3)


def make_messages(packet, strict=False):
    ev = "\n".join("[%s] %s" % (r["citation"], r["text"])
                   for r in packet.evidence)
    system = (
        "You write factual document sections. Use ONLY the supplied evidence. "
        "Rewrite the evidence in fresh wording; do not quote sentences verbatim. "
        "Do not copy more than four consecutive words from the evidence "
        "(proper names and numbers may repeat). Restructure every sentence. "
        "Every sentence must cite the supporting evidence with [S1] or [S2]. "
        "Never invent names, numbers, or facts. Return one paragraph of 50-110 "
        "words with no headings and no source list.")
    if strict:
        system += " Do not use quotation marks at all. You must include [S1] or [S2]."
    user = ("Question: %s\nSection: %s\nEvidence:\n%s\n\nWrite the section now."
            % (packet.question, packet.section_topic, ev))
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def valid(text, packet):
    if not text or '"' in text or len(text.split()) < 20 or len(text.split()) > 160:
        return False, "quote/length"
    ok, reason = section_ok(text, packet)
    if not ok:
        return False, reason
    if not re.search(r"\[S[12]\]", text):
        return False, "no [S#]"
    if ngram_overlap(text, packet.evidence) > 0.3:
        return False, "too much copied phrasing (8-gram overlap > 0.30)"
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.environ.get("REBAR_SQUAD2_DEV", ""))
    ap.add_argument("--out", default="data/long_doc_sections/train.jsonl")
    ap.add_argument("--rejects", default="data/long_doc_sections/rejects.jsonl")
    ap.add_argument("--limit", type=int, default=3200)
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--max-tokens", type=int, default=200)
    args = ap.parse_args()
    out = ROOT / args.out
    rejects = ROOT / args.rejects
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if out.is_file():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                seen.add(json.loads(line)["id"])
            except Exception:
                pass
    tasks = build_tasks(args.dataset, limit=args.limit)
    todo = [t for t in tasks if t["id"] not in seen]
    print("tasks=%d existing=%d todo=%d" % (len(tasks), len(seen), len(todo)), flush=True)
    t0 = time.time()
    n_ok = 0
    with out.open("a", encoding="utf-8") as fout, rejects.open("a", encoding="utf-8") as frej:
        for n, task in enumerate(todo, 1):
            packet = task["packet"]
            text, reason, usage = "", "", {}
            for attempt in range(2):
                try:
                    text, usage = call_dory(args.server, make_messages(packet, strict=attempt > 0),
                                            max_tokens=args.max_tokens)
                except Exception as exc:
                    text, usage, reason = "", {}, "%s: %s" % (type(exc).__name__, str(exc)[:160])
                    continue
                ok, reason = valid(text, packet)
                if ok:
                    break
            if not text:
                ok = False
            if ok:
                row = {
                    "id": task["id"], "source": "squad2_dev", "doc": task["doc"],
                    "question": task["question"], "section_topic": task["section_topic"],
                    "evidence": packet.evidence, "sources": packet.sources,
                    "state": packet.state, "word_limit": packet.word_limit,
                    "target": text, "words": len(text.split()),
                    "ngram_overlap": ngram_overlap(text, packet.evidence),
                    "teacher": "dory2.0-4B-Q4_K_M-4loops",
                    "usage": usage,
                }
                fout.write(json.dumps(row) + "\n")
                fout.flush()
                n_ok += 1
            else:
                frej.write(json.dumps({
                    "id": task["id"], "doc": task["doc"], "question": task["question"],
                    "teacher_text": text, "reason": reason, "usage": usage,
                }) + "\n")
                frej.flush()
            if n % 10 == 0 or n == 1:
                elapsed = time.time() - t0
                rate = n / max(0.01, elapsed)
                print("progress=%d/%d accepted=%d elapsed=%.0fs rate=%.2f/s eta=%.0fm" % (
                    n, len(todo), n_ok, elapsed, rate,
                    (len(todo) - n) / max(0.01, rate) / 60), flush=True)
    print("done accepted=%d rejects=%d elapsed=%.0fs" % (
        n_ok, len(todo) - n_ok, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
