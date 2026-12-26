#!/usr/bin/env python3
"""P2 prep: ask the local Dory 4-loop server for paraphrase teacher sections.

Reads 8 sections from repo docs, builds the P0 section packets, callsthe Dory
llama.cpp server (OpenAI-compatible) with reasoning disabled per request, and
records whether the result passes the section gates (citation + copy gate).
No model is trained here; this validates the teacher prompt/contract.
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from organ.answer_packet import AnswerPacket, section_packet, serialize_prompt  # noqa: E402
from organ.answer_verify import section_ok  # noqa: E402


def nitems(s):
    return len(s.split())


def call_dory(messages, max_tokens=256):
    body = json.dumps({
        "model": "dory", "messages": messages,
        "max_tokens": max_tokens, "temperature": 0.2,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8080/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.load(resp)
    msg = data["choices"][0]["message"]
    return str(msg.get("content") or ""), data.get("usage") or {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--out", default="bench/dory_section_pilot.jsonl")
    args = ap.parse_args()
    # import the P0 splitter to keep the same packet shape
    sys.path.insert(0, str(ROOT / "bench"))
    import long_doc_p0_pilot as p0
    paths = sorted(glob.glob(str(ROOT / "docs/**/*.md"), recursive=True))
    rows = []
    for path in paths:
        if len(rows) >= args.limit:
            break
        p = Path(path)
        rel = str(p.relative_to(ROOT))
        text = p.read_text(encoding="utf-8")
        blocks = p0.sections(text)
        if not blocks:
            continue
        question = "What are the key points of %s?" % rel
        state = "Outline: " + " | ".join(b[0] for b in blocks)
        heading, body = blocks[0]
        packet = p0.build_packet(rel, question, heading, body, state)
        evidence = "\n".join("[%s] %s" % (ev["citation"], ev["text"])
                             for ev in packet.evidence)
        messages = [
            {"role": "system", "content": (
                "You write factual document sections. Use ONLY the supplied "
                "evidence. Rewrite it in fresh wording and do not quote "
                "sentences verbatim. Every sentence must end with [S#] markers "
                "matching the evidence. Never invent names, numbers, or facts. "
                "Return one paragraph of 70-140 words with no headings and no "
                "source list.")},
            {"role": "user", "content": (
                "Question: %s\nSection: %s\nEvidence:\n%s\n\nWrite the section now."
                % (question, heading, evidence))},
        ]
        try:
            text_out, usage = call_dory(messages)
        except Exception as exc:
            text_out, usage = "", {"error": "%s: %s" % (type(exc).__name__, exc)}
        ok, reason = section_ok(text_out, packet)
        rows.append({
            "doc": rel, "section": heading, "prompt": serialize_prompt(packet),
            "teacher_text": text_out, "accepted": ok, "reason": reason,
            "words": len(text_out.split()), "has_quote": '"' in text_out,
            "has_citation": bool(re.search(r"\[S\d+\]", text_out)),
            "usage": usage,
        })
        print("%s %s words=%d accepted=%s reason=%s quote=%s" % (
            rel, heading, len(text_out.split()), ok, reason, '"' in text_out),
            flush=True)
    Path(ROOT / args.out).write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    accepted = sum(1 for r in rows if r["accepted"])
    print(json.dumps({"sections": len(rows), "accepted": accepted,
                      "avg_words": round(sum(r["words"] for r in rows) / max(1, len(rows)), 1),
                      "quoted": sum(1 for r in rows if r["has_quote"])}))


if __name__ == "__main__":
    main()
