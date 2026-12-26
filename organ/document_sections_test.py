#!/usr/bin/env python3
"""Gates for deterministic long-document P1 primitives."""
from __future__ import annotations
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from organ.document_sections import (  # noqa: E402
    bm25_rank, chunk_document, complexity_route, outline_from_chunks,
)

fails = 0
def gate(name, cond, detail=""):
    global fails
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else " " + str(detail)))
    if not cond:
        fails += 1

DOC = """# Contract
## Term
The agreement expires on 31 March 2027 and renews for one year unless notice is given.
## Liability
The liability cap is limited to fees paid in the prior twelve months; consequential loss is excluded.
## Data
The data processing addendum requires deletion within thirty days of termination.
## Fees
Fees are invoiced quarterly and increase by the consumer price index annually.
"""

def test_chunks_and_retrieval():
    chunks = chunk_document("contract.md", DOC, target_words=30)
    gate("chunker preserves headings and refs",
         len(chunks) >= 4 and any(c["heading"] == "Liability" for c in chunks)
         and all(c["id"].startswith("contract.md#") for c in chunks))
    top = bm25_rank("liability cap fees paid", chunks, top_k=3)
    gate("BM25 puts liability chunk first",
         top and top[0][1]["heading"] == "Liability", top[:2])
    outline = outline_from_chunks("liability cap", chunks, max_sections=3)
    gate("outline ranks liability first", outline and outline[0]["topic"] == "Liability",
         outline)
    miss = bm25_rank("zzzzunknownzzzz", chunks, top_k=3)
    gate("BM25 returns no match for unknown terms", miss == [], miss)

def test_complexity_router():
    simple = "When was Zhejiang University founded?"
    r = complexity_route(simple)
    gate("simple factual routes short",
         r["mode"] == "short" and r["sections"] == 1, r)
    r2 = complexity_route("Compare the liability and termination rules in the contract and explain the risks.")
    gate("comparative/explain routes sectioned",
         r2["mode"] == "sectioned" and r2["sections"] >= 2, r2)
    r3 = complexity_route("Summarize the contract", organ="document")
    gate("document organ routes sectioned", r3["mode"] == "sectioned", r3)
    r4 = complexity_route("What is the capital of France?",
                          evidence=[{"title": "A", "url": "a"}, {"title": "B", "url": "b"}])
    gate("single-fact with two sources still short", r4["mode"] == "short", r4)
    cases = [
        ("When was Zhejiang University founded?", "short"),
        ("What is the capital of France?", "short"),
        ("Who wrote Hamlet?", "short"),
        ("When did the Berlin Wall fall?", "short"),
        ("What is the boiling point of water?", "short"),
        ("Compare the liability and termination rules.", "sectioned"),
        ("Explain why the contract renews automatically.", "sectioned"),
        ("Analyze the risks in the data processing addendum.", "sectioned"),
        ("Summarize the key terms of the agreement.", "sectioned"),
        ("What are the implications of the liability cap?", "sectioned"),
        ("How do the fee and notice clauses interact?", "sectioned"),
        ("Discuss the pros and cons of automatic renewal.", "sectioned"),
        ("Evaluate both parties' obligations under the contract.", "sectioned"),
        ("What is the difference between the two policies?", "sectioned"),
        ("Outline the contract.", "sectioned"),
        ("Summarize the contract.", "sectioned"),
    ]
    ok = sum(1 for q, want in cases if complexity_route(q)["mode"] == want)
    gate("router eval >= 85%% (%d/%d)" % (ok, len(cases)), ok / len(cases) >= 0.85,
         [(q, complexity_route(q)["mode"], w) for q, w in cases
          if complexity_route(q)["mode"] != w])

if __name__ == "__main__":
    test_chunks_and_retrieval()
    test_complexity_router()
    print("DOCUMENT-SECTIONS-TESTS %s fails=%d" % ("PASS" if not fails else "FAIL", fails))
    sys.exit(1 if fails else 0)
