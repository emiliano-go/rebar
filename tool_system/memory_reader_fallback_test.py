#!/usr/bin/env python3
"""Memory reader: grounded paraphrases survive, and type words do not block.

Two systematic gaps the archive reader had:

- requiring an evidence sentence to repeat half the question's content words
  rejected grounded paraphrases ("the service I have been using lately" is
  answered by a sentence about listening to Spotify);
- a leading lowercase clause ("lot on Spotify") kept the answer from being
  the asked name.

Run: python3 tool_system/memory_reader_fallback_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from organ.consumer.consumer_memory import memory_span  # noqa: E402

FAILS = 0


def gate(name, cond, detail=""):
    global FAILS
    print("%-58s %s %s" % (name, "PASS" if cond else "FAIL",
                          str(detail)[:160]))
    if not cond:
        FAILS += 1


DOC = """## 00 User (2023/05/23 (Tue) 15:24)
I've been listening to their songs a lot on Spotify lately.

## 01 User (2023/05/21 (Sun) 22:02)
By the way, I just finished reading about the discovery of DNA structure in
"A Short History of Nearly Everything" - I'm now on page 220, and it's
amazing how much I've learned so far!
"""

got = memory_span(
    "What is the name of the music streaming service have I been using "
    "lately?", DOC)
gate("a paraphrased name answer is grounded", bool(got), got)
gate("the answer is the name, not the clause lead-in",
     bool(got) and got[0] == "Spotify", got)

got = memory_span(
    "How many pages of 'A Short History of Nearly Everything' have I read "
    "so far?", DOC)
gate("a page count is grounded", bool(got), got)
gate("the count is the value", bool(got) and got[0] == "220", got)

print("MEMORY-READER-FALLBACK-DONE fails=%d" % FAILS)
sys.exit(0 if FAILS == 0 else 1)
