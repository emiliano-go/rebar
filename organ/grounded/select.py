"""The chooser for `quote.answer`: the engine's extractive reader scores each candidate sentence.

It can only return numbers. A sentence is picked when the reader finds an answer span in it
(margin above its own no-answer score); no sentence picked means "not found".
"""
from __future__ import annotations


def reader_select(model):
    def select(question: str, listing: str, _grammar: str) -> str:
        sentences = [line.split(". ", 1)[1] for line in listing.split("\n")]
        answers = model.answer(question, sentences)
        picked = sorted(((a.margin, i) for i, a in enumerate(answers) if a), reverse=True)[:2]
        return ",".join(str(i) for _, i in picked) or "NONE"
    return select
