"""Popular-benchmark adapters: the arithmetic and the parsers, on fixed inputs.

These gates do not download anything: they check the pieces each adapter
relies on - date parsing for LoCoMo, retrieval metrics for BEIR, answer-letter
extraction for MMLU, and gold-variant flattening for MemoryAgentBench - so a
downloaded-data run failing later can be blamed on data or harness, not on
the arithmetic.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beir_retrieval_run as BEIR  # noqa: E402
import locomo_run as LOCOMO  # noqa: E402
import mmlu_run as MMLU  # noqa: E402
import memoryagentbench_run as MAB  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:160]))
    if not ok:
        fails += 1


# ---- LoCoMo ------------------------------------------------------------
gate("locomo date: pm on day month year",
     LOCOMO.parse_locomo_date("1:56 pm on 8 May, 2023") == "2023-05-08",
     LOCOMO.parse_locomo_date("1:56 pm on 8 May, 2023"))
gate("locomo date: no date is None",
     LOCOMO.parse_locomo_date("") is None)
conv = {"session_2": [], "session_1_date_time": "x", "session_1": [],
        "session_10": [], "session_2_date_time": "y"}
order = [sid for sid, _, _ in LOCOMO.conversation_sessions(conv)]
gate("locomo sessions sort numerically",
     order == ["session_1", "session_2", "session_10"], order)
turns = LOCOMO.session_turns(
    [{"speaker": "A", "text": "hi"}, {"speaker": "B", "text": "hello"},
     {"speaker": "A", "text": ""}], "A")
gate("locomo turns: first speaker is user, empty turns dropped",
     turns == [{"role": "user", "content": "A: hi"},
               {"role": "assistant", "content": "B: hello"}], turns)

# ---- BEIR metrics ------------------------------------------------------
rel = {"d1": 2, "d2": 1}
gate("beir ndcg@10: perfect ranking is 1",
     abs(BEIR.ndcg(["d1", "d2"], rel, 10) - 1.0) < 1e-9)
gate("beir ndcg@10: reversed ranking is below 1",
     BEIR.ndcg(["d2", "d1"], rel, 10) < 1.0)
gate("beir ndcg@10: no hit is 0", BEIR.ndcg(["dx"], rel, 10) == 0.0)
gate("beir recall@10: half found", BEIR.recall(["d1"], rel, 10) == 0.5)
gate("beir mrr: first hit at rank 2", BEIR.mrr(["dx", "d2"], rel, 10) == 0.5)
gate("beir metrics: empty qrels stay 0",
     BEIR.ndcg(["d1"], {}, 10) == 0.0 and BEIR.recall(["d1"], {}, 10) == 0.0)

# ---- MMLU --------------------------------------------------------------
gate("mmlu letter: bare letter", MMLU.letter_of("B") == "B")
gate("mmlu letter: sentence", MMLU.letter_of("The answer is C.") == "C")
gate("mmlu letter: lowercase", MMLU.letter_of("d") == "D")
gate("mmlu letter: no letter is None", MMLU.letter_of("4") is None)
gate("mmlu letter: 'B' inside a word is not a choice",
     MMLU.letter_of("Because") is None, MMLU.letter_of("Because"))

# ---- MemoryAgentBench ------------------------------------------------
gate("mab variants: nested list flattens and repeats collapse",
     MAB.variants([["France", "France"], ["France"]]) == ["France"])
gate("mab variants: scalar", MAB.variants(1990) == ["1990"])
gate("mab variants: empty stays a single empty gold", MAB.variants([]) == [""])

print("POPULAR-BENCH-TEST %s" % ("OK" if not fails else "FAILS: %d" % fails))
sys.exit(1 if fails else 0)
