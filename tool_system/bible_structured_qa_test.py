#!/usr/bin/env python3
"""Offline checks for the deterministic structured QA layer.

Uses a tiny synthetic markdown scripture archive so the checks need no Rust
organ binary, no archive, and no model.  Covers the parser/index, KJV number
words, directed kinship extraction, structure questions, concept/quantity
answers, open-question abstention, and evidence-span shape.
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from organ.consumer import structured_qa as S  # noqa: E402

SAMPLE = """# The Holy Bible

## The First Book of Moses: Called Genesis

### Chapter 1

#### 1:1
In the beginning God created the heaven and the earth.

#### 1:2
And Adam called his wife's name Eve; because she was the mother of all living.

#### 1:3
And Jesse begat David.

#### 1:4
And David was the father of Solomon.

#### 1:5
And God said, Let there be light: and there was light.

### Chapter 2

#### 2:1
And on the seventh day God ended his work which he had made.

## The Second Book of Moses: Called Exodus

### Chapter 1

#### 1:1
Now these are the names of the children of Israel.

### Chapter 2

#### 2:1
And God spake all these words, saying,

#### 2:2
Thou shalt have no other gods before me.

#### 2:3
Honour thy father and thy mother.

## The Gospel According to Saint Matthew

### Chapter 1

#### 1:1
Now when Jesus was born in Bethlehem of Judaea.

#### 1:2
And when he had fasted forty days and forty nights, he was afterward an hungred.

#### 1:3
Then was Jesus led up of the Spirit into the wilderness.
"""


def _ctx(text=SAMPLE):
    ctx = {
        "doc": text.encode("latin-1"),
        "sections": [{"start": 0, "end": len(text), "file": "sample.md",
                      "section": "The Holy Bible"}],
        "spans": [(0, len(text), "sample.md")],
        "rust_filemap": {"doc": "sample.md"},
    }
    return ctx


class IndexParserTest(unittest.TestCase):
    def setUp(self):
        self.ctx = _ctx()
        self.idx = S.Index(self.ctx, SAMPLE)

    def test_book_chapter_verse_counts(self):
        self.assertEqual([b.name for b in self.idx.books],
                         ["Genesis", "Exodus", "Matthew"])
        self.assertEqual(self.idx.by_name["Genesis"].chapter_count, 2)
        self.assertEqual(len(self.idx.by_name["Genesis"].verses), 6)
        self.assertEqual(len(self.idx.verses), 13)
        self.assertEqual(self.idx.verses[0].ref, "1:1")
        self.assertIn("In the beginning", self.idx.verses[0].text)

    def test_number_words(self):
        cases = {
            "forty": 40,
            "six hundred threescore and six": 666,
            "an hundred and fifty and three": 153,
            "three hundred sixty and five": 365,
            "nine hundred and thirty": 930,
            "thrice": 3,
            "two": 2,
        }
        for phrase, want in cases.items():
            self.assertEqual(S.parse_number_words(phrase), want, phrase)

    def test_extract_numbers_phrases(self):
        nums = S.extract_numbers("And he fasted forty days and forty nights:")
        self.assertIn(40, [n[0] for n in nums])

    def test_structure_questions(self):
        ctx = self.ctx
        idx = self.idx
        r = S.solve_structure("Which book follows Genesis?", idx, ctx)
        self.assertEqual(r[0], "answer")
        self.assertIn("Exodus", r[1])
        r = S.solve_structure("What is the first book of the Bible?", idx, ctx)
        self.assertIn("Genesis", r[1])
        r = S.solve_structure("What is the last book of the Bible?", idx, ctx)
        self.assertIn("Matthew", r[1])
        r = S.solve_structure("How many chapters are in Genesis?", idx, ctx)
        self.assertEqual(r[1], "2")

    def test_kinship_directed(self):
        r = S.solve_kinship("Who was the father of David?", self.idx, self.ctx)
        self.assertEqual(r[0], "answer")
        self.assertEqual(r[1], "Jesse")
        r = S.solve_kinship("Who was the wife of Adam?", self.idx, self.ctx)
        self.assertEqual(r[0], "answer")
        self.assertEqual(r[1], "Eve")

    def test_concept_and_quantity(self):
        r = S.solve_concepts("What is the first commandment?", self.idx, self.ctx)
        self.assertEqual(r[0], "answer")
        self.assertIn("no other gods", r[1].lower())
        r = S.solve_concepts("How many days did Jesus fast?", self.idx, self.ctx)
        self.assertEqual(r[0], "answer")
        self.assertTrue(r[1].startswith("40 "), r[1])
        r = S.solve_place("Where was Jesus born?", self.idx, self.ctx)
        self.assertEqual(r[0], "answer")
        self.assertEqual(r[1], "Bethlehem")

    def test_open_abstention_reason(self):
        why = S.open_reason("What is the best verse in the Bible?")
        self.assertIsNotNone(why)
        self.assertTrue(why.startswith("not_answerable_from_archive"))
        self.assertNotIn(why, ("no_tool", "no_record", "no_value",
                               "unknown_subject", "no_field", "nonexistent"))

    def test_answer_span_resolves(self):
        ctx = _ctx()
        ctx["_structured_qa_index"] = S.Index(ctx, SAMPLE)
        r = S.answer("Who was the father of David?", ctx)
        self.assertEqual(r[0], "answer")
        self.assertEqual(r[1], "Jesse was the father of David.")
        span = r[2]
        self.assertIsInstance(span, tuple)
        text, header = span
        self.assertEqual(header, "sample.md")
        self.assertIn("Jesse begat David", str(text))
        self.assertTrue(str(text) in SAMPLE)
        self.assertEqual(getattr(text, "hit", {}).get("doc_id"), "doc")


class OpenPolicyTest(unittest.TestCase):
    def test_subjective_classification(self):
        from organ.consumer import open_qa as O
        for q in ("What is the best verse in the Bible?",
                  "Which Christian denomination is correct?",
                  "What is the meaning of life?"):
            self.assertTrue(O.is_subjective(q), q)
        for q in ("Who wrote the book of Genesis?",
                  "When was the Bible canonized?",
                  "How many languages was the Bible written in?"):
            self.assertFalse(O.is_subjective(q), q)

    def test_query_plan_is_paraphrase_not_answer_table(self):
        from organ.consumer import open_qa as O
        for q in ("What is the best verse in the Bible?",
                  "Who wrote the book of Genesis?",
                  "What happened between the Old and New Testaments?"):
            plan = O.query_plan(q)
            self.assertTrue(plan)
            self.assertEqual(plan[-1][0], q.rstrip("?"))

    def test_result_gate_rejects_code_and_accepts_scripture_prose(self):
        from organ.consumer import open_qa as O
        self.assertFalse(O.result_usable(
            "Who wrote the book of Genesis?",
            "```const x = 1;```", "https://developer.mozilla.org/x"))
        self.assertTrue(O.result_usable(
            "Who wrote the book of Genesis?",
            "Genesis was written anonymously, but Jewish and Christian tradition attributes it to Moses.",
            "https://en.wikipedia.org/wiki/Book_of_Genesis"))
        self.assertIn("no single objective answer",
                      O.qualify("What is the best verse in the Bible?", "John 3:16"))


class NaturalAnswerStyleTest(unittest.TestCase):
    def test_closed_templates_natural_language(self):
        from organ.consumer import answer_style as A
        cases = [
            ("Who created the heavens and the earth?",
             "In the beginning God created the heaven and the earth.",
             "God created the heavens and the earth."),
            ("Who was the mother of Isaac?", "Sarah",
             "Sarah was the mother of Isaac."),
            ("How many disciples did Jesus have?", "12 (twelve)",
             "Jesus had twelve disciples."),
            ("What is the last book of the Bible?", "Revelation",
             "The last book of the Bible is Revelation."),
            ("What is the first commandment?",
             "Thou shalt have no other gods before me.",
             "The first commandment is: 'Thou shalt have no other gods before me.'"),
            ("Where was Jesus born?", "Bethlehem",
             "Jesus was born in Bethlehem."),
            ("What did David use to kill Goliath?",
             "So David prevailed over the Philistine with a sling and with a stone, and smote the Philistine, and slew him; but there was no sword in the hand of David.",
             "David used a sling and a stone to kill Goliath."),
        ]
        for q, v, want in cases:
            got = A.naturalize(q, v)
            self.assertEqual(got, want, q)

    def test_verses_are_quoted_not_dumped(self):
        from organ.consumer import answer_style as A
        out = A.naturalize(
            "What does the Bible say about love?",
            "He that loveth not knoweth not God; for God is love.")
        self.assertEqual(out, "The Bible says about love: 'God is love.'")


class OpenAnswerSynthesisTest(unittest.TestCase):
    def test_synthesis_is_concise_and_cited(self):
        from organ.consumer import open_answer as O
        results = [{
            "status": "done", "tool": "research", "query_mode": "research",
            "query": "how many languages was the Bible written in",
            "value": "The Bible was originally written in the ancient languages of Hebrew, Aramaic, and Greek over a period of many centuries. [1]\n\n**Sources**\n1. [Biblical languages](https://en.wikipedia.org/wiki/Biblical_languages)",
            "source": "https://en.wikipedia.org/wiki/Biblical_languages",
            "sources": [{"title": "Biblical languages", "url": "https://en.wikipedia.org/wiki/Biblical_languages"}],
        }]
        got = O.synthesize("How many languages was the Bible written in?", results)
        self.assertIsNotNone(got)
        self.assertIn("Hebrew, Aramaic, and Greek", got["value"])
        self.assertIn("Sources:", got["value"])
        self.assertIn("https://en.wikipedia.org/wiki/Biblical_languages", got["value"])
        self.assertLessEqual(len(got["value"].splitlines()[0].split(". ")), 3)

    def test_subjective_is_qualified_and_boilerplate_dropped(self):
        from organ.consumer import open_answer as O
        results = [{
            "status": "done", "tool": "research", "query_mode": "research",
            "query": "greatest person in the Bible",
            "value": "- Top 10 Greatest Bible Characters According to the Gospels, Jesus Christ was born in Bethlehem. [1]\n- While it may be difficult to definitely determine who the greatest man in the Bible was, each exemplified faith and courage. [2]\n\n**Sources**\n[1] a https://a.example [2] b https://b.example",
            "source": "https://a.example",
            "sources": [{"title": "a", "url": "https://a.example"},
                        {"title": "b", "url": "https://b.example"}],
        }]
        got = O.synthesize("Who was the greatest person in the Bible?", results)
        self.assertIsNotNone(got)
        self.assertIn("subjective or interpretive", got["value"])
        self.assertIn("Sources:", got["value"])
        self.assertNotIn("**Key Findings**", got["value"])
        self.assertNotIn("**Sources**", got["value"])


class OpenDocsFirstOrderingTest(unittest.TestCase):
    class _DocsCtl:
        def __init__(self, answer=None):
            self.docs = {"ctx": {}}
            self._docs_note = None
            self._answer = answer

        def _docs_answer(self, text):
            return self._answer

        def _route(self, text):
            return "docs"

    class _OpenCtl:
        def __init__(self):
            self.user = "test"
            self.docs = None
            self._docs_note = None
            self.web_calls = 0
            self._docs_answer_value = None

            class _Policy:
                @staticmethod
                def allowed(*args, **kwargs):
                    return True, ""

            self.policy = _Policy()

        def _docs_manifest_path(self):
            return "/nonexistent/bible_qa_manifest.json"

        def _docs_reload(self):
            self.docs = None

        def _surface(self, name):
            return {"level": "external"}

        def _docs_answer(self, text):
            return self._docs_answer_value

        def route(self, text):
            return "docs"

        def _web_lookup(self, q, resort=True):
            self.web_calls += 1
            return {"status": "done", "tool": "web", "value":
                    "The Bible was originally written in Hebrew, Aramaic, and Greek. [1]",
                    "source": "https://example.org/languages",
                    "sources": [{"url": "https://example.org/languages"}]}

    def test_docs_first_helper_returns_docs_answer(self):
        import core_py.shared  # noqa: F401
        from core_py.handle_gates import _docs_first_open_answer
        docs = {"status": "done", "tool": "docs", "action": "query",
                "value": "God created the heavens and the earth.",
                "source": "Genesis 1:1", "source_text": "In the beginning God created"}
        ctl = self._DocsCtl(docs)
        got = _docs_first_open_answer(ctl, "Who created the heavens and the earth?")
        self.assertIs(got, docs)

    def test_docs_first_helper_reports_no_grounded_answer(self):
        import core_py.shared  # noqa: F401
        from core_py.handle_gates import _docs_first_open_answer
        ctl = self._DocsCtl(None)
        self.assertIsNone(_docs_first_open_answer(
            ctl, "Who wrote the book of Genesis?"))
        ctl2 = self._DocsCtl({"status": "abstain", "reason": "no_tool"})
        self.assertIsNone(_docs_first_open_answer(
            ctl2, "Who wrote the book of Genesis?"))

    def test_structured_open_prefers_docs_and_never_calls_web(self):
        from unittest.mock import patch
        import core_py.shared  # noqa: F401
        from core_py.handle_gates import HandleGatesMixin
        ctl = self._OpenCtl()
        docs = {"status": "done", "tool": "docs", "action": "query",
                "value": "God created the heavens and the earth.",
                "source": "Genesis 1:1", "source_text": "In the beginning God created"}
        ctl.docs = {"ctx": {}}
        ctl._docs_answer_value = docs
        out = HandleGatesMixin._structured_open_answer(
            ctl, "Who created the heavens and the earth?")
        self.assertEqual(out["tool"], "docs")
        self.assertEqual(out["value"], docs["value"])
        self.assertEqual(ctl.web_calls, 0)

    def test_structured_open_falls_back_to_web_only_after_docs_fail(self):
        from unittest.mock import patch
        import core_py.shared  # noqa: F401
        from core_py.handle_gates import HandleGatesMixin
        ctl = self._OpenCtl()
        sync = {"value": "The Bible was originally written in Hebrew, "
                         "Aramaic, and Greek. [1]\n\nSources: [1] "
                         "https://example.org/languages",
                "source": "https://example.org/languages",
                "sources": ["https://example.org/languages"],
                "tool": "research", "qualified": False}
        web = {"status": "done", "tool": "web",
               "value": "The Bible was originally written in Hebrew, Aramaic, and Greek. [1]",
               "source": "https://example.org/languages",
               "sources": [{"url": "https://example.org/languages"}]}
        # docs absent (archive unavailable/load failure) -> web fallback
        with patch("organ.web_research.run_grounded_research", return_value=web), \
             patch("organ.consumer.open_answer.synthesize", return_value=sync):
            out = HandleGatesMixin._structured_open_answer(
                ctl, "How many languages was the Bible written in?")
        self.assertIsNotNone(out)
        self.assertIn("Hebrew, Aramaic, and Greek", out["value"])
        self.assertGreater(ctl.web_calls, 0)

        # docs loaded but no grounded answer -> web fallback
        ctl2 = self._OpenCtl()
        ctl2.docs = {"ctx": {}}
        ctl2._docs_answer_value = None
        with patch("organ.web_research.run_grounded_research", return_value=web), \
             patch("organ.consumer.open_answer.synthesize", return_value=sync):
            out2 = HandleGatesMixin._structured_open_answer(
                ctl2, "How many languages was the Bible written in?")
        self.assertIsNotNone(out2)
        self.assertGreater(ctl2.web_calls, 0)


class NonScriptureCacheTest(unittest.TestCase):
    def test_non_scripture_archive_never_returns_bool_index(self):
        ctx = {"doc": b"Plain conversation archive without book/verse structure. " * 40}
        q = "Where did Rachel move to after her recent relocation?"
        self.assertIsNone(S.answer(q, ctx))
        # The cached "not scripture" sentinel must stay a refusal on later
        # calls instead of being used as an Index (repeat-query crash).
        self.assertIsNone(S.answer(q, ctx))
        self.assertIs(ctx.get("_structured_qa_index"), False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
