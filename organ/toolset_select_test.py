"""Parity tests: the Rust toolset organ and the Python fallback agree.

The fallback exists for a checkout without a built library, so it has to be
the *same* organ: this test trains a small model through the C ABI, saves it,
reads the file back with the pure-Python implementation and compares scores,
set selection and ranking.  Skipped when the library is absent.
"""
import os
import random
import tempfile
import unittest

from organ.toolset_select import (
    ToolSetSelector, ToolSetUnavailable, rust_available, spec_tokens,
    text_tokens,
)


class ToolSetParityTest(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(11)
        self.tmp = tempfile.mkdtemp(prefix="toolset-parity-")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _train_small(self):
        sel = ToolSetSelector(backend="rust", dim=16, buckets=128, max_set=4)
        names = ["search the web", "fetch a page", "send an email",
                 "read the calendar", "create an event", "translate text"]
        ids = [sel.intern_tool(text_tokens(n)) for n in names]
        for _ in range(30):
            edge = self.rng.sample(ids, self.rng.choice([2, 2, 3]))
            sel.add_hyperedge(edge)
        for i in range(24):
            menu = list(ids)
            gold = self.rng.sample(ids, self.rng.choice([1, 2]))
            q = text_tokens("please do task %d" % i)
            sel.add_example(q, menu, gold)
        sel.train(epochs=6, lr=0.2, seed=3)
        path = os.path.join(self.tmp, "model.bin")
        sel.save(path)
        return sel, ids, path

    @unittest.skipUnless(rust_available(), "librebar_organ.so not built")
    def test_rust_and_python_score_identically(self):
        rust, ids, path = self._train_small()
        try:
            py = ToolSetSelector(backend="python", path=path)
            for _ in range(25):
                q = text_tokens("do something with the calendar")
                size = self.rng.choice([1, 2, 3])
                members = self.rng.sample(ids, size)
                a = rust.score_set(q, members)
                b = py.score_set(q, members)
                self.assertAlmostEqual(a, b, places=4,
                                       msg="set %r: rust %r python %r"
                                           % (members, a, b))
        finally:
            rust.close()

    @unittest.skipUnless(rust_available(), "librebar_organ.so not built")
    def test_rust_and_python_select_and_rank_identically(self):
        rust, ids, path = self._train_small()
        try:
            py = ToolSetSelector(backend="python", path=path)
            q = text_tokens("find the meeting and email the page")
            menu = ids
            rs = rust.select(q, menu, k=2, top_n=4)
            ps = py.select(q, menu, k=2, top_n=4)
            self.assertEqual([s for s, _ in rs], [s for s, _ in ps])
            for (_, a), (_, b) in zip(rs, ps):
                self.assertAlmostEqual(a, b, places=4)
            rr = rust.rank(q, menu, k=2, beam=4)
            pr = py.rank(q, menu, k=2, beam=4)
            self.assertEqual([t for t, _ in rr], [t for t, _ in pr])
        finally:
            rust.close()

    def test_python_fallback_refuses_training(self):
        m = ToolSetSelector.__new__(ToolSetSelector)
        m.backend = "python"
        m._py_model = None
        with self.assertRaises(ToolSetUnavailable):
            m.train(epochs=1)

    def test_spec_tokens_reads_function_dict_and_triple(self):
        spec = {"name": "getWeather", "description": "weather for a city",
                "parameters": {"properties": {"city": {"type": "string",
                                                       "description": "city name"}}}}
        a = spec_tokens(spec)
        b = spec_tokens((spec, {}, []))
        self.assertEqual(a, b)
        self.assertTrue(a)


if __name__ == "__main__":
    unittest.main()
