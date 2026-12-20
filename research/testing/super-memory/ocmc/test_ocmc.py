#!/usr/bin/env python3
"""Unit tests for the OCMC closure checker, certificates and allocation.

Run: TMPDIR=/data/agent-work/tmp python3 -m unittest -v test_ocmc
"""
import unittest

import ocmc


def leaf(lid, status="unknown", cost=1, otype="entity", cert=None):
    lf = ocmc.Leaf(lid, otype, lid, cost, {"op": "lookup", "pattern": "x"})
    lf.checked = status != "unchecked"
    lf.status = status
    lf.cert = cert
    return lf


def pass_cert():
    return ocmc.Certificate("pass", records=[{"doc": "d", "line_no": 1, "text": "x", "span": [0, 1]}])


class ClosureTests(unittest.TestCase):
    def test_and_three_valued(self):
        tree = {"op": "AND", "children": [{"leaf": "a"}, {"leaf": "b"}]}
        lv = {"a": leaf("a", "pass", cert=pass_cert()), "b": leaf("b", "pass", cert=pass_cert())}
        self.assertTrue(ocmc.evaluate(tree, lv)[0])
        lv["b"] = leaf("b", "fail", cert=ocmc.Certificate("fail", missing=["m"]))
        self.assertFalse(ocmc.evaluate(tree, lv)[0])
        lv["b"] = leaf("b", "unknown", cert=ocmc.Certificate("unknown", audit=["a"]))
        self.assertIsNone(ocmc.evaluate(tree, lv)[0])

    def test_or_three_valued(self):
        tree = {"op": "OR", "children": [{"leaf": "a"}, {"leaf": "b"}]}
        lv = {"a": leaf("a", "fail", cert=ocmc.Certificate("fail", missing=["m"])),
              "b": leaf("b", "unknown", cert=ocmc.Certificate("unknown", audit=["a"]))}
        self.assertIsNone(ocmc.evaluate(tree, lv)[0])
        lv["b"] = leaf("b", "pass", cert=pass_cert())
        self.assertTrue(ocmc.evaluate(tree, lv)[0])
        lv["b"] = leaf("b", "fail", cert=ocmc.Certificate("fail", missing=["m"]))
        self.assertFalse(ocmc.evaluate(tree, lv)[0])

    def test_lying_leaf_cannot_close(self):
        # a pass without a certificate is not truthful and must stay unknown
        tree = {"op": "AND", "children": [{"leaf": "a"}, {"leaf": "b"}]}
        lv = {"a": leaf("a", "pass", cert=ocmc.Certificate("pass", records=[])),
              "b": leaf("b", "pass", cert=pass_cert())}
        self.assertIsNone(ocmc.evaluate(tree, lv)[0])
        self.assertFalse(ocmc.close(tree, lv).closed)

    def test_unchecked_leaf_is_unknown(self):
        tree = {"op": "AND", "children": [{"leaf": "a"}, {"leaf": "b"}]}
        lv = {"a": leaf("a", "pass", cert=pass_cert()), "b": leaf("b", "unchecked")}
        self.assertIsNone(ocmc.evaluate(tree, lv)[0])


class AllocationTests(unittest.TestCase):
    def tree(self):
        return {"op": "AND", "children": [
            {"op": "OR", "children": [{"leaf": "cheap"}, {"leaf": "expensive"}]},
            {"leaf": "other"},
        ]}

    def leaves(self):
        return {
            "cheap": leaf("cheap", "unchecked", cost=1),
            "expensive": leaf("expensive", "unchecked", cost=4),
            "other": leaf("other", "unchecked", cost=1),
        }

    def test_greedy_prefers_gain_per_cost(self):
        picks = ocmc.allocate(self.tree(), self.leaves(), 2, priors={"entity": 0.5})
        self.assertEqual(picks[0], "cheap")
        self.assertEqual(len(picks), 2)

    def test_budget_is_respected(self):
        picks = ocmc.allocate(self.tree(), self.leaves(), 4, priors={"entity": 0.5})
        cost = sum(self.leaves()[p].cost for p in picks)
        self.assertLessEqual(cost, 4)

    def test_lagrangian_stop(self):
        picks = ocmc.allocate(self.tree(), self.leaves(), 100, priors={"entity": 0.5}, lam=2.0)
        self.assertEqual(picks, [])

    def test_uniform_spends_equal_share(self):
        picks = ocmc.uniform(self.tree(), self.leaves(), 4)
        # two top-level obligations, share 2 each: one leaf from each group
        self.assertIn("cheap", picks)
        self.assertIn("other", picks)
        self.assertNotIn("expensive", picks)


class CertificateTests(unittest.TestCase):
    def test_truthful(self):
        self.assertTrue(ocmc.Certificate("pass", records=[{"doc": "d"}]).truthful())
        self.assertFalse(ocmc.Certificate("pass").truthful())
        self.assertTrue(ocmc.Certificate("fail", missing=["m"]).truthful())
        self.assertFalse(ocmc.Certificate("fail").truthful())
        self.assertTrue(ocmc.Certificate("unknown", audit=["a"]).truthful())


class AnswerTests(unittest.TestCase):
    def test_numeric_em(self):
        self.assertEqual(ocmc.em("5", "I have worked on five model kits"), 1)
        self.assertEqual(ocmc.em("14", "14 days. 15 days is also acceptable."), 1)
        self.assertEqual(ocmc.em("3", "3.5 weeks"), 0)

    def test_text_em(self):
        self.assertEqual(ocmc.em("Tomatoes", "tomatoes"), 1)
        self.assertEqual(ocmc.em("the suburbs", "suburbs"), 1)
        self.assertEqual(ocmc.em("bike", "car"), 0)

    def test_frontier_act(self):
        corpus = ocmc.Corpus([("s.md", "## 00 User\nI like tea.\n")])
        tree = {"op": "AND", "children": [{"leaf": "a"}, {"leaf": "b"}]}
        lv = {"a": leaf("a", "pass", cert=pass_cert()), "b": leaf("b", "unchecked")}
        cl = ocmc.close(tree, lv)
        self.assertEqual(cl.act, "expand")
        lv["b"] = leaf("b", "unknown", cert=ocmc.Certificate("unknown", audit=["a"]),
                       otype="judge")
        self.assertEqual(ocmc.close(tree, lv).act, "qualify")
        lv["b"] = leaf("b", "fail", cert=ocmc.Certificate("fail", missing=["m"]))
        self.assertEqual(ocmc.close(tree, lv).act, "abstain")


if __name__ == "__main__":
    unittest.main()
