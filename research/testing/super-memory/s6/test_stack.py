#!/usr/bin/env python3
"""Unit tests for the S6 glue: determinism, leakage invariance, contradictions.

Run: TMPDIR=/data/agent-work/tmp python3 -m unittest -v test_stack
"""
import copy
import unittest

import stack


def rows(n=8):
    cases, saved, indep = stack.load_inputs()
    return stack.condition_rows(cases, saved, indep, "baseline")[:n]


class LeakageTests(unittest.TestCase):
    def test_gates_ignore_gold_and_labels(self):
        # Poison every evaluation-only field: gate decisions must not move.
        for ctx in rows(5):
            clean = stack.run_row(ctx, with_baes=False)
            bad = copy.deepcopy(ctx)
            bad.gold = "__POISON__"
            bad.answer_session_ids = ["__POISON__"]
            bad.gold_sids = {"__POISON__"}
            bad.saved = dict(bad.saved, em=1, f1=1.0, judge_label=True,
                             correct=1, contains_gold=1)
            bad.indep = {"indep_label": "yes", "local_label": "yes"}
            poisoned = stack.run_row(bad, with_baes=False)
            for gate in ("asc", "iimt", "cea", "ocmc", "cea_iimt", "ocmc_iimt"):
                self.assertEqual(
                    (clean["gates"][gate]["passed"],
                     clean["gates"][gate]["reason"]),
                    (poisoned["gates"][gate]["passed"],
                     poisoned["gates"][gate]["reason"]),
                    "%s changed under poisoning on %s" % (gate, ctx.qid))

    def test_cea_full_is_the_leaky_one(self):
        # Its J level reads the judge label, so poisoning may change it.
        ctx = rows(1)[0]
        bad = copy.deepcopy(ctx)
        bad.saved = dict(bad.saved, em=1, judge_label=True)
        bad.indep = {"local_label": "yes"}
        a = stack.gate_cea_full(ctx, stack.flat_retrieval(ctx))
        b = stack.gate_cea_full(bad, stack.flat_retrieval(bad))
        self.assertIsInstance(a.passed, bool)
        self.assertIsInstance(b.passed, bool)


class DeterminismTests(unittest.TestCase):
    def test_same_row_same_certificates(self):
        ctx = rows(1)[0]
        a = stack.run_row(ctx, with_baes=False)
        b = stack.run_row(ctx, with_baes=False)
        for gate in ("asc", "iimt", "cea", "ocmc", "cea_iimt", "ocmc_iimt"):
            self.assertEqual(a["gates"][gate]["passed"],
                             b["gates"][gate]["passed"])
            self.assertEqual(a["gates"][gate]["reason"],
                             b["gates"][gate]["reason"])
        self.assertEqual(a["arms"], b["arms"])
        self.assertEqual(a["retrieval"]["iimt"], b["retrieval"]["iimt"])


class MechanismTests(unittest.TestCase):
    def test_iimt_taint_removes_outdated_on_update_row(self):
        cases, saved, indep = stack.load_inputs()
        ku = [c for c in cases if c["question_type"] == "knowledge-update"][:6]
        seen_taint = False
        for case in ku:
            ctx = stack.build_ctx(case, saved, indep)
            ret = stack.iimt_retrieval(ctx)
            if ret["n_versions"] >= 2:
                self.assertFalse(set(ret["got"]) & set(ret["tainted"]))
                seen_taint = seen_taint or bool(ret["tainted"])
        self.assertTrue(seen_taint)

    def test_ocmc_or_certificate_contradiction(self):
        # OCMC's OR returns every child certificate, including failed ones,
        # while sound() rechecks them all: closed rows can be unsound.
        found = 0
        for ctx in rows(40):
            g = stack.gate_ocmc(ctx, stack.flat_retrieval(ctx))
            if g.detail.get("closed_unsound"):
                found += 1
                self.assertFalse(g.detail["cert_pass"])
                self.assertFalse(g.detail["sound"])
        self.assertGreater(found, 0)

    def test_jame_triple_bounds(self):
        for ctx in rows(5):
            ret = stack.iimt_retrieval(ctx)
            tri = stack.jame_triple(ctx, ret["got"])
            if tri["I"] is not None:
                self.assertGreaterEqual(tri["I"], 0.0)
                self.assertLessEqual(tri["I"], 1.0)
            self.assertIn(tri["E_tier"], ("T0", "T1", "T2", "T3"))


if __name__ == "__main__":
    unittest.main()
