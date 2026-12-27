import unittest

from training.mt_pipeline_data import evaluate, plan_edges


class PipelineRewardTests(unittest.TestCase):
    def test_exact_pipeline_reward(self):
        task = {"functions": [{"name": "a"}, {"name": "b"}],
                "plan": [{"tool": "a", "deps": []},
                         {"tool": "b", "deps": [0]}]}
        ev = evaluate(task, ["a", "b"], [[], [0]])
        self.assertTrue(ev["exact"])
        self.assertTrue(ev["valid"])
        self.assertEqual(ev["tool_f1"], 1.0)
        self.assertEqual(ev["dep_f1"], 1.0)
        self.assertGreater(ev["reward"], 1.9)

    def test_invalid_dependency_is_penalized(self):
        task = {"functions": [{"name": "a"}, {"name": "b"}],
                "plan": [{"tool": "a", "deps": []},
                         {"tool": "b", "deps": [0]}]}
        ev = evaluate(task, ["a", "b"], [[], [1]])
        self.assertFalse(ev["exact"])
        self.assertEqual(plan_edges(task["plan"]), {(1, 0)})
        self.assertLess(ev["reward"], 1.9)


if __name__ == "__main__":
    unittest.main()
