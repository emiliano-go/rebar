import unittest

import torch

from model.function_planner import (
    FunctionPlannerConfig, FunctionPlannerHead, MODE_LABELS, SOURCE_LABELS)
from organ.dialogue_state import DialogueState
from training.mt_state_data import _dependencies


class MTStatePlannerTests(unittest.TestCase):
    def test_mode_head_has_four_classes(self):
        head = FunctionPlannerHead(FunctionPlannerConfig(
            enc_dim=8, hidden=4, param_dim=4, span_dim=4,
            max_tools=2, max_params=2, max_calls=1))
        self.assertEqual(head.mode_head.out_features, len(MODE_LABELS))
        self.assertEqual(MODE_LABELS,
                         ("call", "clarify", "no_call", "missing_function"))
        self.assertEqual(head.source_head.out_features, len(SOURCE_LABELS))
        self.assertEqual(SOURCE_LABELS,
                         ("dialogue", "ledger", "enum", "constant", "absent"))

    def test_state_dependencies_use_result_provenance(self):
        state = DialogueState()
        state.observe_user("look at order 7")
        state.record_call("get_order_details", {"order_id": 7},
                          {"order_id": 12346, "status": "open"})
        deps = _dependencies(state, {"args": {"order_id": 12346}})
        self.assertEqual(len(deps), 1)
        self.assertEqual(deps[0]["kind"], "order_id")
        self.assertEqual(deps[0]["producer"] if "producer" in deps[0]
                         else deps[0]["tool"], "get_order_details")


if __name__ == "__main__":
    unittest.main()
