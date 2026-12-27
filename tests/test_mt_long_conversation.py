import unittest

from organ.dialogue_state import DialogueState
from training.mt_synthesis import (
    LongConversationMT, verify_controller_row)


def _fn(name, required, desc):
    return {
        "name": name, "description": desc,
        "parameters": {
            "type": "object",
            "properties": {p: {"type": "string"} for p in required},
            "required": list(required),
        },
    }


class LongConversationTests(unittest.TestCase):
    def test_episode_has_contract_labels_and_flags(self):
        funcs = [
            _fn("read_file", ("file_name",), "Read a file"),
            _fn("write_file", ("file_name", "content"),
                "Write text to a file"),
            _fn("list_items", ("kind",), "List items"),
        ]
        gen = LongConversationMT(funcs, seed=7, max_turns=24)
        rows = gen.episode(length=20)
        self.assertEqual(len(rows), 20)
        flags = set()
        for row in rows:
            ok, why = verify_controller_row(row, funcs)
            self.assertTrue(ok, why)
            flags.update(row["metadata"]["flags"])
            restored = DialogueState.from_dict(row["state"])
            self.assertIn(restored.contract_version, (1,))
        for needed in ("missing_slot", "revision", "missing_method",
                       "goal_switch", "stale_reference", "tool_error",
                       "no_call"):
            self.assertIn(needed, flags)

    def test_synthesize_repeats_verified_episodes(self):
        funcs = [_fn("read_file", ("file_name",), "Read a file")]
        rows = LongConversationMT(funcs, seed=3).synthesize(
            count=2, length=12)
        self.assertEqual(len(rows), 24)
        self.assertTrue(all(verify_controller_row(r, funcs)[0]
                            for r in rows))


if __name__ == "__main__":
    unittest.main()
