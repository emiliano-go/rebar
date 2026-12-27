import unittest

from organ.dialogue_state import DialogueState
from training.mt_controller_data import label_row


def _fn(name, required=("file_name",), desc="Read a file"):
    return {
        "name": name,
        "description": desc,
        "parameters": {
            "type": "dict",
            "properties": {p: {"type": "string"} for p in required},
            "required": list(required),
        },
    }


class ControllerDataTests(unittest.TestCase):
    def test_labels_call_and_argument_sources(self):
        state = DialogueState()
        state.observe_user("read notes")
        row = {
            "source": "open-single",
            "query": "Please read notes.txt now",
            "functions": [_fn("read_file"), _fn("write_file")],
            "calls": [{"name": "read_file",
                       "args": {"file_name": "notes.txt"}}],
            "state": state.to_dict(),
        }
        out = label_row(row)
        self.assertEqual(out["mode"], "call")
        self.assertEqual(out["user_act"], "request")
        self.assertEqual(out["arg_sources"][0]["file_name"], "current_span")
        self.assertEqual(out["mutating"], [False])

    def test_clarify_without_missing_slot_is_no_call(self):
        state = DialogueState()
        row = {
            "source": "open-single", "query": "Could you help?",
            "functions": [_fn("read_file")],
            "calls": [], "mode": "clarify",
            "state": state.to_dict(),
        }
        self.assertEqual(label_row(row)["mode"], "no_call")
        state.observe_user("book it")
        state.set_goal("book it", required=("file_name",))
        state.add_pending("book it", missing=("file_name",))
        row["state"] = state.to_dict()
        self.assertEqual(label_row(row)["mode"], "need_slot")

    def test_ledger_entity_and_dependency_labels(self):
        state = DialogueState()
        state.observe_user("list")
        state.record_call("list_files", {}, {"file_name": ["alpha.txt"]})
        state.observe_user("read it")
        row = {
            "source": "open-single", "query": "read it",
            "functions": [_fn("read_file")],
            "calls": [{"name": "read_file",
                       "args": {"file_name": "alpha.txt"}}],
            "state": state.to_dict(),
        }
        out = label_row(row)
        self.assertEqual(out["arg_sources"][0]["file_name"],
                         "ledger_entity")
        self.assertEqual(out["dependencies"][0]["method"], "list_files")


if __name__ == "__main__":
    unittest.main()
