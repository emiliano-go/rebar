"""Regression tests for the multi-turn agent fixes.

Covers two generic fixes without touching the mock-API environment:
1. long free-form text binds to content/message params, not the first string;
2. conversational chatter is dropped, not queued as a pending Unresolved.
"""
import os
import sys
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (ROOT, os.path.join(ROOT, "tool_system")):
    if path not in sys.path:
        sys.path.insert(0, path)

import bfcl_mt_agent as MT  # noqa: E402


def _method(name, properties, required, description=""):
    return MT.Method({
        "name": name,
        "description": description or name,
        "parameters": {"type": "dict", "properties": properties,
                       "required": required},
    })


MESSAGE = _method(
    "send_message",
    {"receiver_id": {"type": "string", "description": "the recipient id"},
     "message": {"type": "string", "description": "the message body"}},
    ["receiver_id", "message"])

ADD_CONTACT = _method(
    "add_contact",
    {"user_name": {"type": "string", "description": "the contact name"}},
    ["user_name"])


class BindGenericTest(unittest.TestCase):
    def test_long_text_binds_to_message_not_first_string(self):
        # "Latest Quarter Performance has been well." is the message body,
        # not a user name; with a receiver id present the long text must
        # land in `message`, never in the first string param.
        clause = ("send a message to USR005 saying "
                  "'Latest Quarter Performance has been well.'")
        agent = SimpleNamespace()
        args = MT.bind_generic(MESSAGE, clause, agent)
        self.assertIn("message", args)
        self.assertNotEqual(args.get("message"), "USR005")

    def test_short_literal_still_positional(self):
        clause = "add the contact 'John Levy'"
        args = MT.bind_generic(ADD_CONTACT, "add the contact 'John Levy'",
                               SimpleNamespace())
        self.assertEqual(args.get("user_name"), "John Levy")

    def test_content_param_detection(self):
        self.assertTrue(MT._is_content_param("message"))
        self.assertTrue(MT._is_content_param("content"))
        self.assertTrue(MT._is_content_param("comment_content"))
        self.assertFalse(MT._is_content_param("user_name"))
        self.assertFalse(MT._is_content_param("receiver_id"))


class ChatterTest(unittest.TestCase):
    def test_filler_is_chatter(self):
        for text in ("It's getting late here",
                     "Much appreciated!",
                     "I'm wrapping up my notes for the day",
                     "Hey there!",
                     "Please go ahead"):
            self.assertTrue(MT._looks_like_chatter(text), text)

    def test_request_is_not_chatter(self):
        for text in ("move the file to archive",
                     "count the lines in dev_summary.txt",
                     "book a flight to JFK",
                     "Please find the report.csv"):
            self.assertFalse(MT._looks_like_chatter(text), text)

    def test_statement_recognises_chatter(self):
        self.assertTrue(MT.is_statement("It's getting late here"))
        self.assertTrue(MT.is_statement("Much appreciated!"))


if __name__ == "__main__":
    unittest.main()
