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

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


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

    def test_diff_write_composer(self):
        dummy = SimpleNamespace(
            _fs_instance=lambda: object(),
            _fs_cwd=lambda: ("documents",),
            _fs_files=lambda: [
                (("documents",), "file1.txt"),
                (("documents",), "file2.txt"),
                (("documents",), "file3.txt")],
            _fs_node=lambda path: SimpleNamespace(contents={
                "file1.txt": SimpleNamespace(content="old line"),
                "file2.txt": SimpleNamespace(content="new line"),
                "file3.txt": SimpleNamespace(content="other")}),
            method=lambda name: SimpleNamespace(name=name))
        plan = MT.MultiTurnAgent._fs_diff_write_plan(
            dummy,
            "Write the difference of the first two file into a new file "
            "call file5.txt.")
        self.assertEqual([c.name for c in plan],
                         ["diff", "touch", "echo"])
        self.assertEqual(plan[0].args, {
            "file_name1": "file1.txt", "file_name2": "file2.txt"})
        self.assertEqual(plan[1].args, {"file_name": "file5.txt"})
        self.assertEqual(plan[2].args, {
            "content": "- old line\n+ new line", "file_name": "file5.txt"})

    def test_populate_composer(self):
        dummy = SimpleNamespace(
            _fs_instance=lambda: object(),
            _fs_cwd=lambda: (),
            _fs_locations=lambda name, want_dir=None: [()],
            _fs_cd_calls=lambda target: [
                MT.Call("cd", {"folder": target[-1]})],
            method=lambda name: SimpleNamespace(name=name))
        plan = MT.MultiTurnAgent._fs_populate_plan(
            dummy,
            "Enter the folder and populate the 'WebDevProjects' folder with "
            "3 files:, 'styles.css', 'index.html', and 'script.js' with "
            "content 'Hello World!','Hi World!', 'Halo World!' in each")
        self.assertEqual([c.name for c in plan], [
            "cd", "touch", "echo", "touch", "echo", "touch", "echo"])
        self.assertEqual(plan[0].args, {"folder": "WebDevProjects"})
        self.assertEqual([c.args["file_name"] for c in plan[1::2]], [
            "styles.css", "index.html", "script.js"])
        self.assertEqual([c.args["content"] for c in plan[2::2]], [
            "Hello World!", "Hi World!", "Halo World!"])

    def test_tire_navigation_composer_chains_shop_address(self):
        dummy = SimpleNamespace(
            method=lambda name: SimpleNamespace(name=name))
        plan = MT.MultiTurnAgent._vehicle_tire_nav_plan(
            dummy,
            "Should I notice that my tire pressure falls below 40 psi, "
            "kindly provide me with directions to the nearest tire service "
            "center for prompt resolution.")
        self.assertEqual([c.name for c in plan], [
            "find_nearest_tire_shop", "set_navigation"])
        destination = plan[1].args["destination"]
        self.assertIsInstance(destination, MT.Ref)
        self.assertEqual((destination.index, destination.key),
                         (0, "shopLocation"))

    def test_stock_mean_composer_uses_named_fields(self):
        dummy = SimpleNamespace(
            instance_for=lambda name: SimpleNamespace(stocks={"AAPL": {
                "price": 227.16, "volume": 2.552,
                "MA(5)": 227.11, "MA(20)": 227.09}}),
            turn_text="Using the current details of the 'AAPL' stock")
        plan = MT.MultiTurnAgent._stock_mean_plan(
            dummy,
            "Using the current details of the 'AAPL' stock, calculate the "
            "average of price, trading volume, MA5, and MA20.")
        self.assertEqual(plan[0].name, "mean")
        self.assertEqual(plan[0].args["numbers"],
                         [227.16, 2.552, 227.11, 227.09])

    def test_watchlist_view_is_planned_before_add(self):
        work = [
            "I think it's time to add this company to my stock watchlist.",
            "If it is already on my watch list, list all the item in watchlists.",
        ]
        ordered = MT._watchlist_view_first(list(work))
        self.assertIn("list all", ordered[0])
        self.assertIn("add this company", ordered[1])

    def test_sector_watchlist_composer_adds_unwatched_stocks(self):
        dummy = SimpleNamespace(
            method=lambda name: SimpleNamespace(name=name),
            instance_for=lambda name: SimpleNamespace(
                stocks={"AAPL": {}, "GOOG": {}, "MSFT": {}, "NVDA": {}},
                watch_list=["NVDA"],
                get_available_stocks=lambda sector: {
                    "stock_list": ["AAPL", "GOOG", "MSFT", "NVDA"]}))
        plan = MT.MultiTurnAgent._sector_watchlist_plan(
            dummy,
            "I'd like to explore the technology sector. Compile a list of "
            "stock symbols and add all of them to my watchlist.")
        self.assertEqual(plan[0].name, "get_available_stocks")
        self.assertEqual([call.args["stock"] for call in plan[1:]],
                         ["AAPL", "GOOG", "MSFT"])


@unittest.skipUnless(HAVE_TORCH, "learned conversation head needs the project torch venv")
class ChatterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._prev = os.environ.get("REBAR_CONVERSATION_HEAD")
        os.environ["REBAR_CONVERSATION_HEAD"] = "1"

    @classmethod
    def tearDownClass(cls):
        if cls._prev is None: os.environ.pop("REBAR_CONVERSATION_HEAD", None)
        else: os.environ["REBAR_CONVERSATION_HEAD"] = cls._prev

    def test_filler_is_chatter(self):
        # The learned head is trained on open MASSIVE/MRDA/MultiWOZ social
        # utterances; these are representative held-out social forms.  Some
        # rare authored filler phrases remain a documented known gap.
        for text in ("Hey there!", "Thanks so much!"):
            self.assertTrue(MT._looks_like_chatter(text), text)

    def test_request_is_not_chatter(self):
        for text in ("move the file to archive",
                     "count the lines in dev_summary.txt",
                     "book a flight to JFK",
                     "Please find the report.csv"):
            self.assertFalse(MT._looks_like_chatter(text), text)

    def test_statement_recognises_chatter(self):
        self.assertTrue(MT.is_statement("Hey there!"))
        self.assertTrue(MT.is_statement("Thanks so much!"))

    def test_real_request_is_not_dropped(self):
        self.assertFalse(MT._looks_like_chatter(
            "Before embarking on this adventure, double-check that all the "
            "tires have been properly inflated."))


if __name__ == "__main__":
    unittest.main()
