"""Offline checks for the central turn-intent router."""
import tempfile

from organ import turn_intent


class Ctl:
    def __init__(self):
        self.data = tempfile.mkdtemp()
        self._settings_load = lambda: {}


TOOLS = [{
    "type": "function",
    "function": {
        "name": "repo_clone",
        "description": "Clone a repository",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"}}},
    },
}]


def check(text, intent, style, handler, target=""):
    decision = turn_intent.route(
        Ctl(), text, TOOLS, [{"role": "user", "content": text}],
        mcp_available=True)
    assert decision["intent"] == intent, (text, decision)
    assert decision["style"] == style, (text, decision)
    assert decision["handler"] == handler, (text, decision)
    if target:
        assert decision["target"] == target, (text, decision)
    return decision


def main():
    check("clone /tmp/rebar-arch-fixture and give me a technical "
          "architecture overview of the codebase",
          "repo_review", "technical", "repo_review", "/tmp/rebar-arch-fixture")
    check("clone /tmp/rebar-arch-fixture and explain it to me like I am "
          "a manager, no jargon",
          "repo_review", "simple", "repo_review", "/tmp/rebar-arch-fixture")
    # Paraphrase with no simple-style keyword: the style classifier must catch
    # it, and the intent classifier must still route to repo review.
    check("clone /tmp/rebar-arch-fixture and give me the dummy version",
          "repo_review", "simple", "repo_review", "/tmp/rebar-arch-fixture")
    check("summarize this article", "summarize", "technical", "core")
    check("read the file /tmp/x using the available tool",
          "file", "technical", "harness_tools", "/tmp/x")
    check("write a python function to parse json",
          "code", "technical", "harness_tools")
    check("help me plan a trip to Japan", "plan", "technical", "core")
    check("make this simpler: explain the module boundaries",
          "explain", "simple", "core")
    print("TURN-INTENT-TEST PASS")


if __name__ == "__main__":
    main()
