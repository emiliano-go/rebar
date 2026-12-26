#!/usr/bin/env python3
"""Model-side repo-review loop gates (no harness needed)."""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from repo_agent import turn  # noqa: E402

TOOLS = [
    {"type": "function", "function": {
        "name": "repo_clone", "description": "Clone a git repository URL.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"}, "dest": {"type": "string"}},
            "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "repo_tree", "description": "List files in a cloned repository.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "repo_read", "description": "Read one text file with line numbers.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "file": {"type": "string"}},
            "required": ["path", "file"]}}},
]

FILES = {
    "pkg/api.py": "from .service import Service\nclass Api:\n    def handle(self): return self.s\n",
    "pkg/service.py": "from .store import Store\nclass Service:\n    def __init__(self, s): self.s = s\n",
    "pkg/store.py": "class Store:\n    def get(self, k): return k\n",
    "pkg/cli.py": "from .api import Api\nif __name__ == '__main__':\n    main()\n",
}


def _text(r):
    return r["content"][0]["text"]


class Host:
    def __init__(self):
        self.calls = []

    def call(self, name, args):
        self.calls.append(name)
        if name == "repo_clone":
            return {"content": [{"type": "text",
                                 "text": json.dumps({"path": "/tmp/x"})}]}
        if name == "repo_tree":
            return {"content": [{"type": "text", "text": "\n".join(FILES)}]}
        if name == "repo_read":
            body = FILES[args["file"]]
            numbered = "".join("%d: %s" % (i, line)
                               for i, line in enumerate(body.splitlines(True), 1))
            return {"content": [{"type": "text", "text": numbered}]}
        raise AssertionError(name)


class Ctl:
    def __init__(self):
        self.data = tempfile.mkdtemp()
    def _settings_load(self):
        return {}


def main():
    ctl, host = Ctl(), Host()
    text = "clone /tmp/demo and give me an architectural overview of the codebase"
    messages = [{"role": "user", "content": text}]
    final = None
    for _ in range(20):
        got = turn(ctl, text, TOOLS, messages)
        assert got is not None, "agent fell through"
        calls = got.get("tool_calls") or []
        if not calls:
            final = got.get("content") or ""
            break
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        for call in calls:
            fn = call["function"]
            out = _text(host.call(fn["name"], json.loads(fn["arguments"])))
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": out})
    assert final, "no final answer"
    assert host.calls[0] == "repo_clone"
    assert host.calls[1] == "repo_tree"
    assert host.calls.count("repo_read") == len(FILES), host.calls
    assert "**Overview**" in final and "**How it works**" in final
    assert "**Assessment**" in final and "Dependency direction" in final
    assert "pkg/api.py" in final and "pkg/cli.py" in final
    assert "entry point" in final and "depends on" in final
    assert turn(ctl, "hello", TOOLS, [{"role": "user", "content": "hello"}]) is None
    print("REPO-AGENT-TEST PASS calls=%d" % len(host.calls))

    ctl2, host2 = Ctl(), Host()
    text2 = ("clone /tmp/demo and give me a simple, non-technical overview "
             "of the codebase")
    messages2 = [{"role": "user", "content": text2}]
    simple = None
    for _ in range(20):
        got = turn(ctl2, text2, TOOLS, messages2)
        assert got is not None
        calls = got.get("tool_calls") or []
        if not calls:
            simple = got.get("content") or ""
            break
        messages2.append({"role": "assistant", "content": "",
                          "tool_calls": calls})
        for call in calls:
            fn = call["function"]
            out = _text(host2.call(fn["name"], json.loads(fn["arguments"])))
            messages2.append({"role": "tool", "tool_call_id": call["id"],
                              "content": out})
    assert simple and "**In plain English**" in simple
    assert "Dependency direction" not in simple
    assert "dataclass" not in simple
    print("REPO-AGENT-SIMPLE PASS calls=%d" % len(host2.calls))


if __name__ == "__main__":
    main()
