"""Generator: the rebar-mcp registry -> fixtures/vocab.json (Stage 2).

Per-tool routing vocabulary belongs to the tools, so it is read from
`tools_registry.json` in the rebar-mcp checkout this engine serves
(`core_py.paths.BUNDLED`, or `REBAR_REGISTRY_FILE` when redirected). Only the
global verb banks stay in this repository, in
`tool_system/registry/vocab_declarations.py`, because they are engine grammar
shared by every tool.

The output is deterministic: sorted keys, fixed indent, no timestamps. Two
fresh runs are byte-identical (proven by `tool_system/vocab_drift_test.py`).

Fails (exit 1, nothing written) when the input is malformed or duplicated:
the same tool named twice, or a verb/question-word listed twice in one bank.

Run: `python3 tool_system/build_vocab.py [--check]`
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "fixtures", "vocab.json")
HASH_OUT = OUT + ".sha256"
DECL = os.path.join(HERE, "registry", "vocab_declarations.py")

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def load_declarations():
    spec = importlib.util.spec_from_file_location("vocab_declarations", DECL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def registry_path():
    from core_py import paths
    return os.environ.get("REBAR_REGISTRY_FILE") or paths.BUNDLED


def load_tools(path=None):
    """The tool entries of the served registry, as the engine reads them."""
    path = path or registry_path()
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    tools = raw["tools"] if isinstance(raw, dict) else raw
    if not isinstance(tools, list):
        raise ValueError("registry %s has no tools list" % path)
    return tools


def _tool_declaration(t):
    """One tool's routing vocabulary, in the shape the artifact carries.

    `required` is the tool's create-gate declaration. It is omitted when the
    tool requires nothing, so the artifact stays exactly what the registry
    says rather than gaining empty keys.
    """
    out = {
        "name": t["name"],
        "keywords": list(t.get("keywords") or []),
        "strong": list(t.get("strong_keywords") or []),
        "nouns": dict(t.get("nouns") or {}),
    }
    if t.get("required"):
        out["req_fields"] = list(t["required"])
    if t.get("field_labels"):
        out["field_labels"] = dict(t["field_labels"])
    return out


def build_payload(mod, tools=None):
    banks = {
        "CREATE_VERBS": list(mod.CREATE_VERBS),
        "EDIT_VERBS": list(mod.EDIT_VERBS),
        "DELETE_VERBS": list(mod.DELETE_VERBS),
        "QUERY_VERBS": list(mod.QUERY_VERBS),
        "question_words": list(mod.QUESTION_WORDS),
    }
    errs = []
    for name, vals in banks.items():
        seen, dup = set(), set()
        for v in vals:
            if v in seen:
                dup.add(v)
            seen.add(v)
        if dup:
            errs.append("%s duplicates %r" % (name, sorted(dup)))
    tools = [_tool_declaration(t) for t in (tools or [])]
    names = [t["name"] for t in tools]
    if len(names) != len(set(names)):
        errs.append("duplicate tool declarations for %r"
                    % sorted(n for n in names if names.count(n) > 1))
    if errs:
        raise ValueError("duplicate declarations: " + "; ".join(errs))
    by_name = {t["name"]: t for t in tools}
    return {
        "CREATE_VERBS": banks["CREATE_VERBS"],
        "DELETE_VERBS": banks["DELETE_VERBS"],
        "EDIT_VERBS": banks["EDIT_VERBS"],
        "QUERY_VERBS": banks["QUERY_VERBS"],
        "question_words": banks["question_words"],
        # per-tool routing vocabulary, keyed by tool name (sorted by json dump)
        "tools": {n: by_name[n] for n in sorted(by_name)},
        "req_fields": {n: list(t["req_fields"]) for n, t in by_name.items()
                       if t.get("req_fields")},
    }


def render(payload):
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv):
    check = "--check" in argv
    try:
        payload = build_payload(load_declarations(), load_tools())
    except (OSError, ValueError, KeyError) as e:
        print("FAIL build_vocab: %s" % e, file=sys.stderr)
        return 1
    text = render(payload)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if check:
        cur = open(OUT, encoding="utf-8").read() if os.path.exists(OUT) else ""
        if cur != text:
            print("FAIL build_vocab --check: %s differs from fresh build" % OUT)
            return 1
        print("PASS build_vocab --check: artifact in sync (sha256 %s)" % digest[:12])
        return 0
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(HASH_OUT, "w", encoding="utf-8") as fh:
        fh.write(digest + "\n")
    print("wrote %s (sha256 %s)" % (OUT, digest[:12]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
