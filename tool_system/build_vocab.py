"""Generator: tool-owned declarations -> fixtures/vocab.json (Stage 2).

Reads `tool_system/registry/vocab_declarations.py` (the ONE place tool routing
vocabulary may live) and writes the artifact `tool_system/fixtures/vocab.json`
plus `vocab.json.sha256`. Output is deterministic: sorted keys, fixed indent,
no timestamps. Two fresh runs are byte-identical (proven by
`vocab_drift_test.py`).

Fails (exit 1, nothing written) when declarations are duplicated: same tool
named twice, or a verb/question-word listed twice in one bank.

Run: `.venv/bin/python tool_system/build_vocab.py [--check]`
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fixtures", "vocab.json")
HASH_OUT = OUT + ".sha256"
DECL = os.path.join(HERE, "registry", "vocab_declarations.py")


def load_declarations():
    spec = importlib.util.spec_from_file_location("vocab_declarations", DECL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_payload(mod):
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
    names = [t["name"] for t in mod.TOOLS]
    if len(names) != len(set(names)):
        errs.append("duplicate tool declarations for %r"
                    % sorted(n for n in names if names.count(n) > 1))
    if errs:
        raise ValueError("duplicate declarations: " + "; ".join(errs))
    tools = {t["name"]: t for t in mod.TOOLS}
    return {
        "CREATE_VERBS": banks["CREATE_VERBS"],
        "DELETE_VERBS": banks["DELETE_VERBS"],
        "EDIT_VERBS": banks["EDIT_VERBS"],
        "QUERY_VERBS": banks["QUERY_VERBS"],
        "question_words": banks["question_words"],
        # per-tool routing vocabulary, keyed by tool name (sorted by json dump)
        "tools": {n: tools[n] for n in sorted(tools)},
        "req_fields": dict(mod.REQ_FIELDS),
    }


def render(payload):
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv):
    check = "--check" in argv
    try:
        payload = build_payload(load_declarations())
    except ValueError as e:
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
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    with open(HASH_OUT, "w", encoding="utf-8") as f:
        f.write(digest + "  vocab.json\n")
    print("PASS build_vocab: wrote %s (%d tools, sha256 %s)" % (OUT, len(payload["tools"]), digest[:12]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
