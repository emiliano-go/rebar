"""Holdout audit: text rows, jepa pair rows, and a schema it must refuse.

The bug this pins: a pair row has no ``text``/``target``, so the old audit
compared empty strings and reported 100% overlap on a clean split. A schema the
tool does not understand must be an error, not a leakage headline.

Run: python training/holdout_audit_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import holdout_audit as ha  # noqa: E402

ok = True
checks = 0


def check(name, cond, note=""):
    global ok, checks
    checks += 1
    ok = ok and bool(cond)
    print("%s %s%s" % ("PASS" if cond else "FAIL", name,
                       ("  [%s]" % str(note)[:180]) if note else ""))


def pair(a, b, op_a="", op_b="", relation="same_tool"):
    return {"text_a": a, "text_b": b, "op_a": op_a, "op_b": op_b,
            "relation": relation}


def main():
    # --- 1. the jepa pair schema is recognised, not compared as empty text ---
    val = [pair("ibuprofen dose at 9:30", "insulin dose at 5:45pm",
                "9:m=ibuprofen|t=9:30", "9:m=insulin|t=5:45pm"),
           pair("call ana", "call bob", "t=call|p=carla", "t=call|p=bob",
                "same_tool_diff_arg")]
    train = [pair("metformin dose at 8:00", "glargine dose at 6:00",
                  "9:m=metformin|t=8:00", "9:m=glargine|t=6:00"),
             pair("call carla", "call dan", "t=call|p=carla", "t=call|p=dan",
                  "same_tool_diff_arg")]
    stats = ha.audit(val, train)
    check("pair rows are audited as a pair schema",
          stats["schema"] == "pair", stats["schema"])
    check("a clean pair split is not reported as 100% text overlap",
          stats["text_overlap"] == 0 and stats["text_a_overlap"] == 0
          and stats["text_b_overlap"] == 0, stats)
    check("exact pair duplicates are counted separately",
          stats["pair_overlap"] == 0, stats["pair_overlap"])
    check("structured op overlap is visible even when text is clean",
          stats["op_overlap"] == 1, stats["op_overlap"])
    check("relation overlap is visible even when text is clean",
          stats["relation_overlap"] == 2, stats["relation_overlap"])
    check("target/skeleton are not claimed for pair rows",
          "target_overlap" not in stats and "skeleton_overlap" not in stats,
          stats.get("note"))

    # --- 2. a real duplicate is still found -----------------------------------
    dup = [pair("call ana", "call bob", "t=call|p=ana", "t=call|p=bob",
                "same_tool_diff_arg")]
    stats = ha.audit(dup, [pair("call ana", "call bob")])
    check("an exact pair duplicate is found",
          stats["pair_overlap"] == 1 and stats["text_a_overlap"] == 1
          and stats["text_b_overlap"] == 1, stats)

    # --- 3. an unknown schema is refused, never scored ------------------------
    unknown = [{"prompt": "hello", "completion": "world"}]
    try:
        ha.audit(unknown, unknown)
        refused = False
    except ha.SchemaError as exc:
        refused = "unsupported" in str(exc)
    check("an unknown row schema raises SchemaError", refused)

    mixed = [{"text": "a", "target": "b"}, {"prompt": "c"}]
    try:
        ha.detect_schema(mixed)
        mixed_refused = False
    except ha.SchemaError:
        mixed_refused = True
    check("a file mixing known and unknown rows is refused", mixed_refused)

    try:
        ha.audit(val, [{"text": "a", "target": "b"}])
        cross_refused = False
    except ha.SchemaError:
        cross_refused = True
    check("val and train of different schemas are refused", cross_refused)

    # --- 4. the text schema keeps its old contract ---------------------------
    text_val = [{"text": "turn on the light", "target": "set light on"},
                {"text": "new sentence", "target": "set fan on"}]
    text_train = [{"text": "Turn on the light.", "target": "set light on"}]
    stats = ha.audit(text_val, text_train)
    check("text rows still report text/target/skeleton overlap",
          stats["schema"] == "text" and stats["text_overlap"] == 1
          and stats["target_overlap"] == 1
          and stats["skeleton_overlap"] == 1, stats)
    check("clean text rows exclude the leaking one",
          len(ha.clean_rows(text_val, text_train)) == 1,
          ha.clean_rows(text_val, text_train))
    check("clean pair rows exclude a row with either side in train",
          len(ha.clean_rows(val, train)) == 2, len(ha.clean_rows(val, train)))

    print("\nholdout_audit_test: %s (%d checks)"
          % ("PASS" if ok else "FAIL", checks))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
