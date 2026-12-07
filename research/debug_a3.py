"""Debug the A3 verification drop classes - print the actual responses."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tool_system"))
os.environ["REBAR_TOTEM"] = "0"

import intent_data as idata  # noqa: E402

cases = [
    ("log my {m} dose at {t}", {"m": "amoxicillin", "t": "8am"}),
    ("log my {m} dose at {t}", {"m": "amoxicillin", "t": "10:00"}),
    ("log my {m} dose at {t}", {"m": "ibuprofen", "t": "8am"}),
    ("log my {m} dose at {t}", {"m": "insulin", "t": "8am"}),
    ("i spent {n} dollars on {b}", {"n": 25, "b": "lunch"}),
    ("i spent {n} dollars on {b}", {"n": 25, "b": "coffee"}),
    ("i spent {n} dollars on {b}", {"n": 25, "b": "tuna"}),
    ("mark {a} as bought", {"a": "milk"}),
    ("mark {a} as bought", {"a": "bananas"}),
    ("remove {a} from my shopping list", {"a": "bananas"}),
    ("add {a} to my shopping list", {"a": "bananas"}),
    ("add {a} to my shopping list", {"a": "coffee"}),
    ("remember that my {c} is {v}", {"c": "gym", "v": "Fitness One"}),
    ("remember that my {c} is {v}", {"c": "wifi", "v": "net5"}),
]
for canon, kw in cases:
    ctl = idata._fresh_ctl("/tmp/rebar_dbg_a3")
    text = canon.format(**kw)
    r = ctl.handle(text)
    ok = idata.verify_combo(canon, kw)
    pend = getattr(ctl, "pending", None) or {}
    print("%-45s ok=%s" % (text, ok))
    print("    resp: %s" % json.dumps(
        {k: r.get(k) for k in ("status", "tool", "action", "reason")}))
    rec = r.get("record")
    if rec:
        print("    rec:  %s" % json.dumps(rec))
    if r.get("status") == "pending_confirm":
        print("    pend: %s" % json.dumps(pend))
