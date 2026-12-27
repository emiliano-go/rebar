"""Audit controller rows for contract, source, and eval-function leakage."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from organ.mt_state_contract import validate_state_dict
from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name
from training.mt_controller_data import ALLOWED_SOURCES


def audit(paths: list[str], eval_data: str = "") -> dict:
    exclude = set(bfcl_eval_function_names(eval_data)) if eval_data else set()
    reverse = {sanitize_tool_name(n): n for n in exclude}
    out = {"rows": 0, "kept": 0, "rejected": 0, "reasons": Counter(),
           "modes": Counter(), "sources": Counter()}
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                out["rows"] += 1
                try:
                    row = json.loads(line)
                except Exception:
                    out["rejected"] += 1
                    out["reasons"]["bad_json"] += 1
                    continue
                reasons = []
                source = str(row.get("source") or "")
                out["sources"][source] += 1
                if source not in ALLOWED_SOURCES:
                    reasons.append("source_not_allowed")
                names = {str(f.get("name")) for f in row.get("functions") or []
                         if isinstance(f, dict) and f.get("name")}
                if names & exclude or {sanitize_tool_name(n) for n in names} & set(reverse):
                    reasons.append("eval_overlap")
                state = row.get("state") or {}
                reasons.extend("state:" + e for e in validate_state_dict(state))
                mode = str(row.get("mode") or "")
                if mode not in (
                        "call", "no_call", "need_slot", "need_method",
                        "repair", "clarify", "direct"):
                    reasons.append("bad_mode")
                if mode in ("no_call", "need_slot", "need_method",
                            "clarify", "direct"):
                    if row.get("calls"):
                        reasons.append("no_call_has_calls")
                if mode == "call" and not row.get("calls"):
                    reasons.append("call_has_no_calls")
                if reasons:
                    out["rejected"] += 1
                    out["reasons"].update(reasons)
                else:
                    out["kept"] += 1
                    out["modes"][str(row.get("mode"))] += 1
    out["reasons"] = dict(out["reasons"])
    out["modes"] = dict(out["modes"])
    out["sources"] = dict(out["sources"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--eval-data", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    report = audit(args.inputs, args.eval_data)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    return 0 if report["rejected"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
