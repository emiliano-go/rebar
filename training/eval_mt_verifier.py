"""Evaluate contract verifier agreement on audited open controller rows."""
from __future__ import annotations

import argparse
import json

from organ.dialogue_state import DialogueState
from organ.mt_schema_world import SchemaWorld
from organ.mt_verifier import MTVerifier


def evaluate(path: str, limit: int = 200) -> dict:
    n = gold_pass = adv_pass = 0
    by_mode = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            functions = row.get("functions") or []
            state = DialogueState.from_dict(row.get("state") or {})
            verifier = MTVerifier(SchemaWorld.from_offered(functions))
            mode = str(row.get("mode") or "call")
            calls = row.get("calls") or []
            verdict = verifier.verify_turn(
                state, str(row.get("query") or ""), calls, mode, functions)
            n += 1
            gold_pass += int(verdict.ok)
            by_mode.setdefault(mode, [0, 0])
            by_mode[mode][0] += int(verdict.ok)
            by_mode[mode][1] += 1
            # Adversarial: an unknown tool or an empty call must not pass.
            if mode == "call" and calls:
                bad = [dict(c) for c in calls]
                bad[0] = {"name": "__not_offered__", "args": {}}
                adv = verifier.verify_turn(
                    state, str(row.get("query") or ""), bad, mode, functions)
                adv_pass += int(adv.ok)
            if n >= limit:
                break
    return {"n": n, "gold_pass_rate": gold_pass / max(1, n),
            "adversarial_pass_rate": adv_pass / max(1, n),
            "modes": {k: {"pass": v[0], "n": v[1]}
                      for k, v in by_mode.items()}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rows")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    report = evaluate(args.rows, args.limit)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.json:
        from pathlib import Path
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
