#!/usr/bin/env python3
"""Schema-level baseline on the frozen held-out generalization suite.

The suite rows carry their own prior state, so this harness runs the production
deterministic agent over a fake mock env rather than a BFCL episode env.  It
compares predicted calls with the frozen target calls and reports exact-call,
chained-value correctness, and per-slice rates.  No BFCL episode labels are
read and no row data is written back into the suite.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, ROOT)

from organ.head_registry import apply_defaults  # noqa: E402

apply_defaults()

import bfcl_mt_agent as B  # noqa: E402
from mt_default_agent import MTDefaultAgent  # noqa: E402
from organ.dialogue_state import DialogueState  # noqa: E402
from organ.mt_schema_world import split_call  # noqa: E402

HARNESS_VERSION = "mt_generalization_eval.v1"


class _FakeInstance:
    """State-digest-safe mock instance for the production planner."""

    def __init__(self) -> None:
        self.calls = 0

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)

        def _call(*_args, **_kwargs):
            self.calls += 1
            return {"ok": True}

        return _call

    def __deepcopy__(self, memo):
        copy = type(self)()
        copy.calls = self.calls
        return copy


class _FakeEnv:
    def __init__(self, results=None, entry=None, category=None,
                 model_name=None) -> None:
        self.instances = {"fake": _FakeInstance()}
        self.results = dict(results or {})

    def execute(self, calls):
        out = []
        for raw in calls:
            name, _args = split_call(raw)
            out.append(self.results.get(name, {"ok": True}))
        return out


def _canon(calls: list[dict]) -> list[str]:
    return [json.dumps({"name": str(c.get("name") or ""),
                        "args": dict(c.get("args") or {})},
                       sort_keys=True, ensure_ascii=False, default=str)
            for c in calls]


def _predicted(steps) -> list[dict]:
    out = []
    for step in steps or []:
        if isinstance(step, str):
            step = [step]
        for raw in step or []:
            name, args = split_call(raw)
            if name:
                out.append({"name": name, "args": args})
    return out


def _run_row(row: dict) -> list[dict]:
    state = row.get("state") or {}
    results = {}
    for item in state.get("tool_history") or []:
        if isinstance(item, dict) and item.get("name"):
            results[str(item["name"])] = item.get("result")
    entry = {"id": "gen-eval", "involved_classes": []}
    with mock.patch.object(
            B, "Env",
            lambda entry=None, category=None, model_name=None:
            _FakeEnv(results, entry, category, model_name)):
        agent = MTDefaultAgent(entry, "eval", row.get("functions") or [])
    # Replay recorded prior calls through the production execution path so
    # every live field (last_result, history, typed values, pending) matches
    # what the agent would have after those turns.
    for item in state.get("tool_history") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        if not name:
            continue
        agent.turn_no = int(item.get("turn") or agent.turn_no or 1)
        try:
            agent.dialogue_state.turn = agent.turn_no
        except Exception:
            pass
        try:
            agent._note_execution(
                B.Call(name, dict(item.get("args") or {})),
                item.get("result"))
        except Exception:
            pass
    # Restore only frozen semantic fields that execution replay does not
    # synthesize; keep the live fields built above.
    try:
        frozen = DialogueState.from_dict(state)
    except Exception:
        frozen = None
    if frozen is not None:
        for attr in ("user_facts", "goal", "pending"):
            try:
                value = getattr(frozen, attr)
            except Exception:
                continue
            if value:
                try:
                    setattr(agent.dialogue_state, attr, value)
                except Exception:
                    pass
    try:
        agent.turn_no = max(0, int(state.get("turn") or agent.turn_no + 1) - 1)
    except Exception:
        agent.turn_no = 0
    steps = agent.turn(str(row.get("query") or ""))
    return _predicted(steps)


def _chain_value_ok(pred: list[dict], row: dict) -> bool:
    param = row.get("chained_param")
    target = (row.get("calls") or [{}])[0]
    if not param:
        return False
    want_name = str(target.get("name") or "")
    want_value = row.get("chained_value")
    for call in pred:
        if str(call.get("name")) != want_name:
            continue
        args = call.get("args") or {}
        if param in args and args.get(param) == want_value:
            return True
        # Alias-equivalent live key: e.g. `id` predicted for `tweet_id`.
        for key, value in args.items():
            if key != param and str(key).lower().endswith("id") and \
                    str(param).lower().endswith("id") and value == want_value:
                return True
    return False


def score(rows: list[dict], predictions: list[list[dict]]) -> dict:
    total = len(rows)
    exact = 0
    state = 0
    state_n = 0
    by_kind: dict[str, Counter] = {}
    by_domain: dict[str, Counter] = {}
    by_value: dict[str, Counter] = {}
    by_depth: dict[str, Counter] = {}
    by_alias: dict[str, Counter] = {}
    errors = Counter()

    for row, pred in zip(rows, predictions):
        target = row.get("calls") or []
        ex = _canon(pred) == _canon(target)
        exact += int(ex)
        good_state = None
        if row.get("kind") == "eval_result_chain":
            good_state = _chain_value_ok(pred, row)
            state_n += 1
            state += int(bool(good_state))
        else:
            good_state = ex
            state_n += 1
            state += int(ex)
        if not ex:
            if not pred:
                errors["empty"] += 1
            elif any(str(p.get("name")) != str(t.get("name"))
                     for p, t in zip(pred, target)):
                errors["wrong_tool"] += 1
            else:
                errors["wrong_args"] += 1
        for bucket, key in (
            (by_kind, str(row.get("kind"))),
            (by_domain, str(row.get("domain"))),
            (by_value, "control" if row.get("kind") != "eval_result_chain"
             else str(row.get("value_kind"))),
            (by_depth, str(row.get("state_depth"))),
            (by_alias, "alias" if str(row.get("match_kind")).startswith("alias")
             else "exact" if row.get("match_kind") == "exact" else "control"),
        ):
            c = bucket.setdefault(key, Counter())
            c["n"] += 1
            c["exact"] += int(ex)
            c["state"] += int(bool(good_state))

    def rate(counter: Counter, key: str) -> float:
        n = counter.get("n", 0)
        return round(counter.get(key, 0) / n, 4) if n else 0.0

    def table(bucket: dict[str, Counter]) -> dict:
        return {key: {"n": c.get("n", 0),
                      "exact_call": rate(c, "exact"),
                      "exact_state": rate(c, "state")}
                for key, c in sorted(bucket.items())}

    return {
        "rows": total,
        "exact_call": round(exact / total, 4) if total else 0.0,
        "exact_state": round(state / state_n, 4) if state_n else 0.0,
        "exact_call_count": exact,
        "exact_state_count": state,
        "by_kind": table(by_kind),
        "by_domain": table(by_domain),
        "by_value_kind": table(by_value),
        "by_depth": table(by_depth),
        "by_match_kind": table(by_alias),
        "errors": dict(errors),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--manifest", default="training/mt_generalization_split.json")
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args(argv)

    raw = open(args.suite, "rb").read()
    digest = hashlib.sha256(raw).hexdigest()
    manifest = json.load(open(args.manifest))
    expected = ((manifest.get("eval_suite") or {}).get("sha256") or "")
    if expected and expected != digest:
        raise SystemExit("suite hash mismatch: %s != %s" % (digest, expected))
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    predictions = []
    for index, row in enumerate(rows, 1):
        pred = _run_row(row)
        predictions.append(pred)
        if args.debug:
            print(json.dumps({
                "i": index, "domain": row.get("domain"),
                "kind": row.get("kind"),
                "value_kind": row.get("value_kind"),
                "depth": row.get("state_depth"),
                "query": row.get("query"),
                "target": row.get("calls"),
                "pred": pred,
            }, ensure_ascii=False))
    result = {
        "harness_version": HARNESS_VERSION,
        "suite": args.suite,
        "suite_sha256": digest,
        "rows": len(rows),
        "scoring": {
            "exact_call": "ordered name+args equality",
            "exact_state": "result_chain: chained value correct on target call; "
                           "control: exact call",
        },
        **score(rows, predictions),
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
