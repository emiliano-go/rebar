#!/usr/bin/env python3
"""BFCL v4 with each single-turn request run as a graph turn (scripts/graph_eval).

Adapter, not a new scorer. The baseline planner/binder (tool_system/bfcl_official.py,
run_single_turn) still produces every call; its output is unchanged and the official
checker (bfcl_eval ast_checker) still decides every score. Per row:

  turn_start   request text, category, row id                       (TraceLog)
  decision     input_head.plan_calls: the baseline's proposed calls
  PlanDelta    one read node per proposed call, run by the Executor
               bfcl.check_call: known function, required and known arguments
  graph/event  delta, observations, executor node events
  turn_end     official verdict and rendered calls

The executor result is observed only, never used to edit or drop a call, so the
graph-routed scores equal the baseline's by construction.

Multi-turn runs through the graph decision loop (mt_graph.py, --mt-mode). Web search
and memory run through the
baseline runner unchanged and are marked baseline-only in the summary.

Usage (venv python):
  scripts/graph_eval/bfcl_graph.py --run NAME [--limit N] [--categories a,b]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

common.setup_env()

import bfcl_v4_official as V4  # noqa: E402
import bfcl_official as V3  # noqa: E402

from organ.graph.contracts import PlanDelta, TaskNode  # noqa: E402
from organ.graph.executor import (Budgets, Catalogue, Executor, Operation,  # noqa: E402
                                  OrganResult)
from organ.graph.journal import Journal  # noqa: E402
from organ.graph.store import EvidenceStore  # noqa: E402
from organ.graph.trace import TraceLog  # noqa: E402

GRAPH_CATEGORIES = frozenset(V4.SINGLE_TURN)
OP_CHECK = "bfcl.check_call"
CHECK_PARAMS = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
    "required": ["name", "arguments"],
}


class Session:
    """Routing state for one category: which row is current and what it proposed."""

    def __init__(self, category: str, run_dir: Path, trace: TraceLog) -> None:
        self.category = category
        self.run_dir = run_dir
        self.trace = trace
        self.turns: dict[str, object] = {}
        self.proposals: dict[str, list[dict]] = {}
        self.specs: dict[str, dict] = {}
        self.current: str | None = None
        self.started = 0
        self.progress = None

    def open_row(self, row_id: str, request: str) -> None:
        self.turns[row_id] = self.trace.turn(f"{self.category}:{row_id}",
                                             category=self.category, row_id=row_id,
                                             request=request)
        self.proposals[row_id] = []
        self.current = row_id
        self.started += 1
        if self.progress and self.started % 25 == 0:
            self.progress("row %s %d" % (self.category, self.started))

    def capture(self, name: str, args: dict, spec: dict) -> None:
        if self.current is None:
            return
        self.proposals[self.current].append({"name": name, "arguments": args})
        self.specs.setdefault(name, spec)


ACTIVE: list[Session | None] = [None]


def _install_hooks() -> None:
    """Wrap baseline hooks by module attribute. The official checker is wrapped, not replaced."""
    orig_user_text = V3.user_text
    orig_render = V3.render_call
    # Imported after the baseline's path setup: bfcl_eval comes from the v4 package.
    from bfcl_eval.eval_checker.ast_eval import ast_checker as _ast_mod

    def user_text(inst):
        text = orig_user_text(inst)
        session = ACTIVE[0]
        if session is not None:
            session.open_row(str(inst.get("id")), text[:2000])
        return text

    def render_call(name, args, spec, language):
        session = ACTIVE[0]
        if session is not None:
            session.capture(name, json.loads(json.dumps(args, default=str)), spec)
        return orig_render(name, args, spec, language)

    V3.user_text = user_text
    V3.render_call = render_call
    # The official checker is not wrapped: run_single_turn imports it per call.


def _check_call(spec: dict | None, arguments: dict) -> OrganResult:
    if spec is None:
        return OrganResult(status="rejected", reason="unknown_function")
    params = spec.get("parameters") or {}
    props = set((params.get("properties") or {}).keys())
    required = list(params.get("required") or [])
    supplied = arguments.get("arguments") or {}
    missing = [r for r in required if r not in supplied]
    unknown = sorted(k for k in supplied if props and k not in props)
    value = {"function": arguments.get("name"), "missing_required": missing,
             "unknown_args": unknown}
    if missing or unknown:
        return OrganResult(status="rejected", value=value,
                           reason="missing_required" if missing else "unknown_argument")
    return OrganResult(status="ok", value=value)


def _route_row(session: Session, row_id: str, row: dict) -> None:
    """Run one row's proposals through the executor, then close its turn."""
    turn = session.turns.pop(row_id)
    proposals = session.proposals.pop(row_id, [])
    journal = Journal()
    try:
        if proposals:
            turn.decision("input_head", "plan_calls", chosen=[p["name"] for p in proposals],
                          reason="baseline planner/binder proposal (stand-in head)")
            nodes = tuple(TaskNode(id="c%d" % i, operation=OP_CHECK,
                                   arguments={"name": p["name"], "arguments": p["arguments"]})
                          for i, p in enumerate(proposals))

            def invoke(arguments: dict) -> OrganResult:
                return _check_call(session.specs.get(arguments.get("name")), arguments)

            catalogue = Catalogue([Operation(name=OP_CHECK, parameters=CHECK_PARAMS,
                                             access="read", invoke=invoke,
                                             producer="bfcl-declared-params")])
            budgets = Budgets(max_fanout=64, max_distinct_operations_per_delta=3)
            executor = Executor(catalogue, EvidenceStore(), budgets, journal=journal,
                                trace=turn)
            executor.execute(PlanDelta(turn_id=turn.turn_id, planner_step=0, add_nodes=nodes))
        else:
            turn.decision("input_head", "plan_calls", chosen=[],
                          reason="baseline planner proposed no call")
            turn.event("executor", "skipped", reason="no_proposals")
    except Exception as exc:  # the row still closes; the failure is in the trace
        turn.event("adapter", "executor_error", error=type(exc).__name__,
                   message=str(exc)[:300])
    finally:
        turn.event("adapter", "verdict", valid=bool(row.get("valid")),
                   error_type=row.get("error_type", ""), status=row.get("status"))
        out_dir = session.run_dir / "journal" / session.category
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / ("%s.jsonl" % row_id)).write_text(journal.to_jsonl(), encoding="utf-8")
        turn.close(outcome="pass" if row.get("valid") else "fail",
                   answer=json.dumps(row.get("calls", []), ensure_ascii=False,
                                     default=str)[:2000])


def _run_graph_category(category, instances, possible, directory, run_dir, limit, progress):
    session = Session(category, run_dir, TraceLog(run_dir / "trace"))
    session.progress = progress
    progress("category %s start (%d rows, limit %s)"
             % (category, len(instances), limit or "none"))
    t0 = time.time()
    ACTIVE[0] = session
    try:
        got = V4.run_category(category, instances, possible, directory, limit)
    finally:
        ACTIVE[0] = None
    rows_by_id = {str(r["id"]): r for r in got.get("rows", [])}
    for row_id in list(session.turns):
        _route_row(session, row_id, rows_by_id.get(row_id, {}))
    progress("category %s done in %.0fs: %d/%d = %.2f%%"
             % (category, time.time() - t0, got["correct_count"], got["total_count"],
                100.0 * got["accuracy"]))
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--categories", default="")
    ap.add_argument("--mt-mode", default="repair", choices=("route", "repair", "continue", "planner"))
    args = ap.parse_args(argv)

    run_dir = common.run_dir_for(args.run)
    progress = common.Progress(run_dir)
    (run_dir / "results").mkdir(parents=True, exist_ok=True)
    progress("run %s start limit=%s" % (args.run, args.limit or "none"))
    V3._prepare_bfcl()
    V4.install_v4_checker_shims()
    V3._setup_work()
    from bfcl_isolation import snapshot_mock_defaults
    snapshot_mock_defaults()
    _install_hooks()
    import mt_graph
    current = [""]
    mt_graph.install(args.mt_mode, TraceLog(run_dir / "trace"), lambda: current[0])
    directory = V4.data_dir()
    categories = V4._selected_categories(args.categories or None)

    scores, details = {}, {}
    for category in categories:
        current[0] = category
        if category not in V4.SUPPORTED:
            scores[category] = None
            progress("unsupported %s" % category)
            continue
        result_path = run_dir / "results" / ("%s.json" % category)
        if result_path.exists():
            got = json.loads(result_path.read_text(encoding="utf-8"))
            progress("resume: %s loaded from %s" % (category, result_path))
        else:
            path = V4.dataset_path(category, directory)
            if not Path(path).exists():
                progress("missing data %s" % path)
                continue
            instances = V4.load_instances(path)
            possible = (V4.load_possible_list(category, directory)
                        if category in V4.WEB_SEARCH
                        else V4.load_possible_answers(category, directory))
            try:
                if category in GRAPH_CATEGORIES:
                    got = _run_graph_category(category, instances, possible, directory,
                                              run_dir, args.limit, progress)
                else:
                    progress("%s %s" % (category, "graph loop, mode %s" % args.mt_mode
                                        if category in V4.MULTI_TURN
                                        else "baseline-only (not graph-routed)"))
                    got = V4.run_category(category, instances, possible, directory,
                                          args.limit)
            except Exception:
                progress("ERROR %s\n%s" % (category, traceback.format_exc()))
                return 1
            common.write_json(result_path, got)
        scores[category] = got
        details[category] = got

    sections = V4.section_scores(scores)
    payload = {"model": V3.MODEL_NAME, "benchmark": "BFCL v4", "run": args.run,
               "data_dir": directory,
               "limit": args.limit,
               "categories": {k: V4._public(v) for k, v in details.items()},
               "sections": sections, "rows": {k: v["rows"] for k, v in details.items()},
               "mt_mode": args.mt_mode,
               "graph_routed": sorted(c for c in details
                                      if c in GRAPH_CATEGORIES or c in V4.MULTI_TURN)}
    V4.finalize_payload(payload)
    common.write_json(run_dir / "summary.json", payload)
    V4.write_markdown(payload, str(run_dir / "summary.md"))
    progress("SUMMARY %s overall=%s" % (run_dir / "summary.json",
                                        sections["overall"]["display_accuracy"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
