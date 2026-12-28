"""Shared plumbing for the GAIA and GDPval adapters.

The adapter drives the real REBAR engine (`rebar_mcp_server` ToolCtl) in
process, one controller per task, with no model of its own: every answer
comes from a ToolCtl turn. What this module owns is only harness work -
finding the checkout, extracting the engine's text, scoring with the
official scorer, and aggregating rows.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Result keys that can carry what the engine says, in preference order.
# `question` is deliberately absent: on a clarify result it is the
# engine's own question, not an answer.
ANSWER_KEYS = ("answer", "value", "result", "reply", "summary", "text")


def rebar_mcp_home():
    """Where the `rebar_mcp_server` package is, or None."""
    env = os.environ.get("REBAR_MCP_HOME")
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    import importlib.util
    try:
        spec = importlib.util.find_spec("rebar_mcp_server")
    except Exception:
        spec = None
    if spec and spec.submodule_search_locations:
        return os.path.dirname(
            os.path.abspath(list(spec.submodule_search_locations)[0]))
    sibling = REPO.parent / "rebar-mcp"
    return str(sibling) if sibling.is_dir() else None


def preflight():
    """Fail loudly when the engine's native parts are not built here.

    Both are checkout artefacts: the fastpath router (core-rs) and the Rust
    document organ (organ-rs). Without them the engine answers every turn
    as an error or an archive refusal, which would score as wrong answers.
    Defaults point at this checkout's release builds; nothing is built here.
    """
    fast = os.environ.setdefault(
        "REBAR_FASTPATH_LIB",
        str(REPO / "core-rs" / "target" / "release" / "librebar_core.so"))
    organ = os.environ.get("REBAR_ORGAN_RS_BIN") or str(
        REPO / "organ-rs" / "target" / "release" / "rebar-organ")
    missing = [p for p in (fast, organ) if not os.path.isfile(p)]
    if missing:
        raise SystemExit("missing native build(s): %s - build core-rs and "
                         "organ-rs in this checkout first" % ", ".join(missing))
    os.environ.setdefault("REBAR_ORGAN_RS", "1")
    return {"fastpath": fast, "organ": organ}


def bootstrap_engine():
    """Put the checkout on sys.path and return engine_ctl.

    The engine composes from this checkout (`REBAR_HOME`) plus the
    rebar-mcp package that owns ToolCtl. Nothing here picks a model: the
    engine's own defaults do.
    """
    os.environ.setdefault("REBAR_HOME", str(REPO))
    os.environ.setdefault("REBAR_TOTEM", "0")
    paths = [str(REPO), str(REPO / "tool_system"), str(REPO / "organ"),
             str(REPO / "model"), str(REPO / "core_py")]
    mcp = rebar_mcp_home()
    if mcp:
        paths.append(mcp)
    for path in reversed(paths):
        if path not in sys.path:
            sys.path.insert(0, path)
    from rebar_mcp_server.testing import engine_ctl  # noqa: E402
    return engine_ctl


def repo_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def result_text(result):
    """The engine's answer text from one turn result, or ''."""
    if isinstance(result, str):
        return result.strip()
    if not isinstance(result, dict):
        return ""
    for key in ANSWER_KEYS:
        value = result.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


_SOURCES_RE = re.compile(r"\n\s*\*\*Sources\*\*.*\Z", re.S | re.I)


def answer_candidates(text):
    """Short spans a person could read as the answer, derived mechanically.

    The official scorer is exact match, so a long retrieved paragraph can
    only be judged as a whole. These candidates are the paragraph, each
    line, each sentence, and the paragraph without its Sources footer; the
    `any_span` metric asks whether *any* of them is exactly right, which
    measures whether the right answer appears at all. They are never used
    to pick an answer for the `strict` metric.
    """
    text = (text or "").strip()
    if not text:
        return []
    out = [text]
    no_sources = _SOURCES_RE.sub("", text).strip()
    if no_sources and no_sources != text:
        out.append(no_sources)
    for chunk in (text, no_sources):
        if not chunk:
            continue
        lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        out.extend(lines)
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(lines)):
            sentence = sentence.strip()
            if sentence:
                out.append(sentence)
    seen, unique = set(), []
    for item in out:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def next_gaia_prompt(result, question, state):
    """The next user text the scaffolded GAIA protocol sends, or None.

    The policy only reacts to what the engine itself asked for:
      - a plan repair -> skip the step it could not route
      - an abstention whose own advice offers a web search -> run exactly
        one search with the question verbatim
      - a completed web search -> hand the retrieved text back and ask
        for the short final answer
      - a clarify (referents) -> restate the question once
    It never adds facts and never knows the gold answer.
    """
    if not isinstance(result, dict):
        return None
    status = result.get("status")
    if status == "plan_repair":
        return "skip this step and continue with the next step"
    if status == "abstain":
        advice = (result.get("advice") or "").lower()
        if "search" in advice and not state.get("searched"):
            state["searched"] = True
            return "search the web for: " + question
        return None
    if status == "ask":
        if state.get("restated"):
            return None
        state["restated"] = True
        return "Answer the original question directly, using web search if needed: " + question
    if result.get("needs_confirm") or status == "confirm":
        if state.get("confirmed"):
            return None
        state["confirmed"] = True
        return "yes, confirm"
    if status == "done":
        # A file upload is only filed: the engine answers "received", not
        # the question. Put the question to the engine once more so the
        # filed document is read (the upload itself was turn 0's files).
        # A filed upload is read in two steps: "read that file" ingests it
        # into the archive, then the question is asked against the archive.
        if result.get("action") == "receive" and not state.get("read_sent"):
            state["read_sent"] = True
            return "read that file"
        if result.get("action") == "ingest" and not state.get("asked_received"):
            state["asked_received"] = True
            return question
        if (result.get("tool") == "web" and not state.get("synthesized")):
            context = result_text(result)
            if context:
                state["synthesized"] = True
                return ("Based on this information:\n" + context[:4000]
                        + "\n\nQuestion: " + question
                        + "\nGive the short final answer.")
        return None
    return None


def run_gaia_task(ctl, question, task_id, protocol="scaffold", max_turns=4,
                  files=None):
    """Run one GAIA task against one controller; return a trace dict.

    `files` is the engine's upload contract: a list of ``(name, path)``
    tuples filed into the documents inbox on the first turn only (attachments
    are staged once; follow-up turns must not re-file them)."""
    import time
    turns = []
    state = {}
    text = question
    started = time.time()
    error = None
    for index in range(max_turns):
        t0 = time.time()
        turn_files = files if index == 0 else None
        try:
            result = ctl.handle(text, files=turn_files,
                                session_id="gaia-" + str(task_id))
        except Exception as exc:  # the engine is the system under test
            error = "%s: %s" % (type(exc).__name__, exc)
            turns.append({"turn": index, "prompt": text, "error": error,
                          "latency_ms": round((time.time() - t0) * 1000)})
            break
        latency_ms = round((time.time() - t0) * 1000)
        turns.append({
            "turn": index,
            "prompt": text,
            "latency_ms": latency_ms,
            "status": result.get("status") if isinstance(result, dict) else None,
            "tool": result.get("tool") if isinstance(result, dict) else None,
            "reason": result.get("reason") if isinstance(result, dict) else None,
            "answer": result_text(result),
            "result": result,
        })
        if protocol == "direct":
            break
        text = next_gaia_prompt(result, question, state)
        if text is None:
            break
    return {
        "task_id": task_id,
        "turns": turns,
        "error": error,
        "latency_ms": round((time.time() - started) * 1000),
    }


def task_answers(trace):
    """(final answer, every candidate span) for one trace."""
    finals = [t.get("answer") or "" for t in trace["turns"] if not t.get("error")]
    final = finals[-1] if finals else ""
    candidates = []
    for turn in trace["turns"]:
        candidates.extend(answer_candidates(turn.get("answer") or ""))
    return final, candidates


def score_trace(trace, gold, scorer):
    """Official exact match on the final answer, plus the any-span bound."""
    final, candidates = task_answers(trace)
    strict = bool(scorer(final, gold)) if final else False
    any_span = any(scorer(candidate, gold) for candidate in candidates)
    return {"final_answer": final, "strict": strict, "any_span": any_span}


def latency_summary(values):
    if not values:
        return {"n": 0, "mean_ms": None, "median_ms": None, "p95_ms": None,
                "max_ms": None}
    ordered = sorted(values)

    def pct(p):
        index = min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))
        return ordered[index]

    return {
        "n": len(values),
        "mean_ms": round(statistics.mean(values), 1),
        "median_ms": round(statistics.median(values), 1),
        "p95_ms": pct(0.95),
        "max_ms": max(values),
    }


def summarize_gaia(rows, level_key="level"):
    groups = {}
    for row in rows:
        groups.setdefault(row.get(level_key) or "all", []).append(row)
    groups["all"] = rows
    out = {}
    for name, items in groups.items():
        n = len(items)
        # A test-split row has no gold answer, so it carries no strict key:
        # reporting it as 0% correct would be a fabricated score.
        scored = [r for r in items if "strict" in r]
        strict = sum(1 for r in scored if r.get("strict"))
        any_span = sum(1 for r in scored if r.get("any_span"))
        errors = sum(1 for r in items if r.get("error"))
        abstains = sum(1 for r in items
                       if any(t.get("status") == "abstain"
                              for t in r.get("turns", [])))
        no_tool = sum(1 for r in items
                      if any(t.get("reason") == "no_tool"
                             for t in r.get("turns", [])))
        latencies = [r["latency_ms"] for r in items
                     if r.get("latency_ms") is not None]
        out[str(name)] = {
            "n": n,
            "scored": len(scored),
            "correct": strict,
            "accuracy": round(strict / len(scored), 4) if scored else None,
            "any_span_correct": any_span,
            "any_span_accuracy": (round(any_span / len(scored), 4)
                                  if scored else None),
            "abstained_tasks": abstains,
            "no_tool_tasks": no_tool,
            "errors": errors,
            "latency": latency_summary(latencies),
        }
    return out


def summarize_first_turn(rows, scorer):
    """The `direct` protocol, derived from the first turn of every trace.

    A direct run is exactly one turn with the question verbatim, which is
    the first turn the scaffolded run already made; rescoring that turn
    gives the direct number without a second engine run.
    """
    direct = []
    for row in rows:
        turns = row.get("turns") or []
        first = turns[0] if turns else {}
        answer = first.get("answer") or ""
        gold = row.get("gold") or ""
        direct.append({
            "level": row.get("level"),
            "strict": bool(answer and scorer(answer, gold)),
            "any_span": any(scorer(c, gold)
                            for c in answer_candidates(answer)),
            "latency_ms": first.get("latency_ms"),
            "turns": [{"status": first.get("status"),
                       "reason": first.get("reason")}],
            "error": row.get("error"),
        })
    return summarize_gaia(direct)


def jsonl_writer(path):
    """Append-one-row-at-a-time writer that survives an interrupted run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("a", encoding="utf-8")

    def write(row):
        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        fh.flush()
    write.close = fh.close
    return write


def read_jsonl(path):
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
