#!/usr/bin/env python3
"""Run tau2 tasks against the Rebar agent and write raw + summarized results.

Usage (from the worktree root, one domain per invocation):

    TAU2_DATA_DIR=/data/tau2-bench/data .venv/bin/python bench/tau2/run.py \
        --domain airline --num-tasks 5 --out /data/agent-work/tmp/tau2_rebar

The user simulator is a local OpenAI-compatible server (llama.cpp); no
external LLM is used for the agent, which is Rebar itself.  The evaluator's
LLM judge is only reached for COMMUNICATE / NL assertions; with --eval
env,action the reward is fully deterministic.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)


#: A short, strict role statement for a small local user-simulator model.
#: tau2's own guidelines still apply; this only keeps a weak model in the
#: customer role instead of letting it answer as the agent.
USER_GUIDELINES = (
    "You are the CUSTOMER in this conversation, never the agent. Speak only "
    "as the customer, in 1-3 short sentences. Never say 'I can help you', "
    "never offer assistance, never mention tools or policy: you are the one "
    "asking for help. If the agent asks for information, give it from your "
    "scenario. If the agent has solved your issue, say ###STOP###."
)


def _situation(task) -> str:
    """The customer's side of the task, as labeled sections.

    ``user_scenario`` is what the simulated customer knows and wants - the
    benchmark's own input to the user role, never the evaluation criteria.
    A small model answers questions far more reliably when the facts are
    under a heading than when it reads one long pydantic repr.
    """
    inst = getattr(getattr(task, "user_scenario", None), "instructions", None)
    if inst is None:
        return str(getattr(task, "user_scenario", ""))
    get = lambda k: str(getattr(inst, k, "") or "").strip()
    parts = [
        ("Your reason for contacting support", get("reason_for_call")),
        ("What you know about yourself and your account", get("known_info")),
        ("What you do not know", get("unknown_info")),
        ("How to behave in the conversation", get("task_instructions")),
    ]
    persona = getattr(getattr(task, "user_scenario", None), "persona", None)
    if persona:
        parts.append(("Your personality", str(persona)))
    return "\n\n".join("%s:\n%s" % (label, text)
                       for label, text in parts if text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="airline")
    ap.add_argument("--num-tasks", type=int, default=5)
    ap.add_argument("--task-ids", default="")
    ap.add_argument("--split", default="base")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--user-llm", default="openai/qwen3.5-0.8b")
    ap.add_argument("--judge-llm", default="openai/qwen3.5-0.8b")
    ap.add_argument("--eval", default="env,action",
                    help="comma list of env,action,communicate,nl")
    ap.add_argument("--out", default="/data/agent-work/tmp/tau2_rebar")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--workdir", default="")
    ap.add_argument("--user-max-tokens", type=int, default=200)
    ap.add_argument("--user", default="local", choices=["local", "tau2", "scripted"])
    args = ap.parse_args()

    os.environ.setdefault("TAU2_DATA_DIR", "/data/tau2-bench/data")
    os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:8899/v1")
    os.environ.setdefault("OPENAI_API_KEY", "local")
    os.environ.setdefault("OPENAI_BASE_URL", os.environ["OPENAI_API_BASE"])
    os.environ.setdefault("REBAR_MCP_HOME",
                          "/home/eclipse/Documents/GitHub/rebar-mcp")

    from tau2.evaluator.evaluator import EvaluationType
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner.simulation import run_simulation
    from tau2.user.user_simulator import UserSimulator

    import importlib

    domain_mod = importlib.import_module("tau2.domains.%s.environment" % args.domain)
    env = domain_mod.get_environment()
    tasks = domain_mod.get_tasks(task_split_name=args.split)
    if args.task_ids:
        wanted = {x.strip() for x in args.task_ids.split(",") if x.strip()}
        tasks = [t for t in tasks if str(t.id) in wanted]
    tasks = tasks[: args.num_tasks]

    from agent import RebarAgent

    os.makedirs(args.out, exist_ok=True)
    workdir = args.workdir or os.path.join(args.out, "work", args.domain)
    os.makedirs(workdir, exist_ok=True)
    # Each run starts from the same empty registry: the engine's registry is
    # process state persisted in the workdir, and a second run must not
    # inherit the first run's tools (registration is idempotent only by name).
    reg = os.path.join(workdir, "registry.json")
    if os.path.exists(reg):
        os.remove(reg)

    vals = [x.strip() for x in args.eval.split(",") if x.strip()]
    eval_type = EvaluationType(vals[0]) if len(vals) == 1 else EvaluationType.ALL

    rows = []
    for task in tasks:
        t0 = time.time()
        agent = RebarAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                           task=task, workdir=workdir)
        try:
            user_tools = env.get_user_tools(include=task.user_tools) or None
        except Exception:
            user_tools = None
        user_args = dict(llm=args.user_llm,
                         instructions=_situation(task),
                         tools=user_tools,
                         llm_args={"temperature": 0.0,
                                   "max_tokens": args.user_max_tokens})
        if args.user == "tau2":
            user = UserSimulator(
                global_guidelines_override=USER_GUIDELINES, **user_args)
        elif args.user == "scripted":
            from scripted_user import ScriptedUser
            user = ScriptedUser(**user_args)
        else:
            from local_user import LocalUser
            user = LocalUser(**user_args)
        orch = Orchestrator(domain=args.domain, agent=agent, user=user,
                            environment=env, task=task,
                            max_steps=args.max_steps, seed=args.seed)
        trajectory = []
        try:
            sim = run_simulation(orch, evaluation_type=eval_type)
            reward = sim.reward_info.reward if sim.reward_info else None
            info = (sim.reward_info.model_dump() if sim.reward_info else None)
            err = ""
        except Exception as exc:  # a task failure is data, not a crash
            sim, reward, info, err = None, None, None, "%s: %s" % (
                type(exc).__name__, exc)
            trajectory = list(getattr(orch, "trajectory", []) or [])
        row = {"task_id": str(task.id), "domain": args.domain,
               "reward": reward, "error": err,
               "seconds": round(time.time() - t0, 1),
               "messages": len(sim.messages) if sim else None}
        rows.append(row)
        path = os.path.join(args.out, "%s_%s_%s.json"
                            % (args.tag, args.domain, task.id))
        with open(path, "w") as fh:
            json.dump({"row": row, "info": info,
                       "messages": [m.model_dump() if hasattr(m, "model_dump")
                                    else str(m)
                                    for m in ((sim.messages if sim else None)
                                              or trajectory
                                              or [])]},
                      fh, indent=1, default=str)
        print("%-8s task %-6s reward=%-5s %5.1fs %s" % (
            args.domain, task.id, reward, row["seconds"], err), flush=True)

    summary = os.path.join(args.out, "%s_%s_summary.json" % (args.tag, args.domain))
    with open(summary, "w") as fh:
        json.dump(rows, fh, indent=1)
    if os.environ.get("TAU2_DECODER_MODE", "off") != "off":
        from engine import RebarEngine
        with open(os.path.join(args.out, "%s_%s_decoder_stats.json"
                               % (args.tag, args.domain)), "w") as fh:
            json.dump(RebarEngine.DECODER_STATS, fh, indent=1)
        print("decoder stats:", RebarEngine.DECODER_STATS)
    ok = [r for r in rows if r["reward"]]
    print("%s %s: %d/%d passed, mean reward %.3f" % (
        args.tag, args.domain, len(ok), len(rows),
        sum(r["reward"] or 0 for r in rows) / max(1, len(rows))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
