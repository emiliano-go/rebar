#!/usr/bin/env python3
"""Smoke test for agent_bench: fake-server execution, arg matching, and
the MCP subset runner's report shape. Hermetic (tmp data roots)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")

fails = 0


def check(name, cond, extra=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)[:200]))
    if not cond:
        fails += 1


import agent_bench  # noqa: E402

srv = agent_bench.FakeMCP()
r = srv.execute("get_weather", {"city": "Berlin"})
check("fake weather executes and records state",
      r.get("city") == "Berlin" and srv.state["weather"] == ["Berlin"], r)
r = srv.execute("calculate", {"expression": "12 * 7"})
check("fake calculate evaluates numeric-only expressions",
      r.get("result") == 84, r)
r = srv.execute("calculate", {"expression": "__import__('os')"})
check("fake calculate refuses code", "error" in r, r)

check("arg match substring", agent_bench._arg_match("Berlin trip", "berlin"))
check("arg match number-as-string", agent_bench._arg_match("84", 84.0))
check("arg mismatch", not agent_bench._arg_match("Paris", "Berlin"))

check("atlas enabled parser",
      agent_bench._enabled_tools('["a_b", {"name": "c_d"}, "a_b"]')
      == ["a_b", "c_d"])
_traj = ('[{"role": "assistant", "tool_calls": [{"function": '
         '{"name": "x_y"}}]}, {"role": "tool", "content": "ok"}]')
check("atlas gold parser", agent_bench._gold_tools(_traj) == ["x_y"],
      agent_bench._gold_tools(_traj))

res = agent_bench.run_mcp_subset(agent_bench.MCP_CASES[:4])
check("mcp subset shape",
      res["n"] == 4 and "pick" in res and "latency_med_ms" in res
      and len(res["cases"]) == 4, sorted(res.keys()))

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
