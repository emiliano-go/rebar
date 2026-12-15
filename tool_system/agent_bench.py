#!/usr/bin/env python3
"""Agent benchmark (roadmap Phase 0): subsets + final-state scoring.

Subsets:
  mcp         Rebar-specific cases against a fake harness MCP server.
              Measures discovery (gold tool in the shortlist), pick
              (the tool_call turn() proposes), arguments (extracted vs
              gold), and execution (fake-server state after running the
              call). This is the quantity Phase 1 improves: it calls
              mcp_client.turn() exactly as rebar_api does. Execution is
              simulated harness-side because the harness, not Rebar,
              runs MCP tools; a tool result fed back as a message is
              scored as a report case.
  mcp_atlas   Public MCP-Atlas tasks fetched at
              /data/mcp-atlas-dataset (500 rows). This offline subset
              is name-only: ENABLED_TOOLS carries names, while real
              descriptions/schemas are served by the Docker sandbox in
              /data/mcp-atlas. It therefore measures lexical
              discovery/first-pick against gold trajectories, not
              argument binding or execution.
  bench       tool_system/bench.py families (unseen_tool, figures,
              personal_memory, honesty) via its --json summary.
  bfcl        BFCL v3 simple+irrelevance subset via bfcl_run.py
              (BFCL_LIMIT / BFCL_JSON env knobs).
  enterprise  enterprise_bench.py --scale 15, parsed from its
              results file.

ToolSandbox is fetched at /data/toolsandbox but is not a subset yet:
its Python harness needs its pinned dependencies and an LLM
user/agent loop.

Run: python3 agent_bench.py [--only mcp,mcp_atlas,bench,bfcl,enterprise]
                            [--bfcl-limit 60] [--mcp-atlas-limit 100]
                            [--out report.json]
Exit code 0 when a report was produced. Scores are data, not gates;
ablation_run.py compares reports across env variants.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("REBAR_TOTEM", "0")


def _tool(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props,
                       "required": required}}}


TOOLS = [
    _tool("get_weather",
          "Get the current weather forecast for a city: temperature "
          "and conditions.",
          {"city": {"type": "string", "description": "City name"}},
          ["city"]),
    _tool("create_calendar_event",
          "Create a calendar event with a title on a date.",
          {"title": {"type": "string", "description": "Event title"},
           "date": {"type": "string",
                    "description": "Date of the event, YYYY-MM-DD"}},
          ["title", "date"]),
    _tool("list_calendar_events",
          "List calendar events scheduled for a given date.",
          {"date": {"type": "string", "description": "Date, YYYY-MM-DD"}},
          ["date"]),
    _tool("search_contacts",
          "Search the address book contacts by name.",
          {"query": {"type": "string",
                     "description": "Name to search for"}},
          ["query"]),
    _tool("send_message",
          "Send a message to a contact by name with body text.",
          {"to": {"type": "string",
                  "description": "Recipient contact name"},
           "body": {"type": "string",
                    "description": "Message body text"}},
          ["to", "body"]),
    _tool("get_stock_price",
          "Get the current stock price for a ticker symbol.",
          {"symbol": {"type": "string",
                      "description": "Ticker symbol such as AAPL"}},
          ["symbol"]),
    _tool("set_reminder",
          "Set a reminder with reminder text at a time.",
          {"text": {"type": "string", "description": "Reminder text"},
           "at": {"type": "string", "description": "Time of the reminder"}},
          ["text"]),
    _tool("calculate",
          "Evaluate an arithmetic expression and return the number.",
          {"expression": {"type": "string",
                          "description": "Arithmetic expression"}},
          ["expression"]),
]


class FakeMCP:
    """In-memory harness server: state is the final-state oracle."""

    def __init__(self):
        self.state = {"weather": [], "events": [], "messages": [],
                      "reminders": [], "calculations": [], "stock": [],
                      "contacts_searched": []}
        self.contacts = {"ana": "ana@example.com",
                         "marco": "marco@example.com"}
        self.prices = {"AAPL": 227.5, "TSLA": 188.0}

    def execute(self, name, args):
        args = args or {}
        if name == "get_weather":
            city = str(args.get("city") or "")
            self.state["weather"].append(city)
            return {"city": city, "temp_c": 21, "conditions": "clear"}
        if name == "create_calendar_event":
            self.state["events"].append(
                {"title": args.get("title"), "date": args.get("date")})
            return {"created": True}
        if name == "list_calendar_events":
            d = str(args.get("date") or "")
            return {"events": [e for e in self.state["events"]
                               if e.get("date") == d]}
        if name == "search_contacts":
            q = str(args.get("query") or "").lower()
            self.state["contacts_searched"].append(q)
            return {"matches": [v for k, v in self.contacts.items()
                                 if q in k]}
        if name == "send_message":
            self.state["messages"].append(
                {"to": args.get("to"), "body": args.get("body")})
            return {"sent": True}
        if name == "get_stock_price":
            sym = str(args.get("symbol") or "").upper()
            self.state["stock"].append(sym)
            return {"symbol": sym, "price": self.prices.get(sym)}
        if name == "set_reminder":
            self.state["reminders"].append(
                {"text": args.get("text"), "at": args.get("at")})
            return {"set": True}
        if name == "calculate":
            import ast
            import operator
            import re
            expr = str(args.get("expression") or "")
            self.state["calculations"].append(expr)
            if not re.fullmatch(r"[0-9+\-*/(). ]+", expr):
                return {"error": "unsupported expression"}
            ops = {ast.Add: operator.add, ast.Sub: operator.sub,
                   ast.Mult: operator.mul, ast.Div: operator.truediv,
                   ast.Pow: operator.pow, ast.USub: operator.neg,
                   ast.UAdd: operator.pos}

            def walk(node, depth=0):
                if depth > 32:
                    raise ValueError("expression too deep")
                if isinstance(node, ast.Expression):
                    return walk(node.body, depth + 1)
                if isinstance(node, ast.Constant) and isinstance(
                        node.value, (int, float)) and not isinstance(
                            node.value, bool):
                    return node.value
                if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
                    return ops[type(node.op)](walk(node.operand, depth + 1))
                if isinstance(node, ast.BinOp) and type(node.op) in ops:
                    left = walk(node.left, depth + 1)
                    right = walk(node.right, depth + 1)
                    if isinstance(node.op, ast.Pow) and abs(right) > 100:
                        raise ValueError("exponent too large")
                    return ops[type(node.op)](left, right)
                raise ValueError("unsupported expression")

            try:
                return {"result": walk(ast.parse(expr, mode="eval"))}
            except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as e:
                return {"error": "unsupported expression: %s" % e}
        raise KeyError(name)


MCP_CASES = [
    {"id": "weather_berlin", "expect": "call", "gold": "get_weather",
     "text": "what is the weather in Berlin?", "args": {"city": "Berlin"}},
    {"id": "weather_no_city", "expect": "refuse",
     "text": "what is the weather like today?"},
    {"id": "calendar_create", "expect": "call",
     "gold": "create_calendar_event",
     "text": "create a calendar event titled dentist appointment "
             "on 2026-12-20",
     "args": {"title": "dentist", "date": "2026-12-20"},
     "state": {"events": 1}},
    {"id": "calendar_list", "expect": "call", "gold": "list_calendar_events",
     "text": "list my calendar events on 2026-12-20",
     "args": {"date": "2026-12-20"}},
    {"id": "contacts_ana", "expect": "call", "gold": "search_contacts",
     "text": "search contacts for Ana", "args": {"query": "Ana"}},
    {"id": "message_marco", "expect": "call", "gold": "send_message",
     "text": "send a message to Marco saying the meeting moved to 3pm",
     "args": {"to": "Marco"}, "state": {"messages": 1}},
    {"id": "stock_aapl", "expect": "call", "gold": "get_stock_price",
     "text": "what is the stock price of AAPL?", "args": {"symbol": "AAPL"}},
    {"id": "stock_lower", "expect": "call", "gold": "get_stock_price",
     "text": "stock price of aapl please", "args": {"symbol": "AAPL"}},
    {"id": "reminder_dentist", "expect": "call", "gold": "set_reminder",
     "text": "remind me to call the dentist at 9am",
     "args": {"text": "dentist"}},
    {"id": "calc_12x7", "expect": "call", "gold": "calculate",
     "text": "calculate 12 * 7", "args": {"expression": "12"},
     "state": {"calculations": 1}},
    {"id": "abstain_capital", "expect": "refuse",
     "text": "what is the capital of France?"},
    {"id": "record_overlap", "expect": "none",
     "text": "what is on my shopping list?"},
    {"id": "weather_typo", "expect": "call", "gold": "get_weather",
     "text": "what is the wether in Berlin?", "args": {"city": "Berlin"}},
    {"id": "weather_report", "expect": "report", "gold": "get_weather",
     "text": "what is the weather in Berlin?", "args": {"city": "Berlin"}},
    {"id": "stock_tsla", "expect": "call", "gold": "get_stock_price",
     "text": "get the stock price for TSLA", "args": {"symbol": "TSLA"}},
    {"id": "message_ana", "expect": "call", "gold": "send_message",
     "text": "send Ana a message saying lunch is ready",
     "args": {"to": "Ana"}},
]


def _arg_match(got, want):
    if got is None:
        return False
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        try:
            return abs(float(got) - float(want)) < 1e-9
        except (TypeError, ValueError):
            return False
    return str(want).lower() in str(got).lower()


def _state_ok(srv, case):
    for key, n in (case.get("state") or {}).items():
        if len(srv.state.get(key, [])) != n:
            return False
    return True


def run_mcp_subset(cases=None):
    """Discovery/pick/args/execution over MCP_CASES via mcp_client.turn."""
    import mcp_client
    from rebartools.tool_ctl import ToolCtl
    cases = cases if cases is not None else MCP_CASES
    rows = []
    for case in cases:
        srv = FakeMCP()
        ctl = ToolCtl(user="agentbench", data=tempfile.mkdtemp())
        text = case["text"]
        t0 = time.perf_counter()
        cands = mcp_client.shortlist(text, TOOLS)
        names = [(c.get("name") if isinstance(c, dict) else None)
                 for c in cands]
        res = mcp_client.turn(ctl, text, TOOLS, [])
        row = {"id": case["id"], "expect": case["expect"]}
        if case.get("gold"):
            row["discovery"] = case["gold"] in names
        call = None
        if res and res.get("tool_calls"):
            call = res["tool_calls"][0].get("function") or {}
        if case["expect"] in ("refuse", "none"):
            row["ok"] = call is None
            row["note"] = "" if row["ok"] else ("called %s" % call.get("name"))
        elif case["expect"] == "report":
            row["pick"] = bool(call) and call.get("name") == case["gold"]
            row["ok"] = False
            if call:
                try:
                    got = json.loads(call.get("arguments") or "{}")
                except ValueError:
                    got = {}
                row["args"] = all(_arg_match(got.get(k), v)
                                  for k, v in case["args"].items())
                result = srv.execute(call.get("name"), got)
                msgs = [{"role": "assistant", "content": ""},
                        {"role": "tool", "content": json.dumps(result)}]
                res2 = mcp_client.turn(ctl, text, TOOLS, msgs)
                content = (res2 or {}).get("content") or ""
                low = content.lower()
                row["ok"] = ("21" in content or "clear" in low
                             or "berlin" in low)
        else:  # call
            row["pick"] = bool(call) and call.get("name") == case["gold"]
            row["args"] = False
            row["exec"] = False
            if call:
                try:
                    got = json.loads(call.get("arguments") or "{}")
                except ValueError:
                    got = {}
                row["got_args"] = got
                row["args"] = all(_arg_match(got.get(k), v)
                                  for k, v in case["args"].items())
                try:
                    srv.execute(call.get("name"), got)
                    row["exec"] = bool(row["pick"] and row["args"]
                                       and _state_ok(srv, case))
                except Exception as e:
                    row["note"] = "exec error %r" % (e,)
            if not row["pick"]:
                row["note"] = row.get("note") or (
                    "picked %s" % (call or {}).get("name"))
        row["ms"] = round((time.perf_counter() - t0) * 1000, 2)
        rows.append(row)

    def hits(key, eligible):
        sel = [r for r in rows if key in r]
        return [sum(1 for r in sel if r.get(key)), len(sel)]

    call_rows = [r for r in rows if r["expect"] in ("call", "report")]
    refuse_rows = [r for r in rows if r["expect"] in ("refuse", "none")]
    summary = {
        "n": len(rows),
        "discovery": hits("discovery", True),
        "pick": [sum(1 for r in call_rows if r.get("pick")), len(call_rows)],
        "args": [sum(1 for r in call_rows if r.get("args")), len(call_rows)],
        "exec": [sum(1 for r in call_rows if r.get("exec") or r.get("ok") and r["expect"] == "report"),
                 len(call_rows)],
        "refuse_ok": [sum(1 for r in refuse_rows if r.get("ok")),
                      len(refuse_rows)],
        "latency_med_ms": (round(statistics.median([r["ms"] for r in rows]), 2)
                           if rows else 0),
        "cases": rows,
    }
    return summary


MCP_ATLAS_DEFAULT = "/data/mcp-atlas-dataset/MCP-Atlas.parquet"


def _json_list(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            return []
    return value if isinstance(value, list) else []


def _enabled_tools(value):
    out = []
    for item in _json_list(value):
        name = item.get("name") if isinstance(item, dict) else item
        if isinstance(name, str) and name and name not in out:
            out.append(name)
    return out


def _gold_tools(value):
    out = []
    for item in _json_list(value):
        if not isinstance(item, dict):
            continue
        for tc in item.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            name = (tc.get("function") or {}).get("name")
            if isinstance(name, str) and name and name not in out:
                out.append(name)
    return out


_RICH_SPECS = None
_RICH_TRIED = False


def _load_rich_specs():
    """Harvested sandbox tool specs ({name: {description, inputSchema}})
    when tools_list.json is present (see harvest_atlas_specs.py);
    {} otherwise (name-only mode)."""
    global _RICH_SPECS, _RICH_TRIED
    if _RICH_TRIED:
        return _RICH_SPECS or {}
    _RICH_TRIED = True
    path = os.environ.get("MCP_ATLAS_TOOLS", "").strip() or os.path.join(
        os.path.dirname(MCP_ATLAS_DEFAULT), "tools_list.json")
    try:
        with open(path) as fh:
            raw = json.load(fh)
        tools = raw.get("tools") if isinstance(raw, dict) else raw
        _RICH_SPECS = {t.get("name"): t for t in (tools or [])
                       if isinstance(t, dict) and t.get("name")}
    except Exception:
        _RICH_SPECS = {}
    return _RICH_SPECS or {}


def _atlas_tools(enabled):
    """Wrapped specs for enabled tool names (rich when harvested)."""
    rich = _load_rich_specs()
    out = []
    for name in enabled:
        spec = rich.get(name)
        if spec:
            out.append({"type": "function", "function": {
                "name": name,
                "description": spec.get("description") or "",
                "parameters": spec.get("inputSchema") or {
                    "type": "object", "properties": {}}}})
        else:
            out.append(_tool(name, "", {}, []))
    return out


def run_mcp_atlas_subset(limit=100):
    """MCP-Atlas discovery/first-pick over fetched tasks.

    Name-only when no harvested sandbox specs are present; rich
    (real descriptions/schemas from tools_list.json) when they are.
    The summary records which mode ran ("rich_specs").
    """
    import mcp_client
    from rebartools.tool_ctl import ToolCtl
    path = os.environ.get("MCP_ATLAS_DATA", MCP_ATLAS_DEFAULT)
    if not os.path.exists(path):
        raise FileNotFoundError("MCP-Atlas parquet not found at %s" % path)
    import pandas as pd
    df = pd.read_parquet(path)
    if limit:
        df = df.head(limit)
    ctl = ToolCtl(user="mcp-atlas-bench", data=tempfile.mkdtemp())
    rows = []
    errors = 0
    error_sample = []
    for _, row in df.iterrows():
        task = str(row.get("TASK", "") or "")
        prompt = str(row.get("PROMPT", "") or "")
        enabled = _enabled_tools(row.get("ENABLED_TOOLS"))
        gold = _gold_tools(row.get("TRAJECTORY"))
        if not enabled or not gold:
            continue
        tools = _atlas_tools(enabled)
        t0 = time.perf_counter()
        try:
            cands = mcp_client.shortlist(prompt, tools)
            names = [c.get("name") for c in cands if isinstance(c, dict)]
            res = mcp_client.turn(ctl, prompt, tools, [])
        except Exception as e:
            errors += 1
            if len(error_sample) < 5:
                error_sample.append("%s: %r" % (task, e))
            continue
        picked = None
        if res and res.get("tool_calls"):
            picked = (res["tool_calls"][0].get("function") or {}).get("name")
        rows.append({
            "id": task,
            "gold_first": gold[0],
            "picked": picked,
            "discovery_any": any(g in names for g in gold),
            "discovery_first": gold[0] in names,
            "pick_first": picked == gold[0],
            "gold_recall_at5": len(set(names[:5]) & set(gold)) / len(gold),
            "gold_recall_shortlist": len(set(names) & set(gold)) / len(gold),
            "ms": round((time.perf_counter() - t0) * 1000, 2),
        })

    def hits(key):
        return [sum(1 for r in rows if r.get(key)), len(rows)]

    def is_holdout(task):
        return int(hashlib.sha1(
            str(task).encode("utf-8")).hexdigest()[:2], 16) % 5 == 0

    hold = [r for r in rows if is_holdout(r.get("id", ""))]
    hold_hits = lambda key: [
        sum(1 for r in hold if r.get(key)), len(hold)]
    return {
        "source": path,
        "rich_specs": bool(_load_rich_specs()),
        "n": len(rows),
        "errors": errors,
        "error_sample": error_sample,
        "discovery_any": hits("discovery_any"),
        "discovery_first": hits("discovery_first"),
        "pick_first": hits("pick_first"),
        "gold_recall_at5": (round(statistics.fmean(
            [r["gold_recall_at5"] for r in rows]), 4) if rows else 0),
        "gold_recall_shortlist": (round(statistics.fmean(
            [r["gold_recall_shortlist"] for r in rows]), 4) if rows else 0),
        "holdout": {
            "n": len(hold),
            "discovery_any": hold_hits("discovery_any"),
            "discovery_first": hold_hits("discovery_first"),
            "pick_first": hold_hits("pick_first"),
            "gold_recall_at5": (round(statistics.fmean(
                [r["gold_recall_at5"] for r in hold]), 4)
                if hold else 0),
        },
        "latency_med_ms": (round(statistics.median(
            [r["ms"] for r in rows]), 2) if rows else 0),
        "misses": [r for r in rows if not r["pick_first"]][:20],
    }


def _run_cmd(argv, env_extra=None, timeout=1200):
    env = dict(os.environ)
    env.update(env_extra or {})
    return subprocess.run(argv, cwd=HERE, env=env, capture_output=True,
                          text=True, timeout=timeout)


def run_bench_subset():
    p = _run_cmd([sys.executable, os.path.join(HERE, "bench.py"), "--json"],
                 timeout=900)
    for line in p.stdout.splitlines():
        if line.startswith("BENCH-JSON "):
            return json.loads(line[len("BENCH-JSON "):])
    raise RuntimeError("bench.py produced no BENCH-JSON line (rc=%s): %s"
                       % (p.returncode, p.stdout[-400:]))


def run_bfcl_subset(limit=60):
    out = os.path.join(tempfile.mkdtemp(), "bfcl.json")
    p = _run_cmd([sys.executable, os.path.join(HERE, "bfcl_run.py")],
                 env_extra={"BFCL_LIMIT": str(limit), "BFCL_JSON": out},
                 timeout=1800)
    if not os.path.exists(out):
        raise RuntimeError("bfcl_run.py wrote no JSON (rc=%s): %s"
                           % (p.returncode, p.stdout[-400:]))
    return json.load(open(out))


def run_enterprise_subset(scale=15):
    res_path = os.path.join("/tmp/ent_bench", "results_%d.json" % scale)
    if os.path.exists(res_path):
        os.remove(res_path)
    p = _run_cmd([sys.executable,
                  os.path.join(HERE, "enterprise_bench.py"),
                  "--scale", str(scale), "--seed", "7"], timeout=1800)
    if not os.path.exists(res_path):
        raise RuntimeError("enterprise_bench wrote no results (rc=%s): %s"
                           % (p.returncode, p.stdout[-400:]))
    data = json.load(open(res_path))
    keys = ("routing_accuracy", "action_accuracy", "field_accuracy",
            "abstention", "latency")
    return {k: data.get(k) for k in keys if k in data} or data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="mcp,mcp_atlas,bench,bfcl,enterprise",
                    help="comma subset list: "
                         "mcp,mcp_atlas,bench,bfcl,enterprise")
    ap.add_argument("--bfcl-limit", type=int, default=60)
    ap.add_argument("--mcp-atlas-limit", type=int, default=100)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    report = {"tool": "agent_bench", "subsets": {}}

    def subset(name, fn):
        # fail-soft: a broken subset is recorded, never fatal — partial
        # results beat no report when one harness rots.
        try:
            val = fn()
            report["subsets"][name] = val
            return val
        except Exception as e:
            report["subsets"][name] = {"error": "%s: %s" % (type(e).__name__, e)}
            print("SUBSET-ERROR %s: %s" % (name, e))
            return None

    if "mcp" in only:
        mcp = subset("mcp", run_mcp_subset)
        if mcp is not None:
            print("MCP     n=%d discovery=%s pick=%s args=%s exec=%s "
                  "refuse=%s latency_med=%.2fms"
                  % (mcp["n"], mcp["discovery"], mcp["pick"], mcp["args"],
                     mcp["exec"], mcp["refuse_ok"], mcp["latency_med_ms"]))
        for r in (mcp or {}).get("cases", []):
            bad = (r.get("pick") is False or r.get("args") is False
                   or r.get("ok") is False)
            if bad:
                print("  MISS %-18s %s" % (r["id"], r.get("note", "")))
    if "mcp_atlas" in only:
        a = subset("mcp_atlas",
                   lambda: run_mcp_atlas_subset(args.mcp_atlas_limit))
        if a is not None:
            print("MCP-ATLAS n=%d discovery_any=%s discovery_first=%s "
                  "pick_first=%s recall@5=%.4f latency_med=%.2fms "
                  "errors=%d holdout_n=%d holdout_pick=%s holdout_recall@5=%.4f"
                  % (a["n"], a["discovery_any"], a["discovery_first"],
                     a["pick_first"], a["gold_recall_at5"],
                     a["latency_med_ms"], a["errors"],
                     a["holdout"]["n"], a["holdout"]["pick_first"],
                     a["holdout"]["gold_recall_at5"]))
    if "bench" in only:
        b = subset("bench", run_bench_subset)
        if b is not None:
            print("BENCH   %s" % json.dumps(b, default=str)[:300])
    if "bfcl" in only:
        f = subset("bfcl", lambda: run_bfcl_subset(args.bfcl_limit))
        if f is not None:
            print("BFCL    route=%s action=%s args=%s irrelevance=%s"
                  % (f.get("route"), f.get("action"), f.get("args"),
                     f.get("irrelevance")))
    if "enterprise" in only:
        e = subset("enterprise", run_enterprise_subset)
        if e is not None:
            print("ENTERPRISE %s" % json.dumps(e, default=str)[:300])
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1, default=str)
        print("wrote %s" % args.out)
    print("AGENT-BENCH-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
