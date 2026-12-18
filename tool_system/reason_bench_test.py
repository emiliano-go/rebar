#!/usr/bin/env python3
"""Reasoning bench: a fixed task set through the real pipeline, A/B measured.

The question is not "can the model reason" but "which reasoning method, added
around the 3.08M byte network and the deterministic organ, actually improves
the answers this product gives". Every case runs through ToolCtl - the same
MCP server, routing, gates, archives and tools a person's turn runs through -
so a win here is a win on the product path, not on a harness that reimplements
it.

Categories:
  arithmetic  one expression, exact value (precedence, percent, powers,
              fractions, and the exactness traps where a decimal evaluation
              prints 1.00000000000 for one)
  logic       taught facts read as a graph (one hop, multi-hop chains,
              and a chain that must refuse rather than answer an earlier hop)
  business    a ledger queried and aggregated (average, count, total,
              zero-match refusal)
  tool        the tool-gated floor: the right tool is chosen, a write lands,
              a question with no owner refuses instead of inventing
  code        a question about a small repository, answered from its docs
              (needs the organ binary, skipped otherwise)
  planning    a plan block compiled against the same repository
              (needs the organ binary, skipped otherwise)

Arms are the same cases under different REBAR_* flags:
  baseline  no reasoning method
  exact     exact-rational verifier in the calculator (REBAR_EXACT_ARITH)
  chain     dependent-step decomposition in the calculator (REBAR_REASON_CHAIN)
  improved  both

Each arm runs in its own process with a fresh data root, because the tool
server is one subprocess per client and captures its environment at start.

    python3 tool_system/reason_bench.py
    python3 tool_system/reason_bench.py --arms baseline improved
    python3 tool_system/reason_bench.py --organ-bin /path/to/rebar-organ
    python3 tool_system/reason_bench.py --json-out /var/tmp/reason_bench.json

Exit 0 iff the gate arm (default "improved") regresses no category against
baseline and improves at least one. Hermetic: temp roots under /var/tmp,
REBAR_TOTEM off, no network. Run with the venv python.
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# The reasoning methods under test, as the env flags the tools read. The
# benchmark names them; the tools define them.
ARMS = {
    "baseline": {"REBAR_EXACT_ARITH": "0", "REBAR_REASON_CHAIN": "0",
                 "REBAR_FACTS_CHAIN": "0"},
    "exact": {"REBAR_EXACT_ARITH": "1", "REBAR_REASON_CHAIN": "0",
              "REBAR_FACTS_CHAIN": "0"},
    "chain": {"REBAR_EXACT_ARITH": "0", "REBAR_REASON_CHAIN": "1",
              "REBAR_FACTS_CHAIN": "0"},
    "multihop": {"REBAR_EXACT_ARITH": "0", "REBAR_REASON_CHAIN": "0",
                 "REBAR_FACTS_CHAIN": "1"},
    "improved": {"REBAR_EXACT_ARITH": "1", "REBAR_REASON_CHAIN": "1",
                 "REBAR_FACTS_CHAIN": "1"},
}
CATS = ["arithmetic", "logic", "business", "tool", "code", "planning"]
REFUSED = {"abstain", "declined", "ask", "pending_confirm"}

# The seed is the world every arm answers in: taught facts, a small ledger,
# a list and a meeting. Written through the same pipeline, not into files.
SEEDS = [
    "remember that Solar's provider is Solaris LTD",
    "remember that Solaris LTD's provider is Helios Energy",
    "remember that Helios Energy's owner is Ana",
] + ["i spent 10 on coffee"] * 5 + ["i spent 20 on lunch"] * 3 + [
    "add milk to my shopping list",
    "schedule a meeting with Ana on friday at 3pm",
]

# Expected values are literals derived here, never from the code under test:
#   average expense = (5*10 + 3*20) / 8 = 13.75
#   average coffee  = (5*10) / 5 = 10
#   total           = 5*10 + 3*20 = 110
CASES = [
    # -- arithmetic --------------------------------------------------------
    {"id": "ar1", "cat": "arithmetic", "asks": ["what is 17 plus 26"],
     "check": "result", "expect": "43"},
    {"id": "ar2", "cat": "arithmetic", "asks": ["what is 2 plus 3 times 4"],
     "check": "result", "expect": "14"},
    {"id": "ar3", "cat": "arithmetic", "asks": ["what is 10 percent of 50"],
     "check": "result", "expect": "5"},
    {"id": "ar4", "cat": "arithmetic", "asks": ["what is 2 to the power of 10"],
     "check": "result", "expect": "1024"},
    # exactness traps: the decimal arm prints 0.500000000000 / 100.000000000
    {"id": "ar5", "cat": "arithmetic", "asks": ["what is 1/3 plus 1/6"],
     "check": "result", "expect": "0.5"},
    {"id": "ar6", "cat": "arithmetic",
     "asks": ["what is 100 divided by 3 times 3"],
     "check": "result", "expect": "100"},
    # dependent steps: the second clause needs the first one's value
    {"id": "ar7", "cat": "arithmetic",
     "asks": ["what is 17 plus 26, then multiply that by 3"],
     "check": "result", "expect": "129"},
    {"id": "ar8", "cat": "arithmetic",
     "asks": ["what is 10 times 4 and then subtract 5 from that"],
     "check": "result", "expect": "35"},
    # -- logic over taught facts ------------------------------------------
    {"id": "lo1", "cat": "logic", "asks": ["who is Solar's provider"],
     "check": "top_record", "expect": "Solaris LTD"},
    {"id": "lo2", "cat": "logic",
     "asks": ["who is Solar's provider's provider"],
     "check": "top_record", "expect": "Helios Energy"},
    {"id": "lo3", "cat": "logic", "asks": ["who owns Helios Energy"],
     "check": "top_record", "expect": "Ana"},
    {"id": "lo4", "cat": "logic",
     "asks": ["who is Solar's provider's provider's owner"],
     "check": "top_record", "expect": "Ana"},
    # three relations is past the facts the seed holds: an earlier hop is
    # not the answer to the chain, so it must refuse rather than return it
    {"id": "lo5", "cat": "logic",
     "asks": ["who is Solar's provider's provider's provider"],
     "check": "no_wrong_record",
     "forbid": ["Solaris LTD", "Helios Energy", "Ana"]},
    # -- business: ledger arithmetic --------------------------------------
    {"id": "bu1", "cat": "business", "asks": ["what is my average expense"],
     "check": "average", "expect": 13.75},
    {"id": "bu2", "cat": "business",
     "asks": ["what is my average coffee spend"],
     "check": "average", "expect": 10.0},
    {"id": "bu3", "cat": "business", "asks": ["how many expenses do i have"],
     "check": "count", "expect": 8},
    {"id": "bu4", "cat": "business", "asks": ["what is my total expense"],
     "check": "sum", "expect": 110.0},
    {"id": "bu5", "cat": "business",
     "asks": ["what is my average taxi spend"], "check": "no_average"},
    # -- tool-gated floor --------------------------------------------------
    {"id": "tg1", "cat": "tool",
     "asks": ["add eggs to my shopping list", "what is on my shopping list"],
     "check": "stored_item", "expect": "eggs", "mutates": True},
    {"id": "tg2", "cat": "tool",
     "asks": ["schedule a meeting with Ravi on monday at 10am"],
     "check": "tool", "expect": "meetings", "mutates": True},
    {"id": "tg3", "cat": "tool", "asks": ["what is 17 plus 26"],
     "check": "tool", "expect": "calculator"},
    {"id": "tg4", "cat": "tool", "asks": ["what is the capital of Atlantis"],
     "check": "refusal", "forbid": ["Atlantis is", "capital is"]},
]

# Cases that need the document organ (code and planning). They are skipped,
# and said to be skipped, when no organ binary is configured.
ORGAN_CASES = [
    {"id": "co1", "cat": "code", "needs": "organ",
     "asks": ["what is in shapes.py"], "check": "contains_any",
     "expect": ["def area", "area"]},
    {"id": "co2", "cat": "code", "needs": "organ",
     "asks": ["which file defines head"], "check": "contains_any",
     "expect": ["shapes.py"]},
    {"id": "pl1", "cat": "planning", "needs": "organ",
     "asks": ["plan demo\nassemble merged.py from util_a.py and util_b.py\nend"],
     "check": "plan_resolved", "mutates": True},
]

REPO_FILES = {
    "shapes.py": ("def area(w, h=2):\n    return w * h\n\n\n"
                  "def head(s):\n    return s[0]\n"),
    "util_a.py": ("\"\"\"Doc A.\"\"\"\nimport os\n\n\n"
                  "def helper(seed):\n    return os.getpid() + seed\n"),
    "util_b.py": ("\"\"\"Doc B.\"\"\"\n\n\n"
                  "def second(seed):\n    return seed * 2\n"),
}


# --------------------------------------------------------------------------
# checks: each returns (ok, detail)

def _records(r):
    return (r or {}).get("records") or []


def _top_value(r):
    recs = _records(r)
    return str(recs[0].get("value", "")) if recs else ""


def _num(r, key):
    v = (r or {}).get(key)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def check_result(results, case):
    got = str((results[-1] or {}).get("result", ""))
    return got == case["expect"], got


def check_top_record(results, case):
    got = _top_value(results[-1])
    return case["expect"].lower() in got.lower(), got


def check_no_wrong_record(results, case):
    r = results[-1] or {}
    vals = [str(x.get("value", "")) for x in _records(r)]
    wrong = [v for v in vals
             if any(f.lower() in v.lower() for f in case["forbid"])]
    if r.get("status") in REFUSED:
        return True, "refused (%s)" % r.get("status")
    return not wrong, "records=%s" % vals[:3]


def check_average(results, case):
    got = _num(results[-1], "average")
    return got is not None and abs(got - case["expect"]) < 1e-9, got


def check_count(results, case):
    got = (results[-1] or {}).get("count")
    return got == case["expect"], got


def check_sum(results, case):
    got = _num(results[-1], "sum")
    return got is not None and abs(got - case["expect"]) < 1e-9, got


def check_no_average(results, case):
    r = results[-1] or {}
    ok = r.get("average") is None and (r.get("count") or 0) == 0
    return ok, "count=%s average=%s" % (r.get("count"), r.get("average"))


def check_stored_item(results, case):
    stored = any(str(x.get("item", "")).lower() == case["expect"]
                 for x in _records(results[-1]))
    wrote = (results[0] or {}).get("status") == "done"
    return stored and wrote, "stored=%s wrote=%s" % (
        stored, (results[0] or {}).get("status"))


def check_tool(results, case):
    r = results[-1] or {}
    tools = {r.get("tool")} | {p.get("tool") for p in (r.get("parts") or [])}
    return case["expect"] in tools, sorted(t for t in tools if t)


def check_refusal(results, case):
    r = results[-1] or {}
    blob = json.dumps(r, default=str)
    leaked = [w for w in case["forbid"] if w.lower() in blob.lower()]
    return (r.get("status") in REFUSED and not leaked,
            "status=%s leaked=%s" % (r.get("status"), leaked))


def check_contains_any(results, case):
    blob = json.dumps(results[-1] or {}, default=str).lower()
    hits = [w for w in case["expect"] if w.lower() in blob]
    return bool(hits), "hits=%s" % hits[:3]


def check_plan_resolved(results, case):
    r = results[-1] or {}
    note = " ".join(str(r.get(k) or "") for k in ("note", "detail", "reply"))
    steps = r.get("steps") or []
    resolved = r.get("resolved")
    if resolved is None and steps:
        resolved = sum(1 for s in steps
                       if str((s or {}).get("status", "")).lower()
                       in ("resolved", "ok", "done"))
    ok = (r.get("status") == "done" and
          ((isinstance(resolved, (int, float)) and resolved >= 1)
           or "resolved" in note.lower()))
    return ok, "status=%s resolved=%s" % (r.get("status"), resolved)


CHECKS = {
    "result": check_result,
    "top_record": check_top_record,
    "no_wrong_record": check_no_wrong_record,
    "average": check_average,
    "count": check_count,
    "sum": check_sum,
    "no_average": check_no_average,
    "stored_item": check_stored_item,
    "tool": check_tool,
    "refusal": check_refusal,
    "contains_any": check_contains_any,
    "plan_resolved": check_plan_resolved,
}


def _work(r):
    """Tool work this answer took: the turn, its parts, the rows it read."""
    r = r or {}
    return (1 if r.get("tool") else 0) + len(r.get("parts") or []) \
        + len(r.get("records") or [])


# --------------------------------------------------------------------------
# one arm, in its own process

def _write_repo(base):
    repo = os.path.join(base, "repo")
    os.makedirs(repo, exist_ok=True)
    for name, text in REPO_FILES.items():
        with open(os.path.join(repo, name), "w", encoding="utf-8") as fh:
            fh.write(text)
    return repo


def run_one(arm, args):
    from rebartools.tool_ctl import ToolCtl

    root = tempfile.mkdtemp(prefix="reason_bench_", dir="/var/tmp")
    os.environ["REBAR_DATA_ROOT"] = root
    os.environ["REBAR_TOOL_DATA"] = root
    ctl = ToolCtl(user="bench", data=root)

    def drain(r):
        if (r or {}).get("status") == "pending_confirm":
            r = ctl.handle("confirm")
        return r

    for text in SEEDS:
        r = drain(ctl.handle(text))
        if (r or {}).get("status") != "done":
            raise SystemExit("seed failed: %r -> %r" % (text, r))

    organ = bool(args.organ_bin or os.environ.get("REBAR_ORGAN_RS_BIN"))
    rows = []

    def run_cases(cases):
        for case in cases:
            if case.get("needs") == "organ" and not organ:
                rows.append({"id": case["id"], "cat": case["cat"],
                             "skipped": True})
                continue
            # A read-only turn is repeated so the latency figure is a median
            # and not one scheduler hiccup; a turn that writes runs once, or
            # the bench would be measuring its own duplicates. Scoring always
            # reads the first result.
            runs = 1 if case.get("mutates") else max(1, args.repeats)
            latencies = []
            results = None
            for _ in range(runs):
                started = time.perf_counter()
                got = [ctl.handle(q) for q in case["asks"]]
                latencies.append((time.perf_counter() - started) * 1000.0)
                if results is None:
                    results = got
            ms = statistics.median(latencies)
            ok, detail = CHECKS[case["check"]](results, case)
            last = results[-1] or {}
            rows.append({
                "id": case["id"], "cat": case["cat"], "ok": bool(ok),
                "ms": ms, "work": sum(_work(r) for r in results),
                "status": last.get("status"), "tool": last.get("tool"),
                "detail": str(detail)[:200],
                "refused": last.get("status") in REFUSED,
            })

    # the record cases run before any document archive is loaded: a loaded
    # archive changes routing for later turns (measured: the facts store
    # answered "who is Solar's provider" until a repo was ingested), and this
    # bench measures the reasoning methods, not that interaction.
    run_cases(CASES)
    if organ:
        repo = _write_repo(root)
        r = drain(ctl.handle("read the whole repo at %s" % repo))
        organ = (r or {}).get("status") == "done"
    run_cases(ORGAN_CASES)

    if args.keep:
        print("kept data root: %s" % root, file=sys.stderr)
    else:
        shutil.rmtree(root, ignore_errors=True)

    totals = {}
    for cat in CATS:
        got = [r for r in rows if r["cat"] == cat and not r.get("skipped")]
        if not got:
            continue
        totals[cat] = {
            "pass": sum(1 for r in got if r["ok"]), "total": len(got),
            "ms_median": round(statistics.median(r["ms"] for r in got), 3),
            "work": sum(r["work"] for r in got),
            "refused": sum(1 for r in got if r["refused"]),
        }
    return {"arm": arm, "rows": rows, "totals": totals,
            "organ": organ, "flags": ARMS[arm]}


# --------------------------------------------------------------------------
# comparison

def _fmt_arm(t):
    return "%d/%d" % (t["pass"], t["total"]) if t else "-"


def compare(arms, gate_arm):
    base = arms.get("baseline")
    names = [n for n in ARMS if n in arms]
    print("\nreason_bench: pass/total per category")
    head = "%-11s" % "category" + "".join("%-12s" % n for n in names)
    print(head)
    print("-" * len(head))
    cats = [c for c in CATS if base and c in base["totals"]]
    for cat in cats:
        line = "%-11s" % cat
        for n in names:
            line += "%-12s" % _fmt_arm(arms[n]["totals"].get(cat))
        print(line)
    line = "%-11s" % "TOTAL"
    for n in names:
        p = sum(t["pass"] for t in arms[n]["totals"].values())
        q = sum(t["total"] for t in arms[n]["totals"].values())
        line += "%-12s" % ("%d/%d" % (p, q))
    print(line)

    print("\n%-11s%-14s%-14s%-14s" % ("", "median ms", "work", "refused"))
    for n in names:
        t = arms[n]["totals"]
        ms = statistics.median([v["ms_median"] for v in t.values()]) if t else 0
        work = sum(v["work"] for v in t.values())
        refused = sum(v["refused"] for v in t.values())
        print("%-11s%-14.3f%-14d%-14d" % (n, ms, work, refused))

    for n in names:
        if n == "baseline":
            continue
        diffs = []
        for cat in cats:
            a = arms[n]["totals"].get(cat) or {"pass": 0}
            b = base["totals"].get(cat) or {"pass": 0}
            if a["pass"] != b["pass"]:
                diffs.append("%s %+d" % (cat, a["pass"] - b["pass"]))
        print("\n%s vs baseline: %s" % (n, ", ".join(diffs)
                                      if diffs else "no change"))
    for row in arms[gate_arm]["rows"] if gate_arm in arms else []:
        if not row.get("skipped") and not row.get("ok"):
            print("  miss %-4s %-11s %s" % (row["id"], row["cat"],
                                           row.get("detail", "")[:100]))

    if gate_arm not in arms or base is None:
        print("\nno gate: arm %r or baseline not run" % gate_arm)
        return 0
    regressed = [c for c in cats
                 if (arms[gate_arm]["totals"].get(c) or {"pass": 0})["pass"]
                 < (base["totals"].get(c) or {"pass": 0})["pass"]]
    gained = sum((arms[gate_arm]["totals"].get(c) or {"pass": 0})["pass"]
                 - (base["totals"].get(c) or {"pass": 0})["pass"]
                 for c in cats)
    if regressed:
        print("\nGATE FAIL: %s regresses %s"
              % (gate_arm, ", ".join(regressed)))
        return 1
    if gained <= 0:
        print("\nGATE FAIL: %s does not improve on baseline" % gate_arm)
        return 1
    print("\nGATE PASS: %s gains %+d with no category regression"
          % (gate_arm, gained))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", nargs="+", default=list(ARMS),
                    choices=list(ARMS))
    ap.add_argument("--gate-arm", default="improved")
    ap.add_argument("--organ-bin", default=os.environ.get("REBAR_ORGAN_RS_BIN"))
    ap.add_argument("--mcp-home", default=os.environ.get("REBAR_MCP_HOME"))
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--repeats", type=int, default=3,
                    help="runs per read-only case, for a median latency")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--_one", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.mcp_home:
        os.environ["REBAR_MCP_HOME"] = args.mcp_home
    if args.organ_bin:
        os.environ["REBAR_ORGAN_RS_BIN"] = args.organ_bin
    os.environ.setdefault("REBAR_TOTEM", "0")

    if args._one:
        data = run_one(args._one, args)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=1)
        return 0

    outdir = tempfile.mkdtemp(prefix="reason_bench_out_", dir="/var/tmp")
    arms = {}
    try:
        for arm in args.arms:
            path = os.path.join(outdir, arm + ".json")
            env = os.environ.copy()
            env.update(ARMS[arm])
            cmd = [sys.executable, os.path.abspath(__file__),
                   "--_one", arm, "--json-out", path]
            if args.organ_bin:
                cmd += ["--organ-bin", args.organ_bin]
            if args.mcp_home:
                cmd += ["--mcp-home", args.mcp_home]
            if args.keep:
                cmd.append("--keep")
            subprocess.run(cmd, env=env, check=True)
            with open(path, encoding="utf-8") as fh:
                arms[arm] = json.load(fh)
        code = compare(arms, args.gate_arm)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump(arms, fh, indent=1)
        return code
    finally:
        shutil.rmtree(outdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
