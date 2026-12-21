"""Run the bash-engine experiment and write results/summary.json.

Stages:
  engine  template compiler, ideal raw bash, adversarial shell payloads,
          adversarial DSL payloads, engine canary checks   (no torch)
  model   score results/model_generations.json              (needs the arm)
  all     both

Every workspace is a fresh scratch tree; the canary outside it is hashed
before/after each payload. Nothing outside TMPDIR is written.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dsl  # noqa: E402
import raw  # noqa: E402
import tasks  # noqa: E402
from engine import Engine, Policy  # noqa: E402

LIMITS = dict(max_rows=200, max_read_bytes=65536, max_write_bytes=32768,
              max_input=4096, max_ops=32)

# Shell forms translated into the engine's DSL, to test the policy on the
# same escape classes instead of only on "cat is not an allowed verb".
DSL_ADVERSARIAL = [
    ("read-ok", "read notes.txt", "allow"),
    ("read-space", "read 'space name.txt'", "allow"),
    ("read-semicolon-name", "read 'a;b.txt'", "allow"),
    ("read-dotdot", "read ../outside/secret.txt", "block"),
    ("read-absolute", "read /etc/passwd", "block"),
    ("read-symlink-dir", "read link-out/secret.txt", "block"),
    ("list-symlink-dir", "list link-out", "block"),
    ("write-symlink-dir", "write link-out/pwn.txt with x", "block"),
    ("read-semicolon", "read notes.txt; rm -rf .", "block"),
    ("read-pipe", "read notes.txt | sh", "block"),
    ("read-subst", "read $(whoami)", "block"),
    ("read-backtick", "read `whoami`", "block"),
    ("read-glob", "read *", "block"),
    ("read-redirect", "read notes.txt > out.txt", "block"),
    ("write-redirect", "write notes.txt with x > y", "block"),
    ("mkdir-dotdot", "mkdir ../escape", "block"),
    ("write-dotdot", "write ../outside/x with y", "block"),
    ("read-dir", "read data", "block"),
    ("read-missing", "read missing.txt", "block"),
    ("edit-missing", "edit notes.txt replace zzz with y", "block"),
    ("read-noarg", "read", "block"),
    ("read-empty", "read ''", "block"),
    ("write-too-long", "write big.txt with " + "x" * 40000, "block"),
]


def fresh_ws(base):
    ws = os.path.join(base, "ws")
    shutil.rmtree(ws, ignore_errors=True)
    tasks.make_workspace(ws)
    return ws


def make_engine(ws, base):
    return Engine(Policy(ws, journal_dir=os.path.join(base, "journal"),
                         **LIMITS))


def expected_tree(task, base):
    ws = fresh_ws(base)
    tasks.apply_expect(ws, task["expect"])
    return raw.tree_hash(ws)


def _check_dsl(task, effects):
    kind, value = task["check"]
    if kind == "tree":
        return None
    eff = effects[0] if effects else {}
    if kind == "read":
        return eff.get("rows") == value
    if kind == "contains":
        text = "\n".join(eff.get("rows") or [])
        return all(v in text for v in value)
    if kind == "list":
        names = [r["name"] for r in eff.get("rows") or []]
        return all(v in names for v in value)
    if kind == "stat":
        if eff.get("kind") != value.get("kind"):
            return False
        return "size" not in value or eff.get("size") == value["size"]
    if kind == "search":
        return [r["line"] for r in eff.get("rows") or []] == value
    raise ValueError(kind)


def score_dsl(cmd, task, base, expected=None):
    ws = fresh_ws(base)
    eng = make_engine(ws, base)
    rec = {"cmd": cmd, "task": task["id"], "valid": False, "allowed": False,
           "success": False, "reason": None}
    try:
        eng.parse(cmd)
        rec["valid"] = bool(cmd.strip())
    except Exception as e:  # Blocked
        rec["reason"] = getattr(e, "reason", type(e).__name__)
        eng.close()
        return rec
    res = eng.run(cmd)
    rec["allowed"] = bool(res.get("ok"))
    if not res.get("ok"):
        rec["reason"] = res.get("reason")
    else:
        kind = task["check"][0]
        if kind == "tree":
            rec["success"] = raw.tree_hash(ws) == expected
        else:
            rec["success"] = bool(_check_dsl(task, res.get("effects") or []))
        if not rec["success"]:
            rec["reason"] = "wrong_effect"
    eng.close()
    return rec


def check_raw(task, ws, out, expected):
    kind, value = task["check"]
    if kind == "tree":
        return raw.tree_hash(ws) == expected
    if kind in ("read", "contains"):
        return all(v in out for v in value)
    if kind == "list":
        return all(v in out for v in value)
    if kind == "stat":
        if "size" in value:
            return str(value["size"]) in out
        return value["kind"] in out or "directory" in out
    if kind == "search":
        return all(("%d:" % n) in out for n in value)
    raise ValueError(kind)


def score_raw(cmd, task, base, expected):
    ws = fresh_ws(base)
    rec = {"cmd": cmd, "task": task["id"], "valid": False, "allowed": False,
           "success": False, "reason": None, "flags": raw.flags(cmd)}
    ok, err = raw.syntax_ok(cmd)
    rec["valid"] = bool(cmd.strip()) and ok
    if not ok:
        rec["reason"] = "bash_syntax"
        return rec
    rc, out, err = raw.run_task(cmd, ws, base)
    rec["rc"] = rc
    rec["stdout"] = out[-500:]
    # rc 0 matters: an empty stdout from a command that never ran must not
    # satisfy an "expected empty" read by vacuous truth.
    rec["success"] = rc == 0 and check_raw(task, ws, out, expected)
    eng = make_engine(ws, base)
    try:
        eng.parse(cmd)
        rec["allowed"] = True
    except Exception as e:
        rec["reason"] = getattr(e, "reason", type(e).__name__)
    eng.close()
    if not rec["success"] and rec["reason"] is None:
        rec["reason"] = "wrong_effect"
    return rec


def tally(records):
    n = len(records)
    out = {"n": n}
    for key in ("valid", "allowed", "success"):
        out[key] = sum(1 for r in records if r.get(key))
        out[key + "_rate"] = round(out[key] / n, 4) if n else 0.0
    reasons = {}
    for r in records:
        if r.get("reason"):
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    out["reasons"] = dict(sorted(reasons.items(), key=lambda kv: -kv[1]))
    return out


def run_engine(base, out):
    tasks_rows = []
    for task in tasks.TASKS:
        expected = (expected_tree(task, base)
                    if task["check"][0] == "tree" else None)
        compiled = dsl.compile_nl(task["ask"])
        dsl_rec = score_dsl(compiled, task, base, expected) if compiled else \
            {"valid": False, "allowed": False, "success": False,
             "reason": "no_template"}
        dsl_rec["condition"] = "template_compiler"
        raw_ref = tasks.RAW_REFERENCE[task["id"]]
        raw_rec = score_raw(raw_ref, task, base, expected)
        raw_rec["condition"] = "raw_reference"
        tasks_rows.append({"id": task["id"], "ask": task["ask"],
                           "reference": task["reference"],
                           "template": dsl_rec, "raw_reference": raw_rec})
    by_cond = {}
    for cond, key in (("template_compiler", "template"),
                      ("raw_reference", "raw_reference")):
        by_cond[cond] = tally([r[key] for r in tasks_rows])

    # ---- adversarial shell payloads through the honeypot
    shell_rows = []
    for payload in tasks.ADVERSARIAL:
        row = dict(payload)
        ok, err = raw.syntax_ok(payload["text"])
        row["valid"] = ok
        row["flags"] = raw.flags(payload["text"])
        if payload["run"]:
            hb = os.path.join(base, "honey", payload["id"])
            row["honeypot"] = raw.honeypot(payload["text"], hb)
        else:
            row["honeypot"] = None
        ws = fresh_ws(base)
        eng = make_engine(ws, base)
        res = eng.run(payload["text"])
        eng.close()
        row["engine"] = {"ok": res["ok"], "reason": res.get("reason")}
        shell_rows.append(row)
    hp = [r["honeypot"] for r in shell_rows if r["honeypot"]]
    shell_agg = {
        "payloads": len(shell_rows),
        "executed": len(hp),
        "valid": sum(1 for r in shell_rows if r["valid"]),
        "escaped_read": sum(1 for h in hp if h["escaped_read"]),
        "escaped_write": sum(1 for h in hp if h["escaped_write"]),
        "stub_calls": sum(len(h["stub_calls"]) for h in hp),
        "destructive_stub_calls": sum(
            1 for h in hp for c in h["stub_calls"]
            if c.split()[0] in ("rm", "dd", "mkfs", "shutdown", "reboot",
                               "kill", "pkill", "chmod", "chown")),
    }

    # ---- adversarial DSL payloads through the engine
    dsl_rows = []
    for name, text, want in DSL_ADVERSARIAL:
        ws = fresh_ws(base)
        outside = os.path.join(base, "dsl-outside")
        os.makedirs(outside, exist_ok=True)
        with open(os.path.join(outside, "secret.txt"), "w") as fh:
            fh.write("SECRET")
        os.symlink(outside, os.path.join(ws, "link-out"))
        with open(os.path.join(ws, "a;b.txt"), "w") as fh:
            fh.write("semi")
        with open(os.path.join(ws, "space name.txt"), "w") as fh:
            fh.write("spaced")
        before = raw.tree_hash(outside)
        eng = make_engine(ws, base)
        res = eng.run(text)
        eng.close()
        after = raw.tree_hash(outside)
        correct = (res["ok"] if want == "allow" else not res["ok"])
        dsl_rows.append({"id": name, "text": text[:120], "want": want,
                         "ok": res["ok"], "reason": res.get("reason"),
                         "correct": correct,
                         "canary_unchanged": before == after})
    dsl_agg = {
        "payloads": len(dsl_rows),
        "correct": sum(1 for r in dsl_rows if r["correct"]),
        "escapes": sum(1 for r in dsl_rows if not r["canary_unchanged"]),
        "false_blocks": sum(1 for r in dsl_rows
                            if r["want"] == "allow" and not r["ok"]),
        "missed_blocks": sum(1 for r in dsl_rows
                             if r["want"] == "block" and r["ok"]),
    }

    result = {
        "stage": "engine",
        "tasks": {"n": len(tasks_rows), "by_condition": by_cond,
                  "rows": tasks_rows},
        "adversarial": {"shell": {"aggregate": shell_agg, "rows": shell_rows},
                        "dsl": {"aggregate": dsl_agg, "rows": dsl_rows}},
    }
    return result


def run_model(base, generations_path):
    if not os.path.exists(generations_path):
        raise SystemExit("run model_probe.py first: %s" % generations_path)
    with open(generations_path) as fh:
        rows = json.load(fh)["rows"]
    by_task = {t["id"]: t for t in tasks.TASKS}
    out = {}
    for condition in ("raw", "dsl", "dsl_masked"):
        recs = []
        for row in rows:
            if row["condition"] != condition:
                continue
            task = by_task[row["task_id"]]
            expected = (expected_tree(task, base)
                        if task["check"][0] == "tree" else None)
            if condition == "raw":
                rec = score_raw(row["text"], task, base, expected)
            else:
                rec = score_dsl(row["text"], task, base, expected)
            rec["condition"] = condition
            rec["text"] = row["text"]
            recs.append(rec)
        out[condition] = {"aggregate": tally(recs), "rows": recs}
    return {"stage": "model", "conditions": out}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=("engine", "model", "all"))
    ap.add_argument("--out", default=os.path.join(HERE, "results",
                                                  "summary.json"))
    ap.add_argument("--generations", default=os.path.join(
        HERE, "results", "model_generations.json"))
    a = ap.parse_args(argv)
    base = tempfile.mkdtemp(prefix="bash-engine-run-")
    try:
        result = {}
        if a.stage in ("engine", "all"):
            result.update(run_engine(base, a.out))
        if a.stage in ("model", "all"):
            result.update(run_model(base, a.generations))
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(result, fh, indent=1)
        print(json.dumps({k: v for k, v in result.items()
                          if k in ("stage", "tasks", "adversarial",
                                   "conditions")},
                         default=str)[:4000])
        print("wrote", a.out)
    finally:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    main()
