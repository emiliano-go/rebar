#!/usr/bin/env python
"""Regression suite for the Rebar-native subagent orchestration layer.

    python3 tool_system/rebar_subagents_test.py

The contract under test is the bounded one: a plan is deterministic and
lease-disjoint, a run never exceeds its concurrency, a crate that leaves its
lease or fails verification is a veto, a failed integration check rolls the
cherry-pick back, a passing run merges with provenance, and the real Rebar HTTP
worker applies a bounded reply inside a worktree.  Every scenario runs against
throwaway git repositories; the Rebar endpoint is a local fake speaking the
documented chat-completions shape, so nothing here needs a model, a network, a
checkpoint or the real checkout.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _path in (HERE, ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import crate  # noqa: E402
import rebar_mcp  # noqa: E402
import rebar_subagents as rs  # noqa: E402
from organ import subagent_plan as sp  # noqa: E402

CHECKS = 0
FAILS = []
TEMP_DIRS = []


def check(name, cond, detail=""):
    global CHECKS
    CHECKS += 1
    if cond:
        print("PASS %s" % name)
    else:
        FAILS.append(name)
        print("FAIL %s  %s" % (name, str(detail)[:400]))


def sh(*args, cwd=None):
    done = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError("%s failed: %s" % (" ".join(args),
                                             done.stderr.strip()))
    return done.stdout


def write(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def temp_dir(prefix):
    path = tempfile.mkdtemp(prefix=prefix)
    TEMP_DIRS.append(path)
    return path


def make_repo(path):
    os.makedirs(path)
    sh("git", "init", "-q", cwd=path)
    write(os.path.join(path, "docs", "a.md"), "base\n")
    write(os.path.join(path, "src", "x.py"), "X = 0\n")
    write(os.path.join(path, "README.md"), "readme\n")
    sh("git", "add", "-A", cwd=path)
    sh("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
       "-m", "base", cwd=path)
    return path


def head(repo):
    return sh("git", "-C", repo, "rev-parse", "HEAD").strip()


def py(code):
    return [sys.executable, "-c", code]


def sandbox(prefix="subagent-"):
    """A throwaway base with one git checkout and one crate root."""
    base = temp_dir(prefix)
    repo = make_repo(os.path.join(base, "repo"))
    return base, repo, os.path.join(base, "root")


def subtask(goal="edit one tree", paths=("docs",), **over):
    row = {"goal": goal, "allowed_paths": list(paths),
           "verify": [{"name": "ok", "argv": py("import sys; sys.exit(0)"),
                       "timeout_s": 30}]}
    row.update(over)
    return row


def read(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def read_json(path):
    return json.loads(read(path))


def run_dirs(root):
    path = os.path.join(root, "runs")
    return sorted(os.listdir(path)) if os.path.isdir(path) else []


def raises(fn, kind):
    try:
        fn()
    except kind:
        return True
    except Exception:
        return False
    return False


# --------------------------------------------------------------------------
# the planning organ
# --------------------------------------------------------------------------
def test_decompose():
    plan = sp.decompose("tidy the docs and the source",
                        targets=["docs/a.md", "docs/b.md", "src/x.py"])
    check("targets group into one task per top-level tree",
          [t["allowed_paths"] for t in plan["tasks"]]
          == [["docs/a.md", "docs/b.md"], ["src/x.py"]], plan["tasks"])
    again = sp.decompose("tidy the docs and the source",
                         targets=["docs/a.md", "docs/b.md", "src/x.py"])
    check("the same request plans the same digest",
          plan["digest"] == again["digest"], (plan["digest"],
                                             again["digest"]))
    one = sp.decompose("tidy", targets=["docs/a.md", "src/x.py"],
                       limits={"max_tasks": 1})
    check("max_tasks buckets disjoint groups into one task",
          len(one["tasks"]) == 1
          and one["tasks"][0]["allowed_paths"] == ["docs/a.md", "src/x.py"],
          one["tasks"])
    check("a plan with no verification is still a valid plan",
          sp.plan_errors(plan) == [], sp.plan_errors(plan))
    check("an absolute target is refused",
          raises(lambda: sp.decompose("x", targets=["/etc/passwd"]),
                 sp.PlanError))
    check("a parent traversal target is refused",
          raises(lambda: sp.decompose("x", targets=["docs/../../etc"]),
                 sp.PlanError))
    check("overlapping explicit leases are refused",
          raises(lambda: sp.decompose(
              "x", subtasks=[subtask(paths=["docs"]),
                             subtask(paths=["docs/a.md"])]),
              sp.PlanError))
    check("a plan without targets or subtasks is refused",
          raises(lambda: sp.decompose("just words"), sp.PlanError))
    check("targets and subtasks together are refused",
          raises(lambda: sp.decompose("x", targets=["docs"],
                                      subtasks=[subtask()]), sp.PlanError))
    check("max_tasks above the hard cap is refused",
          raises(lambda: sp.normalize_limits({"max_tasks": 99}),
                 sp.PlanError))
    tampered = json.loads(json.dumps(plan))
    tampered["tasks"][0]["goal"] = "something else"
    check("a tampered plan digest is caught",
          any("digest" in error for error in sp.plan_errors(tampered)),
          sp.plan_errors(tampered))


# ---------------------------------------------------------------------------
# plan, lease and surface refusals
# ---------------------------------------------------------------------------
def test_plan_and_refusals():
    base, repo, root = sandbox("subagent-plan-")
    worker = rs.command_worker(py("pass"))
    out = rs.plan_run("nothing yet", repo, targets=["docs", "src"],
                     worker=worker, root=root)
    check("a plan writes a run directory without a worktree",
          out["ok"] and out["run"]["created"]
          and not any(os.path.exists(os.path.join(
              out["run"]["dir"], "crates", crate_id, "worktree"))
              for crate_id in out["run"]["crates"])
          and not os.path.exists(os.path.join(out["run"]["dir"],
                                              "integration")), out)
    before = run_dirs(root)
    rejected = rs.execute(
        "overlap", repo,
        subtasks=[subtask(goal="left", paths=["docs"]),
                  subtask(goal="right", paths=["docs/a.md"])],
        worker=worker, root=root)
    check("an overlapping plan is refused before a run is written",
          rejected["ok"] is False and rejected["stage"] == "plan"
          and run_dirs(root) == before, rejected)
    check("the refusal names the lease conflict",
          "overlapping path leases" in rejected["error"]["message"],
          rejected["error"])
    check("build_spec refuses allow_overlap outright",
          raises(lambda: rs.build_spec(
              out["plan"], repo, worker, allow_overlap=True),
              rs.SubagentError))
    bad_repo = rs.execute("x", os.path.join(base, "missing"),
                          targets=["docs"], worker=worker, root=root)
    check("a repo that is not a checkout is a structured error",
          bad_repo["ok"] is False and "git checkout"
          in bad_repo["error"]["message"], bad_repo)


# --------------------------------------------------------------------------
# bounded concurrency
# --------------------------------------------------------------------------
PROBE_SRC = """
import json, os, time
task = json.load(open(os.environ["CRATE_TASK"]))
path = task["allowed_paths"][0].rstrip("/")
os.makedirs(path, exist_ok=True)
start = time.time()
time.sleep(float(os.environ.get("PROBE_SLEEP", "0.6")))
end = time.time()
open(os.path.join(path, "probe.txt"), "w").write("probe\\n")
with open(os.environ["PROBE_LOG"], "a") as fh:
    fh.write(json.dumps({"id": os.environ["CRATE_ID"],
                         "start": start, "end": end}) + "\\n")
json.dump({"claims": [{"text": "probed", "evidence": path}]},
          open(os.environ["CRATE_RESULT"], "w"))
"""


def max_overlap(rows):
    events = []
    for row in rows:
        events.append((row["start"], 1))
        events.append((row["end"], -1))
    events.sort(key=lambda event: (event[0], event[1]))
    current = best = 0
    for _at, delta in events:
        current += delta
        best = max(best, current)
    return best


def probe_run(concurrency, count=4):
    base, repo, root = sandbox("subagent-probe-")
    probe = write(os.path.join(base, "probe.py"), PROBE_SRC)
    log = os.path.join(base, "probe.log")
    worker = rs.command_worker([sys.executable, probe],
                               env={"PROBE_LOG": log, "PROBE_SLEEP": "0.6"},
                               timeout_s=60)
    subtasks = [subtask(goal="probe %d" % i, paths=["t%d" % (i + 1)])
                for i in range(count)]
    out = rs.execute("probe", repo, subtasks=subtasks, worker=worker,
                     limits={"max_crates": count,
                             "max_concurrency": concurrency,
                             "max_seconds": 120},
                     root=root, merge=False)
    rows = [json.loads(line) for line in
            read(log).splitlines() if line.strip()] if os.path.exists(log) else []
    return out, rows


def test_bounded_concurrency():
    out2, rows2 = probe_run(2)
    overlap2 = max_overlap(rows2)
    check("four crates at concurrency 2 all pass",
          out2["ok"] and len(rows2) == 4, (out2.get("ok"), len(rows2)))
    check("concurrency 2 never runs more than two workers at once",
          overlap2 <= 2, overlap2)
    check("concurrency 2 actually uses the second slot", overlap2 == 2,
          overlap2)
    out1, rows1 = probe_run(1)
    check("concurrency 1 never overlaps", out1["ok"]
          and max_overlap(rows1) == 1, max_overlap(rows1))


# --------------------------------------------------------------------------
# verification veto and integration rollback
# --------------------------------------------------------------------------
def test_verification_veto():
    base, repo, root = sandbox("subagent-veto-")
    worker = rs.command_worker(
        py("open('docs/a.md','a').write('edit\\n')"), timeout_s=30)
    out = rs.execute(
        "edit docs", repo,
        subtasks=[subtask(paths=["docs"],
                          verify=[{"name": "red",
                                   "argv": py("import sys; sys.exit(1)"),
                                   "timeout_s": 30}])],
        worker=worker, root=root, merge=True)
    check("a failing verification is a veto, not a merge",
          out["ok"] is False and out["stage"] == "run"
          and out["exit"] == crate.EXIT_VETO, out)
    check("the crate state is failed",
          out["crates"][0]["state"] == crate.FAILED, out["crates"])
    run_dir = out["dir"]
    check("no integration record exists after a veto",
          not os.path.exists(os.path.join(run_dir, "integration.json")))
    task = read_json(os.path.join(run_dir, "crates",
                                  out["crates"][0]["crate"], "task.json"))
    check("the failed worktree is kept as evidence",
          os.path.exists(task["worktree"]))
    gate = read_json(os.path.join(run_dir, "crates",
                                 out["crates"][0]["crate"], "gate.json"))
    check("the gate names the failing check",
          any("verify red exited 1" in reason for reason in gate["reasons"]),
          gate["reasons"])


def _two_task_repo(prefix):
    base, repo, root = sandbox(prefix)
    worker = rs.command_worker(py(
        "import json, os;"
        "task=json.load(open(os.environ['CRATE_TASK']));"
        "path=task['allowed_paths'][0];"
        "open(os.path.join(path, 'made.txt'),'w').write(path+'\\n');"
        "json.dump({'claims':[{'text':'wrote '+path,'evidence':path}]},"
        "open(os.environ['CRATE_RESULT'],'w'))"),
        timeout_s=30)
    subtasks = [subtask(goal="docs task", paths=["docs"], id_hint="docs"),
                subtask(goal="src task", paths=["src"], id_hint="src")]
    return repo, root, worker, subtasks


def test_integration_rollback():
    repo, root, worker, subtasks = _two_task_repo("subagent-rollback-")
    out = rs.execute("two edits", repo, subtasks=subtasks, worker=worker,
                     integration_verify=[{
                         "name": "never", "argv": py("import sys; sys.exit(1)"),
                         "timeout_s": 30}],
                     root=root, merge=True)
    merged = out["merged"] or {}
    check("a failing integration check rejects the first cherry-pick",
          out["ok"] is False and merged.get("exit") == crate.EXIT_VETO
          and merged.get("merged") == [], merged)
    check("the integration tip is rolled back to the base",
          merged.get("tip") == out["base"], (merged.get("tip"), out["base"]))
    record = read_json(os.path.join(out["dir"], "integration.json"))
    check("the rollback is recorded, not just returned",
          record["tip"] == out["base"] and record["rejected"], record)

    repo, root, worker, subtasks = _two_task_repo("subagent-rollback2-")
    out = rs.execute(
        "two edits", repo, subtasks=subtasks, worker=worker,
        integration_verify=[{
            "name": "no_src", "timeout_s": 30,
            "argv": py("import os, sys; sys.exit(1 if "
                       "os.path.exists('src/made.txt') else 0)")}],
        root=root, merge=True)
    merged = out["merged"] or {}
    check("the first pick stays when only the second fails",
          len(merged.get("merged") or []) == 1
          and merged["rejected"][0]["crate"].endswith("-src"), merged)
    check("the tip is the first integrated commit",
          merged.get("tip") == merged["merged"][0]["integrated_commit"],
          merged)
    check("the rejected change is absent from the integration worktree",
          not os.path.exists(os.path.join(merged["worktree"], "src",
                                          "made.txt")))
    check("the accepted change is present",
          os.path.exists(os.path.join(merged["worktree"], "docs",
                                      "made.txt")))


# --------------------------------------------------------------------------
# merge and provenance
# --------------------------------------------------------------------------
def test_merge_and_provenance():
    repo, root, worker, subtasks = _two_task_repo("subagent-merge-")
    base = head(repo)
    out = rs.execute("two edits", repo, subtasks=subtasks, worker=worker,
                     root=root, merge=True)
    check("a passing run merges", out["ok"] is True
          and out["stage"] == "done", out)
    merged = out["merged"] or {}
    check("both crates integrate", len(merged.get("merged") or []) == 2,
          merged)
    check("the integration tip is two commits over the base",
          sh("git", "-C", merged["worktree"], "rev-list", "--count",
             "%s..%s" % (base, merged["tip"])).strip() == "2")
    for path in ("docs/made.txt", "src/made.txt"):
        check("the integration worktree holds %s" % path,
              os.path.exists(os.path.join(merged["worktree"], path)))
    prov = out["provenance"]
    check("provenance carries the plan and spec digests",
          prov["plan_digest"] == out["plan_digest"]
          and len(prov["spec_digest"]) == 64
          and len(prov["digest"]) == 64, prov)
    rows = prov["crates"]
    check("every crate carries base, commit and its three digests",
          len(rows) == 2 and all(
              row["base"] == base and row["commit"]
              and row["contract_digest"] and row["worker_digest"]
              and row["gate_digest"] for row in rows), rows)
    check("every integrated commit is an ancestor of the tip",
          all(subprocess.run(
              ["git", "-C", repo, "merge-base", "--is-ancestor",
               row["integrated_commit"], merged["tip"]]).returncode == 0
              for row in merged["merged"]), merged["merged"])
    check("worker claims reach provenance",
          all(row["claims"] for row in rows), rows)
    check("the source checkout is untouched by run and merge",
          head(repo) == base
          and not sh("git", "-C", repo, "status", "--porcelain").strip())
    check("the outcome is written next to the run",
          read_json(out["outcome_path"])["run"] == out["run"])
    check("status of a merged run is readable",
          rs.status(out["dir"])["exit"] == crate.EXIT_PASS)
    check("merging twice returns the cached record",
          rs.merge(out["dir"]).get("cached") is True)


# --------------------------------------------------------------------------
# the real Rebar HTTP worker
# --------------------------------------------------------------------------
class _RebarHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length))
        prompt = (body.get("messages") or [{}])[-1].get("content") or ""
        self.server.owner.requests.append({
            "path": self.path,
            "authorization": self.headers.get("Authorization"),
            "session": self.headers.get("X-Session-Id"),
            "model": body.get("model"),
            "prompt": prompt,
        })
        reply = self.server.owner.reply(prompt, body)
        payload = json.dumps({
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant",
                                     "content": json.dumps(reply)}}],
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class FakeRebar:
    def __init__(self, reply):
        self.requests = []
        self.reply = reply
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _RebarHandler)
        self.server.owner = self
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()

    @property
    def endpoint(self):
        return "http://127.0.0.1:%d" % self.server.server_address[1]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _first_lease(prompt):
    section = prompt.split("Allowed paths", 1)[-1]
    for line in section.splitlines():
        if line.startswith("- "):
            return line[2:].strip()
    return "docs"


def test_rebar_http_worker():
    api_key_env = "REBAR_SUBAGENT_TEST_KEY"
    os.environ[api_key_env] = "test-secret-value"
    fake = FakeRebar(lambda prompt, body: {
        "files": {_first_lease(prompt) + "/from-rebar.txt":
                  "written by a Rebar worker\n"},
        "claims": [{"text": "wrote a file", "evidence": _first_lease(prompt)}],
        "notes": {"backend": "fake-rebar"},
    })
    try:
        repo, root, _unused, subtasks = _two_task_repo("subagent-http-")
        # the helper's command worker is replaced by the real worker
        worker = rs.rebar_worker(fake.endpoint, model="rebar",
                                 api_key_env=api_key_env, timeout_s=60)
        out = rs.execute("write from rebar", repo, subtasks=subtasks,
                         worker=worker, root=root, merge=True)
        check("the Rebar HTTP worker completes a crate end to end",
              out["ok"] is True, out)
        check("the worker's edit is in the integration worktree",
              out["merged"] and all(
                  os.path.exists(os.path.join(out["merged"]["worktree"],
                                              tree, "from-rebar.txt"))
                  for tree in ("docs", "src")), out.get("merged"))
        check("the worker calls the documented chat route",
              fake.requests and all(
                  row["path"] == "/v1/chat/completions"
                  for row in fake.requests), fake.requests[:1])
        check("the API key crosses by passthrough, not by file",
              all(row["authorization"] == "Bearer test-secret-value"
                  for row in fake.requests)
              and "test-secret-value" not in json.dumps(out["provenance"]),
              fake.requests[:1])
        check("each crate gets its own session id",
              len({row["session"] for row in fake.requests}) == 2
              and all((row["session"] or "").startswith("rebar-subagent-")
                      for row in fake.requests),
              [row["session"] for row in fake.requests])
        check("the model name is forwarded",
              all(row["model"] == "rebar" for row in fake.requests))
        check("worker claims reach the crate result",
              all(row["claims"] for row in out["provenance"]["crates"]),
              out["provenance"]["crates"])

        # A reply that leaves the lease is refused by the worker itself.
        escape = FakeRebar(lambda prompt, body: {
            "files": {"escape.txt": "not mine\n"},
            "claims": [{"text": "tried to escape", "evidence": "escape.txt"}]})
        try:
            repo, root, _unused, subtasks = _two_task_repo("subagent-http2-")
            worker = rs.rebar_worker(escape.endpoint, api_key_env=api_key_env,
                                     timeout_s=60)
            out = rs.execute("escape", repo, subtasks=subtasks[:1],
                             worker=worker, root=root, merge=True)
            check("a worker edit outside the lease is a veto",
                  out["ok"] is False and out["crates"][0]["state"]
                  == crate.FAILED, out)
            log = read(os.path.join(out["dir"], "crates",
                                    out["crates"][0]["crate"], "worker.log"))
            check("the worker log names the lease refusal",
                  "path outside the lease" in log, log[-300:])
        finally:
            escape.close()
    finally:
        fake.close()
        os.environ.pop(api_key_env, None)


# --------------------------------------------------------------------------
# research mode: lanes, evidence aggregation, multi-round worker
# --------------------------------------------------------------------------
def _lane_query(prompt):
    return prompt.split("Question for this lane:", 1)[1].splitlines()[0].strip()


def _research_reply(prompt, body):
    query = _lane_query(prompt)
    round_no = int(re.search(r"Round (\d+) of", prompt).group(1))
    if round_no > 1:
        return {"claims": [], "sources": [],
                "notes": {"done": "no new claims this round"}}
    return {
        "claims": [
            {"text": "shared finding across lanes",
             "citations": [{"source": "https://example.org/shared",
                            "quote": "shared"}]},
            {"text": "lane finding for " + query,
             "citations": [{"source": "https://example.org/"
                                     + query.replace(" ", "-"),
                            "quote": query}]},
        ],
        "sources": [{"url": "https://example.org/shared",
                     "title": "shared"}],
        "notes": {"lane": query},
    }


def test_research_end_to_end():
    key = "REBAR_SUBAGENT_RESEARCH_KEY"
    os.environ[key] = "research-secret"
    fake = FakeRebar(_research_reply)
    try:
        _base, repo, root = sandbox("subagent-research-")
        worker = rs.rebar_worker(fake.endpoint, api_key_env=key,
                                 mode="research", rounds=2, timeout_s=60)
        out = rs.research("Compare alpha and beta", repo,
                          lanes=["alpha", "beta"], worker=worker,
                          output_dir="research/out", root=root,
                          limits={"max_crates": 2, "max_concurrency": 2,
                                  "max_seconds": 120})
        check("research returns a verified pack", out["ok"] is True, out)
        evidence = out["evidence"]
        check("a claim repeated in two lanes is one claim",
              len(evidence["claims"]) == 3, evidence["claims"])
        shared = [claim for claim in evidence["claims"]
                  if "shared" in claim["text"]]
        check("the shared claim carries both lanes",
              shared and set(shared[0]["lanes"])
              == {"lane-01-alpha", "lane-02-beta"}, shared)
        check("sources are deduped", len(evidence["sources"]) == 3,
              evidence["sources"])
        check("every lane produced evidence",
              all(lane["state"] == "evidence"
                  for lane in evidence["lanes"]), evidence["lanes"])
        check("no lane is a gap", evidence["gaps"] == [], evidence["gaps"])
        check("the research worker ran two rounds per lane",
              len(fake.requests) == 4, len(fake.requests))
        check("round two is told what was already collected",
              any("Already collected" in row["prompt"]
                  for row in fake.requests))
        check("the evidence file reaches the integration worktree",
              os.path.exists(os.path.join(
                  out["merged"]["worktree"],
                  "research/out/lane-01-alpha/evidence.json")))
        check("the pack is written next to the run",
              os.path.exists(out["pack_path"]))
        check("the router is consulted and the lanes override it",
              out["assessment"]["decision"] == "research_lanes"
              and out["assessment_overridden"] is True, out["assessment"])
        check("the source checkout is untouched",
              not sh("git", "-C", repo, "status", "--porcelain").strip())
    finally:
        fake.close()
        os.environ.pop(key, None)


def test_research_evidence_veto():
    _base, repo, root = sandbox("subagent-research-veto-")
    worker = rs.command_worker(py(
        "import json, os;"
        "task=json.load(open(os.environ['CRATE_TASK']));"
        "lease=task['allowed_paths'][0];"
        "os.makedirs(lease, exist_ok=True);"
        "open(os.path.join(lease,'evidence.json'),'w').write("
        "json.dumps({'claims':[{'text':''}]}))"), timeout_s=30)
    out = rs.research("what is x", repo, lanes=["alpha"], worker=worker,
                      output_dir="research/out", root=root,
                      limits={"max_crates": 1, "max_seconds": 120})
    check("malformed evidence is a veto", out["ok"] is False, out)
    check("the pack records the missing lane as a gap",
          bool(out["evidence"]["gaps"]), out["evidence"])
    run_dir = out["dir"]
    crate_id = read_json(os.path.join(run_dir, "run.json"))["crates"][0]
    gate = read_json(os.path.join(run_dir, "crates", crate_id, "gate.json"))
    check("the evidence check names the malformed claim",
          "claims[0].text" in json.dumps(gate["checks"]["commands"]),
          gate["checks"]["commands"])


def test_router():
    comparison = rs.assess("Compare SQLite and PostgreSQL for analytics")
    check("a comparison routes to research lanes",
          comparison["decision"] == "research_lanes", comparison)
    check("small talk needs no subagents",
          rs.assess("hi")["decision"] == "no_subagents")
    multi = rs.assess("Update docs and changelog",
                      targets=["docs", "CHANGELOG.md"])
    check("a multi-tree edit routes to parallel subagents",
          multi["decision"] == "parallel_subagents", multi)
    check("the assessment is deterministic",
          comparison["digest"] == rs.assess(
              "Compare SQLite and PostgreSQL for analytics")["digest"])
    check("cost is workers, turns and seconds",
          comparison["cost"]["workers"]
          == comparison["suggested"]["subtasks"]
          and comparison["cost"]["turns"]
          == comparison["cost"]["workers"] * 2
          and comparison["cost"]["est_usd"] is None,
          comparison["cost"])
    check("confidence is a probability",
          0.0 <= comparison["confidence"] <= 1.0,
          comparison["confidence"])
    check("a negative context size is refused",
          raises(lambda: rs.assess("x", context_chars=-1), ValueError))
    _base, repo, root = sandbox("subagent-assess-")
    refused = rs.execute(
        "Research the state of the art in local-first databases", repo,
        root=root)
    check("execute without paths reports the assessment instead of guessing",
          refused["ok"] is False and refused["stage"] == "assess"
          and refused["assessment"]["decision"] == "research_lanes", refused)


# --------------------------------------------------------------------------
# the MCP surface
# --------------------------------------------------------------------------
def test_mcp_surface():
    tools = {tool["name"]: tool for tool in rebar_mcp.TOOLS}
    check("rebar_subagents is on the MCP tool list",
          "rebar_subagents" in tools, sorted(tools))
    check("rebar_subagents is dispatched",
          "rebar_subagents" in rebar_mcp.DISPATCH)
    schema = tools["rebar_subagents"]["inputSchema"]
    check("the tool schema has the bounded operations",
          set(schema["properties"]["operation"]["enum"])
          == {"assess", "plan", "run", "research", "status", "merge",
              "cleanup"}, schema)
    check("the tool schema offers no allow_overlap switch",
          "allow_overlap" not in schema["properties"], schema["properties"])
    _base, repo, root = sandbox("subagent-mcp-")
    routed = rebar_mcp.call_rebar_subagents({
        "operation": "assess", "request": "Compare SQLite and PostgreSQL"})
    check("the MCP surface routes a request",
          routed["isError"] is False
          and routed["structuredContent"]["decision"] == "research_lanes",
          routed)
    out = rebar_mcp.call_rebar_subagents({
        "operation": "plan", "repo": repo, "request": "plan only",
        "targets": ["docs"], "limits": {"max_crates": 1}, "root": root,
        "worker": {"backend": "rebar-http", "endpoint": "http://127.0.0.1:9"},
    })
    check("the MCP handler plans a run",
          out["isError"] is False and out["structuredContent"]["ok"] is True,
          out.get("structuredContent"))
    missing = rebar_mcp.call_rebar_subagents({"operation": "status",
                                              "run": os.path.join(root,
                                                                  "nope")})
    check("a status call on a missing run is a structured error",
          missing["isError"] is True
          and "not a crate run directory" in missing["content"][0]["text"],
          missing)
    refused = rebar_mcp.call_rebar_subagents({
        "operation": "plan", "repo": repo, "request": "x",
        "targets": ["docs"], "root": root,
        "worker": {"argv": [sys.executable, "-c", "print(1)"]}})
    check("the MCP surface refuses an arbitrary worker argv",
          refused["isError"] is True
          and "worker argv is refused" in refused["content"][0]["text"],
          refused)
    os.environ[rs.ALLOW_COMMAND_ENV] = "1"
    try:
        allowed = rebar_mcp.call_rebar_subagents({
            "operation": "plan", "repo": repo, "request": "x",
            "targets": ["docs"], "root": root,
            "worker": {"argv": [sys.executable, "-c", "print(1)"]}})
    finally:
        os.environ.pop(rs.ALLOW_COMMAND_ENV, None)
    check("an operator can allow an explicit command worker",
          allowed["isError"] is False
          and allowed["structuredContent"]["ok"] is True, allowed)
    os.environ[rs.ALLOW_COMMAND_ENV] = "1"
    try:
        ran = rebar_mcp.call_rebar_subagents({
            "operation": "research", "question": "mcp research",
            "repo": repo, "lanes": ["a"], "output_dir": "research/mcp",
            "root": root,
            "limits": {"max_crates": 1, "max_seconds": 120},
            "worker": {"argv": py(
                "import json, os;"
                "task=json.load(open(os.environ['CRATE_TASK']));"
                "lease=task['allowed_paths'][0];"
                "os.makedirs(lease, exist_ok=True);"
                "json.dump({'lane':task['provenance']['lane'],"
                "'claims':[{'text':'mcp finding',"
                "'citations':[{'source':'https://example.org/mcp',"
                "'quote':'q'}]}], 'sources':[]},"
                "open(os.path.join(lease,'evidence.json'),'w'))")}})
    finally:
        os.environ.pop(rs.ALLOW_COMMAND_ENV, None)
    check("the MCP research operation runs a lane and aggregates it",
          ran["isError"] is False
          and ran["structuredContent"]["ok"] is True
          and ran["structuredContent"]["evidence"]["claims"][0]["text"]
          == "mcp finding", ran.get("structuredContent"))

    # One real stdio round trip: the tool is on the wire, not just in a list.
    env = dict(os.environ)
    env["REBAR_DATA_ROOT"] = os.path.join(temp_dir("subagent-mcp-data-"),
                                         "data")
    env["REBAR_TOTEM"] = "0"
    proc = subprocess.Popen([sys.executable, os.path.join(HERE, "rebar_mcp.py")],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, bufsize=1,
                            env=env)
    try:
        proc.stdin.write(json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                       "clientInfo": {"name": "suite", "version": "0"}}}))
        proc.stdin.write("\n")
        proc.stdin.flush()
        json.loads(proc.stdout.readline())
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2,
                                     "method": "tools/list"}))
        proc.stdin.write("\n")
        proc.stdin.flush()
        listed = json.loads(proc.stdout.readline())
        names = [tool["name"] for tool in listed["result"]["tools"]]
        check("the stdio server lists rebar_subagents", "rebar_subagents"
              in names, names)
    finally:
        proc.stdin.close()
        proc.wait(timeout=30)


# --------------------------------------------------------------------------
def main():
    try:
        test_decompose()
        test_plan_and_refusals()
        test_bounded_concurrency()
        test_verification_veto()
        test_integration_rollback()
        test_merge_and_provenance()
        test_rebar_http_worker()
        test_research_end_to_end()
        test_research_evidence_veto()
        test_router()
        test_mcp_surface()
    finally:
        for path in TEMP_DIRS:
            shutil.rmtree(path, ignore_errors=True)
    print("\n%d checks, %d failed" % (CHECKS, len(FAILS)))
    if FAILS:
        print("FAILED: %s" % ", ".join(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
