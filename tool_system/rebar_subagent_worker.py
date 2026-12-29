#!/usr/bin/env python3
"""rebar_subagent_worker: one crate's worker, backed by a running Rebar.

Why this exists
---------------
``crate.py`` runs any argv as a worker.  This is the argv that makes a crate a
*Rebar* subagent instead of a shell recipe: it reads the crate task, asks an
already-running Rebar service for one bounded JSON edit over the HTTP API,
applies that edit inside the crate worktree after checking it against the
task's path lease, and writes the worker's self-report.

It never loads a model and never spawns one.  The Rebar service does the model
work; this process is a client with a deadline, a byte budget and a lease.

The worker contract, in one place:

* input: ``$CRATE_TASK`` (the resolved task JSON written by crate),
  ``$CRATE_WORKTREE`` and ``$CRATE_RESULT``;
* the Rebar reply is a JSON object (prose or a Markdown fence around it is
  tolerated)::

      {"files": {"relative/path": "complete new content"},
       "delete": ["relative/path"],
       "claims": [{"text": "...", "evidence": "..."}],
       "notes": {"key": "value"}}

* every path must be relative, inside the worktree after ``realpath`` and
  covered by the task's ``allowed_paths`` (and not its ``forbidden_paths``);
  a path outside the lease is a refusal, not a partial edit;
* at most ``--max-files`` paths and ``--max-bytes`` of content;
* the orchestrator commits what was left and re-checks the same lease, so
  this guard is defence in depth, not the only gate.

The API key is read from an environment variable by name (``--api-key-env``,
default ``REBAR_API_KEY``) and is never written anywhere.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

from crate_contract import _match_path
from crate_io import _within

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

research_plan = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'research_plan')

MAX_REPLY_BYTES = 4 << 20
MAX_FILE_BYTES = 256 << 10
MAX_TOTAL_BYTES = 512 << 10
MAX_FILES = 20
MAX_CLAIMS = 20
MAX_NOTE = 500

SYSTEM = (
    "You are one bounded Rebar subagent working in an isolated git worktree. "
    "You return a single JSON object describing file edits. You never run "
    "git, never touch paths outside your lease, and never use the network."
)


class WorkerError(RuntimeError):
    """The task, the Rebar reply or its edit is not usable."""


# --------------------------------------------------------------------------
# task and prompt
# --------------------------------------------------------------------------
def _task():
    path = os.environ.get("CRATE_TASK")
    if not path or not os.path.exists(path):
        raise WorkerError("CRATE_TASK is not set or missing")
    try:
        with open(path, encoding="utf-8") as handle:
            task = json.load(handle)
    except (OSError, ValueError) as exc:
        raise WorkerError("cannot read the task: %s" % exc)
    for key in ("id", "worktree", "allowed_paths"):
        if not task.get(key):
            raise WorkerError("task has no %s" % key)
    if not os.path.isdir(task["worktree"]):
        raise WorkerError("worktree does not exist: %s" % task["worktree"])
    if not os.environ.get("CRATE_RESULT"):
        raise WorkerError("CRATE_RESULT is not set")
    return task


def _prompt(task, max_files, max_bytes):
    lines = [
        "# Bounded Rebar subagent %s" % task["id"],
        "",
        "Goal: %s" % task["goal"],
        "",
        "You are one worker in a crate run. The git worktree you edit is",
        "%s (base commit %s)." % (task["worktree"], task["base"]),
        "",
        "Allowed paths (a lease: nothing outside them):",
    ]
    lines += ["- %s" % pattern for pattern in task["allowed_paths"]]
    if task.get("forbidden_paths"):
        lines += ["", "Forbidden paths (these win):"]
        lines += ["- %s" % pattern for pattern in task["forbidden_paths"]]
    checks = [check.get("name") for check in task.get("verify") or []]
    lines += [
        "",
        "Verification runs after you exit: %s." % (
            ", ".join(checks) if checks else "the baseline check"),
        "",
        "Reply with ONE JSON object and nothing else:",
        '{"files": {"relative/path": "complete new file content"},',
        ' "delete": ["relative/path"],',
        ' "claims": [{"text": "what you did", "evidence": "path"}],',
        ' "notes": {"key": "value"}}',
        "",
        "Rules:",
        "1. Change only paths under the allowed paths; never an absolute",
        "   path and never one containing '..'.",
        "2. At most %d paths and %d bytes of content." % (max_files, max_bytes),
        "3. Do not run git, do not touch another worktree, do not use the",
        "   network.",
        "4. If the goal cannot be done, return no files and a note saying",
        "   why. An honest veto is better than an invented edit.",
        "",
    ]
    return "\n".join(lines)


def _research_prompt(task, round_index, rounds, collected, max_bytes):
    """The prompt for one research round: stay on the lane, add only new evidence."""
    lease = task["allowed_paths"][0].rstrip("/")
    lines = [
        "# Bounded Rebar research subagent %s" % task["id"],
        "",
        "Question for this lane: %s" % task["goal"],
        "",
        "You are one of several research workers: search this lane's angle",
        "and do not repeat another lane. Your git worktree is %s" % (
            task["worktree"]),
        "(base commit %s)." % task["base"],
        "",
        "Allowed paths (your lease; write only under it):",
        "- %s" % lease,
        "",
        "Round %d of at most %d." % (round_index + 1, rounds),
    ]
    if collected.get("claims"):
        lines += ["", "Already collected (do not repeat these):"]
        lines += ["- %s" % claim["text"][:200]
                  for claim in collected["claims"][:20]]
    lines += [
        "",
        "Reply with ONE JSON object and nothing else:",
        '{"claims": [{"text": "one finding",',
        '             "citations": [{"source": "url or path",',
        '                             "quote": "short exact quote"}]}],',
        ' "sources": [{"url": "https://...", "title": "..."}],',
        ' "notes": {"key": "value"}}',
        "",
        "Rules:",
        "1. Every claim needs at least one citation with a real source you",
        "   actually used.",
        "2. Never invent a source or a quote.",
        "3. Return only NEW claims for this round; at most %d claims and "
        "%d sources." % (research_plan.MAX_CLAIMS,
                         research_plan.MAX_SOURCES),
        "4. If this round finds nothing new, return empty claims and a note",
        "   saying why.",
        "5. Do not run git and do not leave this worktree; this is one",
        "   bounded turn.",
        "6. Keep the whole object under %d bytes." % max_bytes,
        "",
    ]
    return "\n".join(lines)


def run_research_rounds(task, endpoint_url, model, api_key_env, timeout,
                        rounds, max_bytes, dry_run=False):
    """Ask Rebar up to ``rounds`` times; merge only new, cited evidence."""
    rounds = max(1, min(int(rounds), 3))
    collected = {"claims": [], "sources": []}
    reply_ids = []
    used = 0
    for round_index in range(rounds):
        prompt = _research_prompt(task, round_index, rounds, collected,
                                  max_bytes)
        if dry_run:
            print(prompt)
            return None
        content, reply_id = ask(prompt, endpoint_url, model, api_key_env,
                               timeout)
        reply_ids.append(reply_id)
        used = round_index + 1
        data = extract_json(content)
        errors = research_plan.validate_evidence(data)
        if errors:
            raise WorkerError("invalid evidence: %s" % "; ".join(errors))
        try:
            fresh = research_plan.normalize_evidence(
                data, lane=task.get("provenance", {}).get("lane")
                or task["id"], query=task["goal"])
        except research_plan.LaneError as exc:
            raise WorkerError(str(exc))
        before = len(collected["claims"])
        collected = research_plan.merge_evidence([collected, fresh])
        if len(collected["claims"]) == before:
            break
    return collected, used, reply_ids


# --------------------------------------------------------------------------
# Rebar HTTP client
# --------------------------------------------------------------------------
def _chat_url(endpoint):
    base = str(endpoint or "").strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise WorkerError("endpoint must start with http:// or https://")
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _post(url, body, headers, timeout):
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers,
                                     method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(MAX_REPLY_BYTES + 1)
    except urllib.error.HTTPError as exc:
        detail = exc.read(4096).decode("utf-8", "replace")
        raise WorkerError("Rebar answered HTTP %s: %s"
                          % (exc.code, detail[:500]))
    except urllib.error.URLError as exc:
        raise WorkerError("cannot reach Rebar at %s: %s"
                          % (url, exc.reason))
    except TimeoutError:
        raise WorkerError("Rebar did not answer within %ss" % timeout)
    if len(raw) > MAX_REPLY_BYTES:
        raise WorkerError("Rebar reply is larger than %d bytes"
                          % MAX_REPLY_BYTES)
    try:
        return json.loads(raw.decode("utf-8", "replace"))
    except ValueError as exc:
        raise WorkerError("Rebar reply is not JSON: %s" % exc)


def ask(prompt, endpoint_url, model, api_key_env, timeout):
    """One non-streaming Rebar turn; returns (content, reply id)."""
    key = os.environ.get(api_key_env or "") or ""
    headers = {"Content-Type": "application/json",
               "Accept": "application/json",
               "X-Session-Id": "rebar-subagent-%s"
                               % (os.environ.get("CRATE_ID") or "worker")}
    if key:
        headers["Authorization"] = "Bearer " + key
    body = {"model": model,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": prompt}],
            "temperature": 0, "stream": False}
    reply = _post(_chat_url(endpoint_url), body, headers, timeout)
    choices = reply.get("choices") if isinstance(reply, dict) else None
    if not choices:
        raise WorkerError("Rebar reply has no choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise WorkerError("Rebar reply has no assistant content")
    return content, reply.get("id")


# --------------------------------------------------------------------------
# reply -> bounded edit
# --------------------------------------------------------------------------
def extract_json(text):
    """The first JSON object in a Rebar reply, fence or prose tolerated."""
    text = str(text or "").strip()
    if not text:
        raise WorkerError("empty reply")
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _end = decoder.raw_decode(text[index:])
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise WorkerError("reply contains no JSON object")


def _path_problem(path):
    if not isinstance(path, str) or not path.strip():
        return "path must be a non-empty string"
    if path.startswith(("/", "~")) or (len(path) > 1 and path[1] == ":"):
        return "path must be relative: %r" % path
    if "\\" in path:
        return "path must use forward slashes: %r" % path
    if any(part == ".." for part in path.split("/")):
        return "path must not contain '..': %r" % path
    if path.split("/")[0] == ".git":
        return "path must not touch .git: %r" % path
    return None


def _leased(path, task):
    return (any(_match_path(path, pattern)
                for pattern in task["allowed_paths"])
            and not any(_match_path(path, pattern)
                        for pattern in task.get("forbidden_paths") or []))


def apply_edit(data, task, max_files=MAX_FILES, max_bytes=MAX_TOTAL_BYTES):
    """Validate and apply one reply object; returns a small report."""
    if not isinstance(data, dict):
        raise WorkerError("reply must be a JSON object")
    files = data.get("files") or {}
    drop = data.get("delete") or []
    if not isinstance(files, dict):
        raise WorkerError("files must be an object of path -> content")
    if not isinstance(drop, list) or not all(isinstance(p, str) for p in drop):
        raise WorkerError("delete must be a list of paths")
    if len(files) + len(drop) > max_files:
        raise WorkerError("%d paths, max is %d"
                          % (len(files) + len(drop), max_files))

    worktree = os.path.realpath(task["worktree"])
    total = 0
    written = []
    deleted = []
    # Validate everything before writing anything: a refused edit must not
    # leave a half-applied tree behind.
    for path, content in files.items():
        problem = _path_problem(path)
        if problem:
            raise WorkerError(problem)
        if not _leased(path, task):
            raise WorkerError("path outside the lease: %r" % path)
        if not isinstance(content, str):
            raise WorkerError("content for %r must be a string" % path)
        size = len(content.encode("utf-8"))
        if size > MAX_FILE_BYTES:
            raise WorkerError("%r is %d bytes, max %d"
                              % (path, size, MAX_FILE_BYTES))
        total += size
        target = os.path.realpath(os.path.join(worktree, path))
        if not _within(target, worktree):
            raise WorkerError("path escapes the worktree: %r" % path)
        if os.path.islink(os.path.join(worktree, path)):
            raise WorkerError("refusing to write through a symlink: %r" % path)
        if os.path.isdir(target):
            raise WorkerError("path is a directory: %r" % path)
        written.append((path, content))
    if total > max_bytes:
        raise WorkerError("%d bytes of content, max is %d" % (total, max_bytes))
    for path in drop:
        problem = _path_problem(path)
        if problem:
            raise WorkerError(problem)
        if not _leased(path, task):
            raise WorkerError("path outside the lease: %r" % path)
        target = os.path.realpath(os.path.join(worktree, path))
        if not _within(target, worktree):
            raise WorkerError("path escapes the worktree: %r" % path)
        if not os.path.exists(target):
            raise WorkerError("cannot delete a missing file: %r" % path)
        if os.path.isdir(target):
            raise WorkerError("refusing to delete a directory: %r" % path)
        deleted.append(path)

    for path, content in written:
        target = os.path.join(worktree, path)
        os.makedirs(os.path.dirname(target) or worktree, exist_ok=True)
        with open(target, "w", encoding="utf-8") as handle:
            handle.write(content)
    for path in deleted:
        os.remove(os.path.join(worktree, path))
    return {"files": [p for p, _ in written], "deleted": deleted,
            "bytes": total}


def _clean_claims(raw):
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > MAX_CLAIMS:
        raise WorkerError("claims must be a list of at most %d" % MAX_CLAIMS)
    out = []
    for claim in raw:
        if not isinstance(claim, dict):
            raise WorkerError("each claim must be an object")
        text = claim.get("text")
        if not isinstance(text, str) or not text.strip():
            raise WorkerError("each claim needs non-empty text")
        out.append({"text": text[:MAX_NOTE],
                    "evidence": str(claim.get("evidence") or "")[:MAX_NOTE]})
    return out


def _clean_notes(raw):
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise WorkerError("notes must be an object")
    out = {}
    for key, value in list(raw.items())[:20]:
        out[str(key)[:60]] = str(value)[:MAX_NOTE]
    return out


def write_result(path, claims, notes):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {"claims": claims, "notes": notes}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, sort_keys=True)
        handle.write("\n")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="rebar_subagent_worker",
        description="Run one crate task as a bounded Rebar HTTP subagent.")
    parser.add_argument("--endpoint", default=None,
                        help="Rebar HTTP endpoint (default: "
                             "REBAR_SUBAGENT_URL, REBAR_API_URL, "
                             "REBAR_BASE_URL, then loopback)")
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-key-env", default="REBAR_API_KEY")
    parser.add_argument("--timeout-s", type=int, default=600)
    parser.add_argument("--max-files", type=int, default=MAX_FILES)
    parser.add_argument("--max-bytes", type=int, default=MAX_TOTAL_BYTES)
    parser.add_argument("--mode", choices=("edit", "research"), default="edit",
                        help="edit applies a file diff; research collects "
                             "cited evidence into the lane lease")
    parser.add_argument("--rounds", type=int, default=2,
                        help="research mode: at most this many Rebar turns "
                             "(1..3); a round with no new claim stops it")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the prompt and exit without calling")
    args = parser.parse_args(argv)
    try:
        task = _task()
        endpoint_url = (args.endpoint
                        or os.environ.get("REBAR_SUBAGENT_URL")
                        or os.environ.get("REBAR_API_URL")
                        or os.environ.get("REBAR_BASE_URL")
                        or "http://127.0.0.1:%s"
                        % (os.environ.get("REBAR_API_PORT") or "8791"))
        model = (args.model or os.environ.get("REBAR_SUBAGENT_MODEL")
                 or os.environ.get("REBAR_API_MODEL") or "rebar")
        max_files = max(1, min(args.max_files, MAX_FILES))
        max_bytes = max(1, min(args.max_bytes, MAX_TOTAL_BYTES))
        if args.mode == "research":
            outcome = run_research_rounds(
                task, endpoint_url, model, args.api_key_env,
                max(1, args.timeout_s), args.rounds, max_bytes,
                dry_run=args.dry_run)
            if outcome is None:
                return 0
            collected, rounds_used, reply_ids = outcome
            lease = task["allowed_paths"][0].rstrip("/")
            evidence = {
                "schema": research_plan.EVIDENCE_SCHEMA,
                "lane": task.get("provenance", {}).get("lane") or task["id"],
                "query": task["goal"],
                "claims": collected["claims"],
                "sources": collected["sources"],
                "notes": {"backend": "rebar-http",
                          "endpoint": urllib.parse.urlsplit(
                              endpoint_url).netloc,
                          "model": model, "rounds": rounds_used,
                          "reply": reply_ids[-1] if reply_ids else None},
            }
            text = json.dumps(evidence, indent=1, sort_keys=True) + "\n"
            report = apply_edit({"files": {lease + "/evidence.json": text}},
                                task, max_files=1)
            claims = [{"text": claim["text"],
                       "evidence": (claim["citations"][0]["source"]
                                    if claim["citations"] else "")}
                      for claim in collected["claims"]][:MAX_CLAIMS]
            notes = dict(evidence["notes"])
            notes.update({"claims": len(collected["claims"]),
                          "sources": len(collected["sources"]),
                          "files": len(report["files"])})
            write_result(os.environ["CRATE_RESULT"], claims, notes)
            print("rebar research worker %s: %d claim(s), %d source(s)"
                  % (task["id"], len(collected["claims"]),
                     len(collected["sources"])))
            return 0
        prompt = _prompt(task, max_files, max_bytes)
        if args.dry_run:
            print(prompt)
            return 0
        content, reply_id = ask(prompt, endpoint_url, model, args.api_key_env,
                               max(1, args.timeout_s))
        data = extract_json(content)
        # Validate the report before touching the tree: a bad claim list must
        # not leave a half-applied edit behind.
        claims = _clean_claims(data.get("claims"))
        notes = _clean_notes(data.get("notes"))
        report = apply_edit(data, task, max_files=max_files,
                            max_bytes=max_bytes)
        notes.update({
            "backend": "rebar-http",
            "endpoint": urllib.parse.urlsplit(endpoint_url).netloc,
            "model": model,
            "reply": reply_id,
            "files": len(report["files"]),
            "deleted": len(report["deleted"]),
            "bytes": report["bytes"],
        })
        write_result(os.environ["CRATE_RESULT"], claims, notes)
        print("rebar worker %s: %d file(s), %d byte(s)"
              % (task["id"], len(report["files"]), report["bytes"]))
        return 0
    except WorkerError as exc:
        print("rebar worker refused: %s" % exc, file=sys.stderr)
        return 1
    except OSError as exc:
        print("rebar worker failed: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
