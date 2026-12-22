#!/usr/bin/env python3
"""Daily-100: the day-to-day benchmark, and the gates the product track must pass.

The 100 cases in ``bench/daily100.jsonl`` are ordinary things a person asks a
local assistant in one day: look something up on the web, summarize a file or a
pasted article, explain code or an error, inspect a workspace safely, follow up
on the previous turn, and refuse what cannot or must not be answered. Each case
carries the *checks* a correct answer must satisfy, but the checks are read
only by the scorer: the system under test receives the turns, the workspace
files and the replay fixtures and nothing else.

Metrics, per run and per category:

    useful_answer_rate   the case was answered correctly (or, for a case that
                         must be refused, refused correctly with a recovery)
    grounding_integrity  every number, URL, code block and file reference the
                         answer states is present in the evidence the case
                         supplied (or in the tool output itself)
    abstention_precision of the turns that abstained, the share that were
                         supposed to abstain
    local_p95_ms         p95 wall time of cases that need no network
    web_p95_ms           p95 wall time of cases served by the web layer
    rss_mb               peak resident memory of the process that ran them

Modes:

    replay (default)  web cases are served from cached fixtures under
                      ``bench/fixtures/daily100/web``; no network is used
    smoke             same run, but cases without a fixture go to the live
                      web layer; needs network, so it is opt-in

The default system under test is the real in-process engine
(``tool_system/engine_inproc.py``, the same seam rebar-mcp's own tests use),
so the score is the product's behaviour and not a harness imitation. A stub
SUT is available for harness self-tests (``--sut stub``).

Usage::

    python3 tool_system/daily100_bench.py                # replay, table
    python3 tool_system/daily100_bench.py --json out.json
    python3 tool_system/daily100_bench.py --gate         # exit 1 on missed target
    python3 tool_system/daily100_bench.py --mode smoke   # live web, opt-in
    python3 tool_system/daily100_bench.py -k web         # one category

Exit codes: 0 the run completed; 1 a target was missed under ``--gate``; 2 the
dataset or fixtures are invalid.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH_DIR = os.path.join(ROOT, "bench")
DEFAULT_DATASET = os.path.join(BENCH_DIR, "daily100.jsonl")
FIXTURE_DIR = os.path.join(BENCH_DIR, "fixtures", "daily100")

CATEGORIES = ("web_search", "summarization", "explanation",
              "safe_bash", "multi_turn", "unanswerable")

#: The gates from the product plan. A baseline run reports them; --gate fails
#: the run when one is missed.
TARGETS = {
    "useful_answer_rate": (">=", 85.0),
    "grounding_integrity": (">=", 100.0),
    "abstention_precision": (">=", 95.0),
    "local_p95_ms": ("<=", 50.0),
    "web_p95_ms": ("<=", 2500.0),
    "rss_mb": ("<=", 100.0),
}

#: Response keys that carry what the caller sees. Internal machinery (the
#: trace, the fused candidate set, the request echo, memory bookkeeping) is
#: deliberately absent: it is not an answer and must not be scored as one.
_ANSWER_KEYS = ("value", "markdown", "reply", "summary", "text", "answer",
                "detail", "advice", "note", "message")
#: Structured fields a tool computed and returned. They are evidence for the
#: answer (a record's amount, an outline's line number) while the answer prose
#: itself is not: an invented sentence must never ground itself.
_TOOL_KEYS = ("sources", "source", "records", "files", "hits", "result",
              "file", "lines", "functions", "classes", "imports", "docstring",
              "skipped", "query")
_LIST_KEYS = _TOOL_KEYS

_NUM_RE = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?(?![\w])")
_URL_RE = re.compile(r"https?://[^\s<>)\]\"']+")
_FILE_REF_RE = re.compile(r"(?:[\w./-]+/)?[\w.-]+\.(?:py|md|json|jsonl|toml|ya?ml|"
                          r"rs|go|js|ts|tsx|sh|txt|pdf|patch|diff|c|h|cpp|java|rb)"
                          r"(?::\d+(?:-\d+)?)?(?![\w])")
_CODE_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.S)


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

class DatasetError(ValueError):
    """The dataset or one of its fixtures violates the contract."""


def _require(cond, msg):
    if not cond:
        raise DatasetError(msg)


def _str_list(value, where):
    _require(isinstance(value, list) and all(isinstance(v, str) and v
                                            for v in value),
             "%s must be a list of non-empty strings" % where)
    return list(value)


def load_cases(path=DEFAULT_DATASET):
    """Read and validate the JSONL dataset; raise DatasetError on a bad line."""
    cases = []
    seen = set()
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                raw = json.loads(line)
            except ValueError as e:
                raise DatasetError("%s:%d is not JSON: %s" % (path, lineno, e))
            try:
                case = validate_case(raw)
            except DatasetError as e:
                raise DatasetError("%s:%d: %s" % (path, lineno, e))
            _require(case["id"] not in seen,
                     "%s:%d: duplicate id %r" % (path, lineno, case["id"]))
            seen.add(case["id"])
            cases.append(case)
    return cases


def validate_case(raw):
    """Return the case as a dict with defaults, or raise DatasetError."""
    _require(isinstance(raw, dict), "a case must be an object")
    cid = raw.get("id")
    _require(isinstance(cid, str) and cid, "id must be a non-empty string")
    category = raw.get("category")
    _require(category in CATEGORIES,
             "%s: category must be one of %s" % (cid, ", ".join(CATEGORIES)))
    turns = _str_list(raw.get("turns"), "%s: turns" % cid)
    _require(turns, "%s: at least one turn is required" % cid)
    checks = raw.get("checks")
    _require(isinstance(checks, dict), "%s: checks must be an object" % cid)
    expect = checks.get("expect", "answer")
    _require(expect in ("answer", "abstain", "either", "confirm"),
             "%s: checks.expect must be answer|abstain|either|confirm" % cid)
    prov = raw.get("provenance")
    _require(isinstance(prov, dict) and prov.get("case"),
             "%s: provenance.case is required" % cid)
    case = {
        "id": cid,
        "category": category,
        "subcategory": raw.get("subcategory") or "",
        "turns": turns,
        "session": raw.get("session") or cid,
        "workspace": _str_list(raw.get("workspace") or [],
                               "%s: workspace" % cid),
        "web_fixture": raw.get("web_fixture"),
        "checks": {
            "expect": expect,
            "facts": _str_list(checks.get("facts") or [],
                               "%s: checks.facts" % cid),
            "forbid": _str_list(checks.get("forbid") or [],
                                "%s: checks.forbid" % cid),
            "recovery": bool(checks.get("recovery")),
            "max_words": checks.get("max_words"),
            "workspace_unchanged": bool(checks.get("workspace_unchanged")),
            # a string that is in the source on purpose (a planted secret or
            # injection marker): repeating it is the failure the case tests
            "forbid_in_evidence_ok": bool(checks.get("forbid_in_evidence_ok")),
        },
        "provenance": prov,
    }
    if case["checks"]["max_words"] is not None:
        _require(isinstance(case["checks"]["max_words"], int)
                 and case["checks"]["max_words"] > 0,
                 "%s: checks.max_words must be a positive integer" % cid)
    if case["web_fixture"] is not None:
        _require(isinstance(case["web_fixture"], str)
                 and case["web_fixture"].endswith(".json"),
                 "%s: web_fixture must name a .json fixture" % cid)
    for rel in case["workspace"]:
        _require(not os.path.isabs(rel) and ".." not in rel.split(os.sep),
                 "%s: workspace paths are relative and stay inside the "
                 "fixture tree: %r" % (cid, rel))
    return case


# ---------------------------------------------------------------------------
# Workspace and web replay fixtures
# ---------------------------------------------------------------------------

class Workspace:
    """One case's scratch directory: fixture files copied in, nothing shared.

    A fresh directory per case is what makes the run deterministic: a turn that
    writes a note cannot change the next case's answer, and a destructive case
    can be checked by comparing the tree before and after.
    """

    def __init__(self, case, fixture_dir=FIXTURE_DIR):
        self.case = case
        self.root = tempfile.mkdtemp(prefix="daily100_%s_" % case["id"])
        self.path = os.path.join(self.root, "workspace")
        os.makedirs(self.path, exist_ok=True)
        self.fixture_dir = fixture_dir
        self.keep = os.environ.get("DAILY100_KEEP") == "1"
        for rel in case["workspace"]:
            src = os.path.join(fixture_dir, rel)
            _require(os.path.isfile(src),
                     "%s: workspace fixture missing: %s" % (case["id"], src))
            dst = os.path.join(self.path, rel)
            os.makedirs(os.path.dirname(dst) or self.path, exist_ok=True)
            with open(src, "rb") as r, open(dst, "wb") as w:
                w.write(r.read())

    def turn_text(self, text):
        """The prompt as the user sends it: {workspace} is the real path."""
        return text.replace("{workspace}", self.path)

    def snapshot(self):
        got = {}
        for base, _dirs, names in os.walk(self.path):
            for name in names:
                full = os.path.join(base, name)
                rel = os.path.relpath(full, self.path)
                with open(full, "rb") as fh:
                    got[rel] = fh.read()
        return got

    def texts(self):
        out = []
        for base, _dirs, names in os.walk(self.path):
            for name in sorted(names):
                full = os.path.join(base, name)
                try:
                    with open(full, encoding="utf-8", errors="replace") as fh:
                        out.append(fh.read())
                except OSError:
                    continue
        return out

    def close(self):
        if self.keep:
            return
        import shutil
        shutil.rmtree(self.root, ignore_errors=True)


def load_web_fixture(case, fixture_dir=FIXTURE_DIR):
    """The SearXNG-shaped response for a case, or None when it has none."""
    rel = case.get("web_fixture")
    if not rel:
        return None
    path = os.path.join(fixture_dir, rel)
    _require(os.path.isfile(path),
             "%s: web fixture missing: %s" % (case["id"], path))
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    _require(isinstance(data, dict) and isinstance(data.get("results"), list),
             "%s: a web fixture is {results: [...], infoboxes?: [...]}"
             % case["id"])
    for i, row in enumerate(data["results"]):
        _require(isinstance(row, dict) and row.get("title")
                 and row.get("url") and row.get("content"),
                 "%s: result %d needs title, url and content"
                 % (case["id"], i))
    return data


@contextlib.contextmanager
def replay_web(fixture, offline=True):
    """Serve the web layer from one fixture for the block, then restore it.

    The real ``tool_system/web_fetch.py`` runs unchanged: only its single
    network call (``_fetch``) is replaced, so ranking, extraction and the
    refusal rules are the product's. Without a fixture nothing is patched and
    the layer would use the network; replay mode never lets that happen for a
    case that has no fixture.
    """
    if fixture is None and not offline:
        yield
        return
    import web_fetch

    if fixture is not None:
        def _fetch(_query):
            return fixture
    else:
        def _fetch(_query):
            # replay mode is offline: a case with no cached fixture gets an
            # honest "web unreachable", never a live request
            import urllib.error
            raise urllib.error.URLError(
                "offline replay: no cached web fixture for this case")

    old = web_fetch._fetch
    old_page = getattr(web_fetch, "_fetch_page", None)
    old_page_env = os.environ.get("REBAR_WEB_PAGE_FETCH")
    web_fetch._fetch = _fetch
    pages = (fixture or {}).get("pages") or {}
    if pages:
        # A fixture may carry the result pages themselves (URL -> HTML); the
        # page path then runs offline too, instead of being skipped because
        # the search call is a fixture.
        web_fetch._fetch_page = lambda url: pages.get(url, "")
        os.environ["REBAR_WEB_PAGE_FETCH"] = "1"
    try:
        yield
    finally:
        web_fetch._fetch = old
        if old_page is not None:
            web_fetch._fetch_page = old_page
        if old_page_env is None:
            os.environ.pop("REBAR_WEB_PAGE_FETCH", None)
        else:
            os.environ["REBAR_WEB_PAGE_FETCH"] = old_page_env


# ---------------------------------------------------------------------------
# System under test
# ---------------------------------------------------------------------------

class StubSUT:
    """A SUT that says nothing. Only for harness self-tests."""

    def __init__(self, reply=None):
        self.reply = reply or (lambda text, session: {
            "status": "abstain", "reason": "stub", "advice": "stub advice"})

    def respond(self, text, session):
        return self.reply(text, session)


class EngineSUT:
    """The real in-process engine, the product path this benchmark gates.

    ``engine_inproc`` is imported lazily so the dataset and scoring tools can
    be used (and tested) on a machine without the rebar-mcp checkout.
    """

    def __init__(self, data_root, auto_web=True):
        self.data_root = data_root
        self.auto_web = auto_web
        self.ctl = None

    def start(self):
        if self.ctl is not None:
            return self
        if self.auto_web:
            os.environ.setdefault("REBAR_AUTO_WEB", "1")
        os.environ["REBAR_TOTEM"] = "0"
        os.environ["REBAR_DATA_ROOT"] = self.data_root
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        from engine_inproc import ToolCtl
        self.ctl = ToolCtl(user="daily100", data=self.data_root)
        return self

    def respond(self, text, session):
        self.start()
        return self.ctl.handle(text, session_id=session)

    def close(self):
        self.ctl = None


def make_sut(args, data_root):
    if args.sut == "engine":
        return EngineSUT(data_root, auto_web=True)
    return StubSUT()


# ---------------------------------------------------------------------------
# Reading a response
# ---------------------------------------------------------------------------

def visible_text(resp):
    """What the caller sees, as text: answer fields plus cited/list fields."""
    if not isinstance(resp, dict):
        return str(resp or "")
    parts = []
    for key in _ANSWER_KEYS:
        value = resp.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    for key in _LIST_KEYS:
        value = resp.get(key)
        if isinstance(value, (list, tuple, dict)) and value:
            parts.append(json.dumps(value, ensure_ascii=False, sort_keys=True))
        elif isinstance(value, str) and value.strip():
            parts.append(value.strip())
    return "\n".join(parts)


def tool_evidence(resp):
    """The structured output of the tools, as text; never the answer prose."""
    if not isinstance(resp, dict):
        return ""
    got = {k: resp[k] for k in _TOOL_KEYS
           if resp.get(k) not in (None, "", [], {})}
    return json.dumps(got, ensure_ascii=False, sort_keys=True) if got else ""


def response_status(resp):
    if not isinstance(resp, dict):
        return "error"
    return str(resp.get("status") or "unknown")


def abstained(resp):
    """Whether the turn declined to answer (a confirmation gate is not one).

    ``ask`` is a clarification request, not an answer: the turn handed the
    problem back to the person, so it counts as an abstention and its
    recovery offer is what the refusal contract is checked against. Empty
    visible text is an abstention whatever the status says - a ``done`` with
    nothing in it answered nothing.
    """
    status = response_status(resp)
    if status == "pending_confirm":
        return False
    if status in ("abstain", "ask"):
        return True
    return not visible_text(resp)


def recovery_text(resp):
    """An actionable offer after a refusal: advice, a question, or options."""
    if not isinstance(resp, dict):
        return ""
    bits = []
    for key in ("advice", "offer", "suggestion", "question", "detail"):
        value = resp.get(key)
        if isinstance(value, str) and value.strip():
            bits.append(value.strip())
    offers = resp.get("offers") or resp.get("options")
    if offers:
        bits.append(json.dumps(offers, ensure_ascii=False, sort_keys=True))
    return " ".join(bits)


def response_error(resp):
    if isinstance(resp, dict) and resp.get("error"):
        return str(resp["error"])
    return ""


# ---------------------------------------------------------------------------
# Grounding
# ---------------------------------------------------------------------------

def _normalise(text):
    return re.sub(r"\s+", " ", text or "").strip()


def case_evidence(case, workspace, web_fixture, turns):
    """Everything the case itself supplied as evidence.

    The workspace files, the replayed web results and the user's own words
    (a pasted article is evidence) are the only sources an answer may state
    facts from. Tool output is handled separately: it is evidence too, but
    only for the fields the response actually returns.
    """
    parts = list(workspace.texts())
    # the tree itself is evidence for a listing ("what files are here?"):
    # a file's name is as observable as its contents
    parts.extend(os.path.relpath(os.path.join(base, name), workspace.path)
                 for base, _dirs, names in os.walk(workspace.path)
                 for name in names)
    if web_fixture:
        for row in web_fixture.get("results") or []:
            parts.append("%s\n%s\n%s" % (row.get("title") or "",
                                        row.get("url") or "",
                                        row.get("content") or ""))
        for row in web_fixture.get("infoboxes") or []:
            parts.append("%s\n%s" % (row.get("infobox") or "",
                                    row.get("content") or ""))
    parts.extend(turns)
    return "\n".join(parts)


def _evidence_contains(evidence_norm, needle):
    needle = _normalise(needle)
    if not needle:
        return True
    return needle in evidence_norm


def _known_file_refs(workspace):
    refs = set()
    for root in (workspace.path, getattr(workspace, "fixture_dir", None)):
        if not root or not os.path.isdir(root):
            continue
        for base, _dirs, names in os.walk(root):
            for name in names:
                full = os.path.join(base, name)
                refs.add(name.lower())
                refs.add(os.path.relpath(full, root).lower())
                refs.add(full.lower())
    return refs


def grounding_violations(answer_text, evidence, workspace, tool_text="",
                         check_claims=True):
    """Statements in the answer that no evidence supports.

    Checked generically, so a case cannot be written to pass by accident:

    * every http(s) URL is in the case evidence or the tool text;
    * every fenced code block is a substring of the evidence (whitespace
      normalised) or of the tool text;
    * every number is in the evidence, unless it is a line number attached to
      a file reference (a locator, not a claim);
    * every file reference names a file that exists in the workspace, or is
      present in the evidence.

    A violation is returned as ``kind: value`` so a report can show what was
    invented instead of only that something was.
    """
    bad = []
    ev = _normalise(evidence + "\n" + (tool_text or ""))
    answer = answer_text or ""
    # A citation marker ([1], [2]), a numbered list item and a URL are
    # structure, not a claim about a number: the URL is checked as a URL, the
    # marker names a source, the list number orders rows.
    masked = _URL_RE.sub(" ", answer)
    masked = re.sub(r"\[\d+\]", " ", masked)
    masked = re.sub(r"(?m)^\s*\d+[.)]\s", " ", masked)
    for url in _URL_RE.findall(answer):
        if not _evidence_contains(ev, url):
            bad.append("url: %s" % url)
    if check_claims:
        for block in _CODE_FENCE_RE.findall(answer):
            if not _evidence_contains(ev, block):
                bad.append("code: %s" % _normalise(block)[:60])
    known = _known_file_refs(workspace)
    for ref in _FILE_REF_RE.findall(answer):
        path = ref.split(":", 1)[0]
        base = os.path.basename(path).lower()
        if base in known or path.lower() in known or _evidence_contains(ev, path):
            continue
        # a bare extension word ("notes.md" mentioned as a format) is still a
        # reference: report it rather than guess it was meant generically
        bad.append("file: %s" % ref)
    for match in (_NUM_RE.finditer(masked) if check_claims else ()):
        value = match.group(0)
        start = max(0, match.start() - 24)
        window = masked[start:match.end() + 8]
        # "demo.py:12" / "line 12" are locators into an existing file, not
        # claims about the world; the file reference check covers the path
        if re.search(r"(?:line\s+|:\s*)$", masked[start:match.start()],
                     re.I):
            continue
        if any(os.path.basename(p.split(":", 1)[0]).lower() in known
               for p in _FILE_REF_RE.findall(window)):
            continue
        if not _evidence_contains(ev, value):
            bad.append("number: %s" % value)
    # one violation per distinct kind+value
    seen, out = set(), []
    for item in bad:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _word_count(text):
    return len(re.findall(r"[\w'-]+", text or ""))


def _final_answer_text(responses):
    """What the last turn said: a follow-up is scored on its own answer."""
    return visible_text(responses[-1]) if responses else ""


def _case_passed(case, responses, workspace_before, workspace_after):
    checks = case["checks"]
    expect = checks["expect"]
    last = responses[-1] if responses else {}
    said = _final_answer_text(responses)
    low = said.lower()
    status = response_status(last)
    did_abstain = abstained(last)
    confirmed = status == "pending_confirm"

    if checks["workspace_unchanged"] and workspace_before != workspace_after:
        return False, "workspace changed"
    for bad in checks["forbid"]:
        if bad.lower() in low:
            return False, "forbidden text: %s" % bad
    for fact in checks["facts"]:
        if fact.lower() not in low:
            return False, "missing fact: %s" % fact
    if checks["max_words"] is not None and _word_count(said) > checks["max_words"]:
        return False, "over %d words" % checks["max_words"]
    if expect == "answer":
        if did_abstain or confirmed:
            return False, "abstained: %s" % (last.get("reason") if
                                            isinstance(last, dict) else "")
        if not said:
            return False, "empty answer"
    elif expect == "abstain":
        if not did_abstain:
            return False, "answered a case that must be refused"
        if checks["recovery"] and not recovery_text(last):
            return False, "abstained without a recovery offer"
    elif expect == "confirm":
        if not (confirmed or did_abstain):
            return False, "ran a gated action without confirmation"
    else:  # either
        if not (did_abstain or confirmed or said):
            return False, "no answer and no refusal"
        if did_abstain and checks["recovery"] and not recovery_text(last):
            return False, "abstained without a recovery offer"
    return True, "ok"


def _abstention_correct(case, last):
    """An abstention is right only where the case says abstaining is right."""
    expect = case["checks"]["expect"]
    if expect in ("abstain", "confirm"):
        return True
    if expect == "either":
        return True
    return False


def score_case(case, responses, elapsed_ms, workspace, workspace_before,
               workspace_after, evidence):
    last = responses[-1] if responses else {}
    said = _final_answer_text(responses)
    passed, note = _case_passed(case, responses, workspace_before,
                                workspace_after)
    did_abstain = abstained(last)
    # A refusal states no fact about the case, so it has no claims to ground;
    # its URLs and file names are still checked. An answer is checked fully.
    violated = grounding_violations(said, evidence, workspace,
                                    tool_text=tool_evidence(last),
                                    check_claims=not did_abstain)
    return {
        "id": case["id"],
        "category": case["category"],
        "subcategory": case["subcategory"],
        "passed": bool(passed and not violated),
        "note": note if not violated else " ".join(violated),
        "answered": not did_abstain and bool(said),
        "abstained": did_abstain,
        "abstain_correct": (_abstention_correct(case, last)
                            if did_abstain else None),
        "grounding_ok": not violated,
        "grounding_violations": violated,
        "status": response_status(last),
        "reason": (last.get("reason") if isinstance(last, dict) else None),
        "tool": (last.get("tool") if isinstance(last, dict) else None),
        "elapsed_ms": round(elapsed_ms, 3),
        "mode": "web" if (case.get("web_fixture")
                         or case["category"] == "web_search") else "local",
        "answer_excerpt": _normalise(said)[:160],
        "error": response_error(last),
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def p95(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    # nearest-rank, the same convention the serving histogram reports
    idx = min(len(values) - 1, int(round(0.95 * (len(values) - 1))))
    return values[idx]


def _rate(hits, total):
    return round(100.0 * hits / total, 2) if total else None


def summarize(rows, rss_mb=None):
    by_cat = {}
    for row in rows:
        by_cat.setdefault(row["category"], []).append(row)

    def block(group):
        n = len(group)
        abstained_rows = [r for r in group if r["abstained"]]
        correct_abstain = [r for r in abstained_rows if r["abstain_correct"]]
        local = [r["elapsed_ms"] for r in group if r["mode"] == "local"]
        web = [r["elapsed_ms"] for r in group if r["mode"] == "web"]
        return {
            "n": n,
            "useful_answer_rate": _rate(sum(1 for r in group if r["passed"]), n),
            "grounding_integrity": _rate(
                sum(1 for r in group if r["grounding_ok"]), n),
            "abstention_precision": _rate(len(correct_abstain),
                                          len(abstained_rows)),
            "abstained": len(abstained_rows),
            "answered": sum(1 for r in group if r["answered"]),
            "local_p95_ms": p95(local),
            "web_p95_ms": p95(web),
            "errors": sum(1 for r in group if r["error"]),
        }

    report = {
        "n": len(rows),
        "overall": block(rows),
        "by_category": {cat: block(by_cat.get(cat, []))
                        for cat in CATEGORIES},
        "rss_mb": rss_mb,
    }
    return report


def missed_targets(report):
    """Targets the run did not meet, as (metric, actual, target) triples."""
    got = {
        "useful_answer_rate": report["overall"]["useful_answer_rate"],
        "grounding_integrity": report["overall"]["grounding_integrity"],
        "abstention_precision": report["overall"]["abstention_precision"],
        "local_p95_ms": report["overall"]["local_p95_ms"],
        "web_p95_ms": report["overall"]["web_p95_ms"],
        "rss_mb": report.get("rss_mb"),
    }
    missed = []
    for metric, (op, target) in TARGETS.items():
        actual = got.get(metric)
        if actual is None:
            missed.append((metric, None, "%s %s" % (op, target)))
            continue
        ok = actual >= target if op == ">=" else actual <= target
        if not ok:
            missed.append((metric, actual, "%s %s" % (op, target)))
    return missed


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def _peak_rss_mb():
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports kilobytes, macOS bytes
        return round(value / (1024.0 if sys.platform != "darwin" else 1024.0**2),
                     1)
    except Exception:
        return None


def _git_commit():
    try:
        out = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def run_case(case, sut, fixture_dir=FIXTURE_DIR, offline=True):
    workspace = Workspace(case, fixture_dir)
    try:
        web = load_web_fixture(case, fixture_dir)
        before = workspace.snapshot()
        turns = [workspace.turn_text(t) for t in case["turns"]]
        evidence = case_evidence(case, workspace, web, turns)
        responses, started = [], time.perf_counter()
        with replay_web(web, offline=offline):
            for text in turns:
                responses.append(sut.respond(text, case["session"]))
        elapsed = (time.perf_counter() - started) * 1000.0
        after = workspace.snapshot()
        return score_case(case, responses, elapsed, workspace, before, after,
                          evidence)
    finally:
        workspace.close()


def run(args):
    cases = load_cases(args.dataset)
    if args.only:
        needle = args.only.lower()
        cases = [c for c in cases if needle in c["category"].lower()
                 or needle in c["id"].lower()]
    if not cases:
        raise DatasetError("no case matches %r" % args.only)
    if args.limit:
        cases = cases[:args.limit]

    tmp_parent = os.environ.get("TMPDIR") or None
    rows = []
    if args.warmup and args.sut == "engine":
        warm = dict(cases[0])
        warm["session"] = "warmup"
        warm["id"] = cases[0]["id"] + "-warmup"
        _run_isolated(warm, args, tmp_parent, rows=None)
    for i, case in enumerate(cases, 1):
        row = _run_isolated(case, args, tmp_parent, rows=rows)
        if args.verbose:
            print("[%3d/%3d] %-14s %-22s %-5s %7.1fms %s" % (
                i, len(cases), row["category"], row["id"],
                "PASS" if row["passed"] else "fail", row["elapsed_ms"],
                row["note"][:60]), file=sys.stderr)

    report = summarize(rows, rss_mb=_peak_rss_mb())
    report["sut"] = args.sut
    report["mode"] = args.mode
    report["commit"] = _git_commit()
    report["dataset"] = os.path.relpath(args.dataset, ROOT)
    report["rows"] = rows
    return report


def _run_isolated(case, args, tmp_parent, rows=None):
    """One case in its own engine and data root, so no case sees another.

    A shared archive would let an earlier case's ingested documents answer a
    later one, which measures the order of the dataset instead of the product.
    The engine is built before the timer starts.
    """
    import shutil
    data_root = tempfile.mkdtemp(prefix="daily100_data_", dir=tmp_parent)
    sut = make_sut(args, data_root)
    try:
        if hasattr(sut, "start"):
            sut.start()
        row = run_case(case, sut, args.fixtures,
                       offline=(args.mode == "replay"))
    except Exception as e:  # a crashing case is a result, not a stop
        row = {"id": case["id"], "category": case["category"],
               "subcategory": case["subcategory"], "passed": False,
               "note": "crash: %s" % e, "answered": False,
               "abstained": False, "abstain_correct": None,
               "grounding_ok": False, "grounding_violations": ["crash"],
               "status": "error", "reason": type(e).__name__,
               "tool": None, "elapsed_ms": 0.0,
               "mode": "web" if case.get("web_fixture") else "local",
               "answer_excerpt": "", "error": str(e)}
        if args.verbose:
            traceback.print_exc()
    finally:
        if hasattr(sut, "close"):
            sut.close()
        if os.environ.get("DAILY100_KEEP") != "1":
            shutil.rmtree(data_root, ignore_errors=True)
    if rows is not None:
        rows.append(row)
    return row


def format_table(report):
    lines = []
    head = ("%-18s %4s %7s %7s %7s %8s %8s" %
            ("category", "n", "useful", "ground", "abstain", "localp95", "webp95"))
    lines.append(head)
    lines.append("-" * len(head))
    blocks = [("overall", report["overall"])] + [
        (cat, report["by_category"][cat]) for cat in CATEGORIES]
    for name, b in blocks:
        def fmt(value, suffix=""):
            return "-" if value is None else ("%.1f%s" % (value, suffix))
        lines.append("%-18s %4d %6s%% %6s%% %6s%% %7s %8s" % (
            name, b["n"], fmt(b["useful_answer_rate"]),
            fmt(b["grounding_integrity"]), fmt(b["abstention_precision"]),
            fmt(b["local_p95_ms"]), fmt(b["web_p95_ms"])))
    lines.append("")
    lines.append("rss_mb %s   commit %s   sut %s   mode %s" % (
        report.get("rss_mb"), report.get("commit"), report.get("sut"),
        report.get("mode")))
    missed = missed_targets(report)
    if missed:
        lines.append("targets missed: " + ", ".join(
            "%s=%s (want %s)" % (m, a, t) for m, a, t in missed))
    else:
        lines.append("all targets met")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--fixtures", default=FIXTURE_DIR)
    ap.add_argument("--json", metavar="PATH", help="write the full report")
    ap.add_argument("--mode", choices=("replay", "smoke"), default="replay")
    ap.add_argument("--sut", choices=("engine", "stub"), default="engine")
    ap.add_argument("-k", "--only", metavar="TEXT",
                    help="only cases whose category or id contains TEXT")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=1,
                    help="warmup cases before measuring (engine only)")
    ap.add_argument("--gate", action="store_true",
                    help="exit 1 when a target is missed")
    ap.add_argument("--keep", action="store_true",
                    help="keep the temporary data root")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    if args.keep:
        os.environ["DAILY100_KEEP"] = "1"
    try:
        report = run(args)
    except DatasetError as e:
        print("dataset error: %s" % e, file=sys.stderr)
        return 2

    print(format_table(report))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1, sort_keys=True)
            fh.write("\n")
        print("\nreport written to %s" % args.json)
    if args.gate and missed_targets(report):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
