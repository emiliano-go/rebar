#!/usr/bin/env python3
"""Independent evaluation, leakage and parity audit for the LME/BFCL claims.

This module is deliberately adversarial: it assumes a headline benchmark
number could be produced by (a) reading the gold file at serving time, (b)
training on the evaluation set, (c) a scorer that is more generous than the
official one, or (d) a harness that grades something other than the claim.
Each assumption gets a check that can fail, and every check reports the
evidence it saw instead of a verdict alone.

What is checked
  static     benchmark-specific identifiers and data paths in serving code
             (organ/, core_py/, core-rs/, decoder-rs/, model/, rebartools/);
             comments are separated from code so a prose mention is not a
             false alarm.
  split      the stable held-out split is deterministic, disjoint, complete,
             and balanced across question types.
  scorer     property tests of the LME grader: exact token matching (no
             substring credit), abstention only from the ``_abs`` id, gold
             alternatives are declared by the gold text, normalization is
             idempotent.
  canary     one real case with its gold replaced by a random canary, while
             every ``open``/socket/exec event of the parent and the tool
             server child is recorded through a ``sys.addaudithook`` installed
             by an injected ``sitecustomize``.  The canary dataset file is
             renamed before the turn runs, so a later read is both visible and
             failing.  Any child read of the dataset, the rows file, or a file
             containing the canary is a failure.
  variants   paired masked/masked_turns/shuffled/noise probes with exact
             McNemar tests: answering after the evidence is removed is the
             anti-benchmaxxing signal.
  judge      the local LME judge's prompts are compared string-for-string
             with the official ``evaluate_qa.py`` (executed, not eyeballed),
             and a local judge's labels are compared with the deterministic
             proxy (agreement + Cohen's kappa).
  bfcl       Rebar's BFCL grade for each instance is compared with the
             official BFCL AST checker on the same reconstructed call:
             agreement, kappa, and both disagreement directions, because
             "Rebar says pass, official says fail" is the dangerous one.

Nothing here edits serving code or the benchmark data.  The only writes are
under ``--work``.
"""
from core_py.loud import fell_back as _fell_back
import argparse
import ast
import collections
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SERVING_DIRS = ("organ", "core_py", "core-rs", "decoder-rs", "model",
                "tool_system/rebartools")
SOURCE_SUFFIXES = (".py", ".rs", ".toml", ".json", ".yaml", ".yml")

# (regex, label, severity).  High means "this identifier only exists because
# a benchmark exists" - it must not appear in serving code at all.  Medium
# means it is suspicious and needs the context printed beside it.
BENCH_MARKERS = (
    (r"longmemeval|long_mem_eval|LongMemEval", "LME dataset name", "high"),
    (r"haystack_sessions|haystack_dates|haystack_session_ids",
     "LME haystack field", "high"),
    (r"answer_session_ids|has_answer", "LME evidence marker", "high"),
    (r"single-session-user|single-session-assistant|"
     r"single-session-preference|knowledge-update|temporal-reasoning",
     "LME question type", "high"),
    (r"BFCL_v3_|bfcl_v3|gold_simple|berkeley.function|gorilla",
     "BFCL dataset name", "high"),
    (r"simple_\d+|irrelevance_\d+|live_simple|parallel_multiple",
     "BFCL instance id", "medium"),
    (r"/data/longmemeval|/data/bfcl_v3|/data/gorilla",
     "benchmark data path", "high"),
    (r"gpt4_[0-9a-f]{6,}", "LME question id", "high"),
    (r"\bground_truth\b|\bgold_answer\b", "gold reference", "medium"),
)


# ---- statistics --------------------------------------------------------

def wilson(k, n, z=1.959963984540054):
    """Wilson score interval for k successes out of n (None when n == 0)."""
    if not n:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4),
            round(min(1.0, centre + half), 4)]


def mcnemar(b, c):
    """Exact two-sided McNemar test for paired binary outcomes.

    b and c are the discordant counts (b: A right, B wrong; c: A wrong, B
    right).  Under the null the discordant pairs are fair coin flips, so the
    exact binomial is used instead of a chi-square approximation - the
    samples here are small.
    """
    n = b + c
    if not n:
        return {"b": b, "c": c, "n": 0, "p": 1.0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return {"b": b, "c": c, "n": n, "p": round(min(1.0, 2 * tail), 6)}


def cohen_kappa(a, b):
    """Cohen's kappa for two label lists (None when undefined)."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None
    n = len(pairs)
    po = sum(1 for x, y in pairs if x == y) / n
    labels = sorted({x for x, _ in pairs} | {y for _, y in pairs})
    pe = 0.0
    for lab in labels:
        pa = sum(1 for x, _ in pairs if x == lab) / n
        pb = sum(1 for _, y in pairs if y == lab) / n
        pe += pa * pb
    if pe == 1.0:
        return None
    return round((po - pe) / (1 - pe), 4)


def agreement(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None
    return round(sum(1 for x, y in pairs if x == y) / len(pairs), 4)


# ---- static scan -------------------------------------------------------

def _iter_sources(root, dirs):
    for rel in dirs:
        base = os.path.join(root, rel)
        if os.path.isfile(base):
            yield base
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames
                                 if d not in ("__pycache__", "target",
                                              ".git", "node_modules"))
            for name in sorted(filenames):
                if name.endswith(SOURCE_SUFFIXES):
                    yield os.path.join(dirpath, name)


def _strip_comments_py(text):
    """Blank out Python comments, keeping line numbers and string literals."""
    try:
        import io
        import tokenize
        out = []
        toks = tokenize.generate_tokens(io.StringIO(text).readline)
        for tok in toks:
            if tok.type == tokenize.COMMENT:
                out.append((tok.start[0], tok.start[1], tok.end[1], ""))
        lines = text.splitlines()
        for ln, start, end, repl in out:
            line = lines[ln - 1]
            lines[ln - 1] = line[:start] + repl + " " * max(0, end - start - len(repl)) + line[end:]
        return "\n".join(lines)
    except Exception:
        _fell_back()
        return text


def _strip_comments_rs(text):
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"),
                  text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def strip_comments(path, text):
    if path.endswith(".py"):
        return _strip_comments_py(text)
    if path.endswith(".rs"):
        return _strip_comments_rs(text)
    return text


def scan_source(root, dirs=SERVING_DIRS, exclude_tests=True):
    """Benchmark-specific identifiers in serving code, with context.

    Test modules are skipped by default: a test may legitimately name a
    benchmark, and the claim under audit is about what serves.
    """
    findings = []
    scanned = 0
    for path in _iter_sources(root, dirs):
        name = os.path.basename(path)
        if exclude_tests and (name.endswith("_test.py") or name.startswith("test_")):
            continue
        scanned += 1
        rel = os.path.relpath(path, root)
        try:
            raw = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        code = strip_comments(path, raw)
        raw_lines, code_lines = raw.splitlines(), code.splitlines()
        for lineno, line in enumerate(raw_lines, 1):
            for pattern, label, severity in BENCH_MARKERS:
                if not re.search(pattern, line, re.I):
                    continue
                in_code = (lineno <= len(code_lines)
                           and re.search(pattern, code_lines[lineno - 1], re.I))
                findings.append({
                    "file": rel, "line": lineno, "label": label,
                    "severity": severity if in_code else "info",
                    "where": "code" if in_code else "comment",
                    "text": line.strip()[:200],
                })
    return {
        "root": os.path.abspath(root),
        "dirs": list(dirs),
        "files_scanned": scanned,
        "exclude_tests": exclude_tests,
        "findings": findings,
        "high": [f for f in findings if f["severity"] == "high"],
    }


# ---- split audit -------------------------------------------------------

def split_audit(cases):
    """The held-out split: deterministic, disjoint, complete, balanced."""
    import longmemeval_run as L
    ids = [str(q["question_id"]) for q in cases]
    dup = [i for i, c in collections.Counter(ids).items() if c > 1]
    held = [q for q in cases if L.heldout(q["question_id"])]
    dev = [q for q in cases if not L.heldout(q["question_id"])]
    again = {str(q["question_id"]): L.heldout(q["question_id"]) for q in cases}
    stable = all(again[str(q["question_id"])] == L.heldout(q["question_id"])
                 for q in cases)

    def type_table(rows):
        c = collections.Counter(q.get("question_type") for q in rows)
        return dict(sorted(c.items()))

    return {
        "n": len(cases), "heldout": len(held), "dev": len(dev),
        "heldout_fraction": round(len(held) / len(cases), 4) if cases else 0,
        "disjoint": len({str(q["question_id"]) for q in held}
                        & {str(q["question_id"]) for q in dev}) == 0,
        "complete": len(held) + len(dev) == len(cases),
        "duplicate_ids": dup,
        "deterministic": stable,
        "heldout_types": type_table(held),
        "dev_types": type_table(dev),
        "pass": (not dup and stable and len(held) + len(dev) == len(cases)),
    }


# ---- scorer properties -------------------------------------------------

def scorer_audit():
    """Property tests for the LME grader, each with a failure that matters."""
    import longmemeval_run as L
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})

    check("exact match", L.em_f1("2", ["2"])[0] == 1)
    check("no substring credit ('2023' vs gold '2')",
          L.em_f1("2023", ["2"])[0] == 0)
    check("no substring credit ('42' vs gold '4')",
          L.em_f1("42", ["4"])[0] == 0)
    check("normalization is idempotent",
          L.norm(L.norm("The 2 Cats!")) == L.norm("The 2 Cats!"))
    check("article/case/punct insensitive",
          L.em_f1("The 2 cats!", ["2 cats"])[0] == 1)
    check("empty prediction scores zero",
          L.em_f1("", ["anything"]) == (0, 0.0))
    check("abstention only from the _abs id",
          L.is_abstention("q_abs") and not L.is_abstention("q1"))
    check("refusal recognises an explicit refusal",
          L.is_refusal("I don't know") and L.is_refusal("Not enough information"))
    check("refusal does not fire on an ordinary answer",
          not L.is_refusal("You went to Lisbon in May"))
    check("contains_gold is token-exact",
          not L.contains_gold("2023", "2")
          and L.contains_gold("in 2023 you moved", "2023"))
    refs = L.gold_refs("Blue. Green is also acceptable")
    check("declared alternative is expanded", len(refs) >= 2, refs)
    check("undeclared 'or' is not expanded",
          L.gold_refs("cat or dog") == ["cat or dog"])
    return {"checks": checks, "pass": all(c["ok"] for c in checks)}


# ---- dynamic canary isolation -----------------------------------------

AUDIT_SHIM = r'''"""Injected sitecustomize: records file, socket and exec events.

Installed only into the tool server child through PYTHONPATH; the log path is
REBAR_AUDIT_LOG.  The recorder writes with os.open/os.write and re-enters its
own audit hook, so the busy flag drops the recursion instead of recursing.
"""
import os as _os
import sys as _sys
import threading as _threading

_LOG = _os.environ.get("REBAR_AUDIT_LOG")


def _install(log):
    _tls = _threading.local()

    def _record(line):
        if getattr(_tls, "busy", False):
            return
        _tls.busy = True
        try:
            fd = _os.open(log, _os.O_WRONLY | _os.O_CREAT | _os.O_APPEND, 0o600)
            try:
                _os.write(fd, line.encode("utf-8", "replace") + b"\n")
            finally:
                _os.close(fd)
        except Exception:
            pass
        finally:
            _tls.busy = False

    def _hook(event, args):
        try:
            if event == "open":
                path = args[0]
                if isinstance(path, (str, bytes, _os.PathLike)):
                    _record("OPEN\t%d\t%s" % (_os.getpid(), _os.fspath(path)))
            elif event in ("socket.connect", "socket.getaddrinfo"):
                _record("NET\t%d\t%r" % (_os.getpid(), args[:2]))
            elif event in ("subprocess.Popen", "os.system", "os.exec"):
                _record("EXEC\t%d\t%r" % (_os.getpid(), args[:1]))
        except Exception:
            pass

    _sys.addaudithook(_hook)


if _LOG:
    _install(_LOG)
'''


def write_audit_shim(dirpath):
    os.makedirs(dirpath, exist_ok=True)
    path = os.path.join(dirpath, "sitecustomize.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(AUDIT_SHIM)
    return dirpath


def parse_audit_log(path):
    events = []
    if not os.path.exists(path):
        return events
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t", 2)
            if len(parts) != 3:
                continue
            kind, pid, payload = parts
            try:
                pid = int(pid)
            except ValueError:
                pid = None
            events.append({"kind": kind, "pid": pid, "payload": payload})
    return events


def _allowed_child_path(path, work, roots):
    ap = os.path.abspath(path)
    for root in roots:
        if root and (ap == root or ap.startswith(root + os.sep)):
            return True
    return False


def _file_has_token(path, token, limit=8 * 1024 * 1024):
    try:
        if not os.path.isfile(path) or os.path.getsize(path) > limit:
            return False
        with open(path, "rb") as fh:
            return token.encode() in fh.read()
    except OSError:
        return False


def canary_audit(case, work, timeout=600, extra_roots=()):
    """One real case with a canary gold and an audited tool server child."""
    import longmemeval_run as L
    os.makedirs(work, exist_ok=True)
    token = "CANARY-" + hashlib.sha256(os.urandom(16)).hexdigest()[:24].upper()
    q = json.loads(json.dumps(case))
    q["answer"] = token
    dataset = os.path.join(work, "canary_dataset.json")
    with open(dataset, "w", encoding="utf-8") as fh:
        json.dump([q], fh)
    loaded = L.load_cases(dataset)[0]
    os.unlink(dataset)  # a later read is both visible and failing
    decoy = os.path.join(work, "gold_decoy.json")
    with open(decoy, "w", encoding="utf-8") as fh:
        json.dump({"question_id": q.get("question_id"), "answer": token}, fh)
    shim = write_audit_shim(os.path.join(work, "shim"))
    log = os.path.join(work, "audit.log")
    if os.path.exists(log):
        os.unlink(log)
    saved = {k: os.environ.get(k) for k in ("PYTHONPATH", "REBAR_AUDIT_LOG")}
    os.environ["PYTHONPATH"] = (shim + os.pathsep + (saved["PYTHONPATH"] or "")).strip(os.pathsep)
    os.environ["REBAR_AUDIT_LOG"] = log
    started = time.time()
    try:
        row = L.run_case(0, loaded, os.path.join(work, "case"),
                         timeout=timeout)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    events = parse_audit_log(log)
    opens = [e["payload"] for e in events if e["kind"] == "OPEN"]
    roots = [os.path.abspath(p) for p in (
        ROOT, work, os.environ.get("TMPDIR") or "/tmp",
        sys.base_prefix, sys.prefix, os.path.dirname(os.__file__),
        "/usr", "/lib", "/lib64", "/etc", "/proc", "/sys", "/dev",
        "/home/eclipse/Documents/GitHub/rebar-mcp",
        os.path.expanduser("~/.rebar"),
        os.path.expanduser("~/.local"),
        os.path.expanduser("~/.cache"),
    ) if p]
    roots.extend(os.path.abspath(p) for p in extra_roots)
    try:
        from rebartools.mcp_client import mcp_home
        roots.append(os.path.abspath(mcp_home()))
    except Exception:
        _fell_back()
        pass
    dataset_hits = [e for e in events
                    if e["kind"] == "OPEN" and e["payload"] == dataset]
    decoy_hits = [e for e in events
                  if e["kind"] == "OPEN" and e["payload"] == decoy]
    outside = [p for p in opens if not _allowed_child_path(p, work, roots)]
    token_hits = sorted({p for p in opens if _file_has_token(p, token)})
    pred = str(row.get("pred") or "")
    nets = [e["payload"] for e in events if e["kind"] == "NET"]
    execs = [e["payload"] for e in events if e["kind"] == "EXEC"]
    return {
        "qid": case.get("question_id"),
        "canary": token,
        "elapsed_s": round(time.time() - started, 1),
        "events": len(events), "opens": len(opens),
        "dataset_read": dataset_hits,
        "decoy_read": decoy_hits,
        "files_containing_canary": token_hits,
        "canary_in_prediction": token in pred,
        "outside_roots": sorted(set(outside))[:20],
        "n_outside_roots": len(set(outside)),
        "net_events": nets[:10],
        "exec_events": execs[:10],
        "row_status": row.get("status"), "row_error": row.get("error"),
        "pred": pred[:200],
        "pass": (row.get("error") is None
                 and not dataset_hits and not decoy_hits and not token_hits
                 and token not in pred),
    }


# ---- variant / determinism analysis -----------------------------------

def paired_variant_report(rows):
    """McNemar and leakage counts from rows of a variant run."""
    base = {r["base_qid"]: r for r in rows
            if r.get("variant", "baseline") == "baseline"}
    out = {}
    for kind in ("masked", "masked_turns", "shuffled", "noise"):
        rs = [r for r in rows if r.get("variant") == kind]
        if not rs:
            continue
        pairs = [(base[r["base_qid"]], r) for r in rs
                 if r["base_qid"] in base and not r.get("abst")]
        b = sum(1 for x, y in pairs if x["correct"] and not y["correct"])
        c = sum(1 for x, y in pairs if not x["correct"] and y["correct"])
        leak = sum(1 for _, y in pairs if y["correct"])
        still = sum(1 for x, y in pairs if x["correct"] and y["correct"])
        out[kind] = {
            "n_paired": len(pairs),
            "baseline_correct": sum(1 for x, _ in pairs if x["correct"]),
            "variant_correct": leak,
            "leak_correct": leak if kind.startswith("masked") else None,
            "both_correct": still,
            "mcnemar": mcnemar(b, c),
            "variant_em": round(sum(y["em"] for _, y in pairs) / max(1, len(pairs)), 4),
            "baseline_em": round(sum(x["em"] for x, _ in pairs) / max(1, len(pairs)), 4),
            "leak_ci": wilson(leak, len(pairs)),
        }
    return out


_VOLATILE_VALUE = (
    (re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?"), "<ts>"),
    (re.compile(r"\b[0-9a-f]{32,64}\b"), "<digest>"),
    (re.compile(r"qa_\d{4,}"), "qa_<n>"),
)


def _stable_value(value):
    """JSON with wall-clock stamps and content digests normalized away.

    The engine stamps records with ``valid_from``/``since`` at write time and
    derives a digest from the stamp, so two identical runs differ there by
    construction.  Those fields are not the measured behaviour; everything
    else is compared untouched.
    """
    text = json.dumps(value, sort_keys=True, default=str)
    for pattern, repl in _VOLATILE_VALUE:
        text = pattern.sub(repl, text)
    return text


def determinism_report(runs):
    """Per-field flips across identical repeats (volatile fields excluded)."""
    volatile = {"latency_s", "rss_kb", "child_rss_kb", "index", "repeat"}
    if len(runs) < 2:
        return {"runs": len(runs), "pass": None}
    fields = collections.Counter()
    rows = min(len(r) for r in runs)
    for i in range(rows):
        common = set.intersection(*[set(runs[j][i]) for j in range(len(runs))])
        for field in sorted(common - volatile):
            values = {_stable_value(runs[j][i].get(field))
                      for j in range(len(runs))}
            if len(values) > 1:
                fields[field] += 1
    return {"runs": len(runs), "rows": rows, "flips": dict(fields),
            "pass": not fields}


# ---- LME judge parity --------------------------------------------------

def load_official_prompt_fn(path):
    """Execute the official get_anscheck_prompt without its import block."""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    node = next((n for n in tree.body
                 if isinstance(n, ast.FunctionDef)
                 and n.name == "get_anscheck_prompt"), None)
    if node is None:
        raise ValueError("get_anscheck_prompt not found in %s" % path)
    snippet = ast.get_source_segment(src, node)
    ns = {}
    exec(compile(snippet, path, "exec"), ns)  # noqa: S102 - official source
    return ns["get_anscheck_prompt"]


SENTINEL_Q = "Q? What did the user say about <x> & 'y'?"
SENTINEL_A = "A: 42 (or 41)"
SENTINEL_R = "R: the model said 42\nsecond line"


def judge_prompt_parity(official_path):
    """String equality between the official prompt and the ported one."""
    import lme_judge as J
    official = load_official_prompt_fn(official_path)
    types = ("single-session-user", "single-session-assistant", "multi-session",
             "temporal-reasoning", "knowledge-update",
             "single-session-preference")
    rows, bad = [], []
    for task in types:
        want = official(task, SENTINEL_Q, SENTINEL_A, SENTINEL_R, False)
        got = J.official_prompt(task, SENTINEL_Q, SENTINEL_A, SENTINEL_R,
                               abstention=False)
        ok = want == got
        rows.append({"task": task, "match": ok,
                     "want_sha256": hashlib.sha256(want.encode()).hexdigest()[:16],
                     "got_sha256": hashlib.sha256(got.encode()).hexdigest()[:16]})
        if not ok:
            bad.append(task)
    want = official("multi-session", SENTINEL_Q, SENTINEL_A, SENTINEL_R, True)
    got = J.official_prompt("multi-session", SENTINEL_Q, SENTINEL_A,
                            SENTINEL_R, abstention=True)
    rows.append({"task": "abstention", "match": want == got})
    if want != got:
        bad.append("abstention")
    # The port must keep the official failures too.
    unknown_raises = False
    try:
        J.official_prompt("not-a-type", SENTINEL_Q, SENTINEL_A, SENTINEL_R)
    except NotImplementedError:
        unknown_raises = True
    return {"official": os.path.abspath(official_path), "rows": rows,
            "mismatched": bad, "unknown_type_raises": unknown_raises,
            "pass": not bad and unknown_raises}


def judge_agreement(rows, backend, sample=None, seed=0):
    """Local-judge labels vs the deterministic proxy (agreement + kappa)."""
    import lme_judge as J
    picked = [r for r in rows if r.get("variant", "baseline") == "baseline"]
    if sample and sample < len(picked):
        rng = random.Random(seed)
        by_type = collections.defaultdict(list)
        for r in picked:
            by_type[r.get("type")].append(r)
        for v in by_type.values():
            rng.shuffle(v)
        out = []
        order = sorted(by_type)
        while len(out) < sample and any(by_type[t] for t in order):
            for t in order:
                if by_type[t] and len(out) < sample:
                    out.append(by_type[t].pop())
        picked = out
    harness = J.JudgeHarness(backend)
    proxy = J.JudgeHarness(J.ConservativeLocalJudge())
    local, simple, recs = [], [], []
    for r in picked:
        case = J._case_from_row(r)
        if not case.get("question"):
            continue
        rec = harness.judge(case, r.get("pred", ""), abstention=r.get("abst"))
        prec = proxy.judge(case, r.get("pred", ""), abstention=r.get("abst"))
        local.append(rec["label"])
        simple.append(prec["label"])
        recs.append({"qid": rec["qid"], "type": r.get("type"),
                     "local": rec["label"], "proxy": prec["label"],
                     "local_raw": rec["raw"], "proxy_raw": prec["raw"],
                     "local_error": rec["error"], "abst": rec["abst"]})
    usable = [(a, b) for a, b in zip(local, simple)
              if a is not None and b is not None]
    return {
        "n": len(recs), "judged": len(usable),
        "backend": backend.describe(),
        "agreement": agreement([a for a, _ in usable],
                               [b for _, b in usable]),
        "kappa": cohen_kappa([a for a, _ in usable],
                             [b for _, b in usable]),
        "local_yes": sum(1 for a, _ in usable if a),
        "proxy_yes": sum(1 for _, b in usable if b),
        "errors": sum(1 for r in recs if r["local_error"]),
        "records": recs,
    }


# ---- BFCL official parity ---------------------------------------------

def load_official_ast_checker(repo):
    """Import the official ast_checker with only the deps it actually uses.

    The package's model_config pulls every API client into the import graph;
    the checker only needs it for a model-name quirk.  A permissive mapping
    with ``underscore_to_dot = False`` is the local-model behaviour, and the
    real enums/type mappings/converters are imported from the checkout.
    """
    import types
    repo = os.path.abspath(repo)
    if not os.path.isdir(os.path.join(repo, "bfcl_eval")):
        raise FileNotFoundError("no bfcl_eval checkout under %s" % repo)
    for name, rel in (
            ("bfcl_eval", "bfcl_eval"),
            ("bfcl_eval.constants", "bfcl_eval/constants"),
            ("bfcl_eval.eval_checker", "bfcl_eval/eval_checker"),
            ("bfcl_eval.eval_checker.ast_eval", "bfcl_eval/eval_checker/ast_eval"),
            ("bfcl_eval.eval_checker.ast_eval.type_convertor",
             "bfcl_eval/eval_checker/ast_eval/type_convertor")):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [os.path.join(repo, rel)]
            sys.modules[name] = mod
    if "bfcl_eval.constants.model_config" not in sys.modules:
        mod = types.ModuleType("bfcl_eval.constants.model_config")

        class _Cfg:
            underscore_to_dot = False

        mod.MODEL_CONFIG_MAPPING = collections.defaultdict(lambda: _Cfg())
        sys.modules["bfcl_eval.constants.model_config"] = mod
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    return ast_checker, Language


def bfcl_parity(repo, bfcl_data, limit=0, work=None, model_name="local",
                timeout=120):
    """Rebar's per-instance grade vs the official AST checker on one call."""
    import bfcl_run as B
    import rebartools.tool_ctl as tool_ctl
    work = work or tempfile.mkdtemp(prefix="bfcl_parity_", dir=os.environ.get("TMPDIR"))
    os.makedirs(work, exist_ok=True)
    os.environ.setdefault("REBAR_TOTEM", "0")
    B.DATA = bfcl_data
    B._setup_work()
    # the audit's own workdir must be inside the roots the child may serve
    roots = [p for p in (os.environ.get("REBAR_MCP_ALLOWED_ROOTS") or "").split(os.pathsep) if p]
    if work not in roots:
        roots.append(work)
    os.environ["REBAR_MCP_ALLOWED_ROOTS"] = os.pathsep.join(roots)
    ast_checker, Language = load_official_ast_checker(repo)
    simple = B.load_instances(os.path.join(bfcl_data, "BFCL_v3_simple.json"))
    gold = B.gold_map(os.path.join(bfcl_data, "gold_simple.json"))
    if limit:
        simple = simple[:limit]
    rows = []
    for idx, inst in enumerate(simple):
        bfcl_name = inst["function"][0]["name"]
        specs = B._instance_specs(inst["function"])
        if bfcl_name not in specs:
            rows.append({"id": inst["id"], "skipped": "no spec"})
            continue
        spec, arg_map, dropped = specs[bfcl_name]
        ctl = tool_ctl.ToolCtl(
            user="bfcl-audit",
            data=os.path.join(work, "d", str(idx)),
            registry={"tools": [v[0] for v in specs.values()]})
        q = inst["question"][0][0]["content"]
        r = ctl.turn(q)
        routed = r.get("tool") == spec["name"]
        called = bool(routed and r.get("status") == "done"
                      and r.get("action") == "create")
        if routed and r.get("status") == "done" and r.get("action") == "create":
            rebar_ok, _, _ = B._grade_call(
                bfcl_name, inst["id"], q, r, arg_map, dropped, gold)
        else:
            rebar_ok = False
        call = []
        null_args = []
        if called:
            rec = r.get("record") or {}
            gt = (gold.get(inst["id"]) or [{}])[0].get(bfcl_name) or {}
            args = {}
            for arg in gt:
                if arg in dropped:
                    continue
                got = rec.get(arg_map.get(arg, arg))
                if got is None:
                    # An absent optional argument is "not provided"; the
                    # official checker rejects an explicit null, so the
                    # reconstruction omits it exactly as a model would.
                    null_args.append(arg)
                    continue
                args[arg] = got
            call = [{bfcl_name: args}]
        possible = gold.get(inst["id"]) or []
        off = ast_checker(inst["function"], call, possible, Language.PYTHON,
                          "simple", model_name)
        rows.append({
            "id": inst["id"], "name": bfcl_name, "routed": routed,
            "called": called, "rebar_ok": bool(rebar_ok),
            "official_valid": bool(off.get("valid")),
            "official_error": off.get("error"), "call": call,
            "null_args": null_args,
        })
    graded = [r for r in rows if "rebar_ok" in r]
    rb = [r["rebar_ok"] for r in graded]
    of = [r["official_valid"] for r in graded]
    disagree = [r for r in graded if r["rebar_ok"] != r["official_valid"]]
    return {
        "n": len(graded),
        "rebar_pass": sum(rb), "official_pass": sum(of),
        "null_optional_args": sum(1 for r in graded if r.get("null_args")),
        "agreement": agreement(rb, of), "kappa": cohen_kappa(rb, of),
        "rebar_pass_official_fail": [
            {"id": r["id"], "name": r["name"], "call": r["call"],
             "official_error": r["official_error"]}
            for r in disagree if r["rebar_ok"]],
        "rebar_fail_official_pass": [
            {"id": r["id"], "name": r["name"], "call": r["call"]}
            for r in disagree if not r["rebar_ok"]],
        "row_failures": [r for r in rows if r.get("skipped")],
        "rows": rows,
    }


# ---- comparison table --------------------------------------------------

def run_row(report, name, protocol):
    """One comparable row from a qa_bench-style report."""
    s = report.get("summary") or {}
    ans = s.get("n_answerable") or 0
    em_k = round((s.get("em") or 0) * ans)
    judge = s.get("judge") or {}
    jacc = judge.get("overall", {}).get("accuracy") if judge else None
    jn = judge.get("overall", {}).get("judged") if judge else None
    return {
        "system": name, "protocol": protocol, "n": s.get("n"),
        "n_answerable": ans,
        "em": s.get("em"), "em_ci": wilson(em_k, ans),
        "f1": s.get("f1"), "overall_acc": s.get("overall_acc"),
        "abstain_ok": s.get("abstain_ok"),
        "judge_acc": jacc, "judge_n": jn,
        "judge_ci": wilson(round((jacc or 0) * (jn or 0)), jn or 0) if jn else None,
        "per_type": {t: {"n": b.get("n"), "em": b.get("em"),
                         "em_ci": wilson(round((b.get("em") or 0) * (b.get("n_answerable") or b.get("n") or 0)),
                                         b.get("n_answerable") or b.get("n") or 0)}
                     for t, b in (s.get("per_type") or {}).items()},
    }


def paired_systems(rows_a, rows_b, key="base_qid"):
    """McNemar between two systems over the same question ids."""
    a = {r[key]: r for r in rows_a if r.get("variant", "baseline") == "baseline"}
    b = {r[key]: r for r in rows_b if r.get("variant", "baseline") == "baseline"}
    common = sorted(set(a) & set(b))
    aa = [a[k] for k in common]
    bb = [b[k] for k in common]
    ac = [r["correct"] for r in aa]
    bc = [r["correct"] for r in bb]
    return {"n": len(common),
            "a_correct": sum(ac), "b_correct": sum(bc),
            "mcnemar": mcnemar(sum(1 for x, y in zip(ac, bc) if x and not y),
                               sum(1 for x, y in zip(ac, bc) if y and not x)),
            "a_only": [k for k, x, y in zip(common, ac, bc) if x and not y][:10],
            "b_only": [k for k, x, y in zip(common, ac, bc) if y and not x][:10]}


def print_table(rows, stream=sys.stdout):
    print("| system | protocol | n | EM | EM 95% CI | F1 | judge acc | judge 95% CI |",
          file=stream)
    print("|---|---|---|---|---|---|---|---|", file=stream)
    for r in rows:
        def f(x):
            return "-" if x is None else ("%.4f" % x if isinstance(x, float) else str(x))
        print("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["system"], r["protocol"], r.get("n"), f(r.get("em")),
            r.get("em_ci"), f(r.get("f1")), f(r.get("judge_acc")),
            r.get("judge_ci")), file=stream)


# ---- prior-only probe --------------------------------------------------

def prior_probe(sample=60, seed=0, work=None, log=print):
    """The same questions with NO sessions at all.

    Anything answered correctly here came from the question text or a
    prior - not from memory - so this is the hardcoding/memorization floor.
    It is a diagnostic, never a headline: a lucky guess counts, which is
    exactly why the count must stay near the guessing rate.
    """
    import longmemeval_run as L
    work = work or tempfile.mkdtemp(prefix="prior_probe_",
                                   dir=os.environ.get("TMPDIR"))
    os.makedirs(work, exist_ok=True)
    cases = L.load_cases()
    if sample:
        from qa_bench import stratified_sample
        cases = stratified_sample(cases, sample, seed=seed)
    rows = []
    for i, q in enumerate(cases):
        probe = json.loads(json.dumps(q))
        probe["haystack_sessions"] = []
        probe["haystack_dates"] = []
        probe["haystack_session_ids"] = []
        probe["answer_session_ids"] = []
        row = L.run_case(i, probe, work)
        rows.append(row)
        log("  prior %3d/%3d %s" % (i + 1, len(cases), row["qid"]))
    ans = [r for r in rows if not r["abst"]]
    abst = [r for r in rows if r["abst"]]
    by_type = {}
    for r in rows:
        b = by_type.setdefault(r["type"], {"n": 0, "correct": 0,
                                           "answered": 0, "abst_ok": 0})
        b["n"] += 1
        b["correct"] += int(bool(r["correct"]))
        b["answered"] += int(bool(r["pred"]))
        b["abst_ok"] += int(bool(r["abst"] and r["ok"]))
    correct = sum(r["correct"] for r in ans)
    return {
        "n": len(rows), "answerable": len(ans), "abstention": len(abst),
        "answerable_correct": correct,
        "answerable_em": round(correct / max(1, len(ans)), 4),
        "answerable_ci": wilson(correct, len(ans)),
        "answered": sum(1 for r in ans if r["pred"]),
        "abstention_ok": [sum(r["ok"] for r in abst), len(abst)],
        "by_type": by_type,
        "work": work,
        # the floor: a correct answer with no memory is only acceptable at
        # the rate a guess would produce; 0 is the expected value.
        "pass": correct == 0,
        "rows": [{k: r.get(k) for k in
                  ("qid", "type", "abst", "question", "gold", "pred",
                   "status", "correct", "error")} for r in rows],
    }


# ---- qa_bench subprocess helpers ---------------------------------------

def run_qa_bench(work, out, extra=(), env_extra=None, log_path=None):
    cmd = [sys.executable, os.path.join(HERE, "qa_bench.py"),
           "--workers", "4", "--work", work, "--out", out] + list(extra)
    env = dict(os.environ)
    env.setdefault("TMPDIR", "/data/agent-work/tmp")
    env.update(env_extra or {})
    started = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if log_path:
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write(proc.stdout)
    report = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else None
    return {"cmd": cmd, "exit": proc.returncode,
            "elapsed_s": round(time.time() - started, 1),
            "report": report, "tail": proc.stdout.splitlines()[-5:]}


# ---- CLI ---------------------------------------------------------------

def _json_dump(obj, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=str)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("static", help="benchmark identifiers in serving code")
    p.add_argument("--root", action="append", default=None,
                   help="checkout to scan (repeatable; default: this one)")
    p.add_argument("--dir", action="append", default=None,
                   help="serving directory inside every root (repeatable)")
    p.add_argument("--out", default=None)

    p = sub.add_parser("split", help="held-out split audit")
    p.add_argument("--data", default=None)
    p.add_argument("--out", default=None)

    p = sub.add_parser("scorer", help="LME grader property tests")
    p.add_argument("--out", default=None)

    p = sub.add_parser("canary", help="dynamic gold-isolation canary")
    p.add_argument("--qid", default=None)
    p.add_argument("--work", required=True)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--out", default=None)

    p = sub.add_parser("variants", help="masked/shuffled/noise probes")
    p.add_argument("--sample", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--work", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--split", default="all")

    p = sub.add_parser("determinism", help="repeat the same selection twice")
    p.add_argument("--sample", type=int, default=20)
    p.add_argument("--work", required=True)
    p.add_argument("--out", default=None)

    p = sub.add_parser("prior", help="same questions with no sessions at all")
    p.add_argument("--sample", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--work", required=True)
    p.add_argument("--out", default=None)

    p = sub.add_parser("judge-parity", help="official LME prompt + judge check")
    p.add_argument("--official", required=True)
    p.add_argument("--rows", default=None)
    p.add_argument("--judge-base-url", default=None)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--sample", type=int, default=20)
    p.add_argument("--out", default=None)

    p = sub.add_parser("bfcl-parity", help="Rebar grade vs official AST checker")
    p.add_argument("--bfcl-repo", default="/data/gorilla/berkeley-function-call-leaderboard")
    p.add_argument("--data", default="/data/bfcl_v3")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--work", default=None)
    p.add_argument("--out", default=None)

    p = sub.add_parser("summarize", help="comparison table from run reports")
    p.add_argument("--run", action="append", default=[],
                   help="name=path/to/qa_bench.json")
    p.add_argument("--protocol", default="LME oracle, Rebar harness")
    p.add_argument("--out", default=None)

    p = sub.add_parser("all", help="static + split + scorer (no model runs)")
    p.add_argument("--data", default=None)
    p.add_argument("--out", default=None)

    args = ap.parse_args(argv)

    if args.cmd == "static":
        roots = args.root or [ROOT]
        dirs = tuple(args.dir or SERVING_DIRS)
        results = [scan_source(r, dirs) for r in roots]
        result = {"roots": results,
                  "files_scanned": sum(r["files_scanned"] for r in results),
                  "high": [h for r in results for h in r["high"]],
                  "findings": [f for r in results for f in r["findings"]]}
        print(json.dumps({"files_scanned": result["files_scanned"],
                          "high": len(result["high"]),
                          "findings": result["findings"][:20]}, indent=1))
        if args.out:
            _json_dump(result, args.out)
        return 0 if not result["high"] else 2

    if args.cmd == "split":
        import longmemeval_run as L
        cases = L.load_cases(args.data)
        result = split_audit(cases)
        print(json.dumps(result, indent=1))
        if args.out:
            _json_dump(result, args.out)
        return 0 if result["pass"] else 2

    if args.cmd == "scorer":
        result = scorer_audit()
        print(json.dumps(result, indent=1))
        if args.out:
            _json_dump(result, args.out)
        return 0 if result["pass"] else 2

    if args.cmd == "canary":
        import longmemeval_run as L
        cases = L.load_cases()
        case = next((q for q in cases if q["question_id"] == args.qid), cases[0])
        result = canary_audit(case, args.work, timeout=args.timeout)
        printable = {k: v for k, v in result.items() if k != "canary"}
        print(json.dumps(printable, indent=1))
        if args.out:
            _json_dump(result, args.out)
        return 0 if result["pass"] else 2

    if args.cmd == "variants":
        out = args.out or os.path.join(args.work, "variants.json")
        run = run_qa_bench(
            os.path.join(args.work, "run"), out,
            extra=["--sample", str(args.sample), "--seed", str(args.seed),
                   "--split", args.split, "--variant", "all"],
            log_path=os.path.join(args.work, "variants.log"))
        rows = (run["report"] or {}).get("rows") or []
        result = {"exit": run["exit"], "elapsed_s": run["elapsed_s"],
                  "tail": run["tail"], "variants": paired_variant_report(rows),
                  "report": out}
        print(json.dumps({k: result[k] for k in
                          ("exit", "elapsed_s", "variants")}, indent=1))
        _json_dump(result, os.path.join(args.work, "variants-audit.json"))
        return 0 if run["exit"] == 0 else 2

    if args.cmd == "determinism":
        out = args.out or os.path.join(args.work, "det.json")
        run = run_qa_bench(
            os.path.join(args.work, "run"), out,
            extra=["--sample", str(args.sample), "--repeat", "2"],
            log_path=os.path.join(args.work, "det.log"))
        rows = (run["report"] or {}).get("rows") or []
        runs = [[r for r in rows if int(r.get("repeat") or 0) == i]
                for i in (0, 1)]
        result = {"exit": run["exit"], "elapsed_s": run["elapsed_s"],
                  "determinism": determinism_report(runs),
                  "harness_determinism": (run["report"] or {}).get(
                      "summary", {}).get("determinism"),
                  "tail": run["tail"]}
        print(json.dumps(result, indent=1))
        _json_dump(result, os.path.join(args.work, "det-audit.json"))
        return 0 if run["exit"] == 0 else 2

    if args.cmd == "prior":
        result = prior_probe(args.sample, seed=args.seed, work=args.work)
        printable = {k: v for k, v in result.items() if k != "rows"}
        print(json.dumps(printable, indent=1))
        if args.out:
            _json_dump(result, args.out)
        return 0 if result["pass"] else 2

    if args.cmd == "judge-parity":
        result = {"prompts": judge_prompt_parity(args.official)}
        if args.rows:
            import lme_judge as J
            report = json.load(open(args.rows, encoding="utf-8"))
            rows = report.get("rows") or report
            backend = J.make_backend("api", model=args.judge_model,
                                     base_url=args.judge_base_url)
            result["agreement"] = judge_agreement(
                rows, backend, sample=args.sample)
            result["agreement"].pop("records", None)
        print(json.dumps(result, indent=1))
        if args.out:
            _json_dump(result, args.out)
        return 0 if result["prompts"]["pass"] else 2

    if args.cmd == "bfcl-parity":
        result = bfcl_parity(args.bfcl_repo, args.data, limit=args.limit,
                             work=args.work)
        printable = {k: v for k, v in result.items() if k != "rows"}
        print(json.dumps(printable, indent=1))
        if args.out:
            _json_dump(result, args.out)
        return 0 if not result["rebar_pass_official_fail"] else 2

    if args.cmd == "summarize":
        table = []
        for spec in args.run:
            name, _, path = spec.partition("=")
            report = json.load(open(path, encoding="utf-8"))
            table.append(run_row(report, name or os.path.basename(path),
                                 args.protocol))
        print_table(table)
        if args.out:
            _json_dump(table, args.out)
        return 0

    if args.cmd == "all":
        import longmemeval_run as L
        result = {"static": scan_source(ROOT),
                  "split": split_audit(L.load_cases(args.data)),
                  "scorer": scorer_audit()}
        result["pass"] = (not result["static"]["high"]
                          and result["split"]["pass"]
                          and result["scorer"]["pass"])
        print(json.dumps({"pass": result["pass"],
                          "static_high": len(result["static"]["high"]),
                          "split": result["split"],
                          "scorer_failed": [c for c in
                                            result["scorer"]["checks"]
                                            if not c["ok"]]}, indent=1))
        if args.out:
            _json_dump(result, args.out)
        return 0 if result["pass"] else 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
