#!/usr/bin/env python3
"""FastAPI code generation: rebar-code copy path, hybrid fill, raw head.

Question: which component actually generates code in REBAR, and does it work on
realistic FastAPI tasks when FastAPI itself is installed and its own tutorial
tests are the oracle?

Arms
----
``copy``    the local compatibility copy: ``skeleton.generate`` stamps a
            sibling ``docs_src`` template with a rename map derived from the two
            files' own top-level names.  No model.
``identity``  control: the template copied unchanged.  If this passed, the
            tutorial tests would not be discriminating.
``hybrid``  rebar-code's ``shapegen`` fill with the checkpoint's copy gate:
            shape discovery + slot derivation + byte-model fill + gate.
``genhead`` the same fill with ``gforce=0.0``: the byte model alone, no copy.
``copyfill`` the same fill with ``gforce=1.0``: retrieval copy only.
``mcp``     the hybrid through the real ``code_generate`` MCP tool
            (``use_model=true``), in the sibling rebar-code checkout.
``raw``     PointerCopyGenHead v2 given the FastAPI file as context - the
            contrast arm, not the codegen path.

Every generated module is graded by FastAPI's own pytest for that tutorial,
run in a FastAPI venv with ``TestClient``.  ``na`` is reported, never a pass.

Artifacts
---------
  REBAR_FASTAPI       a FastAPI checkout (docs_src + tests)
  FASTAPI_PYTHON      python of a venv with fastapi, httpx, pytest, inline_snapshot
  REBAR_CODE_HOME     the rebar-code checkout (default: sibling discovery)
  REBAR_MODEL_DIR     checkpoints and retrieval index (default /data/ornith-byte)
  REBAR_GEN_HEAD_RBCQ, REBAR_GEN_HEAD_ENCODER_RBCQ, REBAR_DECODER_SO,
  REBAR_MODERNBERT_CACHE  for the raw-head arm

Run:
  python3 bench/fastapi_codegen/run.py --arms copy,identity,hybrid,genhead,copyfill,mcp,raw
  python3 bench/fastapi_codegen/run.py --arms copy --tasks get_items
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from tasks import TASKS  # noqa: E402

DEFAULT_LIMIT_SHAPES = 3
MAX_NEW_TOKENS = 128
PYTEST_TIMEOUT = 180


# ------------------------------------------------------------------ context
def fastapi_root() -> Path | None:
    env = os.environ.get("REBAR_FASTAPI", "").strip()
    if env and (Path(env) / "docs_src").is_dir():
        return Path(env)
    return None


def fastapi_python() -> str | None:
    env = os.environ.get("FASTAPI_PYTHON", "").strip()
    if env and Path(env).exists():
        return env
    return None


def rebar_code_home() -> Path | None:
    from core_py import rebar_code_client as rc
    home = rc.rebar_code_home()
    return Path(home) if home else None


def model_dir() -> Path:
    return Path(os.environ.get("REBAR_MODEL_DIR", "/data/ornith-byte"))


# --------------------------------------------------------------- test tree
class FastApiTree:
    """One disposable copy of a FastAPI checkout used as the test oracle."""

    def __init__(self, fastapi: Path, py: str) -> None:
        self.fastapi = fastapi
        self.py = py
        self.dir = Path(tempfile.mkdtemp(prefix="fa_codegen_tree_",
                                        dir=os.environ.get("TMPDIR") or "/var/tmp"))
        shutil.copytree(fastapi / "docs_src", self.dir / "docs_src")
        os.symlink(fastapi / "tests", self.dir / "tests")
        for name in ("conftest.py", "pyproject.toml"):
            src = fastapi / name
            if src.is_file():
                shutil.copy2(src, self.dir / name)

    def close(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, rel: str, code: str) -> None:
        path = self.dir / "docs_src" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")

    def run_test(self, rel: str) -> dict:
        """Run the FastAPI tutorial test that covers docs_src/rel."""
        p = Path(rel)
        test_rel = Path("tests") / "test_tutorial" / ("test_" + p.parent.name) \
            / ("test_" + p.name)
        if not (self.dir / test_rel).exists():
            return {"status": "na", "detail": "no upstream test at %s" % test_rel}
        env = dict(os.environ, PYTHONPATH=str(self.dir),
                   PYTHONDONTWRITEBYTECODE="1")
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [self.py, "-m", "pytest", str(test_rel), "-q", "-c", "/dev/null",
                 "-W", "ignore", "-p", "no:cacheprovider"],
                cwd=self.dir, env=env, capture_output=True, text=True,
                timeout=PYTEST_TIMEOUT)
        except subprocess.TimeoutExpired:
            return {"status": "fail", "detail": "pytest timeout",
                    "seconds": round(time.perf_counter() - t0, 2)}
        tail = (proc.stdout or proc.stderr or "").strip().splitlines()
        return {
            "status": "pass" if proc.returncode == 0 else "fail",
            "detail": tail[-1][:300] if tail else "exit %d" % proc.returncode,
            "seconds": round(time.perf_counter() - t0, 2),
        }


# --------------------------------------------------------------- task helpers
def top_names(src: str) -> list[str]:
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return []
    return [n.name for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]


def _segments(name: str) -> list[str]:
    import re
    return [x.lower() for x in re.findall(
        r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*|[a-z0-9]+", name)]


def pick_template(directory: Path, target: Path) -> tuple[Path, dict] | None:
    """Best sibling template and the rename map its names imply.

    Deterministic rule: maximise shared top-level names minus the size gap,
    require every differing name to be pairable (same trailing segment), and
    break ties alphabetically.  The map is derived from the files, not typed by
    hand.
    """
    t_src = target.read_text(encoding="utf-8", errors="replace")
    t_names = top_names(t_src)
    best = None
    for cand in sorted(directory.glob("*.py")):
        if cand == target or cand.name == "__init__.py":
            continue
        c_src = cand.read_text(encoding="utf-8", errors="replace")
        c_names = top_names(c_src)
        common = len(set(c_names) & set(t_names))
        c_only = [n for n in c_names if n not in set(t_names)]
        t_only = [n for n in t_names if n not in set(c_names)]
        if not common:
            continue
        pairable = bool(c_only) and len(c_only) == len(t_only)
        compatible = bool(pairable) and all(
            _segments(a)[-1:] == _segments(b)[-1:]
            for a, b in zip(c_only, t_only))
        score = common - abs(len(c_names) - len(t_names))
        struct_eq = 0
        try:
            from tool_system import rebar_code as _rc
            struct_eq = 1 if (_rc.shape_fp(c_src, ".py")
                              == _rc.shape_fp(t_src, ".py")) else 0
        except Exception:  # a shape fingerprint is a preference, not a gate
            pass
        # Rank: a real rename adaptation first, then a name-pairable one,
        # then a plain copy of the closest sibling (recorded as renames={});
        # within a class, prefer the sibling that is structurally identical.
        key = (2 if compatible else (1 if pairable else 0), struct_eq,
               score, cand.name)
        if best is None or key > best[0]:
            best = (key, cand,
                    dict(zip(c_only, t_only)) if pairable else {}, compatible)
    return (best[1], best[2], best[3]) if best else None


def archive_files(directory: Path) -> list[str]:
    return sorted(str(p) for p in directory.rglob("*") if p.is_file())


def task_targets(task: dict, fastapi: Path) -> tuple[Path, Path]:
    target = fastapi / "docs_src" / task["target"]
    return target.parent, target


# ------------------------------------------------------------------ copy arm
def run_copy(tasks, fastapi, tree, identity=False):
    from tool_system import skeleton

    rows = []
    for task in tasks:
        directory, target = task_targets(task, fastapi)
        pair = pick_template(directory, target)
        if pair is None:
            rows.append({"task": task["id"], "status": "na",
                         "detail": "no pairable sibling template"})
            continue
        template, renames, compatible = pair
        seconds = 0.0
        if identity:
            code = template.read_text(encoding="utf-8")
            command = "(identity control)"
            status = "done"
        else:
            clause = ""
            if renames:
                clause = " renaming " + " and ".join(
                    "%s to %s" % (a, b) for a, b in renames.items())
            command = "generate %s from %s%s" % (
                target.stem, template.name, clause)
            t0 = time.perf_counter()
            resp = skeleton.generate(archive_files(directory), command)
            seconds = round(time.perf_counter() - t0, 3)
            status = (resp or {}).get("status")
            code = (resp or {}).get("code") or ""
        parse = False
        try:
            ast.parse(code)
            parse = True
        except (SyntaxError, ValueError):
            pass
        tree.write(task["target"], code)
        test = tree.run_test(task["target"]) if parse else {
            "status": "fail", "detail": "generated module does not parse"}
        rows.append({
            "task": task["id"], "family": task["family"],
            "template": template.name, "renames": renames,
            "compatible": compatible,
            "command": command, "status": status,
            "parse": parse, "test": test["status"],
            "detail": test.get("detail", ""),
            "seconds": seconds,
        })
    return rows


# ----------------------------------------------------------------- model arms
class LocalModel:
    """shapegen fill in-process, with the copy-gate force as the ablation."""

    def __init__(self, home: Path) -> None:
        os.environ.setdefault("REBAR_HOME", str(ROOT))
        for p in (str(home / "codegen"), str(home / "model"), str(home)):
            if p not in sys.path:
                sys.path.insert(0, p)
        import codeinspect
        self.t0 = time.perf_counter()
        self.session = codeinspect._model_session("", "", "", "cpu")
        self.load_seconds = round(time.perf_counter() - self.t0, 2)
        self.fill_seconds = []

    def fill(self, shape, slots, gforce):
        import shapegen
        import slot_editor

        fills = []
        for slot in slots:
            prompt = shapegen.condition(shape, slot, fills)
            g = slot.gforce if gforce == "slot" else gforce
            t0 = time.perf_counter()
            got = slot_editor.gen_span(
                self.session["model"], self.session["gate"], self.session["emb"],
                self.session["index"], prompt.encode("utf-8"), stop=b"\n",
                maxlen=slot.maxlen, gforce=g)
            self.fill_seconds.append(time.perf_counter() - t0)
            fills.append((slot, got.decode("utf-8", "replace").rstrip("\n").strip()))
        return fills


def _splice(source: str, shape, assembled: str) -> str:
    lines = source.splitlines(keepends=True)
    start = sum(len(line) for line in lines[:shape.first_line])
    end = start + sum(len(line) for line in shape.lines)
    return source[:start] + assembled + source[end:]


def run_local_model(tasks, fastapi, tree, gforce_mode, limit_shapes):
    home = rebar_code_home()
    if home is None:
        return [{"task": t["id"], "status": "na",
                 "detail": "no rebar-code checkout"} for t in tasks]
    model = LocalModel(home)
    import shapegen
    gforce = {"hybrid": "slot", "genhead": 0.0, "copyfill": 1.0}[gforce_mode]
    rows = []
    for task in tasks:
        _directory, target = task_targets(task, fastapi)
        source = target.read_text(encoding="utf-8", errors="replace")
        shapes, _skipped = shapegen.discover([str(target)])
        eligible = [s for s in shapes if 1 <= len(s.nodes) <= 12][:limit_shapes]
        code = source
        shape_rows = []
        for shape in sorted(eligible, key=lambda s: s.first_line, reverse=True):
            slots = shapegen.slots_for(shape)
            try:
                fills = model.fill(shape, slots, gforce)
            except Exception as exc:  # noqa: BLE001 - a fill crash is a result
                shape_rows.append({"shape": shape.qualname,
                                   "status": "error",
                                   "detail": "%s: %s" % (type(exc).__name__, exc)})
                continue
            assembled = shapegen.assemble(shape, fills)
            gates = shapegen.grade(shape.source, assembled)
            code = _splice(code, shape, assembled)
            shape_rows.append({
                "shape": shape.qualname, "slots": len(slots),
                "empty": sum(1 for _s, text in fills if not text),
                "unchanged": sum(1 for s, text in fills if text == s.text),
                "gates": gates,
                "fills": [{"slot": s.text, "gen": text} for s, text in fills],
            })
        parse = False
        try:
            ast.parse(code)
            parse = True
        except (SyntaxError, ValueError):
            pass
        tree.write(task["target"], code)
        test = tree.run_test(task["target"]) if parse else {
            "status": "fail", "detail": "assembled module does not parse"}
        rows.append({
            "task": task["id"], "family": task["family"], "mode": gforce_mode,
            "shapes": shape_rows, "parse": parse, "changed": code != source,
            "test": test["status"], "detail": test.get("detail", ""),
        })
    return rows


# ------------------------------------------------------------------- MCP arm
def run_mcp(tasks, fastapi, tree, limit_shapes):
    from core_py import rebar_code_client as rc

    home = rebar_code_home()
    if home is None:
        return [{"task": t["id"], "status": "na",
                 "detail": "no rebar-code checkout"} for t in tasks]
    for p in (str(home / "codegen"), str(home / "model"), str(home)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import shapegen
    client = rc.client()
    rows = []
    for task in tasks:
        _directory, target = task_targets(task, fastapi)
        source = target.read_text(encoding="utf-8", errors="replace")
        local = {s.qualname: s for s in shapegen.discover([str(target)])[0]}
        t0 = time.perf_counter()
        try:
            out = client.call("code_generate", {
                "target": str(target), "limit": limit_shapes,
                "use_model": True, "dev": "cpu"})
        except Exception as exc:  # noqa: BLE001 - a server failure is a result
            rows.append({"task": task["id"], "status": "error",
                         "detail": "%s: %s" % (type(exc).__name__, exc)})
            continue
        seconds = round(time.perf_counter() - t0, 2)
        code = source
        shape_rows = []
        for sh in out.get("shapes") or []:
            summary = sh.get("shape") or {}
            shape = local.get(summary.get("qualname"))
            assembled = sh.get("assembled")
            if shape is None or assembled is None:
                shape_rows.append({"shape": summary.get("qualname"),
                                   "status": "unmatched"})
                continue
            code = _splice(code, shape, assembled)
            shape_rows.append({
                "shape": shape.qualname, "slots": len(sh.get("slots") or []),
                "empty": sum(1 for f in sh.get("fills") or [] if not f.get("gen")),
                "unchanged": sum(1 for f in sh.get("fills") or [] if f.get("same")),
                "gates": sh.get("gates"),
            })
        parse = False
        try:
            ast.parse(code)
            parse = True
        except (SyntaxError, ValueError):
            pass
        tree.write(task["target"], code)
        test = tree.run_test(task["target"]) if parse else {
            "status": "fail", "detail": "assembled module does not parse"}
        rows.append({
            "task": task["id"], "family": task["family"], "status": "done",
            "model": out.get("model"), "stats": out.get("stats"),
            "shapes": shape_rows, "parse": parse, "changed": code != source,
            "test": test["status"], "detail": test.get("detail", ""),
            "seconds": seconds,
        })
    return rows


# --------------------------------------------------------------- raw head arm
def extract_python(text: str) -> str | None:
    """Fenced block, else a code-like whole text or line suffix that parses."""
    import re
    fenced = re.findall(r"```[A-Za-z0-9_+.\-]*\n?(.*?)```", text, re.S)
    codeish = re.compile(
        r"(?:^|\n)\s*(?:def\s+\w+\s*\(|class\s+\w+|import\s+\w+|"
        r"from\s+\w+\s+import|\w+\s*=|return\b|print\()", re.M)
    cands = list(fenced)
    lines = text.splitlines()
    for i in range(len(lines)):
        cand = "\n".join(lines[i:])
        if codeish.search(cand):
            cands.append(cand)
    for cand in cands:
        try:
            ast.parse(cand)
            return cand
        except (SyntaxError, ValueError):
            continue
    return None


def run_raw_head(tasks, fastapi, tree, max_new):
    from organ.pointer_copy_runtime import _RUNTIME

    os.environ["REBAR_GEN_HEAD_BACKEND"] = "rust"
    if not _RUNTIME.ensure_loaded():
        return [{"task": t["id"], "status": "na",
                 "detail": "pointer-copy artifacts unavailable"} for t in tasks]
    rows = []
    for task in tasks:
        _directory, target = task_targets(task, fastapi)
        context = target.read_text(encoding="utf-8", errors="replace")
        prompt = ("Repository context - file %s:\n```python\n%s```\n"
                  "Task: add a FastAPI GET endpoint to this module."
                  % (task["target"], context[:1400]))
        t0 = time.perf_counter()
        try:
            text = _RUNTIME._realize_rust(prompt, max_new) or ""
        except Exception as exc:  # noqa: BLE001
            rows.append({"task": task["id"], "status": "error",
                         "detail": "%s: %s" % (type(exc).__name__, exc)})
            continue
        seconds = round(time.perf_counter() - t0, 2)
        code = extract_python(text)
        parse = code is not None
        if parse:
            tree.write(task["target"], code)
            test = tree.run_test(task["target"])
        else:
            test = {"status": "fail", "detail": "no parseable Python in output"}
        rows.append({
            "task": task["id"], "family": task["family"], "status": "done",
            "output": text, "output_tokens": len(_RUNTIME._rust["tokenizer"]._tok.encode(text).ids) if text else 0,
            "parse": parse, "test": test["status"],
            "detail": test.get("detail", ""), "seconds": seconds,
        })
    return rows


# ------------------------------------------------------------- hot-path profile
def profile_hotpath(fastapi, limit_steps=16):
    """Where a hybrid slot fill spends its time: model, retrieval, gate."""
    home = rebar_code_home()
    if home is None:
        return {"status": "na", "detail": "no rebar-code checkout"}
    model = LocalModel(home)
    import shapegen
    import slot_editor
    target = fastapi / "docs_src" / "query_params/tutorial003.py"
    shapes = [s for s in shapegen.discover([str(target)])[0] if s.nodes]
    if not shapes:
        return {"status": "na", "detail": "no shape"}
    shape = shapes[0]
    slots = shapegen.slots_for(shape)
    if not slots:
        return {"status": "na", "detail": "no slot"}
    slot = slots[0]
    prompt = shapegen.condition(shape, slot, [])
    session = model.session
    import torch
    import torch.nn.functional as F
    from obindex import key_hashes

    seq = torch.tensor(list(prompt.encode("utf-8")[-976:]), dtype=torch.long)[None]
    times = {"model": [], "retrieve": [], "gate": [], "argmax": []}
    hits, special = [], 0
    gate_values, special_nb, base_space = [], 0, 0
    for _ in range(limit_steps):
        t0 = time.perf_counter()
        with torch.no_grad():
            lg, _ = session["model"](seq, ids_cpu=seq.cpu(), persistent_index=None)
        times["model"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        lp = F.log_softmax(lg[0, -1].float(), dim=-1)
        key = key_hashes(seq, session["index"].k)[0, -1]
        ctx = seq[0, -(session["index"].k + session["index"].ctx): -session["index"].k]
        nb, hit, _sim = session["index"].retrieve(key[None], ctx[None])
        hits.append(float(hit[0]))
        times["retrieve"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        g = float(session["gate"](lp[None], session["emb"][int(nb[0])][None],
                                 torch.tensor([[float(hit[0])]]))[0, 0])
        gate_values.append(g)
        special_nb += 1 if int(nb[0]) >= 256 else 0
        base_space += 1 if int(lp[0].argmax()) == 32 else 0
        times["gate"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        p = torch.softmax(lg[0, -1].float(), dim=-1)
        g_eff = min(max(g * float(hit[0]), 0.0), 0.999)
        p[int(nb[0])] += g_eff
        nxt = int(p.argmax())
        special += 1 if nxt >= 256 else 0
        times["argmax"].append(time.perf_counter() - t0)
        seq = torch.cat([seq, torch.tensor([[nxt]])], dim=1)

    def ms(key):
        vals = [v * 1000 for v in times[key]]
        return {"mean_ms": round(statistics.fmean(vals), 2),
                "p50_ms": round(statistics.median(vals), 2),
                "share_pct": round(100 * sum(vals) / sum(
                    sum(v) * 1000 for v in times.values()), 1)}

    return {"status": "done", "steps": limit_steps,
            "components": {k: ms(k) for k in times},
            "retrieval_hit_mean": round(statistics.fmean(hits), 4),
            "retrieval_hit_min": round(min(hits), 4),
            "retrieval_hit_max": round(max(hits), 4),
            "special_token_argmax": special,
            "gate_mean": round(statistics.fmean(gate_values), 4),
            "retrieved_special_symbols": special_nb,
            "base_top_is_space": base_space,
            "note": "per decode step of one slot fill; CPU, dev=cpu"}


# --------------------------------------------------------------------- report
def summarize(rows, arm):
    measured = [r for r in rows if r.get("status") not in ("na", "error")]
    if arm in ("copy", "identity"):
        return {"n": len(rows), "measured": len(measured),
                "parse": sum(1 for r in measured if r.get("parse")),
                "test_pass": sum(1 for r in measured if r.get("test") == "pass"),
                "na": sum(1 for r in rows if r.get("status") == "na")}
    out = {"n": len(rows), "measured": len(measured),
           "parse": sum(1 for r in measured if r.get("parse")),
           "test_pass": sum(1 for r in measured if r.get("test") == "pass"),
           # A crashed or no-op fill leaves the original file, whose own test
           # passes.  That is not a codegen pass, so count it separately.
           "test_pass_changed": sum(
               1 for r in measured
               if r.get("test") == "pass" and r.get("changed", True)),
           "test_pass_trivial": sum(
               1 for r in measured
               if r.get("test") == "pass" and not r.get("changed", True))}
    shapes = [s for r in measured for s in r.get("shapes") or []
              if s.get("gates") is not None]
    out["shapes"] = len(shapes)
    out["shape_parse"] = sum(1 for s in shapes if s["gates"].get("parse"))
    out["shape_structure"] = sum(1 for s in shapes if s["gates"].get("structure"))
    out["slots"] = sum(s.get("slots", 0) for s in shapes)
    out["empty"] = sum(s.get("empty", 0) for s in shapes)
    out["unchanged"] = sum(s.get("unchanged", 0) for s in shapes)
    out["shape_errors"] = sum(1 for r in measured for s in r.get("shapes") or []
                              if s.get("status") == "error")
    lat = [r["seconds"] for r in measured if r.get("seconds") is not None]
    if lat:
        out["seconds_mean"] = round(statistics.fmean(lat), 2)
        out["seconds_total"] = round(sum(lat), 2)
    return out


def markdown(results):
    lines = ["# FastAPI code generation through rebar-code", "",
             "Date: %s" % results["meta"]["date"], "",
             "FastAPI checkout: `%s`" % results["meta"]["fastapi"],
             "FastAPI venv: `%s`" % results["meta"]["fastapi_python"],
             "rebar-code: `%s`" % results["meta"]["rebar_code"],
             "Model dir: `%s`" % results["meta"]["model_dir"], "",
             "| arm | n | measured | file parse | FastAPI test pass | shapes | shape parse | structure | slots | empty | unchanged | s mean |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, res in results["arms"].items():
        s = res["summary"]
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                     % (arm, s.get("n", "-"), s.get("measured", "-"),
                        s.get("parse", "-"), s.get("test_pass", "-"),
                        s.get("shapes", "-"), s.get("shape_parse", "-"),
                        s.get("shape_structure", "-"), s.get("slots", "-"),
                        s.get("empty", "-"), s.get("unchanged", "-"),
                        s.get("seconds_mean", "-")))
    if results.get("hotpath"):
        hp = results["hotpath"]
        lines += ["", "## Hot path (per decode step, CPU)", ""]
        if hp.get("status") == "done":
            lines.append("| component | mean ms | p50 ms | share |")
            lines.append("|---|---:|---:|---:|")
            for name, comp in hp["components"].items():
                lines.append("| %s | %.2f | %.2f | %.1f%% |"
                             % (name, comp["mean_ms"], comp["p50_ms"],
                                comp["share_pct"]))
        else:
            lines.append("- na: %s" % hp.get("detail"))
    lines += ["", "## Task rows", ""]
    for arm, res in results["arms"].items():
        lines.append("### %s" % arm)
        lines.append("")
        for row in res["rows"]:
            lines.append("- `%s` test=%s %s" % (
                row.get("task"), row.get("test", row.get("status")),
                (row.get("detail") or "")[:160]))
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="copy,identity,hybrid,genhead,copyfill,mcp,raw",
                    help="comma-separated subset of copy,identity,hybrid,genhead,"
                         "copyfill,mcp,raw,hotpath")
    ap.add_argument("--tasks", default="", help="comma-separated task ids")
    ap.add_argument("--limit-shapes", type=int, default=DEFAULT_LIMIT_SHAPES)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--json", default=str(HERE / "results" / "fastapi_codegen.json"))
    ap.add_argument("--md", default=str(HERE / "results" / "RESULTS.md"))
    ap.add_argument("--check-oracle", action="store_true",
                    help="run each task's upstream FastAPI test on the "
                         "untouched file and exit non-zero if any fails")
    ap.add_argument("--append", action="store_true",
                    help="merge these arms into an existing --json file instead of "
                         "replacing it")
    args = ap.parse_args(argv)

    fastapi = fastapi_root()
    if fastapi is None:
        print("SKIP: set REBAR_FASTAPI to a FastAPI checkout with docs_src",
              file=sys.stderr)
        return 2
    py = fastapi_python()
    if py is None:
        print("SKIP: set FASTAPI_PYTHON to a venv python with fastapi, httpx, "
              "pytest and inline_snapshot", file=sys.stderr)
        return 2
    arms = [a for a in args.arms.split(",") if a]
    wanted = set(args.tasks.split(",")) if args.tasks else None
    tasks = [t for t in TASKS if not wanted or t["id"] in wanted]

    tree = FastApiTree(fastapi, py)
    if args.check_oracle:
        bad = 0
        try:
            for task in tasks:
                _directory, target = task_targets(task, fastapi)
                tree.write(task["target"], target.read_text(encoding="utf-8"))
                out = tree.run_test(task["target"])
                ok = out.get("status") == "pass"
                bad += 0 if ok else 1
                print("%-22s %-4s %s" % (task["id"], "PASS" if ok else "FAIL",
                                        out.get("detail", "")))
        finally:
            tree.close()
        print("\n%d/%d upstream tests pass on the untouched corpus"
              % (len(tasks) - bad, len(tasks)))
        return 1 if bad else 0
    results = {
        "meta": {
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "fastapi": str(fastapi),
            "fastapi_python": py,
            "rebar_code": str(rebar_code_home()),
            "model_dir": str(model_dir()),
            "tasks": [t["id"] for t in tasks],
            "limit_shapes": args.limit_shapes,
            "python": sys.version.split()[0],
        },
        "arms": {},
    }
    try:
        for arm in arms:
            t0 = time.perf_counter()
            if arm in ("copy", "identity"):
                rows = run_copy(tasks, fastapi, tree, identity=(arm == "identity"))
            elif arm in ("hybrid", "genhead", "copyfill"):
                rows = run_local_model(tasks, fastapi, tree, arm, args.limit_shapes)
            elif arm == "mcp":
                rows = run_mcp(tasks, fastapi, tree, args.limit_shapes)
            elif arm == "raw":
                rows = run_raw_head(tasks, fastapi, tree, args.max_new_tokens)
            elif arm == "hotpath":
                results["hotpath"] = profile_hotpath(fastapi)
                continue
            else:
                raise SystemExit("unknown arm %r" % arm)
            results["arms"][arm] = {
                "summary": summarize(rows, arm), "rows": rows,
                "seconds": round(time.perf_counter() - t0, 2),
            }
            print("%-10s %s" % (arm, json.dumps(results["arms"][arm]["summary"])),
                  flush=True)
    finally:
        tree.close()

    if args.append and Path(args.json).is_file():
        previous = json.loads(Path(args.json).read_text(encoding="utf-8"))
        previous["meta"].update(results["meta"])
        previous["arms"].update(results["arms"])
        if results.get("hotpath"):
            previous["hotpath"] = results["hotpath"]
        results = previous
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    Path(args.md).write_text(markdown(results), encoding="utf-8")
    print("wrote %s\nwrote %s" % (args.json, args.md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
