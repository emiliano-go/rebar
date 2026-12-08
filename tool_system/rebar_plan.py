# rebar_plan.py - the reasoning layer, done honestly.
#
# "The model thinks in pseudocode and writes in code": a plan is a block
# of component declarations (pseudocode). Each line resolves DETERMIN-
# ISCALLY through the existing organs - generate, scaffold, assemble,
# hunt, tests - or is recorded as UNRESOLVED with the organ's reason;
# nothing is ever guessed. The header carries the app-wide rename map
# that merges into every rename-aware line, so a plan's components stay
# coherent with one shared vocabulary. The plan score (resolved
# fraction) is a verifiable reward: candidate plans can be ranked by
# compiling them, without any understanding.
#
# plan <name> [renaming a to b and c to d] [everywhere]
#   scaffold api from docs_src/bigger_applications
#   generate tag_router from routers/items.py renaming items to tags
#   assemble helpers.py from util_a.py and util_b.py
#   write tests for shapes.py
#   hunt bugs in server.py against /venv/site-packages
# end

import os
import re

import skeleton

PLAN_RE = re.compile(r"(?im)^[ \t]*plan\s+([A-Za-z_][\w-]*)\s*([^\n]*)$")
END_RE = re.compile(r"^[ \t]*end[ \t]*$", re.I | re.M)
# 'issue: <text>' lines are metadata, not steps: the issue the plan is
# supposed to solve, injected as verification evidence (keyword cover-
# age of the compiled artifacts - necessary, never sufficient)
ISSUE_RE = re.compile(r"^issue\s*:\s*(.+)$", re.I)
STOP = {"the", "a", "an", "to", "for", "all", "and", "with", "of", "in",
        "on", "it", "its", "that", "this", "is", "are", "be", "when",
        "should", "must", "please", "add", "new", "our", "my", "me",
        "use", "using", "into", "per", "from", "want", "needs", "end"}
# commands whose vocabulary includes a renaming clause; only these get
# the header's shared map merged in (hunt/tests lines pass through as-is)
RENAMERS = ("generate ", "scaffold ", "assemble ")
MAX_STEPS = 25


def plan_name(text):
    """The plan's name, or None when the text is not a plan header."""
    m = PLAN_RE.search(text)
    return m.group(1) if m else None


def _fit(issues, files, prov=None):
    """Deterministic semantic-fit evidence: which of the issue's con-
    cept keywords appear in the compiled artifacts, PLUS the steps'
    pre-rename template sources (provenance) - a rename can no longer
    hide a concept the template carried (center->banner must not make
    'center' vanish from the evidence). Coverage is NECESSARY, never
    sufficient - an artifact can mention every keyword and still be
    wired wrong (attachment semantics need tests). Plural folding
    only; no stemming, no synonyms, nothing inferred."""
    words = set()
    for t in issues:
        for m in re.finditer(r"[a-z][a-z0-9_]+", t.lower()):
            w = m.group(0)
            if w not in STOP:
                words.add(w)
    if not words or not files:
        return None
    blob = "\n".join(list(files.values()) + list(prov or [])).lower()
    per, missing = {}, []
    for w in sorted(words):
        ok = (w in blob or w.rstrip("s") in blob or (w + "s") in blob)
        per[w] = ok
        if not ok:
            missing.append(w)
    coverage = round((len(words) - len(missing)) / len(words), 3)
    return {"issue": " | ".join(issues), "keywords": per,
            "missing": missing, "coverage": coverage,
            "flagged": coverage < 0.6}


def _merged_cmd(line, h_seg, h_vals, h_every):
    """Deterministic header merge: pairs the line does not already name
    are appended to its clause; the line's own pairs always win."""
    seg_l = skeleton.parse_renames(line)
    vals_l = skeleton.parse_values(line)
    extra = ["%s to %s" % (k, v) for k, v in h_seg.items() if k not in seg_l]
    extra += ["%s to %s" % (k, v) for k, v in h_vals.items()
              if k not in vals_l and k not in seg_l]
    cmd = line
    if extra:
        joiner = " renaming " if " renaming " not in line.lower() else " and "
        cmd = line + joiner + " and ".join(extra)
    if h_every and not skeleton.EVERYWHERE_RE.search(line):
        cmd += " everywhere"
    return cmd


def _produced(r):
    """Files a step response carried, as {out_path: code}."""
    out = {}
    if isinstance(r.get("output"), dict):
        out.update(r["output"])
    if r.get("code") is not None and (r.get("new_name") or r.get("out")):
        name = r.get("new_name") or r["out"]
        out.setdefault(name, r["code"])
    return out


def _info(r):
    """A short deterministic digest of a step, per organ."""
    keys = ("tokens_renamed", "total_lines", "validated_ok", "validated_bad",
            "blocks", "imports_in_sources", "imports_emitted", "smoke_added",
            "smoke_skipped", "binaries", "lines")
    info = {k: r[k] for k in keys if k in r}
    if r.get("tool") == "hunt":
        info["flags"] = len(r.get("flags") or [])
    if isinstance(r.get("gate"), dict):
        info["gate"] = {k: r["gate"][k] for k in ("passed", "failed", "error",
                                                 "tests")
                        if k in r["gate"]}
    return info


def is_plan(text):
    """Gate for the controller: a plan header is ours when it ends with
    an 'end' line or speaks plan vocabulary ('renaming'). Plain
    sentences starting with 'plan' fall through to other organs."""
    m = PLAN_RE.search(text)
    if not m:
        return False
    if END_RE.search(text):
        return True
    return "renaming" in (m.group(2) or "").lower()


def compile_plan(text, dispatch, chain=None):
    """Compile a plan block: parse the header (name + shared renames),
    then run every body line through dispatch and aggregate the files.
    Steps that abstain are UNRESOLVED - reported with the organ's
    reason, never retried or guessed. When a chain is provided, every
    accepted step output is handed to it (written to the scratch store
    and injected into the archive) so LATER steps can address it -
    multi-step composition without new organs. 'issue:' lines are
    metadata: after compilation they become fit evidence (keyword
    coverage of the artifacts, flagged when low)."""
    header = None
    body = []
    issues = []
    ended = False
    for ln in text.splitlines():
        if header is None:
            m = PLAN_RE.match(ln)
            if m:
                header = (m.group(1), m.group(2) or "")
            continue
        if END_RE.match(ln):
            ended = True
            break
        s = ln.strip()
        if s and not s.startswith("#"):
            im = ISSUE_RE.match(s)
            if im:
                issues.append(im.group(1))
            else:
                body.append(s)
    if header is None:
        return None
    name, rest = header
    # a malformed plan is not a phrasing the organ failed to catch: the text
    # WAS understood as a plan and failed validation, so the reason says that
    # ("bad_structure") instead of "no_tool". The intent decoder repairs
    # phrasing, and its fire-set deliberately excludes this one - repairing an
    # empty plan into a spend query answers a question nobody asked.
    if not ended:
        return {"status": "abstain", "reason": "bad_structure",
                "detail": "plan '%s' has no 'end' line" % name}
    if not body:
        return {"status": "abstain", "reason": "bad_structure",
                "detail": "empty plan - add component lines before 'end'"}
    if len(body) > MAX_STEPS:
        return {"status": "abstain", "reason": "bad_structure",
                "detail": "plan exceeds %d component lines" % MAX_STEPS}
    h_seg = skeleton.parse_renames(rest)
    h_vals = skeleton.parse_values(rest)
    h_every = bool(skeleton.EVERYWHERE_RE.search(rest))
    steps, files, b64, prov = [], {}, {}, []
    conflicts, unresolved = [], []
    chained_steps = 0
    for line in body:
        if PLAN_RE.search(line):
            steps.append({"line": line, "status": "unresolved",
                          "detail": "plans cannot nest"})
            unresolved.append(line)
            continue
        low = line.lower()
        cmd = _merged_cmd(line, h_seg, h_vals, h_every) \
            if any(low.startswith(v) for v in RENAMERS) else line
        r = dispatch(cmd)
        if not isinstance(r, dict):
            steps.append({"line": line, "status": "unresolved",
                          "detail": "no organ answered"})
            unresolved.append(line)
            continue
        if r.get("status") == "done":
            if isinstance(r.get("tpl_src"), str):
                prov.append(r["tpl_src"])
            produced = _produced(r)
            step_files = []
            for k, v in produced.items():
                if k in files:
                    conflicts.append({"file": k, "line": line})
                else:
                    files[k] = v
                    step_files.append(k)
            b64_files = []
            for k, v in (r.get("output_b64") or {}).items():
                if k in b64:
                    conflicts.append({"file": k, "line": line,
                                      "binary": True})
                else:
                    b64[k] = v
                    b64_files.append(k)
            chained = False
            if chain is not None:
                if any(os.path.basename(p) in line for p in chain.paths):
                    chained = True
                    chained_steps += 1
                if step_files or b64_files:
                    chain.add({k: produced[k] for k in step_files},
                              {k: (r.get("output_b64") or {})[k]
                               for k in b64_files})
            step_rec = {"line": line, "status": "done",
                        "tool": r.get("tool"), "files": step_files,
                        "info": _info(r)}
            if chained:
                step_rec["chained"] = True
            steps.append(step_rec)
        else:
            reason = r.get("detail") or r.get("reason") or "refused"
            steps.append({"line": line, "status": "unresolved",
                          "detail": reason})
            unresolved.append(line)
    resolved = sum(1 for s in steps if s["status"] == "done")
    score = {"steps": len(steps), "resolved": resolved,
             "unresolved": len(unresolved),
             "fraction": round(resolved / len(steps), 3) if steps else 0.0,
             "files": len(files) + len(b64),
             "lines": sum(v.count("\n") + 1 for v in files.values())}
    fit = _fit(issues, files, prov) if issues else None
    resp = {"status": "done", "tool": "plan", "action": "plan",
            "name": name, "renames": h_seg, "values": h_vals,
            "everywhere": h_every, "steps": steps, "unresolved": unresolved,
            "files": files, "files_b64": b64, "conflicts": conflicts,
            "score": score, "chained": chained_steps,
            "fit": fit}
    if chain is not None and chain.paths:
        resp["scratch"] = chain.dir
    resp["note"] = (
        "the plan is the reasoning: each line resolved deterministically "
        "against the archive or was refused as UNRESOLVED - unresolved "
        "lines are never guessed. Plan score (resolved fraction) is a "
        "verifiable reward: candidate plans can be ranked by compiling "
        "them.")
    if chained_steps:
        resp["note"] += (" %d step(s) consumed an earlier step's "
                         "artifact - chained outputs live under the "
                         "plan's scratch store and are removed from the "
                         "archive after compilation." % chained_steps)
    if fit:
        resp["note"] += (
            " Fit evidence: keyword coverage is NECESSARY, never "
            "sufficient - artifacts mentioning every keyword can still "
            "be wired wrong; attachment semantics need tests.")
    return resp
