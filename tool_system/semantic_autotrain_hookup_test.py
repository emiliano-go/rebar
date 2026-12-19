#!/usr/bin/env python3
"""Gate suite for the opt-in auto-retrain hook on tool registration.

Pins the contract of the REBAR_SEMANTIC_AUTOROUTE=1 wiring:

- flag off: ToolCtl construction and register/unregister never import
  organ.semantic_autotrain or torch and never spawn the trainer;
- flag on: a successful register_tool / unregister_tool schedules a background
  update with the live tools and the artifact path honoring
  REBAR_SEMANTIC_HEAD; the registry response is byte-for-byte the same as with
  the flag off; a failing/denied/injected registration never schedules;
- ToolCtl.__init__ schedules only when the artifact's registry digest is stale;
- an end-to-end scheduled retrain swaps the temp artifact, the running process
  picks up the new head without a manual reset_cache, and the default
  organ/semantic_head.npz is never touched.

Run from the repo root:
    .venv/bin/python tool_system/semantic_autotrain_hookup_test.py
"""
import contextlib
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

ART = os.path.join(ROOT, "organ", "semantic_head.npz")
CKPT = os.path.join(ROOT, "models", "rebar-intent-v3d.pt")
FEATURES = os.path.join(ROOT, "research", "jepa", "pilot", "features_v3.npz")
REGISTRY = os.path.join(ROOT, "tool_system", "rebartools", "tools_registry.json")

FAILS = []
SKIPPED = []


def gate(name, ok, detail=None):
    if ok:
        print("-OK %s" % name)
    else:
        FAILS.append(name)
        print("-FAILED %s%s" % (name, "" if detail is None else ": %r" % (detail,)))


def skip(name, why):
    SKIPPED.append(name)
    print("-SKIP %s: %s" % (name, why))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _artifact_classes(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        classes = [str(c) for c in z["classes"].tolist()]
        raw = z["meta"]
        if getattr(raw, "shape", None) == ():
            raw = raw.item()
        meta = json.loads(str(raw))
    return classes, meta


def _inject_registry_digest(src_artifact, dst_artifact, digest):
    import numpy as np

    with np.load(src_artifact, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    raw = arrays["meta"]
    if getattr(raw, "shape", None) == ():
        raw = raw.item()
    meta = json.loads(str(raw))
    meta["registry_digest"] = digest
    arrays["meta"] = np.array(json.dumps(meta, sort_keys=True))
    with open(dst_artifact, "wb") as fh:
        np.savez(fh, **arrays)


def _base_tools(at, artifact_path=ART):
    """The artifact's covered tools with actions restricted to its classes."""
    classes, _meta = _artifact_classes(artifact_path)
    classes = set(classes)
    full = at.load_tools(REGISTRY)
    covered = sorted({c.split(":", 1)[0] for c in classes if c != "none:none"})
    out = {}
    for name in covered:
        spec = copy.deepcopy(full.get(name) or {"name": name})
        spec["actions"] = [a for a in (spec.get("actions") or [])
                           if "%s:%s" % (name, a) in classes]
        if "verbs" in spec and isinstance(spec["verbs"], dict):
            spec["verbs"] = {k: v for k, v in spec["verbs"].items()
                             if k in spec["actions"]}
        out[name] = spec
    return out


def _new_tool(base_spec):
    """A valid registry spec for a synthetic tool 'gadgets'."""
    spec = copy.deepcopy(base_spec)
    spec["name"] = "gadgets"
    spec["archive"] = "gadgets.json"
    spec["id_prefix"] = "zz"
    spec["keywords"] = ["gadget", "gadgets", "sprocket", "widget"]
    spec["strong_keywords"] = ["gadget", "gadgets"]
    spec["nouns"] = {"specific": ["sprocket", "widget", "lever"],
                     "generic": ["gadget", "device"]}
    spec["actions"] = ["create", "query"]
    spec.pop("verbs", None)
    spec["phrasing"] = [["add {item} to my gadgets", {"place": "in {v}"}],
                        ["what is in my gadgets", {}]]
    spec["description"] = "Gadgets owned, with a name."
    spec["fields"] = {"item": "keyword", "place": "place"}
    spec["hard_fields"] = []
    if isinstance(spec.get("capability"), dict):
        spec["capability"] = dict(spec["capability"], actions=["create", "query"])
    spec.pop("locked", None)
    return spec


def _write_registry(tmpdir, tools_list, name="registry.json"):
    with open(REGISTRY, encoding="utf-8") as fh:
        reg = json.load(fh)
    reg["tools"] = [copy.deepcopy(t) for t in tools_list]
    path = os.path.join(tmpdir, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(reg, fh)
    return path


@contextlib.contextmanager
def _env(**kw):
    keys = ("REBAR_SEMANTIC_AUTOROUTE", "REBAR_SEMANTIC_HEAD",
            "REBAR_SEMANTIC_AUTOTRAIN_DIR", "REBAR_REGISTRY_FILE")
    old = {k: os.environ.get(k) for k in keys}
    try:
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _DenyAdmin:
    def allowed(self, user, req):
        if isinstance(req, dict) and req.get("kind") == "admin":
            return False, "admin denied by test policy"
        return True, None


def _step_1():
    from organ import semantic_autotrain as at

    have_art = os.path.exists(ART)
    base_tools = _base_tools(at) if have_art else {}

    # ---------------------------------------------------------- 1. flag off
    tmp = tempfile.mkdtemp(prefix="hookoff_")
    try:
        regp = _write_registry(
            tmp, json.load(open(REGISTRY, encoding="utf-8"))["tools"], "reg.json")
        outdir = os.path.join(tmp, "autotrain_out")
        code = r'''
import copy, json, os, sys, threading
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "tool_system"))
reg = json.load(open(os.environ["REBAR_REGISTRY_FILE"]))
from rebartools import tool_ctl
ctl = tool_ctl.ToolCtl(user="u", data=os.environ["TMPDATA"])
spec = copy.deepcopy(reg["tools"][0])
spec["name"] = "gadgets"; spec["archive"] = "gadgets.json"; spec["id_prefix"] = "zz"
spec["keywords"] = ["gadget", "gadgets", "sprocket", "widget"]
spec["strong_keywords"] = ["gadget", "gadgets"]
spec["nouns"] = {"specific": ["sprocket", "widget", "lever"],
                 "generic": ["gadget", "device"]}
spec["actions"] = ["create", "query"]
spec.pop("verbs", None)
spec["phrasing"] = [["add {title} to my gadgets", {}], ["what is in my gadgets", {}]]
spec["description"] = "Gadgets owned, with a name."
keep = {k: v for k, v in (spec.get("fields") or {}).items() if k in ("title", "item")}
spec["fields"] = keep or {"title": "keyword"}
spec.pop("hard_fields", None)
spec["hard_fields"] = []
if isinstance(spec.get("capability"), dict):
    spec["capability"] = dict(spec["capability"], actions=["create", "query"])
spec.pop("locked", None)
r1 = ctl.register_tool(copy.deepcopy(spec))
r2 = ctl.unregister_tool("gadgets")
out = {
    "register": r1.get("status"), "unregister": r2.get("status"),
    "autotrain": "organ.semantic_autotrain" in sys.modules,
    "torch": "torch" in sys.modules,
    "thread": any(t.name == "semantic-autotrain" for t in threading.enumerate()),
}
print(json.dumps(out))
'''
        env = dict(os.environ)
        env.pop("REBAR_SEMANTIC_AUTOROUTE", None)
        env["REBAR_REGISTRY_FILE"] = regp
        env["REBAR_SEMANTIC_AUTOTRAIN_DIR"] = outdir
        env["TMPDATA"] = os.path.join(tmp, "data")
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=180)
        try:
            res = json.loads((proc.stdout or "").strip().splitlines()[-1])
        except Exception:
            res = {}
        gate("flag off: register/unregister succeed without importing autotrain or torch",
             proc.returncode == 0 and res.get("register") == "done"
             and res.get("unregister") == "done"
             and res.get("autotrain") is False and res.get("torch") is False
             and res.get("thread") is False,
             (proc.returncode, res, proc.stderr[-200:]))
        gate("flag off: no background job files are created",
             not os.path.exists(outdir) or not os.listdir(outdir),
             os.listdir(outdir) if os.path.exists(outdir) else None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return at, base_tools, have_art, tmp


def _1_flag_off(tmp):

    from rebartools import tool_ctl

    # ------------------------------------ 2. flag on: register schedules (mocked)
    tmp = tempfile.mkdtemp(prefix="hookon_")
    return tmp, tool_ctl


def _run_gates():
    at, base_tools, have_art, tmp = _step_1()
    tmp, tool_ctl = _1_flag_off(tmp)
    try:
        full_tools = json.load(open(REGISTRY, encoding="utf-8"))["tools"]
        reg_a = _write_registry(tmp, full_tools, "reg_a.json")
        reg_b = _write_registry(tmp, full_tools, "reg_b.json")
        art_env = os.path.join(tmp, "fake_head.npz")
        with open(art_env, "wb") as fh:
            fh.write(b"not-used-by-mock")
        out_env = os.path.join(tmp, "out_env")
        spec = _new_tool(full_tools[0])
        spec2 = copy.deepcopy(spec)
        spec2["name"] = "widgets"
        spec2["archive"] = "widgets.json"
        spec2["id_prefix"] = "zy"
        spec2["keywords"] = ["widget2", "widgets2"]
        spec2["strong_keywords"] = ["widget2", "widgets2"]
        spec2["nouns"] = {"specific": ["sprocket"], "generic": ["widget"]}
        spec2["phrasing"] = [["add {title} to my widgets", {}]]
        spec2["description"] = "Widgets owned."

        with _env(REBAR_SEMANTIC_AUTOROUTE=None, REBAR_REGISTRY_FILE=reg_a,
                  REBAR_SEMANTIC_HEAD=None, REBAR_SEMANTIC_AUTOTRAIN_DIR=None):
            ctl_off = tool_ctl.ToolCtl(user="u", data=os.path.join(tmp, "data_a"))
            resp_off = ctl_off.register_tool(copy.deepcopy(spec))

        calls = []

        def fake_schedule(tools, **kw):
            calls.append({"tools": list(tools), **kw})
            return {"scheduled": True, "status_path": "x"}

        import unittest.mock as mock

        with _env(REBAR_SEMANTIC_AUTOROUTE=None, REBAR_REGISTRY_FILE=reg_b,
                  REBAR_SEMANTIC_HEAD=art_env,
                  REBAR_SEMANTIC_AUTOTRAIN_DIR=out_env):
            ctl_on = tool_ctl.ToolCtl(user="u", data=os.path.join(tmp, "data_b"))
            os.environ["REBAR_SEMANTIC_AUTOROUTE"] = "1"
            calls.clear()
            with mock.patch.object(at, "schedule_update", side_effect=fake_schedule):
                t0 = time.time()
                resp_on = ctl_on.register_tool(copy.deepcopy(spec))
                dt = time.time() - t0
                gate("flag on: register_tool schedules with live tools and env paths",
                     len(calls) == 1 and "gadgets" in calls[0]["tools"]
                     and calls[0].get("artifact_path") == art_env
                     and calls[0].get("out_dir") == out_env,
                     calls)
                gate("flag on: register response is identical to flag off",
                     resp_on == resp_off, (resp_on, resp_off))
                gate("flag on: register_tool returns quickly with the hook",
                     dt < 1.0, dt)

                # bad spec does not schedule
                calls.clear()
                bad = ctl_on.register_tool({"name": "x"})
                gate("bad spec (abstain) does not schedule",
                     bad.get("status") == "abstain" and not calls,
                     (bad.get("status"), len(calls)))

                # unknown unregister does not schedule
                calls.clear()
                unknown = ctl_on.unregister_tool("no_such_tool")
                gate("failed unregister does not schedule",
                     unknown.get("status") == "abstain" and not calls,
                     (unknown.get("status"), len(calls)))

                # successful unregister schedules
                calls.clear()
                unreg = ctl_on.unregister_tool("books")
                gate("flag on: successful unregister_tool schedules",
                     unreg.get("status") == "done" and len(calls) == 1
                     and "books" not in calls[0]["tools"],
                     (unreg.get("status"), calls))
                # failed/raising hook must not change the response
                calls.clear()
                with mock.patch.object(at, "schedule_update",
                                       side_effect=RuntimeError("boom")):
                    resp2 = ctl_on.register_tool(copy.deepcopy(spec2))
                gate("a raising schedule_update does not change the registry response",
                     resp2.get("status") == "done" and resp2.get("tool") == "widgets",
                     resp2)

            # policy denial does not schedule
            calls.clear()
            with _env(REBAR_SEMANTIC_AUTOROUTE=None, REBAR_REGISTRY_FILE=reg_b,
                      REBAR_SEMANTIC_HEAD=art_env,
                      REBAR_SEMANTIC_AUTOTRAIN_DIR=out_env):
                ctl_deny = tool_ctl.ToolCtl(user="u", data=os.path.join(tmp, "data_d"),
                                            policy=_DenyAdmin())
                os.environ["REBAR_SEMANTIC_AUTOROUTE"] = "1"
                with mock.patch.object(at, "schedule_update", side_effect=fake_schedule):
                    calls.clear()
                    denied = ctl_deny.register_tool(copy.deepcopy(spec))
            gate("policy-denied registration does not schedule",
                 denied.get("status") == "abstain" and not calls,
                 (denied.get("status"), denied.get("reason"), len(calls)))

            # injected registry does not schedule
            with _env(REBAR_SEMANTIC_AUTOROUTE=None, REBAR_SEMANTIC_HEAD=art_env,
                      REBAR_SEMANTIC_AUTOTRAIN_DIR=out_env):
                injected = tool_ctl.ToolCtl(user="u", data=os.path.join(tmp, "data_i"),
                                            registry={"tools": [copy.deepcopy(full_tools[0])]})
                os.environ["REBAR_SEMANTIC_AUTOROUTE"] = "1"
                with mock.patch.object(at, "schedule_update", side_effect=fake_schedule):
                    calls.clear()
                    inj = injected.register_tool(copy.deepcopy(spec))
            gate("injected registry registration does not schedule",
                 inj.get("status") == "abstain" and not calls,
                 (inj.get("status"), inj.get("reason"), len(calls)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ------------------------------------------------ 3. init catch-up (mocked)
    if not have_art:
        skip("init catch-up schedules only when digest is stale", "artifact absent")
    else:
        tmp = tempfile.mkdtemp(prefix="hookinit_")
        try:
            regp = _write_registry(tmp, list(base_tools.values()), "reg_base.json")
            reg_digest = at.registry_digest(base_tools)
            art_ok = os.path.join(tmp, "head_ok.npz")
            _inject_registry_digest(ART, art_ok, reg_digest)
            art_stale = os.path.join(tmp, "head_stale.npz")
            _inject_registry_digest(ART, art_stale, "deadbeef" * 8)
            calls = []

            def fake_schedule(tools, **kw):
                calls.append({"tools": list(tools), **kw})
                return {"scheduled": True}

            import unittest.mock as mock

            with _env(REBAR_SEMANTIC_AUTOROUTE="1", REBAR_REGISTRY_FILE=regp,
                      REBAR_SEMANTIC_HEAD=art_ok,
                      REBAR_SEMANTIC_AUTOTRAIN_DIR=os.path.join(tmp, "out_ok")):
                with mock.patch.object(at, "schedule_update", side_effect=fake_schedule):
                    calls.clear()
                    tool_ctl.ToolCtl(user="u", data=os.path.join(tmp, "data_ok"))
            gate("init: up-to-date artifact does not schedule",
                 not calls, len(calls))

            with _env(REBAR_SEMANTIC_AUTOROUTE="1", REBAR_REGISTRY_FILE=regp,
                      REBAR_SEMANTIC_HEAD=art_stale,
                      REBAR_SEMANTIC_AUTOTRAIN_DIR=os.path.join(tmp, "out_stale")):
                with mock.patch.object(at, "schedule_update", side_effect=fake_schedule):
                    calls.clear()
                    tool_ctl.ToolCtl(user="u", data=os.path.join(tmp, "data_stale"))
            gate("init: stale artifact schedules a background catch-up",
                 len(calls) == 1 and calls[0].get("artifact_path") == art_stale,
                 calls)

            # init with flag off never schedules and never imports the trainer
            with _env(REBAR_SEMANTIC_AUTOROUTE=None, REBAR_REGISTRY_FILE=regp,
                      REBAR_SEMANTIC_HEAD=art_stale,
                      REBAR_SEMANTIC_AUTOTRAIN_DIR=os.path.join(tmp, "out_off")):
                with mock.patch.object(at, "schedule_update", side_effect=fake_schedule):
                    calls.clear()
                    ctl_off = tool_ctl.ToolCtl(user="u", data=os.path.join(tmp, "data_off"))
            gate("init: flag off does not schedule",
                 not calls and len(ctl_off.tools) == len(base_tools), len(calls))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # --------------------------- 4. end-to-end: swap + runtime reload (real job)
    if not (have_art and os.path.exists(CKPT) and os.path.exists(FEATURES)):
        skip("end-to-end scheduled retrain + runtime reload",
             "checkpoint, feature cache or artifact absent")
    else:
        tmp = tempfile.mkdtemp(prefix="hooke2e_")
        try:
            regp = _write_registry(tmp, list(base_tools.values()), "reg_e2e.json")
            art = os.path.join(tmp, "head.npz")
            shutil.copyfile(ART, art)
            _inject_registry_digest(ART, art, at.registry_digest(base_tools))
            outdir = os.path.join(tmp, "out_e2e")
            spec = _new_tool(json.load(open(REGISTRY, encoding="utf-8"))["tools"][0])

            import organ.semantic_route as sr

            old_default_sha = _sha256(ART) if have_art else None
            with _env(REBAR_SEMANTIC_AUTOROUTE="1", REBAR_REGISTRY_FILE=regp,
                      REBAR_SEMANTIC_HEAD=art,
                      REBAR_SEMANTIC_AUTOTRAIN_DIR=outdir):
                sr.reset_cache()
                sr.route("add milk to my shopping list", tools=base_tools)
                ctl = tool_ctl.ToolCtl(user="u", data=os.path.join(tmp, "data_e2e"))
                t0 = time.time()
                resp = ctl.register_tool(copy.deepcopy(spec))
                dt = time.time() - t0
                gate("e2e: register_tool returns immediately while the job runs",
                     resp.get("status") == "done" and dt < 1.0, (resp.get("status"), dt))
                # registry lock is not held while the job runs: status is readable
                st0 = at.job_status(outdir)
                gate("e2e: scheduled job is observable in status/lock state",
                     os.path.exists(outdir) and (
                         st0.get("state") in ("running", "swapped", "rejected", "error",
                                              "up_to_date")
                         or st0.get("running")),
                     st0.get("state"))
                deadline = time.time() + 240
                final = {}
                while time.time() < deadline:
                    final = at.job_status(outdir)
                    if final.get("state") in ("swapped", "rejected", "error", "up_to_date") \
                            and not final.get("running"):
                        break
                    time.sleep(0.3)
                gate("e2e: scheduled job finishes and swaps the temp artifact",
                     final.get("state") == "swapped" and final.get("swapped") is True,
                     (final.get("state"), final.get("reasons")))

                # runtime must see the new head WITHOUT calling sr.reset_cache()
                tools_live = dict(base_tools)
                tools_live["gadgets"] = spec
                new_route = sr.route("add sprocket to my gadgets", tools=tools_live)
                gate("e2e: running semantic_route picks up the swapped head without manual reset",
                     isinstance(new_route, dict) and new_route.get("tool") == "gadgets",
                     new_route)

                classes, _meta = _artifact_classes(art)
                gate("e2e: temp artifact carries the new tool classes",
                     "gadgets:create" in classes and "gadgets:query" in classes,
                     [c for c in classes if c.startswith("gadgets")])

                gate("e2e: default organ/semantic_head.npz is untouched",
                     _sha256(ART) == old_default_sha if have_art else True,
                     "hash changed")
                sr.reset_cache()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def main():
    if not os.path.exists(os.path.join(ROOT, "organ", "semantic_autotrain.py")) \
            or not os.path.exists(os.path.join(ROOT, "organ", "semantic_route.py")) \
            or not os.path.exists(REGISTRY):
        print("-SKIP all: autotrain module, route module or registry absent")
        print("SEMANTIC-AUTOTRAIN-HOOKUP-SKIPPED")
        return 0
    before = _sha256(ART) if os.path.exists(ART) else None
    try:
        _run_gates()
    except Exception:
        traceback.print_exc()
        gate("suite raised", False, "see traceback above")
    if before is not None and os.path.exists(ART):
        gate("default organ/semantic_head.npz unchanged across the whole suite",
             _sha256(ART) == before, "hash changed")
    if FAILS:
        print("SEMANTIC-AUTOTRAIN-HOOKUP-FAILED %d" % len(FAILS))
        return 1
    print("SEMANTIC-AUTOTRAIN-HOOKUP-OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
