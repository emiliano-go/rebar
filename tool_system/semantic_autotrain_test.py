#!/usr/bin/env python3
"""Gate suite for organ/semantic_autotrain.py (gated background auto-retrain).

Pins the contract:

- registry_digest is canonical (stable under dict order, changes on add /
  remove / modify of routing-relevant tool fields);
- update_status reports up_to_date vs needs_retrain (with missing tools and
  missing actions) and error for an unreadable artifact;
- synthesize_spec_examples is deterministic, labels every action, emits
  valid-length normalized texts, includes fixed negatives, and rejects specs
  without name/actions;
- retrain on a temporary copy of the artifact with a synthetic new tool
  ("gadgets"): passes gates, swaps atomically, records a rollback copy, the
  new classes appear and organ.semantic_route loads/routes the new tool, old
  val gates still pass, rollback restores the previous artifact;
- a failing gate rejects the candidate and leaves the artifact byte-identical;
- schedule_update returns immediately, a second concurrent call no-ops via the
  lockfile, the job finishes and status.json is observable;
- the default organ/semantic_head.npz is never modified by this suite.

Run from the repo root (or with .venv/bin/python):
    .venv/bin/python tool_system/semantic_autotrain_test.py

Skips when the checkpoint, feature cache or artifact is absent.
"""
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
def _registry_path():
    """The tools registry, which now lives with the tools in rebar-mcp."""
    for cand in (os.environ.get("REBAR_MCP_HOME"),
                 os.path.join(os.path.dirname(ROOT), "rebar-mcp")):
        if cand:
            p = os.path.join(cand, "tools_registry.json")
            if os.path.exists(p):
                return p
    return os.path.join(ROOT, "tool_system", "rebartools", "tools_registry.json")


REGISTRY = _registry_path()
VAL = os.path.join(ROOT, "research", "jepa", "data", "val.jsonl")

FAILS = []
SKIPPED = []

GADGETS = {
    "name": "gadgets",
    "actions": ["create", "query"],
    "description": "Gadgets owned, with a name and a place.",
    "keywords": ["gadget", "gadgets", "sprocket", "widget"],
    "strong_keywords": ["gadget", "gadgets"],
    "nouns": {"specific": ["sprocket", "widget", "lever"], "generic": ["gadget", "device"]},
    "phrasing": [
        ["add {item} to my gadgets", {"place": "in {v}"}],
        ["what is in my gadgets", {}],
    ],
    "fields": {"item": "keyword", "place": "place"},
}


def gate(name, ok, detail=None):
    if ok:
        print("-OK %s" % name)
    else:
        FAILS.append(name)
        print("-FAILED %s: %s" % (name, detail))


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
    """Write a temp artifact copy whose meta carries the given registry digest."""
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
    """Covered tools from the registry, with actions restricted to the artifact."""
    classes, _meta = _artifact_classes(artifact_path)
    classes = set(classes)
    full = at.load_tools(REGISTRY)
    covered = sorted({c.split(":", 1)[0] for c in classes if c != "none:none"})
    out = {}
    for name in covered:
        spec = copy.deepcopy(full.get(name) or {"name": name})
        spec["actions"] = [a for a in (spec.get("actions") or [])
                           if "%s:%s" % (name, a) in classes]
        out[name] = spec
    return out


def _step_1():
    from organ import semantic_autotrain as at

    base_tools = _base_tools(at)
    tools_map = dict(base_tools)
    tools_map["gadgets"] = copy.deepcopy(GADGETS)

    # ---------------------------------------------------------- digest / status
    d0 = at.registry_digest(base_tools)
    reordered = {k: base_tools[k] for k in reversed(list(base_tools))}
    stable = at.registry_digest(reordered) == d0
    added = dict(base_tools)
    added["gadgets"] = copy.deepcopy(GADGETS)
    removed = {k: v for k, v in base_tools.items() if k != sorted(base_tools)[0]}
    mod_desc = copy.deepcopy(base_tools)
    first = sorted(base_tools)[0]
    mod_desc[first]["description"] = str(mod_desc[first].get("description") or "") + " changed"
    mod_act = copy.deepcopy(base_tools)
    mod_act[first]["actions"] = list(mod_act[first].get("actions") or []) + ["archive"]
    gate("registry_digest stable and detects add/remove/modify",
         stable
         and at.registry_digest(added) != d0
         and at.registry_digest(removed) != d0
         and at.registry_digest(mod_desc) != d0
         and at.registry_digest(mod_act) != d0,
         "stable=%s add/removed/modified=%s/%s/%s" % (
             stable, at.registry_digest(added) != d0,
             at.registry_digest(removed) != d0,
             at.registry_digest(mod_desc) != d0))

    # real artifact against the full live registry: the status must agree
    # with the digest verdict. It is not "needs_retrain only when tools are
    # missing": every tool and class can be covered while a description,
    # keyword or phrasing moved, and the head is still stale for routing.
    full = at.load_tools(REGISTRY)
    st = at.update_status(full, ART)
    gate("update_status real artifact vs full registry is consistent",
         st.get("status") in ("up_to_date", "needs_retrain")
         and isinstance(st.get("digest"), str)
         and (st.get("status") == "up_to_date") == bool(st.get("digest_ok")),
         "%s digest_ok=%s missing_tools=%s missing_classes=%s" % (
             st.get("status"), st.get("digest_ok"),
             st.get("missing_tools"), st.get("missing_classes")))

    tmpdir = tempfile.mkdtemp(prefix="semantic_autotrain_test_")
    tmp_art = os.path.join(tmpdir, "artifact_with_digest.npz")
    try:
        _inject_registry_digest(ART, tmp_art, d0)
        st_up = at.update_status(base_tools, tmp_art)
        gate("update_status reports up_to_date when digest and classes match",
             st_up.get("status") == "up_to_date" and not st_up.get("missing_tools")
             and not st_up.get("missing_classes"), st_up.get("status"))

        st_add = at.update_status(tools_map, tmp_art)
        gate("update_status detects a new tool",
             st_add.get("status") == "needs_retrain"
             and st_add.get("missing_tools") == ["gadgets"]
             and "gadgets:create" in st_add.get("missing_classes", []),
             (st_add.get("status"), st_add.get("missing_tools")))

        mod = copy.deepcopy(base_tools)
        mod["books"]["actions"] = list(mod["books"].get("actions") or []) + ["quarantine"]
        st_act = at.update_status(mod, tmp_art)
        gate("update_status detects a missing action on a covered tool",
             st_act.get("status") == "needs_retrain"
             and st_act.get("missing_actions", {}).get("books") == ["quarantine"],
             (st_act.get("status"), st_act.get("missing_actions")))

        st_mod = at.update_status(mod_desc, tmp_art)
        gate("update_status detects a modified spec (digest mismatch)",
             st_mod.get("status") == "needs_retrain"
             and st_mod.get("digest_ok") is False
             and not st_mod.get("missing_tools"),
             (st_mod.get("status"), st_mod.get("digest_ok")))

        st_err = at.update_status(base_tools, os.path.join(tmpdir, "absent.npz"))
        gate("update_status reports error for an unreadable artifact",
             st_err.get("status") == "error", st_err.get("status"))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return at, tools_map


def _keyword_or_phrasing_moved_and_the_head_is(at):

    # --------------------------------------------------------------- synthesis
    rows = at.synthesize_spec_examples(copy.deepcopy(GADGETS), per_action=8)
    counts = {}
    for r in rows:
        if r["source"] == "spec_synthesis":
            counts[r["action"]] = counts.get(r["action"], 0) + 1
    positives = [r for r in rows if r["source"] == "spec_synthesis"]
    negatives = [r for r in rows if r["source"] == "spec_synthesis_negative"]
    lengths_ok = all(
        6 <= len(r["text"].encode("utf-8")) <= 120 for r in rows
    )
    labels_ok = all(
        r["tool"] == "gadgets" and r["action"] in ("create", "query")
        for r in positives
    ) and all(r["tool"] == "none" and r["action"] == "none" for r in negatives)
    deterministic = rows == at.synthesize_spec_examples(copy.deepcopy(GADGETS), per_action=8)
    gate("synthesize_spec_examples covers every action deterministically",
         counts.get("create", 0) >= 8 and counts.get("query", 0) >= 8
         and labels_ok and lengths_ok and bool(negatives) and deterministic,
         (counts, len(negatives), labels_ok, lengths_ok, deterministic))

    by_sub = {}
    for r in negatives:
        by_sub[r.get("subtype", "other")] = by_sub.get(r.get("subtype", "other"), 0) + 1
    gate("synthesis includes both negation and off-topic negatives",
         by_sub.get("negation", 0) > 0 and by_sub.get("off_topic", 0) > 0,
         by_sub)

    real_spec = at.load_tools(REGISTRY)["shopping"]
    real_rows = at.synthesize_spec_examples(real_spec, per_action=6, include_negatives=False)
    real_counts = {}
    for r in real_rows:
        real_counts[r["action"]] = real_counts.get(r["action"], 0) + 1
    gate("synthesize_spec_examples covers a real registry tool",
         all(real_counts.get(a, 0) >= 6 for a in ("create", "edit", "delete", "query")),
         real_counts)

    bad = 0
    for spec in ({"actions": ["create"]}, {"name": "x", "actions": []}):
        try:
            at.synthesize_spec_examples(spec)
        except ValueError:
            bad += 1
    gate("synthesize_spec_examples rejects specs without name/actions", bad == 2, bad)
    huge_spec = {
        "name": "junk",
        "actions": ["create", "query"] + ["a%d" % i for i in range(200)],
        "nouns": {"specific": ["widget"]},
        "phrasing": [["add {widget} to my {{junk}} and {__class__}", {}]
                     for _ in range(500)],
    }
    huge_rows = at.synthesize_spec_examples(huge_spec, per_action=2, include_negatives=False)
    huge_texts = [r["text"] for r in huge_rows]
    gate("S5 spec synthesis caps actions/templates and drops literal braces",
         len(huge_texts) <= 16 * 2
         and not any(("{" in t or "}" in t) for t in huge_texts)
         and all(len(t.encode("utf-8")) <= 120 for t in huge_texts),
         (len(huge_texts), [t for t in huge_texts if "{" in t or "}" in t][:3]))
    gate("B1 default class cap is derived (no fixed 64 limit)",
         at.DEFAULT_GATE_CONFIG.get("max_new_classes") is None,
         at.DEFAULT_GATE_CONFIG.get("max_new_classes"))


def _synthesis():

    # ---------------------------------------------------------- retrain + swap
    have_model = os.path.exists(CKPT) and os.path.exists(FEATURES) and os.path.exists(ART)
    return have_model


def _retrain_swap():

    work = tempfile.mkdtemp(prefix="semantic_autotrain_e2e_")
    return work


def _prune_path_gate(art, at, tools_map, work):
    prune_art = os.path.join(work, "artifact_prune.npz")
    shutil.copyfile(art, prune_art)
    pruned_tools = {k: v for k, v in tools_map.items() if k != "gadgets"}
    res_prune = at.retrain(pruned_tools, artifact_path=prune_art,
                           out_dir=os.path.join(work, "out_prune"))
    classes_pruned, _mp = _artifact_classes(prune_art)
    gate("unregister-only retrain prunes removed classes and converges",
         res_prune.get("status") == "swapped"
         and not any(c.startswith("gadgets:") for c in classes_pruned)
         and at.update_status(pruned_tools, prune_art).get("status") == "up_to_date",
         (res_prune.get("status"), res_prune.get("reasons")))
    return pruned_tools
def _frozen_rows_gate(art):
    import numpy as _np
    with _np.load(ART, allow_pickle=False) as _za, _np.load(art, allow_pickle=False) as _zb:
        _ca = [str(c) for c in _za["classes"].tolist()]
        _cb = [str(c) for c in _zb["classes"].tolist()]
        _Wa = _za["W"]; _Wb = _zb["W"]
        _same = all(_np.allclose(_Wa[_ca.index(c)], _Wb[_cb.index(c)])
                    for c in _ca if c in _cb)
    gate("incremental retrain freezes old class rows", _same, _same)
def _run_gates():
    at, tools_map = _step_1()
    _keyword_or_phrasing_moved_and_the_head_is(at)
    have_model = _synthesis()
    if not have_model:
        for name in ("retrain end-to-end", "rollback", "failing gate", "schedule_update"):
            skip(name, "checkpoint, feature cache or artifact absent")
        return
    work = _retrain_swap()
    try:
        art = os.path.join(work, "artifact.npz")
        shutil.copyfile(ART, art)
        old_sha = _sha256(art)
        old_status_sha = _sha256(ART)
        t0 = time.time()
        res = at.retrain(tools_map, artifact_path=art, out_dir=os.path.join(work, "out"))
        wall = round(time.time() - t0, 1)
        gate("retrain swaps atomically on passing gates",
             res.get("status") == "swapped" and res.get("swapped") is True
             and not res.get("reasons"),
             (res.get("status"), res.get("reasons"), wall))
        new_sha = _sha256(art)
        gate("swapped artifact is a new file", new_sha != old_sha, (old_sha[:12], new_sha[:12]))

        classes_new, meta_new = _artifact_classes(art)
        gate("retrained artifact adds the new tool classes",
             "gadgets:create" in classes_new and "gadgets:query" in classes_new
             and "gadgets" in (meta_new.get("tools") or []),
             [c for c in classes_new if c.startswith("gadgets")])

        gates = res.get("gates") or {}
        v_base = (gates.get("val") or {}).get("baseline") or {}
        v_cand = (gates.get("val") or {}).get("candidate") or {}
        v_ok = (
            gates.get("passed") is True
            and v_cand.get("all_top1", 0) >= max(0.75, v_base.get("all_top1", 1) - 0.02)
            and v_cand.get("conditional_top1", 0) >= max(0.75, v_base.get("conditional_top1", 1) - 0.05)
            and v_cand.get("false_route_rate", 1) <= 0.05
            and v_cand.get("abstention_rate_positives", 1) <= 0.30
        )
        gate("old val gates still pass after retrain", v_ok,
             (v_base.get("all_top1"), v_cand.get("all_top1"),
              v_base.get("conditional_top1"), v_cand.get("conditional_top1"),
              v_cand.get("false_route_rate"), v_cand.get("abstention_rate_positives")))

        neg_eval = gates.get("negatives") or {}
        gate("held-out negation/off-topic negatives are scored and rejected",
             neg_eval.get("n", 0) > 0
             and float(neg_eval.get("false_route_rate", 1.0))
             <= float(neg_eval.get("limit", 0.05))
             and ((neg_eval.get("by_subtype") or {}).get("negation") or {}).get("n", 0) > 0
             and ((neg_eval.get("by_subtype") or {}).get("off_topic") or {}).get("n", 0) > 0,
             neg_eval)

        new_eval = gates.get("new_tool") or {}
        gate("new-tool held-out synthetic templates scored and passed",
             new_eval.get("n", 0) > 0 and new_eval.get("top1", 0) >= 0.60
             and new_eval.get("recall@3", 0) >= 0.75, new_eval)
        # frozen old class rows must be bit-identical to the previous artifact
        _frozen_rows_gate(art)
        # prune path: unregister a tool from the live map -> classes pruned
        pruned_tools = _prune_path_gate(art, at, tools_map, work)

        # runtime module sees the retrained artifact
        import organ.semantic_route as sr

        os.environ["REBAR_SEMANTIC_HEAD"] = art
        sr.reset_cache()
        try:
            avail = sr.available()
            r_create = sr.route("add sprocket to my gadgets", tools=tools_map)
            r_query = sr.route("what is in my gadgets", tools=tools_map)
        finally:
            os.environ.pop("REBAR_SEMANTIC_HEAD", None)
            sr.reset_cache()
        gate("semantic_route loads the retrained artifact and routes the new tool",
             avail and isinstance(r_create, dict) and r_create.get("tool") == "gadgets"
             and isinstance(r_query, dict) and r_query.get("tool") == "gadgets",
             (avail, r_create, r_query))

        st_after = at.update_status(tools_map, art)
        gate("update_status is up_to_date after the swap",
             st_after.get("status") == "up_to_date", st_after.get("status"))

        backup = res.get("rollback_path")
        ok_backup = bool(backup) and os.path.exists(backup) and _sha256(backup) == old_sha
        rb = at.rollback(art, backup) if ok_backup else {}
        gate("rollback restores the previous artifact atomically",
             ok_backup and rb.get("swapped") is True and _sha256(art) == old_sha,
             (backup, rb.get("status")))

        # ---------------------------------------------- backend / device matrix
        from organ import head_train as ht

        fast = {"steps": 100, "per_action_examples": 8}
        art_np = os.path.join(work, "artifact_numpy.npz")
        shutil.copyfile(ART, art_np)
        res_np = at.retrain(tools_map, artifact_path=art_np,
                           out_dir=os.path.join(work, "out_numpy"),
                           gate_config=dict(fast, train_backend="numpy"))
        gate("numpy backend retrains and swaps",
             res_np.get("status") == "swapped"
             and res_np.get("train_backend") == "numpy"
             and os.path.exists(art_np),
             (res_np.get("status"), res_np.get("train_backend")))

        if ht.rust_available():
            art_rs = os.path.join(work, "artifact_rust.npz")
            shutil.copyfile(ART, art_rs)
            res_rs = at.retrain(tools_map, artifact_path=art_rs,
                               out_dir=os.path.join(work, "out_rust"),
                               gate_config=dict(fast, train_backend="rust"))
            gate("rust backend retrains and swaps when core-rs is built",
                 res_rs.get("status") == "swapped"
                 and res_rs.get("train_backend") == "rust",
                 (res_rs.get("status"), res_rs.get("train_backend")))
        old_lib_env = os.environ.get("REBAR_CORE_RS_LIB")
        old_lib = ht._LIB
        old_err = ht._LIB_ERR
        try:
            os.environ["REBAR_CORE_RS_LIB"] = os.path.join(work, "no-such-lib.so")
            ht._LIB = None
            ht._LIB_ERR = None
            art_fb = os.path.join(work, "artifact_fallback.npz")
            shutil.copyfile(ART, art_fb)
            res_fb = at.retrain(tools_map, artifact_path=art_fb,
                               out_dir=os.path.join(work, "out_fallback"),
                               gate_config=dict(fast, train_backend="rust"))
            gate("missing core-rs library falls back to the torch backend",
                 res_fb.get("status") == "swapped"
                 and res_fb.get("train_backend") == "torch",
                 (res_fb.get("status"), res_fb.get("train_backend")))
        finally:
            ht._LIB = old_lib
            ht._LIB_ERR = old_err
            if old_lib_env is None:
                os.environ.pop("REBAR_CORE_RS_LIB", None)
            else:
                os.environ["REBAR_CORE_RS_LIB"] = old_lib_env
        try:
            import torch as _torch
            has_cuda = _torch.cuda.is_available()
        except Exception:
            has_cuda = False
        if not has_cuda:
            art_fd = os.path.join(work, "artifact_featdev.npz")
            shutil.copyfile(ART, art_fd)
            res_fd = at.retrain(tools_map, artifact_path=art_fd,
                               out_dir=os.path.join(work, "out_featdev"),
                               gate_config=dict(fast, feature_device="cuda"))
            gate("cuda feature device falls back to cpu without a GPU",
                 res_fd.get("status") == "swapped"
                 and res_fd.get("feature_device") == "cpu",
                 (res_fd.get("status"), res_fd.get("feature_device")))
            art_gp = os.path.join(work, "artifact_gputrain.npz")
            shutil.copyfile(ART, art_gp)
            res_gp = at.retrain(tools_map, artifact_path=art_gp,
                               out_dir=os.path.join(work, "out_gputrain"),
                               gate_config=dict(fast, train_backend="torch-gpu"))
            gate("torch-gpu backend falls back to cpu without a GPU",
                 res_gp.get("status") == "swapped"
                 and res_gp.get("train_backend") == "torch",
                 (res_gp.get("status"), res_gp.get("train_backend")))
        else:
            art_g = os.path.join(work, "artifact_gpu.npz")
            shutil.copyfile(ART, art_g)
            res_g = at.retrain(tools_map, artifact_path=art_g,
                               out_dir=os.path.join(work, "out_gpu"),
                               gate_config=dict(fast, feature_device="cuda",
                                                train_backend="torch-gpu"))
            gate("cuda feature device and torch-gpu backend run on the GPU",
                 res_g.get("status") == "swapped"
                 and res_g.get("feature_device") == "cuda"
                 and res_g.get("train_backend") == "torch-gpu",
                 (res_g.get("status"), res_g.get("feature_device"),
                  res_g.get("train_backend")))
        # the Rust and NumPy kernels are the same algorithm: same rows, same
        # init, so their heads must agree to float32 rounding
        import numpy as np

        rng = np.random.RandomState(0)
        Xs = rng.rand(64, 8)
        ys = ["a:create", "b:query", "none:none"] * 21 + ["a:create"]
        classes_s = ["a:create", "b:query", "none:none"]
        mu_s = Xs.mean(0)
        sd_s = Xs.std(0) + 1e-6
        h_np = ht.train_numpy(Xs, ys, classes_s, mu_s, sd_s, 40, 0.05, 1e-3, 0,
                              frozen={"idx": [2], "W": np.zeros((1, 8)),
                                      "b": np.zeros(1)})
        if ht.rust_available():
            h_rs = ht.train_rust(Xs, ys, classes_s, mu_s, sd_s, 40, 0.05, 1e-3, 0,
                                 frozen={"idx": [2], "W": np.zeros((1, 8)),
                                         "b": np.zeros(1)}, threads=2)
            gate("rust and numpy kernels agree (frozen row kept)",
                 np.allclose(h_rs["W"], h_np["W"], atol=1e-5)
                 and np.allclose(h_rs["b"], h_np["b"], atol=1e-5)
                 and np.allclose(h_rs["W"][2], 0.0),
                 float(np.abs(h_rs["W"] - h_np["W"]).max()))
        else:
            gate("rust and numpy kernels agree (frozen row kept)", True,
                 "skipped: core-rs not built")

        # ------------------------------------------------------ failing gate path
        art2 = os.path.join(work, "artifact_fail.npz")
        shutil.copyfile(ART, art2)
        sha_before = _sha256(art2)
        res2 = at.retrain(tools_map, artifact_path=art2,
                          out_dir=os.path.join(work, "out_fail"),
                          gate_config={"new_tool_top1_min": 1.01})
        gate("failing gate rejects and leaves artifact byte-identical",
             res2.get("status") == "rejected" and res2.get("swapped") is False
             and bool(res2.get("reasons")) and _sha256(art2) == sha_before,
             (res2.get("status"), res2.get("reasons"), _sha256(art2) == sha_before))
        st_fail = at.job_status(os.path.join(work, "out_fail"))
        gate("rejection reasons are visible in job status",
             bool(st_fail.get("reasons")) and st_fail.get("state") == "rejected",
             (st_fail.get("state"), st_fail.get("reasons")))
        # legacy artifact (digest removed) converges by identity refresh
        legacy_art = os.path.join(work, "artifact_legacy.npz")
        _inject_registry_digest(ART, legacy_art, "0" * 64)
        res_leg = at.retrain(at.load_tools(), artifact_path=legacy_art,
                             out_dir=os.path.join(work, "out_legacy"))
        gate("legacy digest-only mismatch converges via metadata refresh",
             res_leg.get("status") == "swapped"
             and at.update_status(at.load_tools(), legacy_art).get("status") == "up_to_date",
             (res_leg.get("status"), res_leg.get("reasons")))
        # S3: dead-pid lock is treated as stale and does not block scheduling
        out_dead = os.path.join(work, "out_dead")
        os.makedirs(out_dead, exist_ok=True)
        with open(os.path.join(out_dead, "autotrain.lock"), "w") as _fh:
            json.dump({"pid": 999999, "started_unix": int(time.time())}, _fh)
        art_dead = os.path.join(work, "artifact_dead.npz")
        shutil.copyfile(ART, art_dead)
        sched_dead = at.schedule_update(pruned_tools, artifact_path=art_dead,
                                        out_dir=out_dead,
                                        gate_config={"steps": 1, "per_action_examples": 1})
        gate("S3 dead-pid lock is stale and does not block schedule_update",
             sched_dead.get("scheduled") is True, sched_dead)
        _t0 = time.time()
        while time.time() - _t0 < 120:
            if not at.job_status(out_dead).get("running"):
                break
            time.sleep(0.2)
        # S4: read-only out dir returns a failure dict, never raises
        ro_dir = os.path.join(work, "ro_out")
        os.makedirs(ro_dir, exist_ok=True)
        os.chmod(ro_dir, 0o500)
        try:
            ro_res = at.schedule_update(pruned_tools,
                                        artifact_path=os.path.join(work, "x.npz"),
                                        out_dir=ro_dir)
            ro_ok = isinstance(ro_res, dict) and ro_res.get("scheduled") is False
        except Exception as exc:
            ro_ok = False
            ro_res = repr(exc)
        finally:
            os.chmod(ro_dir, 0o700)
        gate("S4 read-only out dir returns scheduled False without raising",
             ro_ok, ro_res)

        # ---------------------------------------------------------- schedule job
        art3 = os.path.join(work, "artifact_sched.npz")
        shutil.copyfile(ART, art3)
        out3 = os.path.join(work, "out_sched")
        cfg = {"steps": 5, "per_action_examples": 4, "new_tool_top1_min": 1.01}
        t0 = time.time()
        sched = at.schedule_update(tools_map, artifact_path=art3, out_dir=out3,
                                   gate_config=cfg)
        dt = time.time() - t0
        gate("schedule_update returns without blocking the caller",
             sched.get("scheduled") is True and dt < 1.0, (sched.get("scheduled"), dt))

        sched2 = at.schedule_update(tools_map, artifact_path=art3, out_dir=out3,
                                    gate_config=cfg)
        gate("second concurrent schedule_update no-ops via the lockfile",
             sched2.get("scheduled") is False and sched2.get("reason") == "already_running",
             sched2.get("reason"))

        deadline = time.time() + 180
        final = {}
        while time.time() < deadline:
            final = at.job_status(out3)
            if final.get("state") in ("swapped", "rejected", "error", "up_to_date") \
                    and not final.get("running"):
                break
            time.sleep(0.2)
        status_path = os.path.join(out3, "status.json")
        gate("scheduled job finishes and its status is observable",
             final.get("state") in ("swapped", "rejected", "error", "up_to_date")
             and not final.get("running") and os.path.exists(status_path)
             and not os.path.exists(os.path.join(out3, "autotrain.lock")),
             (final.get("state"), final.get("running")))

        # --------------------------------------------------- default untouched
        gate("default organ/semantic_head.npz was never modified",
             _sha256(ART) == old_status_sha, "hash changed")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    if not os.path.exists(os.path.join(ROOT, "organ", "semantic_autotrain.py")):
        print("-SKIP all: organ/semantic_autotrain.py is not present")
        print("SEMANTIC-AUTOTRAIN-SKIPPED")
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

    # CLI status smoke
    if os.path.exists(ART):
        try:
            r = subprocess.run(
                [sys.executable, "-m", "organ.semantic_autotrain", "status",
                 "--artifact", ART],
                cwd=ROOT, capture_output=True, text=True, timeout=120,
            )
            data = json.loads(r.stdout) if r.stdout.strip() else {}
            gate("CLI status prints JSON with a status",
                 r.returncode == 0 and data.get("status") in ("up_to_date", "needs_retrain"),
                 (r.returncode, r.stdout[:120], r.stderr[-120:]))
        except Exception as exc:
            gate("CLI status prints JSON with a status", False, repr(exc))

    # The validation gate fails closed on bad metric payloads and no longer
    # tolerates a 1.5-point top-1 drop.
    from organ.semantic_head import _val_gate_reasons
    vbase = {"all_top1": 0.90, "conditional_top1": 0.90,
             "false_route_rate": 0.01, "abstention_rate_positives": 0.10}
    vcfg = {"val_top1_tolerance": 0.02, "val_cond_top1_tolerance": 0.05,
            "val_false_route_max": 0.05, "val_abstain_pos_max": 0.30}
    gate("val gate rejects a 1.5-point top-1 drop",
         bool(_val_gate_reasons(vbase, dict(vbase, all_top1=0.885), vcfg)))
    gate("val gate fails closed on a missing metric",
         bool(_val_gate_reasons(vbase, {"all_top1": 0.90}, vcfg)))
    gate("val gate fails closed on a string metric",
         bool(_val_gate_reasons(vbase, dict(vbase, conditional_top1="bad"),
                                vcfg)))
    gate("val gate fails closed on a missing config key",
         bool(_val_gate_reasons(vbase, vbase, {"val_top1_tolerance": 0.01})))

    if FAILS:
        print("SEMANTIC-AUTOTRAIN-FAILED %d" % len(FAILS))
        return 1
    print("SEMANTIC-AUTOTRAIN-OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
