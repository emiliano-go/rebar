"""Retraining orchestration: plan, fit, gate, and atomically swap the semantic head."""
from __future__ import annotations
from .semantic_spec import DEFAULT_GATE_CONFIG, DEFAULT_OUT_DIR, FEATURE_CACHE, _REPO, _as_tool_map, _coverage, _covered, _load_artifact_meta, _missing_torch, _normalize, _sha256_file, mcp_tool_specs, registry_digest, synthesize_spec_examples, torch_available
from .semantic_head import _embed_texts, _family_index, _feature_device, _fit_head, _head_from_artifact, _import_pilot, _load_old_features, _metrics_for, _select_policy, _val_gate_reasons, _write_artifact, _write_status
from .paths import SEMANTIC_HEAD as DEFAULT_ARTIFACT
from .paths import SHIPPED_INTENT_CKPT as DEFAULT_CKPT
import copy
import hashlib
import os
import shutil
import sys
import time
import uuid



def _refresh_head(cfg, desired, feat, feat_device, np, old_classes, old_head, old_margin, old_tau, removed_classes, th):
    """One branch of retrain, moved out verbatim."""
    classes = list(desired)
    old_idx = {c: i for i, c in enumerate(old_classes)}
    sel = [old_idx[c] for c in classes]
    W = np.asarray(old_head["W"], dtype=np.float64)[sel]
    b = np.asarray(old_head["b"], dtype=np.float64)[sel]
    mu = np.asarray(old_head["mu"], dtype=np.float64)
    sd = np.asarray(old_head["sd"], dtype=np.float64)
    head = {"W": W, "b": b, "mu": mu, "sd": sd, "classes": classes}
    tau, margin_tau = old_tau, old_margin
    if not (0.0 < tau <= 1.0):
        tau = 0.20
    if not (0.0 <= margin_tau <= 1.0):
        margin_tau = 0.05
    reasons = []
    if classes == old_classes:
        gates = {
            "val": {"identity_refresh": True,
                    "baseline": {}, "candidate": {}},
            "new_tool": {"n": 0, "top1": None, "recall@3": None},
            "passed": True, "reasons": [],
        }
        base_metrics = {}
        cand_metrics = {}
    else:
        val = feat.read_rows("val.jsonl")
        keep = set(classes)
        idx_rows = [i for i, r in enumerate(val)
                    if "%s:%s" % (r["tool"], r["action"]) in keep]
        val_sub = [val[i] for i in idx_rows]
        X_val_sub = _embed_texts(feat, [r["text"] for r in val_sub],
                                 device=feat_device)
        ta_sub = [f"{r['tool']}:{r['action']}" for r in val_sub]
        base_metrics = _metrics_for(
            old_head, X_val_sub, val_sub, ta_sub,
            old_head["classes"], old_tau, old_margin, th, feat,
        )
        cand_metrics = _metrics_for(
            {"W": W, "b": b, "mu": mu, "sd": sd},
            X_val_sub, val_sub, ta_sub, classes, tau, margin_tau, th, feat,
        )
        reasons = _val_gate_reasons(base_metrics, cand_metrics, cfg)
        gates = {
            "val": {"baseline": base_metrics, "candidate": cand_metrics},
            "new_tool": {"n": 0, "top1": None, "recall@3": None},
            "passed": not reasons, "reasons": reasons,
            "removed_classes": removed_classes,
        }
    cv_metrics = {}
    new_eval = gates["new_tool"]
    synth_info = None
    aug_stats = {}
    n_new_train = 0
    n_holdout = 0
    hold_mod = int(cfg.get("holdout_mod", 3))
    fit_rows_n = 0
    neg_n = 0
    weights_power = cfg.get("weights_power")
    classes_len = len(classes)
    return {
        "W": W,
        "aug_stats": aug_stats,
        "base_metrics": base_metrics,
        "cand_metrics": cand_metrics,
        "classes": classes,
        "cv_metrics": cv_metrics,
        "fit_rows_n": fit_rows_n,
        "gates": gates,
        "head": head,
        "hold_mod": hold_mod,
        "margin_tau": margin_tau,
        "n_holdout": n_holdout,
        "n_new_train": n_new_train,
        "neg_n": neg_n,
        "reasons": reasons,
        "synth_info": synth_info,
        "tau": tau,
        "weights_power": weights_power,
    }


def _negatives_gate(X_neg_hold, cfg, head, margin_tau, mu, neg_holdout, none_idx, np, reasons, sd, tau, th):
    """Score held-out negation/off-topic rows with the runtime policy."""
    # ---- gates: held-out negation/off-topic negatives
    neg_eval = {"n": 0, "false_route": 0, "false_route_rate": 0.0,
                "by_subtype": {}, "limit": float(cfg.get("neg_frr_limit", 0.05))}
    if len(neg_holdout):
        Wn = np.asarray(head["W"], dtype=np.float64)
        bn = np.asarray(head["b"], dtype=np.float64)
        scores_neg = ((X_neg_hold - mu) / sd) @ Wn.T + bn
        probs_neg = th.softmax(scores_neg)
        order_neg = np.argsort(-probs_neg, axis=1)
        top_neg = order_neg[:, 0]
        p1_neg = probs_neg[np.arange(len(top_neg)), top_neg]
        p2_neg = (probs_neg[np.arange(len(top_neg)), order_neg[:, 1]]
                  if probs_neg.shape[1] > 1 else np.zeros(len(top_neg)))
        routed_neg = (top_neg != none_idx) & (p1_neg >= float(tau)) & (
            (p1_neg - p2_neg) >= float(margin_tau))
        # Runtime route() screens leading negations before the head is
        # consulted; the held-out negation rows are judged by the same
        # combined policy, while off-topic rows must be refused by the
        # head itself.
        runtime_routed = routed_neg.copy()
        try:
            from organ.semantic_route import _negated as _sr_negated
            for i, r in enumerate(neg_holdout):
                nrm = _normalize(r["text"]) or ""
                if _sr_negated(nrm):
                    runtime_routed[i] = False
        except Exception:
            pass
        neg_eval = {
            "n": len(neg_holdout),
            "false_route": int(runtime_routed.sum()),
            "false_route_rate": round(float(runtime_routed.mean()), 4),
            "raw_model_false_route": int(routed_neg.sum()),
            "raw_model_false_route_rate": round(float(routed_neg.mean()), 4),
            "by_subtype": {},
            "limit": float(cfg.get("neg_frr_limit", 0.05)),
        }
        for st in sorted({r.get("subtype", "other") for r in neg_holdout}):
            mask = np.array([r.get("subtype", "other") == st for r in neg_holdout])
            n_st = int(mask.sum())
            neg_eval["by_subtype"][st] = {
                "n": n_st,
                "false_route": int(runtime_routed[mask].sum()),
                "false_route_rate": round(
                    float(runtime_routed[mask].sum()) / max(1, n_st), 4),
            }
        if float(runtime_routed.mean()) > float(neg_eval["limit"]):
            reasons.append(
                "negation/off-topic held-out false-route rate %s > %s"
                % (round(float(runtime_routed.mean()), 4), float(neg_eval["limit"]))
            )

    return {"neg_eval": neg_eval}


def _train_new_head(cache_path, cfg, covered_old, desired, feat, feat_device, finish, missing_classes, normalize_text, np, old_classes, old_head, old_margin, old_tau, rebuild, removed_classes, th, tool_map):
    """One branch of retrain, moved out verbatim."""
    def _early(*args, **kwargs):
        return {"_early": finish(*args, **kwargs)}
    synth = []
    missing_by_tool = {}
    synth_classes = (set(desired) - {"none:none"}) if rebuild else set(missing_classes)
    for cls in synth_classes:
        t, a = cls.split(":", 1)
        missing_by_tool.setdefault(t, []).append(a)
    for t in sorted(missing_by_tool):
        spec = tool_map[t]
        new_tool = t not in covered_old
        rows_t = synthesize_spec_examples(
            spec,
            per_action=int(cfg["per_action_examples"]),
            include_negatives=True,
            kw_aug=int(cfg.get("kw_aug_per_base", 0)),
        )
        want = set(missing_by_tool[t])
        for r in rows_t:
            if r["source"] == "spec_synthesis":
                if r["tool"] == t and r["action"] in want:
                    synth.append(r)
            elif r["source"] == "spec_synthesis_negative":
                synth.append(r)
    old_norms = set()
    # The old fit texts are known once features are loaded; build the
    # simple normalized set from the data files lazily below.
    train = feat.read_rows("train.jsonl")
    val = feat.read_rows("val.jsonl")
    val_texts = [r["text"] for r in val]
    neg_rows = th.build_polarity_negatives(train, val_texts)
    aug_rows, aug_stats = th.build_augmented(train, val_texts)
    fit_base = train + neg_rows
    old_fit_rows_all = fit_base + aug_rows
    desired_set = set(desired)
    old_fit_rows = [
        r for r in old_fit_rows_all
        if "%s:%s" % (r["tool"], r["action"]) in desired_set
    ]
    for t in [r["text"] for r in old_fit_rows] + val_texts:
        n = normalize_text(t)
        if n:
            old_norms.add(n)
    synth = [r for r in synth if normalize_text(r["text"]) not in old_norms]
    if not synth:
        return _early(
            "rejected",
            swapped=False,
            reasons=["no synthetic examples could be generated for the "
                     "missing tools/actions"],
        )

    hold_mod = max(2, int(cfg["holdout_mod"]))
    holdout = []
    neg_holdout = []
    new_train = []
    seen_new = set()
    for r in synth:
        norm = normalize_text(r["text"])
        if not norm or norm in seen_new:
            continue
        seen_new.add(norm)
        if r["source"] == "spec_synthesis" \
                and (_family_index(r["template_family"]) % hold_mod) == hold_mod - 1:
            holdout.append(r)
        elif r["source"] == "spec_synthesis_negative" \
                and (_family_index(r["template_family"]) % hold_mod) == hold_mod - 1:
            neg_holdout.append(r)
        else:
            new_train.append(r)
    need = set(synth_classes)
    have_train = {"%s:%s" % (r["tool"], r["action"]) for r in new_train}
    missing_after = sorted(need - have_train)
    for cls in missing_after:
        t, a = cls.split(":", 1)
        moved = [r for r in holdout if r["tool"] == t and r["action"] == a]
        if moved:
            holdout.remove(moved[0])
            new_train.append(moved[0])
            have_train.add(cls)
    still_missing = sorted(need - have_train)
    if still_missing:
        return _early(
            "rejected",
            swapped=False,
            reasons=["synthetic examples missing for classes: %s"
                     % ", ".join(still_missing)],
        )

    new_texts = ([r["text"] for r in new_train]
                 + [r["text"] for r in holdout]
                 + [r["text"] for r in neg_holdout])
    X_new = _embed_texts(feat, new_texts, device=feat_device)
    X_new_train = X_new[:len(new_train)]
    X_hold = X_new[len(new_train):len(new_train) + len(holdout)]
    X_neg_hold = X_new[len(new_train) + len(holdout):]

    old_texts_all = [r["text"] for r in old_fit_rows] + val_texts
    X_old_all = _load_old_features(feat, old_texts_all, cache_path)
    n_fit_old = len(old_fit_rows)
    X_fit_old = X_old_all[:n_fit_old]
    X_val = X_old_all[n_fit_old:]

    fit_rows = old_fit_rows + new_train
    X_fit = np.vstack([X_fit_old, X_new_train]) if len(new_train) else X_fit_old
    y_fit = ["%s:%s" % (r["tool"], r["action"]) for r in fit_rows]
    classes = list(desired)
    cls_idx = {c: i for i, c in enumerate(classes)}
    true_fit = np.array([cls_idx[c] for c in y_fit], dtype=np.int64)
    none_idx = cls_idx["none:none"]
    texts_fit = [r["text"] for r in fit_rows]

    # ---- standardization and frozen old class rows
    mu = np.asarray(old_head["mu"], dtype=np.float64)
    sd = np.asarray(old_head["sd"], dtype=np.float64)
    old_idx_map = {c: i for i, c in enumerate(old_classes)}
    fixed_idx = []
    fixed_W = []
    fixed_b = []
    old_W_arr = np.asarray(old_head["W"], dtype=np.float64)
    old_b_arr = np.asarray(old_head["b"], dtype=np.float64)
    for ci, c in enumerate(classes):
        if c in old_idx_map:
            fixed_idx.append(ci)
            fixed_W.append(old_W_arr[old_idx_map[c]])
            fixed_b.append(old_b_arr[old_idx_map[c]])
    frozen = None
    if fixed_idx and not rebuild:
        frozen = {"idx": fixed_idx,
                  "W": np.asarray(fixed_W, dtype=np.float32),
                  "b": np.asarray(fixed_b, dtype=np.float32)}
    if len(classes) <= int(cfg.get("auto_weights_max_classes", 24)):
        weights_power = 0.75 if cfg.get("weights_power") == "auto" \
            else float(cfg.get("weights_power", 0.0))
    else:
        weights_power = 0.0 if cfg.get("weights_power") == "auto" \
            else float(cfg.get("weights_power", 0.0))

    # ---- train-only grouped CV for thresholds (val never used for tuning)
    folds, fold_sizes, nfam = th.group_folds(
        [r["template_family"] for r in fit_rows],
        k=int(cfg["cv_folds"]),
    )
    oof = np.zeros((len(fit_rows), len(classes)), dtype=np.float64)
    for j in range(int(cfg["cv_folds"])):
        tr_idx = [i for i, f in enumerate(folds) if f != j]
        te_idx = [i for i, f in enumerate(folds) if f == j]
        w = th.class_weights([y_fit[i] for i in tr_idx], classes,
                             float(weights_power)) if weights_power > 0 else None
        hf = _fit_head(
            X_fit[tr_idx], [y_fit[i] for i in tr_idx], classes,
            mu, sd, cfg, weights=w, frozen=frozen,
        )
        oof[te_idx] = th.scores_of(hf, X_fit[te_idx])
    probs, pred, _none = th.probs_and_idx(oof, classes, texts_fit)
    tau, margin_tau, cv_metrics = _select_policy(
        probs, pred, true_fit, none_idx, th,
        abstain_pos_limit=float(cfg.get("cv_abstain_pos_limit", 0.30)),
        frr_limit=float(cfg.get("cv_frr_limit", 0.05)),
        routed_rate_floor=float(cfg.get("routed_rate_floor", 0.70)),
    )
    cv_metrics.update({
        "k_folds": int(cfg["cv_folds"]), "families": nfam,
        "fold_sizes": fold_sizes,
        "weights_power": float(weights_power),
        "recall@3": round(th.recall_at_k(true_fit, oof), 4),
    })
    # Small incremental adds keep the already-calibrated policy of
    # the old artifact (with a small margin slack for the extra
    # softmax classes). OOF rows for frozen classes are in-sample, so
    # their confidence is optimistic and OOF thresholds would abstain
    # too much on held-out val families.
    inherited_policy = False
    if (
        0 < len(missing_classes) <= max(4, len(old_classes) // 10)
        and 0.0 < old_tau <= 1.0
    ):
        tau = float(old_tau)
        margin_tau = max(0.0, float(old_margin) * 0.90)
        cv_metrics = th.decision_metrics(
            probs, pred, true_fit, none_idx, tau, margin_tau,
        )
        cv_metrics["routed_rate_positives"] = round(
            1.0 - float(cv_metrics.get("abstention_rate_positives", 0.0)), 4)
        cv_metrics["feasible_ideal"] = True
        cv_metrics["tau"] = float(tau)
        cv_metrics["margin_tau"] = float(margin_tau)
        cv_metrics["inherited_old_thresholds"] = True
        cv_metrics["k_folds"] = int(cfg["cv_folds"])
        cv_metrics["families"] = nfam
        cv_metrics["fold_sizes"] = fold_sizes
        cv_metrics["weights_power"] = float(weights_power)
        cv_metrics["recall@3"] = round(th.recall_at_k(true_fit, oof), 4)
        inherited_policy = True

    # ---- final head on all fit rows (old class rows frozen)
    w_full = th.class_weights(y_fit, classes, float(weights_power)) \
        if weights_power > 0 else None
    head = _fit_head(
        X_fit, y_fit, classes, mu, sd, cfg,
        weights=w_full, frozen=frozen,
    )
    head["classes"] = classes
    W = np.asarray(head["W"], dtype=np.float64)
    b = np.asarray(head["b"], dtype=np.float64)

    # ---- gates: frozen val rows whose classes still exist (old classes)
    keep = set(classes)
    idx_rows = [i for i, r in enumerate(val)
                if "%s:%s" % (r["tool"], r["action"]) in keep]
    val_sub = [val[i] for i in idx_rows]
    X_val_sub = X_val[idx_rows]
    ta_val = [f"{r['tool']}:{r['action']}" for r in val_sub]
    base_metrics = _metrics_for(
        old_head, X_val_sub, val_sub, ta_val,
        old_head["classes"], old_tau, old_margin, th, feat,
    )
    cand_metrics = _metrics_for(
        {"W": W, "b": b, "mu": mu, "sd": sd},
        X_val_sub, val_sub, ta_val, classes, tau, margin_tau, th, feat,
    )
    reasons = _val_gate_reasons(base_metrics, cand_metrics, cfg)

    # ---- gates: held-out synthetic templates for the new classes
    new_eval = {"n": 0, "top1": None, "recall@3": None, "checks": {}}
    if holdout:
        Wn = np.asarray(head["W"], dtype=np.float64)
        bn = np.asarray(head["b"], dtype=np.float64)
        scores_h = ((X_hold - mu) / sd) @ Wn.T + bn
        probs_h = th.softmax(scores_h)
        pred_h = probs_h.argmax(1)
        true_h = np.array([cls_idx[f"{r['tool']}:{r['action']}"] for r in holdout],
                          dtype=np.int64)
        top1 = float((pred_h == true_h).mean())
        rec3 = th.recall_at_k(true_h, scores_h, k=3)
        new_eval = {
            "n": len(holdout),
            "top1": round(top1, 4),
            "recall@3": round(rec3, 4),
            "classes": sorted({f"{r['tool']}:{r['action']}" for r in holdout}),
        }
        if top1 < float(cfg["new_tool_top1_min"]):
            reasons.append(
                "new-tool held-out top-1 %s < %s"
                % (round(top1, 4), float(cfg["new_tool_top1_min"]))
            )
        if rec3 < float(cfg["new_tool_recall3_min"]):
            reasons.append(
                "new-tool held-out recall@3 %s < %s"
                % (round(rec3, 4), float(cfg["new_tool_recall3_min"]))
            )
    else:
        if missing_classes:
            reasons.append("no held-out synthetic templates for the new classes")

    _neg = _negatives_gate(X_neg_hold, cfg, head, margin_tau, mu, neg_holdout, none_idx, np, reasons, sd, tau, th)
    neg_eval = _neg["neg_eval"]
    gates = {
        "val": {"baseline": base_metrics, "candidate": cand_metrics},
        "new_tool": new_eval,
        "negatives": neg_eval,
        "removed_classes": removed_classes,
        "passed": not reasons,
        "reasons": reasons,
    }
    synth_info = {
        "rows_total": len(synth), "train": len(new_train),
        "holdout": len(holdout),
        "neg_holdout": len(neg_holdout),
        "split": {"train": len(new_train), "holdout": len(holdout),
                  "neg_holdout": len(neg_holdout)},
    }
    n_new_train = len(new_train)
    n_holdout = len(holdout)
    fit_rows_n = len(fit_rows)
    neg_n = len(neg_rows)
    classes_len = len(classes)
    return {
        "W": W,
        "aug_stats": aug_stats,
        "base_metrics": base_metrics,
        "cand_metrics": cand_metrics,
        "classes": classes,
        "cv_metrics": cv_metrics,
        "fit_rows_n": fit_rows_n,
        "gates": gates,
        "head": head,
        "hold_mod": hold_mod,
        "margin_tau": margin_tau,
        "n_holdout": n_holdout,
        "n_new_train": n_new_train,
        "neg_n": neg_n,
        "reasons": reasons,
        "synth_info": synth_info,
        "tau": tau,
        "weights_power": weights_power,
    }


def retrain(tools, artifact_path=DEFAULT_ARTIFACT, out_dir=None, gate_config=None,
            cache_path=None, mcp_tools=None):
    """Retrain the head for missing tools/actions, gate it, swap atomically.

    Returns a dict with status: "up_to_date", "swapped", "rejected" or
    "error", the gate report and the reasons for any rejection. Never raises;
    a rejected/errored run leaves ``artifact_path`` byte-identical.
    """
    out_dir = out_dir or DEFAULT_OUT_DIR
    cfg = dict(DEFAULT_GATE_CONFIG)
    if gate_config:
        cfg.update(gate_config)
    started = time.time()
    report = {
        "state": "running",
        "started_unix": int(started),
        "artifact": os.path.abspath(artifact_path),
        "out_dir": os.path.abspath(out_dir),
        "pid": os.getpid(),
    }
    try:
        os.makedirs(out_dir, exist_ok=True)
        _write_status(out_dir, report)
    except OSError:
        pass

    def finish(state, **kw):
        report.update(kw)
        report["state"] = state
        report["finished_unix"] = int(time.time())
        report["wall_s"] = round(time.time() - started, 2)
        try:
            _write_status(out_dir, report)
        except OSError:
            pass
        report["status"] = state
        return report

    try:
        from organ.semantic_route import (
            normalize_text,
            sha256_file,
            _load_head,
            _verify_ckpt_binding,
        )

        import numpy as np

        mcp_map = mcp_tool_specs(mcp_tools) if mcp_tools else {}
        tool_map = _as_tool_map(tools)
        tool_map.update({k: v for k, v in mcp_map.items()
                         if k not in tool_map})
        report["mcp_tools"] = sorted(mcp_map)
        classes_old, meta_old = _load_artifact_meta(artifact_path)
        cov = _coverage(meta_old, classes_old, tool_map)
        digest = registry_digest(tool_map)

        desired = {"none:none"}
        for t, spec in sorted(tool_map.items()):
            for a in sorted(str(x) for x in (spec.get("actions") or [])):
                if a:
                    desired.add("%s:%s" % (t, a))
        desired = sorted(desired)
        missing_classes = sorted(set(desired) - set(classes_old))
        removed_classes = sorted(set(classes_old) - set(desired))
        covered_old = set(_covered(meta_old, classes_old))
        missing_tools = sorted(t for t in tool_map if t not in covered_old)
        missing_actions = {}
        for t in sorted(tool_map):
            if t in missing_tools:
                continue
            for a in sorted(str(x) for x in (tool_map[t].get("actions") or [])):
                if "%s:%s" % (t, a) not in set(classes_old):
                    missing_actions.setdefault(t, []).append(a)
        report["digest"] = digest
        report["missing_tools"] = missing_tools
        report["missing_actions"] = missing_actions
        report["missing_classes"] = missing_classes
        report["removed_classes"] = removed_classes

        rebuild = bool(cfg.get("full_rebuild", False))
        if (
            not missing_classes
            and not removed_classes
            and not rebuild
            and meta_old.get("registry_digest") == digest
        ):
            return finish("up_to_date", swapped=False, training_ran=False,
                          reasons=[])

        cap = cfg.get("max_new_classes")
        if cap is not None and int(cap) > 0 \
                and len(missing_classes) > int(cap):
            return finish(
                "rejected",
                swapped=False,
                reasons=["too many missing classes: %d > %d"
                         % (len(missing_classes), int(cap))],
            )
        if missing_classes and not torch_available():
            # Honest outcome: the head cannot be trained here, and saying
            # "error" with a torch traceback made an absent dependency look
            # like a broken artifact. The artifact is left byte-identical.
            return finish(
                "skipped", swapped=False, skipped=True, training_ran=False,
                torch_available=False,
                reasons=["torch is not installed; %d new class(es) were not "
                         "trained" % len(missing_classes)],
            )

        feat, th = _import_pilot()
        feat_device = _feature_device(cfg)
        report["feature_device"] = feat_device
        old_head = _head_from_artifact(artifact_path, th)
        old_tau = float(old_head["threshold"])
        old_margin = float(old_head["margin"])
        old_classes = list(classes_old)

        # ---- no new classes: prune removed classes / refresh metadata digest
        if not missing_classes and not rebuild:
            _st = _refresh_head(cfg, desired, feat, feat_device, np, old_classes, old_head, old_margin, old_tau, removed_classes, th)
            if "_early" in _st:
                return _st["_early"]
            (W, aug_stats, base_metrics, cand_metrics, classes, cv_metrics, fit_rows_n, gates, head, hold_mod, margin_tau, n_holdout, n_new_train, neg_n, reasons, synth_info, tau, weights_power) = (_st["W"], _st["aug_stats"], _st["base_metrics"], _st["cand_metrics"], _st["classes"], _st["cv_metrics"], _st["fit_rows_n"], _st["gates"], _st["head"], _st["hold_mod"], _st["margin_tau"], _st["n_holdout"], _st["n_new_train"], _st["neg_n"], _st["reasons"], _st["synth_info"], _st["tau"], _st["weights_power"])
        else:
            _st = _train_new_head(cache_path, cfg, covered_old, desired, feat, feat_device, finish, missing_classes, normalize_text, np, old_classes, old_head, old_margin, old_tau, rebuild, removed_classes, th, tool_map)
            if "_early" in _st:
                return _st["_early"]
            (W, aug_stats, base_metrics, cand_metrics, classes, cv_metrics, fit_rows_n, gates, head, hold_mod, margin_tau, n_holdout, n_new_train, neg_n, reasons, synth_info, tau, weights_power) = (_st["W"], _st["aug_stats"], _st["base_metrics"], _st["cand_metrics"], _st["classes"], _st["cv_metrics"], _st["fit_rows_n"], _st["gates"], _st["head"], _st["hold_mod"], _st["margin_tau"], _st["n_holdout"], _st["n_new_train"], _st["neg_n"], _st["reasons"], _st["synth_info"], _st["tau"], _st["weights_power"])

        report["gates"] = gates
        report["cv"] = cv_metrics
        if synth_info is not None:
            report["synthetic"] = synth_info

        # ---- build new artifact meta (same schema as the runtime loader expects)
        meta = copy.deepcopy(meta_old)
        meta["version"] = 3
        meta["classes"] = classes
        meta["tools"] = sorted({c.split(":", 1)[0] for c in classes if c != "none:none"})
        meta["class_digest"] = hashlib.sha256("\n".join(classes).encode("utf-8")).hexdigest()
        meta["registry_digest"] = digest
        ckpt = DEFAULT_CKPT
        binding = {
            "path": os.path.relpath(ckpt, _REPO),
            "sha256": sha256_file(ckpt),
            "size": os.path.getsize(ckpt),
        }
        meta["ckpt_binding"] = binding
        meta.setdefault("feature_spec", {})
        meta["decision_policy"] = dict(meta.get("decision_policy") or {})
        meta["decision_policy"]["tau"] = float(tau)
        meta["decision_policy"]["margin_tau"] = float(margin_tau)
        meta["threshold_selection"] = {
            "inherited_old_thresholds": bool((cv_metrics or {}).get("inherited_old_thresholds", False)),
            "method": "grouped %d-fold CV over template_family on TRAIN only "
                      "(val never used to tune) with routed-rate floor %.2f"
                      % (int(cfg["cv_folds"]), float(cfg.get("routed_rate_floor", 0.70))),
            "objective": "max conditional accuracy with FRR<=%.3f, abstain_pos<=%.3f, routed_rate>=%.2f; otherwise best FRR-feasible point"
                         % (float(cfg.get("cv_frr_limit", 0.05)),
                            float(cfg.get("cv_abstain_pos_limit", 0.30)),
                            float(cfg.get("routed_rate_floor", 0.70))),
            "cv": cv_metrics,
        }
        training = dict(meta.get("training") or {})
        training.update({
            "steps": int(cfg["steps"]), "lr": float(cfg["lr"]),
            "weight_decay": float(cfg["weight_decay"]), "seed": int(cfg["seed"]),
            "weights_power": float(weights_power) if isinstance(weights_power, (int, float)) else str(weights_power),
            "num_classes": len(classes), "feature_dim": int(W.shape[1]),
            "autotrain_frozen_old_rows": len(old_classes) if not missing_classes else len(classes) - len(missing_classes),
        })
        if missing_classes:
            training.update({
                "train_rows_total": fit_rows_n,
                "autotrain_added_rows": n_new_train,
                "autotrain_holdout_rows": n_holdout,
                "autotrain_missing_tools": missing_tools,
                "autotrain_missing_actions": missing_actions,
                "autotrain_augmentation_stats": aug_stats,
                "autotrain_polarity_negatives": neg_n,
            })
        meta["training"] = training
        meta["created_unix"] = int(meta_old.get("created_unix", time.time()))
        meta["updated_unix"] = int(time.time())
        meta["autotrain"] = {
            "registry_digest": digest,
            "missing_tools": missing_tools,
            "missing_actions": missing_actions,
            "missing_classes": missing_classes,
            "removed_classes": removed_classes,
            "synthetic_rows_train": n_new_train,
            "synthetic_rows_holdout": n_holdout,
            "holdout_mod": hold_mod,
            "gates_passed": not reasons,
            "feature_cache": os.path.relpath(cache_path or FEATURE_CACHE, _REPO),
            "train_backend": head.get("backend", "torch"),
            "feature_device": feat_device,
        }

        # ---- write temp artifact, validate it with the runtime loader, then swap
        tmp = _write_artifact(artifact_path, head, meta)
        try:
            parsed = _load_head(tmp)
            _verify_ckpt_binding(parsed["ckpt_binding"], ckpt)
        except Exception as exc:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return finish(
                "rejected", swapped=False,
                reasons=["candidate artifact failed runtime validation: %s" % exc],
            )
        if reasons:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return finish("rejected", swapped=False, reasons=reasons)

        os.makedirs(out_dir, exist_ok=True)
        backup = os.path.join(
            out_dir, "rollback_%s_%d.npz"
            % (os.path.splitext(os.path.basename(artifact_path))[0], int(time.time()))
        )
        try:
            shutil.copyfile(artifact_path, backup)
        except Exception as exc:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return finish("rejected", swapped=False,
                          reasons=["could not write rollback copy: %s" % exc])
        try:
            os.replace(tmp, artifact_path)
        except Exception as exc:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return finish("rejected", swapped=False,
                          reasons=["atomic replace failed: %s" % exc])
        report["rollback_path"] = backup
        report["old_sha256"] = _sha256_file(backup)
        report["new_sha256"] = _sha256_file(artifact_path)
        report["runtime_reloaded"] = _notify_runtime_reload()
        # core fields plus legacy keys used by existing tests when present
        kw = dict(
            swapped=True, reasons=[], training_ran=True,
            artifact_bytes=os.path.getsize(artifact_path),
            classes=len(classes),
            new_classes=sorted(set(missing_classes)),
            removed_classes=sorted(set(removed_classes)),
            tau=float(tau), margin_tau=float(margin_tau),
            train_backend=head.get("backend", "torch"),
            feature_device=feat_device,
        )
        if missing_classes:
            kw.update(candidate_val=cand_metrics, baseline_val=base_metrics)
        return finish("swapped", **kw)
    except Exception as exc:
        import traceback

        if _missing_torch(exc):
            return finish("skipped", swapped=False, skipped=True,
                          training_ran=False, torch_available=False,
                          reasons=["torch is not installed; the semantic "
                                   "head was not trained"])
        return finish("error", swapped=False, reasons=["%s: %s" % (type(exc).__name__, exc)],
                      traceback=traceback.format_exc())


def rollback(artifact_path, backup_path):
    """Atomically restore a previous artifact from a rollback copy."""
    try:
        if not os.path.exists(backup_path):
            return {"status": "error", "error": "backup missing", "swapped": False}
        tmp = "%s.rollback.%d.%s.npz" % (artifact_path, os.getpid(), uuid.uuid4().hex[:8])
        shutil.copyfile(backup_path, tmp)
        os.replace(tmp, artifact_path)
        runtime_reloaded = _notify_runtime_reload()
        return {"status": "restored", "swapped": True, "artifact": artifact_path,
                "sha256": _sha256_file(artifact_path),
                "runtime_reloaded": runtime_reloaded}
    except Exception as exc:
        return {"status": "error", "error": str(exc), "swapped": False}


def _notify_runtime_reload():
    """Drop the runtime's cached head after a swap or rollback.

    Only touches the module when it is already imported. If it is not loaded
    yet the next import reads the new artifact anyway, so this never imports
    anything and costs nothing on a process that does not use the router.
    """
    mod = sys.modules.get("organ.semantic_route")
    if mod is None:
        return False
    fn = getattr(mod, "reset_cache", None)
    if fn is None:
        return False
    try:
        fn()
        return True
    except Exception:
        return False
