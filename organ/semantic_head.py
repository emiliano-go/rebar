"""Feature embedding, head fitting and policy selection for semantic autotraining."""
from __future__ import annotations
from .semantic_spec import FEATURE_CACHE, _PILOT, _REPO
import json
import math
import os
import sys
import time
import uuid



# ----------------------------------------------------------- retrain helpers
def _atomic_write_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex[:8])
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _status_path(out_dir):
    return os.path.join(out_dir, "status.json")


def _write_status(out_dir, payload):
    payload = dict(payload)
    payload.setdefault("updated_unix", int(time.time()))
    _atomic_write_json(_status_path(out_dir), payload)


def _import_pilot():
    if _PILOT not in sys.path:
        sys.path.insert(0, _PILOT)
    sys.path.insert(0, _REPO)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import features as feat
    import train_head as th

    return feat, th


def _load_old_features(feat, texts_all, cache_path):
    import numpy as np

    key = feat.sha256_texts(list(texts_all))
    path = cache_path or FEATURE_CACHE
    if os.path.exists(path):
        try:
            with np.load(path, allow_pickle=False) as z:
                if (
                    "cache_key" in z.files
                    and str(z["cache_key"]) == key
                    and z["X"].shape == (len(texts_all), 256)
                ):
                    return z["X"].astype(np.float64)
        except Exception:
            pass
    # Cache miss: recompute old features (slow; measured in REPORT_autotrain.md).
    return feat.embed_route_features(list(texts_all))


def _feature_device(cfg):
    """Resolve the decoder device for live embedding: cpu or cuda.

    Only the explicit cuda/gpu request can leave the CPU; it falls back to
    CPU when torch sees no CUDA device (hardware fallback, never an error).
    """
    want = str((cfg or {}).get("feature_device", "cpu") or "cpu").strip().lower()
    if want in ("cuda", "gpu", "torch-gpu"):
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"
    return "cpu"


def _embed_texts(feat, texts, device="cpu"):
    import numpy as np

    if not texts:
        return np.zeros((0, 256), dtype=np.float64)
    model, cap = feat.load_decoder()
    try:
        return feat.embed_route_features(list(texts), model, cap, device=device)
    finally:
        cap.close()


def _train_backend(cfg):
    """Resolve the head-fit backend, falling back on unavailable hardware.

    rust -> core-rs when its library is built (else torch); numpy -> the
    torch-free CPU port; torch-gpu -> CUDA when torch sees a device (else
    CPU); auto -> rust when available, else torch.
    """
    want = str((cfg or {}).get("train_backend", "auto") or "auto").strip().lower()
    if want in ("cuda", "gpu", "torch-gpu", "torch_gpu"):
        return "torch-gpu"
    if want == "rust":
        try:
            from organ.head_train import rust_available

            if rust_available():
                return "rust"
        except Exception:
            pass
        return "torch"
    if want == "numpy":
        return "numpy"
    if want in ("torch", "torch-cpu", "torch_cpu", "cpu"):
        return "torch"
    try:
        from organ.head_train import rust_available

        if rust_available():
            return "rust"
    except Exception:
        pass
    return "torch"


def _family_index(family):
    tail = str(family).rsplit(":", 1)[-1]
    try:
        return int(tail)
    except Exception:
        return 0


def _metrics_for(head, X, rows, ta_class, classes, tau, margin, th, feat):
    """Val metrics using the runtime policy (thresholds + polarity screen)."""
    import numpy as np

    W = np.asarray(head["W"], dtype=np.float64)
    b = np.asarray(head["b"], dtype=np.float64)
    mu = np.asarray(head["mu"], dtype=np.float64)
    sd = np.asarray(head["sd"], dtype=np.float64)
    scores = ((X - mu) / sd) @ W.T + b
    texts = [r["text"] for r in rows]
    probs, pred, none_idx = th.probs_and_idx(scores, classes, texts)
    cls_idx = {c: i for i, c in enumerate(classes)}
    true_idx = np.array([cls_idx[c] for c in ta_class], dtype=np.int64)
    routed = th.routed_mask(probs, pred, none_idx, tau, margin)
    pos = true_idx != none_idx
    neg = ~pos
    pred_ok = pred == true_idx
    n_pos = max(1, int(pos.sum()))
    n_neg = max(1, int(neg.sum()))
    n_routed = int(routed.sum())
    out = {
        "all_top1": round(float((pred == true_idx).mean()), 4),
        "positives_top1": round(float(pred_ok[pos].mean()), 4) if pos.any() else 0.0,
        "conditional_top1": round(float(pred_ok[routed].mean()), 4) if n_routed else 0.0,
        "conditional_tool_top1": 0.0,
        "routed": n_routed,
        "routed_precision": round(float((routed & pred_ok).sum() / n_routed), 4) if n_routed else 0.0,
        "routing_recall_positives": round(float((routed & pos & pred_ok).sum() / n_pos), 4),
        "false_route_rate": round(float((routed & neg).sum() / n_neg), 4),
        "abstention_rate_positives": round(float((~routed & pos).sum() / n_pos), 4),
        "tau": float(tau),
        "margin_tau": float(margin),
    }
    if n_routed:
        pt = np.array([classes[i].split(":", 1)[0] for i in pred[routed]])
        tt = np.array([classes[int(i)].split(":", 1)[0] for i in true_idx[routed]])
        out["conditional_tool_top1"] = round(float((pt == tt).mean()), 4)
    return out


def _head_from_artifact(path, th):
    """Load W,b,mu,sd,classes and policy from an artifact for baseline eval."""
    import numpy as np
    from organ.semantic_route import _load_head

    head = _load_head(path)
    return {
        "W": np.asarray(head["W"], dtype=np.float64),
        "b": np.asarray(head["b"], dtype=np.float64),
        "mu": np.asarray(head["mu"], dtype=np.float64),
        "sd": np.asarray(head["sd"], dtype=np.float64),
        "classes": list(head["classes"]),
        "threshold": head["threshold"],
        "margin": head["margin"],
        "meta": head["meta"],
    }


def _write_artifact(path, head, meta):
    import numpy as np

    tmp = "%s.tmp.%d.%s.npz" % (path, os.getpid(), uuid.uuid4().hex[:8])
    with open(tmp, "wb") as fh:
        np.savez(
            fh,
            W=np.asarray(head["W"], dtype=np.float32),
            b=np.asarray(head["b"], dtype=np.float32),
            mu=np.asarray(head["mu"], dtype=np.float32),
            sd=np.asarray(head["sd"], dtype=np.float32),
            classes=np.array([str(c) for c in head["classes"]]),
            meta=np.array(json.dumps(meta, sort_keys=True)),
        )
        fh.flush()
        os.fsync(fh.fileno())
    return tmp


def _train_head_frozen(X, y, classes, mu, sd, steps, lr, wd, seed,
                       weights=None, frozen=None, device="cpu"):
    """Linear softmax head with optional frozen class rows (incremental add).

    Standardization uses the supplied ``mu``/``sd`` so old class rows keep
    exactly the scores they had in the previous artifact. ``frozen`` is a dict
    with ``idx`` (class indices), ``W`` and ``b`` (rows in that index order).
    ``device`` is "cpu" or "cuda" (torch decides whether the GPU exists).
    """
    import numpy as np
    import torch
    import torch.nn as nn

    torch.manual_seed(int(seed))
    dev = torch.device(device)
    mu = np.asarray(mu, dtype=np.float64)
    sd = np.asarray(sd, dtype=np.float64)
    Xt = torch.tensor(((X - mu) / sd).astype(np.float32), dtype=torch.float32).to(dev)
    idx = {c: i for i, c in enumerate(classes)}
    yt = torch.tensor([idx[c] for c in y], dtype=torch.long).to(dev)
    net = nn.Linear(X.shape[1], len(classes)).to(dev)
    fidx = fW = fb = None
    if frozen is not None and len(frozen.get("idx", [])):
        fidx = torch.tensor(frozen["idx"], dtype=torch.long, device=dev)
        fW = torch.tensor(np.asarray(frozen["W"], dtype=np.float32), dtype=torch.float32, device=dev)
        fb = torch.tensor(np.asarray(frozen["b"], dtype=np.float32), dtype=torch.float32, device=dev)
        with torch.no_grad():
            net.weight.data[fidx] = fW
            net.bias.data[fidx] = fb
    opt = torch.optim.Adam(net.parameters(), lr=float(lr), weight_decay=float(wd))
    if weights is not None:
        weights = torch.as_tensor(weights, dtype=torch.float32, device=dev)
        lossf = nn.CrossEntropyLoss(weight=weights, reduction="none")
    else:
        lossf = nn.CrossEntropyLoss()
    for _ in range(int(steps)):
        opt.zero_grad()
        logits = net(Xt)
        loss = lossf(logits, yt)
        if weights is not None:
            loss = loss.mean()
        loss.backward()
        opt.step()
        if fidx is not None:
            with torch.no_grad():
                net.weight.data[fidx] = fW
                net.bias.data[fidx] = fb
    W = net.weight.detach().cpu().numpy().astype(np.float32)
    b = net.bias.detach().cpu().numpy().astype(np.float32)
    return {
        "W": W, "b": b,
        "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
        "classes": list(classes),
        "backend": "torch-gpu" if dev.type == "cuda" else "torch",
    }


def _fit_head(X, y, classes, mu, sd, cfg, weights=None, frozen=None):
    """Train one head with the configured backend; degrade, never crash.

    ``backend`` in the returned head records which implementation actually
    ran after fallbacks (rust -> torch when core-rs is unavailable,
    torch-gpu -> torch on CPU when CUDA is not there).
    """
    import numpy as np

    backend = _train_backend(cfg)
    fallback_reason = None
    steps = int(cfg["steps"])
    lr = float(cfg["lr"])
    wd = float(cfg["weight_decay"])
    seed = int(cfg["seed"])
    if backend in ("rust", "numpy"):
        from organ import head_train

        w = None if weights is None else np.asarray(
            weights.detach().cpu().numpy() if hasattr(weights, "detach") else weights,
            dtype=np.float32)
        try:
            if backend == "rust":
                head = head_train.train_rust(
                    X, y, classes, mu, sd, steps, lr, wd, seed, weights=w,
                    frozen=frozen, threads=int(cfg.get("rust_threads") or 0))
            else:
                head = head_train.train_numpy(
                    X, y, classes, mu, sd, steps, lr, wd, seed, weights=w,
                    frozen=frozen)
            head["backend"] = backend
            return head
        except Exception as exc:
            # The Rust library is a build artifact: an unbuilt/incompatible
            # one must not fail a retrain the torch path could finish.
            if backend != "rust":
                raise
            backend = "torch"
            fallback_reason = str(exc)
    device = "cpu"
    if backend == "torch-gpu":
        try:
            import torch

            if torch.cuda.is_available():
                device = "cuda"
        except Exception:
            device = "cpu"
    head = _train_head_frozen(
        X, y, classes, mu, sd, steps, lr, wd, seed,
        weights=weights, frozen=frozen, device=device)
    if backend == "torch-gpu":
        head["backend"] = "torch-gpu" if device == "cuda" else "torch"
    if fallback_reason:
        head["backend_fallback"] = fallback_reason
    return head


def _select_policy(probs, pred, true_idx, none_idx, th, abstain_pos_limit=0.30,
                   frr_limit=0.05, routed_rate_floor=0.70):
    """Choose (tau, margin_tau) on OOF probabilities with a routed-rate floor.

    Absolute probability alone is not comparable across a growing class space,
    so the search uses both the top-1 probability and the top1-top2 margin and
    prefers the highest conditional accuracy while (a) keeping false routes of
    negatives <= ``frr_limit`` and (b) routing at least ``routed_rate_floor``
    of positives. When no point meets both limits it degrades to the best
    false-route-feasible point (and only then to lowest FRR) instead of
    defaulting to an impossible 0.9/0.9 threshold.
    """
    import numpy as np

    p = probs.max(axis=1)
    if probs.shape[1] > 1:
        part = np.partition(probs, -2, axis=1)
        margin = part[:, -1] - part[:, -2]
    else:
        margin = p
    pos = true_idx != none_idx
    neg = ~pos
    not_none = pred != none_idx
    pred_ok = pred == true_idx
    n_pos = max(1, int(pos.sum()))
    n_neg = max(1, int(neg.sum()))
    floor = max(1.0 - float(abstain_pos_limit),
                1.0 - float(abstain_pos_limit))
    if routed_rate_floor is not None:
        floor = max(floor, float(routed_rate_floor))
    floor = min(1.0, max(0.0, floor))
    tau_grid = np.round(np.arange(0.02, 0.92, 0.02), 4)
    m_grid = np.round(np.arange(0.0, 0.92, 0.02), 4)
    best_ideal = None
    best_frr = None
    best_any = None
    for tau in tau_grid:
        p_ok = not_none & (p >= tau)
        for mtau in m_grid:
            routed = p_ok & (margin >= mtau)
            r_pos = routed & pos
            routed_pos = int(r_pos.sum())
            abst_pos = 1.0 - routed_pos / n_pos
            frr = float((routed & neg).sum() / n_neg)
            tp = int((r_pos & pred_ok).sum())
            fp = int((routed & ~(pos & pred_ok)).sum())
            fn = int((pos & ~(routed & pred_ok)).sum())
            denom = 2 * tp + fp + fn
            f1 = 2 * tp / denom if denom else 0.0
            cond_acc = tp / max(1, routed_pos)
            routed_n = int(routed.sum())
            cand = (float(tau), float(mtau))
            if frr <= frr_limit + 1e-12:
                # F1-first (not pure conditional accuracy): picking the
                # highest-margin point that barely meets the routed floor
                # overfits the OOF confidence distribution and abstains far
                # too much on held-out families.
                key_ideal = (round(f1, 6), round(cond_acc, 6), -routed_n,
                             -round(tau, 4), -round(mtau, 4))
                if abst_pos <= abstain_pos_limit + 1e-12 \
                        and routed_pos / n_pos >= floor - 1e-12:
                    if best_ideal is None or key_ideal > best_ideal[0]:
                        best_ideal = (key_ideal, cand)
                key_frr = (round(f1, 6), -round(abst_pos, 6), -routed_n)
                if best_frr is None or key_frr > best_frr[0]:
                    best_frr = (key_frr, cand)
            key_any = (-round(frr, 6), round(f1, 6), -routed_n)
            if best_any is None or key_any > best_any[0]:
                best_any = (key_any, cand)
    feasible_ideal = best_ideal is not None
    if best_ideal is not None:
        tau, mtau = best_ideal[1]
    elif best_frr is not None:
        tau, mtau = best_frr[1]
    else:
        tau, mtau = best_any[1]
    metrics = th.decision_metrics(probs, pred, true_idx, none_idx, tau, mtau)
    metrics["routed_rate_positives"] = round(
        1.0 - float(metrics.get("abstention_rate_positives", 0.0)), 4)
    metrics["feasible_ideal"] = bool(feasible_ideal)
    metrics["routed_rate_floor"] = round(floor, 4)
    metrics["tau"] = float(tau)
    metrics["margin_tau"] = float(mtau)
    return float(tau), float(mtau), metrics


def _val_gate_reasons(base_metrics, cand_metrics, cfg):
    """Every reason the candidate must not replace the served head.

    Fail closed: a missing or non-numeric metric, or a missing/invalid
    threshold, is itself a reason. Tolerances are capped so a caller cannot
    widen the gate back to the old permissive values.
    """
    reasons = []
    cfg = cfg if isinstance(cfg, dict) else {}

    def metric(metrics, key, label):
        value = metrics.get(key) if isinstance(metrics, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            reasons.append("val %s is missing or not a number" % label)
            return None
        value = float(value)
        if not math.isfinite(value):
            reasons.append("val %s is not finite" % label)
            return None
        return value

    def limit(key, default, cap):
        if key not in cfg:
            reasons.append("val gate config %s is missing" % key)
            return 0.0
        value = cfg.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            reasons.append("val gate config %s is not a number" % key)
            return 0.0
        value = float(value)
        if not math.isfinite(value) or value < 0:
            reasons.append("val gate config %s is not a valid tolerance" % key)
            return 0.0
        return min(value, cap)

    base_top1 = metric(base_metrics, "all_top1", "all-row top-1 (baseline)")
    cand_top1 = metric(cand_metrics, "all_top1", "all-row top-1 (candidate)")
    tol = limit("val_top1_tolerance", 0.01, 0.01)
    if (base_top1 is not None and cand_top1 is not None
            and cand_top1 < base_top1 - tol - 1e-9):
        reasons.append(
            "val all-row top-1 %s < baseline %s - %.3f"
            % (cand_top1, base_top1, tol)
        )

    base_cond = metric(base_metrics, "conditional_top1",
                       "conditional top-1 (baseline)")
    cand_cond = metric(cand_metrics, "conditional_top1",
                       "conditional top-1 (candidate)")
    cond_tol = limit("val_cond_top1_tolerance", 0.02, 0.02)
    if (base_cond is not None and cand_cond is not None
            and cand_cond < base_cond - cond_tol - 1e-9):
        reasons.append(
            "val conditional top-1 %s < baseline %s - %.3f"
            % (cand_cond, base_cond, cond_tol)
        )

    false_route = metric(cand_metrics, "false_route_rate", "false-route")
    fr_max = limit("val_false_route_max", 0.05, 0.05)
    if false_route is not None and false_route > fr_max + 1e-12:
        reasons.append(
            "val false-route %s > %s"
            % (false_route, fr_max)
        )

    abstain = metric(cand_metrics, "abstention_rate_positives",
                     "abstain on positives")
    abstain_max = limit("val_abstain_pos_max", 0.30, 0.30)
    if abstain is not None and abstain > abstain_max + 1e-12:
        reasons.append(
            "val abstain on positives %s > %s"
            % (abstain, abstain_max)
        )

    old_min = cfg.get("old_val_top1_min", 0.0) or 0.0
    if isinstance(old_min, bool) or not isinstance(old_min, (int, float)) \
            or not math.isfinite(float(old_min)):
        reasons.append("val gate config old_val_top1_min is not a number")
        old_min = 1.0
    if cand_top1 is not None and cand_top1 < float(old_min) - 1e-9:
        reasons.append(
            "val old-class top-1 %s < %s"
            % (cand_top1, old_min)
        )

    cond_min = cfg.get("old_val_cond_min", 0.0) or 0.0
    if isinstance(cond_min, bool) or not isinstance(cond_min, (int, float)) \
            or not math.isfinite(float(cond_min)):
        reasons.append("val gate config old_val_cond_min is not a number")
        cond_min = 1.0
    if cand_cond is not None and cand_cond < float(cond_min) - 1e-9:
        reasons.append(
            "val old-class conditional top-1 %s < %s"
            % (cand_cond, cond_min)
        )
    return reasons
