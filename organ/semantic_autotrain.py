"""Gated background auto-retrain for the learned semantic routing head.

When a new tool is registered (or a tool's spec changes), the linear head in
``organ/semantic_head.npz`` no longer covers it: the runtime fails closed on a
class/registry mismatch and would simply abstain for the new tool. This module
turns that gate into an automatic, bounded, reversible maintenance job:

  update_status(tools, artifact_path) -> up_to_date | needs_retrain | error
  synthesize_spec_examples(tool_spec) -> deterministic train/eval rows from the
      tool's own registry spec (phrasing templates, nouns, keywords,
      description, actions) plus a fixed off-topic negative list
  retrain(tools, artifact_path, out_dir, gate_config=...) -> trains only the
      small linear head on the frozen decoder's cached hidden features + live
      features for the new examples, calibrates thresholds on train-only
      grouped CV, runs validation gates, and swaps the artifact atomically
      with os.replace ONLY when every gate passes (with a rollback copy)
  schedule_update(...) -> non-blocking background thread guarded by a lockfile
  rollback(artifact_path, backup_path) -> atomic restore of a previous artifact

Design notes:

- Old examples reuse the cached route features
  (research/jepa/pilot/features_v3.npz, keyed by an ordered text hash); only
  the new synthetic texts are embedded live. The decoder is never retrained.
- Synthetic examples are built ONLY for tools/actions the artifact does not
  cover; existing classes keep their real training rows (train.jsonl + the
  polarity hard negatives + augmentation as in research/jepa/pilot/train_head.py).
- Gates use the frozen validation split research/jepa/data/val.jsonl (accuracy
  not below the old artifact's, false-route <= 0.05, abstention on positives
  <= 0.30) plus a held-out-template split of the synthetic new-tool examples
  (top-1 and recall@3 floors). Any failure keeps the previous artifact
  byte-identical.
- The artifact is written in the same meta v3 schema the runtime
  (organ/semantic_route.py) loads, including the checkpoint sha256 binding,
  class digest and registry digest.
- Everything in the request path is untouched: this module only writes after
  the caller asks it to, and schedule_update runs off-thread.
- Untrusted tool specs are treated as data: only fixed templates, sampled
  values and simple text validation are used, the synthetic example count is
  bounded per action and the whole spec is part of the registry digest.

CLI (from the repo root)::

    python -m organ.semantic_autotrain status --artifact organ/semantic_head.npz
    python -m organ.semantic_autotrain retrain --artifact PATH --out-dir DIR
    python -m organ.semantic_autotrain schedule --artifact PATH --out-dir DIR
    python -m organ.semantic_autotrain rollback --artifact PATH --backup PATH
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PILOT = os.path.join(_REPO, "research", "jepa", "pilot")
_DATA = os.path.join(_REPO, "research", "jepa", "data")
DEFAULT_ARTIFACT = os.path.join(_REPO, "organ", "semantic_head.npz")
DEFAULT_CKPT = os.path.join(_REPO, "models", "rebar-intent-v3d.pt")
FEATURE_CACHE = os.path.join(_PILOT, "features_v3.npz")
DEFAULT_OUT_DIR = os.path.join(_PILOT, "exp", "autotrain")
DEFAULT_TOOLS = os.path.join(_REPO, "tool_system", "rebartools", "tools_registry.json")

# Gate/retrain defaults. Chosen to mirror the hardened pilot pipeline
# (research/jepa/pilot/train_head.py) and the red-team acceptance criteria.
DEFAULT_GATE_CONFIG = {
    "steps": 800,
    "lr": 0.05,
    "weight_decay": 1e-3,
    "seed": 0,
    "weights_power": 0.75,
    "cv_folds": 5,
    "cv_abstain_pos_limit": 0.25,
    "per_action_examples": 8,
    "holdout_mod": 3,
    "max_new_classes": 64,
    "val_top1_tolerance": 0.0,
    "val_cond_top1_tolerance": 0.0,
    "val_false_route_max": 0.05,
    "val_abstain_pos_max": 0.30,
    "new_tool_top1_min": 0.60,
    "new_tool_recall3_min": 0.75,
}

_OFF_TOPIC = [
    "what is the capital of france",
    "translate this to french",
    "the sky was orange yesterday",
    "is the moon made of cheese",
    "rewrite my essay in the style of hemingway",
    "tell me a joke about penguins",
    "what time is it in tokyo",
    "summarize this article for me",
    "how is the weather tomorrow",
    "write a poem about the sea",
]

_ACTION_PATTERNS = {
    "create": [
        "add {n} to my {tool}",
        "create {n} in my {tool}",
        "log {n} in my {tool}",
        "record {n} for my {tool}",
        "add a {n} to my {tool}",
    ],
    "edit": [
        "mark {n} as done in my {tool}",
        "update {n} in my {tool}",
        "change {n} in my {tool}",
        "edit {n} in my {tool}",
    ],
    "delete": [
        "remove {n} from my {tool}",
        "delete {n} from my {tool}",
        "drop {n} from my {tool}",
        "cancel {n} in my {tool}",
    ],
    "query": [
        "what is in my {tool}",
        "show me my {tool}",
        "list my {tool}",
        "what {n} do i have in my {tool}",
        "how many {n} do i have in my {tool}",
    ],
}

_FIELD_POOLS = {
    "person": ["ana", "sam", "leo", "nina"],
    "place": ["madrid", "rome", "paris"],
    "date": ["friday", "monday", "tuesday"],
    "time": ["3pm", "9am", "6pm"],
    "money": ["20", "15", "8"],
    "number": ["3", "2", "5"],
    "boolean": ["done", "pending"],
    "source": ["note", "web"],
}

_SLOT_ALIASES = {
    "date": "date",
    "due": "date",
    "birthday": "date",
    "start": "date",
    "applied": "date",
    "renewal": "date",
    "day": "date",
    "time": "time",
    "amount": "money",
    "price": "money",
    "value": "money",
    "qty": "number",
    "days": "number",
    "number": "number",
    "who": "person",
    "contact": "person",
    "owner": "person",
    "assignee": "person",
    "party": "person",
    "recipient": "person",
    "client": "person",
    "city": "place",
    "location": "place",
    "place": "place",
    "done": "boolean",
    "bought": "boolean",
    "source": "source",
}

_STOPWORDS = {
    "the", "and", "with", "that", "this", "from", "into", "your", "their",
    "for", "are", "was", "were", "has", "have", "one", "per", "each", "its",
    "they", "them", "you", "not", "but", "all", "any", "can", "will", "where",
    "when", "what", "which", "about", "over", "under", "than", "then", "there",
}


# --------------------------------------------------------------------- utils
def _repo_path(*parts):
    return os.path.join(_REPO, *parts)


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _as_tool_map(tools):
    """Normalize a registry (dict name->spec, list of specs, or JSON dict)."""
    if tools is None:
        tools = load_tools()
    if isinstance(tools, dict) and "tools" in tools and isinstance(tools["tools"], list):
        seq = tools["tools"]
        out = {}
        for spec in seq:
            if not isinstance(spec, dict) or not spec.get("name"):
                raise ValueError("tool entry has no name")
            out[str(spec["name"])] = spec
        return out
    if isinstance(tools, dict):
        out = {}
        for name, spec in tools.items():
            if isinstance(spec, dict):
                spec = dict(spec)
                spec.setdefault("name", str(name))
                out[str(name)] = spec
            else:
                raise ValueError("tool spec for %r is not a dict" % (name,))
        return out
    if isinstance(tools, (list, tuple)):
        out = {}
        for spec in tools:
            if not isinstance(spec, dict) or not spec.get("name"):
                raise ValueError("tool entry has no name")
            out[str(spec["name"])] = spec
        return out
    raise ValueError("tools must be a mapping or list of tool specs")


def load_tools(path=None):
    """Load a tool registry: JSON path, else the shipped registry JSON."""
    p = path or DEFAULT_TOOLS
    if os.path.isdir(p):
        p = os.path.join(p, "tools_registry.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and "tools" in data and isinstance(data["tools"], list):
            return {str(t["name"]): t for t in data["tools"] if isinstance(t, dict) and t.get("name")}
        if isinstance(data, dict):
            return {str(k): v for k, v in data.items() if isinstance(v, dict)}
        if isinstance(data, list):
            return {str(t["name"]): t for t in data if isinstance(t, dict) and t.get("name")}
        raise ValueError("unexpected tool registry shape in %s" % p)
    # Fall back to the runtime ToolCtl registry when the JSON is absent.
    sys.path.insert(0, os.path.join(_REPO, "tool_system"))
    import tempfile
    from rebartools import tool_ctl

    ctl = tool_ctl.ToolCtl(user="semantic_autotrain", data=tempfile.mkdtemp(prefix="semantic_autotrain_"))
    return {str(k): v for k, v in ctl.tools.items()}


# -------------------------------------------------------------------- digest
def _tool_fingerprint(spec):
    """Canonical, digest-stable view of the fields that drive routing."""
    if not isinstance(spec, dict):
        raise ValueError("tool spec is not a dict")
    name = str(spec.get("name") or "")
    if not name:
        raise ValueError("tool spec has no name")
    out = {
        "name": name,
        "actions": sorted(str(a) for a in (spec.get("actions") or [])),
        "description": str(spec.get("description") or ""),
        "keywords": sorted(str(k) for k in (spec.get("keywords") or [])),
        "strong_keywords": sorted(str(k) for k in (spec.get("strong_keywords") or [])),
        "nouns": {},
        "phrasing": [],
        "fields": {},
    }
    nouns = spec.get("nouns") or {}
    if isinstance(nouns, dict):
        for k, v in sorted(nouns.items()):
            vals = v if isinstance(v, (list, tuple)) else ([v] if v else [])
            out["nouns"][str(k)] = sorted(str(x) for x in vals)
    for entry in spec.get("phrasing") or []:
        if not entry:
            continue
        if isinstance(entry, (list, tuple)):
            lead = str(entry[0]) if entry else ""
            anchors = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
        else:
            lead, anchors = str(entry), {}
        out["phrasing"].append([lead, {str(k): str(v) for k, v in sorted(anchors.items())}])
    fields = spec.get("fields") or {}
    if isinstance(fields, dict):
        out["fields"] = {str(k): str(v) for k, v in sorted(fields.items())}
    return out


def registry_digest(tools):
    """Canonical sha256 over the routing-relevant fields of every tool spec."""
    tool_map = _as_tool_map(tools)
    payload = {name: _tool_fingerprint(spec) for name, spec in sorted(tool_map.items())}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------- artifact io
def _load_artifact_meta(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        classes = [str(c) for c in z["classes"].tolist()]
        raw = z["meta"]
        if getattr(raw, "shape", None) == ():
            raw = raw.item()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        meta = json.loads(str(raw))
    if not isinstance(meta, dict):
        raise ValueError("artifact meta is not a JSON object")
    return classes, meta


def _covered(meta, classes):
    tools = set(str(t) for t in (meta.get("tools") or []))
    for c in classes:
        c = str(c)
        if c != "none:none" and ":" in c:
            tools.add(c.split(":", 1)[0])
    return sorted(tools)


def _coverage(meta, classes, tool_map):
    covered = set(_covered(meta, classes))
    have_classes = set(str(c) for c in classes)
    missing_tools = sorted(t for t in tool_map if t not in covered)
    missing_actions = {}
    for t in sorted(tool_map):
        if t in missing_tools:
            continue
        spec = tool_map[t]
        for a in sorted(str(x) for x in (spec.get("actions") or [])):
            if "%s:%s" % (t, a) not in have_classes:
                missing_actions.setdefault(t, []).append(a)
    missing_classes = []
    for t in missing_tools:
        for a in sorted(str(x) for x in (tool_map[t].get("actions") or [])):
            missing_classes.append("%s:%s" % (t, a))
    for t, acts in sorted(missing_actions.items()):
        for a in acts:
            missing_classes.append("%s:%s" % (t, a))
    return {
        "covered_tools": sorted(covered),
        "missing_tools": missing_tools,
        "missing_actions": missing_actions,
        "missing_classes": sorted(set(missing_classes)),
    }


def update_status(tools, artifact_path=DEFAULT_ARTIFACT):
    """Compare the live registry against the artifact; never raises."""
    try:
        tool_map = _as_tool_map(tools)
        digest = registry_digest(tool_map)
    except Exception as exc:
        return {
            "status": "error",
            "error": "invalid tools: %s" % exc,
            "missing_tools": [],
            "missing_actions": {},
            "missing_classes": [],
            "digest": None,
            "artifact_digest": None,
        }
    try:
        classes, meta = _load_artifact_meta(artifact_path)
    except Exception as exc:
        return {
            "status": "error",
            "error": "artifact unreadable: %s" % exc,
            "missing_tools": sorted(tool_map),
            "missing_actions": {},
            "missing_classes": [],
            "digest": digest,
            "artifact_digest": None,
        }
    cov = _coverage(meta, classes, tool_map)
    artifact_digest = meta.get("registry_digest")
    digest_ok = artifact_digest == digest
    if cov["missing_tools"] or cov["missing_classes"] or not digest_ok:
        status = "needs_retrain"
    else:
        status = "up_to_date"
    return {
        "status": status,
        "missing_tools": cov["missing_tools"],
        "missing_actions": cov["missing_actions"],
        "missing_classes": cov["missing_classes"],
        "covered_tools": cov["covered_tools"],
        "digest": digest,
        "artifact_digest": artifact_digest,
        "digest_ok": bool(digest_ok),
        "artifact": artifact_path,
        "classes": classes,
    }


# ----------------------------------------------------------- synthetic rows
def _normalize(text):
    # Imported lazily so status/digest work without the numpy/torch runtime.
    from organ.semantic_route import normalize_text

    return normalize_text(text)


def _sample_value(spec, slot, pool, rep):
    fields = spec.get("fields") or {}
    ftype = str(fields.get(slot, "")).lower()
    if ftype in _FIELD_POOLS:
        vals = _FIELD_POOLS[ftype]
        return vals[rep % len(vals)]
    alias = _SLOT_ALIASES.get(slot)
    if alias and alias in _FIELD_POOLS:
        vals = _FIELD_POOLS[alias]
        return vals[rep % len(vals)]
    if not pool:
        return "item"
    return pool[rep % len(pool)]


def _fill_template(tpl, spec, pool, rep):
    def repl(m):
        slot = m.group(1)
        return _sample_value(spec, slot, pool, rep)

    return re.sub(r"\{([A-Za-z0-9_]+)\}", repl, tpl)


def _template_action(tpl):
    t = " %s " % str(tpl).lower()
    if any(w in t for w in (" remove ", " delete ", " drop ", " cancel ")):
        return "delete"
    if any(w in t for w in (" what ", " how much", " how many", " show ", " list ", " when did", " do i have", " which ")):
        return "query"
    if any(w in t for w in (" mark ", " bought", " update ", " edit ", " change ", " rename ", " done ")):
        return "edit"
    return "create"


def synthesize_spec_examples(tool_spec, per_action=8, include_negatives=True):
    """Deterministic labelled rows for a tool spec's actions, plus negatives.

    Each row: {text, tool, action, target, template_family, split, intent,
    args, source}. ``template_family`` groups rows by template so the caller
    can hold entire families out for validation. Only fixed patterns and
    sampled values are used; the spec's free text is never executed.
    """
    if not isinstance(tool_spec, dict):
        raise ValueError("tool_spec must be a dict")
    name = str(tool_spec.get("name") or "").strip()
    if not name or not re.fullmatch(r"[a-z0-9_]{2,32}", name):
        raise ValueError("tool name must match [a-z0-9_]{2,32}: %r" % (name,))
    actions = [str(a) for a in (tool_spec.get("actions") or []) if str(a)]
    if not actions:
        raise ValueError("%s has no actions" % name)
    actions = list(dict.fromkeys(actions))
    per_action = max(1, int(per_action))
    nouns = tool_spec.get("nouns") or {}
    pool = []
    if isinstance(nouns, dict):
        pool.extend(str(x) for x in (nouns.get("specific") or []))
        pool.extend(str(x) for x in (nouns.get("generic") or []))
    pool.extend(
        str(k) for k in (tool_spec.get("keywords") or [])
        if isinstance(k, str) and re.fullmatch(r"[a-z0-9]+", k.lower())
    )
    desc = str(tool_spec.get("description") or "")
    pool.extend(
        w for w in re.findall(r"[a-z]{3,}", desc.lower()) if w not in _STOPWORDS
    )
    pool = [p for i, p in enumerate(pool) if p and p not in pool[:i]]
    if not pool:
        pool = [name]

    rows = []
    seen = set()
    fam = 0

    def add(text, action, family):
        norm = _normalize(text)
        if not norm:
            return False
        raw_len = len(norm.encode("utf-8"))
        if raw_len > 120 or raw_len < 6:
            return False
        if norm in seen:
            return False
        seen.add(norm)
        rows.append({
            "text": norm,
            "tool": name,
            "action": action,
            "target": "",
            "template_family": family,
            "split": "train",
            "intent": "positive",
            "args": {},
            "source": "spec_synthesis",
        })
        return True

    # Candidate templates per action: phrasing-derived variants first, then
    # canonical action patterns. Each candidate becomes one family of up to
    # three fills; whole families are added until per_action is reached.
    templates_by_action = {a: [] for a in actions}
    for entry in tool_spec.get("phrasing") or []:
        if not entry:
            continue
        if isinstance(entry, (list, tuple)):
            lead = str(entry[0]) if entry else ""
            anchors = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
        else:
            lead, anchors = str(entry), {}
        act = _template_action(lead)
        if act not in actions:
            continue
        variants = [lead]
        keys = list(anchors)
        if keys:
            joined = " ".join(str(anchors[k]).replace("{v}", "{%s}" % k) for k in keys)
            variants.append(lead + " " + joined)
            for k in keys:
                variants.append(lead + " " + str(anchors[k]).replace("{v}", "{%s}" % k))
        for v in variants:
            if v not in templates_by_action[act]:
                templates_by_action[act].append(v)
    for act in actions:
        pats = _ACTION_PATTERNS.get(act) or ["%s {n} in my {tool}" % act]
        for pat in pats:
            tpl = pat.replace("{tool}", name)
            if tpl not in templates_by_action[act]:
                templates_by_action[act].append(tpl)

    for act in actions:
        cand = templates_by_action[act]
        count = 0
        attempt = 0
        empty_runs = 0
        while count < per_action and cand and attempt < 120:
            tpl = cand[attempt % len(cand)]
            fid = fam
            fam += 1
            made = 0
            for rep in range(3):
                if count >= per_action:
                    break
                text = _fill_template(tpl, tool_spec, pool, attempt * 3 + rep)
                if add(text, act, "spec:%s:%s:%d" % (name, act, fid)):
                    count += 1
                    made += 1
            attempt += 1
            if made == 0:
                empty_runs += 1
                if empty_runs > 6:
                    break

    if include_negatives:
        for i, text in enumerate(_OFF_TOPIC):
            norm = _normalize(text)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            rows.append({
                "text": norm,
                "tool": "none",
                "action": "none",
                "target": "none",
                "template_family": "auto_neg:%d" % (i % 3),
                "split": "train",
                "intent": "none",
                "args": {},
                "source": "spec_synthesis_negative",
            })
    return rows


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


def _embed_texts(feat, texts):
    import numpy as np

    if not texts:
        return np.zeros((0, 256), dtype=np.float64)
    model, cap = feat.load_decoder()
    try:
        return feat.embed_route_features(list(texts), model, cap)
    finally:
        cap.close()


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


def retrain(tools, artifact_path=DEFAULT_ARTIFACT, out_dir=None, gate_config=None,
            cache_path=None):
    """Retrain the head for missing tools/actions, gate it, swap atomically.

    Returns a dict with status: "up_to_date", "swapped", "rejected" or
    "error", the gate report and the reasons for any rejection. Never raises;
    a rejected/errored run leaves ``artifact_path`` byte-identical.
    """
    out_dir = out_dir or DEFAULT_OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    cfg = dict(DEFAULT_GATE_CONFIG)
    if gate_config:
        cfg.update(gate_config)
    started = time.time()
    report = {
        "state": "running",
        "started_unix": int(started),
        "artifact": os.path.abspath(artifact_path),
        "out_dir": os.path.abspath(out_dir),
    }
    _write_status(out_dir, report)

    def finish(state, **kw):
        report.update(kw)
        report["state"] = state
        report["finished_unix"] = int(time.time())
        report["wall_s"] = round(time.time() - started, 2)
        _write_status(out_dir, report)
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

        tool_map = _as_tool_map(tools)
        classes_old, meta_old = _load_artifact_meta(artifact_path)
        cov = _coverage(meta_old, classes_old, tool_map)
        digest = registry_digest(tool_map)
        report["digest"] = digest
        report["missing_tools"] = cov["missing_tools"]
        report["missing_actions"] = cov["missing_actions"]
        report["missing_classes"] = cov["missing_classes"]
        if (
            not cov["missing_tools"]
            and not cov["missing_classes"]
            and meta_old.get("registry_digest") == digest
        ):
            return finish("up_to_date", swapped=False, reasons=[])

        if len(cov["missing_classes"]) > int(cfg["max_new_classes"]):
            return finish(
                "rejected",
                swapped=False,
                reasons=["too many missing classes: %d > %d"
                         % (len(cov["missing_classes"]), int(cfg["max_new_classes"]))],
            )

        feat, th = _import_pilot()
        old_path = artifact_path
        old_head = _head_from_artifact(old_path, th)

        train = feat.read_rows("train.jsonl")
        val = feat.read_rows("val.jsonl")
        val_texts = [r["text"] for r in val]
        neg_rows = th.build_polarity_negatives(train, val_texts)
        aug_rows, aug_stats = th.build_augmented(train, val_texts)
        fit_base = train + neg_rows
        old_fit_rows = fit_base + aug_rows
        old_texts_all = [r["text"] for r in old_fit_rows] + val_texts
        X_old_all = _load_old_features(feat, old_texts_all, cache_path)
        n_fit_old = len(old_fit_rows)
        X_fit_old = X_old_all[:n_fit_old]
        X_val = X_old_all[n_fit_old:]
        old_norms = set()
        for t in old_texts_all:
            n = normalize_text(t)
            if n:
                old_norms.add(n)

        # ---- synthetic examples for tools/actions the artifact does not cover
        synth = []
        for t in cov["missing_tools"]:
            synth.extend(
                synthesize_spec_examples(
                    tool_map[t],
                    per_action=int(cfg["per_action_examples"]),
                    include_negatives=True,
                )
            )
        for t, acts in sorted(cov["missing_actions"].items()):
            rows_t = synthesize_spec_examples(
                tool_map[t],
                per_action=int(cfg["per_action_examples"]),
                include_negatives=False,
            )
            want = set(acts)
            synth.extend(r for r in rows_t if r["action"] in want)
        # Drop synthetic rows whose normalized text is already an old example.
        synth = [r for r in synth if normalize_text(r["text"]) not in old_norms]
        if not synth:
            return finish(
                "rejected",
                swapped=False,
                reasons=["no synthetic examples could be generated for the "
                         "missing tools/actions"],
            )

        hold_mod = max(2, int(cfg["holdout_mod"]))
        holdout = []
        new_train = []
        seen_new = set()
        for r in synth:
            norm = normalize_text(r["text"])
            if not norm or norm in seen_new:
                continue
            seen_new.add(norm)
            if r["source"] == "spec_synthesis" and (_family_index(r["template_family"]) % hold_mod) == hold_mod - 1:
                holdout.append(r)
            else:
                new_train.append(r)
        # Every new class must appear in the training split.
        need = set(cov["missing_classes"])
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
            return finish(
                "rejected",
                swapped=False,
                reasons=["synthetic examples missing for classes: %s"
                         % ", ".join(still_missing)],
            )

        new_texts = [r["text"] for r in new_train] + [r["text"] for r in holdout]
        X_new = _embed_texts(feat, new_texts)
        X_new_train = X_new[:len(new_train)]
        X_hold = X_new[len(new_train):]

        fit_rows = old_fit_rows + new_train
        X_fit = np.vstack([X_fit_old, X_new_train]) if len(new_train) else X_fit_old
        y_fit = [f"{r['tool']}:{r['action']}" for r in fit_rows]
        classes = sorted(set(y_fit) | set(classes_old) | {"none:none"})
        cls_idx = {c: i for i, c in enumerate(classes)}
        true_fit = np.array([cls_idx[c] for c in y_fit], dtype=np.int64)
        none_idx = cls_idx["none:none"]
        texts_fit = [r["text"] for r in fit_rows]

        # ---- train-only grouped CV for thresholds (val never used for tuning)
        folds, fold_sizes, nfam = th.group_folds([r["template_family"] for r in fit_rows],
                                                 k=int(cfg["cv_folds"]))
        oof = np.zeros((len(fit_rows), len(classes)), dtype=np.float64)
        for j in range(int(cfg["cv_folds"])):
            tr_idx = [i for i, f in enumerate(folds) if f != j]
            te_idx = [i for i, f in enumerate(folds) if f == j]
            w = th.class_weights([y_fit[i] for i in tr_idx], classes,
                                 float(cfg["weights_power"]))
            h = th.train_linear_head(
                X_fit[tr_idx], [y_fit[i] for i in tr_idx], classes,
                steps=int(cfg["steps"]), lr=float(cfg["lr"]),
                wd=float(cfg["weight_decay"]), seed=int(cfg["seed"]), weights=w,
            )
            oof[te_idx] = th.scores_of(h, X_fit[te_idx])
        probs, pred, _none = th.probs_and_idx(oof, classes, texts_fit)
        tau, margin_tau = th.select_thresholds(
            probs, pred, true_fit, none_idx, texts_fit,
            abstain_pos_limit=float(cfg.get("cv_abstain_pos_limit", 0.25)),
        )
        cv_metrics = th.decision_metrics(probs, pred, true_fit, none_idx, tau, margin_tau,
                                         top3_rate=th.recall_at_k(true_fit, oof))
        cv_metrics.update({
            "k_folds": int(cfg["cv_folds"]), "families": nfam,
            "fold_sizes": fold_sizes, "weights_power": float(cfg["weights_power"]),
        })

        # ---- final head on all fit rows
        w_full = th.class_weights(y_fit, classes, float(cfg["weights_power"]))
        head = th.train_linear_head(
            X_fit, y_fit, classes, steps=int(cfg["steps"]), lr=float(cfg["lr"]),
            wd=float(cfg["weight_decay"]), seed=int(cfg["seed"]), weights=w_full,
        )
        head["classes"] = classes
        W = np.asarray(head["W"], dtype=np.float64)
        b = np.asarray(head["b"], dtype=np.float64)
        mu = np.asarray(head["mu"], dtype=np.float64)
        sd = np.asarray(head["sd"], dtype=np.float64)

        # ---- gates: frozen val set vs baseline (old artifact)
        old_tau = float(old_head["threshold"])
        old_margin = float(old_head["margin"])
        ta_val = [f"{r['tool']}:{r['action']}" for r in val]
        base_metrics = _metrics_for(
            old_head, X_val, val, ta_val, old_head["classes"], old_tau, old_margin, th, feat,
        )
        cand_metrics = _metrics_for(
            {"W": W, "b": b, "mu": mu, "sd": sd},
            X_val, val, ta_val, classes, tau, margin_tau, th, feat,
        )
        reasons = []
        if cand_metrics["all_top1"] < base_metrics["all_top1"] - float(cfg["val_top1_tolerance"]):
            reasons.append(
                "val all-row top-1 %s < baseline %s - %.3f"
                % (cand_metrics["all_top1"], base_metrics["all_top1"],
                   float(cfg["val_top1_tolerance"]))
            )
        if cand_metrics["conditional_top1"] < base_metrics["conditional_top1"] - float(cfg["val_cond_top1_tolerance"]):
            reasons.append(
                "val conditional top-1 %s < baseline %s - %.3f"
                % (cand_metrics["conditional_top1"], base_metrics["conditional_top1"],
                   float(cfg["val_cond_top1_tolerance"]))
            )
        if cand_metrics["false_route_rate"] > float(cfg["val_false_route_max"]):
            reasons.append(
                "val false-route %s > %s"
                % (cand_metrics["false_route_rate"], float(cfg["val_false_route_max"]))
            )
        if cand_metrics["abstention_rate_positives"] > float(cfg["val_abstain_pos_max"]):
            reasons.append(
                "val abstain on positives %s > %s"
                % (cand_metrics["abstention_rate_positives"],
                   float(cfg["val_abstain_pos_max"]))
            )

        # ---- gates: held-out synthetic templates for the new classes
        new_eval = {"n": 0, "top1": None, "recall@3": None, "checks": {}}
        if holdout:
            scores_h = ((X_hold - mu) / sd) @ W.T + b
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
            # No held-out synthetic templates -> cannot verify the new classes.
            if cov["missing_classes"]:
                reasons.append("no held-out synthetic templates for the new classes")

        gates = {
            "val": {"baseline": base_metrics, "candidate": cand_metrics},
            "new_tool": new_eval,
            "passed": not reasons,
            "reasons": reasons,
        }
        report["gates"] = gates
        report["cv"] = cv_metrics
        report["synthetic"] = {
            "rows_total": len(synth), "train": len(new_train), "holdout": len(holdout),
            "split": {"train": len(new_train), "holdout": len(holdout)},
        }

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
            "method": "grouped %d-fold CV over template_family on TRAIN only "
                      "(val never used to tune)" % int(cfg["cv_folds"]),
            "objective": "max routed F1 subject to FRR<=0.05 and abstain_pos<=0.30",
            "cv": cv_metrics,
        }
        training = dict(meta.get("training") or {})
        training.update({
            "steps": int(cfg["steps"]), "lr": float(cfg["lr"]),
            "weight_decay": float(cfg["weight_decay"]), "seed": int(cfg["seed"]),
            "weights_power": float(cfg["weights_power"]),
            "num_classes": len(classes), "feature_dim": int(W.shape[1]),
            "train_rows_total": len(fit_rows),
            "autotrain_added_rows": len(new_train),
            "autotrain_holdout_rows": len(holdout),
            "autotrain_missing_tools": cov["missing_tools"],
            "autotrain_missing_actions": cov["missing_actions"],
            "autotrain_augmentation_stats": aug_stats,
            "autotrain_polarity_negatives": len(neg_rows),
        })
        meta["training"] = training
        meta["created_unix"] = int(meta_old.get("created_unix", time.time()))
        meta["updated_unix"] = int(time.time())
        meta["autotrain"] = {
            "registry_digest": digest,
            "missing_tools": cov["missing_tools"],
            "missing_actions": cov["missing_actions"],
            "missing_classes": cov["missing_classes"],
            "synthetic_rows_train": len(new_train),
            "synthetic_rows_holdout": len(holdout),
            "holdout_mod": hold_mod,
            "gates_passed": not reasons,
            "feature_cache": os.path.relpath(cache_path or FEATURE_CACHE, _REPO),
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
            return finish("rejected", swapped=False, reasons=reasons,
                          candidate_head_bytes=int(os.path.getsize(tmp)) if os.path.exists(tmp) else None)

        # backup + atomic swap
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
        return finish("swapped", swapped=True, reasons=[],
                      artifact_bytes=os.path.getsize(artifact_path),
                      classes=len(classes),
                      new_classes=sorted(set(cov["missing_classes"])),
                      tau=float(tau), margin_tau=float(margin_tau),
                      candidate_val=cand_metrics, baseline_val=base_metrics)
    except Exception as exc:
        import traceback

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


# ------------------------------------------------- opt-in registry hook
AUTOROUTE_ENV = "REBAR_SEMANTIC_AUTOROUTE"
AUTOTRAIN_DIR_ENV = "REBAR_SEMANTIC_AUTOTRAIN_DIR"


def autoroute_enabled():
    """True only for the explicit opt-in value ``REBAR_SEMANTIC_AUTOROUTE=1``."""
    return os.environ.get(AUTOROUTE_ENV) == "1"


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


def _hook_paths(out_dir=None):
    """Artifact and output dir for the registry hook, honoring the env."""
    artifact = os.environ.get("REBAR_SEMANTIC_HEAD") or DEFAULT_ARTIFACT
    out = out_dir or os.environ.get(AUTOTRAIN_DIR_ENV) or DEFAULT_OUT_DIR
    return artifact, out


def request_update(tools, out_dir=None, **kw):
    """Opt-in hook: after a registry change, schedule a background retrain.

    Disabled unless ``REBAR_SEMANTIC_AUTOROUTE=1`` (returns ``None`` then).
    Never blocks and never raises: a failure is reported as a schedule dict
    with ``scheduled: False`` so the registry caller's response is untouched.
    """
    if not autoroute_enabled():
        return None
    try:
        artifact, out = _hook_paths(out_dir)
        return schedule_update(tools, artifact_path=artifact, out_dir=out, **kw)
    except Exception as exc:
        return {"scheduled": False, "reason": "hook error: %s" % exc}


def maybe_update_on_init(tools, out_dir=None):
    """Opt-in startup catch-up: schedule only when the artifact is stale.

    A process that starts after a tool was registered or removed while it was
    down sees a digest/class mismatch; schedule the same gated job in the
    background. Nothing is imported or called when the flag is off.
    """
    if not autoroute_enabled():
        return None
    try:
        artifact, out = _hook_paths(out_dir)
        st = update_status(tools, artifact)
        status = st.get("status")
        if status in ("needs_retrain", "error"):
            res = schedule_update(tools, artifact_path=artifact, out_dir=out)
            return {
                "status": status,
                "scheduled": bool(res.get("scheduled")),
                "reason": res.get("reason"),
                "schedule": res,
                "missing_tools": st.get("missing_tools", []),
            }
        return {"status": status, "scheduled": False}
    except Exception as exc:
        return {"status": "error", "scheduled": False, "error": str(exc)}


# ----------------------------------------------------------- background job
_JOBS = {}
_JOBS_LOCK = threading.Lock()
DEFAULT_LOCK_TIMEOUT_S = 3600


def _acquire_lock(lock_path, stale_after=3600):
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    try:
        st = os.stat(lock_path)
        if time.time() - st.st_mtime > stale_after:
            try:
                os.unlink(lock_path)
            except OSError:
                pass
    except FileNotFoundError:
        pass
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    try:
        os.write(fd, json.dumps({"pid": os.getpid(), "started_unix": int(time.time())}).encode("utf-8"))
    finally:
        os.close(fd)
    return True


def schedule_update(tools, artifact_path=DEFAULT_ARTIFACT, out_dir=None,
                    gate_config=None, lock_path=None, stale_after=3600):
    """Start a background retrain; return immediately (never blocks serving).

    The lockfile makes concurrent callers no-op: the second caller gets
    {"scheduled": False, "reason": "already_running"}. Status is observable
    in ``status.json`` inside out_dir (also returned as status_path).
    """
    out_dir = out_dir or DEFAULT_OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    lock_path = lock_path or os.path.join(out_dir, "autotrain.lock")
    status_path = _status_path(out_dir)
    if not _acquire_lock(lock_path, stale_after=stale_after):
        return {
            "scheduled": False,
            "reason": "already_running",
            "lock_path": lock_path,
            "status_path": status_path,
        }
    try:
        tools_copy = copy.deepcopy(_as_tool_map(tools))
        cfg_copy = copy.deepcopy(gate_config) if gate_config else None
    except Exception as exc:
        try:
            os.unlink(lock_path)
        except OSError:
            pass
        return {
            "scheduled": False,
            "reason": "invalid arguments: %s" % exc,
            "lock_path": lock_path,
            "status_path": status_path,
        }

    _write_status(out_dir, {
        "state": "running",
        "artifact": os.path.abspath(artifact_path),
        "out_dir": os.path.abspath(out_dir),
        "started_unix": int(time.time()),
        "scheduled": True,
    })

    def _work():
        try:
            retrain(tools_copy, artifact_path, out_dir=out_dir, gate_config=cfg_copy)
        except Exception as exc:  # retrain already catches; belt and braces
            try:
                _write_status(out_dir, {"state": "error", "error": str(exc)})
            except Exception:
                pass
        finally:
            try:
                os.unlink(lock_path)
            except OSError:
                pass
            with _JOBS_LOCK:
                _JOBS.pop(os.path.abspath(lock_path), None)

    thread = threading.Thread(target=_work, name="semantic-autotrain", daemon=True)
    with _JOBS_LOCK:
        _JOBS[os.path.abspath(lock_path)] = thread
    thread.start()
    return {
        "scheduled": True,
        "lock_path": lock_path,
        "status_path": status_path,
        "thread": thread,
    }


def job_status(out_dir=None, lock_path=None):
    """Current status of an out_dir job: status.json content plus lock state."""
    out_dir = out_dir or DEFAULT_OUT_DIR
    lock_path = lock_path or os.path.join(out_dir, "autotrain.lock")
    out = {"state": "unknown", "running": False, "status_path": _status_path(out_dir)}
    try:
        with open(_status_path(out_dir), encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            out.update(data)
    except Exception:
        pass
    out["running"] = os.path.exists(lock_path)
    return out


# ---------------------------------------------------------------------- CLI
def _parse_gate(text):
    if not text:
        return None
    if os.path.exists(text):
        with open(text, encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(text)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m organ.semantic_autotrain")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_status = sub.add_parser("status")
    p_status.add_argument("--artifact", default=DEFAULT_ARTIFACT)
    p_status.add_argument("--tools", default=None)
    p_retrain = sub.add_parser("retrain")
    p_retrain.add_argument("--artifact", required=True)
    p_retrain.add_argument("--out-dir", default=None)
    p_retrain.add_argument("--tools", default=None)
    p_retrain.add_argument("--gate-config", default=None)
    p_retrain.add_argument("--cache", default=None)
    p_sched = sub.add_parser("schedule")
    p_sched.add_argument("--artifact", required=True)
    p_sched.add_argument("--out-dir", default=None)
    p_sched.add_argument("--tools", default=None)
    p_sched.add_argument("--gate-config", default=None)
    p_rb = sub.add_parser("rollback")
    p_rb.add_argument("--artifact", required=True)
    p_rb.add_argument("--backup", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "status":
        tools = load_tools(args.tools) if args.tools else load_tools()
        print(json.dumps(update_status(tools, artifact_path=args.artifact), indent=2, sort_keys=True))
        return 0

    if args.cmd == "retrain":
        tools = load_tools(args.tools) if args.tools else load_tools()
        gate_cfg = _parse_gate(args.gate_config)
        res = retrain(tools, artifact_path=args.artifact, out_dir=args.out_dir,
                      gate_config=gate_cfg, cache_path=args.cache)
        slim = {k: v for k, v in res.items() if k not in ("gates", "cv")}
        if "gates" in res:
            slim["gates_passed"] = res["gates"].get("passed")
            slim["gate_reasons"] = res["gates"].get("reasons")
            slim["val_candidate"] = res["gates"].get("val", {}).get("candidate")
        print(json.dumps(slim, indent=2, sort_keys=True, default=str))
        return 0 if res.get("status") in ("swapped", "up_to_date") else 1

    if args.cmd == "schedule":
        tools = load_tools(args.tools) if args.tools else load_tools()
        gate_cfg = _parse_gate(args.gate_config)
        res = schedule_update(tools, artifact_path=args.artifact, out_dir=args.out_dir,
                              gate_config=gate_cfg)
        res_slim = {k: v for k, v in res.items() if k != "thread"}
        print(json.dumps(res_slim, indent=2, sort_keys=True))
        return 0 if res.get("scheduled") or res.get("reason") == "already_running" else 1

    if args.cmd == "rollback":
        res = rollback(args.artifact, args.backup)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res.get("swapped") else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
