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
- The head fit is backend-selectable (``train_backend``): core-rs
  ``rb_train_head`` (Rust; the default when the library is built), a NumPy
  port, or the historical torch path on CPU/CUDA. Live feature extraction can
  run on CPU or CUDA (``feature_device``). An unavailable choice falls back to
  the CPU path instead of failing the retrain, and the backend that actually
  ran is recorded in the report and artifact meta.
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


def _default_tools_path():
    """The tool registry's location after the tool layer moved to rebar-mcp.

    organ/ may not import the tool layer (layering_test), so this reads the
    same path the engine reads from the environment instead of constructing
    a ToolCtl just to learn it: REBAR_REGISTRY_FILE, then the MCP checkout
    (REBAR_MCP_HOME or the sibling), then the legacy local path.
    """
    env = os.environ.get("REBAR_REGISTRY_FILE")
    if env:
        return env
    for cand in (os.environ.get("REBAR_MCP_HOME"),
                 os.path.join(os.path.dirname(_REPO), "rebar-mcp")):
        if cand:
            p = os.path.join(cand, "tools_registry.json")
            if os.path.exists(p):
                return p
    return os.path.join(_REPO, "tool_system", "rebartools",
                        "tools_registry.json")


DEFAULT_TOOLS = _default_tools_path()
# Gate/retrain defaults. Chosen to mirror the hardened pilot pipeline
# (research/jepa/pilot/train_head.py) and the red-team acceptance criteria.
DEFAULT_GATE_CONFIG = {
    "steps": 800,
    "lr": 0.05,
    "weight_decay": 1e-3,
    "seed": 0,
    # "auto": class weighting for small class spaces (it protects macro
    # recall there), no weighting once the registry grows many synthetic
    # classes (weighting rare synthetic rows 10-20x steals old val rows).
    "weights_power": "auto",
    "auto_weights_max_classes": 24,
    "cv_folds": 5,
    "cv_abstain_pos_limit": 0.25,
    "cv_frr_limit": 0.05,
    "routed_rate_floor": 0.75,
    "per_action_examples": 8,
    "holdout_mod": 3,
    # None = derive coverage from the live registry (no fixed class cap).
    "max_new_classes": None,
    "old_val_top1_min": 0.75,
    "old_val_cond_min": 0.75,
    "val_top1_tolerance": 0.02,
    "val_cond_top1_tolerance": 0.05,
    "val_false_route_max": 0.05,
    "val_abstain_pos_max": 0.30,
    "new_tool_top1_min": 0.60,
    "new_tool_recall3_min": 0.75,
    # Keyword-free paraphrase augmentation per synthesized positive row.
    "kw_aug_per_base": 2,
    # Rebuild every class from data instead of freezing old class rows.
    "full_rebuild": False,
    # Head-fit backend: "auto" = core-rs when its library is built, else the
    # torch path; "rust", "numpy" (torch-free CPU port) and "torch-gpu"
    # (CUDA when available, CPU otherwise) are explicit choices.
    "train_backend": "auto",
    # Decoder device for live feature extraction: "cpu" keeps the historical
    # behaviour, "cuda" runs the small frozen decoder on the GPU (torch is
    # still the only decoder runtime) and falls back to cpu without a GPU;
    # "auto" is cpu, since a tool add embeds only a few dozen texts.
    "feature_device": "cpu",
    # Worker threads for the Rust kernel (0 = one per available core). Half
    # the cores is the default because the job runs beside serving: the
    # measured fit is 1.39 s at 1 thread, 0.45 s at 4, 0.28 s at 8, 0.34 s at
    # 16 on the 16-thread host, so 8 is the knee and 16 already oversubscribes.
    "rust_threads": 8,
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

# Negated commands are no-intent even though they name a tool's vocabulary and
# values. They are train-side only: fixed strings, never drawn from a held-out
# split. Retrain validation holds some of them out (see gates below).
_NEGATION_NEGATIVES = [
    "never add milk to my shopping list",
    "do not remove milk from my shopping list",
    "don't delete the milk entry",
    "never cancel the meeting with ana",
    "do not create an invoice for acme",
    "never mark milk as bought",
    "please never buy eggs again",
    "don't send the message to ana",
    "never drop the shipment for the laptop",
    "do not update the contract with acme",
    "don't add any eggs",
    "never remove anything from my list",
    "don't mark the meeting as done",
    "do not log coffee",
    "never record a payment",
    "please don't delete the shopping list",
    "never schedule a meeting on friday",
    "do not text ana",
    "don't spend 5 dollars on lunch",
    "never delete the books entry",
    "do not forget that my wifi is fast",
    "don't create a project called launch",
    "never book leave for ana",
    "do not edit the quote for website",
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

MAX_SPEC_ACTIONS = 16
MAX_SPEC_PHRASING = 32
MAX_TEMPLATE_CHARS = 100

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
    p = path or _default_tools_path()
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
    # No fallback through the tool package: organ may not import it.
    raise FileNotFoundError(
        "no tool registry at %s: set REBAR_REGISTRY_FILE to the "
        "rebar-mcp tools_registry.json (or REBAR_MCP_HOME to its "
        "checkout)" % p)


# ---------------------------------------------------------- MCP catalogue
#: Action words a tool name can carry. A name token outside this set is part of
#: the noun ("read_text_file" -> read), so the class stays readable and bounded.
_MCP_ACTION_WORDS = {
    "read", "list", "search", "find", "get", "show", "stat", "info", "status",
    "describe", "lookup", "query", "fetch", "view", "output", "log", "open",
    "create", "add", "update", "edit", "write", "delete", "remove", "move",
    "rename", "run", "execute", "call", "commit", "push", "pull", "diff",
    "navigate", "click", "type", "snapshot", "screenshot", "close", "select",
}

#: JSON Schema scalar types mapped onto the registry's field vocabulary.
_MCP_FIELD_TYPES = {"number": "number", "integer": "number",
                    "boolean": "boolean"}


def mcp_tool_specs(specs):
    """Registry-shaped specs for an MCP catalogue's functions.

    MCP tools arrive OpenAI-shaped (``{"type": "function", "function": ...}``)
    and carry none of the registry fields the semantic trainer reads. The
    routing-relevant ones are derived from the spec itself: name tokens as
    keywords, the action word in the name as the action, the description as
    one phrasing template and the input schema's properties as fields. A name
    the registry's own grammar cannot express (``[a-z0-9_]{2,32}``) is left
    out rather than renamed: a class the server never offers would train the
    head to predict a name no turn can use.
    """
    out = {}
    seq = list(specs.values()) if isinstance(specs, dict) else list(specs or [])
    for spec in seq:
        f = spec
        if isinstance(spec, dict) and spec.get("type") == "function":
            f = spec.get("function")
        if not isinstance(f, dict):
            continue
        raw = str(f.get("name") or "").strip().lower()
        if not re.fullmatch(r"[a-z0-9_]{2,32}", raw):
            continue
        words = [w for w in re.split(r"[^a-z0-9]+", raw) if w]
        actions = [str(a) for a in (f.get("actions") or []) if str(a)]
        if not actions:
            actions = [w for w in words if w in _MCP_ACTION_WORDS]
        actions = list(dict.fromkeys(actions)) or ["call"]
        params = f.get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        fields = {str(k): str(v) for k, v in (f.get("fields") or {}).items()} \
            if isinstance(f.get("fields"), dict) else {}
        for pname, ps in (props or {}).items():
            typ = ps.get("type") if isinstance(ps, dict) else None
            if isinstance(typ, list):
                typ = next((x for x in typ if x != "null"), "string")
            fields[str(pname)] = _MCP_FIELD_TYPES.get(str(typ or ""), "keyword")
        desc = str(f.get("description") or raw)
        phrasing = [[desc, {}]]
        if isinstance(f.get("phrasing"), list) and f.get("phrasing"):
            phrasing = f["phrasing"]
        out[raw] = {
            "name": raw,
            "description": desc,
            "keywords": list(f.get("keywords") or words),
            "actions": actions,
            "phrasing": phrasing,
            "fields": fields,
            "source": "mcp",
        }
    return out


def merge_tool_maps(tools, mcp_tools=None):
    """One routing map from registry tools and an optional MCP catalogue.

    The registry wins a name collision: it is the organ's own vocabulary and
    the MCP entry would otherwise shadow a tool the decoder was trained on.
    """
    base = _as_tool_map(tools)
    extra = mcp_tool_specs(mcp_tools) if mcp_tools else {}
    merged = dict(extra)
    merged.update(base)
    return merged


def torch_available():
    """True when the training runtime (torch) can be imported here.

    A capability check, not an import: the default process must never pay
    torch's startup cost just to answer a status question.
    """
    try:
        import importlib.util

        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def _missing_torch(exc):
    """True when this exception is only the absent torch dependency."""
    if isinstance(exc, ModuleNotFoundError):
        return (exc.name or "") == "torch" or "torch" in str(exc)
    if isinstance(exc, ImportError):
        return "torch" in str(exc)
    return False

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


def update_status(tools, artifact_path=DEFAULT_ARTIFACT, mcp_tools=None):
    """Compare the live registry against the artifact; never raises."""
    mcp_map = mcp_tool_specs(mcp_tools) if mcp_tools else {}
    try:
        tool_map = _as_tool_map(tools)
        tool_map.update({k: v for k, v in mcp_map.items()
                         if k not in tool_map})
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
        "mcp_tools": sorted(mcp_map),
        "mcp_missing_tools": [t for t in sorted(mcp_map)
                              if t in cov["missing_tools"]],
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



_KW_WRAPPERS = (
    lambda t: "hey, can you %s" % t,
    lambda t: "please %s" % t,
    lambda t: "could you %s for me" % t,
    lambda t: "quick one: %s" % t,
    lambda t: "%s please" % t,
    lambda t: "i need you to %s" % t,
)
_KW_SYN_VERBS = (
    (r"^add\b", "put"), (r"^add\b", "grab"), (r"^add\b", "stick"),
    (r"^add\b", "toss"), (r"^mark\b", "flag"), (r"^mark\b", "set"),
    (r"^schedule\b", "set up"), (r"^schedule\b", "book"),
)
_KW_STRUCTURAL = (
    (r"^remove (.+?) from (.+)$", r"take \1 off \2"),
    (r"^add (.+?) to (.+)$", r"put \1 down on \2"),
)
_KW_ORDERS = (
    (r"^(add|put|grab|log) (.+?) (to|from) (.+)$", r"\4 \3, \1 \2"),
)
_KW_IMPERATIVE = re.compile(
    r"^(add|mark|remove|schedule|log|remember|put|grab|stick|toss|"
    r"flag|set|book|note)\b"
)


def _kw_typo(text, rng):
    words = [w for w in text.split(" ") if len(w) > 3]
    if not words:
        return text
    w = rng.choice(words)
    kind = rng.choice(["drop", "swap", "dup"])
    if kind == "drop":
        i = rng.randrange(1, len(w) - 1)
        w2 = w[:i] + w[i + 1:]
    elif kind == "swap":
        i = rng.randrange(1, len(w) - 2)
        w2 = w[:i] + w[i + 1] + w[i] + w[i + 2:]
    else:
        i = rng.randrange(1, len(w))
        w2 = w[:i] + w[i] + w[i:]
    return text.replace(w, w2, 1)


def _kw_transform(text, rng):
    """One meaning-preserving paraphrase step (wrapper/verb/order/typo)."""
    r = rng.random()
    if r < 0.30:
        if _KW_IMPERATIVE.match(text):
            return rng.choice(_KW_WRAPPERS)(text)
        r = 0.55 + rng.random() * 0.15
    if r < 0.55:
        pat, rep = rng.choice(_KW_SYN_VERBS)
        return re.sub(pat, rep, text, count=1)
    if r < 0.72:
        for pat, rep in _KW_STRUCTURAL:
            if re.match(pat, text):
                return re.sub(pat, rep, text, count=1)
    if r < 0.90:
        return _kw_typo(text, rng)
    for pat, rep in _KW_ORDERS:
        if re.match(pat, text):
            return re.sub(pat, rep, text, count=1)
    return text

def synthesize_spec_examples(tool_spec, per_action=8, include_negatives=True, kw_aug=0):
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
    actions = list(dict.fromkeys(actions))[:MAX_SPEC_ACTIONS]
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
        # Malformed template placeholders leave literal braces behind; never
        # feed those to the encoder as training text.
        if any(ch in norm for ch in "{}") or any(ord(ch) < 32 for ch in norm):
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
    phrasing_entries = list(tool_spec.get("phrasing") or [])[:MAX_SPEC_PHRASING]
    for entry in phrasing_entries:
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
            if len(str(v)) > MAX_TEMPLATE_CHARS:
                continue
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

    kw_aug = max(0, int(kw_aug))
    if kw_aug and rows:
        import random as _random
        base_pos_rows = list(rows)
        for i, base in enumerate(base_pos_rows):
            seed = int(hashlib.sha256(
                ("%s|%s|%s|%d" % (name, base["action"], base["text"], i)).encode("utf-8")
            ).hexdigest()[:16], 16)
            rng = _random.Random(seed)
            made = 0
            attempts = 0
            while made < kw_aug and attempts < kw_aug * 4:
                attempts += 1
                t = base["text"]
                n_steps = 1 + (1 if rng.random() < 0.4 else 0)
                for _ in range(n_steps):
                    t = _kw_transform(t, rng)
                if rng.random() < 0.25:
                    t = _kw_typo(t, rng)
                if any(ch in t for ch in "{}") or "\n" in t:
                    continue
                if add(t, base["action"], base["template_family"]):
                    made += 1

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
                "subtype": "off_topic",
                "args": {},
                "source": "spec_synthesis_negative",
            })
        for i, text in enumerate(_NEGATION_NEGATIVES):
            norm = _normalize(text)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            rows.append({
                "text": norm,
                "tool": "none",
                "action": "none",
                "target": "none",
                "template_family": "auto_neg_neg:%d" % (i % 3),
                "split": "train",
                "intent": "none",
                "subtype": "negation",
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
    reasons = []
    if cand_metrics["all_top1"] < base_metrics["all_top1"] - float(cfg["val_top1_tolerance"]) - 1e-9:
        reasons.append(
            "val all-row top-1 %s < baseline %s - %.3f"
            % (cand_metrics["all_top1"], base_metrics["all_top1"],
               float(cfg["val_top1_tolerance"]))
        )
    if cand_metrics["conditional_top1"] < base_metrics["conditional_top1"] - float(cfg["val_cond_top1_tolerance"]) - 1e-9:
        reasons.append(
            "val conditional top-1 %s < baseline %s - %.3f"
            % (cand_metrics["conditional_top1"], base_metrics["conditional_top1"],
               float(cfg["val_cond_top1_tolerance"]))
        )
    if cand_metrics["false_route_rate"] > float(cfg["val_false_route_max"]) + 1e-12:
        reasons.append(
            "val false-route %s > %s"
            % (cand_metrics["false_route_rate"], float(cfg["val_false_route_max"]))
        )
    if cand_metrics["abstention_rate_positives"] > float(cfg["val_abstain_pos_max"]) + 1e-12:
        reasons.append(
            "val abstain on positives %s > %s"
            % (cand_metrics["abstention_rate_positives"],
               float(cfg["val_abstain_pos_max"]))
        )
    old_min = float(cfg.get("old_val_top1_min", 0.0) or 0.0)
    if cand_metrics["all_top1"] < old_min - 1e-9:
        reasons.append(
            "val old-class top-1 %s < %s"
            % (cand_metrics["all_top1"], old_min)
        )
    cond_min = float(cfg.get("old_val_cond_min", 0.0) or 0.0)
    if cand_metrics["conditional_top1"] < cond_min - 1e-9:
        reasons.append(
            "val old-class conditional top-1 %s < %s"
            % (cand_metrics["conditional_top1"], cond_min)
        )
    return reasons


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
        else:
            # ---- synthesize examples for missing classes (or all classes on rebuild)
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
                return finish(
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
                return finish(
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


def request_update(tools, out_dir=None, mcp_tools=None, **kw):
    """Opt-in hook: after a registry change, schedule a background retrain.

    Disabled unless ``REBAR_SEMANTIC_AUTOROUTE=1`` (returns ``None`` then).
    Never blocks and never raises: a failure is reported as a schedule dict
    with ``scheduled: False`` so the registry caller's response is untouched.
    """
    if not autoroute_enabled():
        return None
    try:
        artifact, out = _hook_paths(out_dir)
        return schedule_update(tools, artifact_path=artifact, out_dir=out,
                               mcp_tools=mcp_tools, **kw)
    except Exception as exc:
        return {"scheduled": False, "reason": "hook error: %s" % exc}


def maybe_update_on_init(tools, out_dir=None, mcp_tools=None):
    """Opt-in startup catch-up: schedule only when the artifact is stale.

    A process that starts after a tool was registered or removed while it was
    down sees a digest/class mismatch; schedule the same gated job in the
    background. Nothing is imported or called when the flag is off.
    """
    if not autoroute_enabled():
        return None
    try:
        artifact, out = _hook_paths(out_dir)
        st = update_status(tools, artifact, mcp_tools=mcp_tools)
        status = st.get("status")
        if status in ("needs_retrain", "error"):
            res = schedule_update(tools, artifact_path=artifact, out_dir=out,
                                  mcp_tools=mcp_tools)
            return {
                "status": status,
                "scheduled": bool(res.get("scheduled")),
                "reason": res.get("reason"),
                "schedule": res,
                "missing_tools": st.get("missing_tools", []),
                "mcp_missing_tools": st.get("mcp_missing_tools", []),
                "torch_available": res.get("torch_available",
                                           torch_available()),
            }
        return {"status": status, "scheduled": False}
    except Exception as exc:
        return {"status": "error", "scheduled": False, "error": str(exc)}


# ----------------------------------------------------------- background job
_JOBS = {}
_JOBS_LOCK = threading.Lock()
DEFAULT_LOCK_TIMEOUT_S = 3600


def _pid_alive(pid):
    """True when ``pid`` is a live process (or exists and we lack permission)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False
    return True


def _lock_owner_pid(lock_path):
    try:
        with open(lock_path, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and data.get("pid") is not None:
            return data.get("pid")
    except Exception:
        pass
    return None


def _lock_running(lock_path, stale_after=3600):
    """True when the lock exists and its owner is alive (or cannot be checked)."""
    try:
        st = os.stat(lock_path)
    except FileNotFoundError:
        return False
    except OSError:
        return False
    pid = _lock_owner_pid(lock_path)
    if pid is not None:
        if not _pid_alive(pid):
            return False
        return True
    return (time.time() - st.st_mtime) <= stale_after


def _acquire_lock(lock_path, stale_after=3600):
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    try:
        st = os.stat(lock_path)
        pid = _lock_owner_pid(lock_path)
        stale = (time.time() - st.st_mtime) > stale_after
        if pid is not None and not _pid_alive(pid):
            stale = True
        if stale:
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
                    gate_config=None, lock_path=None, stale_after=3600,
                    mcp_tools=None):
    """Start a background retrain; return immediately (never blocks serving).

    The lockfile makes concurrent callers no-op: the second caller gets
    {"scheduled": False, "reason": "already_running"}. Status is observable
    in ``status.json`` inside out_dir (also returned as status_path).
    """
    out_dir = out_dir or DEFAULT_OUT_DIR
    lock_path = lock_path or os.path.join(out_dir, "autotrain.lock")
    status_path = _status_path(out_dir)
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        return {
            "scheduled": False,
            "reason": "out dir not writable: %s" % exc,
            "lock_path": lock_path,
            "status_path": status_path,
        }
    try:
        acquired = _acquire_lock(lock_path, stale_after=stale_after)
    except OSError as exc:
        return {
            "scheduled": False,
            "reason": "out dir not writable: %s" % exc,
            "lock_path": lock_path,
            "status_path": status_path,
        }
    if not acquired:
        return {
            "scheduled": False,
            "reason": "already_running",
            "lock_path": lock_path,
            "status_path": status_path,
        }
    try:
        tools_copy = copy.deepcopy(merge_tool_maps(tools, mcp_tools))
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

    try:
        _write_status(out_dir, {
            "state": "running",
            "artifact": os.path.abspath(artifact_path),
            "out_dir": os.path.abspath(out_dir),
            "started_unix": int(time.time()),
            "scheduled": True,
            "pid": os.getpid(),
            "mcp_tools": sorted(mcp_tool_specs(mcp_tools)) if mcp_tools else [],
            "torch_available": torch_available(),
        })
    except OSError as exc:
        try:
            os.unlink(lock_path)
        except OSError:
            pass
        return {
            "scheduled": False,
            "reason": "out dir not writable: %s" % exc,
            "lock_path": lock_path,
            "status_path": status_path,
        }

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
        "torch_available": torch_available(),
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
    out["running"] = _lock_running(lock_path)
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
