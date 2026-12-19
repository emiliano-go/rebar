"""Tool registry, MCP specs and synthetic example generation for semantic autotraining."""
from __future__ import annotations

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
from .paths import SEMANTIC_HEAD as DEFAULT_ARTIFACT  # noqa: E402
from .paths import SHIPPED_INTENT_CKPT as DEFAULT_CKPT  # noqa: E402
from .paths import registry_path as _registry_path  # noqa: E402
FEATURE_CACHE = os.path.join(_PILOT, "features_v3.npz")
DEFAULT_OUT_DIR = os.path.join(_PILOT, "exp", "autotrain")


DEFAULT_TOOLS = os.environ.get("REBAR_REGISTRY_FILE") or _registry_path()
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
    p = path or os.environ.get("REBAR_REGISTRY_FILE") or _registry_path()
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
