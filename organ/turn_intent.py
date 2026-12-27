"""Central turn understanding: what is the user asking for, and in what style?

Every API turn goes through :func:`route` before the MCP, repository or core
handlers.  The router is deliberately small and CPU-first:

* a compact set of canonical intent/style descriptions is scored with the
  existing MiniLM pair encoder (``models/actionability_head/pair_encoder``);
* a few high-precision lexical patterns remain as fast paths/overrides;
* an active repository-review state is authoritative for tool-result turns.

Downstream modules consume the returned decision instead of owning their own
keyword lists.  The canonical intents cover the existing lanes (web, explain,
summarize, documents, records, files, code, and so on); the current dispatcher
routes ``repo_review`` to the repo agent, tool-capable intents to the harness
MCP path, and the remaining intents to the core REBAR pipeline.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_PAIR_DIR = _ROOT / "models" / "actionability_head" / "pair_encoder"

_URL_RE = re.compile(r"(?:https?://|file://|ssh://|git@)[^\s`'\"<>]+")
_PATH_RE = re.compile(r"(?<![\w])(?:~|\.{1,2})?/[\w.@+/-]+")
_OWNER_REPO_RE = re.compile(r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)\b")

# High-precision fast paths.  These are intentionally centralized here; the
# canonical descriptors below are the generalisation path for paraphrases.
_REPO_TASK_RE = re.compile(
    r"\bclone\b[\s\S]{0,240}\b(?:architect\w*|overview|structure|layers?|"
    r"codebase|repo(?:sitory)?|source|project|explain|describe)\b", re.I)
_SIMPLE_RE = re.compile(
    r"\b(?:simple|simpler|simplest|less\s+technical|non[-\s]?technical|"
    r"plain\s+english|plain[-\s]language|beginner|lay(?:man|person)|"
    r"eli5|executive|high[-\s]level|no\s+jargon|no\s+technical|"
    r"easy\s+to\s+understand|dummy|non[-\s]?engineer|manager|"
    r"grandma|five[-\s]?year[-\s]?old|5[-\s]?year[-\s]?old)\b",
    re.I)
_TECHNICAL_RE = re.compile(
    r"\b(?:technical|detailed|deep\s+dive|implementation|engineer(?:ing)?|"
    r"architecture\s+details|for\s+developers)\b", re.I)
_STYLE_FOLLOWUP_RE = re.compile(
    r"\b(?:make\s+(?:it|that|this)\s+(?:simpler|easier|less\s+technical|"
    r"more\s+technical)|simplify\s+(?:it|that|this)|(?:less|more)\s+technical|"
    r"plain\s+english|technical\s+version|simple\s+version|"
    r"dumb\s+it\s+down|explain\s+(?:it|that|this)\s+(?:simply|more\s+simply))\b",
    re.I)

_FAST_INTENTS = (
    ("compaction", re.compile(r"\b(?:compact(?:ion)?|conversation\s+summary)\b", re.I)),
    ("summarize", re.compile(r"\b(?:summari[sz]e|summary)\b", re.I)),
    ("translate", re.compile(r"\btranslat(?:e|ion)\b", re.I)),
    ("web_research", re.compile(
        r"\b(?:search\s+the\s+web|web\s+search|look\s+up\s+online|"
        r"current\s+news|latest\s+(?:news|information))\b", re.I)),
    ("code", re.compile(
        r"\b(?:write|fix|debug|implement|refactor)\b[\s\S]{0,80}"
        r"\b(?:code|function|class|script|program|python|javascript|rust)\b",
        re.I)),
    ("file", re.compile(
        r"\b(?:read|open|write|create|edit|delete|list)\b[\s\S]{0,80}"
        r"\b(?:file|folder|directory|path)\b", re.I)),
    ("error_explain", re.compile(
        r"\b(?:error|exception|traceback|stack\s+trace)\b|"
        r"\bwhy\s+(?:does|did|is|won't)\b[\s\S]{0,60}"
        r"\b(?:fail|crash|error|not\s+work|break)\b", re.I)),
    ("plan", re.compile(
        r"\b(?:plan|itinerary|roadmap|break\s+(?:this|it)\s+down)\b", re.I)),
    ("math", re.compile(
        r"\b(?:calculate|compute|solve|arithmetic)\b|"
        r"\d+\s*[+\-*/^]\s*\d+", re.I)),
    ("compare", re.compile(r"\bcompare\b", re.I)),
    ("doc_analysis", re.compile(
        r"\b(?:analy[sz]e|review|explain)\b[\s\S]{0,80}"
        r"\b(?:document|report|paper|pdf|long\s+(?:text|document))\b", re.I)),
    ("writing", re.compile(
        r"\b(?:write|rewrite|draft|edit)\b[\s\S]{0,80}"
        r"\b(?:email|letter|essay|story|poem|post|message|paragraph|prose)\b",
        re.I)),
    ("explain", re.compile(
        r"\b(?:explain|what\s+does|how\s+does|why\s+does)\b[\s\S]{0,80}"
        r"\b(?:concept|work|mean|error|exception|function|module)\b", re.I)),
    ("records", re.compile(
        r"\b(?:remember|record|save|lookup|retrieve|list)\b[\s\S]{0,60}"
        r"\b(?:memory|records?|notes?|tasks?|reminders?)\b", re.I)),
    ("greeting", re.compile(
        r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))\b", re.I)),
    ("help", re.compile(
        r"\b(?:what\s+can\s+you\s+do|how\s+(?:do|can)\s+i\s+use|help\s+me\s+use)\b",
        re.I)),
    ("followup", re.compile(
        r"^\s*(?:and\b|what\s+about\b|how\s+about\b|tell\s+me\s+more\b|"
        r"the\s+(?:first|second|third|last)\s+one\b)", re.I)),
)

# One canonical descriptor list per intent.  A couple of intents carry
# paraphrases; all descriptions are scored in one batched pass.
_INTENTS = {
    "repo_review": [
        "clone a repository and explain its architecture and source code",
        "review a codebase and describe its structure and components",
        "read the files of a git repository and give an architectural overview",
    ],
    "harness_tool": [
        "use the provided tool to perform an action on the user's behalf",
        "call a function or MCP tool with arguments",
        "read, write, or search local files using the offered tools",
    ],
    "explain": ["explain a concept, define a term, or teach how something works"],
    "error_explain": [
        "explain an error message or why code behaves a certain way"],
    "summarize": ["summarize a document, article, or long text"],
    "web_research": ["search the web and answer with current information"],
    "records": [
        "look up or manage items in the user's records, notes, or memory"],
    "translate": ["translate text between languages"],
    "writing": ["write, rewrite, or edit prose, email, or creative text"],
    "math": ["calculate or solve a math problem"],
    "code": ["write, modify, or debug computer code"],
    "file": ["read, open, create, or modify a file or folder"],
    "image": ["analyze, describe, or generate an image"],
    "audio": ["transcribe or understand audio"],
    "plan": ["make a plan or break down a complex task"],
    "compare": ["compare two or more options or documents"],
    "greeting": ["greet the assistant or make casual conversation"],
    "help": ["ask what the assistant can do or how to use it"],
    "followup": ["ask a follow-up question about the previous answer"],
    "doc_analysis": ["analyze a long document and explain it with citations"],
    "code_review": ["review code for quality, bugs, or security"],
    "data": ["analyze data, tables, or spreadsheets"],
    "compaction": ["summarize or compact the conversation history"],
    "general": ["ask a general knowledge question or chat about an unknown topic"],
}

_STYLE_INTENTS = {
    "simple": [
        "give a simple non-technical explanation in plain language",
        "explain this for a beginner or a manager with no jargon",
        "give a high-level executive summary",
    ],
    "technical": [
        "give a detailed technical explanation with architecture and implementation details",
        "explain in technical depth for an engineer",
    ],
}

# Intents that may legitimately use harness/MCP tools.  Core lanes stay in the
# core pipeline; an explicit tool request always goes to the harness path.
_TOOL_INTENTS = {
    "harness_tool", "file", "code", "web_research", "code_review", "data",
}

_PAIR_MODEL = None
_PAIR_TOK = None


def _model_enabled():
    raw = os.environ.get("REBAR_TURN_INTENT")
    if raw is not None:
        return str(raw).strip().lower() not in ("0", "false", "off", "no")
    return True


def _pair_model():
    global _PAIR_MODEL, _PAIR_TOK
    if _PAIR_MODEL is not None:
        return _PAIR_MODEL, _PAIR_TOK
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = os.environ.get("REBAR_TURN_INTENT_MODEL") or str(_PAIR_DIR)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True)
    device = os.environ.get("REBAR_TURN_INTENT_DEVICE", "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    model = model.to(device).eval()
    _PAIR_MODEL, _PAIR_TOK = model, tok
    return _PAIR_MODEL, _PAIR_TOK


def _score_descriptions(text, descriptions):
    if not descriptions or not _model_enabled():
        return []
    try:
        import torch
        model, tok = _pair_model()
        dev = next(model.parameters()).device
        vals = []
        for start in range(0, len(descriptions), 32):
            batch = descriptions[start:start + 32]
            b = tok([text] * len(batch), batch, padding=True,
                    truncation=True, max_length=256,
                    return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model(**b).logits.squeeze(-1).reshape(-1)
            vals.extend(out.detach().cpu().tolist())
        return [float(v) for v in vals]
    except Exception:
        return []


def _group_scores(text, groups):
    flat, owners = [], []
    for name, descriptions in groups.items():
        for description in descriptions:
            flat.append(description)
            owners.append(name)
    values = _score_descriptions(text, flat)
    if len(values) != len(flat):
        return {}
    best = {}
    for owner, value in zip(owners, values):
        if owner not in best or value > best[owner]:
            best[owner] = value
    return best


def _model_scores(text):
    if not _model_enabled():
        return {}
    return {
        "intent": _group_scores(text, _INTENTS),
        "style": _group_scores(text, _STYLE_INTENTS),
    }


def extract_target(text):
    """The repository URL/path/slug in a request, if any."""
    m = _URL_RE.search(text or "")
    if m:
        return m.group(0).rstrip(".,);:")
    m = _PATH_RE.search(text or "")
    if m:
        return m.group(0).rstrip(".,);:")
    m = _OWNER_REPO_RE.search(text or "")
    if m:
        return m.group(1)
    return ""


def _pick_style(text, model):
    if _SIMPLE_RE.search(text or ""):
        return "simple", 0.99, "lexical"
    if _TECHNICAL_RE.search(text or ""):
        return "technical", 0.95, "lexical"
    scores = (model or {}).get("style") or {}
    simple = scores.get("simple", -99.0)
    technical = scores.get("technical", -99.0)
    if simple >= 0.08 and simple >= technical + 0.03:
        return "simple", max(0.0, min(1.0, simple)), "model"
    return "technical", 0.5, "default"


def _pick_intent(text, model):
    for label, pattern in _FAST_INTENTS:
        if pattern.search(text or ""):
            return label, 0.9, "lexical"
    scores = (model or {}).get("intent") or {}
    if scores:
        label = max(scores, key=scores.get)
        score = scores[label]
        if score >= 0.06:
            return label, max(0.0, min(1.0, score)), "model"
    return "general", 0.5, "default"


def _active_repo_turn(ctl, text, messages):
    try:
        import repo_agent
        return repo_agent.active_state(ctl, text, messages)
    except Exception:
        return None


def _last_repo_review(ctl):
    try:
        import repo_agent
        return repo_agent.last_review(ctl)
    except Exception:
        return None


def route(ctl, text, tools=None, messages=None, mcp_available=False):
    """Return the decision that drives this turn.

    Keys:
      intent      canonical name (repo_review, explain, summarize, ...)
      style       ``simple`` or ``technical`` (default)
      handler     ``repo_review`` | ``harness_tools`` | ``core``
      target      repo URL/path/slug when present
      confidence  0..1 for the selected intent
      evidence    ``active_state`` | ``lexical`` | ``model`` | ``default``
    """
    text = str(text or "")
    tools = tools or []
    messages = messages or []
    target = extract_target(text)
    active = _active_repo_turn(ctl, text, messages)
    last = _last_repo_review(ctl)
    model = _model_scores(text)
    style, style_conf, style_evidence = _pick_style(text, model)
    intent, confidence, evidence = _pick_intent(text, model)

    # Repository review needs a target (or an in-flight review state).  A
    # lexical clone+overview request and a model-positive clone request both
    # qualify; a bare "explain this codebase" stays in the core pipeline.
    repo_lexical = bool(_REPO_TASK_RE.search(text) and target)
    repo_model = bool(intent == "repo_review" and target
                      and confidence >= 0.12 and evidence == "model")
    if active is not None:
        intent, handler, confidence, evidence = (
            "repo_review", "repo_review", 0.99, "active_state")
    elif last is not None and not target and _STYLE_FOLLOWUP_RE.search(text):
        intent, handler, confidence, evidence = (
            "repo_review", "repo_review", 0.95, "style_followup")
        target = str(last.get("target") or "")
    elif repo_lexical or repo_model:
        intent, handler, confidence, evidence = (
            "repo_review", "repo_review", 0.99 if repo_lexical else confidence,
            "lexical" if repo_lexical else "model")
    elif (tools or mcp_available) and intent in _TOOL_INTENTS:
        handler = "harness_tools"
    else:
        handler = "core"
    return {
        "intent": intent,
        "style": style,
        "handler": handler,
        "target": target,
        "confidence": round(float(confidence), 3),
        "evidence": evidence,
        "style_confidence": round(float(style_conf), 3),
        "style_evidence": style_evidence,
        "model_scores": model,
    }
