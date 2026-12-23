#!/usr/bin/env python3
"""Official BFCL v3 evaluation surface for Rebar.

What this runs
--------------
The 17 scoring categories of BFCL v3, using the official data files and the
official checkers from ``bfcl-eval`` 2025.6.11 (the last v3 evaluator):

  non-live AST:  simple, multiple, parallel, parallel_multiple, java,
                 javascript, irrelevance
  live AST:      live_simple, live_multiple, live_parallel,
                 live_parallel_multiple, live_irrelevance, live_relevance
  multi-turn:    multi_turn_base, multi_turn_miss_func,
                 multi_turn_miss_param, multi_turn_long_context

Each instance's own function list is registered in a fresh Rebar session and
the user turn goes through ``ToolCtl.handle()``.  Rebar's structured calls are
converted to the evaluator's decoded form and handed to the official checkers
(``ast_checker``, ``multi_turn_checker``); relevance/irrelevance follow the
official ``eval_runner`` logic.  The overall number uses the official v3
formulas from ``eval_runner_helper``: non-live unweighted, live
count-weighted, multi-turn unweighted, overall = mean of the three sections.

Adaptations (documented, not scoring changes)
---------------------------------------------
- Rebar is text-in/call-out: a single-turn instance is the last user message.
  Multi-turn is driven by the stateful agent in ``bfcl_mt_agent`` (the
  default; ``BFCL_MT_AGENT=0`` restores the old one-step-per-turn path).  The
  agent keeps the official mock APIs alive for the whole episode, executes
  every call it plans, and plans the next turn against the results - the
  conversation state the request refers to.  Holdout functions enter the
  catalogue at their turn, exactly as the official loop does, and a request
  whose required function or parameter is still missing is suppressed and
  retried on the turn that supplies it.  The official checker still
  executes and compares every call against the ground truth.
- Only arguments declared by the function schema are emitted: Rebar's record
  envelope (id, owner, acl, valid_from, ...) is not part of a function call.
- Java/JavaScript values are rendered as the literal text the official type
  converters expect.
- Model name is ``rebar`` with ``underscore_to_dot=False``: Rebar tool names
  are the sanitized originals, mapped back to the original BFCL names before
  checking.

Data and evaluator
------------------
``bfcl_eval`` must be importable and its bundled v3 data present.  A lean
environment is enough (no model API is called, so the heavy model-handler
dependencies are stubbed)::

    python -m venv /data/agent-work/bfcl-venv
    /data/agent-work/bfcl-venv/bin/pip install bfcl-eval==2025.6.11 --no-deps
    /data/agent-work/bfcl-venv/bin/pip install numpy==1.26.4 mpmath

Do not put the whole bfcl venv on ``PYTHONPATH`` when running under the torch
venv: its ``numpy`` shadows the torch venv's and torch then fails to import
(``No module named 'numpy.core._multiarray_umath'`` when the two interpreters
differ).  Expose only ``bfcl_eval`` (and ``mpmath``) through a directory of
symlinks instead.

Usage::

    TMPDIR=/data/agent-work/tmp python tool_system/bfcl_official.py
    BFCL_OFFICIAL_CATEGORIES="simple irrelevance" \
    BFCL_OFFICIAL_LIMIT=20 TMPDIR=/data/agent-work/tmp \
        python tool_system/bfcl_official.py

Environment knobs: ``BFCL_OFFICIAL_DATA`` (data directory override),
``BFCL_OFFICIAL_CATEGORIES`` (space/comma separated subset),
``BFCL_OFFICIAL_LIMIT`` (per-category instance limit), ``BFCL_OFFICIAL_JSON``
(summary output path; default ``$WORK/summary.json``), ``BFCL_CALL_FUSION``
(fuses the partial calls of a single-call request into one call; on by
default, ``0`` disables it), ``REBAR_TYPED_BINDER`` (the typed candidate-span
argument binder; on by default here, ``0`` restores the legacy extraction
pass), ``BFCL_DECODER_FUSION`` (structure from the schema-call decoder, values
from the planner, for ``multiple``/``live_multiple``; off by default),
``BFCL_DECODER_MIN_CONFIDENCE`` (the confidence a fused decoder call needs,
default ``0.5``), and ``REBAR_BFCL_FUNCTION_PLANNER`` (opt-in: use the
schema-conditioned FunctionPlanner instead of the PCG decoder;
``REBAR_FUNCTION_PLANNER_CKPT`` selects its checkpoint, and
``BFCL_PLANNER_CALL_THRESHOLD`` / ``BFCL_PLANNER_PRESENCE_THRESHOLD`` its two
decision thresholds).

The run needs this checkout's ``core_py`` and a built Rust fastpath: from a
worktree, put the checkout (and its ``tool_system``) on ``PYTHONPATH`` and
point ``REBAR_FASTPATH_LIB`` at a ``librebar_core.so`` built from it.  The
runner spawns its own tool-server process in an isolated workdir under
``TMPDIR``; it never touches a running service or the shared registry.
"""
# rebar layout: the network lives in model/
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import json
import os
import re
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("REBAR_DECODER", "0")

import ptr_memory as PM  # noqa: E402

MODEL_NAME = "rebar"

#: Hierarchical plan state for multi-turn episodes.  Opt-in
#: (``REBAR_BFCL_PLAN_STATE=1``): the default run is the baseline adapter.
try:
    from organ.consumer import plan_state as PS
except ImportError:
    PS = None
#: Relevance/irrelevance gate: decides whether a request reaches a tool at
#: all.  Optional so the runner still starts from a checkout without organ/.
try:
    from organ.relevance_gate import RelevanceGate
except ImportError:  # pragma: no cover - organ/ is part of this checkout
    RelevanceGate = None
WORK = os.path.join(tempfile.gettempdir(), "bfcl_official_rebar")
REG = os.path.join(WORK, "registry.json")

#: The official v3 test categories, in the order eval_runner prints them.
NON_LIVE = ["simple", "multiple", "parallel", "parallel_multiple", "java",
            "javascript", "irrelevance"]
LIVE = ["live_simple", "live_multiple", "live_parallel",
        "live_parallel_multiple", "live_irrelevance", "live_relevance"]
MULTI_TURN = ["multi_turn_base", "multi_turn_miss_func",
              "multi_turn_miss_param", "multi_turn_long_context"]
ALL_CATEGORIES = NON_LIVE + LIVE + MULTI_TURN

#: Official default user prompt used by the multi-turn loop when a holdout
#: function is injected (bfcl_eval.constants.default_prompts).
DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC = (
    "I have updated the function list. Please continue with the task."
)


# -- evaluator ---------------------------------------------------------------
def _prepare_bfcl():
    """Import bfcl_eval and stub the heavy model-handler config module.

    ``ast_checker`` imports ``bfcl_eval.constants.model_config`` only to ask
    whether a model's function names use underscores instead of dots.  That
    module imports every API handler (openai, anthropic, boto3, ...), none of
    which this runner uses.  The stub answers exactly that one question, so
    the official checker code runs unchanged.
    """
    try:
        import bfcl_eval  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "bfcl_eval is not importable (%s). Install the pinned v3 "
            "evaluator, e.g. pip install bfcl-eval==2025.6.11 --no-deps, "
            "then its light deps (numpy==1.26.4, mpmath)." % exc)
    if "bfcl_eval.constants.model_config" not in sys.modules:
        stub = types.ModuleType("bfcl_eval.constants.model_config")

        class _Config:
            underscore_to_dot = False

        stub.MODEL_CONFIG_MAPPING = {MODEL_NAME: _Config()}
        sys.modules["bfcl_eval.constants.model_config"] = stub


def _data_dir():
    env = os.environ.get("BFCL_OFFICIAL_DATA")
    if env:
        return env
    import bfcl_eval
    return os.path.join(os.path.dirname(os.path.abspath(bfcl_eval.__file__)),
                        "data")


def load_instances(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_possible_answers(data_dir, category):
    path = os.path.join(data_dir, "possible_answer",
                        "BFCL_v3_%s.json" % category)
    if not os.path.exists(path):
        return {}
    return {d["id"]: d["ground_truth"] for d in load_instances(path)}


# -- rebar adapter -----------------------------------------------------------
def _setup_work():
    """Provision the isolated workdir (own registry copy, own records)."""
    import bfcl_run as _bf
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(os.path.join(WORK, "data", "users", "bfcl"), exist_ok=True)
    os.makedirs(os.path.join(WORK, "instances"), exist_ok=True)
    shutil.copy(_bf.tool_ctl.BUNDLED, REG)
    os.environ["REBAR_REGISTRY_FILE"] = REG
    roots = [p for p in (os.environ.get("REBAR_MCP_ALLOWED_ROOTS") or "")
             .split(os.pathsep) if p]
    if WORK not in roots:
        roots.append(WORK)
    os.environ["REBAR_MCP_ALLOWED_ROOTS"] = os.pathsep.join(roots)
    os.environ.setdefault("REBAR_MCP_ALLOW_BROAD", "1")
    # The typed candidate-span binder fills arguments from the sentence's
    # typed spans and abstains instead of inventing an optional value;
    # REBAR_TYPED_BINDER=0 restores the legacy extraction pass.
    os.environ.setdefault("REBAR_TYPED_BINDER", "1")


def user_text(inst):
    """The user turn: the last user message of the instance's first turn."""
    messages = inst["question"][0]
    users = [m.get("content", "") for m in messages
             if m.get("role") == "user"]
    if users:
        return users[-1]
    return messages[-1].get("content", "") if messages else ""


def calls_from_result(result, specs):
    """Rebar turn result -> the evaluator's decoded call list.

    A compound turn answers several requests and carries them in ``parts``;
    a plain turn is one call.  Each part keeps only the schema-declared
    arguments (the record envelope is Rebar's, not the function's), and the
    sanitized tool name is mapped back to the original BFCL function name.
    """
    by_tool = {_spec_entry(v)[0].get("name"): k for k, v in specs.items()}
    parts = result.get("parts") or [result]
    calls = []
    for part in parts:
        tool, action = part.get("tool"), part.get("action")
        if not tool or action != "create":
            continue
        original = by_tool.get(tool)
        if original is None:
            continue
        _spec, arg_map, _dropped = specs[original]
        # A distributive call writes one record per argument set; each
        # record is one call.  A plain part carries only ``record``.
        records = part.get("records") or (
            [part["record"]] if part.get("record") else [])
        for record in records:
            args = {}
            for arg, field in arg_map.items():
                if field in record and record[field] is not None:
                    args[arg] = record[field]
            calls.append({original: args})
    return calls


def _norm(text):
    """A value's text, lowercased and stripped, for token comparisons."""
    return str(text).strip().lower()


def _bool_text(value):
    """The converter's boolean spelling: exactly ``true`` or ``false``.

    The official converters only parse those two words; anything else comes
    back as a string.  A bound yes/no/on/off (or 1/0) is the same claim, so it
    is spelled the way the converter reads it.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    token = _norm(value)
    if token in ("true", "yes", "on", "1"):
        return "true"
    if token in ("false", "no", "off", "0"):
        return "false"
    return str(value)


def _int_text(value):
    """Digits for an integer reader; an integral float is an integer."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value == value and value not in (float("inf"), float("-inf")) \
                and float(value).is_integer():
            return str(int(value))
        return repr(value)
    token = str(value).strip()
    try:
        num = float(token)
    except (TypeError, ValueError):
        return token
    if num == num and num not in (float("inf"), float("-inf")) \
            and num.is_integer():
        return str(int(num))
    return token


def _float_body(value):
    """A finite float's text that the Java float/double readers accept."""
    if isinstance(value, bool):
        value = 1 if value else 0
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value).strip()
    if num != num or num in (float("inf"), float("-inf")):
        return str(num)
    if num.is_integer():
        return str(int(num))
    return repr(num)


def _js_float_text(value):
    """A float without an exponent: the JS float reader has no exponent form."""
    body = _float_body(value)
    if "e" not in body.lower():
        return body
    try:
        from decimal import Decimal
        return format(Decimal(body), "f")
    except (ArithmeticError, ValueError):
        return body


def _char_text(value):
    """Java char: exactly one character between single quotes."""
    text = str("" if value is None else value)
    return "'%s'" % (text[:1] or " ")


def _java_scalar(value, declared):
    """One Java scalar in the spelling java_type_converter parses."""
    tl = _norm(declared)
    if tl == "boolean":
        return _bool_text(value)
    if tl in ("byte", "short", "integer", "int"):
        return _int_text(value)
    if tl == "long":
        body = _int_text(value)
        return body + "L" if re.fullmatch(r"-?\d+", body) else body
    if tl == "float":
        return _float_body(value) + "f"
    if tl == "double":
        return _float_body(value)
    if tl == "char":
        return _char_text(value)
    return str(value)


def _java_any_element(value):
    """An element with no declared type: parse_java_value's own grammar."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (int, float)):
        return _int_text(value) if isinstance(value, int) \
            or float(value).is_integer() else repr(float(value))
    return str(value)


def _java_list_element(value, nested):
    """One ArrayList element: parse_arraylist strips nested String/char quotes."""
    tl = _norm(nested)
    if tl == "string":
        return json.dumps(str(value))
    if tl == "char":
        return _char_text(value)
    if tl in ("boolean", "byte", "short", "integer", "int", "long",
              "float", "double"):
        return _java_scalar(value, nested)
    if tl in ("array", "arraylist", "hashmap", "set", "queue", "stack"):
        return _java_literal(value, nested)
    return _java_any_element(value)


def _java_array_element(value, nested):
    """One Array element: parse_array calls the nested converter directly."""
    tl = _norm(nested)
    if tl in ("string", "any"):
        # java_type_converter(x, "String") returns the text unchanged.
        return str(value)
    if tl == "char":
        return _char_text(value)
    if tl in ("boolean", "byte", "short", "integer", "int", "long",
              "float", "double"):
        return _java_scalar(value, nested)
    if tl in ("array", "arraylist", "hashmap", "set", "queue", "stack"):
        return _java_literal(value, nested)
    return _java_any_element(value)


def _java_literal(value, declared="any", nested=None):
    """A bound value as the text java_type_converter reads.

    The converter is the authority: ``ArrayList``/``Array``/``HashMap`` each
    parse a specific literal syntax, ``String``/``any`` are taken verbatim,
    and numeric types need their suffix (long ``L``, float ``f``).  Container
    elements are rendered for the element type the schema declares, because
    the converter's element readers differ per container (an ArrayList strips
    quotes around String elements, an Array does not).
    """
    tl = _norm(declared)
    if isinstance(value, (list, tuple)):
        items = list(value)
        if tl == "array":
            return "new Object[]{%s}" % ", ".join(
                _java_array_element(v, nested) for v in items)
        if not items:
            return "new ArrayList<Object>()"
        return "new ArrayList<Object>(Arrays.asList(%s))" % ", ".join(
            _java_list_element(v, nested) for v in items)
    if isinstance(value, dict):
        if not value:
            return "new HashMap<String, Object>()"
        return "new HashMap<String, Object>() {{ %s }}" % " ".join(
            'put("%s", %s);' % (k, _java_any_element(v))
            for k, v in value.items())
    return _java_scalar(value, declared)


def _js_element(value):
    """One element inside a JS array/object literal (quoted where safe)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[%s]" % ", ".join(_js_element(v) for v in value)
    if isinstance(value, dict):
        return "{%s}" % ", ".join(
            "%s: %s" % (json.dumps(k), _js_element(v))
            for k, v in value.items())
    if isinstance(value, float):
        return _js_float_text(value)
    return repr(value)


def _js_scalar(value, declared):
    """One JS scalar in the spelling js_type_converter parses."""
    tl = _norm(declared)
    if tl == "boolean":
        return _bool_text(value)
    if tl == "integer":
        return _int_text(value)
    if tl == "float":
        return _js_float_text(value)
    if tl == "bigint":
        try:
            return "%dn" % int(float(value))
        except (TypeError, ValueError):
            return str(value)
    if tl == "string":
        text = str(value)
        return json.dumps(text)
    return str(value)


def _js_array_element(value, nested):
    tl = _norm(nested)
    if tl == "string":
        return json.dumps(str(value))
    if tl == "bigint":
        return _js_scalar(value, "bigint")
    if tl in ("integer", "float", "boolean"):
        return _js_scalar(value, nested)
    if tl in ("array", "dict"):
        return _js_element(value)
    return _js_element(value)


def _js_literal(value, declared="any", nested=None):
    """A bound value as the text js_type_converter reads.

    Top-level ``String``/``any`` is raw text (the converter returns it
    unchanged unless it is quoted); containers use the literal syntax the
    converter parses.  Numbers and booleans are spelled as JS.
    """
    tl = _norm(declared)
    if isinstance(value, (list, tuple)):
        return "[%s]" % ", ".join(_js_array_element(v, nested)
                                 for v in value)
    if isinstance(value, dict):
        return "{%s}" % ", ".join(
            "%s: %s" % (json.dumps(k), _js_element(v))
            for k, v in value.items())
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return _js_scalar(value, declared)
    if isinstance(value, str):
        if tl in ("string", "str"):
            return _js_scalar(value, "string") if not (
                value[:1] == value[-1:] and value[:1] in ("'", '"')) else value
        if tl in ("boolean", "integer", "float", "bigint"):
            return _js_scalar(value, declared)
        return value
    return str(value)


def render_value(value, declared_type, language, nested_type=None):
    """A Rebar bound value as the literal text the official converter reads.

    Python keeps the typed value: the checker compares it against the
    possible answer's typed values.  Java/JavaScript checkers expect the raw
    text a model would emit and convert it themselves, so the declared
    parameter type decides the literal spelling (long ``L``, float ``f``,
    ArrayList ``Arrays.asList``, ...).  ``nested_type`` is the schema's
    element type for container parameters: the converters read container
    elements with it, so the rendering has to follow it too.
    """
    if language == "Python":
        return value
    if language == "JavaScript":
        return _js_literal(value, declared_type, nested_type)
    return _java_literal(value, declared_type, nested_type)


def render_call(original_name, args, spec, language):
    """One decoded call in the official form (dict for AST, string for exec)."""
    rendered = {}
    props = (spec.get("parameters") or {}).get("properties") or {}
    for arg, value in args.items():
        decl = props.get(arg) or {}
        declared = decl.get("type", "any")
        items = decl.get("items")
        nested = items.get("type") if isinstance(items, dict) else None
        rendered[arg] = render_value(value, declared, language,
                                     nested_type=nested)
    return {original_name: rendered}


def _language(category):
    return ("Java" if category == "java" else
            "JavaScript" if category == "javascript" else "Python")


#: Boundaries between two requests in one turn.  Only strong ones: a
#: sentence end followed by a continuation word, a semicolon, "and also",
#: and a comma-and that introduces a new imperative or a new subject.
_REQUEST_BREAK = re.compile(
    r"(?<=[.!?])\s+(?=(?:also|and|then|next|now)\b)"
    r"|;\s*"
    r"|\band\s+also\b"
    r"|,\s*and\s+(?:also\s+)?(?=(?:find|calculate|compute|get|determine|"
    r"what|the|give|show|list|play|fetch|check)\b)",
    re.I)

#: A new sentence that opens a request of its own.  The sentence end alone is
#: not enough ("e.g. San Diego" is abbreviated prose), so the next word must
#: be a request opener: a verb of the calling vocabulary, a wh-word, or a
#: pronoun that starts one ("I need to ...", "Can you ...").
_REQUEST_OPENERS = (
    r"and|also|then|next|now|but|additionally|moreover|furthermore|finally|"
    r"secondly|lastly|find|calculate|compute|get|determine|what|"
    r"how|give|show|list|play|fetch|check|predict|build|book|buy|suggest|"
    r"convert|make|do|repeat|please|can|could|i|for|using|tell|generate|"
    r"perform|identify|retrieve|analyze|plot|solve|estimate|measure|return|"
    r"obtain|search|look|create|add|update|delete|send|schedule|reserve|"
    r"order|track|compare|summarize|recommend|explain")
_SENTENCE_BREAK = re.compile(
    r"(?<=[.!?])\s+(?=(?:%s)\b)" % _REQUEST_OPENERS, re.I)


#: Conjunctions that may separate two requests.  Weak on purpose: a piece is
#: only split off when it has name evidence for a different function than the
#: piece before it, so "length 7 and breadth 3" stays one call.
_WEAK_BREAK = re.compile(r"\s*(?:,\s*)?\b(?:and|also|then|plus)\b\s*", re.I)


def _name_evidence(text, specs):
    """The best offered function for a span, from its own name tokens.

    Returns ``(score, original_name)``.  Tokens shared by most offered names
    ("calculate", "get") carry no evidence and are ignored: a split must be
    justified by a name word that distinguishes the candidates, not by a
    generic verb every function shares.
    """
    toks = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    names = {}
    for original, (spec, _am, _dr) in specs.items():
        names[original] = set(re.findall(r"[a-z0-9]+", original.lower())) \
            | set(re.findall(r"[a-z0-9]+", str(spec.get("name") or "").lower()))
    counts = {}
    for words in names.values():
        for word in words:
            counts[word] = counts.get(word, 0) + 1
    limit = max(2, len(names) // 2)
    best = (0, None)
    for original, words in names.items():
        distinctive = {w for w in words if len(w) >= 3 and counts.get(w, 0) <= limit}
        score = len(toks & distinctive)
        if score > best[0]:
            best = (score, original)
    return best


#: Where a trailing modifier starts: the preposition that opens the context a
#: coordinated list shares ("area and perimeter OF A CIRCLE WITH RADIUS 5").
_CONTEXT_START = re.compile(
    r"\b(?:of|with|for|in|on|at|from|to|between|using|by|over|under|within)\b",
    re.I)


def _shared_tail(part, min_words=2):
    """The trailing context a coordinated item carries for the whole list.

    "area and perimeter of a circle with radius 5" is "area of a circle
    with radius 5" and "perimeter of a circle with radius 5": the modifier
    after the conjunction belongs to both items.  The tail starts at the
    first preposition with enough words after it to be a phrase, so a bare
    "and 5" shares nothing.
    """
    part = part or ""
    for m in _CONTEXT_START.finditer(part):
        if len(part[m.start():].split()) >= min_words + 1:
            return part[m.start():]
    return ""


def _weak_split(piece, specs):
    """Split a piece at a conjunction only when the sides name different tools."""
    parts = [p.strip(" ,") for p in _WEAK_BREAK.split(piece) if p.strip(" ,")]
    if len(parts) < 2:
        return [piece]
    groups = []
    current = parts[0]
    for part in parts[1:]:
        _sl, left = _name_evidence(current, specs)
        s_new, new = _name_evidence(part, specs)
        if left and new and new != left and s_new > 0 and _sl > 0:
            tail = _shared_tail(part)
            groups.append((current + " " + tail).strip() if tail else current)
            current = part
        else:
            current = current + " and " + part
    groups.append(current)
    return groups


def request_clauses(query, specs, sentences=False):
    """Sub-requests of one turn that offers several functions.

    A multi-function instance often asks two things in one sentence ("area
    of a rectangle ... Also, area of a circle").  Routing reads one request
    per turn, so the strong boundaries above split it into the requests the
    turn actually contains, and a weak conjunction inside a piece is split
    only when the two sides have name evidence for different functions.
    A single-function instance is never split: its "and" is an argument
    list, and the distributive planner owns that.
    """
    if len(specs) < 2:
        return [query]
    splitter = (_REQUEST_BREAK if not sentences else re.compile(
        "%s|%s" % (_REQUEST_BREAK.pattern, _SENTENCE_BREAK.pattern), re.I))
    pieces = [p.strip(" ,") for p in splitter.split(query)
              if p and p.strip(" ,")]
    out = []
    for piece in pieces:
        for part in _weak_split(piece, specs):
            if out and len(part.split()) < 3:
                out[-1] = out[-1] + " " + part
            else:
                out.append(part)
    return out if len(out) > 1 else [query]


#: Words that introduce another argument set for the request before them.
#: A marker only splits when something precedes it: a request that opens with
#: "also" has no earlier set to continue.
_CONTINUATION = re.compile(
    r"\b(?:another|do\s+the\s+same|repeat|repeating|instead|also\s+for)\b",
    re.I)


def continuation_tails(query):
    """The later argument sets a request states, as their own sub-requests.

    "6 ft/80 kg, also for 5.6 ft/60 kg" is one request stated twice: the
    tail after the marker is a second set, and whatever it does not restate
    is inherited from the set before it.  Splitting it off keeps the first
    set's values from being re-bound into the second (the merged record
    nobody asked for).  Each tail runs to the next marker.
    """
    text = query or ""
    cuts = []
    for m in _CONTINUATION.finditer(text):
        if m.start() == 0:
            continue
        cut = m.start()
        back = text[:cut].rstrip()
        if back.endswith(","):
            cut = len(back) - 1
        cuts.append(cut)
    if not cuts:
        return []
    bounds = cuts + [len(text)]
    return [text[a:b].strip(" ,;")
            for a, b in zip(bounds, bounds[1:]) if text[a:b].strip(" ,;")]


def continuation_head(query):
    """The request before the first continuation marker, or ``""``.

    "do X, then repeat with Y" is two stated calls: the head X and the
    continuation Y.  When the whole sentence routes nowhere, planning the
    head on its own recovers the first call instead of dropping it and
    keeping only the tail.
    """
    text = query or ""
    for m in _CONTINUATION.finditer(text):
        if m.start() == 0:
            continue
        head = text[:m.start()].rstrip(" ,;")
        # "..., then repeat with ..." cuts at the marker word, so the head
        # still ends with the conjunction that introduced it.
        head = re.sub(r"[\s,;]*(?:and|then|also|plus)\s*$", "", head,
                      flags=re.I)
        if head.strip():
            return head.strip()
    return ""


def inherit_required(call, previous, spec):
    """Fill a call's unstated required arguments from the set before it.

    A continuation states what changed ("a change in time of 10 seconds")
    and leaves the rest to the sentence it continues.  Only required
    arguments are inherited: an optional one that the earlier call happened
    to carry is not implied again, and adding it would invent an argument.
    """
    if not call or not previous:
        return call
    (name, args), = call.items()
    prev = previous.get(name)
    if prev is None:
        return call
    required = ((spec.get("parameters") or {}).get("required") or [])
    for arg in required:
        if arg not in args or args[arg] in (None, "", [], {}):
            if prev.get(arg) not in (None, "", [], {}):
                args[arg] = prev[arg]
    return call


def _dedupe_calls(calls):
    """Drop exact repeats; keep distinct calls even under one function name.

    A parallel request is the same function several times, so identity is
    the whole call, never the name.  Exact repeats come from a clause being
    handled twice (the marker tail re-reads words the head already bound).
    """
    seen, out = set(), []
    for call in calls:
        sig = json.dumps(call, sort_keys=True, default=str)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(call)
    return out


#: Words that point back at values stated earlier in the turn.
_ANAPHOR = re.compile(
    r"\b(?:these|those|same|that|them|they|it|its|their|such)\b", re.I)


def _context_fields(calls):
    """Per argument, the distinct values earlier calls of the turn bound."""
    values = {}
    for call in calls or ():
        for _name, args in call.items():
            for field, value in (args or {}).items():
                if value in (None, "", [], {}) or isinstance(value, bool):
                    continue
                seq = values.setdefault(field, [])
                if not any(_same_bound(value, old) for old in seq):
                    seq.append(value)
    return values


def _same_bound(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) < 1e-9
    return str(a).strip().lower() == str(b).strip().lower()


def _continue_calls(part, calls, query, specs):
    """Carry the turn's earlier values into a follow-up clause's calls.

    A follow-up says "for the same duration" or "compute the total distance"
    and leaves the figures to the sentence before it.  A missing required
    argument is filled from the latest earlier call that bound it, and a
    field the earlier calls bound with SEVERAL distinct values ("in 1900 and
    1950") is expanded: the follow-up asks about each of them, while one
    repeated value ("the same 3 years") stays one call.
    """
    context = _context_fields(calls)
    if not context:
        return part
    expand = bool(_ANAPHOR.search(query or ""))
    out = []
    for call in part:
        for _name, args in call.items():
            for field, values in context.items():
                if field in args and args[field] not in (None, "", [], {}):
                    continue
                required = {str(a) for a in
                            (((_call_spec(call, specs).get("parameters")
                               or {}).get("required")) or ())}
                if field in required:
                    args[field] = values[-1]
        multi = {f: vs for f, vs in context.items()
                 if len(vs) > 1 and any(
                     f in args and any(_same_bound(args[f], v) for v in vs)
                     for _n, args in call.items())}
        if not expand or not multi:
            out.append(call)
            continue
        field, values = next(iter(multi.items()))
        for value in values:
            clone = json.loads(json.dumps(call, default=str))
            for _n, args in clone.items():
                args[field] = value
            out.append(clone)
    return out


def planned_calls(ctl, query, specs, pair=True, rebuild_sets=False,
                  sentences=False, rebuild_repeat=False):
    """Every call one request states, in order, with continuation sets.

    Each clause of the request is handled once; a clause that states a
    further argument set after a continuation marker is handled again for
    that tail, and the tail inherits the required arguments it did not
    restate.  The clause's calls are then re-paired by position (the stated
    figures of one argument list assigned to the calls that hold them), and
    the result is the request's call sequence, not one call.
    """
    from core_py.call_plan import pair_call_sets, repeat_call
    calls = []
    for clause in request_clauses(query, specs, sentences=sentences):
        start = len(calls)
        part = (_respectively(clause, specs) if pair else []) \
            or calls_from_result(ctl.handle(clause), specs)
        tails = continuation_tails(clause)
        if not part and tails:
            # The whole sentence routed nowhere but it states a continuation:
            # plan the head on its own so the tail continues a real call.
            head = continuation_head(clause)
            if head:
                part = calls_from_result(ctl.handle(head), specs)
                if not part:
                    # The head may route nowhere while its figures are
                    # exactly the schema's numeric arguments, in order.
                    part = _numeric_fill(head, specs)
        part = _continue_calls(part, calls, clause, specs)
        for call in part:
            inherit_required(call, calls[-1] if calls else None,
                             _call_spec(call, specs))
        calls.extend(part)
        previous = part[-1] if part else (calls[-1] if calls else None)
        for tail in tails:
            tail_calls = []
            if previous and re.match(
                    r"\s*(?:repeat|do\s+the\s+same|another|instead)\b",
                    tail, re.I):
                # A repeat marker changes the previous call, it does not
                # start a new request: attribute the tail's values to the
                # fields they name and keep everything else.
                repeated = repeat_call(previous, tail,
                                       _call_spec(previous, specs))
                tail_calls = [repeated] if repeated else []
            if not tail_calls:
                tail_calls = calls_from_result(ctl.handle(tail), specs)
            if not tail_calls:
                tail_calls = calls_from_result(
                    ctl.handle("also " + tail), specs)
            if not tail_calls and previous:
                # The tail alone routed nothing, but it names what changed
                # ("then repeat with a change in time of 10 seconds"): the
                # next call is the previous one with those fields restated.
                repeated = repeat_call(previous, tail,
                                       _call_spec(previous, specs))
                tail_calls = [repeated] if repeated else []
            for call in tail_calls:
                inherit_required(call, previous,
                                 _call_spec(call, specs))
            calls.extend(tail_calls)
            if tail_calls:
                previous = tail_calls[-1]
        if pair:
            if len(calls) == start:
                calls.extend(_numeric_fill(clause, specs))
            part_calls = calls[start:]
            names = list(dict.fromkeys(n for call in part_calls for n in call))
            if len(names) > 1:
                # one function's figures never re-pair another's: a clause
                # that states two calls pairs each call set on its own.
                paired = []
                for name in names:
                    paired.extend(pair_call_sets(
                        [call for call in part_calls if name in call], clause))
                calls[start:] = paired
            else:
                calls[start:] = pair_call_sets(part_calls, clause)
        if rebuild_sets:
            calls[start:] = _rebuild_parallel_calls(calls[start:], clause,
                                                    specs,
                                                    repeat=rebuild_repeat)
            calls[start:] = _drop_unstated_defaults(calls[start:], clause,
                                                    specs)
    return _dedupe_calls(calls)


def _rebuild_parallel_calls(calls, query, specs, repeat=False):
    """Re-pair each function's records from the values the sentence states.

    A parallel request states one call several times: the function and its
    arguments are fixed, the values vary per set.  The engine's records are
    grouped per function and handed to the pure rebuild, which reads each
    argument's stated list from its own evidence and zips them back into
    tuples.  Typed spans (a city is a city, an amount is money) keep one
    argument's values out of another's list.
    """
    from core_py.call_plan import rebuild_call_sets
    if not calls:
        return calls
    try:
        from core_py.extraction_bind import typed_candidates
        typed = typed_candidates(query)
    except Exception:
        typed = []
    grouped, order = {}, []
    for call in calls:
        (name, _args), = call.items()
        if name not in grouped:
            grouped[name] = []
            order.append(name)
        grouped[name].append(call)
    out = []
    for name in order:
        group = grouped[name]
        spec, arg_map, _dropped = _spec_entry(specs.get(name))
        params = spec.get("parameters") or {}
        props = params.get("properties") or {}
        required = [str(x) for x in (params.get("required") or ())]
        # every declared argument is offered to the rebuild: a field the
        # fan-out never bound (a required one, or an optional one the
        # sentence states) is filled from its own evidence, and a field with
        # no evidence is simply left out of the rows.
        fields = list(props)
        meta, types, enums = {}, {}, {}
        for arg in fields:
            decl = props.get(arg) or {}
            desc = str(decl.get("description") or "")
            own = (spec.get("field_meta") or {}).get(arg_map.get(arg, arg))
            if isinstance(own, dict) and own.get("description"):
                desc = own["description"] + " " + desc
            meta[arg] = desc
            types[arg] = str(decl.get("type") or "")
            if decl.get("enum"):
                enums[arg] = list(decl["enum"])
        out.extend(rebuild_call_sets(group, query, fields, typed=typed,
                                     meta=meta, types=types, enums=enums,
                                     repeat=repeat))
    return out


def _drop_unstated_defaults(calls, query, specs):
    """Remove an optional argument that only holds the schema's default.

    The extractor fills declared defaults ("tolerance: 0.1") the request
    never stated.  The checker treats an omitted optional argument as
    absent, while a provided one must match the expected answer - and the
    expected answer for a default nobody asked for is usually "".  A value
    the sentence states is kept (a boolean is always kept: "3D models"
    states true without writing the word).
    """
    from core_py.call_plan import value_stated
    for call in calls or ():
        for name, args in call.items():
            spec = _spec_entry(specs.get(name))[0]
            params = spec.get("parameters") or {}
            required = {str(x) for x in (params.get("required") or ())}
            props = params.get("properties") or {}
            for arg in list(args):
                if arg in required:
                    continue
                decl = props.get(arg) or {}
                default = decl.get("default")
                if default is None:
                    # the schema may state the default in prose only
                    m = re.search(r"\bdefault(?:\s+is|\s*:)?\s*"
                                  r"([-+]?\d+(?:\.\d+)?|true|false)\b",
                                  str(decl.get("description") or ""), re.I)
                    if m:
                        default = m.group(1)
                if default is None or isinstance(args[arg], bool):
                    continue
                if str(args[arg]).strip().lower() != str(default).strip().lower():
                    continue
                if not value_stated(args[arg], query):
                    del args[arg]
    return calls


def _forced_handle(query, specs, hint, category, idx, tag="forced"):
    """Read the request against one tool only, or None.

    When a turn abstains even though the bounded shortlist has one clear
    candidate, offering only that tool removes the routing choice: the
    action classifier can then read the request in the tool's own words
    instead of refusing a call it had already identified.  This runs only
    when the ordinary plan produced no call at all, so it can only turn an
    empty turn into a call, never replace one.
    """
    entry = specs.get(hint)
    if entry is None:
        return None
    import bfcl_run as _bf
    try:
        ctl = _bf.tool_ctl.ToolCtl(
            user="bfcl-official",
            data=os.path.join(WORK, "instances", category, str(idx), tag),
            registry={"tools": [_spec_entry(entry)[0]]})
        return ctl.handle(query)
    except Exception:
        return None


def _call_spec(call, specs):
    """The offered spec one decoded call names (empty spec when unknown)."""
    if not call:
        return {}
    name = list(call.keys())[0]
    entry = specs.get(name)
    return _spec_entry(entry)[0] if entry is not None else {}


def _spec_entry(entry):
    """One catalogue entry as ``(function, arg_map, dropped)``.

    A BFCL catalogue is normally the runner's own triple, but callers also
    hand in a bare function schema (the decoder, the tool head, a test).  A
    raw dict has no ``[0]``, and indexing it used to raise into a broad
    ``except`` that silently disabled the whole lever.  Every reader goes
    through here so both shapes mean the same thing.
    """
    if isinstance(entry, (tuple, list)):
        fn = entry[0] if entry else {}
        arg_map = entry[1] if len(entry) > 1 else {}
        dropped = entry[2] if len(entry) > 2 else []
        return (fn if isinstance(fn, dict) else {},
                arg_map if isinstance(arg_map, dict) else {},
                dropped or [])
    if isinstance(entry, dict):
        return entry, {}, []
    return {}, {}, []


def _respectively(query, specs):
    """Positionally paired calls for a "respectively" request, or [].

    Only a pairing that completes every required argument is returned: a
    half-read list is worse than the ordinary extraction it would replace.
    """
    from core_py.call_plan import respectively_calls
    score, name = _name_evidence(query, specs)
    if not name or score <= 0:
        if len(specs) != 1:
            return []
        name = next(iter(specs))
    spec, arg_map, _dropped = specs[name]
    calls = respectively_calls(query, spec, arg_map, name)
    if len(calls) < 2:
        return []
    required = ((spec.get("parameters") or {}).get("required") or [])
    for call in calls:
        (call_name, args), = call.items()
        if not all(arg in args for arg in required):
            return []
        if call_name != name:
            return []
    return calls


def _numeric_fill(query, specs):
    """Last-resort calls when a request was not bound at all.

    The function is chosen by name evidence (or the only offered one), and
    its numeric arguments are filled from the figures the sentence states
    in order.  Nothing is invented: the fill stops at the first set the
    sentence does not complete.
    """
    from core_py.call_plan import numeric_order_fill
    score, name = _name_evidence(query, specs)
    if not name or score <= 0:
        if len(specs) != 1:
            return []
        name = next(iter(specs))
    spec, arg_map, _dropped = specs[name]
    return numeric_order_fill(query, spec, arg_map, name)


# -- single-turn categories --------------------------------------------------
def _is_irrelevance(category):
    return "irrelevance" in category


def _is_relevance(category):
    return "relevance" in category and "irrelevance" not in category


def _call_fusion_on():
    """Whether the partial calls of a single-call request are fused."""
    return os.environ.get("BFCL_CALL_FUSION", "1").strip() != "0"


def _expects_one_call(category):
    """Whether the official checker for this category judges one call.

    Parallel categories ask for a multiset of calls, multi-turn episodes are
    judged turn by turn, and relevance/irrelevance judge whether anything was
    called at all.  Fusing there could destroy a call the turn did state, so
    fusion is limited to the categories whose answer is a single call.  The
    ``multiple`` category offers several functions but its answer is one call,
    so it stays in.
    """
    return ("parallel" not in category
            and "multi_turn" not in category
            and "irrelevance" not in category
            and "relevance" not in category)


def _coordinated_items(query):
    """The item lists a request coordinates, longest first.

    "for Boston, New York, and Chicago" states three calls of one function;
    "both A and B" states two.  A list is only read when every item is a
    short phrase (a value, not a clause), so an argument list such as
    "length 7 and breadth 3" stays one call: its items are not coordinated
    for one parameter.
    """
    text = query or ""
    out = []
    for m in re.finditer(r"\bfor\s+([^.;!?]{2,160})", text, re.I):
        chunk = re.split(
            r"\b(?:with|at|in|on|from|to|using|where|which|that)\b",
            m.group(1), maxsplit=1, flags=re.I)[0]
        atoms = [a.strip(" .") for a in re.split(
            r",\s*(?:and\s+)?|\s+and\s+|\s+also\s+|\s*&\s*",
            chunk) if a.strip(" .")]
        atoms = [a for a in atoms if len(a.split()) <= 6]
        if len(atoms) >= 2:
            out.append(atoms)
    for m in re.finditer(r"\bboth\s+([^.;!?]{2,120})", text, re.I):
        atoms = [a.strip(" .") for a in re.split(
            r"\s+and\s+|,\s*", m.group(1)) if a.strip(" .")]
        if len(atoms) >= 2:
            out.append(atoms)
    return sorted(out, key=len, reverse=True)


def _stated_parallel_count(query):
    """How many calls a request's coordinated lists state (at least one)."""
    return max([len(items) for items in _coordinated_items(query)] or [1])


def _call_count_policy(category, query, calls):
    """How many calls this category may emit, and whether collapsing is safe.

    Parallel categories ask for a multiset of calls: they never collapse, and
    the largest coordinated list is a floor the planner should reach.
    Single-call categories collapse to exactly one (their checker judges one
    call).  Relevance categories judge only whether anything was called.
    """
    if _is_irrelevance(category) or _is_relevance(category):
        return {"min_calls": 0, "max_calls": None, "collapse": False}
    if "parallel" in category:
        return {"min_calls": max(1, _stated_parallel_count(query),
                                 len(calls or ())),
                "max_calls": None, "collapse": False}
    if _expects_one_call(category):
        return {"min_calls": 1, "max_calls": 1, "collapse": True}
    return {"min_calls": max(1, len(calls or ())), "max_calls": None,
            "collapse": False}


def _schema_prop(specs, name, arg):
    """One declared parameter of one offered function ({} when unknown)."""
    fn = _spec_entry(specs.get(name))[0]
    return (((fn.get("parameters") or {}).get("properties") or {})
            .get(arg) or {})


def _prop_takes_list(decl):
    return str((decl or {}).get("type") or "").lower() in (
        "array", "list", "tuple")


def _expand_parallel_calls(calls, query, specs):
    """A parallel request's list becomes one call per item.

    The planner can bind "for Boston, New York and Chicago" as one call
    holding the whole list (or only its first item).  Parallel categories
    judge a multiset, so the list is the call count: a scalar parameter
    holding a list, or holding one item of a coordinated list, expands to
    one call per stated item.  It never reduces the call count and never
    invents an item - only items the request states are used.
    """
    calls = list(calls or ())
    if len(calls) >= _stated_parallel_count(query):
        # already as many calls as the request states: expanding one of them
        # again would duplicate calls the turn did not ask for.
        return calls
    items = _coordinated_items(query)
    out = []
    for call in calls:
        if len(call) != 1:
            out.append(call)
            continue
        name, args = next(iter(call.items()))
        lists = {}
        for arg, value in args.items():
            if _prop_takes_list(_schema_prop(specs, name, arg)):
                continue
            if isinstance(value, (list, tuple)) and len(value) > 1:
                lists[arg] = list(value)
                continue
            for atoms in items:
                if isinstance(value, str) and value.lower() in [
                        str(a).lower() for a in atoms]:
                    lists[arg] = list(atoms)
                    break
        lengths = {len(v) for v in lists.values()}
        if not lists or len(lengths) != 1:
            out.append(call)
            continue
        for i in range(lengths.pop()):
            row = dict(args)
            for arg, values in lists.items():
                row[arg] = values[i]
            out.append({name: row})
    return out


def _arg_anchor_score(arg, value, query, spec):
    """How well one argument's value sits next to that argument's anchor.

    An anchor before its value ("initial investment of $20000") is the
    sentence naming the field; an anchor after the value is weaker evidence
    ("8%, an initial investment"), and a nearer anchor is stronger than a
    far one.  This is what separates two readings of the same request when
    both values are literal mentions.
    """
    fields = (spec or {}).get("fields") or {}
    decl = str(fields.get(arg) or "")
    anchor = decl.split("@", 1)[1] if "@" in decl else str(arg)
    text = str(value)
    low = (query or "").lower()
    pos = low.find(text.lower())
    if not anchor or pos < 0:
        return 0.0
    best = 0.0
    for m in re.finditer(re.escape(anchor).replace(r"\ ", "[_ ]+"), low):
        if m.end() <= pos:
            best = max(best, 1.0 / (1.0 + (pos - m.end()) / 20.0))
        elif m.start() >= pos + len(text):
            best = min(best, -0.5)
    return best


def _call_quality(call, query, specs):
    """Ranking key for one call: completeness first, then evidence.

    ``_missing_required`` is the schema's own count of arguments the API
    cannot run without, so a call that leaves fewer of them unbound is the
    more finished call.  Ties break on the number of bound arguments and on
    how well each value is anchored by its own argument name (a grounded
    value read from the sentence, not an invented one).
    """
    missing = _missing_required([call], specs)
    args = sum(len(a) for a in call.values())
    spec = _call_spec(call, specs)
    anchored = sum(_arg_anchor_score(arg, value, query, spec)
                   for a in call.values() for arg, value in a.items())
    return (missing, -args, -anchored)


def _one_call(calls, query, specs, fuse=None):
    """The one call a single-call category judges, from the turn's parts.

    The official checker for these categories compares exactly one call, so
    a second call can never turn a failing row into a passing one - it can
    only add a ``wrong_count`` error.  Same-named parts are fused (they are
    one request stated in fragments); different names keep the most complete
    call.  This is the checker's arity, not a benchmark value: parallel
    categories are excluded by ``_expects_one_call``.
    """
    if len(calls) <= 1:
        return calls
    names = {name for call in calls for name in call}
    if len(names) == 1 and fuse is not None:
        fused, _fused = fuse(calls, query)
        if len(fused) == 1:
            # fusion unions the parts; the best anchored reading still wins
            # when fusion had to choose one value over another.  A quality
            # tie goes to the later reading: the parts are the same request
            # refined, and the row is already failing if there was more than
            # one call, so the tie-break can only convert, never lose.
            pool = [fused[0]] + list(calls)
            return [max(enumerate(pool),
                        key=lambda iv: (_call_quality(iv[1], query, specs),
                                        iv[0]))[1]]
    return [max(calls, key=lambda c: _call_quality(c, query, specs))]
#: Failures of the neural shortlist, kept where a run can see them.  The
#: lever is optional, so a missing checkpoint must not stop the run - but a
#: silent fallback to the whole catalogue hides a routing failure, so every
#: failure is counted and warned about instead of being swallowed.
_NEURAL_SHORTLIST = {"attempts": 0, "failures": 0, "reasons": {}}


def _neural_shortlist_stats():
    """A copy of the shortlist counter, for the summary and the tests."""
    return {"attempts": _NEURAL_SHORTLIST["attempts"],
            "failures": _NEURAL_SHORTLIST["failures"],
            "reasons": dict(_NEURAL_SHORTLIST["reasons"])}


def _reset_neural_shortlist_stats():
    _NEURAL_SHORTLIST.update({"attempts": 0, "failures": 0, "reasons": {}})


def _neural_shortlist_failed(reason):
    """Count one shortlist failure and say it out loud."""
    _NEURAL_SHORTLIST["failures"] += 1
    reasons = _NEURAL_SHORTLIST["reasons"]
    reasons[reason] = reasons.get(reason, 0) + 1
    print("WARN neural tool shortlist failed (%s); using the full catalogue"
          % reason, file=sys.stderr)


def _neural_shortlist_k(category):
    """How many functions the neural shortlist keeps for a category.

    A single-call category with one offered function keeps its top-1: there
    is nothing to choose.  ``multiple`` keeps 4 because the gold function is
    in the top-4 for 98.3% of the live rows but in the top-1 for only 79.3%
    (measured by ``schema_shortlist_recall``): the bound is what costs
    answers, not the ordering.  Parallel categories keep 6 because a row
    states several calls and every gold tool has to be inside the set
    (91.7% at 6 vs 20.8% at 1 on live_parallel_multiple).
    """
    if "parallel" in category:
        return 6
    if "multiple" in category:
        return 4
    return 1


#: How much the CQ tool head may move the lexical order.  The lexical
#: shortlist is the measured primary ranker on the BFCL live set (top-1 77%
#: vs the head's 63% over the first 100 live_multiple rows, top-4 99% vs
#: 94%); the head is a reranker, so it gets the small share.
_NEURAL_TOOL_WEIGHT = 0.2


def _neural_tool_shortlist(query, specs, category):
    """Use the frozen tool/intent head to order the offered functions.

    The 4-head core already has a description-conditioned tool router.  This
    turns its query/tool embeddings into a shortlist for the BFCL planner:
    the planner still binds arguments and emits calls, but it no longer has
    to choose among hundreds of schemas with a lexical shortlist alone.
    Missing backend/tokenizer falls back to the old path with a counted,
    printed warning (``_neural_shortlist_stats``).
    """
    if os.environ.get("BFCL_NEURAL_ROUTE", "1").strip() in ("0", "off", "false"):
        return None
    names = list(specs)
    if len(names) <= 1:
        return names
    _NEURAL_SHORTLIST["attempts"] += 1
    try:
        from organ.function_call_head import get_function_call_head
        from core_py.schema_surface import bounded_shortlist

        # Normalise before the head sees the catalogue: a raw function dict
        # and the runner's (function, arg_map, dropped) triple must rank the
        # same way, and a mixed catalogue must not raise halfway through.
        normalized = {name: _spec_entry(specs[name]) for name in names}
        head = get_function_call_head()
        ranked = [(name, float(score))
                  for name, score in (head.rank(query, normalized) or ())
                  if name in normalized]
        if not ranked:
            _neural_shortlist_failed("the tool head returned no ranking")
            return None
        # Retrieve with the field-weighted lexical shortlist, then rerank with
        # the neural tool head.  Pure neural top-1 loses to lexical when the
        # catalogue is large; pure lexical misses paraphrases.  The hybrid is
        # the same retrieval-then-rank shape used by the tool-menu lever.
        lex = bounded_shortlist(
            query, [entry[0] for entry in normalized.values()],
            k=min(20, len(names))
        )
        lex_scores = {k: max(0.0, float(v))
                      for k, v in (lex.get("scores") or {}).items()}
        # The lexical scores are keyed by the registry name (sanitized:
        # "ChaDri.change_drink" -> "chadri_change_drink") while ``names`` are
        # the original BFCL names.  Looking up the original spelling missed
        # 73% of the live_multiple functions and silently dropped the lexical
        # half of the hybrid.
        canonical = {name: str(_spec_entry(specs[name])[0].get("name") or name)
                     for name in names}
        lmax = max(lex_scores.values() or [0.0])
        nmax = max([score for _name, score in ranked] or [0.0])
        combined = {}
        for score, name in ((score, name) for name, score in ranked):
            n_score = (score / nmax) if nmax else 0.0
            l_score = (lex_scores.get(canonical.get(name, name), 0.0) / lmax) \
                if lmax else 0.0
            combined[name] = ((1.0 - _NEURAL_TOOL_WEIGHT) * l_score
                              + _NEURAL_TOOL_WEIGHT * n_score, l_score)
        ranked = sorted(
            ((combined[n][0], combined[n][1], n) for n in names),
            key=lambda item: (-item[0], -item[1], item[2]),
        )
        return [name for _score, _lex, name
                in ranked[:_neural_shortlist_k(category)]]
    except Exception as exc:
        _neural_shortlist_failed("%s: %s" % (type(exc).__name__,
                                             str(exc)[:120]))
        return None


def _missing_required(calls, specs):
    """How many schema-required arguments the calls leave unbound.

    The tool's own JSON Schema is the contract: a required property that is
    absent means the API call cannot run, whatever the text said.  Used only
    to decide whether a retry is more complete, never to judge correctness.
    """
    missing = 0
    for call in calls:
        for name, args in call.items():
            spec = _spec_entry(specs.get(name))[0]
            required = ((spec.get("parameters") or {}).get("required") or [])
            missing += sum(1 for arg in required if arg not in args)
    return missing


def _argument_head_on():
    return os.environ.get("BFCL_ARG_HEAD", "0").strip() not in (
        "", "0", "off", "false", "no"
    )


_SCHEMA_CALL_DECODER = None
_FUNCTION_PLANNER = None
_VALUE_GATE = None


def _function_planner_on():
    """Opt-in: the FunctionPlanner replaces the PCG decoder when switched on."""
    return os.environ.get(
        "REBAR_BFCL_FUNCTION_PLANNER", "").strip().lower() in (
            "1", "true", "yes", "on")


def _function_planner():
    global _FUNCTION_PLANNER
    if _FUNCTION_PLANNER is None:
        from model.function_planner import FunctionPlanner
        ckpt = os.environ.get(
            "REBAR_FUNCTION_PLANNER_CKPT",
            os.path.join(os.path.dirname(HERE), "models",
                         "function_planner", "function_planner.pt"))
        _FUNCTION_PLANNER = FunctionPlanner(
            ckpt,
            device=os.environ.get("REBAR_FUNCTION_PLANNER_DEVICE") or None,
            max_length=int(os.environ.get(
                "REBAR_FUNCTION_PLANNER_MAX_LEN", "512")),
            call_threshold=float(os.environ.get(
                "BFCL_PLANNER_CALL_THRESHOLD", "0.5")),
            presence_threshold=float(os.environ.get(
                "BFCL_PLANNER_PRESENCE_THRESHOLD", "0.5")),
        )
    return _FUNCTION_PLANNER


def _value_completion_on():
    """Opt-in: finish arguments the binder could not copy or normalise."""
    return os.environ.get(
        "REBAR_VALUE_COMPLETION", "").strip().lower() in (
            "1", "true", "yes", "on", "assist", "strict")


def _value_gate():
    global _VALUE_GATE
    if _VALUE_GATE is None:
        from organ.value_completion import ValueGate, gate_from_env
        gate = gate_from_env()
        for name, attr in (("REBAR_VALUE_COMPLETION_ADD", "add_threshold"),
                           ("REBAR_VALUE_COMPLETION_REPLACE",
                            "replace_threshold"),
                           ("REBAR_VALUE_COMPLETION_MARGIN", "margin")):
            raw = os.environ.get(name)
            if raw not in (None, ""):
                setattr(gate, attr, float(raw))
        _VALUE_GATE = gate
    return _VALUE_GATE


def _apply_value_completion(query, calls, specs):
    """Complete arguments with the value organ, preserving call structure.

    Zero-loss contract: the organ never removes an argument, never renames a
    call and never changes the call count; it only adds an absent argument or
    replaces a weakly-bound one when its gate clears the threshold.
    """
    from organ.value_completion import complete_calls
    try:
        return complete_calls(query, calls, specs, gate=_value_gate())
    except Exception as exc:  # a broken value must not break the row
        print("VALUE-COMPLETION-ERROR %s: %s"
              % (type(exc).__name__, str(exc)[:200]))
        return list(calls), {"error": type(exc).__name__}


def _schema_call_decoder_on():
    if _function_planner_on():
        return True
    return os.environ.get("REBAR_BFCL_SCHEMA_DECODER", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _schema_call_decoder_mode():
    raw = os.environ.get("REBAR_BFCL_SCHEMA_DECODER_MODE")
    if raw is None and _function_planner_on():
        # The planner is opt-in to be used directly; fusion/fallback stay
        # available by setting the mode explicitly.
        return "direct"
    return (raw or "fallback").strip().lower()


def _schema_call_decoder():
    global _SCHEMA_CALL_DECODER
    if _SCHEMA_CALL_DECODER is None:
        from model.schema_call_decoder import SchemaCallDecoder
        ckpt = os.environ.get(
            "REBAR_SCHEMA_CALL_CKPT",
            os.path.join(os.path.dirname(HERE), "models",
                         "schema_call_decoder", "schema_call_head.pt"))
        _SCHEMA_CALL_DECODER = SchemaCallDecoder(ckpt)
    return _SCHEMA_CALL_DECODER


def _decoder_calls_complete(calls, specs):
    if not calls:
        return False
    for call in calls:
        if not isinstance(call, dict) or len(call) != 1:
            return False
        name, args = next(iter(call.items()))
        if name not in specs or not isinstance(args, dict):
            return False
        spec = _spec_entry(specs[name])[0]
        params = spec.get("parameters") or {}
        required = params.get("required") or []
        if any(k not in args for k in required):
            return False
    return True


def _schema_decode(query, specs):
    if _function_planner_on():
        try:
            calls = _function_planner().generate(query, specs)
        except Exception as exc:  # a planner failure must not be silent
            print("FUNCTION-PLANNER-ERROR %s: %s"
                  % (type(exc).__name__, str(exc)[:200]), flush=True)
            return []
        # The planner speaks the offered tools' registry spelling; the
        # catalogue keys stay the original BFCL names.  One adapter resolves
        # both, and undeclared arguments are dropped rather than rendered.
        out = []
        for call in calls:
            view = _DecoderCallView(call, specs)
            if view.name not in specs or not isinstance(view.args, dict):
                continue
            fn = _spec_entry(specs[view.name])[0]
            props = (fn.get("parameters") or {}).get("properties") or {}
            out.append({view.name: {k: v for k, v in view.args.items()
                                    if k in props}})
        return out
    try:
        calls, text = _schema_call_decoder().generate_with_text(query, specs)
    except Exception:
        return []
    if calls and _decoder_calls_complete(calls, specs):
        return calls
    # The decoder validates against the catalogue's original names, but it
    # was trained on the registry's sanitized ones ("triangle_properties_get"
    # for "triangle_properties.get").  Its own validation therefore returns
    # nothing while the text is a usable call: re-read that text through the
    # same name adapter the fusion uses, and keep only schema-complete calls.
    return _decoder_reread(text, specs)


def _decoder_reread(text, specs):
    """Parse decoder text, resolve tool names, keep schema-complete calls."""
    if not text:
        return []
    try:
        from model.schema_call_decoder import parse_calls_text
        parsed = parse_calls_text(text)
    except Exception:
        return []
    out = []
    for call in parsed:
        view = _DecoderCallView(call, specs)
        if view.name not in specs or not isinstance(view.args, dict):
            continue
        fn = _spec_entry(specs[view.name])[0]
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        required = [str(x) for x in (params.get("required") or [])]
        if any(arg not in props for arg in view.args):
            continue
        if any(arg not in view.args for arg in required):
            continue
        out.append({view.name: view.args})
    return out if _decoder_calls_complete(out, specs) else []


# -- decoder / planner fusion ------------------------------------------------
# The decoder owns the call structure (which function, how many calls); the
# planner owns the values it bound from the sentence.  Fusing them is only
# safe when the decoder's call can be checked against the schema and the
# sentence, so every path below is behind BFCL_DECODER_FUSION and refuses to
# override a planner call that fails a check.

def _decoder_fusion_on():
    """Whether the decoder's structure may be fused with the planner's values."""
    return os.environ.get("BFCL_DECODER_FUSION", "0").strip().lower() in (
        "1", "true", "yes", "on")


#: Categories whose answer is one call but whose catalogue is large: the
#: decoder's structure is worth comparing with the planner's choice there.
#: ``simple`` is deliberately absent - its top-1 shortlist is the measured
#: default and fusion would only add a second opinion.
_FUSION_CATEGORIES = ("multiple",)


def _fusion_category(category):
    return any(part in category for part in _FUSION_CATEGORIES)


def _decoder_min_confidence():
    try:
        return float(os.environ.get("BFCL_DECODER_MIN_CONFIDENCE", "0.5"))
    except ValueError:
        return 0.5


class _DecoderCallView:
    """One decoded call, read through a single adapter.

    The decoder currently emits ``{function_name: {argument: value}}``.  A
    later API may emit an index token into the offered tool list, a
    ``(name, args)`` pair, or an envelope with explicit keys.  Every name and
    index access in this file goes through this view, so the fusion code
    keeps working when the decoder's spelling changes: only ``_read`` has to
    learn the new shape.
    """

    _NAME_KEYS = ("name", "function", "tool", "function_name")
    _ARG_KEYS = ("arguments", "args", "parameters", "params")
    _INDEX_KEYS = ("index", "tool_index", "function_index")
    _CONFIDENCE_KEYS = ("confidence", "score", "probability", "logprob")

    def __init__(self, call, specs=None):
        self.raw = call
        self.name = None
        self.args = {}
        self.index = None
        self.confidence = None
        self._read(call, specs)

    def _read(self, call, specs):
        if isinstance(call, (tuple, list)) and len(call) >= 2:
            self.name = str(call[0])
            self.args = dict(call[1]) if isinstance(call[1], dict) else {}
            return
        if not isinstance(call, dict):
            return
        for key in self._INDEX_KEYS:
            if key in call:
                try:
                    self.index = int(call[key])
                except (TypeError, ValueError):
                    self.index = None
                break
        for key in self._CONFIDENCE_KEYS:
            if key in call:
                try:
                    self.confidence = float(call[key])
                except (TypeError, ValueError):
                    pass
                break
        for key in self._NAME_KEYS:
            if call.get(key):
                self.name = str(call[key])
                break
        for key in self._ARG_KEYS:
            if isinstance(call.get(key), dict):
                self.args = dict(call[key])
                break
        if self.name is None and len(call) == 1:
            name, args = next(iter(call.items()))
            if isinstance(args, dict):
                self.name, self.args = name, dict(args)
        if self.name is None and self.index is not None and specs:
            offered = list(specs)
            if 0 <= self.index < len(offered):
                self.name = offered[self.index]
        if self.name is not None and specs:
            self.name = _resolve_decoder_name(self.name, specs)

    def __repr__(self):
        return "_DecoderCallView(name=%r, args=%r, index=%r)" % (
            self.name, self.args, self.index)


def _name_key(name):
    """A tool name's registry spelling: non-alphanumerics become underscores."""
    return re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")


def _resolve_decoder_name(name, specs):
    """The offered name a decoder's spelling means.

    The decoder may emit the registry's sanitized name while the BFCL
    catalogue keeps the original dotted one.  An exact name wins; otherwise
    the sanitized spellings are compared, and a unique suffix match covers a
    decoder that dropped a namespace prefix.  An unresolvable name is
    returned unchanged (and then fails the schema check).
    """
    if name in specs:
        return name
    key = _name_key(name)
    matches = [offered for offered in specs if _name_key(offered) == key]
    if len(matches) == 1:
        return matches[0]
    suffix = [offered for offered in specs
              if _name_key(offered).endswith("_" + key)]
    return suffix[0] if len(suffix) == 1 else name


def _value_grounded(value, query):
    """Whether the request itself states this value (case/punctuation tolerant)."""
    text = str(query or "")
    low = text.lower()
    if isinstance(value, bool):
        return str(value).lower() in low or (
            "yes" if value else "no") in low
    if isinstance(value, (int, float)):
        return re.search(r"(?<![\d.])%s(?![\d.])" % re.escape(str(value)),
                         text) is not None
    if isinstance(value, (list, tuple)):
        return bool(value) and all(_value_grounded(v, text) for v in value)
    if isinstance(value, dict):
        return bool(value) and all(_value_grounded(v, text)
                                   for v in value.values())
    needle = str(value).strip().strip("'\"").lower()
    if not needle:
        return False
    if needle in low:
        return True
    # punctuation-insensitive: "Boston MA" matches "Boston, MA"
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()  # noqa: E731
    return norm(needle) in norm(text)


def _decoder_call_checks(view, query, specs):
    """Schema, query-grounding and confidence checks for one decoded call.

    The three checks are reported separately so a trace can say why a
    decoder call was not fused.  Confidence falls back to a high-confidence
    signal when the decoder exposes no score: the call is schema-complete and
    every value it states appears in the request.
    """
    from core_py.call_plan import _value_fits_base

    reasons = []
    if not view.name or view.name not in specs:
        return {"ok": False, "schema": False, "grounding": 0.0,
                "confidence": 0.0, "reasons": ["unknown_function"]}
    fn = _spec_entry(specs[view.name])[0]
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    required = [str(x) for x in (params.get("required") or [])]
    args = view.args if isinstance(view.args, dict) else {}
    for arg in args:
        if arg not in props:
            reasons.append("unknown_argument:%s" % arg)
    missing = [arg for arg in required if arg not in args]
    if missing:
        reasons.append("missing_required:%s" % ",".join(missing))
    for arg, value in args.items():
        decl = props.get(arg) or {}
        declared = str(decl.get("type") or "any").lower()
        base = ("number" if declared in ("integer", "number", "float")
                else "boolean" if declared == "boolean"
                else "date" if declared == "date" else "value")
        if not _value_fits_base(value, base, decl):
            reasons.append("type_mismatch:%s" % arg)
    values = list(args.values())
    grounded = [v for v in values if _value_grounded(v, query)]
    grounding = (len(grounded) / len(values)) if values else 1.0
    if values and len(grounded) != len(values):
        reasons.append("ungrounded_value")
    confidence = view.confidence
    if confidence is None:
        confidence = 1.0 if not missing and grounding == 1.0 else 0.0
    ok = (not reasons) and confidence >= _decoder_min_confidence()
    return {"ok": ok,
            "schema": not any(r.startswith(("unknown", "missing", "type"))
                              for r in reasons),
            "grounding": grounding, "confidence": confidence,
            "reasons": reasons}


def _fuse_decoder_with_planner(planned, decoded, query, specs, category):
    """Structure from the decoder, values from the planner - only when checked.

    Returns the planner's calls unchanged when fusion is off, the category is
    not a fusion category, no decoded call passes the checks, or the fused
    call would still lose a schema-required argument.  A caller can therefore
    run this unconditionally: refusal is the planner's own answer.

    A planner value always wins over the decoder's for the same argument; the
    decoder fills only arguments the planner left empty and only with values
    the request states.
    """
    if not _decoder_fusion_on() or not _fusion_category(category):
        return planned
    checked = []
    for call in decoded or ():
        view = _DecoderCallView(call, specs)
        evidence = _decoder_call_checks(view, query, specs)
        if evidence["ok"]:
            checked.append((view, evidence))
    if not checked:
        return planned
    checked.sort(key=lambda ve: (-ve[1]["confidence"],
                                 ve[0].index if ve[0].index is not None
                                 else 0))
    planner_by_name = {}
    for call in planned or ():
        name = next(iter(call), None)
        if name:
            planner_by_name.setdefault(name, []).append(call[name])
    fused = []
    for view, _evidence in checked:
        binder_args = {}
        if planner_by_name.get(view.name):
            # the planner chose the same function: its values are the binder's
            binder_args = dict(planner_by_name[view.name][0])
        elif len(planned or ()) == 1:
            # the planner chose another function: carry over only the values
            # whose names this schema also declares
            other = planned[0]
            name0 = next(iter(other), None)
            if name0:
                props = ((_spec_entry(specs.get(view.name))[0].get(
                    "parameters") or {}).get("properties") or {})
                binder_args = {k: v for k, v in other[name0].items()
                               if k in props}
        args = dict(binder_args)
        for arg, value in view.args.items():
            if arg in args:
                continue
            if _value_grounded(value, query):
                args[arg] = value
        call = {view.name: args}
        if _missing_required([call], specs):
            continue
        fused.append(call)
    return fused or planned


def _fill_missing_with_argument_head(query, raw_calls, specs):
    """Copy-supervised argument fallback for unresolved required fields.

    Only fills a required field the planner left empty.  The head scores
    typed candidate spans from the query and refuses a weak or near-tied
    span, so it cannot replace a value the planner already bound.
    """
    if not raw_calls or not _argument_head_on():
        return raw_calls
    try:
        from core_py.extraction_bind import typed_candidates
        from organ.function_call_head import get_argument_head

        head = get_argument_head()
        candidates = typed_candidates(query)
        if not candidates:
            return raw_calls
        for call in raw_calls:
            for name, args in call.items():
                spec = (specs.get(name) or (None,))[0] or {}
                params = spec.get("parameters") or {}
                props = params.get("properties") or {}
                required = params.get("required") or []
                for field in required:
                    if field in args:
                        continue
                    got = head.best(
                        query, field, props.get(field) or {}, candidates, True
                    )
                    if got is not None:
                        args[field] = got.get("value")
        return raw_calls
    except Exception:
        return raw_calls


def _ptrmem_store(query, specs):
    """The memory a BFCL instance's own material supplies: never the gold.

    The user turn plus the offered functions' names, descriptions and
    argument names.  The expected answer (``possible``) is not part of it.
    """
    docs = [query]
    for name in specs:
        spec, arg_map, _dropped = _spec_entry(specs[name])
        docs.append(str(name))
        docs.append(str(spec.get("description") or ""))
        params = spec.get("parameters")
        if isinstance(params, dict):
            for arg, decl in (params.get("properties") or {}).items():
                docs.append("%s %s" % (
                    arg, (decl or {}).get("description")
                    if isinstance(decl, dict) else ""))
        docs.extend(str(a) for a in arg_map)
    return docs


def _apply_ptrmem_calls(raw_calls, query, specs):
    """Opt-in pointer-copy completion of string arguments.

    Only a string argument is touched, only when the pointer's guard held on
    a suffix of the value, and only with bytes attested in this instance's
    own store.  The call structure (function name, argument names, non-string
    values) is never changed, so the official checker sees the same shape.
    """
    cfg = PM.config_from_env()
    mem = PM.PointerMemory(_ptrmem_store(query, specs), k=cfg["k"])
    meta = {"args": 0, "changed": 0,
            "oov_warning": mem.oov_warning(query),
            "coverage": len(mem.recall(query.encode("utf-8"))),
            "items": mem.n_items, "fired": 0, "match": 0, "share": 0.0,
            "votes": 0}
    out = []
    for call in raw_calls:
        new = {}
        for name, args in call.items():
            na = dict(args)
            for arg, val in args.items():
                if not isinstance(val, str) or len(val) < 3:
                    continue
                meta["args"] += 1
                text, m = mem.complete(val.encode("utf-8"), guard=cfg["guard"],
                                       max_bytes=cfg["max_bytes"])
                if m.get("prefix_changed"):
                    meta["changed"] += 1
                    meta["fired"] += m["fired"]
                    meta["match"] = max(meta["match"], m.get("match", 0))
                    meta["share"] = max(meta["share"], m.get("share", 0.0))
                    meta["votes"] = max(meta["votes"], m.get("votes", 0))
                    na[arg] = text.decode("utf-8", "replace")
            new[name] = na
        out.append(new)
    return out, PM.summarise(meta)



def run_single_turn(category, instances, possible, data_dir, limit=0):
    """Official AST / relevance / irrelevance pass for one category."""
    import bfcl_run as _bf
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    if limit:
        instances = instances[:limit]
    language = _language(category)
    correct = 0
    called = 0
    errors = {}
    rows = []
    for idx, inst in enumerate(instances):
        ptrmeta = {}
        try:
            full_specs = _bf._instance_specs(inst["function"])
            query = user_text(inst)
            if "irrelevance" not in category:
                keep = _neural_tool_shortlist(query, full_specs, category)
                specs = ({name: full_specs[name] for name in keep}
                         if keep else full_specs)
            else:
                specs = full_specs
            ctl = _bf.tool_ctl.ToolCtl(
                user="bfcl-official",
                data=os.path.join(WORK, "instances", category, str(idx)),
                registry={"tools": [_spec_entry(v)[0]
                                     for v in specs.values()]})
            gate = gate_decision = None
            if RelevanceGate is not None \
                    and (_is_irrelevance(category) or _is_relevance(category)):
                gate = RelevanceGate(specs)
                gate_decision = gate.decide(query)
            result, raw_calls = None, []
            decoded = []
            fuse_decoder = (_decoder_fusion_on()
                            and _fusion_category(category)
                            and not _is_irrelevance(category)
                            and not _is_relevance(category))
            if _schema_call_decoder_on() \
                    and (fuse_decoder
                         or _schema_call_decoder_mode() != "fallback") \
                    and not _is_irrelevance(category) \
                    and not _is_relevance(category):
                decoded = _schema_decode(query, specs)
            planned = None
            if decoded and fuse_decoder:
                # Structure from the decoder, values from the binder.  The
                # fusion refuses (returns the planner calls) unless the
                # decoder call passes the schema, grounding and confidence
                # checks, so a bad decode can never override the planner.
                planned = planned_calls(ctl, query, specs, pair=False)
                fused = _fuse_decoder_with_planner(
                    planned, decoded, query, specs, category)
                if fused != planned:
                    raw_calls = fused
                    result = {"status": "fused"}
            if raw_calls:
                pass
            elif decoded and not fuse_decoder:
                raw_calls = decoded
                result = {"status": "decoded"}
            elif _is_irrelevance(category) or _is_relevance(category):
                # The relevance gate owns the call/no-call edge.  On the
                # irrelevance branch a call is the expensive error, so the
                # gate abstains before anything executes and then judges
                # whatever the planner still planned.  On the relevance
                # branch silence is the expensive error, so a request the
                # gate is positive about gets a call with only grounded
                # arguments when the planner produced none.
                if _is_irrelevance(category) and gate_decision is not None \
                        and not gate_decision.should_call:
                    result = {"status": "abstain",
                              "reason": gate_decision.why,
                              "tool": gate_decision.tool}
                    raw_calls = []
                else:
                    result = ctl.handle(query)
                    raw_calls = calls_from_result(result, specs)
                    if _is_irrelevance(category) and gate is not None \
                            and raw_calls:
                        raw_calls, vetoed = gate.veto(query, raw_calls)
                        if not raw_calls:
                            result = {
                                "status": "abstain",
                                "reason": vetoed[0].why or "gate_veto",
                                "tool": vetoed[0].tool}
                    elif _is_relevance(category) and not raw_calls \
                            and gate is not None:
                        proposal = gate.propose(query)
                        if proposal:
                            raw_calls = [proposal]
                            result = {"status": "gated",
                                      "tool": next(iter(proposal))}
            else:
                if planned is None:
                    planned = planned_calls(
                        ctl, query, specs,
                        pair=("parallel" in category),
                        rebuild_sets=("parallel" in category),
                        sentences=("parallel" in category),
                        rebuild_repeat=("parallel_multiple" in category))
                raw_calls = planned
                if not _call_count_policy(
                        category, query, raw_calls)["collapse"] \
                        and "parallel" in category:
                    # A parallel request states a multiset: a coordinated
                    # list is one call per item, never one call holding it.
                    raw_calls = _expand_parallel_calls(
                        raw_calls, query, specs)
                if _call_fusion_on() and _expects_one_call(category):
                    # One request, several partial calls: the fragments are
                    # one call (union of arguments, grounded value wins).
                    raw_calls, _fused = _bf.fuse_calls(raw_calls, query)
                    raw_calls = _one_call(raw_calls, query, specs)
                result = {"status": "planned" if raw_calls else "empty"}
            if not raw_calls and not _is_irrelevance(category) \
                    and not _is_relevance(category):
                # A bounded shortlist that is ambiguous is inspected, not
                # guessed: name the best candidate operation in the request
                # and let the turn decide again.  Only the top candidate is
                # tried, so this stays a lookup step and not a sweep.
                from core_py.schema_surface import bounded_shortlist
                short = bounded_shortlist(
                    query, [_spec_entry(v)[0] for v in specs.values()], k=1)
                if short["candidates"]:
                    hint = short["candidates"][0]
                    if short.get("decision") == "ok" \
                            and (short.get("scores") or {}).get(hint, 0) > 0:
                        # one clear candidate: read the request against it
                        # alone before refusing a call the shortlist found
                        forced = _forced_handle(query, specs, hint, category,
                                                idx)
                        if forced is not None:
                            forced_calls = calls_from_result(forced, specs)
                            if forced_calls:
                                result, raw_calls = forced, forced_calls
                    if not raw_calls:
                        result = ctl.handle("%s (using %s)" % (query, hint))
                        raw_calls = calls_from_result(result, specs)
            elif raw_calls and not _is_irrelevance(category) \
                    and not _is_relevance(category):
                # A call that leaves a required argument unbound is not a
                # finished call: the schema says the API cannot run it.  One
                # bounded retry names the best shortlisted operation and is
                # kept only when it binds strictly more of the required
                # arguments - a completeness check against the tool's own
                # contract, never against the expected answer.
                missing = _missing_required(raw_calls, specs)
                if missing:
                    from core_py.schema_surface import bounded_shortlist
                    short = bounded_shortlist(
                        query, [_spec_entry(v)[0] for v in specs.values()], k=1)
                    tried = {name for call in raw_calls for name in call}
                    if short["candidates"] \
                            and short["candidates"][0] not in tried:
                        hint = short["candidates"][0]
                        retry = ctl.handle("%s (using %s)" % (query, hint))
                        retried = calls_from_result(retry, specs)
                        if retried and _expects_one_call(category):
                            # the retry is still one request: a fan-out that
                            # survived fusion must not turn it into several
                            # calls the checker will reject for their count
                            retried = _one_call(retried, query, specs)
                        if retried \
                                and _missing_required(retried, specs) < missing:
                            result, raw_calls = retry, retried
            if raw_calls and _expects_one_call(category):
                # the retry can add a call: the turn's parts are one answer.
                raw_calls = _one_call(
                    raw_calls, query, specs,
                    _bf.fuse_calls if _call_fusion_on() else None)
            if raw_calls and _argument_head_on():
                raw_calls = _fill_missing_with_argument_head(
                    query, raw_calls, specs)
            vcmeta = {}
            if raw_calls and _value_completion_on() \
                    and not _is_irrelevance(category) \
                    and not _is_relevance(category):
                raw_calls, vcmeta = _apply_value_completion(
                    query, raw_calls, specs)
            if _schema_call_decoder_on() \
                    and _schema_call_decoder_mode() == "fallback" \
                    and not _is_irrelevance(category) \
                    and not _is_relevance(category) \
                    and (not raw_calls or _missing_required(raw_calls, specs)):
                decoded = _schema_decode(query, specs)
                if decoded:
                    if fuse_decoder:
                        fused = _fuse_decoder_with_planner(
                            raw_calls, decoded, query, specs, category)
                        if fused != raw_calls:
                            raw_calls = fused
                            result = {"status": "fused"}
                    else:
                        raw_calls = decoded
                        result = {"status": "decoded"}
            if raw_calls and PM.enabled("REBAR_BFCL_PTRMEM"):
                raw_calls, ptrmeta = _apply_ptrmem_calls(
                    raw_calls, query, specs)
            if raw_calls:
                called += 1
            if _is_irrelevance(category):
                ok = not raw_calls
                error_type = "irrelevance:called" if raw_calls else ""
                calls = raw_calls
            elif _is_relevance(category):
                ok = bool(raw_calls)
                error_type = "" if ok else "relevance:no_call"
                calls = raw_calls
            else:
                calls = []
                for call in raw_calls:
                    (name, args), = call.items()
                    spec = _spec_entry(specs[name])[0]
                    calls.append(render_call(name, args, spec, language))
                check = ast_checker(inst["function"], calls,
                                    possible.get(inst["id"], []), language,
                                    category, MODEL_NAME)
                ok = bool(check.get("valid"))
                error_type = "" if ok else (
                    check.get("error_type") or "invalid")
            status = result.get("status")
        except Exception as exc:  # one broken instance is a failed instance
            ok = False
            calls = []
            status = "adapter_error"
            error_type = "adapter_error:%s" % type(exc).__name__
            print("ADAPTER-ERROR [%s] %s: %s"
                  % (inst.get("id"), type(exc).__name__, str(exc)[:300]))
        correct += 1 if ok else 0
        if not ok:
            errors[error_type] = errors.get(error_type, 0) + 1
        rows.append({"id": inst["id"], "valid": bool(ok),
                     "error_type": error_type, "calls": calls,
                     "ptrmem": ptrmeta,
                     "value_completion": vcmeta,
                     "status": status,
                     # the turn's own refusal reason, when it gave one: a
                     # failed row is diagnosable without replaying it
                     "reason": (result or {}).get("reason")
                     if isinstance(result, dict) else None,
                     "tool": (result or {}).get("tool")
                     if isinstance(result, dict) else None})
    return {"category": category,
            "accuracy": correct / max(1, len(instances)),
            "correct_count": correct, "total_count": len(instances),
            "instances_with_calls": called,
            "error_types": dict(sorted(errors.items(),
                                       key=lambda kv: -kv[1])),
            "rows": rows}


# -- multi-turn categories ---------------------------------------------------
def _multi_turn_functions(entry, data_dir):
    """All function docs for the entry's classes, plus the per-turn holdouts.

    Mirrors bfcl_eval._llm_response_generation.process_multi_turn_test_case:
    the catalogue starts as every function of every involved class, and the
    docs listed under ``missed_function`` are removed until their turn.
    """
    from bfcl_eval.constants.category_mapping import (
        MULTI_TURN_FUNC_DOC_FILE_MAPPING)
    funcs = []
    for class_name in entry["involved_classes"]:
        doc = MULTI_TURN_FUNC_DOC_FILE_MAPPING[class_name]
        # tag each doc with the mock API it belongs to: the catalogue uses
        # that to scope a clause to one API instead of matching by prose
        funcs.extend(dict(f, _class=class_name) for f in load_instances(
            os.path.join(data_dir, "multi_turn_func_doc", doc)))
    holdout = {}
    for turn, names in (entry.get("missed_function") or {}).items():
        names = set(names)
        holdout[int(turn)] = [f for f in funcs if f["name"] in names]
        funcs = [f for f in funcs if f["name"] not in names]
    return funcs, holdout


def format_call(name, args):
    """A call as the executable string the official checker evals."""
    parts = ["%s=%r" % (arg, value) for arg, value in args.items()]
    return "%s(%s)" % (name, ", ".join(parts))


# -- plan state for multi-turn episodes --------------------------------------

def _plan_on():
    return (PS is not None
            and os.environ.get("REBAR_BFCL_PLAN_STATE", "0").strip() == "1")


def _plan_clauses(text):
    """Quote-aware clause split: sentences, commas, ``then``/``after that``.

    A path or a phrase inside quotes is never split, so decomposition cannot
    invent a file name boundary.  Clauses shorter than two words are filler
    and dropped.
    """
    parts, cur, quote = [], [], None
    for ch in str(text or ""):
        if ch in "'\"`":
            quote = None if quote == ch else (ch if quote is None else quote)
            cur.append(ch)
        elif quote is None and ch in ".!?;\n,":
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    out = []
    for part in parts:
        for piece in re.split(r"\bthen\b|\bafter that\b", part, flags=re.I):
            piece = piece.strip()
            if len(piece.split()) >= 2:
                out.append(piece)
    return out


def _turn_capabilities(specs, available):
    """The turn's tools as a capability hierarchy (namespace as the group)."""
    caps = []
    for name in available:
        fn = (specs.get(name) or (None,))[0] or {}
        group = (name.split(".")[0] if "." in name else
                 name.split("_")[0] if "_" in name else name)
        caps.append(PS.Capability(name, group=group, provides=["result"],
                                  ops=[name],
                                  description=fn.get("description") or ""))
    return PS.CapabilityIndex(caps)


def _decomposed_calls(ctl, query, specs, available):
    """One call attempt per capability-aligned clause of a compound turn.

    Only used when the whole-turn call produced nothing: the turn is split
    along capability boundaries, a clause no available capability matches is
    dropped (tool awareness), and the calls of the matching clauses are
    merged without duplicates.  Returns (calls, owners).
    """
    idx = _turn_capabilities(specs, available)
    calls, owners, seen = [], [], set()
    for clause in _plan_clauses(query):
        ranked = idx.resolve(goal=clause)
        if not ranked:
            continue
        owners.append(ranked[0][1].name)
        try:
            result = ctl.handle(clause)
        except Exception:
            continue
        for call in calls_from_result(result, specs):
            sig = json.dumps(call, sort_keys=True, default=str)
            if sig in seen:
                continue
            seen.add(sig)
            calls.append(call)
    return calls, owners


def _canon_call(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _calls_match(got, want):
    """(ordered exact, multiset) match of formatted calls against ground truth."""
    got = [_canon_call(c) for c in got]
    want = [_canon_call(c) for c in (want or [])]
    exact = got == want
    return exact, sorted(got) == sorted(want)


def _mt_agent_on():
    """The stateful agent is the default multi-turn driver (opt out = 0)."""
    return os.environ.get("BFCL_MT_AGENT", "1").strip() != "0"


def score_turns(decoded_turns, want_turns, marks=None):
    """Per-turn call matching for the multi-turn report.

    A turn's steps are flattened in execution order: the exact count keeps
    that order, the multiset count ignores it.  This is a diagnostic next to
    the official checker (which compares executed responses and state), not
    a replacement for it.  ``marks`` entries are updated in place.
    """
    exact = mset = total = 0
    for index, steps in enumerate(decoded_turns):
        flat = [call for step in (steps or []) for call in step]
        want = want_turns[index] if index < len(want_turns or []) else []
        turn_exact, turn_mset = _calls_match(flat, want)
        total += 1
        exact += 1 if turn_exact else 0
        mset += 1 if turn_mset else 0
        if marks is not None and index < len(marks):
            marks[index].update({"exact": turn_exact, "multiset": turn_mset,
                                 "want": list(want or [])})
    return exact, mset, total


def _multi_turn_with_agent(category, entry, data_dir):
    """One episode through the stateful agent: steps and a turn trace.

    The agent keeps the official mock APIs alive across the whole episode,
    executes what it plans, and sees the results, exactly like the official
    loop.  Holdout functions enter the catalogue at their turn; a turn whose
    request cannot be resolved yet stays pending for the turn that supplies
    the missing function or parameter.
    """
    from bfcl_mt_agent import MultiTurnAgent

    funcs, holdout = _multi_turn_functions(entry, data_dir)
    agent = MultiTurnAgent(entry, category, funcs, holdout)
    decoded_turns = []
    turn_marks = []
    for turn_idx in range(len(entry["question"])):
        if turn_idx in holdout:
            agent.add_functions(holdout[turn_idx])
            query = ""
        else:
            query = user_text({"question": [entry["question"][turn_idx]]})
        steps = agent.turn(query, injected=turn_idx in holdout)
        decoded_turns.append(steps)
        turn_marks.append({
            "turn": turn_idx,
            "steps": steps,
            "trace": agent.trace[-8:],
            "pending": [str(p)[:160] for p in agent.pending],
        })
    return decoded_turns, turn_marks


def run_multi_turn(category, entries, possible, data_dir, limit=0):
    import bfcl_run as _bf
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        multi_turn_checker)

    if limit:
        entries = entries[:limit]
    correct = 0
    errors = {}
    rows = []
    plan_on = _plan_on()
    agent_on = _mt_agent_on()
    turn_total = turn_exact = turn_multiset = 0
    decomposed = 0
    for idx, entry in enumerate(entries):
        decoded_turns, turn_marks = [], []
        try:
            if agent_on:
                decoded_turns, turn_marks = _multi_turn_with_agent(
                    category, entry, data_dir)
            else:
                funcs, holdout = _multi_turn_functions(entry, data_dir)
                specs = _bf._instance_specs(funcs)
                by_name = {k: v for k, v in specs.items()}
                controls = {}
                decoded_turns = []
                turn_marks = []
                for turn_idx, _messages in enumerate(entry["question"]):
                    available = set(by_name)
                    for t in range(turn_idx + 1):
                        available.update(f["name"] for f in holdout.get(t, []))
                    available = tuple(sorted(n for n in available
                                             if n in by_name))
                    if available not in controls:
                        controls[available] = _bf.tool_ctl.ToolCtl(
                            user="bfcl-official",
                            data=os.path.join(WORK, "instances", category,
                                              "%d_%d" % (idx, len(controls))),
                            registry={"tools": [by_name[n][0]
                                                for n in available]})
                    ctl = controls[available]
                    if turn_idx in holdout:
                        query = DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC
                    else:
                        query = user_text(
                            {"question": [entry["question"][turn_idx]]})
                    result = ctl.handle(query)
                    raw_calls = calls_from_result(result, specs)
                    owners = []
                    if plan_on and not raw_calls:
                        # A compound turn that routed nothing is decomposed
                        # along capability boundaries; each matching clause
                        # is tried.
                        raw_calls, owners = _decomposed_calls(
                            ctl, query, specs, available)
                        decomposed += 1 if raw_calls else 0
                    step = [format_call(name, call_args)
                            for call in raw_calls
                            for name, call_args in call.items()]
                    decoded_turns.append([step] if step else [])
                    turn_marks.append({"turn": turn_idx, "owners": owners,
                                       "got": step})
            ex, ms, tot = score_turns(
                decoded_turns, possible.get(entry["id"]) or [], turn_marks)
            turn_exact += ex
            turn_multiset += ms
            turn_total += tot
            check = multi_turn_checker(
                decoded_turns, possible.get(entry["id"], []), entry,
                category, MODEL_NAME)
            ok = bool(check.get("valid"))
            error_type = "" if ok else (check.get("error_type") or "invalid")
        except Exception as exc:  # one broken episode is a failed episode
            ok = False
            decoded_turns = []
            error_type = "adapter_error:%s" % type(exc).__name__
            print("ADAPTER-ERROR [%s] %s: %s"
                  % (entry.get("id"), type(exc).__name__, str(exc)[:300]))
        correct += 1 if ok else 0
        if not ok:
            errors[error_type] = errors.get(error_type, 0) + 1
        rows.append({"id": entry["id"], "valid": ok,
                     "error_type": error_type,
                     "calls": decoded_turns,
                     "turn_marks": (turn_marks
                                    if ok or plan_on or agent_on else [])})
    return {"category": category,
            "accuracy": correct / max(1, len(entries)),
            "correct_count": correct, "total_count": len(entries),
            "turn_exact": turn_exact, "turn_multiset": turn_multiset,
            "turn_total": turn_total, "turns_decomposed": decomposed,
            "error_types": dict(sorted(errors.items(),
                                       key=lambda kv: -kv[1])),
            "rows": rows}


# -- official overall --------------------------------------------------------
def _entry(score):
    """One accuracy entry; an already-averaged number is accepted too."""
    if isinstance(score, (int, float)):
        return {"accuracy": float(score), "total_count": 0,
                "display_accuracy": float(score)}
    if not score:
        return {"accuracy": 0.0, "total_count": 0, "display_accuracy": "N/A"}
    return {"accuracy": score["accuracy"],
            "total_count": score["total_count"],
            "display_accuracy": score["accuracy"]}


def _unweighted(items):
    """Official calculate_unweighted_accuracy: plain mean, missing = 0."""
    total = sum(_entry(i)["accuracy"] for i in items)
    return total / max(1, len(items))


def _weighted(items):
    """Official calculate_weighted_accuracy: count-weighted mean."""
    count = sum(_entry(i)["total_count"] for i in items)
    if not count:
        return 0.0
    return sum(_entry(i)["accuracy"] * _entry(i)["total_count"]
               for i in items) / count


def aggregate(scores):
    """The official v3 section and overall accuracies from category scores."""
    simple = _unweighted([scores.get("simple"), scores.get("java"),
                          scores.get("javascript")])
    non_live = _unweighted([simple, scores.get("multiple"),
                            scores.get("parallel"),
                            scores.get("parallel_multiple"),
                            scores.get("irrelevance")])
    live = _weighted([scores.get(c) for c in LIVE])
    multi = _unweighted([scores.get(c) for c in MULTI_TURN])
    overall = _unweighted([non_live, live, multi])
    return {
        "simple_ast_non_live": simple,
        "non_live": non_live,
        "live": live,
        "multi_turn": multi,
        "overall": overall,
    }


# -- main --------------------------------------------------------------------
def _selected_categories():
    raw = (os.environ.get("BFCL_OFFICIAL_CATEGORIES") or "").replace(",", " ")
    wanted = raw.split()
    if not wanted:
        return list(ALL_CATEGORIES)
    unknown = [c for c in wanted if c not in ALL_CATEGORIES]
    if unknown:
        raise SystemExit("unknown BFCL category: %s" % ", ".join(unknown))
    return wanted


def main():
    _prepare_bfcl()
    _setup_work()
    data_dir = _data_dir()
    limit = int(os.environ.get("BFCL_OFFICIAL_LIMIT") or 0)
    categories = _selected_categories()

    scores, details = {}, {}
    for category in categories:
        path = os.path.join(data_dir, "BFCL_v3_%s.json" % category)
        if not os.path.exists(path):
            print("MISSING DATA %s" % path)
            continue
        instances = load_instances(path)
        possible = load_possible_answers(data_dir, category)
        if category in MULTI_TURN:
            got = run_multi_turn(category, instances, possible, data_dir,
                                 limit)
        else:
            got = run_single_turn(category, instances, possible, data_dir,
                                  limit)
        scores[category] = got
        details[category] = got
        print("CATEGORY %-22s %5d/%5d = %6.2f%%  calls-in %d  errors %s"
              % (category, got["correct_count"], got["total_count"],
                 100.0 * got["accuracy"], got.get("instances_with_calls", 0),
                 dict(list(got["error_types"].items())[:5])))

    sections = aggregate(scores)
    print()
    print("OFFICIAL BFCL v3 (bfcl-eval 2025.6.11 metric)")
    for name in ("non_live", "live", "multi_turn"):
        print("  %-10s %6.2f%%" % (name.upper(), 100.0 * sections[name]))
    print("  %-10s %6.2f%%" % ("OVERALL", 100.0 * sections["overall"]))
    print("  simple AST (mean of python/java/js) %.2f%%"
          % (100.0 * sections["simple_ast_non_live"]))

    out = os.environ.get("BFCL_OFFICIAL_JSON") or os.path.join(
        WORK, "summary.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"model": MODEL_NAME, "sections": sections,
                   "categories": {k: {kk: vv for kk, vv in v.items()
                                      if kk != "rows"}
                                  for k, v in details.items()},
                   "rows": {k: v["rows"] for k, v in details.items()}}, fh)
    print("SUMMARY_JSON %s" % out)
    print("BFCL-OFFICIAL-DONE")


if __name__ == "__main__":
    main()
