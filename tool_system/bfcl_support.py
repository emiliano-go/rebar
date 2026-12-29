"""BFCL adapter surface shared by the official-runner modules.

Paths, official data loading, the Rebar workdir, catalogue-entry access and
the turn-result -> decoded-call conversion.  No planning or scoring policy.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import json
import os
import shutil
import sys
import tempfile
import types

import ptr_memory as PM  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("REBAR_DECODER", "0")

MODEL_NAME = "rebar"

#: Hierarchical plan state for multi-turn episodes.  Opt-in
#: (``REBAR_BFCL_PLAN_STATE=1``): the default run is the baseline adapter.
try:
    PS = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer', 'plan_state')
except ImportError:
    PS = None
#: Relevance/irrelevance gate: decides whether a request reaches a tool at
#: all.  Optional so the runner still starts from a checkout without organ/.
try:
    RelevanceGate = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.relevance_gate', 'RelevanceGate')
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
    seen = set()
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
            key = (original, json.dumps(args, sort_keys=True, default=str))
            if key in seen:
                continue
            seen.add(key)
            calls.append({original: args})
    return calls


def _norm(text):
    """A value's text, lowercased and stripped, for token comparisons."""
    return str(text).strip().lower()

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
