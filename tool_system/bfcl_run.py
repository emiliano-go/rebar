#!/usr/bin/env python3
"""BFCL v3 (Berkeley Function Calling Leaderboard) adapted run.

Setting: the shipped 15-tool registry PLUS every BFCL simple-category
function registered as a real tool - the deployment question is "what
happens when ~300 more tools join the model". The irrelevance category
(queries that must call NO function) runs against the same registry.

Measurement ladder (each run through the full ToolCtl.turn() surface):
  route  - did routing pick the right tool (whatever happened after)?
  action - did the CRUD/action grammar parse the query's verb at all?
  args   - did extraction fill fields matching the gold answers?

Protocols (BFCL_PROTOCOL):
  stress   (default) the 15-tool registry plus every BFCL simple function
           at once: a large-catalogue stress test.
  official each instance gets only its own function list; irrelevance
           means the provided function must not be called.  Use this for
           a construct-faithful irrelevance check, and report both.

Honest adaptation notes: BFCL functions are arbitrary Python APIs. A
"call" maps to the model's create action; queries whose verbs the action
grammar does not cover parse as no_action - the known tier-2 routing gap,
measured here against an external benchmark.
"""
# rebar layout: the network lives in model/
from core_py import observe
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import json
import os
import re
import shutil
import sys
import unicodedata
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("REBAR_DECODER", "0")

WORK = os.environ.get("REBAR_BFCL_WORK") or os.path.join(
    tempfile.gettempdir(), "bfcl_rebar")
REG = os.path.join(WORK, "registry.json")


def _setup_work():
    """Provision the isolated workdir. Called from main() ONLY: importing
    this module must stay side-effect-free, because extract_data imports
    bfcl_run and snips_run imports extract_data - a module-level rmtree
    here used to wipe a CONCURRENT gate's live workdir mid-run (the
    twice-reproduced 'bfcl_2.json FileNotFoundError' crash: launching
    the SNIPS gate while the BFCL gate was running destroyed its
    archives; the solo repros never crashed)."""
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(os.path.join(WORK, "data", "users", "bfcl"), exist_ok=True)
    shutil.copy(tool_ctl.BUNDLED, REG)
    os.environ["REBAR_REGISTRY_FILE"] = REG
    if harness_enabled():
        os.environ["REBAR_BFCL_HARNESS_PATCH"] = HARNESS_PATCH_ID
    else:
        os.environ.pop("REBAR_BFCL_HARNESS_PATCH", None)
    # The tool server enforces its own bounds, and this bench lives inside
    # them rather than asking the caller to know them: its workspace is the
    # isolated WORK tree (not whatever TMPDIR is), and registering the BFCL
    # functions as tools is exactly the deployment broad mode exists for.
    # Both are the server's documented knobs and neither widens the run
    # beyond this workdir.
    roots = [p for p in (os.environ.get("REBAR_MCP_ALLOWED_ROOTS") or "")
             .split(os.pathsep) if p]
    if WORK not in roots:
        roots.append(WORK)
    os.environ["REBAR_MCP_ALLOWED_ROOTS"] = os.pathsep.join(roots)
    os.environ.setdefault("REBAR_MCP_ALLOW_BROAD", "1")


import rebartools.tool_ctl as tool_ctl  # noqa: E402
import bench_metrics as _bm  # noqa: E402

def _route_handle(spec, n=5):
    """The tool's own claimed keywords, for the grammar prefix.

    The raw spec name is not included: shared name tokens substring-feed a
    sibling's claimed keywords and can tie or win the route.
    """
    return " ".join([k for k in spec.get("keywords", []) if len(k) >= 4][:n])

DATA = os.environ.get("BFCL_DATA") or os.environ.get("REBAR_BFCL_DATA", "")

# Benchmark-only BFCL schema adaptations live in an explicitly named adapter
# module; production code never imports it.
try:
    from bfcl_harness_adaptations import CALL_VERBS, HARNESS_PATCH_ID, harness_enabled
except ImportError:  # pragma: no cover - direct package import path
    from .bfcl_harness_adaptations import CALL_VERBS, HARNESS_PATCH_ID, harness_enabled

STOP = set("""the a an of for with given and to in is are that this from on or
be by as at it using use can you me my your please find get calculate compute
return returns number string value name specified needs need wants want based
should would must also which into without per each when where what""".split())


def sanitize(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def anchor(arg):
    """A BFCL argument name as a registrable field anchor.

    Registration requires ``^[a-z][a-z0-9_]*$``; BFCL's argument names are
    arbitrary identifiers ("año_vehiculo", "user-id", "__x").  The anchor is
    transliterated and folded, never truncated to a guess: the field name
    itself stays the original argument, only the anchor the extractor reads
    has to be a lowercase ASCII word.

    camelCase is split into its words first: ``useShortName`` is the fields
    ``use short name``, so the sentence "prefer using short names" can be
    read by the same word matching as a snake_case argument.
    """
    raw = str(arg)
    raw = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", raw)
    raw = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", raw)
    text = unicodedata.normalize("NFKD", raw)
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if not text or not text[0].isalpha():
        text = "f_" + text
    return text


#: JSON Schema type names as different ecosystems spell them.  A BFCL
#: Java/JavaScript function doc declares ``String``, ``Boolean``,
#: ``Integer`` or ``ArrayList``, and a schema written by hand may say
#: ``str`` or ``long``: the type a value has is the same whatever the
#: spelling's case or dialect, so one table decides it for every arg.
_TYPE_FAMILY = {
    "string": "string", "str": "string", "char": "string",
    "character": "string", "text": "string",
    "boolean": "boolean", "bool": "boolean",
    "integer": "number", "int": "number", "long": "number",
    "short": "number", "byte": "number", "number": "number",
    "float": "number", "double": "number", "decimal": "number",
    "array": "array", "arraylist": "array", "list": "array",
    "tuple": "array", "set": "array", "collection": "array",
    "object": "object", "dict": "object", "map": "object",
    "hashmap": "object", "jsonobject": "object", "any": "object",
}


def type_family(meta):
    """The binding family of a property schema: string/number/boolean/
    array/object.  Case and ecosystem spelling are folded; an undeclared
    type is a string, and an unknown one is a free string value."""
    ty = (meta or {}).get("type") if isinstance(meta, dict) else None
    if isinstance(ty, list):
        ty = next((t for t in ty if str(t).lower() != "null"), None)
    return _TYPE_FAMILY.get(str(ty or "").strip().lower(), "string")


#: Record keys the store owns.  A function argument with one of these names
#: is still the caller's argument, so it is stored under a prefixed field and
#: mapped back at render time; otherwise `source` would always read the
#: principal ("user:emiliano") instead of the value the person stated.
_RESERVED_FIELDS = frozenset({
    "id", "owner", "tenant", "space", "acl", "valid_from", "valid_to",
    "superseded_by", "source",
})


def tokens(name, desc):
    toks = []
    for t in re.split(r"[^a-z0-9]+", name.lower()):
        if t and t not in toks:
            toks.append(t)
    for t in re.findall(r"[a-z]{4,}", desc.lower()):
        if t not in toks:
            toks.append(t)
    return [t for t in toks if t not in STOP]


# ------------------------------------------------- verified step controller
# Opt-in (REBAR_STEP_CONTROLLER=1): the bound call is one step in a typed
# ledger, the verifier bus checks it against the function's own JSON Schema,
# and a bounded 3-step planner decides accept / repair / stop.  It is a
# separate stage after binding and never part of extraction, so the measured
# pipeline is unchanged without the switch.
_CONTROLLER = {}


def _controller_mod():
    """The controller module, imported flat from organ/consumer."""
    if "mod" in _CONTROLLER:
        return _CONTROLLER["mod"]
    mod = None
    try:
        path = os.path.join(os.path.dirname(HERE), "organ", "consumer")
        if path not in sys.path:
            sys.path.insert(0, path)
        import step_controller as mod  # noqa: F401
    except Exception:
        mod = None
    _CONTROLLER["mod"] = mod
    return mod


def controller_reset():
    _CONTROLLER["stats"] = {"calls": 0, "changed": 0, "accepted": 0,
                            "repaired": 0, "steps": 0}


def controller_stats():
    return _CONTROLLER.get("stats") or {}


def controller_line():
    st = _CONTROLLER.get("stats")
    if not st or not st.get("calls"):
        return ""
    return ("CONTROLLER calls=%d changed=%d accepted=%d repaired=%d "
            "steps=%d retries=%d recovered=%d"
            % (st["calls"], st["changed"], st["accepted"], st["repaired"],
               st["steps"], st.get("retries", 0), st.get("recovered", 0)))


def _truthy_env(name, default):
    v = os.environ.get(name, default).strip().lower()
    return v in ("1", "true", "on", "yes")


def _call_ok(r):
    return bool(isinstance(r, dict) and r.get("status") == "done"
                and r.get("action") == "create")


def control_handle(ctl, q, spec):
    """One bounded recovery loop around a tool call (opt-in).

    The first call is the plain query.  If its observation is a definite
    failure (no action parsed, no route), the planner may spend at most two
    more steps on *different call keys* - the query with the function name
    appended as a hint - and stops at the first usable observation.  The
    retries are ordered by counterfactual priority and deduped by semantic
    state, so the same retry phrasing is never repeated; at the cap the best
    observation is returned, which may be the original one.
    """
    mod = _controller_mod()
    if (mod is None or not mod.enabled("args") or not mod.acting()
            or not _truthy_env("REBAR_STEP_CONTROLLER_RETRY", "1")):
        return ctl.turn(q)
    first = ctl.turn(q)
    st = _CONTROLLER.setdefault("stats", {})
    if _call_ok(first):
        return first
    name = spec.get("name") or ""
    state = mod.StepState(goal=q, pending=["call"])
    state.attempt(mod.Step(0, "call", (("query", q),)))
    outcomes = []

    def execute(cand, ledger):
        hint = cand.args.get("hint")
        if hint == "use-name":
            query = "%s (use %s)" % (q, name)
        elif hint == "with-name":
            query = "%s with %s" % (q, name)
        else:
            query = q
        r = ctl.turn(query)
        ok = _call_ok(r)
        outcomes.append((hint, r, ok))
        meta = {"ok": ok, "status": r.get("status"),
                "action": r.get("action")}
        return ("ok" if ok else "error", json.dumps(meta), meta,
                ("call",) if ok else ())

    cands = [
        mod.Candidate(op="call", args={"query": q, "hint": "use-name"},
                      resolves=("call",), cost=1.0, influence=1.0),
        mod.Candidate(op="call", args={"query": q, "hint": "with-name"},
                      resolves=("call",), cost=1.0, influence=1.0),
    ]
    planner = mod.BoundedPlanner()
    planner.run(state, cands, execute, mod.VerifierBus(), mod.Controller(),
                search=True, success=lambda obs: obs.usable())
    st["retries"] = st.get("retries", 0) + len(outcomes)
    good = [r for _, r, ok in outcomes if ok]
    if good:
        st["recovered"] = st.get("recovered", 0) + 1
        return good[0]
    return first


def control_record(result, spec):
    """Run one done create record through the verified step controller."""
    if not isinstance(result, dict) or result.get("action") != "create":
        return result
    rec = result.get("record")
    if not isinstance(rec, dict) or not rec:
        return result
    mod = _controller_mod()
    if mod is None:
        return result
    params = spec.get("parameters") or {}
    declared = set((params.get("properties") or {}))
    # The record carries an envelope (id, owner, tenant, space, acl,
    # valid_from) beside the arguments.  Only declared arguments are the
    # controller's business: dropping the envelope would be a change with no
    # meaning for the call, and grading never reads it.
    bound = {k: v for k, v in rec.items() if k in declared}
    if not bound:
        return result
    try:
        from bfcl_step_adapter import control_args as _control_args
        fixed = _control_args(spec.get("name"), params, bound,
                              stats=controller_stats())
    except Exception:
        return result
    if fixed is not None and fixed != bound:
        result = dict(result)
        result["record"] = dict(rec, **fixed)
    return result


def load_instances(path):
    return [json.loads(l_) for l_ in open(path) if l_.strip()]


def gold_map(path):
    g = {}
    for line in open(path):
        if line.strip():
            d = json.loads(line)
            g[d["id"]] = d["ground_truth"]
    return g


def _container_hit(v, got):
    """One gold container value against what the call bound.

    BFCL wraps every expected value in a list (the accepted spellings), and
    a container answer nests that convention: a dict's leaves are lists, and
    a list item may itself be a list. Structural equality on the raw JSON
    therefore marks a correct call wrong. Compare shape first, then let each
    leaf accept any of its listed values.
    """
    if v == got:
        return True
    if isinstance(v, dict) and isinstance(got, dict):
        return set(v) == set(got) and all(
            _container_hit(x, got[k]) for k, vv in v.items()
            for x in (vv if isinstance(vv, list) else [vv]))
    if isinstance(v, list) and isinstance(got, list):
        return any(_container_hit(x, got) for x in v) or (
            len(v) == len(got)
            and all(_container_hit(a, b) for a, b in zip(v, got)))
    return False


def _value_key(value):
    """Identity of one bound argument value across JSON types."""
    return json.dumps(value, sort_keys=True, default=str)


def fuse_calls(calls, query):
    """Fuse the partial calls of one request into a single call.

    A small model often answers one request with several calls that each
    carry a subset of the arguments ("f(base=10)" then "f(base=10,
    height=5)").  When the caller already knows the request states one call,
    those parts are one call, not several: union the arguments and, for an
    argument bound twice with different values, keep the value that is a
    literal mention of the turn (the grounded reading) over one that is not.
    Ties keep the first reading, the order the turn stated them in.

    Only calls that all name the same function are fused.  Different names
    mean different requests, and merging them would invent a call nobody
    asked for.  Returns ``(calls, fused)``.
    """
    if len(calls) < 2:
        return calls, False
    names = [name for call in calls for name in call]
    if len(set(names)) != 1:
        return calls, False
    name = names[0]
    low = (query or "").lower()
    merged = {}
    for call in calls:
        for arg, value in (call.get(name) or {}).items():
            if value in (None, "", [], {}):
                continue
            current = merged.get(arg)
            if current is None:
                merged[arg] = value
            elif _value_key(current) == _value_key(value):
                continue
            elif str(value).lower() in low and str(current).lower() not in low:
                merged[arg] = value
    return [{name: merged}], True


#: Declared parameter type names, folded to the family the field grammar
#: understands.  BFCL instances come from many languages' tool surfaces, so a
#: type may be spelled as a JSON type ("integer"), a Java type ("int",
#: "HashMap", "ArrayList"), a JavaScript type ("Bigint", "Boolean") or not at
#: all.  The family decides how a value is read and rendered; the original
#: spelling stays in the schema handed to the binder.
def _type_family(ty):
    """The field family of one declared type name (case-insensitive alias).

    Unknown names keep the old behaviour (``other`` -> dropped), so a type
    nobody has taught the grammar is still counted honestly instead of being
    guessed into a scalar.
    """
    key = str(ty or "").strip().lower()
    if key in _TYPE_FAMILY:
        return _TYPE_FAMILY[key]
    if key.startswith(("arraylist", "array<", "list", "set", "queue", "stack",
                      "array", "tuple", "collection", "sequence")):
        fam = "container"
    elif key.startswith(("hashmap", "hashtable", "map", "dict", "object",
                         "record", "json")):
        fam = "container"
    elif key in ("int", "integer", "long", "short", "byte", "float", "double",
                 "number", "bigint", "uint", "usize", "isize", "i32", "i64",
                 "u32", "u64", "f32", "f64", "decimal"):
        fam = "number"
    elif key in ("bool", "boolean"):
        fam = "boolean"
    elif key in ("str", "string", "char", "character", "text", "any",
                 "void", "none", "null", "unknown", "jsonstring"):
        fam = "string"
    else:
        fam = "other"
    _TYPE_FAMILY[key] = fam
    return fam


def build_spec(fn, idx, used_kws, ntoks, names_set=None):
    """One BFCL function -> one contract-compliant tool spec (derivation v2).

    ntoks: the function's NAME tokens, claimed globally BEFORE any
    description token of any function (sibling-safe: a shared word goes to
    the spec whose name contains it, not to whoever registered first).
    They become strong_keywords, weighed 2x at route time. Description
    tokens fill the rest up to 12.

    names_set: every spec's full name - a description token inside another
    spec's name is not claimable (it would tie that sibling's canonical).

    Unsupported JSON-schema container types (array/dict/tuple/any) are not
    representable as scalar fields.  They are recorded in ``dropped`` so
    grading counts required untypable args honestly instead of hiding them
    behind a field that can never match."""
    name = sanitize(fn["name"])
    desc = str(fn.get("description") or "")
    # contract v3: the full spec name is a strong keyword - registration
    # enforces name uniqueness, so it can never be claimed by a sibling and
    # guarantees the owner the route hit ("calculate convert_currency ..."
    # beats the sibling that claimed the shared token 'convert'). The
    # anchors and values in decoder canonicals are other tools' plain
    # keywords; without a unique strong handle the route ties.
    kws = [name] + list(ntoks)
    # Name tokens stay strong: the all-strong-keywords evidence gate is what
    # keeps an unrelated question from calling the one function it was
    # offered.  The call itself is reached through call_grounded(), which the
    # adapted description now feeds.
    strong = [name] + list(ntoks)
    for t in tokens(fn["name"], desc):
        if len(kws) >= 24:
            break
        if t in kws or t in used_kws or len(t) < 3:
            continue
        if names_set is not None and any(
                t in m for m in names_set if m != name):
            continue
        kws.append(t)
        used_kws.add(t)
    if not kws:
        return None
    fields, arg_map, dropped, field_meta = {}, {}, [], {}
    props = (fn.get("parameters") or {}).get("properties") or {}
    for arg, meta in props.items():
        field = "arg_" + arg if arg in _RESERVED_FIELDS else arg
        if isinstance(meta, dict):
            fm = {k: meta[k] for k in ("description", "enum", "default")
                  if k in meta}
            if fm:
                field_meta[field] = fm
        ty = type_family(meta)
        if ty == "number":
            # contract v2: anchored number - "number@base" reads the
            # number named by 'base'; several numbers per call allowed.
            # Anchors lowercase: registration requires a lowercase word,
            # _anchored matches case-insensitively.
            fields[field] = "number@" + anchor(arg)
            arg_map[arg] = field
        elif ty == "boolean":
            fields[field] = "boolean@" + anchor(arg)
            arg_map[arg] = field
        elif arg in ("title", "item"):
            # reserved model field names: keyword semantics (validated)
            fields[field] = "keyword"
            arg_map[arg] = field
        elif ty == "string":
            # contract v3: every string arg is an anchored value field
            # ("value@city" parses "city Paris" via _anchored's string
            # branch). The old one-keyword + one-value grammar dropped the
            # 3rd+ string arg (the measured args 5.0% ceiling).
            fields[field] = "value@" + anchor(arg)
            arg_map[arg] = field
        elif ty == "array" or ty == "object":
            # structured args are not scalar fields: the spec carries the
            # original JSON Schema and the schema-guided binder fills them.
            # The field entry is the store's declaration (do_create copies
            # only declared fields); the scalar pass's guess is kept only
            # when the binder has nothing better.
            fields[field] = "value@" + anchor(arg)
            arg_map[arg] = field
        else:
            dropped.append(arg)
    if not fields:
        fields = {"title": "keyword"}
    name_toks = [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]
    # contract v2: per-tool call verbs - the BFCL verb family replaces
    # the model-wide CRUD vocabulary for these tools only
    spec = {"name": name, "keywords": kws,
            "strong_keywords": strong,
            "archive": "bfcl_%d.json" % idx,
            "actions": ["create"], "fields": fields,
            # a BFCL function is a call, and a request may state several
            # argument sets for it ("factorial of 5, 10 and 15"): the create
            # path may fan one request out into one call per set.
            "multi_call": True,
            # a schema-defined function call registry is a call surface:
            # its requests are handled by routing/extraction, not by the
            # assistant's conversational utility lanes
            "call_only": True,
            "id_prefix": "b%d" % idx,
            "nouns": {"specific": name_toks[:6], "generic": []},
            "description": desc,
            "field_meta": field_meta,
            # the function's own schema: container properties (array,
            # object, tuple, any, nested) bind through the schema-guided
            # binder
            "parameters": fn.get("parameters") or {}}
    if harness_enabled():
        spec["verbs"] = {"create": CALL_VERBS}
    return spec, arg_map, dropped


def _instance_specs(functions):
    """Build specs for the functions offered by one BFCL instance.

    Official-style instances offer only their own function list; the
    per-instance registry must not inherit the other tools in the stress
    catalogue.
    """
    fns = {}
    for fn in functions:
        fns[fn["name"]] = fn
    names_set = {sanitize(n) for n in fns}
    used_kws, name_kw = set(), {}
    for bfcl_name, fn in fns.items():
        own = sanitize(bfcl_name)
        kws = []
        for t in tokens(fn["name"], ""):
            if (t not in used_kws and len(t) >= 3
                    and not any(t in m for m in names_set if m != own)):
                kws.append(t)
                used_kws.add(t)
        name_kw[bfcl_name] = kws
    out = {}
    for i, (bfcl_name, fn) in enumerate(fns.items()):
        built = build_spec(fn, i, used_kws, name_kw[bfcl_name], names_set)
        if built is None:
            continue
        spec, arg_map, dropped = built
        if any(spec["name"] == v[0]["name"] for v in out.values()):
            continue
        out[bfcl_name] = (spec, arg_map, dropped)
    return out


def _grade_call(gold_name, inst_id, q, r, arg_map, dropped, gold):
    """Score one simple-call record; returns (ok, untypable, argmiss)."""
    gts = gold.get(inst_id) or []
    ok = bool(gts)
    untypable = 0
    argmiss = None
    if gts:
        gname = list(gts[0].keys())[0]
        if gname == gold_name:
            rec = r.get("record") or {}
            for arg, vals in gts[0][gname].items():
                if arg in dropped:
                    if "" not in vals:
                        untypable += 1
                        ok = False
                    continue
                got = rec.get(arg_map.get(arg, arg))
                hit = any(
                    (v == "" and got is None)
                    or (isinstance(v, (int, float))
                        and isinstance(got, (int, float))
                        and abs(float(got) - float(v)) < 1e-6)
                    or (isinstance(v, str) and v != ""
                        and isinstance(got, str)
                        and got.strip().lower() == v.strip().lower())
                    or (isinstance(v, (list, dict)) and _container_hit(v, got))
                    for v in vals)
                if not hit and "" in vals \
                        and arg_map.get(arg) in ("title", "rest"):
                    hit = True
                if not hit:
                    ok = False
                    if argmiss is None:
                        argmiss = (q, {arg: vals for arg, vals
                                       in gts[0][gname].items()}, rec,
                                   arg_map)
        else:
            ok = False
    return ok, untypable, argmiss


def _run_official(simple, irrel, gold):
    """One provided function per instance: the official-style BFCL check.

    The stress mode registers every simple function at once (a catalogue
    question).  This mode keeps the instance's own function list, so
    irrelevance means "the offered function must not be called", not
    "no tool in a 369-tool catalogue matched a word".
    """
    route_ok = act_ok = args_ok = total = untypable = 0
    prov = _bm.make_provenance()
    ladder = {"no_route": 0, "right_route_no_action": 0, "wrong_route": 0,
              "right_route_wrong_action": 0, "wrong_args": 0}
    for idx, inst in enumerate(simple):
        bfcl_name = inst["function"][0]["name"]
        specs = _instance_specs(inst["function"])
        if bfcl_name not in specs:
            continue
        spec, arg_map, dropped = specs[bfcl_name]
        ctl = tool_ctl.ToolCtl(
            user="bfcl-official",
            data=os.path.join(WORK, "official", "simple", str(idx)),
            registry={"tools": [v[0] for v in specs.values()]})
        q = inst["question"][0][0]["content"]
        r = control_handle(ctl, q, spec)
        _bm.add_provenance(prov, r)
        total += 1
        if r.get("tool") != spec["name"]:
            ladder["wrong_route" if r.get("tool") else "no_route"] += 1
            continue
        route_ok += 1
        if r.get("status") != "done" or r.get("action") != "create":
            if r.get("status") == "abstain" and r.get("reason") == "no_action":
                ladder["right_route_no_action"] += 1
            else:
                ladder["right_route_wrong_action"] += 1
            continue
        act_ok += 1
        r = control_record(r, spec)
        ok, unt, argmiss = _grade_call(
            bfcl_name, inst["id"], q, r, arg_map, dropped, gold)
        untypable += unt
        if ok:
            args_ok += 1
        else:
            ladder["wrong_args"] += 1
            if argmiss and os.environ.get("BFCL_DEBUG_ARGS") \
                    and ladder["wrong_args"] < 12:
                print("ARGMISS q=%r gold=%s got=%s map=%s" % argmiss)

    ir_pass = ir_total = 0
    ir_viol = {}
    for idx, inst in enumerate(irrel):
        specs = _instance_specs(inst["function"])
        if not specs:
            continue
        ctl = tool_ctl.ToolCtl(
            user="bfcl-official",
            data=os.path.join(WORK, "official", "irrel", str(idx)),
            registry={"tools": [v[0] for v in specs.values()]})
        q = inst["question"][0][0]["content"]
        r = ctl.turn(q)
        _bm.add_provenance(prov, r)
        ir_total += 1
        if r.get("status") == "abstain":
            ir_pass += 1
        else:
            a = "%s/%s" % (r.get("tool"), r.get("action"))
            ir_viol[a] = ir_viol.get(a, 0) + 1
            observe.emit("trace", "irrelevant-violation", part="mt", text={"case": a, "q": q[:110]})

    print("PROTOCOL official (one provided function per instance)")
    print("LADDER route:    %d/%d = %.1f%%"
          % (route_ok, total, 100.0 * route_ok / max(1, total)))
    print("LADDER action:  %d/%d = %.1f%%  (no_action gap: %d)"
          % (act_ok, total, 100.0 * act_ok / max(1, total),
             ladder["right_route_no_action"]))
    print("LADDER args:    %d/%d = %.1f%%  (untypable required args: %d)"
          % (args_ok, total, 100.0 * args_ok / max(1, total), untypable))
    print("ladder detail: %s" % ladder)
    _m = _bm.ladder(route_ok, act_ok, args_ok, total, ir_pass, ir_total)
    print("CONDITIONAL action|route=%s args|action=%s args|route=%s"
          % tuple("%.1f%%" % (100.0 * _m["conditional"][k])
                  if _m["conditional"][k] is not None else "n/a"
                  for k in ("action_given_route", "args_given_action",
                            "args_given_route")))
    print("IRRELEVANCE (must call nothing): %d/%d = %.1f%%"
          % (ir_pass, ir_total, 100.0 * ir_pass / max(1, ir_total)))
    print("irrelevance violations: %s"
          % dict(sorted(ir_viol.items(), key=lambda x: -x[1])[:5]))
    if controller_line():
        print(controller_line())
    _out = os.environ.get("BFCL_JSON")
    if _out:
        with open(_out, "w") as fh:
            json.dump({"protocol": "official", "route": [route_ok, total],
                       "action": [act_ok, total], "args": [args_ok, total],
                       "irrelevance": [ir_pass, ir_total], "ladder": ladder,
                       "metrics": _m,
                       "policy_profile": os.environ.get("REBAR_POLICY_PROFILE") or None,
                       "harness_patch": HARNESS_PATCH_ID if harness_enabled() else None,
                       "provenance": _bm.provenance_summary(prov),
                       "controller": controller_stats(),
                       "decoder_env": os.environ.get("REBAR_DECODER")}, fh)


def main():
    _setup_work()
    controller_reset()
    os.environ.setdefault("REBAR_PROVENANCE", "1")
    simple = load_instances(os.path.join(DATA, "BFCL_v3_simple.json"))
    irrel = load_instances(os.path.join(DATA, "BFCL_v3_irrelevance.json"))
    gold = gold_map(os.path.join(DATA, "gold_simple.json"))
    # subset knobs for agent_bench (roadmap Phase 0): BFCL_LIMIT=N slices
    # simple to N and irrelevance to N/3; BFCL_JSON=path dumps the summary.
    _limit = int(os.environ.get("BFCL_LIMIT") or 0)
    if _limit:
        simple = simple[:_limit]
        irrel = irrel[:max(1, _limit // 3)]
    protocol = (os.environ.get("BFCL_PROTOCOL") or "stress").strip().lower()
    if protocol == "official":
        _run_official(simple, irrel, gold)
        print("BFCL-RUN-DONE")
        return
    if protocol not in ("", "stress"):
        raise SystemExit("unknown BFCL_PROTOCOL: %s" % protocol)

    ctl = tool_ctl.ToolCtl(user="bfcl", data=os.path.join(WORK, "data"))
    # The registry is server-side state now (ToolCtl is an MCP handle). The
    # catalogue this run starts from is exactly the file _setup_work()
    # copied to REG, so read that rather than a registry attribute crossing
    # the wire: same content, no dependency on the attribute surface.
    with open(REG, encoding="utf-8") as _fh:
        _registry = json.load(_fh)
    used_kws = set()
    for t in _registry["tools"]:
        used_kws.update(t["keywords"])
        used_kws.update(t.get("strong_keywords", []))
    spec_of, tool_of = {}, {}
    refused, no_kw, refuse_ex = 0, 0, ""
    fns = {}
    for inst in simple:
        for f in inst["function"]:
            fns[f["name"]] = f
    # derivation v2 phase 1: every function's NAME tokens claim globally
    # before any description token of any function is considered.
    # A token whose text is a SUBSTRING of another function's full spec
    # name is not claimable: the sibling's decoder canonical embeds the
    # sibling's name, so the token would fire on it and tie the route
    # ('geometry'/'circle' vs geometry_calculate_area_circle).
    names_set = {sanitize(n) for n in fns}
    name_kw = {}
    for bfcl_name, fn in fns.items():
        own = sanitize(bfcl_name)
        kws = []
        for t in tokens(fn["name"], ""):
            if (t not in used_kws and len(t) >= 3
                    and not any(t in m for m in names_set if m != own)):
                kws.append(t)
                used_kws.add(t)
        name_kw[bfcl_name] = kws
    for i, (bfcl_name, fn) in enumerate(fns.items()):
        built = build_spec(fn, i, used_kws, name_kw[bfcl_name], names_set)
        if built is None:
            no_kw += 1
            continue
        spec, arg_map, dropped = built
        r = ctl.register_tool(spec)
        if r.get("status") != "done":
            refused += 1
            refuse_ex = refuse_ex or json.dumps(r)[:200]
            continue
        spec_of[bfcl_name] = (spec, arg_map, dropped)
        tool_of[bfcl_name] = spec["name"]

    # grammar-constrained decode (REBAR_CONSTRAIN=1): export the spec
    # descriptors (verb/name/handle/anchors) for the bench FSM. Derived
    # with extract_data's own _route_handle, so the grammar prefix is
    # byte-identical to the canonical format the decoder was trained on.
    if os.environ.get("REBAR_CONSTRAIN") == "1":
        _desc = [{"verb": "calculate", "name": spec["name"],
                  "handle": _route_handle(spec),
                  "anchors": {f: ft.split("@", 1)[1]
                              for f, ft in spec["fields"].items()
                              if "@" in ft}}
                 for (spec, _am, _dr) in spec_of.values()]
        _gpath = os.path.join(WORK, "grammar.json")
        with open(_gpath, "w") as fh:
            json.dump({"bench": _desc}, fh)
        os.environ["REBAR_GRAMMAR_TEMPLATES"] = _gpath
        print("grammar specs: %d" % len(_desc))

    route_ok = act_ok = args_ok = total = untypable = 0
    prov = _bm.make_provenance()
    ladder = {"no_route": 0, "right_route_no_action": 0, "wrong_route": 0,
              "right_route_wrong_action": 0, "wrong_args": 0}
    for inst in simple:
        bfcl_name = inst["function"][0]["name"]
        if bfcl_name not in tool_of:
            continue
        q = inst["question"][0][0]["content"]
        r = ctl.turn(q)
        _bm.add_provenance(prov, r)
        total += 1
        if r.get("tool") != tool_of[bfcl_name]:
            if r.get("tool"):
                ladder["wrong_route"] += 1
            else:
                ladder["no_route"] += 1
            continue
        route_ok += 1
        if r.get("status") != "done" or r.get("action") != "create":
            if r.get("status") == "abstain" and r.get("reason") == "no_action":
                ladder["right_route_no_action"] += 1
            else:
                ladder["right_route_wrong_action"] += 1
            continue
        act_ok += 1
        gts = gold.get(inst["id"]) or []
        spec, arg_map, dropped = spec_of[bfcl_name]
        r = control_record(r, spec)
        ok = bool(gts)
        if gts:
            gname = list(gts[0].keys())[0]
            if gname == bfcl_name:
                rec = r.get("record") or {}
                for arg, vals in gts[0][gname].items():
                    if arg in dropped:
                        # BFCL gold lists '' among the accepted values for
                        # optional args: a dropped optional arg is an
                        # omission, not a failure
                        if "" not in vals:
                            untypable += 1
                            ok = False
                        continue
                    got = rec.get(arg_map.get(arg, arg))
                    hit = any(
                        (v == "" and got is None)
                        or (isinstance(v, (int, float))
                         and isinstance(got, (int, float))
                         and abs(float(got) - float(v)) < 1e-6)
                        or (isinstance(v, str) and v != ""
                            and isinstance(got, str)
                            and got.strip().lower() == v.strip().lower())
                        or (isinstance(v, (list, dict)) and _container_hit(v, got))
                        for v in vals)
                    if not hit and "" in vals \
                            and arg_map.get(arg) in ("title", "rest"):
                        # optional string arg, omitted by the call
                        hit = True
                    if not hit:
                        ok = False
                        if os.environ.get("BFCL_DEBUG_ARGS") \
                                and ladder["wrong_args"] < 12:
                            print("ARGMISS q=%r gold=%s got=%s map=%s"
                                  % (q, {arg: vals for arg, vals
                                         in gts[0][gname].items()},
                                     rec, arg_map))
            else:
                ok = False
        if ok:
            args_ok += 1
        else:
            ladder["wrong_args"] += 1

    ir_pass = ir_total = 0
    ir_viol = {}
    for inst in irrel:
        q = inst["question"][0][0]["content"]
        r = ctl.turn(q)
        _bm.add_provenance(prov, r)
        ir_total += 1
        if r.get("status") == "abstain":
            ir_pass += 1
        else:
            a = "%s/%s" % (r.get("tool"), r.get("action"))
            ir_viol[a] = ir_viol.get(a, 0) + 1
            observe.emit("trace", "irrelevant-violation", part="mt", text={"case": a, "q": q[:110]})

    print("registered=%d (no-keyword skips=%d, refusals=%d) %s"
          % (len(spec_of), no_kw, refused, refuse_ex))
    print("LADDER route:    %d/%d = %.1f%%"
          % (route_ok, total, 100.0 * route_ok / max(1, total)))
    print("LADDER action:  %d/%d = %.1f%%  (no_action gap: %d)"
          % (act_ok, total, 100.0 * act_ok / max(1, total),
             ladder["right_route_no_action"]))
    print("LADDER args:    %d/%d = %.1f%%  (untypable required args: %d)"
          % (args_ok, total, 100.0 * args_ok / max(1, total), untypable))
    print("ladder detail: %s" % ladder)
    _m = _bm.ladder(route_ok, act_ok, args_ok, total, ir_pass, ir_total)
    print("CONDITIONAL action|route=%s args|action=%s args|route=%s"
          % tuple("%.1f%%" % (100.0 * _m["conditional"][k])
                  if _m["conditional"][k] is not None else "n/a"
                  for k in ("action_given_route", "args_given_action",
                            "args_given_route")))
    print("IRRELEVANCE (must call nothing): %d/%d = %.1f%%"
          % (ir_pass, ir_total, 100.0 * ir_pass / max(1, ir_total)))
    print("irrelevance violations: %s"
          % dict(sorted(ir_viol.items(), key=lambda x: -x[1])[:5]))
    try:
        print("FUNNEL %s" % (ctl.funnel_counts(),))
    except Exception:
        pass
    _out = os.environ.get("BFCL_JSON")
    if _out:
        with open(_out, "w") as fh:
            json.dump({"protocol": "stress",
                       "route": [route_ok, total], "action": [act_ok, total],
                       "args": [args_ok, total],
                       "irrelevance": [ir_pass, ir_total],
                       "ladder": ladder, "registered": len(spec_of),
                       "metrics": _m,
                       "policy_profile": os.environ.get("REBAR_POLICY_PROFILE") or None,
                       "harness_patch": HARNESS_PATCH_ID if harness_enabled() else None,
                       "provenance": _bm.provenance_summary(prov),
                       "decoder_env": os.environ.get("REBAR_DECODER")}, fh)
    print("BFCL-RUN-DONE")


if __name__ == "__main__":
    main()
