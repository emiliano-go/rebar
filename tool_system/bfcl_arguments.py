"""Value rendering and argument helpers for the BFCL official runner.

Rebar bound values are rendered as the literal text the official Java/JS/
Python converters read; argument scoring, required-argument checks, the
argument head and pointer-memory completion live here too.
"""
import json
import os
import re

from bfcl_support import PM, _call_spec, _norm, _spec_entry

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

#: Word distance over which an argument-name anchor's evidence decays.
_ANCHOR_DECAY_WORDS = 20.0
#: Score for an anchor that only appears after its value (weaker evidence).
_ANCHOR_FAR_PENALTY = -0.5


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
            best = max(best, 1.0 / (1.0 + (pos - m.end()) / _ANCHOR_DECAY_WORDS))
        elif m.start() >= pos + len(text):
            best = min(best, _ANCHOR_FAR_PENALTY)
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
    raw = os.environ.get("REBAR_ARG_HEAD")
    if raw is None:
        raw = os.environ.get("BFCL_ARG_HEAD", "0")
    return raw.strip() not in (
        "", "0", "off", "false", "no"
    )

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
        get_argument_head = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.function_call_head', 'get_argument_head')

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
