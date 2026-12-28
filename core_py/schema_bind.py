"""Schema-guided argument binding through the shared Rust binder.

The record engine's field grammar is scalar: one value per declared field.
A tool that carries a real JSON Schema (an MCP-style function) can declare
arrays, objects, tuples and nested combinations that grammar cannot hold.
This module is the bridge: it loads ``rb_bind_arguments`` from the same
``librebar_core.so`` the routing fast path uses and returns the binder's
typed IR for a full schema.

The caller decides what to merge. Nothing here mutates engine state.
"""
from core_py.loud import fell_back as _fell_back
import ctypes
import datetime
import json
import os

_LIB = None
_TRIED = False


def _lib():
    """The loaded library once, or None when core-rs is not built."""
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = [os.path.join(root, "core-rs", "target", "release",
                          "librebar_core.so"),
             os.environ.get("REBAR_FASTPATH_LIB", "").strip()]
    for cand in cands:
        if not cand or not os.path.exists(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            fn = lib.rb_bind_arguments
            fn.restype = ctypes.c_int
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.c_uint8,
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.POINTER(ctypes.c_size_t)]
            lib.rb_free_u8.restype = None
            lib.rb_free_u8.argtypes = [
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
            _LIB = lib
            return _LIB
        except Exception:
            _fell_back()
            continue
    return None


def _arr(t, vals):
    a = (t * max(1, len(vals)))()
    for i, v in enumerate(vals):
        a[i] = v
    return a


def bind_ir(spec, text, previous_results=None, allow_defaults=False):
    """Run the Rust schema binder; the typed IR dict or None.

    ``spec`` is a tool descriptor with ``parameters`` (or a bare schema is
    accepted by wrapping it). Returns None when the kernel is unavailable
    or rejects the input - callers keep their own binding.
    """
    lib = _lib()
    if lib is None:
        return None
    if isinstance(spec, dict) and "parameters" not in spec \
            and ("properties" in spec or spec.get("type") == "object"):
        spec = {"name": "", "parameters": spec}
    try:
        spec_b = json.dumps(spec).encode("utf-8")
        body = (text or "").encode("utf-8")
        prevs = [str(p).encode("utf-8") for p in (previous_results or [])]
        blob = b"".join(prevs)
        off = [0]
        for p in prevs:
            off.append(off[-1] + len(p))
        today = datetime.date.today().isoformat().encode("utf-8")
        out_buf = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t(0)
        rc = lib.rb_bind_arguments(
            _arr(ctypes.c_uint8, spec_b), len(spec_b),
            _arr(ctypes.c_uint8, body), len(body),
            _arr(ctypes.c_uint8, blob), len(blob),
            _arr(ctypes.c_uint32, off), len(prevs),
            1 if allow_defaults else 0,
            _arr(ctypes.c_uint8, today), len(today),
            ctypes.byref(out_buf), ctypes.byref(out_len))
        if rc != 0:
            return None
        if out_len.value > 16_777_216:
            lib.rb_free_u8(out_buf, out_len.value)
            return None
        data = ctypes.string_at(out_buf, out_len.value)
        lib.rb_free_u8(out_buf, out_len.value)
        return json.loads(data.decode("utf-8"))
    except Exception:
        _fell_back()
        return None


def _resolve(schema, root, depth=0):
    """Follow a local $ref one hop (bounded); the schema itself when it is
    not a reference."""
    if depth > 12 or not isinstance(schema, dict):
        return schema
    ref = schema.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return schema
    node = root
    for part in ref[2:].split("/"):
        if not isinstance(node, dict):
            return schema
        node = node.get(part)
    return _resolve(node, root, depth + 1)


def is_container(schema, root, depth=0):
    """True when this property schema can hold a non-scalar value."""
    if depth > 12 or not isinstance(schema, dict):
        return False
    s = _resolve(schema, root)
    typ = s.get("type")
    if isinstance(typ, list):
        if any(x in ("array", "object", "dict", "tuple", "any") for x in typ):
            return True
    elif typ in ("array", "object", "dict", "tuple", "any"):
        return True
    if "items" in s or "prefixItems" in s or "properties" in s \
            or "additionalProperties" in s:
        return True
    for key in ("anyOf", "oneOf", "allOf"):
        for br in s.get(key) or []:
            if is_container(br, root, depth + 1):
                return True
    return False


def container_props(schema):
    """Top-level property names of a parameters schema that hold containers."""
    params = schema.get("parameters") if isinstance(schema, dict) \
        and "parameters" in schema else schema
    if not isinstance(params, dict):
        return []
    props = params.get("properties") or {}
    return [k for k, v in props.items() if is_container(v, params)]
