"""One eval firewall shared by training-data generators.

Eval files are read here only to build exclusion sets.  Generators must not
turn their ids, function names, descriptions or parameter schemas into
training rows; this module gives them one place to enforce that boundary.
"""
import json
import os
import re

BFCL_V3_DEFAULT = "/data/bfcl_v3"
BFCL_V3_FILES = ("BFCL_v3_simple.json", "BFCL_v3_irrelevance.json")
BFCL_V4_GLOB = "BFCL_v4_*.json"


def _bfcl_dir(data=None):
    return data or os.environ.get("REBAR_BFCL_DATA") or BFCL_V3_DEFAULT


def _instances(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sanitize_tool_name(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def bfcl_eval_ids(data=None):
    """Every BFCL v3 eval instance id in the files bfcl_run grades."""
    root = _bfcl_dir(data)
    ids = set()
    for name in BFCL_V3_FILES:
        path = os.path.join(root, name)
        if os.path.exists(path):
            ids.update(str(inst["id"]) for inst in _instances(path))
    return ids


def bfcl_holdout(instances, eval_ids):
    """The instances training may use: every eval id is removed."""
    return [inst for inst in instances
            if str(inst.get("id")) not in eval_ids]


def bfcl_eval_function_names(data=None):
    """Raw and sanitized function names declared by BFCL eval instances."""
    root = _bfcl_dir(data)
    names = set()
    files = list(BFCL_V3_FILES)
    try:
        files += sorted(
            name for name in os.listdir(root)
            if name.startswith("BFCL_v4_") and name.endswith(".json"))
    except OSError:
        pass
    for name in files:
        path = os.path.join(root, name)
        if not os.path.exists(path):
            continue
        try:
            raw = json.loads(open(path, encoding="utf-8").read())
            instances = raw if isinstance(raw, list) else []
        except Exception:
            instances = []
            try:
                with open(path, encoding="utf-8") as fh:
                    instances = [json.loads(line) for line in fh
                                 if line.strip()]
            except Exception:
                continue
        for inst in instances:
            declared = (inst.get("function") or inst.get("functions")
                        or inst.get("tools") or [])
            if isinstance(declared, dict):
                declared = list(declared.values())
            for fn in declared:
                if isinstance(fn, (list, tuple)) and fn:
                    fn = fn[0]
                if isinstance(fn, dict) and "function" in fn:
                    fn = fn.get("function")
                raw = (fn or {}).get("name") if isinstance(fn, dict) else None
                if raw:
                    names.add(str(raw))
                    names.add(sanitize_tool_name(raw))
    return names


def assert_no_eval_functions(names, data=None):
    """Raise when generated training data names an evaluated BFCL function."""
    given = {str(n) for n in names}
    given |= {sanitize_tool_name(n) for n in given}
    overlap = sorted(given & bfcl_eval_function_names(data))
    if overlap:
        raise ValueError(
            "training data contains BFCL eval function names: %s"
            % overlap[:10])
