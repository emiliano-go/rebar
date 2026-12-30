"""One eval firewall shared by training-data generators.

Eval files are read here only to build exclusion sets.  Generators must not
turn their ids, function names, descriptions or parameter schemas into
training rows; this module gives them one place to enforce that boundary.
"""
import functools
import glob
import hashlib
import json
import os
import re

BFCL_V3_DEFAULT = "/data/bfcl_v3"
BFCL_V3_FILES = ("BFCL_v3_simple.json", "BFCL_v3_irrelevance.json")
BFCL_V4_GLOB = "BFCL_v4_*.json"
BFCL_FALLBACK_ROOTS = (
    BFCL_V3_DEFAULT,
    "/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data",
    "/data/agent-work/bfcl-venv/lib/python3.14/site-packages/bfcl_eval/data",
)
BENCHMARK_PATH_MARKERS = (
    "bfcl", "gorilla/berkeley", "gaia", "longmemeval", "savant",
)
FIREWALL_MANIFEST = os.path.join(os.path.dirname(__file__), "bfcl_eval_firewall.json")


def _bfcl_dir(data=None):
    return data or os.environ.get("REBAR_BFCL_DATA") or BFCL_V3_DEFAULT


def _instances(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _bfcl_roots(data=None):
    if data:
        return [str(data)]
    env = os.environ.get("REBAR_BFCL_DATA")
    if env:
        return [env]
    return [p for p in BFCL_FALLBACK_ROOTS if os.path.isdir(p)]


def _bfcl_files(data=None):
    files = []
    for root in _bfcl_roots(data):
        if os.path.isfile(root):
            files.append(root)
            continue
        if not os.path.isdir(root):
            continue
        for pat in ("BFCL_v3_*.json", "BFCL_v4_*.json"):
            files.extend(glob.glob(os.path.join(root, pat)))
        files.extend(glob.glob(os.path.join(root, "multi_turn_func_doc", "*.json")))
    return sorted(dict.fromkeys(files))


def _iter_objects(path):
    try:
        text = open(path, encoding="utf-8").read()
    except OSError:
        return []
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            return [obj]
        return []
    except Exception:
        pass
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, list):
            out.extend(x for x in obj if isinstance(x, dict))
        elif isinstance(obj, dict):
            out.append(obj)
    return out


def _looks_like_function(obj):
    return (isinstance(obj, dict)
            and isinstance(obj.get("name"), str)
            and any(k in obj for k in ("parameters", "description", "response")))


def _flatten_declared(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _flatten_declared(item)
    elif isinstance(value, dict):
        if "function" in value and isinstance(value["function"], (dict, list)):
            yield from _flatten_declared(value["function"])
        elif _looks_like_function(value):
            yield value
        elif isinstance(value.get("name"), str):
            yield value
        else:
            for item in value.values():
                yield from _flatten_declared(item)


def _declared_items(obj):
    if not isinstance(obj, dict):
        return
    if _looks_like_function(obj):
        yield obj
        return
    for key in ("function", "functions", "tools"):
        if key in obj:
            yield from _flatten_declared(obj[key])


def canonical_function(fn):
    """Stable representation of one function schema for provenance checks."""
    return json.dumps(fn, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def schema_hash(fn):
    """SHA-256 of one canonical function schema."""
    return hashlib.sha256(canonical_function(fn).encode("utf-8")).hexdigest()


_BFCL_INDEX_CACHE = {}
_BFCL_QUESTION_CACHE = {}


def _bfcl_index(data=None):
    """Return ``(names, schema_hashes)`` for the BFCL membership firewall.

    With no explicit root the committed sanitized manifest is used, so a
    training run never has to open a benchmark directory.  Passing ``data``
    or setting ``REBAR_BFCL_DATA`` rescans a live root for regeneration.
    """
    explicit = bool(data or os.environ.get("REBAR_BFCL_DATA"))
    if data:
        key = ("data", os.path.realpath(str(data)))
    elif os.environ.get("REBAR_BFCL_DATA"):
        key = ("env", os.path.realpath(os.environ["REBAR_BFCL_DATA"]))
    elif os.path.isfile(FIREWALL_MANIFEST):
        key = ("manifest", os.path.abspath(FIREWALL_MANIFEST),
               os.path.getmtime(FIREWALL_MANIFEST))
    else:
        key = ("defaults", tuple(
            os.path.realpath(p) for p in BFCL_FALLBACK_ROOTS if os.path.isdir(p)))
    if key in _BFCL_INDEX_CACHE:
        return _BFCL_INDEX_CACHE[key]
    if not explicit and os.path.isfile(FIREWALL_MANIFEST):
        try:
            raw = json.loads(open(FIREWALL_MANIFEST, encoding="utf-8").read())
            result = (set(raw.get("names") or ()),
                      set(raw.get("schema_hashes") or ()))
            _BFCL_INDEX_CACHE[key] = result
            return result
        except (OSError, ValueError, TypeError):
            pass
    names, hashes = set(), set()
    for path in _bfcl_files(data):
        for obj in _iter_objects(path):
            for item in _declared_items(obj):
                if isinstance(item, str):
                    names.add(item)
                    names.add(sanitize_tool_name(item))
                elif isinstance(item, dict):
                    name = item.get("name")
                    if isinstance(name, str) and name:
                        names.add(name)
                        names.add(sanitize_tool_name(name))
                    if _looks_like_function(item):
                        hashes.add(schema_hash(item))
    result = (names, hashes)
    _BFCL_INDEX_CACHE[key] = result
    return result


def sanitize_tool_name(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def _collect_questions(node, out):
    if isinstance(node, dict):
        if node.get("role") == "user" and isinstance(node.get("content"), str):
            out.add(" ".join(node["content"].lower().split()))
        for value in node.values():
            _collect_questions(value, out)
    elif isinstance(node, list):
        for value in node:
            _collect_questions(value, out)


def bfcl_eval_questions(data=None):
    """Normalized user questions from every BFCL v3/v4 eval file."""
    files = _bfcl_files(data)
    if not files:
        raise SystemExit("BFCL files not found: cannot keep the benchmark out of training")
    key = ("questions", tuple(files))
    if key not in _BFCL_QUESTION_CACHE:
        questions = set()
        for path in files:
            for obj in _iter_objects(path):
                _collect_questions(obj, questions)
        _BFCL_QUESTION_CACHE[key] = frozenset(questions)
    return set(_BFCL_QUESTION_CACHE[key])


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
    """Raw and sanitized function names declared by every BFCL eval instance."""
    return set(_bfcl_index(data)[0])


def bfcl_schema_hashes(data=None):
    """Hashes of every function schema declared by BFCL eval instances."""
    return set(_bfcl_index(data)[1])


def bfcl_function_payloads(data=None):
    """Backward-compatible alias for the schema hash set."""
    return bfcl_schema_hashes(data)


def benchmark_index(data=None):
    """Return ``(function_names, schema_hashes)`` once."""
    return set(_bfcl_index(data)[0]), set(_bfcl_index(data)[1])


def clear_bfcl_cache():
    """Drop cached BFCL indexes (useful after a test changes a data root)."""
    _BFCL_INDEX_CACHE.clear()
    _BFCL_QUESTION_CACHE.clear()


def refuse_benchmark(path):
    """A benchmark or BFCL-derived Savant path is never a training source."""
    low = str(path).lower()
    resolved = str(os.path.realpath(os.path.abspath(str(path)))).lower()
    if any(mark in low or mark in resolved for mark in BENCHMARK_PATH_MARKERS):
        raise SystemExit(f"refusing to train from benchmark data: {path}")
    return path


# Short name used by data loaders; the policy is the same.
refuse_training_source = refuse_benchmark


def row_benchmark_schemas(rows, data=None):
    """The declared functions in *rows* whose schemas match BFCL verbatim."""
    if isinstance(rows, (dict, str)):
        rows = [rows]
    index = _bfcl_index(data)
    hashes = index[1]
    if not hashes:
        return []
    hits = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        for item in _declared_items(row):
            if isinstance(item, dict) and _looks_like_function(item):
                if schema_hash(item) in hashes:
                    hits.append(item)
    return hits


def row_has_benchmark_schema(row, data=None):
    return bool(row_benchmark_schemas(row, data))


def assert_no_benchmark_overlap(rows, data=None, label="training data"):
    """Raise when any declared function schema matches BFCL eval verbatim."""
    hits = row_benchmark_schemas(rows, data)
    if hits:
        names = sorted({str(fn.get("name")) for fn in hits})[:10]
        raise ValueError(
            "%s contains BFCL eval function schemas: %s" % (label, names))
    return True


def assert_no_eval_functions(names, data=None):
    """Raise when generated training data names an evaluated BFCL function."""
    given = {str(n) for n in names}
    given |= {sanitize_tool_name(n) for n in given}
    overlap = sorted(given & bfcl_eval_function_names(data))
    if overlap:
        raise ValueError(
            "training data contains BFCL eval function names: %s"
            % overlap[:10])


RUN = 9             # words in a row that only a copy shares


def runs(text):
    """Every run of nine words of a text, as numbers."""
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return {int.from_bytes(hashlib.blake2b(" ".join(words[i:i + RUN]).encode(), digest_size=8).digest(), "big") for i in range(len(words) - RUN + 1)}


@functools.lru_cache(maxsize=1)
def benchmark_runs():
    """The runs of every string in every benchmark file. Kept as numbers only: nothing can be read back."""
    out = set()

    def walk(node):
        if isinstance(node, str):
            out.update(runs(node))
        elif isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                walk(value)
    files = _bfcl_files()
    if not files:
        raise RuntimeError("no benchmark file found: overlap cannot be ruled out")
    for path in files:
        for thing in _iter_objects(path):
            walk(thing)
    return frozenset(out)


def copied(*texts):
    """Does a text share nine words in a row with a benchmark?"""
    return any(not benchmark_runs().isdisjoint(runs(t)) for t in texts)
