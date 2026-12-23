"""Programmatic augmentation of clean Savant/open planner rows.

Three families, all built only from rows that already passed the BFCL
identity firewall (``training.eval_guard`` is applied by the loader that
produces the input rows; this module never reads BFCL):

1. **Binding variants** - rewrite one argument mention in the query into a
   different surface form (number words, magnitudes, percent, date spellings,
   boolean/enum synonyms, list joins) while keeping the canonical gold value.
   A variant is kept only when the deterministic normaliser maps it back to
   the original gold, so the augmented row is self-consistent by construction.
2. **Selection variants** - append near-duplicate sibling tools (renamed and
   re-described clones of the offered tools) so the selector must separate
   confusable schemas, with the menu capped at eight tools.
3. **Multi-call and no-call rows** - combine two independent single-call rows
   into one request with two calls, and expand irrelevance rows into menus
   that share no content word with the query.

Everything is written as jsonl in the same ``{"query", "functions", "calls"}``
shape the planner trainer reads.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from model.function_planner import (
    _params_of,
    coerce_value,
    locate_value_span,
    parse_date_span,
    values_equal,
)

_STOP = {
    "a", "an", "the", "of", "to", "for", "in", "on", "at", "by", "with",
    "and", "or", "is", "are", "be", "this", "that", "it", "my", "me", "i",
    "please", "can", "you", "want", "need", "would", "like", "from", "as",
    "some", "any", "all", "what", "which", "how", "do", "does", "should",
}

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven",
         "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
         "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety"]


def int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ((" " + _ONES[n % 10]) if n % 10 else "")
    if n < 1000:
        rest = n % 100
        return (_ONES[n // 100] + " hundred"
                + ((" and " + int_to_words(rest)) if rest else ""))
    for div, word in ((10 ** 12, "trillion"), (10 ** 9, "billion"),
                      (10 ** 6, "million"), (1000, "thousand")):
        if n >= div:
            rest = n % div
            return (int_to_words(n // div) + " " + word
                    + ((" " + int_to_words(rest)) if rest else ""))
    return str(n)


def number_to_words(value: Any) -> list[str]:
    out = []
    if isinstance(value, bool):
        return out
    if isinstance(value, int) or (isinstance(value, float)
                                  and float(value).is_integer()):
        n = int(value)
        if 0 <= n <= 10 ** 12:
            out.append(int_to_words(n))
    elif isinstance(value, float):
        whole = int(value)
        frac = ("%g" % value).split(".")[1] if "." in ("%g" % value) else ""
        words = int_to_words(abs(whole)) + " point " + " ".join(
            _ONES[int(d)] for d in frac)
        out.append(("minus " if value < 0 else "") + words)
    return out


def magnitude_form(value: Any) -> list[str]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return []
    n = float(value)
    for div, word in ((10 ** 9, "billion"), (10 ** 6, "million"),
                      (1000, "thousand")):
        if abs(n) >= div:
            scaled = n / div
            text = ("%d" % scaled) if float(scaled).is_integer() else (
                "%g" % scaled)
            return [text + " " + word]
    return []


def comma_form(value: Any) -> list[str]:
    if isinstance(value, bool) or not isinstance(value, int):
        return []
    if abs(value) >= 1000:
        return ["{:,}".format(value)]
    return []


def date_forms(value: Any) -> list[str]:
    if not isinstance(value, str):
        return []
    parsed = parse_date_span(value)
    if not parsed:
        return []
    y, m, d = parsed
    month = ["January", "February", "March", "April", "May", "June", "July",
             "August", "September", "October", "November", "December"][m - 1]
    short = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
             "Oct", "Nov", "Dec"][m - 1]
    return ["%s %d, %d" % (month, d, y), "%d %s %d" % (d, month, y),
            "%s %d %d" % (short, d, y)]


def bool_forms(value: Any) -> list[str]:
    if not isinstance(value, bool):
        return []
    return (["yes", "of course", "definitely"] if value
            else ["no", "nope", "not at all"])


_ENUM_SYNONYMS = {
    "large": ["big"], "small": ["tiny"], "medium": ["mid"], "none": ["no"],
    "any": ["whatever"], "all": ["everything"], "true": ["yes"],
    "false": ["no"], "high": ["maximum"], "low": ["minimum"],
    "ascending": ["increasing"], "descending": ["decreasing"],
    "checked_bag": ["checked bag"], "carry_on": ["carry on"],
    "celsius": ["metric"], "fahrenheit": ["imperial"],
}


def enum_forms(value: Any) -> list[str]:
    if not isinstance(value, str):
        return []
    out = [value.replace("_", " "), value.replace("-", " ")]
    out.extend(_ENUM_SYNONYMS.get(value.strip().lower(), []))
    return [v for v in dict.fromkeys(out) if v and v != value]


def list_forms(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return []
    items = [str(x) for x in value]
    return [" and ".join(items), "; ".join(items)]


_ORDINALS = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
             6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth",
             10: "tenth"}


def colloquial_forms(value: Any) -> list[str]:
    if isinstance(value, bool) or not isinstance(value, int):
        return []
    out = []
    if value == 2:
        out.append("a couple")
    if value == 6:
        out.append("half a dozen")
    if value == 12:
        out.append("a dozen")
    if value in _ORDINALS:
        out.append("%dth" % value if value not in (1, 2, 3)
                   else {1: "1st", 2: "2nd", 3: "3rd"}[value])
    return out


def quote_forms(value: Any) -> list[str]:
    if not isinstance(value, str) or not value:
        return []
    return ["'%s'" % value, '"%s"' % value]


def percent_forms(value: Any, decl: dict) -> list[str]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return []
    if not (0 < abs(float(value)) < 1):
        return []
    pct = float(value) * 100
    text = ("%d" % pct) if float(pct).is_integer() else ("%g" % pct)
    return [text + "%"]


def surface_variants(value: Any, decl: Any) -> list[str]:
    """Alternative mentions of ``value`` (filtered by the normaliser later)."""
    decl = decl if isinstance(decl, dict) else {}
    out = []
    out.extend(number_to_words(value))
    out.extend(magnitude_form(value))
    out.extend(comma_form(value))
    out.extend(colloquial_forms(value))
    out.extend(date_forms(value))
    out.extend(bool_forms(value))
    out.extend(enum_forms(value))
    out.extend(list_forms(value))
    out.extend(quote_forms(value))
    out.extend(percent_forms(value, decl))
    return list(dict.fromkeys(v for v in out if v))


def _decl_for(fn: dict, arg: str) -> dict:
    props, _req = _params_of(fn)
    decl = props.get(arg)
    return decl if isinstance(decl, dict) else {}


def _consistent(variant_text: str, decl: dict, gold: Any,
                context: str = "") -> bool:
    """The normaliser must map the variant back to the canonical gold."""
    got = coerce_value(variant_text, decl, context=context)
    if got is None:
        return False
    return values_equal(got, gold, decl)


def _replace(query: str, span: tuple[int, int], replacement: str) -> str:
    return query[:span[0]] + replacement + query[span[1]:]


def _hinted_decl(decl: dict, gold: Any) -> dict:
    """Decl with the type hint the normaliser needs to recover ``gold``."""
    from model.function_planner import TYPE_FAMILIES, type_family

    fam = TYPE_FAMILIES[type_family(decl)]
    extra = []
    if fam in ("number", "integer") and isinstance(gold, (int, float)) \
            and not isinstance(gold, bool) and 0 < abs(float(gold)) < 1:
        extra.append("percentage ratio")
    if isinstance(gold, str) and parse_date_span(gold):
        extra.append("date")
    if not extra:
        return decl
    desc = (str(decl.get("description") or "") + " " + " ".join(extra)).strip()
    return {**decl, "description": desc}


def _row_with_decl(row: dict, tool_name: str, arg: str, decl: dict) -> dict:
    funcs = []
    for fn in row["functions"]:
        if str(fn.get("name")) == str(tool_name):
            fn = dict(fn)
            params = dict(fn.get("parameters") or {})
            props = dict(params.get("properties") or {})
            props[arg] = decl
            params["properties"] = props
            fn["parameters"] = params
        funcs.append(fn)
    return {**row, "functions": funcs}


def augment_binding_row(
    row: dict,
    rng: random.Random,
    max_per_row: int = 3,
) -> list[dict]:
    """Variants with one argument mention rewritten, canonical gold kept."""
    variants: list[dict] = []
    used_spans: set[tuple[int, int]] = set()
    for call in row.get("calls") or []:
        fn = next((f for f in row["functions"]
                   if str(f.get("name")) == str(call.get("name"))), None)
        if fn is None:
            continue
        for arg, gold in (call.get("args") or {}).items():
            if gold is None:
                continue
            decl = _decl_for(fn, arg)
            hinted = _hinted_decl(decl, gold)
            span = locate_value_span(row["query"], gold)
            if span is None or span in used_spans:
                continue
            for text in surface_variants(gold, hinted):
                new_query = _replace(row["query"], span, text)
                if not _consistent(text, hinted, gold, context=new_query):
                    continue
                used_spans.add(span)
                base = (_row_with_decl(row, call["name"], arg, hinted)
                        if hinted is not decl else row)
                variants.append({
                    **base,
                    "query": new_query,
                    "calls": row["calls"],
                    "augment": "binding",
                })
                break
            if len(variants) >= max_per_row:
                return variants
    return variants


_SIBLING_PREFIX = ("get_", "fetch_", "retrieve_", "lookup_", "find_")
_SIBLING_SUFFIX = ("_info", "_data", "_detail", "_v2", "_legacy")


def sibling_tool(fn: dict, taken: set[str], rng: random.Random) -> dict | None:
    """A renamed, re-described clone that competes with ``fn``."""
    name = str(fn.get("name") or "")
    if not name:
        return None
    head, _, tail = name.rpartition(".")
    candidates = []
    if not head:
        candidates.extend(p + name for p in _SIBLING_PREFIX)
    candidates.extend((head + "." if head else "") + tail + s
                      for s in _SIBLING_SUFFIX)
    candidates.extend(name + "_" + w for w in ("alt", "backup", "old"))
    rng.shuffle(candidates)
    new_name = next((c for c in candidates if c not in taken), None)
    if new_name is None:
        return None
    desc = str(fn.get("description") or "")
    clone = dict(fn)
    clone["name"] = new_name
    clone["description"] = rng.choice([
        desc, "Alternative implementation. " + desc, desc + " (legacy)",
    ])
    return clone


def augment_selection_row(
    row: dict,
    rng: random.Random,
    max_tools: int = 8,
    max_per_row: int = 2,
) -> list[dict]:
    """Variants with near-duplicate sibling tools added to the menu."""
    out = []
    base = list(row["functions"])
    if not base:
        return out
    for _ in range(max_per_row):
        funcs = list(base)
        taken = {str(f.get("name")) for f in funcs}
        want = rng.randint(1, max(1, min(3, max_tools - len(funcs))))
        for _k in range(want):
            src = rng.choice(base)
            sib = sibling_tool(src, taken, rng)
            if sib is None:
                continue
            funcs.append(sib)
            taken.add(str(sib["name"]))
            if len(funcs) >= max_tools:
                break
        if len(funcs) == len(base):
            continue
        rng.shuffle(funcs)
        out.append({**row, "functions": funcs, "augment": "selection"})
    return out


def combine_rows(a: dict, b: dict, rng: random.Random,
                 max_tools: int = 8, max_calls: int = 4) -> dict | None:
    """Two independent single-call rows -> one two-call request."""
    if len(a.get("calls") or []) != 1 or len(b.get("calls") or []) != 1:
        return None
    funcs = list(a["functions"])
    names = {str(f.get("name")) for f in funcs}
    for f in b["functions"]:
        if str(f.get("name")) not in names:
            funcs.append(f)
            names.add(str(f.get("name")))
    if len(funcs) > max_tools or len(a["functions"]) + len(b["functions"]) > max_tools + 2:
        return None
    calls = (a["calls"] + b["calls"])[:max_calls]
    if len(calls) < 2:
        return None
    query = "%s Also, %s" % (a["query"].rstrip(), b["query"].lstrip())
    return {"query": query, "functions": funcs, "calls": calls,
            "augment": "multicall"}


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9_]+", (text or "").lower())
            if w not in _STOP and len(w) > 2}


def _tool_words(fn: dict) -> set[str]:
    text = str(fn.get("name") or "") + " " + str(fn.get("description") or "")
    props, _ = _params_of(fn)
    text += " " + " ".join(props)
    return _content_words(text)


def augment_no_call_row(
    row: dict,
    pool: Sequence[dict],
    rng: random.Random,
    variants: int = 10,
    max_tools: int = 8,
) -> list[dict]:
    """Menus that share no content word with the query, gold stays empty."""
    qwords = _content_words(row["query"])
    out = []
    for _ in range(variants):
        k = rng.randint(1, max_tools)
        picks = rng.sample(list(pool), min(k, len(pool)))
        if any(qwords & _tool_words(f) for f in picks):
            continue
        out.append({"query": row["query"], "functions": picks, "calls": [],
                    "augment": "nocall"})
    return out


def build_augmented(
    rows: Sequence[dict],
    rng: random.Random,
    binding_per_row: int = 3,
    selection_per_row: int = 2,
    multicall: int = 0,
    no_call: int = 0,
    max_tools: int = 8,
) -> dict[str, list[dict]]:
    """All augmented families for one clean row collection."""
    out = {"binding": [], "selection": [], "multicall": [], "nocall": []}
    for row in rows:
        out["binding"].extend(
            augment_binding_row(row, rng, max_per_row=binding_per_row))
        out["selection"].extend(
            augment_selection_row(row, rng, max_tools=max_tools,
                                  max_per_row=selection_per_row))

    singles = [r for r in rows if len(r.get("calls") or []) == 1]
    rng.shuffle(singles)
    for i in range(0, min(len(singles) - 1, 2 * multicall), 2):
        combined = combine_rows(singles[i], singles[i + 1], rng,
                                max_tools=max_tools)
        if combined is not None:
            out["multicall"].append(combined)
        if len(out["multicall"]) >= multicall:
            break

    pool = []
    seen = set()
    for row in rows:
        for fn in row["functions"]:
            key = str(fn.get("name"))
            if key not in seen:
                seen.add(key)
                pool.append(fn)
    no_call_rows = [r for r in rows if not (r.get("calls") or [])]
    for row in no_call_rows:
        out["nocall"].extend(
            augment_no_call_row(row, pool, rng, variants=10,
                                max_tools=max_tools))
        if len(out["nocall"]) >= no_call:
            break
    out["nocall"] = out["nocall"][:no_call] if no_call else out["nocall"]
    return out


def write_families(
    families: dict[str, list[dict]],
    out_dir: str | Path,
    max_per_file: int = 0,
) -> dict[str, int]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, rows in families.items():
        rows = rows[:max_per_file] if max_per_file else rows
        path = out_dir / ("planner_aug_%s.jsonl" % name)
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps({
                    "query": row["query"],
                    "functions": row["functions"],
                    "calls": row["calls"],
                }, ensure_ascii=False) + "\n")
        counts[name] = len(rows)
    return counts
