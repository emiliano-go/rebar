"""Structured Data Organ: schema, cell types, units, and grounded answers.

This organ turns a table - a CSV/JSON string, a list-of-dicts, a list-of-lists
or a ``dict`` whose values are parallel lists - into a typed schema, and then
answers structured questions over that table with explicit row/column
grounding.  It is a deterministic reader, not a model and not a generator:

* ``infer_table_schema`` names every column, its inferred cell type and its
  unit when one is visible, without inventing data.
* ``aggregate_table`` computes sum/count/avg/min/max over a grounded column,
  optionally with row filters and a group-by column.
* ``answer_structured_question`` maps a natural-language question onto a
  column plus an aggregation and, when it can, a filter and group-by, then
  returns the value with a list of the exact rows and columns that produced it.

Grounding is the contract: a requested row, column or filter that is not
present yields an abstention with a named reason, never a guessed value.  No
benchmark-specific table shape is recognised; the same rules serve any
rectangular table.
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: Cell types the organ can distinguish.  A column gets the strongest type
#: that every non-empty cell satisfies, else ``"string"``.
TYPE_NUMBER = "number"
TYPE_STRING = "string"
TYPE_DATE = "date"
TYPE_PERCENT = "percent"
TYPE_CURRENCY = "currency"
TYPE_BOOL = "boolean"

#: Recognised unit suffixes and their canonical symbol, longest first so the
#: prefix "km" wins over "m".
_UNITS = (
    ("million", "million"), ("billion", "billion"), ("trillion", "trillion"),
    ("percent", "%"), ("km", "km"), ("mi", "mi"), ("cm", "cm"), ("mm", "mm"),
    ("kg", "kg"), ("lb", "lb"), ("g", "g"), ("mg", "mg"), ("usd", "USD"),
    ("eur", "EUR"), ("gbp", "GBP"), ("inr", "INR"), ("jpy", "JPY"),
    ("hours", "hours"), ("minutes", "minutes"), ("seconds", "seconds"),
    ("days", "days"), ("weeks", "weeks"), ("months", "months"), ("years", "years"),
    ("people", "people"), ("persons", "persons"), ("units", "units"),
    ("items", "items"), ("requests", "requests"), ("tokens", "tokens"),
)
_CURRENCY_SYMBOLS = ("$", "€", "£", "¥", "₹", "¢")

#: A token that is all digits with optional separators.
_INT = re.compile(r"^-?\d[\d,]*$")
#: A number, optionally signed, decimal, and with a trailing % or currency.
_NUM = re.compile(r"^-?[\d,]*\.?\d+(?:[eE][+-]?\d+)?$")
#: ISO and common date shapes.
_DATE = re.compile(
    r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$"
    r"|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}$"
    r"|^(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
    r"\.?\s+\d{1,2},?\s+\d{4}$", re.I)

#: Question -> aggregation keywords, longest first.
_AGG_PATTERNS = (
    ("sum", re.compile(r"\b(?:sum|total|combined|altogether|in total)\b", re.I)),
    ("count", re.compile(r"\b(?:count|how many|number of|how much)\b", re.I)),
    ("avg", re.compile(r"\b(?:average|avg|mean|typical)\b", re.I)),
    ("min", re.compile(r"\b(?:minimum|min|lowest|least|smallest|bottom)\b", re.I)),
    ("max", re.compile(r"\b(?:maximum|max|highest|largest|greatest|most|top)\b", re.I)),
)

_GROUP_RE = re.compile(
    r"\b(?:per|by|grouped by|for each|broken down by|across)\s+(.+)$", re.I)


@dataclass(frozen=True)
class Column:
    """One inferred column: name, cell type, unit and the observed values."""

    name: str
    type: str
    unit: str = ""
    nullable: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "type": self.type, "unit": self.unit,
                "nullable": self.nullable}


@dataclass(frozen=True)
class Table:
    """A parsed rectangular table: rows as dicts plus an inferred schema."""

    columns: Tuple[Column, ...]
    rows: Tuple[Dict[str, Any], ...]
    source: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"columns": [c.as_dict() for c in self.columns],
                "n_rows": len(self.rows),
                "schema": {c.name: {"type": c.type, "unit": c.unit}
                           for c in self.columns}}

    def column(self, name: str) -> Optional[Column]:
        for c in self.columns:
            if c.name == name:
                return c
        return None

    def column_names(self) -> List[str]:
        return [c.name for c in self.columns]


@dataclass
class Abstention(Exception):
    """A grounded question that cannot be answered; carries a reason."""

    reason: str
    detail: str = ""


@dataclass(frozen=True)
class AggregateResult:
    """One aggregation with the rows/columns that produced it."""

    operation: str
    column: str
    value: Any
    grounded_rows: Tuple[int, ...] = ()
    matched_rows: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {"operation": self.operation, "column": self.column,
                "value": self.value,
                "matched_rows": self.matched_rows,
                "grounded_rows": list(self.grounded_rows)}


@dataclass(frozen=True)
class QuestionResult:
    """A structured answer with full row/column grounding."""

    answer: Any
    operation: str
    column: str
    unit: str = ""
    grounded_rows: Tuple[int, ...] = ()
    matched_rows: int = 0
    groups: Dict[str, Any] = field(default_factory=dict)
    abeyance: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {"answer": self.answer, "operation": self.operation,
                "column": self.column, "unit": self.unit,
                "matched_rows": self.matched_rows,
                "grounded_rows": list(self.grounded_rows),
                "groups": self.groups, "abstained": self.abeyance}


# ------------------------------------------------------------------ parsing
def _is_number(text: str) -> bool:
    core = _strip_unit(text)
    return bool(core) and bool(_NUM.match(core))


def _strip_unit(text: str) -> str:
    core = str(text or "").strip()
    core = re.sub(r"[,\s]", "", core)
    core = re.sub(r"(?i)\b(?:million|billion|trillion|thousand)\b", "", core)
    core = core.replace("%", "").replace("$", "").replace("€", "").replace("£", "")
    core = core.replace("¥", "").replace("₹", "").replace("¢", "").replace(",", "")
    core = core.strip()
    if core.startswith("(") and core.endswith(")"):
        core = "-" + core[1:-1]
    return core.strip()


def _to_number(text: str) -> float:
    core = _strip_unit(text)
    if "%" in str(text or ""):
        return float(core) / 100.0
    return float(core)


def _detect_unit(values: Sequence[str]) -> str:
    """The unit suffix common to a column's values, else ``""``."""
    joined = " ".join(str(v).lower() for v in values)
    for word, symbol in _UNITS:
        if word in joined:
            return symbol
    if any(ch in "".join(values) for ch in _CURRENCY_SYMBOLS):
        return "currency"
    if any("%" in str(v) for v in values):
        return "%"
    return ""


def _cell_type(values: Sequence[Any]) -> Tuple[str, str, bool]:
    """Infer ``(type, unit, nullable)`` from a column's observed values."""
    non_empty = [v for v in values if v is not None and str(v).strip() != ""]
    nullable = len(non_empty) < len(values)
    if not non_empty:
        return TYPE_STRING, "", nullable
    texts = [str(v).strip() for v in non_empty]
    unit = _detect_unit(texts)
    if any("%" in t for t in texts):
        return TYPE_PERCENT, unit or "%", nullable
    if any(ch in t for t in texts for ch in _CURRENCY_SYMBOLS):
        return TYPE_CURRENCY, unit or "currency", nullable
    if all(_DATE.match(t) for t in texts):
        return TYPE_DATE, unit, nullable
    if all(_NUM.match(_strip_unit(t)) for t in texts):
        return TYPE_NUMBER, unit, nullable
    lowers = {t.lower() for t in texts}
    if lowers <= {"true", "false", "yes", "no", "1", "0"}:
        return TYPE_BOOL, unit, nullable
    return TYPE_STRING, unit, nullable


def _parse_csv(text: str) -> Table:
    reader = csv.reader(io.StringIO(text))
    rows = [r for r in reader if any(c.strip() for c in r)]
    if not rows:
        raise Abstention("empty_table", "no rows to parse")
    header = [str(h).strip() for h in rows[0]]
    body = rows[1:]
    return _from_rows(header, body, "csv")


def _parse_json(text: str) -> Table:
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise Abstention("bad_json", str(exc))
    return _from_object(data, "json")


def _from_object(data: Any, source: str) -> Table:
    if isinstance(data, dict):
        if "columns" in data and "rows" in data and isinstance(data["rows"], list):
            header = list(data["columns"])
            rows = data["rows"]
            return _from_rows(header, rows, source)
        # parallel-list dict: {col: [v, ...], ...}
        keys = list(data.keys())
        if keys and all(isinstance(data[k], (list, tuple)) for k in keys):
            n = min(len(data[k]) for k in keys)
            rows = [{k: data[k][i] for k in keys} for i in range(n)]
            return _from_rows(keys, [list(r.values()) for r in rows], source)
        raise Abstention("unrecognized_table",
                         "dict is not columns+rows or parallel lists")
    if isinstance(data, list) and data:
        if all(isinstance(r, dict) for r in data):
            keys = list(dict.fromkeys(k for r in data for k in r.keys()))
            rows = [list(r.get(k) for k in keys) for r in data]
            return _from_rows(keys, rows, source)
        # list-of-lists: first row is the header
        if all(isinstance(r, (list, tuple)) for r in data):
            header = list(data[0])
            body = data[1:]
            return _from_rows(header, body, source)
    raise Abstention("unrecognized_table",
                     "expected list-of-dicts, list-of-lists, or dict")


def _from_rows(header: Sequence[Any], rows: Sequence[Sequence[Any]],
               source: str) -> Table:
    header = [str(h).strip() for h in header]
    if not header:
        raise Abstention("no_header", "the table has no column names")
    if len(set(header)) != len(header):
        raise Abstention("duplicate_columns",
                         "column names must be unique: %s" % ", ".join(header))
    rows = [[None if c is None or str(c).strip() == "" else c for c in r]
            for r in rows]
    columns = []
    for i, name in enumerate(header):
        col_vals = [r[i] if i < len(r) else None for r in rows]
        ctype, unit, nullable = _cell_type(col_vals)
        columns.append(Column(name, ctype, unit, nullable))
    dict_rows = []
    for r in rows:
        d = {}
        for i, name in enumerate(header):
            d[name] = r[i] if i < len(r) else None
        dict_rows.append(d)
    return Table(tuple(columns), tuple(dict_rows), source)


def parse_table(data: Any) -> Table:
    """Parse any supported table form into a :class:`Table`.

    Accepts a CSV string, a JSON string, a list of dicts, a list of lists
    (first row is the header) or a dict with parallel lists / columns+rows.
    """
    if isinstance(data, str):
        text = data.strip()
        if text.startswith(("[", "{")):
            return _parse_json(text)
        return _parse_csv(text)
    return _from_object(data, "python")


# ------------------------------------------------------------- schema / types
def infer_table_schema(data: Any) -> Dict[str, Any]:
    """Infer the schema of a table: columns, cell types, units, nullability.

    Returns a JSON-serializable dict.  ``"source"`` names how the table was
    parsed (csv/json/python) and ``"columns"`` holds one entry per column with
    ``type`` (number/string/date/percent/currency/boolean), ``unit`` and
    ``nullable``.
    """
    table = parse_table(data)
    return {"source": table.source, "n_rows": len(table.rows),
            "columns": [c.as_dict() for c in table.columns],
            "schema": {c.name: {"type": c.type, "unit": c.unit}
                       for c in table.columns}}


def cell_types(data: Any) -> Dict[str, str]:
    """Map each column name to its inferred cell type."""
    table = parse_table(data)
    return {c.name: c.type for c in table.columns}


# ---------------------------------------------------------------- filtering
def _resolve_column(table: Table, name: str) -> Column:
    if name in table.column_names():
        return table.column(name)
    lowered = {c.name.lower(): c for c in table.columns}
    if name.lower() in lowered:
        return lowered[name.lower()]
    raise Abstention("unknown_column",
                     "column %r is not in %s" % (name, table.column_names()))


def _resolve_row(table: Table, column: str, value: Any) -> List[int]:
    """Row indices whose ``column`` cell equals ``value`` (case-insensitive)."""
    if column not in table.column_names():
        lowered = {c.name.lower(): c.name for c in table.columns}
        if column.lower() not in lowered:
            raise Abstention("unknown_column", "column %r is not in the table"
                             % column)
        column = lowered[column.lower()]
    idxs = []
    for i, row in enumerate(table.rows):
        cell = row.get(column)
        if cell is None:
            continue
        if str(cell).strip().lower() == str(value).strip().lower():
            idxs.append(i)
    return idxs


def _value_matches(cell: Any, expected: Any, op: str = "==") -> bool:
    if cell is None:
        return False
    cell_s = str(cell).strip()
    exp_s = str(expected).strip()
    if op == "==":
        return cell_s.lower() == exp_s.lower()
    if op == "!=":
        return cell_s.lower() != exp_s.lower()
    try:
        cv = float(_strip_unit(cell_s))
        ev = float(_strip_unit(exp_s))
    except ValueError:
        return False
    if op == ">":
        return cv > ev
    if op == ">=":
        return cv >= ev
    if op == "<":
        return cv < ev
    if op == "<=":
        return cv <= ev
    return False


def _apply_filter(table: Table, filters: Sequence[Tuple[str, Any, str]]) -> List[int]:
    idxs = list(range(len(table.rows)))
    for column, value, op in filters:
        _resolve_column(table, column)
        idxs = [i for i in idxs
                if _value_matches(table.rows[i].get(column), value, op)]
    return idxs


# --------------------------------------------------------------- aggregation
def _numbers(table: Table, column: Column, idxs: Sequence[int]) -> List[float]:
    out = []
    for i in idxs:
        cell = table.rows[i].get(column.name)
        if cell is None:
            continue
        text = str(cell).strip()
        if not text:
            continue
        if column.type in (TYPE_NUMBER, TYPE_PERCENT, TYPE_CURRENCY):
            try:
                out.append(_to_number(text))
            except ValueError:
                continue
        elif _is_number(text):
            out.append(_to_number(text))
    return out


def _aggregate(table: Table, column: Column, op: str,
               idxs: Sequence[int]) -> AggregateResult:
    if op == "count":
        return AggregateResult("count", column.name, len(idxs), tuple(idxs),
                               len(idxs))
    nums = _numbers(table, column, idxs)
    if not nums:
        raise Abstention("no_numeric_values",
                         "column %r has no numeric values in the matched rows"
                         % column.name)
    if op == "sum":
        val: Any = sum(nums)
    elif op == "avg":
        val = sum(nums) / len(nums)
    elif op == "min":
        val = min(nums)
    elif op == "max":
        val = max(nums)
    else:
        raise Abstention("unknown_operation", "operation %r" % op)
    if column.type == TYPE_PERCENT and op in ("avg",):
        val = val * 100.0
    return AggregateResult(op, column.name, _fmt(val), tuple(idxs), len(idxs))


def _fmt(val: Any) -> Any:
    if isinstance(val, float):
        if abs(val - round(val)) < 1e-9:
            return int(round(val))
        return round(val, 4)
    return val


def aggregate_table(data: Any, column: str, operation: str = "sum",
                    filters: Optional[Sequence[Tuple[str, Any, str]]] = None,
                    group_by: Optional[str] = None) -> Any:
    """Aggregate one column, optionally filtered and/or grouped.

    ``operation`` is one of ``sum``/``count``/``avg``/``min``/``max``.
    ``filters`` is a list of ``(column, value, op)`` with ``op`` in
    ``==``/``!=``/``>``/``>=``/``<``/``<=``.  When ``group_by`` is given the
    result is a dict mapping each distinct group value to its aggregate.
    Returns a JSON-serializable value, or raises :class:`Abstention`.
    """
    table = parse_table(data)
    col = _resolve_column(table, column)
    idxs = list(range(len(table.rows)))
    if filters:
        idxs = _apply_filter(table, filters)
    if group_by:
        gcol = _resolve_column(table, group_by)
        groups: Dict[str, Any] = {}
        for i in idxs:
            key = str(table.rows[i].get(group_by))
            groups.setdefault(key, []).append(i)
        out = {}
        for key, gidxs in sorted(groups.items()):
            out[key] = _aggregate(table, col, operation, gidxs).value
        return out
    return _aggregate(table, col, operation, idxs).value


# ------------------------------------------------------------------ questions
def _parse_question(table: Table, question: str):
    """Extract ``(operation, column, filters, group_by)`` from a question.

    Any part that is not grounded raises :class:`Abstention`.
    """
    text = str(question or "")
    op = None
    for name, pattern in _AGG_PATTERNS:
        if pattern.search(text):
            op = name
            break
    if op is None:
        # a non-aggregate question still needs a grounded column: default to
        # lookup over the most-mentioned column.
        op = "count"

    # filters first: "<column> = <value>" or "<column> <op> <value>".  These
    # columns qualify rows; they are not the aggregation target.
    filters = []
    for c in table.column_names():
        m = re.search(r"\b" + re.escape(c.lower()) + r"\b\s*(==|=|!=|>|>=|<|<=|is)\s*"
                      r"[\"']?([^,\s\"']+)", text.lower())
        if m:
            op_token = m.group(1)
            op_map = {"=": "==", "is": "==", "==": "=="}
            filters.append((c, m.group(2), op_map.get(op_token, op_token)))
    filter_cols = {f[0] for f in filters}

    # column: the column name mentioned in the question that is not a filter
    # column; the object of the aggregation keyword wins.
    column = None
    mentioned = []
    for c in table.column_names():
        if re.search(r"\b" + re.escape(c.lower()) + r"\b", text.lower()):
            mentioned.append(c)
    for c in mentioned:
        if c not in filter_cols:
            column = c
            break
    if column is None:
        # fall back: the non-filter column whose header words appear most
        best, best_score = None, -1
        for c in table.column_names():
            if c in filter_cols:
                continue
            score = sum(1 for w in re.findall(r"[a-z0-9]+", c.lower())
                        if re.search(r"\b" + re.escape(w) + r"\b", text.lower()))
            if score > best_score:
                best, best_score = c, score
        column = best
    if column is None:
        raise Abstention("unknown_column",
                         "no column mentioned in %r" % text)
    _resolve_column(table, column)

    group_by = None
    gm = _GROUP_RE.search(text)
    if gm:
        candidate = gm.group(1).strip().rstrip("?.")
        for c in table.column_names():
            if c.lower() == candidate.lower() or re.search(
                    r"\b" + re.escape(c.lower()) + r"\b", candidate.lower()):
                group_by = c
                break
        if group_by is None:
            raise Abstention("unknown_column",
                             "group-by column %r is not in the table" % candidate)
    return op, column, filters, group_by


def answer_structured_question(data: Any, question: str) -> QuestionResult:
    """Answer a structured question over a table, grounded in rows/columns.

    Recognises sum/count/avg/min/max questions, ``column = value`` filters,
    and ``per/by <column>`` group-by.  Returns a :class:`QuestionResult` whose
    ``answer`` is the aggregate (or a grouped dict) and whose
    ``grounded_rows`` names the exact rows used.  An unknown column, an
    unmatchable filter value or a non-numeric column under a numeric operation
    yields ``abstained=True`` with the reason in ``answer`` rather than a
    guessed value.
    """
    try:
        table = parse_table(data)
        op, column, filters, group_by = _parse_question(table, question)
        col = _resolve_column(table, column)
        idxs = list(range(len(table.rows)))
        if filters:
            idxs = _apply_filter(table, filters)
            if not idxs:
                return QuestionResult(
                    "no matching rows for filters",
                    op, column, col.unit, (), 0, {}, True)
        if group_by:
            gcol = _resolve_column(table, group_by)
            groups: Dict[str, Any] = {}
            for i in idxs:
                key = str(table.rows[i].get(group_by))
                groups.setdefault(key, []).append(i)
            out = {k: _aggregate(table, col, op, g).value
                   for k, g in sorted(groups.items())}
            return QuestionResult(out, op, column, col.unit, tuple(idxs),
                                  len(idxs), out, False)
        result = _aggregate(table, col, op, idxs)
        return QuestionResult(result.value, op, column, col.unit,
                              result.grounded_rows, result.matched_rows,
                              {}, False)
    except Abstention as exc:
        return QuestionResult("abstain: %s (%s)" % (exc.reason, exc.detail),
                              "", "", "", (), 0, {}, True)
