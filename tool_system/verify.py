"""Recompute a figure from the rows it names, without trusting the answer.

REBAR states totals, counts, extremes and breakdowns, and every one of them
rests on rows the answer also carries. This module repeats the arithmetic on
those rows and says whether the stated figure is the one they produce.

It shares no code with the code that produced the answer on purpose: the
arithmetic is written out again below, short enough to read in one sitting, so
that the two agreeing is evidence rather than a tautology. A receipt this module
cannot repeat is reported as unverified, never as fine.

A receipt is a dict:

    {"shape": "sum" | "count" | "min" | "max" | "group",
     "field": "amount",          # the column the figure is about
     "rows": [ ...records... ],  # what the figure rests on
     "claimed": <number> | <list of groups>}

Nothing here opens a store, reads a file or asks the model anything.
"""
import json
import math

MONEY_TOLERANCE = 0.005
SHAPES = ("sum", "count", "min", "max", "group")


def _fail(reason, shape=None):
    return {"ok": False, "checked": False, "shape": shape, "detail": reason}


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rows_or_none(receipt):
    rows = receipt.get("rows")
    if not isinstance(rows, list):
        return None, _fail("no rows to recompute from; a figure without its "
                           "rows is a claim, not evidence",
                           receipt.get("shape"))
    seen_ids, seen_rows = set(), set()
    for row in rows:
        if not isinstance(row, dict):
            return None, _fail("a row is not a record", receipt.get("shape"))
        marker = json.dumps(row, sort_keys=True, default=str)
        if marker in seen_rows:
            return None, _fail("the same row is listed twice; a duplicated row "
                               "inflates every figure over the list",
                               receipt.get("shape"))
        seen_rows.add(marker)
        if "id" in row:
            row_id = str(row.get("id"))
            if row_id in seen_ids:
                return None, _fail("two rows share the id %r; row identity is "
                                   "ambiguous" % row_id, receipt.get("shape"))
            seen_ids.add(row_id)
    return rows, None


def _verify_one_figure(shape, rows, field, claimed):
    """sum, count, min and max: one figure over the rows."""
    if shape == "count":
        got = len(rows)
    else:
        if not field:
            return _fail("%s needs the field it is about, and the receipt names "
                         "none" % shape, shape)
        values = [_number(r.get(field)) for r in rows]
        if any(v is None for v in values):
            return _fail("some rows have no number in %r, so the figure "
                         "would rest on a subset" % field, shape)
        numbers = values
        if not numbers:
            return _fail("no row has a number in %r, so the figure rests on "
                         "nothing" % field, shape)
        if shape == "sum":
            got = round(sum(numbers), 2)
        elif shape == "min":
            got = round(min(numbers), 2)
        else:
            got = round(max(numbers), 2)
    want = _number(claimed)
    if want is None:
        return _fail("the stated figure is not a number", shape)
    if abs(got - want) > MONEY_TOLERANCE:
        return {"ok": False, "checked": True, "shape": shape,
                "claimed": want, "recomputed": got,
                "detail": "the rows produce %s, the answer stated %s"
                          % (got, want)}
    return {"ok": True, "checked": True, "shape": shape, "claimed": want,
            "recomputed": got, "rows": len(rows)}


def _verify_breakdown(receipt, rows):
    """A breakdown: every stated group must be what its rows give."""
    by = str(receipt.get("groupBy") or "")
    money = receipt.get("moneyField")
    claimed = receipt.get("claimed")
    if not by:
        return _fail("a breakdown must name the field it groups by", "group")
    if not isinstance(claimed, list) or not claimed:
        return _fail("a breakdown must state its groups", "group")
    tally = {}
    for row in rows:
        key = str(row.get(by) or "").strip() or "(empty)"
        cell = tally.setdefault(key, {"count": 0, "sum": 0.0})
        cell["count"] += 1
        if money:
            n = _number(row.get(money))
            if n is None:
                return _fail("group %r has a row with no number in %r, so its "
                             "sum would silently drop that row"
                             % (key, money), "group")
            cell["sum"] += n
    _claimed_keys = []
    for group in claimed:
        if isinstance(group, dict):
            _claimed_keys.append(str(group.get("key") or ""))
    _duplicates = sorted({key for key in _claimed_keys
                          if _claimed_keys.count(key) > 1})
    if _duplicates:
        return _fail("the answer states group(s) %s more than once"
                     % ", ".join(_duplicates), "group")
    _omitted = sorted(set(tally) - set(_claimed_keys))
    if _omitted:
        return _fail("the answer omits group(s) %s the rows contain"
                     % ", ".join(_omitted), "group")
    for group in claimed:
        if not isinstance(group, dict):
            return _fail("a stated group is not a group", "group")
        key = str(group.get("key") or "")
        got = tally.get(key)
        if got is None:
            return _fail("the answer states a group %r that no row supports"
                         % key, "group")
        stated_count = _number(group.get("count"))
        if stated_count is None or stated_count != got["count"]:
            return _fail("group %r states %s records and the rows give %d"
                         % (key, group.get("count"), got["count"]), "group")
        if money:
            stated = _number(group.get("sum"))
            want = round(got["sum"], 2)
            if stated is None or abs(stated - want) > MONEY_TOLERANCE:
                return _fail("group %r states %s and its rows give %s"
                             % (key, stated, want), "group")
    return {"ok": True, "checked": True, "shape": "group",
            "groups": len(claimed), "rows": len(rows),
            "detail": "%d stated group(s) match the rows" % len(claimed)}


def verify(receipt):
    """Whether the stated figure is the one its own rows produce."""
    if not isinstance(receipt, dict):
        return _fail("a receipt must be an object")
    shape = str(receipt.get("shape") or "")
    if shape not in SHAPES:
        return _fail("unknown shape %r: a claim this module cannot repeat is "
                     "not verified" % shape, shape)
    rows, problem = _rows_or_none(receipt)
    if problem is not None:
        return problem
    if shape == "group":
        out = _verify_breakdown(receipt, rows)
    else:
        out = _verify_one_figure(shape, rows, receipt.get("field"),
                                 receipt.get("claimed"))
    stated_record = receipt.get("record")
    if out.get("ok") and isinstance(stated_record, dict):
        # a named record must be one of the rows, so the extreme cannot point
        # at a record the figure was not taken from
        if stated_record not in rows:
            return {"ok": False, "checked": True, "shape": shape,
                    "detail": "the answer names a record that is not among the "
                              "rows its figure rests on"}
    return out
