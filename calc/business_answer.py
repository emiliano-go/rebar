"""Computing one answer: per-group lines, cohort metrics, and the prose that reports them."""
import business_vocab  # noqa: F401  (bootstrap: path/import setup)
from business_vocab import METRICS, UNITS
from decimal import Decimal, getcontext, ROUND_HALF_UP
import datetime
import re



def _make_line_for(query, base, metric_name, table, start, end,
                   _total_gains, _sums, _baseval, _new_count,
                   _distinct):
    """Build the per-group line function for one answer.

    The body is the original nested ``line_for``; the closure it relied on
    is now this factory's parameters, so the arithmetic is unchanged.
    """
    def line_for(rows, key, prev_rows=None):
        S = _sums(rows)
        g = S["gains"]
        cst = S["spend"] if base == "spend" else S["expenses"]
        sp = S["spend"]
        num = den = val = None
        undef = False

        def _ratio(n, d):
            if d is None:
                return n, None, n, False
            if d == 0:
                return n, d, None, True
            return n, d, (n / d).quantize(Decimal("0.0001"),
                                           rounding=ROUND_HALF_UP), False

        if metric_name == "growth":
            _go = query.get("growth_of") or "revenue"
            cur = _baseval(S, _go)
            prv = _baseval(_sums(prev_rows or []), _go)
            num, den = cur, prv
            val, undef = ((None, True) if den == 0 else
                          (((num - den) / den).quantize(
                              Decimal("0.0001"), rounding=ROUND_HALF_UP), False))
        elif metric_name == "share":
            num, den, val, undef = _ratio(g, _total_gains)
        elif metric_name == "markup":
            num, den, val, undef = _ratio(g - cst, cst)
        elif metric_name == "expratio":
            num, den, val, undef = _ratio(S["expenses"], g)
        elif metric_name == "beroas":
            num, den = g, g - S["expenses"]
            val, undef = (None, True) if den <= 0 else (
                (num / den).quantize(Decimal("0.0001"),
                                     rounding=ROUND_HALF_UP), False)
        elif metric_name == "average":
            num, den, val, undef = _ratio(
                _baseval(S, query.get("avg_of") or "revenue"),
                Decimal(len(rows)))
        elif metric_name == "conversion":
            num, den, val, undef = _ratio(S["conversions"], S["visitors"])
        elif metric_name == "cpl":
            num, den, val, undef = _ratio(sp, S["leads"])
        elif metric_name == "cac":
            num, den, val, undef = _ratio(
                sp, Decimal(_new_count(key if query.get("group") else None)))
        elif metric_name == "active":
            num, den, val, undef = Decimal(len(_distinct(rows))), None, \
                Decimal(len(_distinct(rows))), False
        elif metric_name == "frequency":
            num, den, val, undef = _ratio(
                Decimal(len(rows)), Decimal(len(_distinct(rows))))
        elif metric_name in ("median", "percentile"):
            vals = sorted(row.get("gains", Decimal(0)) for row in rows)
            if not vals:
                num, den, val, undef = Decimal(0), None, None, True
            elif metric_name == "median":
                _m = len(vals) // 2
                val = vals[_m] if len(vals) % 2 else (vals[_m - 1] + vals[_m]) / 2
                num, den, undef = val, None, False
            else:
                _pct = int(query.get("pct") or 90)
                _idx = max(0, -(-_pct * len(vals) // 100) - 1)
                val = vals[min(_idx, len(vals) - 1)]
                num, den, undef = val, None, False
        elif metric_name == "cumulative":
            num, den, val, undef = _baseval(S, query.get("cum_of") or "revenue"), None, None, False
            val = num
        elif metric_name == "gmroi":
            num, den, val, undef = _ratio(g - S["expenses"], S["avg_inventory"])
        elif metric_name == "turnover":
            num, den, val, undef = _ratio(S["expenses"], S["avg_inventory"])
        elif metric_name == "dio":
            num, den, val, undef = _ratio(Decimal(365) * S["avg_inventory"],
                                          S["expenses"])
        elif metric_name == "sellthrough":
            num, den, val, undef = _ratio(S["units"], S["received"])
        elif metric_name == "upt":
            num, den, val, undef = _ratio(S["units"], Decimal(len(rows)))
        elif metric_name == "netprice":
            num, den, val, undef = _ratio(g, S["units"])
        elif metric_name == "winrate":
            _won = _lost = 0
            for _r in rows:
                _v = str(_r.get("status", "")).lower().strip()
                if re.search(r"\b(won|win|converted)\b|closed[- ]won", _v):
                    _won += 1
                elif re.search(r"\b(lost|lose)\b|closed[- ]lost", _v):
                    _lost += 1
            num, den, val, undef = _ratio(Decimal(_won), Decimal(_won + _lost))
        elif metric_name == "nps":
            _sc = [row["score"] for row in rows if "score" in row]
            _prom = sum(1 for s in _sc if s >= 9)
            _det = sum(1 for s in _sc if s <= 6)
            num, den, val, undef = _ratio(Decimal(_prom - _det),
                                          Decimal(len(_sc)))
        elif metric_name == "achievement":
            num, den, val, undef = _ratio(
                _baseval(S, query.get("growth_of") or "revenue"),
                query.get("target") or Decimal(0))
        elif metric_name in ("burn", "runway"):
            _net = S["expenses"] - g
            if start is not None and end is not None:
                _days = (end - start).days + 1
            elif table["rows"]:
                _days = (max(r["date"] for r in table["rows"])
                         - min(r["date"] for r in table["rows"])).days + 1
            else:
                _days = 1
            _monthly = _net * Decimal("30.4375") / Decimal(_days)
            if metric_name == "burn":
                num, den, val, undef = _monthly, None, _monthly, False
            elif _monthly <= 0:
                num, den, val, undef = query.get("cash") or Decimal(0), _monthly, None, True
            else:
                num, den, val, undef = _ratio(query.get("cash") or Decimal(0),
                                              _monthly)
        else:
            # standard catalogue split
            if metric_name == "roi":
                num, den = g - cst, cst
            elif metric_name == "margin":
                num, den = g - cst, g
            elif metric_name == "profit":
                num, den = g - cst, None
            elif metric_name == "revenue":
                num, den = g, None
            elif metric_name == "expenses":
                num, den = cst, None
            elif metric_name == "roas":
                num, den = g, sp
            else:
                raise KeyError(metric_name)
            if den is None:
                val, undef = num, False
            elif den == 0:
                val, undef = None, True
            else:
                val = (num / den).quantize(Decimal("0.0001"),
                                            rounding=ROUND_HALF_UP)
                undef = False
        return {"group": key, "gains": g, "cost": cst, "spend": sp,
                "numerator": num, "denominator": den,
                "value": val, "undefined": undef, "rows": len(rows)}

    return line_for


def answer(table, query):
    """The rows the window holds, one value per group, and the definition."""
    start, end = query.get("start"), query.get("end")
    base = query["cost_base"]
    metric_name = query["metric"]
    metric = METRICS[metric_name]
    _flt = query.get("filter")

    def _filtered(rows):
        if not _flt:
            return rows
        return [r for r in rows
                if str(r["groups"].get(_flt["role"], "")).strip().lower()
                == _flt["value"].lower()]

    held = _filtered([row for row in table["rows"]
                      if (start is None or row["date"] >= start)
                      and (end is None or row["date"] <= end)])
    _COHORT = ("churn", "retention", "revchurn", "grr", "nrr", "ltv",
               "payback", "ltv_cac")
    prev_held = []
    if (metric_name == "growth" or metric_name in _COHORT) \
            and start is not None and end is not None:
        _span = (end - start).days + 1
        _pend = start - datetime.timedelta(days=1)
        _pstart = _pend - datetime.timedelta(days=_span - 1)
        prev_held = _filtered(
            [row for row in table["rows"] if _pstart <= row["date"] <= _pend])

    def _sums(bucket):
        out = {}
        for role in ("gains", "expenses", "spend", "visitors", "conversions",
                     "leads", "units", "received", "inventory"):
            out[role] = sum((row.get(role, Decimal(0)) for row in bucket),
                            Decimal(0))
        _inv = [row["inventory"] for row in bucket if "inventory" in row]
        out["avg_inventory"] = (sum(_inv, Decimal(0)) / len(_inv)
                               if _inv else Decimal(0))
        out["rows"] = len(bucket)
        return out

    def _baseval(S, which):
        if which == "profit":
            return S["gains"] - (S["spend"] if base == "spend" else S["expenses"])
        if which == "expenses":
            return S["spend"] if base == "spend" else S["expenses"]
        return S["gains"]

    _total_gains = sum((row.get("gains", Decimal(0)) for row in held),
                       Decimal(0))
    _idrole = query.get("identity")

    def _distinct(bucket):
        return {str(r["groups"].get(_idrole, "")).strip() for r in bucket
                if str(r["groups"].get(_idrole, "")).strip()}

    _first_seen = {}
    if metric_name in ("cac", "ltv_cac", "payback") and _idrole:
        for _r in table["rows"]:
            _v = str(_r["groups"].get(_idrole, "")).strip()
            if _v and (_v not in _first_seen or _r["date"] < _first_seen[_v]):
                _first_seen[_v] = _r["date"]

    def _new_count(key=None):
        n = 0
        for _v, _d in _first_seen.items():
            if start is not None and not (start <= _d <= end):
                continue
            if key is not None and _v != key:
                continue
            n += 1
        return n

    def _cohort():
        def _rev(rows):
            d = {}
            for r in rows:
                k = str(r["groups"].get(_idrole, "")).strip()
                if k:
                    d[k] = d.get(k, Decimal(0)) + r.get("gains", Decimal(0))
            return d
        cur_rev, prev_rev = _rev(held), _rev(prev_held)
        cur_ids, prev_ids = set(cur_rev), set(prev_rev)
        retained = prev_ids & cur_ids
        lost = prev_ids - cur_ids
        churned_rev = sum((prev_rev.get(k, Decimal(0)) for k in lost), Decimal(0))
        contraction = sum((max(prev_rev.get(k, Decimal(0))
                                - cur_rev.get(k, Decimal(0)), Decimal(0))
                           for k in retained), Decimal(0))
        expansion = sum((max(cur_rev.get(k, Decimal(0))
                              - prev_rev.get(k, Decimal(0)), Decimal(0))
                         for k in retained), Decimal(0))
        return {
            "start_ids": prev_ids, "retained": retained, "lost": lost,
            "start_rev": sum(prev_rev.values(), Decimal(0)),
            "churned_rev": churned_rev, "contraction": contraction,
            "expansion": expansion, "cur_total": sum(cur_rev.values(), Decimal(0)),
            "active_cur": len(cur_ids),
        }

    line_for = _make_line_for(query, base, metric_name, table, start, end,
                              _total_gains, _sums, _baseval, _new_count,
                              _distinct)

    total = None
    if metric_name in _COHORT or metric_name in ("ltv", "payback", "ltv_cac"):
        co = _cohort()
        _curS = _sums(held)
        _margin = None
        if _curS["gains"]:
            _margin = (_curS["gains"] - _curS["expenses"]) / _curS["gains"]
        _arpa = (_curS["gains"] / co["active_cur"]) if co["active_cur"] else None
        _churn = (Decimal(len(co["lost"])) / Decimal(len(co["start_ids"]))
                  if co["start_ids"] else None)
        _cac = None
        if _first_seen:
            _nc = _new_count()
            if _nc:
                _cac = _curS["spend"] / Decimal(_nc)
        if metric_name == "churn":
            num, den = Decimal(len(co["lost"])), Decimal(len(co["start_ids"]))
            val = None if not co["start_ids"] else (num / den).quantize(
                Decimal("0.0001"), rounding=ROUND_HALF_UP)
        elif metric_name == "retention":
            num, den = Decimal(len(co["retained"])), Decimal(len(co["start_ids"]))
            val = None if not co["start_ids"] else (num / den).quantize(
                Decimal("0.0001"), rounding=ROUND_HALF_UP)
        elif metric_name == "revchurn":
            num, den = co["churned_rev"], co["start_rev"]
            val = None if not den else (num / den).quantize(
                Decimal("0.0001"), rounding=ROUND_HALF_UP)
        elif metric_name == "grr":
            num = co["start_rev"] - co["churned_rev"] - co["contraction"]
            den = co["start_rev"]
            val = None if not den else (num / den).quantize(
                Decimal("0.0001"), rounding=ROUND_HALF_UP)
        elif metric_name == "nrr":
            num = (co["start_rev"] - co["churned_rev"] - co["contraction"]
                   + co["expansion"])
            den = co["start_rev"]
            val = None if not den else (num / den).quantize(
                Decimal("0.0001"), rounding=ROUND_HALF_UP)
        elif metric_name == "ltv":
            if _churn and _arpa is not None and _margin is not None:
                num, den = _arpa * _margin, _churn
                val = (num / den).quantize(Decimal("0.0001"),
                                           rounding=ROUND_HALF_UP)
            else:
                num, den, val = Decimal(0), _churn or Decimal(0), None
        elif metric_name == "payback":
            if _cac is not None and _arpa is not None and _margin:
                num, den = _cac, _arpa * _margin
                val = (num / den).quantize(Decimal("0.0001"),
                                           rounding=ROUND_HALF_UP)
            else:
                num, den, val = Decimal(0), Decimal(0), None
        else:  # ltv_cac
            if _churn and _arpa is not None and _margin is not None and _cac:
                num = _arpa * _margin / _churn
                den = _cac
                val = (num / den).quantize(Decimal("0.0001"),
                                           rounding=ROUND_HALF_UP)
            else:
                num, den, val = Decimal(0), Decimal(0), None
        lines = [{"group": "all", "gains": _curS["gains"],
                  "cost": _curS["expenses"], "spend": _curS["spend"],
                  "numerator": num, "denominator": den, "value": val,
                  "undefined": val is None, "rows": len(held)}]
    else:
        buckets = {}
        prev_buckets = {}
        if query["group"] is None:
            buckets["all"] = held
            prev_buckets["all"] = prev_held
        else:
            for row in held:
                buckets.setdefault(row["groups"].get(query["group"], ""),
                                   []).append(row)
            for row in prev_held:
                prev_buckets.setdefault(row["groups"].get(query["group"], ""),
                                        []).append(row)
        lines = [line_for(buckets[key], key or "(blank)",
                          prev_buckets.get(key, []))
                 for key in sorted(buckets)]
        if len(lines) > 1:
            total = line_for(held, "all", prev_held)
            total.pop("group")

    series = None
    if metric_name == "cumulative" and query["group"] is None:
        _per_day = {}
        for row in held:
            _one = _sums([row])
            _v = _baseval(_one, query.get("cum_of") or "revenue")
            _per_day[row["date"]] = _per_day.get(row["date"], Decimal(0)) + _v
        series = []
        _run = Decimal(0)
        for _d in sorted(_per_day):
            _run += _per_day[_d]
            series.append((_d.isoformat(), _run))
    _formula = metric["formula"].format(cost_base=base)
    if metric_name == "growth":
        _formula = "%s now vs previous equal-length window" % (
            query.get("growth_of") or "revenue")
    elif metric_name == "cac":
        _formula = "spend / new %ss in window (first seen in this table)" % (
            _idrole or "identity")
    elif metric_name == "active":
        _formula = "distinct %ss in window" % (_idrole or "identity")
    elif metric_name == "frequency":
        _formula = "rows / distinct %ss in window" % (_idrole or "identity")
    elif metric_name == "percentile":
        _formula = "p%s of gains over rows (nearest-rank)" % (
            query.get("pct") or 90)
    return {"ok": True, "asked": query.get("asked"),
            "filter": _flt, "currency": query.get("currency", ""),
            "growth_of": query.get("growth_of"),
            "avg_of": query.get("avg_of"), "cum_of": query.get("cum_of"),
            "identity": _idrole, "pct": query.get("pct"),
            "target": query.get("target"), "cash": query.get("cash"),
            "series": series,
            "metric": metric_name, "group": query["group"],
            "cost_base": base,
            "label": window_label(start, end), "lines": lines,
            "total": total, "held": len(held), "formula": _formula,
            "says": metric["says"],
            "ratio": metric["ratio"], "unit": UNITS.get(metric_name, ""),
            "source": table.get("name"), "source_rows": len(table["rows"]),
            "first": min((row["date"] for row in table["rows"]), default=None),
            "last": max((row["date"] for row in table["rows"]), default=None)}


def window_label(start, end):
    if start is None and end is None:
        return "the whole table"
    if start is None:
        return "everything up to %s" % end.isoformat()
    if end is None:
        return "everything from %s" % start.isoformat()
    if start == end:
        return start.isoformat()
    return "%s to %s" % (start.isoformat(), end.isoformat())


def money(value, cur=""):
    return "{}{:,.2f}".format(("-" if value < 0 else "") + cur, abs(value))


def shown(payload, line):
    if line.get("undefined"):
        return "undefined"
    unit = payload.get("unit")
    if unit == "%":
        return "{:.2f}%".format(line["value"] * 100)
    if unit == "x":
        return "{:.2f}x".format(line["value"])
    return money(line["value"], payload.get("currency", ""))


def quote(text_value):
    return '"%s"' % (text_value or "")


def text(payload):
    """The answer, with the reading and the definition in front of the number."""
    if not payload.get("ok"):
        asked = (payload.get("asked") or "").strip()
        note = payload.get("why") or "the question could not be read"
        words = payload.get("words") or []
        named = ""
        if words:
            named = ": " + ", ".join("`%s`" % w for w in words)
        listing = ""
        candidates = payload.get("candidates") or []
        if candidates:
            listing = "\n\n" + "\n".join(
                "- `%s`, %s row(s), %s to %s"
                % (c["name"], "{:,}".format(c["rows"]), c["first"], c["last"])
                for c in candidates)
        return ("I cannot turn %s into an operation on the table%s.\n\n%s%s"
                % (quote(asked), named, note, listing))

    lines = ["You asked: %s" % payload["asked"], ""]
    if payload.get("source"):
        lines.append("From `%s`, %s row(s), %s to %s."
                     % (payload["source"],
                        "{:,}".format(payload.get("source_rows") or 0),
                        payload["first"].isoformat(),
                        payload["last"].isoformat()))
        lines.append("")
    _reading = ("I read that as %s over %s for %s, %s."
                % (payload["metric"], payload["group"] or "the whole table",
                   payload["filter"]["value"], payload["label"])
                if payload.get("filter") else
                "I read that as %s over %s, %s."
                % (payload["metric"], payload["group"] or "the whole table",
                   payload["label"]))
    lines.append(_reading)
    lines.append("")
    lines.append("%s = %s, %s." % (payload["metric"], payload["formula"],
                                   payload["says"]))
    if payload["ratio"]:
        lines.append("A ratio of the sums, not the mean of the ratios.")
    lines.append("")
    if not payload["held"]:
        lines.append("That window holds no rows, so there is nothing to "
                     "report. The table runs %s to %s."
                     % (payload["first"].isoformat(),
                        payload["last"].isoformat()))
        return "\n".join(lines)
    if payload["ratio"]:
        body = ["| group | numerator | denominator | %s |"
                % payload["metric"], "| --- | --- | --- | --- |"]
        for line in payload["lines"]:
            body.append("| %s | %s | %s | %s |"
                        % (line["group"], money(line["numerator"], payload.get("currency", "")),
                           money(line["denominator"] or 0, payload.get("currency", "")),
                           shown(payload, line)))
        if payload["total"] is not None:
            body.append("| all | %s | %s | %s |"
                        % (money(payload["total"]["numerator"], payload.get("currency", "")),
                           money(payload["total"]["denominator"] or 0, payload.get("currency", "")),
                           shown(payload, payload["total"])))
    else:
        body = ["| group | %s |" % payload["metric"], "| --- | --- |"]
        for line in payload["lines"]:
            body.append("| %s | %s |" % (line["group"], shown(payload, line)))
        if payload["total"] is not None:
            body.append("| all | %s |" % shown(payload, payload["total"]))
    lines.extend(body)
    lines.append("")
    lines.append("%d row(s) in the window." % payload["held"])
    return "\n".join(lines)
