"""Depth-split memory state: exact boundary tier, compact interior tier.

The finding this implements (small-models-heads/01-depth-split-memory) is that
memory is carried by a few boundary layers while the interior can be much
smaller: injecting at the bottom layers kept 99% of F1 at half the storage,
and removing interior test-time training left perplexity unchanged with a
5.3x smaller state.

A deterministic organ has no layers, so the same split is expressed over
*representation depth* rather than network depth:

``exact``    the verbatim records with their document, turn and date.  This is
             the boundary tier: it is what a citation needs and what a reader
             must be able to check against the archive.
``typed``    the record's key/value/date without the verbatim sentence.
``summary``  per-key aggregates only: how many values, the earliest and the
             latest, and a bounded set of distinct values.

Every level is a pure function of the record list, so the state is
deterministic and order-independent, and a level's canonical bytes can be
compared across runs.  ``DepthState.stats()`` reports the bytes and the exact
retention of each level, which is the measurement the finding asks for:
storage against the fraction of records still readable exactly.
"""
from __future__ import annotations

import hashlib
import json

#: Ordered from the most to the least detailed representation.
LEVELS = ("exact", "typed", "summary")

#: Distinct values kept per key in the summary tier.  A summary that keeps
#: every value is the exact tier with extra steps, so it is bounded.
MAX_VALUES = 8


def _sha(text):
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _obj(rec):
    """The exact-tier object of a record (duck-typed, no import cycle)."""
    return {
        "rid": getattr(rec, "rid", "") or "",
        "kind": getattr(rec, "kind", "") or "",
        "key": getattr(rec, "key", "") or "",
        "value": getattr(rec, "value", "") or "",
        "date": getattr(rec, "date", "") or "",
        "text": getattr(rec, "text", "") or "",
        "source": (rec.source.to_obj() if hasattr(rec.source, "to_obj")
                   else str(rec.source)),
    }


def _norm_level(level):
    level = str(level or "").strip().lower()
    if level in ("", "0", "off", "none", "false"):
        return ""
    if level in ("1", "all", "on", "true", "yes", "split"):
        return "typed"
    if level in ("2", "deep", "full"):
        return "exact"
    if level in LEVELS:
        return level
    return ""


class DepthState:
    """One mount's state at a chosen representation depth.

    ``exact`` holds the records kept verbatim (all of them at the exact
    level, a bounded prefix at the others), and ``aggregates`` holds the
    per-key summary that the interior tier reads instead of the dropped
    records.  ``dropped`` is the number of records that survive only as
    aggregates, so a caller can report retention honestly instead of
    implying the summary preserves the value.
    """

    def __init__(self, level, exact=(), aggregates=None, dropped=0,
                 total=0):
        self.level = level
        self.exact = tuple(exact)
        self.aggregates = dict(aggregates or {})
        self.dropped = int(dropped)
        self.total = int(total or len(self.exact) + self.dropped)

    @classmethod
    def build(cls, records, level="typed", boundary=2):
        """Split ``records`` into the exact tier and the aggregate tier.

        ``boundary`` is how many records the interior levels may keep
        verbatim.  Records are ordered by (date, rid) so the choice does not
        depend on retrieval order, and the newest records are kept: the
        boundary tier is what the current turn cites.
        """
        level = _norm_level(level)
        records = list(records or ())
        if level in ("", "exact"):
            return cls(level or "exact", exact=records,
                       aggregates=aggregate(records),
                       dropped=0, total=len(records))
        ordered = sorted(records, key=lambda r: (getattr(r, "date", "") or "",
                                                  getattr(r, "rid", "") or ""))
        keep = ordered[-max(0, int(boundary)):] if boundary else []
        keep_ids = {id(r) for r in keep}
        rest = [r for r in ordered if id(r) not in keep_ids]
        return cls(level, exact=keep, aggregates=aggregate(rest),
                   dropped=len(rest), total=len(records))

    def canonical(self):
        return json.dumps({
            "level": self.level,
            "exact": [_obj(r) for r in self.exact],
            "aggregates": self.aggregates,
            "dropped": self.dropped,
        }, sort_keys=True, ensure_ascii=False)

    def bytes(self):
        return len(self.canonical().encode("utf-8"))

    def revision(self):
        return _sha(self.canonical())[:16]

    def read(self, key):
        """Values for ``key``: exact ones first, then the summary's."""
        key = str(key or "").strip().lower()
        exact = [r.value for r in self.exact
                 if str(getattr(r, "key", "")).lower() == key]
        agg = self.aggregates.get(key) or {}
        out = list(exact)
        for value in agg.get("values") or ():
            if value not in out:
                out.append(value)
        return out

    def lines(self):
        """The summary tier as reader-facing lines."""
        out = []
        for key in sorted(self.aggregates):
            agg = self.aggregates[key]
            bits = ["%d value%s" % (agg.get("count", 0),
                                   "" if agg.get("count") == 1 else "s")]
            if agg.get("latest"):
                bits.append("latest %s %s" % (agg["latest"][0] or "undated",
                                              agg["latest"][1]))
            if agg.get("earliest") and agg.get("earliest") != agg.get("latest"):
                bits.append("earliest %s %s" % (
                    agg["earliest"][0] or "undated", agg["earliest"][1]))
            out.append("- ~%s: %s" % (key, "; ".join(bits)))
        return out

    def stats(self):
        return {
            "level": self.level,
            "records_total": self.total,
            "records_exact": len(self.exact),
            "records_dropped": self.dropped,
            "exact_retention": (len(self.exact) / self.total
                                if self.total else 1.0),
            "keys": len(self.aggregates),
            "bytes": self.bytes(),
            "revision": self.revision(),
        }

    def to_obj(self):
        return json.loads(self.canonical()) | {
            "stats": self.stats(),
            "lines": self.lines(),
        }


def aggregate(records):
    """Deterministic per-key summary of ``records``.

    Values are normalised, de-duplicated and sorted, then capped at
    ``MAX_VALUES``; ``truncated`` says whether the cap dropped any.  Latest
    and earliest are ordered by (date, value) so an undated record never
    outranks a dated one.
    """
    by_key = {}
    for rec in records or ():
        key = " ".join(str(getattr(rec, "key", "") or "").lower().split())
        if not key:
            continue
        value = " ".join(str(getattr(rec, "value", "") or "").split())
        date = str(getattr(rec, "date", "") or "")
        entry = by_key.setdefault(key, {"values": set(), "dates": set(),
                                        "pairs": []})
        entry["values"].add(value)
        if date:
            entry["dates"].add(date)
        entry["pairs"].append((date, value))
    out = {}
    for key in sorted(by_key):
        entry = by_key[key]
        pairs = sorted(entry["pairs"])
        values = sorted(entry["values"])
        out[key] = {
            "count": len(pairs),
            "values": values[:MAX_VALUES],
            "truncated": len(values) > MAX_VALUES,
            "dates": sorted(entry["dates"])[:MAX_VALUES],
            "latest": list(pairs[-1]) if pairs else [],
            "earliest": list(pairs[0]) if pairs else [],
        }
    return out
