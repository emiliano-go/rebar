"""Finding which table can answer, when there is more than one.

One table is a question of arithmetic; several are a question of which file the
words are about. This reads each header into the roles the operations need and
records what each table covers, so a question is matched before a row of money
is read, and a question that matches nothing can say which table came closest
and what it was missing.

The match rule is the one the answer already enforces: every column the
operation needs, the column to split by if one is named, and a date column
inside the window if a window is named. What more than one table changes is
that failing it is no longer one message about one header - it is a list of
near misses, which is what a person needs either to choose or to reword.

Two tables that both answer is not a tie to break by preference. The reply
names both and stops, because the same words over two tables are two different
numbers, and picking one silently would be inventing the answer.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import business as ask


def index(path):
    """What a table holds, read from its header and its date column only.

    The money is not parsed. A catalogue that read every number to answer
    "which file is this about" would cost as much as the answer, so the scan
    keeps the header, the row count and the span.
    """
    name = os.path.splitext(os.path.basename(path))[0]
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            return {"name": name, "path": path, "rows": 0, "first": None,
                    "last": None, "dates": False, "header": [], "named": {},
                    "groups": [], "error": "the file is empty"}
        header = [h.strip().lower() for h in header]
        named = ask.roles_of(header)
        _normed = [ask.norm_header(h) for h in header]
        at = (_normed.index(ask.norm_header(named["date"]))
              if "date" in named else None)
        count, first, last = 0, None, None
        for row in reader:
            count += 1
            if at is None or len(row) <= at:
                continue
            day = row[at].strip()[:10]
            if not day:
                continue
            if first is None or day < first:
                first = day
            if last is None or day > last:
                last = day
    return {"name": name, "path": path, "rows": count, "first": first,
            "last": last, "dates": at is not None, "header": header,
            "named": named,
            "groups": [role for role in ask.GROUPS if role in named],
            "error": None}


def scan(directory):
    """Every table in a directory, in name order."""
    if not os.path.isdir(directory):
        raise ValueError("%s is not a directory" % directory)
    return [index(os.path.join(directory, name))
            for name in sorted(os.listdir(directory))
            if name.lower().endswith(".csv")]


def justify(entry, query):
    """Why this table can answer the query, or the column it is missing."""
    if entry.get("error"):
        return None, entry["error"]
    needs = ask.METRICS[query["metric"]]["needs"]
    base = query.get("cost_base") or "expenses"
    needs = [base if role == "cost_base" else role for role in needs]
    absent = [role for role in needs if role not in entry["named"]]
    if absent:
        return None, "no %s column" % " or ".join(absent)
    if query.get("group") and query["group"] not in entry["groups"]:
        return None, "no %s column to split by" % query["group"]
    if query.get("first") is not None:
        if not entry["dates"]:
            return None, "no date column, so it cannot be read over a window"
        year = query.get("year")
        if year is not None and not (
                int(entry["first"][:4]) <= year <= int(entry["last"][:4])):
            return None, ("it covers %s to %s, which does not hold %d"
                          % (entry["first"], entry["last"], year))
    return entry, None


def choose(entries, query):
    """The table the words are about, or a refusal that says why none is.

    ``(entry, refusal)``. A named table is obeyed and then checked, so naming
    one that cannot answer says which column it lacks rather than quietly
    reaching for another file.
    """
    asked = query.get("asked")
    if not entries:
        return None, {"asked": asked,
                      "why": "that directory holds no csv files"}
    named = query.get("source")
    if named:
        match = [e for e in entries if e["name"] == named]
        if not match:
            return None, {"asked": asked, "words": [named],
                          "why": "there is no table by that name here; the "
                                 "directory holds " +
                                 ", ".join("`%s`" % e["name"] for e in entries)}
        entry, why = justify(match[0], query)
        if why:
            return None, {"asked": asked,
                          "why": "`%s` cannot answer that: it has %s"
                                 % (named, why)}
        return entry, None

    fitting, near = [], []
    for entry in entries:
        kept, why = justify(entry, query)
        if kept is not None:
            fitting.append(entry)
        else:
            near.append("`%s` (%s)" % (entry["name"], why))
    if len(fitting) == 1:
        return fitting[0], None
    if not fitting:
        return None, {"asked": asked,
                      "why": "no table here can answer that:\n"
                             + "\n".join("- " + line for line in near)}
    return None, {"asked": asked,
                  "why": "more than one table can answer that, so the same "
                         "words would give different numbers; name the table "
                         "with \"in the <name> table\", or pick one:",
                  "candidates": [{"name": e["name"], "rows": e["rows"],
                                  "first": e["first"] or "no date column",
                                  "last": e["last"] or ""} for e in fitting]}


def text(entries):
    """The catalogue: what each table holds, and what it can be asked."""
    if not entries:
        return "that directory holds no csv files"
    lines = ["| table | rows | covers | columns the catalogue reads |",
             "| --- | --- | --- | --- |"]
    for entry in entries:
        span = ("%s to %s" % (entry["first"], entry["last"])
                if entry["dates"] else entry.get("error") or "no date column")
        roles = ", ".join(sorted(entry["named"])) or "nothing it reads"
        lines.append("| %s | %s | %s | %s |"
                     % (entry["name"], "{:,}".format(entry["rows"]), span,
                        roles))
    return "\n".join(lines)
