"""Which table the words are about, when there is more than one.

One table is arithmetic. Several are arithmetic plus a choice of file, and the
choice is where a system quietly invents its answer: reaching for the table
that happens to fit, or the first one in the directory, produces a number that
looks right and is about something else.

So this suite holds the match to four rules, of which the second is the whole
point:

  1. a table answers a question when it has every column the operation needs,
     the column to split by if one is named, and a date column inside the
     window;
  2. two tables that both answer is a refusal that names both, not a tie
     broken by preference - the same words over two files are two numbers;
  3. a table named in the words is obeyed and then checked, so naming the
     wrong one says which column it lacks;
  4. a question nothing can answer lists the near misses with their reasons,
     because that list is what makes the next question answerable.

No toolchain and no model. The scenario is generated, so the gates run on a
bare machine in a temporary directory.

Run: python3 calc/sources_test.py
"""

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import business as ask  # noqa: E402
import scenario  # noqa: E402
import sources  # noqa: E402

FAILS = []
TOTAL = [0]


def gate(name, ok, detail=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail))
    TOTAL[0] += 1
    if not ok:
        FAILS.append(name)


def chosen(entries, question):
    """The whole match: words to a query, query to a table."""
    query, refusal = ask.read(question)
    if query is None:
        return None, refusal
    return sources.choose(entries, query)


def main():
    root = tempfile.mkdtemp(prefix="calc-sources-")
    counts = scenario.write(root, rows=400, seed=11, year=2026)
    entries = sources.scan(root)
    by_name = {entry["name"]: entry for entry in entries}

    gate("the scan finds every table in the directory",
         sorted(by_name) == ["clients", "marketing", "refunds", "sales"],
         ", ".join(sorted(by_name)))
    gate("the scan reads what each table can supply",
         by_name["sales"]["groups"] == ["client", "campaign"]
         and by_name["marketing"]["groups"] == ["campaign"]
         and "spend" in by_name["marketing"]["named"]
         and "spend" not in by_name["sales"]["named"],
         "sales %s / marketing %s"
         % (by_name["sales"]["groups"], by_name["marketing"]["groups"]))
    gate("the scan records the span without reading the money",
         by_name["sales"]["first"] == "2026-01-01"
         and by_name["sales"]["last"].startswith("2026-12-"),
         "%s to %s" % (by_name["sales"]["first"], by_name["sales"]["last"]))
    gate("a table with no date column is marked as such",
         by_name["clients"]["dates"] is False
         and by_name["sales"]["dates"] is True)

    entry, _ = chosen(entries, "what is the roi per client for november")
    gate("a per-client question finds the table with clients and costs",
         entry is not None and entry["name"] == "sales",
         entry["name"] if entry else "none")

    entry, _ = chosen(entries, "what is the roas per campaign for november")
    gate("a spend question finds the table that has spend",
         entry is not None and entry["name"] == "marketing",
         entry["name"] if entry else "none")

    entry, _ = chosen(entries, "what is the roi on ad spend per campaign for november")
    gate("a cost base named in the words also decides the table",
         entry is not None and entry["name"] == "marketing",
         entry["name"] if entry else "none")

    entry, refusal = chosen(entries, "what is the revenue per campaign for november")
    named = [c["name"] for c in (refusal or {}).get("candidates") or []]
    gate("two tables that can answer are refused, naming both",
         entry is None and sorted(named) == ["marketing", "sales"],
         ", ".join(named))
    gate("the refusal lists what each candidate holds",
         all(c["rows"] > 0 and c["first"] for c in
             (refusal or {}).get("candidates") or []))

    entry, _ = chosen(entries, "what is the revenue per campaign in november "
                               "in the marketing table")
    gate("naming the table settles the ambiguity",
         entry is not None and entry["name"] == "marketing",
         entry["name"] if entry else "none")

    entry, refusal = chosen(entries, "what is the roas per campaign in the "
                                     "sales table for november")
    gate("naming a table that cannot answer says which column it lacks",
         entry is None and "spend" in (refusal or {}).get("why", ""),
         (refusal or {}).get("why", "")[:70])

    query, _ = ask.read("what is the roas per campaign in the marketing table "
                        "for november")
    entry, _ = sources.choose(entries, query)
    table = ask.load(entry["path"])
    fixed, why = ask.resolve(query, table)
    payload = ask.answer(table, fixed) if why is None else None
    gate("a table with spend and no expenses answers a roas",
         payload is not None and payload["total"]["value"] > 0,
         why or "%s over %d rows" % (payload["formula"], payload["held"]))

    entry, refusal = chosen(entries, "what is the roi per client in the "
                                     "bookkeeping table for november")
    gate("naming a table that does not exist lists the names it has",
         entry is None and "sales" in (refusal or {}).get("why", "")
         and "no table by that name" in (refusal or {}).get("why", ""),
         (refusal or {}).get("why", "")[:60])

    query, _ = ask.read("what is the roi in november")
    why = sources.justify({"named": {"gains": "g", "expenses": "e"},
                           "groups": [], "dates": False, "rows": 9}, query)[1]
    gate("a window excludes a table that has no date column",
         why is not None and "no date column" in why, why or "")

    entry, refusal = chosen(entries, "what is the roi per client for "
                                     "november 2025")
    gate("a year the tables do not cover leaves nothing to match",
         entry is None and "no table here can answer" in
         (refusal or {}).get("why", ""),
         (refusal or {}).get("why", "").splitlines()[0][:60])

    entry, refusal = chosen(entries, "what is the margin per region for november")
    why = (refusal or {}).get("why", "")
    gate("a question nothing can answer lists the near misses",
         entry is None and "no table here can answer" in why
         and "clients" in why and "no expenses column" in why,
         why.splitlines()[1][:70] if len(why.splitlines()) > 1 else why[:70])

    listing = sources.text(entries)
    gate("the catalogue reports rows and spans for each table",
         "| sales | 400 | 2026-01-01 to 2026-12-" in listing
         and "| clients | 6 |" in listing,
         listing.splitlines()[2][:60])

    empty = tempfile.mkdtemp(prefix="calc-empty-")
    entry, refusal = chosen(sources.scan(empty), "what is the roi for november")
    gate("an empty directory is refused rather than answered",
         entry is None and "no csv files" in (refusal or {}).get("why", ""),
         (refusal or {}).get("why", ""))

    _hdr_path = os.path.join(tempfile.mkdtemp(prefix="srchdr_"), "t.csv")
    with open(_hdr_path, "w", encoding="utf-8") as _fh:
        _fh.write("Date (UTC),Client,Revenue (USD),Cost\n")
        _fh.write("2026-11-02,acme,10.00,4.00\n")
    _ent = sources.index(_hdr_path)
    gate("the index reads normalized headers (units and case do not matter)",
         _ent["dates"] and "gains" in _ent["named"] and "expenses" in _ent["named"],
         _ent["named"])

    total = TOTAL[0]
    print()
    if FAILS:
        print("FAILED %d of %d: %s" % (len(FAILS), total, ", ".join(FAILS)))
        return 1
    print("SOURCES-DONE %d/%d" % (total, total))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
