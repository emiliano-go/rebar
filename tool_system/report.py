"""Report: a multi-page document assembled from record facts.

``renderer.py`` answers a paragraph. A five-page report needs more: sections,
headings, a table of contents, framing between sections, provenance for every
clause and a page estimate. This layer adds exactly that and nothing else.

Every clause still comes from a record, every paragraph still passes the
sentence layer's fidelity gate, and the finished document passes a second,
document-wide gate: each clause appears exactly once, and no word or number
exists outside the records and the curated scaffold.

Undated records cannot become dated prose, so a section made of them is
rendered as a verbatim inventory rather than narration. A date is not
something this layer may invent.
"""
from __future__ import annotations

import os
import re
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import renderer
from core_py import sqlite_store

WORDS_PER_PAGE = 500
CHUNK = 5
SIZES = (5, 3, 6, 4)
PAIR_EVERY = 2

FIELD_TEMPLATES = {
    "shopping.json": ("{item}", "Shopping"),
    "facts.json": ("{title}: {value}", "Facts"),
    "meetings.json": ("{title} with {who}", "Meetings"),
    "expenses.json": ("{amount} spent on {item}", "Expenses"),
    "contacts.json": ("{name} ({email})", "Contacts"),
    "books.json": ("{title} by {author}", "Books"),
    "meds.json": ("{name} {dose}", "Meds"),
    "inventory.json": ("{item} x{count}", "Inventory"),
    "issues.json": ("{title}", "Issues"),
    "invoices.json": ("{vendor} {amount}", "Invoices"),
    "messages.json": ("{from}: {text}", "Messages"),
    "jobs.json": ("{title}", "Jobs"),
    "crm.json": ("{name}", "CRM"),
}

SKIP_FILES = ("settings.json", "docs_manifest.json")

PREFERRED_YEAR_KEYS = ("year", "date", "when", "created", "due", "bought", "at")

YEAR = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")
PLACEHOLDERS = {"n", "first", "last", "c", "y", "dw"}

SECTION_LEAD = [
    ("{n} entries, from {first} to {last}.", 2),
    ("The record holds {n} entries between {first} and {last}.", 2),
    ("{first} to {last}: {n} entries.", 1),
    ("{n} entries in this section.", 1),
]
SECTION_LEAD_UNDATED = [
    ("{n} entries without a date.", 2),
    ("No dates were recorded for these {n} entries.", 1),
    ("{n} undated entries.", 1),
]
INVENTORY_LEAD = [
    "Listed verbatim, because the record carries no date for them:",
    "These are copied as recorded, without a date:",
]

DOC_WORDS = {
    "Contents", "Provenance", "Method", "Clause", "Source", "Scope", "Report",
    "entries", "entry", "section", "sections", "record", "records",
    "temperature", "sampled", "copied", "fidelity", "gate", "verbatim",
    "times", "many", "recorded", "duplicates", "collapsed",
}


class Record:
    """One record turned into a clause, a source id and a section."""

    __slots__ = ("clause", "source", "section", "year", "count")

    def __init__(self, clause, source, section, year=None):
        self.clause = str(clause).strip().rstrip(".")
        self.source = str(source)
        self.section = section
        self.year = year
        self.count = 1

    def fact(self):
        return renderer.Fact(self.clause, self.year)

    def __repr__(self):
        return "Record(%r, %r, %r)" % (self.clause, self.source, self.year)


def _fill_fields(tpl, row):
    out = tpl
    for key in re.findall(r"\{(\w+)\}", tpl):
        value = row.get(key)
        out = out.replace("{%s}" % key, "" if value is None else str(value))
    out = re.sub(r"\s+", " ", out).strip(" :,.-()")
    return out if re.search(r"\w", out) else ""


def _year_of(row):
    for key in PREFERRED_YEAR_KEYS:
        value = row.get(key)
        if value is None:
            continue
        m = YEAR.search(str(value))
        if m:
            return int(m.group(1))
    for key, value in row.items():
        if key == "id":
            continue
        m = YEAR.search(str(value))
        if m:
            return int(m.group(1))
    return None


def load_records(data_dir):
    """Turn a user's data directory into records, one clause per row.

    Storage is SQLite, so the archives are read from the store the engine
    writes; the section/template table stays keyed by the archive's
    historical <tool>.json name because that is registry data.
    """
    out = []
    if not os.path.isdir(data_dir):
        raise ValueError("no data directory at %s" % data_dir)
    for tool in sqlite_store.list_archives(data_dir):
        name = tool + ".json"
        if name in SKIP_FILES:
            continue
        loaded = sqlite_store.load_records(data_dir, tool)
        if loaded is None:
            continue
        rows = loaded[1]
        if not isinstance(rows, list):
            continue
        tpl, section = FIELD_TEMPLATES.get(name, ("{id}", tool.title()))
        for row in rows:
            if not isinstance(row, dict):
                continue
            clause = _fill_fields(tpl, row)
            if not clause:
                continue
            out.append(Record(clause, row.get("id", "?"), section,
                              _year_of(row)))
    return out


def _collapse(records):
    """Fold identical clauses into one record that remembers how often it was
    recorded, so a repeated row cannot look like two different facts."""
    seen = {}
    order = []
    for rec in records:
        key = (rec.section, rec.clause)
        if key in seen:
            seen[key].count += 1
        else:
            rec.count = 1
            seen[key] = rec
            order.append(rec)
    return order


def plan(records, group_by="section"):
    """Group records into ordered sections, dated first then undated."""
    groups = {}
    for rec in records:
        if group_by == "year":
            key = str(rec.year) if rec.year is not None else "undated"
        else:
            key = rec.section
        groups.setdefault(key, []).append(rec)
    sections = []
    for name in sorted(groups):
        rows = groups[name]
        dated = sorted([r for r in rows if r.year is not None],
                       key=lambda r: r.year)
        undated = [r for r in rows if r.year is None]
        sections.append({"name": name, "dated": dated, "undated": undated})
    return sections


def _pick(rng, palette, temperature):
    if temperature <= 0:
        return max(palette, key=lambda pair: pair[1])[0]
    weights = [w ** (1.0 / max(temperature, 0.05)) for _t, w in palette]
    total = sum(weights)
    r = rng.random() * total
    for (tpl, _w), weight in zip(palette, weights):
        r -= weight
        if r <= 0:
            return tpl
    return palette[-1][0]


def _count_word(n):
    return renderer.NUM.get(n, str(n))


def _repeats(rec):
    """Mark a clause that the record holds more than once."""
    if rec.count <= 1:
        return ""
    return " (%s times)" % renderer.NUM.get(rec.count, "many")


def _lead(section, rng, temperature):
    if section["dated"]:
        first = section["dated"][0].year
        last = section["dated"][-1].year
        n = _count_word(len(section["dated"]))
        tpl = _pick(rng, SECTION_LEAD, temperature)
        return (tpl.replace("{n}", n).replace("{first}", str(first))
                .replace("{last}", str(last)))
    n = _count_word(len(section["undated"]))
    return _pick(rng, SECTION_LEAD_UNDATED, temperature).replace("{n}", n)


def _own_words():
    words = set(DOC_WORDS)
    for palette in (SECTION_LEAD, SECTION_LEAD_UNDATED):
        for tpl, _w in palette:
            words.update(re.findall(r"[A-Za-z']+", tpl))
    words.update(renderer.NUM.values())
    words.update(w.capitalize() for w in renderer.NUM.values())
    for line in INVENTORY_LEAD:
        words.update(re.findall(r"[A-Za-z']+", line))
    return words - PLACEHOLDERS


def check_document(prose, records):
    """Document-wide gate: one copy of each clause, no borrowed words."""
    problems = []
    for rec in records:
        seen = prose.count(rec.clause)
        if seen != 1:
            problems.append("clause appears %d times, expected once: %s"
                            % (seen, rec.clause))

    allowed = set(renderer.SCAFFOLD_WORDS) | _own_words()
    for rec in records:
        allowed.update(re.findall(r"[A-Za-z']+", rec.clause))
    for word in re.findall(r"[A-Za-z']+", prose):
        if word not in allowed:
            problems.append("word not in the record or the scaffold: %r"
                            % word)

    allowed_numbers = set(str(r.year) for r in records if r.year is not None)
    for rec in records:
        allowed_numbers.update(re.findall(r"\d+", rec.clause))
    for number in re.findall(r"\d+", prose):
        if number not in allowed_numbers:
            problems.append("number not in the record: %r" % number)

    return {"ok": not problems, "problems": problems[:8]}


def render_report(records, title="Record report", temperature=0.7, seed=None):
    """Assemble the record into a document. Facts copied, only glue varies."""
    if not records:
        raise ValueError("no records to report on")

    records = _collapse(records)
    rng = random.Random(seed)
    sections = plan(records)
    blocks = []
    prose = []
    paragraphs_ok = 0
    paragraphs = 0
    failures = []

    for section in sections:
        blocks.append(("## %s" % section["name"], False))
        lead = _lead(section, rng, temperature)
        blocks.append((lead, True))
        prose.append(lead)

        dated = section["dated"]
        continues = None
        last_decade = None
        spans = (dated[-1].year - dated[0].year) if dated else 0
        cursor = 0
        paragraph_i = 0
        while cursor < len(dated):
            size = SIZES[paragraph_i % len(SIZES)]
            chunk = dated[cursor:cursor + size]
            cursor += size
            paragraph_i += 1
            decade = (chunk[0].year // 10) * 10 if chunk else None
            if spans >= 30 and decade is not None and decade != last_decade:
                blocks.append(("### %ss" % decade, False))
                last_decade = decade
            if not chunk:
                continue
            out = renderer.render([r.fact() for r in chunk],
                                  temperature, seed=rng.randrange(1 << 30),
                                  framing=False, continues=continues,
                                  pair_cycle=PAIR_EVERY)
            continues = chunk[-1].year
            paragraphs += 1
            if out["gate"]["ok"]:
                paragraphs_ok += 1
            else:
                failures.append(" ".join(out["gate"]["problems"]))
            blocks.append((out["text"], True))
            prose.append(out["text"])

        if section["undated"]:
            blocks.append((INVENTORY_LEAD[0], True))
            prose.append(INVENTORY_LEAD[0])
            bullets = ["- %s%s" % (r.clause, _repeats(r)) for r in
                       section["undated"]]
            blocks.append(("\n".join(bullets), True))
            prose.append("\n".join(bullets))

    years = [r.year for r in records if r.year is not None]
    span = "%d to %d" % (min(years), max(years)) if years else "undated"

    header = [
        "# %s" % title,
        "",
        "*%d entries in %d sections, %s, rendered at temperature %.2f.*"
        % (len(records), len(sections), span, temperature),
        "",
        "## Contents",
    ]
    for section in sections:
        header.append("- %s (%s entries)"
                      % (section["name"],
                         _count_word(len(section["dated"]) +
                                     len(section["undated"]))))
    header.append("")

    body = "\n\n".join(text for text, _checked in blocks)
    prose_text = "\n\n".join(prose)
    doc_gate = check_document(prose_text, records)

    provenance = ["## Provenance", "",
                  "| clause | source |", "| --- | --- |"]
    for rec in records:
        provenance.append("| %s | %s |" % (rec.clause, rec.source))

    method = [
        "## Method", "",
        "Every clause above was copied byte-exact from a record; only the "
        "connective text was sampled, at temperature %.2f over a curated "
        "palette." % temperature,
        "",
        "The gate checked that each clause appears exactly once and that no "
        "word or number exists outside the records and the scaffold "
        "(%d of %d paragraphs clean, %d failures). Undated records are listed "
        "verbatim rather than narrated." % (paragraphs_ok, paragraphs,
                                            len(failures)),
    ]

    markdown = "\n".join(header) + "\n" + body + "\n\n" + \
        "\n".join(provenance) + "\n\n" + "\n".join(method) + "\n"
    words = len(markdown.split())

    return {
        "markdown": markdown,
        "prose": prose_text,
        "words": words,
        "pages": round(words / float(WORDS_PER_PAGE), 1),
        "sections": sections,
        "gate": doc_gate,
        "paragraphs": paragraphs,
        "paragraphs_ok": paragraphs_ok,
        "failures": failures,
    }


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description="render a record report")
    ap.add_argument("--data",
                    default=os.path.expanduser("~/.rebar/data/users/default"))
    ap.add_argument("--title", default="Record report")
    ap.add_argument("--out", default="")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)

    records = load_records(args.data)
    try:
        out = render_report(records, args.title, args.temperature, args.seed)
    except ValueError as exc:
        print("no report: %s" % exc)
        return 2

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(out["markdown"])
        print("wrote %s" % args.out)
    print("words %d pages %.1f sections %d paragraphs %d/%d gate %s"
          % (out["words"], out["pages"], len(out["sections"]),
             out["paragraphs_ok"], out["paragraphs"],
             "ok" if out["gate"]["ok"] else "FAIL"))
    if not out["gate"]["ok"]:
        for problem in out["gate"]["problems"]:
            print("  ! %s" % problem)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
